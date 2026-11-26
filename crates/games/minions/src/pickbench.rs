//! `lattice-pick`: tier-1 search strategies compared on the same positions.
//!
//! Pick mode searches each position with one strategy (a lattice player
//! spec, as matches take) and records the turn it would play at each visit
//! checkpoint, with the work done by then, and when the final pick was found
//! and took the lead for good. The positions those turns lead to are saved
//! (an opening pool) for reference mode, which scores each with a full
//! search: the value of the opponent's most-visited reply for the side that
//! played the turn. References are cached by position, so a new strategy
//! only pays for the positions it newly reaches.

use crate::steps::StepState;
use crate::stepsp::LatticePlay;
use crate::tier1::Tier1;
use anyhow::Result;
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

/// A position's key: a hash of its real state's encoding.
pub fn state_key(s: &StepState) -> u64 {
    use playground_core::Game;
    use std::hash::{Hash, Hasher};
    let b = crate::game::Minions::encode_state(&s.real_base());
    let mut h = std::collections::hash_map::DefaultHasher::new();
    b.hash(&mut h);
    h.finish()
}

/// Position `i`'s search salt (`StepState::begin`) under `seed`.
pub fn salt(seed: u64, i: u64) -> u64 {
    seed ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

pub struct PickCfg {
    /// Write each position's whole tree here after its search
    /// ([`save_tree`]).
    pub save_trees: Option<std::path::PathBuf>,
    /// With `save_trees`: also save the lattices of the tier-1 nodes this
    /// deep or shallower (the root is depth 0; `None`: no lattices)
    /// ([`save_lattices`]).
    pub lattice_depth: Option<u32>,
    pub checkpoints: Vec<u32>,
    pub threads: usize,
    pub first: usize,
    pub count: usize,
    pub seed: u64,
}

/// The final pick (as [`Tier1::best_child`] chooses: most visits, ties to
/// the better value): the search visit that first reached it, and the one
/// from which on it led for good.
fn found_and_settled(t: &Tier1) -> (u32, u32) {
    let Some(fb) = t.best_child() else {
        return (0, 0);
    };
    let kids = &t.nodes[0].children;
    let mut ev: Vec<(u32, usize, f32)> = Vec::new();
    for (j, &c) in kids.iter().enumerate() {
        ev.extend(t.nodes[c as usize].log.iter().map(|&(g, v)| (g, j, v)));
    }
    ev.sort_by_key(|e| e.0);
    let fj = kids.iter().position(|&c| c == fb).unwrap();
    let (mut n, mut w) = (vec![0u32; kids.len()], vec![0f64; kids.len()]);
    let mut lead: Option<usize> = None;
    let mut settled = 0;
    for (g, j, v) in ev {
        n[j] += 1;
        w[j] += f64::from(v);
        // A child's values are for its own mover: lower is better here.
        let takes = match lead {
            None => true,
            Some(l) => {
                l != j
                    && (n[j] > n[l]
                        || (n[j] == n[l] && w[j] / f64::from(n[j]) < w[l] / f64::from(n[l])))
            }
        };
        if takes {
            lead = Some(j);
            if j == fj {
                settled = g;
            }
        }
    }
    let found = t.nodes[fb as usize].log.first().map_or(0, |e| e.0);
    (found, settled)
}

/// Writes `b` zstd-compressed (level 3) to `path`, atomically.
fn write_zst(b: &[u8], path: &Path) -> Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, zstd::bulk::compress(b, 3)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// A whole tier-1 tree, for replaying search strategies offline
/// (python/minions_t1tree.py reads it), zstd-compressed. Little-endian:
///
/// - header: `b"T1TREE01"`, then u32 nodes, visits done, log entries,
///   commitments, trace entries; then the root's real state
///   (`encode_state`) as u32 length + bytes.
/// - per node (48 bytes; nodes in creation order, so a node's children are
///   the later nodes naming it as parent, in the order found): u32 parent
///   (`u32::MAX` for the root), sink in the parent's lattice, found (its
///   order among its siblings, 1-based), found visit (the parent's visit
///   that found it), visits, attack-complete and attack-and-move-complete
///   lattice nodes, flags (1 terminal, 2 widening given up), then f64
///   value sum (for its own mover), f32 terminal value (NaN unless
///   terminal), u32 its own lattice's node count.
/// - visit logs: u32 offsets (nodes + 1), then (u32 search visit number,
///   f32 value for the node's mover) entries; the first is its creation.
/// - commitments of each node's turn (its sink's key in the parent's
///   lattice): u32 offsets, then (u8 variable, u8 choice) pairs.
/// - partial values of the descent that found it: u32 offsets, then (u32
///   commitments made, f32 kid value for the parent's mover).
pub fn save_tree(t: &Tier1, path: &Path) -> Result<()> {
    use playground_core::Game;
    let mut b: Vec<u8> = Vec::new();
    let nodes = &t.nodes;
    let n_log: usize = nodes.iter().map(|n| n.log.len()).sum();
    let commits: Vec<Vec<(u8, u8)>> = nodes
        .iter()
        .map(|n| {
            if n.parent == crate::lattice::NONE {
                return Vec::new();
            }
            let Some(l) = nodes[n.parent as usize].lattice.as_ref() else {
                return Vec::new();
            };
            let key = &l.nodes[n.sink as usize].key;
            (0..64)
                .filter(|&v| key.mask >> v & 1 == 1)
                .map(|v| (v as u8, key.get(v)))
                .collect()
        })
        .collect();
    let n_commit: usize = commits.iter().map(Vec::len).sum();
    let n_trace: usize = nodes.iter().map(|n| n.trace.len()).sum();
    b.extend_from_slice(b"T1TREE01");
    for x in [
        nodes.len(),
        t.visits_done as usize,
        n_log,
        n_commit,
        n_trace,
    ] {
        b.extend_from_slice(&(x as u32).to_le_bytes());
    }
    let st = crate::game::Minions::encode_state(&nodes[0].state.real_base());
    b.extend_from_slice(&(st.len() as u32).to_le_bytes());
    b.extend_from_slice(&st);
    for n in nodes {
        let flags = u32::from(n.terminal.is_some()) | (u32::from(n.widen_done) << 1);
        for x in [
            n.parent,
            n.sink,
            n.found,
            n.found_visit,
            n.n,
            n.prefix[0],
            n.prefix[1],
            flags,
        ] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b.extend_from_slice(&n.w.to_le_bytes());
        b.extend_from_slice(&n.terminal.unwrap_or(f32::NAN).to_le_bytes());
        let ln = n.lattice.as_ref().map_or(0, |l| l.nodes.len() as u32);
        b.extend_from_slice(&ln.to_le_bytes());
    }
    let mut off = 0u32;
    for n in nodes.iter().map(|n| n.log.len()).chain(std::iter::once(0)) {
        b.extend_from_slice(&off.to_le_bytes());
        off += n as u32;
    }
    for n in nodes {
        for &(g, v) in &n.log {
            b.extend_from_slice(&g.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    let mut off = 0u32;
    for n in commits.iter().map(Vec::len).chain(std::iter::once(0)) {
        b.extend_from_slice(&off.to_le_bytes());
        off += n as u32;
    }
    for c in &commits {
        for &(v, ch) in c {
            b.push(v);
            b.push(ch);
        }
    }
    let mut off = 0u32;
    for n in nodes
        .iter()
        .map(|n| n.trace.len())
        .chain(std::iter::once(0))
    {
        b.extend_from_slice(&off.to_le_bytes());
        off += n as u32;
    }
    for n in nodes {
        for &(d, v) in &n.trace {
            b.extend_from_slice(&u32::from(d).to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    write_zst(&b, path)
}

/// The lattices of tier-1 nodes at most `depth` below the root, for
/// replaying tier-2 descents offline, zstd-compressed. Little-endian: `b"T1LATT02"`, u32
/// tier-1 nodes saved; per saved node: u32 its index in the tree file, u32
/// lattice nodes, u32 kids in all; then its lattice nodes (84 bytes each:
/// u64 key mask, 7 u64 packed choices, u8 kind (0 inner, 1 sink, 2 dead),
/// u8 expanded, u16 kids, f32 sink value for the lattice's mover (NaN if
/// none), u32 direct visits, f64 their value sum); then all their kids in
/// node order (16 bytes each: u8 variable, u8 choice, u8 dead, u8 0, f32 log
/// prior, f32 value for the lattice's mover, u32 its node, `u32::MAX` if not
/// made).
pub fn save_lattices(t: &Tier1, depth: u32, path: &Path) -> Result<()> {
    use crate::lattice::Kind;
    let nodes = &t.nodes;
    let mut d = vec![0u32; nodes.len()];
    for i in 1..nodes.len() {
        d[i] = d[nodes[i].parent as usize] + 1;
    }
    let keep: Vec<usize> = (0..nodes.len())
        .filter(|&i| d[i] <= depth && nodes[i].lattice.is_some())
        .collect();
    let mut b: Vec<u8> = Vec::new();
    b.extend_from_slice(b"T1LATT02");
    b.extend_from_slice(&(keep.len() as u32).to_le_bytes());
    for &i in &keep {
        let l = nodes[i].lattice.as_ref().unwrap();
        b.extend_from_slice(&(i as u32).to_le_bytes());
        b.extend_from_slice(&(l.nodes.len() as u32).to_le_bytes());
        let nk: usize = l.nodes.iter().map(|n| n.kids.len()).sum();
        b.extend_from_slice(&(nk as u32).to_le_bytes());
        for ln in &l.nodes {
            b.extend_from_slice(&ln.key.mask.to_le_bytes());
            for w in &ln.key.packed {
                b.extend_from_slice(&w.to_le_bytes());
            }
            b.push(match ln.kind {
                Kind::Inner => 0,
                Kind::Sink => 1,
                Kind::Dead => 2,
            });
            b.push(u8::from(ln.expanded));
            b.extend_from_slice(&(ln.kids.len() as u16).to_le_bytes());
            b.extend_from_slice(&ln.value.unwrap_or(f32::NAN).to_le_bytes());
            b.extend_from_slice(&ln.n.to_le_bytes());
            b.extend_from_slice(&ln.w.to_le_bytes());
        }
        for ln in &l.nodes {
            for k in &ln.kids {
                b.extend_from_slice(&[k.var, k.choice, u8::from(k.dead), 0]);
                b.extend_from_slice(&k.logp.to_le_bytes());
                b.extend_from_slice(&k.v.to_le_bytes());
                b.extend_from_slice(&k.node.to_le_bytes());
            }
        }
    }
    write_zst(&b, path)
}

/// `PICK_DUMP_KIDS`: one JSON line per position with the root's children
/// after the search -- visits, first and final value for the root's mover,
/// the partial-turn lattice nodes ([`crate::tier1::T1Node::prefix`]) and the
/// turn's commitments as (variable, choice) pairs -- for the analyses of
/// how a tier-1 visit's update relates to the turns sharing its commitments.
fn dump_kids(t: &Tier1, i: usize, path: &std::ffi::OsStr) -> Result<()> {
    static F: Mutex<Option<std::fs::File>> = Mutex::new(None);
    let Some(l) = t.nodes[0].lattice.as_ref() else {
        return Ok(());
    };
    let kids: Vec<serde_json::Value> = t.nodes[0]
        .children
        .iter()
        .map(|&c| {
            let cn = &t.nodes[c as usize];
            let key = &l.nodes[cn.sink as usize].key;
            let commits: Vec<[u32; 2]> = (0..64)
                .filter(|&v| key.mask >> v & 1 == 1)
                .map(|v| [v as u32, u32::from(key.get(v))])
                .collect();
            json!({
                "n": cn.n,
                "v0": cn.log.first().map(|e| 1.0 - e.1),
                "q": 1.0 - cn.q(),
                "terminal": cn.terminal.is_some(),
                "prefix": cn.prefix,
                "c": commits,
            })
        })
        .collect();
    let line = json!({"i": i, "kids": kids});
    let mut f = F.lock().unwrap();
    if f.is_none() {
        *f = Some(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?,
        );
    }
    writeln!(f.as_mut().unwrap(), "{line}")?;
    Ok(())
}

fn pick_one(
    i: usize,
    s0: &StepState,
    lp: &LatticePlay,
    cfg: &PickCfg,
) -> Result<(serde_json::Value, Vec<StepState>)> {
    if let Some(dir) = &cfg.save_trees {
        // Resuming a run: a position whose files are all there is done.
        let done = dir.join(format!("pos_{i:04}.bin.zst")).is_file()
            && (cfg.lattice_depth.is_none()
                || dir.join(format!("pos_{i:04}.lat.bin.zst")).is_file());
        if done {
            return Ok((json!({"i": i, "skip": true, "saved": true}), Vec::new()));
        }
    }
    let real = s0.real_base();
    let start = StepState::begin(&real, salt(cfg.seed, i as u64));
    if start.is_terminal() || crate::lattice::necro_kill(&start).is_ok() {
        return Ok((json!({"i": i, "skip": true}), Vec::new()));
    }
    let mut params = lp.params.clone();
    params.keep_trace |= cfg.save_trees.is_some();
    let mut t = Tier1::new(start, params);
    let t0 = Instant::now();
    let (mut done, mut cps, mut states) = (0u32, Vec::new(), Vec::new());
    for &c in &cfg.checkpoints {
        if c > done {
            t.run_inflight(lp.eval.as_ref(), c - done, lp.inflight)?;
            done = c;
        }
        let Some(b) = t.best_child() else {
            continue;
        };
        let nd = &t.nodes[b as usize];
        states.push(nd.state.clone());
        cps.push(json!({
            "visits": c,
            "visits_done": t.visits_done,
            "expand_rows": t.stats.expand_rows,
            "value_rows": t.stats.value_rows,
            "widenings": t.stats.widenings,
            "aborted": t.stats.widen_early_aborted,
            "options_chosen": t.stats.options_chosen,
            "reused": t.stats.widen_reused,
            "secs": t0.elapsed().as_secs_f64(),
            "key": format!("{:016x}", state_key(&nd.state)),
            "n": nd.n,
            "q": 1.0 - nd.q(),
            "terminal": nd.terminal.map(|v| 1.0 - v),
            "root_q": t.root_value(),
            "children": t.nodes[0].children.len(),
            "theta_dc": t.root_sib_theta_dc(),
            "escape_mult_end": t.root_escape_mult(),
            "escape_mult_mean": if t.stats.escape_mult_n > 0 {
                t.stats.escape_mult_sum / t.stats.escape_mult_n as f64
            } else {
                1.0
            },
            "theta_dc_mean": if t.stats.escape_mult_n > 0 {
                t.stats.theta_dc_sum / t.stats.escape_mult_n as f64
            } else {
                0.0
            },
        }));
    }
    let (found, settled) = found_and_settled(&t);
    if let Some(dir) = &cfg.save_trees {
        save_tree(&t, &dir.join(format!("pos_{i:04}.bin.zst")))?;
        if let Some(d) = cfg.lattice_depth {
            save_lattices(&t, d, &dir.join(format!("pos_{i:04}.lat.bin.zst")))?;
        }
    }
    if let Some(path) = std::env::var_os("PICK_DUMP_KIDS") {
        dump_kids(&t, i, &path)?;
    }
    let line = json!({
        "i": i,
        "turn": real.turn,
        "checkpoints": cps,
        "found_visit": found,
        "settled_visit": settled,
    });
    Ok((line, states))
}

/// Pick mode: one JSON line per position to `out`, the positions the picks
/// lead to (deduplicated) to the pool `refs`.
pub fn pick(
    positions: &[StepState],
    lp: &LatticePlay,
    cfg: &PickCfg,
    out: &Path,
    refs: &Path,
) -> Result<()> {
    let end = (cfg.first + cfg.count).min(positions.len());
    let next = AtomicUsize::new(cfg.first);
    let lines = Mutex::new(Vec::new());
    let reached = Mutex::new(HashMap::new());
    let t0 = Instant::now();
    std::thread::scope(|sc| -> Result<()> {
        let hs: Vec<_> = (0..cfg.threads.max(1))
            .map(|_| {
                sc.spawn(|| -> Result<()> {
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        if i >= end {
                            return Ok(());
                        }
                        let (line, states) = pick_one(i, &positions[i], lp, cfg)?;
                        let mut r = reached.lock().unwrap();
                        for s in states {
                            r.entry(state_key(&s)).or_insert(s);
                        }
                        drop(r);
                        let mut l = lines.lock().unwrap();
                        l.push((i, line));
                        if l.len() % 50 == 0 {
                            eprintln!(
                                "  {} of {} positions, {:.0}s",
                                l.len(),
                                end - cfg.first,
                                t0.elapsed().as_secs_f64()
                            );
                        }
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().expect("pick thread")?;
        }
        Ok(())
    })?;
    let mut lines = lines.into_inner().unwrap();
    lines.sort_by_key(|e| e.0);
    let mut f = std::io::BufWriter::new(std::fs::File::create(out)?);
    for (_, l) in &lines {
        writeln!(f, "{l}")?;
    }
    f.flush()?;
    crate::tier1::flush_widen_dump();
    let mut r: Vec<(u64, StepState)> = reached.into_inner().unwrap().into_iter().collect();
    r.sort_by_key(|e| e.0);
    let states: Vec<StepState> = r.into_iter().map(|e| e.1).collect();
    crate::latgen::save_pool(refs, &states)?;
    eprintln!(
        "picked {} positions in {:.0}s; {} distinct positions reached -> {}",
        lines.len(),
        t0.elapsed().as_secs_f64(),
        states.len(),
        refs.display()
    );
    Ok(())
}

/// The value, for the side that just moved, of position `s` (the other side
/// to move): terminal, an immediate necromancer kill, or the most-visited
/// reply's value after a full search; also the search's mean (1 - root value).
fn reference_one(s: &StepState, lp: &LatticePlay, seed: u64) -> Result<serde_json::Value> {
    let key = state_key(s);
    let start = StepState::begin(&s.real_base(), salt(seed, key));
    if start.is_terminal() {
        let v = 1.0 - start.terminal_value();
        return Ok(
            json!({"key": format!("{key:016x}"), "value": v, "mean": v, "kind": "terminal"}),
        );
    }
    if let Ok(end) = crate::lattice::necro_kill(&start) {
        let v = end.terminal_value();
        return Ok(
            json!({"key": format!("{key:016x}"), "value": v, "mean": v, "kind": "necro_kill"}),
        );
    }
    let mut t = Tier1::new(start, lp.params.clone());
    t.run_inflight(lp.eval.as_ref(), lp.n1, lp.inflight)?;
    let mean = 1.0 - t.root_value();
    let (value, n) = match t.best_child() {
        Some(b) => {
            let nd = &t.nodes[b as usize];
            (nd.terminal.map_or(nd.q(), f64::from), nd.n)
        }
        None => (mean, 0),
    };
    Ok(json!({
        "key": format!("{key:016x}"),
        "value": value,
        "mean": mean,
        "n_best": n,
        "children": t.nodes[0].children.len(),
        "kind": "search",
    }))
}

/// Reference mode: score every position in `positions` not yet in `cache`
/// (JSON lines keyed by position), appending to it.
pub fn reference(
    positions: &[StepState],
    lp: &LatticePlay,
    threads: usize,
    seed: u64,
    cache: &Path,
) -> Result<()> {
    let have: HashSet<String> = std::fs::read_to_string(cache)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter_map(|v| v["key"].as_str().map(str::to_string))
        .collect();
    let mut seen = HashSet::new();
    let todo: Vec<&StepState> = positions
        .iter()
        .filter(|s| {
            let k = format!("{:016x}", state_key(s));
            !have.contains(&k) && seen.insert(k)
        })
        .collect();
    eprintln!(
        "reference: {} positions to score ({} cached)",
        todo.len(),
        have.len()
    );
    let f = Mutex::new(std::io::BufWriter::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(cache)?,
    ));
    let next = AtomicUsize::new(0);
    let t0 = Instant::now();
    std::thread::scope(|sc| -> Result<()> {
        let hs: Vec<_> = (0..threads.max(1))
            .map(|_| {
                sc.spawn(|| -> Result<()> {
                    loop {
                        let i = next.fetch_add(1, Relaxed);
                        if i >= todo.len() {
                            return Ok(());
                        }
                        let line = reference_one(todo[i], lp, seed)?;
                        let mut f = f.lock().unwrap();
                        writeln!(f, "{line}")?;
                        if (i + 1) % 50 == 0 {
                            f.flush()?;
                            eprintln!(
                                "  {} of {} references, {:.0}s",
                                i + 1,
                                todo.len(),
                                t0.elapsed().as_secs_f64()
                            );
                        }
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().expect("reference thread")?;
        }
        Ok(())
    })?;
    f.into_inner().unwrap().flush()?;
    eprintln!(
        "scored {} positions in {:.0}s",
        todo.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::MinionsState;
    use crate::lattice::tests::HashLatticeEval;
    use crate::tier1::T1Params;

    #[test]
    #[ignore]
    fn save_tree_hash() {
        // Writes $PICK_TREE_TEST (default: the temp dir) for the Python
        // reader's own check (python/minions_t1tree.py).
        let s = StepState::begin(&MinionsState::with_bid(0), 7);
        let p = T1Params {
            pw_c: 16.0,
            pw_alpha: 0.5,
            keep_trace: true,
            ..T1Params::default()
        };
        let mut t = Tier1::new(s, p);
        t.run_inflight(&HashLatticeEval, 500, 8).unwrap();
        let path = std::env::var_os("PICK_TREE_TEST")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("t1tree_test.bin"));
        save_tree(&t, &path).unwrap();
        let traced = t.nodes.iter().filter(|n| !n.trace.is_empty()).count();
        assert!(
            traced > t.nodes.len() / 2,
            "{traced} of {} traced",
            t.nodes.len()
        );
    }
}

/// A saved tree's parents and turn commitments ([`save_tree`]'s layout).
pub struct SavedTree {
    pub parent: Vec<u32>,
    pub commits: Vec<Vec<(u8, u8)>>,
}

pub fn read_saved_tree(path: &Path) -> Result<SavedTree> {
    let b = zstd::stream::decode_all(std::fs::File::open(path)?)?;
    anyhow::ensure!(b.len() > 32 && &b[..8] == b"T1TREE01", "not a saved tree");
    let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let (nodes, n_log, n_commit) = (u(8) as usize, u(16) as usize, u(20) as usize);
    let mut o = 32 + u(28) as usize;
    let parent: Vec<u32> = (0..nodes).map(|i| u(o + 48 * i)).collect();
    o += 48 * nodes + 4 * (nodes + 1) + 8 * n_log;
    let off: Vec<usize> = (0..=nodes).map(|i| u(o + 4 * i) as usize).collect();
    o += 4 * (nodes + 1);
    anyhow::ensure!(off[nodes] == n_commit, "commitment offsets");
    let commits = (0..nodes)
        .map(|i| {
            (off[i]..off[i + 1])
                .map(|j| (b[o + 2 * j], b[o + 2 * j + 1]))
                .collect()
        })
        .collect();
    Ok(SavedTree { parent, commits })
}

/// `deep-states`: for each saved tree in `dir/trees`, the root and its turns'
/// positions rebuilt from the saved commitments ([`crate::lattice::Lattice::reach`],
/// no net calls), valued by tier 1 with their trunk images, to `out`:
/// per tree u32 position, u32 rows, u32 trunk length; per row u32 tree node
/// (0 = the root), f32 value for the position's mover (NaN: not rebuilt or
/// terminal), then the trunk image (f16; zeros when missing).
/// `deep-positions` (2026-11-14, policy repeatability): per saved tree, a line `i root_hash` then, per root turn
/// rebuilt from its commitments, `node:hash:hex` (hash of the whole encoded position as LATGEN_ROOT_DUMP's; hex of
/// its cell and unit-state bytes). No net calls.
pub fn dump_root_positions(dir: &Path, positions: &[StepState], seed: u64, out: &Path) -> Result<()> {
    use crate::lattice::{Key, Kind, Lattice};
    use playground_core::Game;
    use std::hash::{Hash, Hasher};
    use std::io::Write;
    let h = |s: &crate::game::MinionsState| {
        let mut x = std::collections::hash_map::DefaultHasher::new();
        crate::game::Minions::encode_state(s).hash(&mut x);
        x.finish()
    };
    let n = crate::map::NUM_CELLS;
    let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
    for (i, p) in positions.iter().enumerate() {
        let f = dir.join(format!("trees/pos_{i:04}.bin.zst"));
        if !f.is_file() {
            continue;
        }
        let tree = read_saved_tree(&f)?;
        let start = StepState::begin(&p.real_base(), salt(seed, i as u64));
        let mut l = Lattice::new(start.clone())?;
        write!(w, "{i} {:016x}", h(&start.real_base()))?;
        for (c, &par) in tree.parent.iter().enumerate() {
            if par != 0 || c == 0 {
                continue;
            }
            let mut key = Key::default();
            for &(v, ch) in &tree.commits[c] {
                key = key.set(v as usize, ch);
            }
            if let Some(k) = l.reach(key)? {
                let nd = &l.nodes[k as usize];
                if nd.kind == Kind::Sink && !nd.terminal {
                    let real = nd.state().real_base();
                    let b = crate::game::Minions::encode_state(&real);
                    write!(w, " {c}:{:016x}:", h(&real))?;
                    for x in &b[..2 * n] {
                        write!(w, "{x:02x}")?;
                    }
                }
            }
        }
        writeln!(w)?;
    }
    Ok(())
}

pub fn dump_root_states(
    dir: &Path,
    positions: &[StepState],
    seed: u64,
    eval: &dyn crate::lattice::LatticeEval,
    out: &Path,
    threads: usize,
) -> Result<()> {
    use crate::lattice::{Key, Kind, Lattice};
    let files: Vec<usize> = (0..positions.len())
        .filter(|i| dir.join(format!("trees/pos_{i:04}.bin.zst")).is_file())
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let w = std::sync::Mutex::new(std::io::BufWriter::new(std::fs::File::create(out)?));
    let (rebuilt, missed) = (
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    );
    std::thread::scope(|sc| -> Result<()> {
        let hs: Vec<_> = (0..threads.max(1))
            .map(|_| {
                sc.spawn(|| -> Result<()> {
                    use std::io::Write;
                    use std::sync::atomic::Ordering::Relaxed;
                    loop {
                        let j = next.fetch_add(1, Relaxed);
                        let Some(&i) = files.get(j) else {
                            return Ok(());
                        };
                        let tree = read_saved_tree(&dir.join(format!("trees/pos_{i:04}.bin.zst")))?;
                        let start =
                            StepState::begin(&positions[i].real_base(), salt(seed, i as u64));
                        let mut l = Lattice::new(start.clone())?;
                        let mut rows: Vec<(u32, Option<StepState>)> = vec![(0, Some(start))];
                        for (c, &p) in tree.parent.iter().enumerate() {
                            if p != 0 || c == 0 {
                                continue;
                            }
                            let mut key = Key::default();
                            for &(v, ch) in &tree.commits[c] {
                                key = key.set(v as usize, ch);
                            }
                            let st = match l.reach(key)? {
                                Some(n)
                                    if l.nodes[n as usize].kind == Kind::Sink
                                        && !l.nodes[n as usize].terminal =>
                                {
                                    rebuilt.fetch_add(1, Relaxed);
                                    Some(l.nodes[n as usize].state().clone())
                                }
                                _ => {
                                    missed.fetch_add(1, Relaxed);
                                    None
                                }
                            };
                            rows.push((c as u32, st));
                        }
                        let live: Vec<&StepState> =
                            rows.iter().filter_map(|r| r.1.as_ref()).collect();
                        let mut outs = Vec::with_capacity(live.len());
                        for ch in live.chunks(2048) {
                            outs.extend(eval.both(&[], ch)?.1);
                        }
                        let tl = outs
                            .iter()
                            .find_map(|o| o.trunk.as_ref().map(|t| t.len()))
                            .unwrap_or(0);
                        let mut b: Vec<u8> = Vec::new();
                        for x in [i as u32, rows.len() as u32, tl as u32] {
                            b.extend_from_slice(&x.to_le_bytes());
                        }
                        let mut it = outs.into_iter();
                        for (c, st) in &rows {
                            b.extend_from_slice(&c.to_le_bytes());
                            let o = st.as_ref().map(|_| it.next().expect("one value per state"));
                            b.extend_from_slice(
                                &o.as_ref().map_or(f32::NAN, |o| o.v).to_le_bytes(),
                            );
                            match o.as_ref().and_then(|o| o.trunk.as_ref()) {
                                Some(t) if t.len() == tl => {
                                    for x in t.iter() {
                                        b.extend_from_slice(&x.to_bits().to_le_bytes());
                                    }
                                }
                                _ => b.extend(std::iter::repeat(0u8).take(2 * tl)),
                            }
                        }
                        w.lock().unwrap().write_all(&b)?;
                        eprintln!("  deep-states: position {i}: {} rows", rows.len());
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().expect("deep-states thread")?;
        }
        Ok(())
    })?;
    use std::io::Write;
    w.lock().unwrap().flush()?;
    eprintln!(
        "deep-states: {} trees, {} turns rebuilt, {} not",
        files.len(),
        rebuilt.load(std::sync::atomic::Ordering::Relaxed),
        missed.load(std::sync::atomic::Ordering::Relaxed)
    );
    Ok(())
}
