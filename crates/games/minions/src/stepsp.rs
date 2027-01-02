//! Self-play for the best-first step search: games are exploration, and the
//! training data is every search node descended into at least `min_visits`
//! times, labelled with its backed-up value.
//!
//! Record layout ([`REC_BYTES`] bytes, little endian), after a 16-byte chunk
//! header `b"MSTP", version u32, count u32, rec_bytes u32`:
//!
//! | off | type | field |
//! |---|---|---|
//! | 0 | u8 | active count |
//! | 1 | u8 | stage (0 fates, 1 moves, 2 spawns) |
//! | 2 | u16 | descents (saturating) |
//! | 4 | f32 | target: backed-up value for the mover |
//! | 8 | f32 | static value at creation |
//! | 12 | u16 | turn |
//! | 14 | u16 | reserved |
//! | 16 | u16 × 96 | active sparse indices (`plane * 49 + cell`) |
//! | 208 | f32 × 16 | scalars |

use std::cmp::{Ordering as CmpOrdering, Reverse};
use std::collections::HashMap;
use std::env;
use std::io::Write;
use std::iter::once;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, scope as thread_scope};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Error, Result};
use playground_core::{Game, Outcome};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};

use crate::bfs::{Evaluator, Params, SearchStats, Tree};
use crate::bitboard::Bb;
use crate::cgt::EvMode;
use crate::game::{Minions, MinionsMove, MinionsState, BID_MAX, BID_MIN, MAX_TURNS, PHASE_ATTACK};
use crate::latgen::{
    apply_generaling_bid_handicap, init_generaling_match_state, lattice_bid_on_map_cap,
    parse_necro_mix, pick_best_generaling_bid, pick_ordinal, sample_necro_mix_for_wave,
    sample_p2w_from_probs, NecroMixRegime,
};
use crate::lattice::{
    necro_kill, set_nnue_walk_tl, set_spawn_inherit_tl, ExpandReq, Kind, Lattice, LatticeEval, Need,
};
use crate::lattice_ui::{board_hex, turn_label, turn_label_node};
use crate::map::{generate_random_map, StandardMap, DEFAULT_GRAVEYARD_BB, STANDARD_MAPS};
use crate::multiboard::{MatchState, B_MAX};
use crate::selfplay::random_opening_on_map;
use crate::spells::MAX_SPELLS_WAVE;
use crate::steps::{
    attack_part, exact_sat_fallback_count, finish_moves_fail_count, set_dp_tl, set_no_handoff_tl,
    turn_actions, Stage, StepState, View, MAX_ACTIVE, N_SCALARS, N_SCALARS_S16,
};
use crate::tier1::{
    effective_menu_visits, eval_generaling_bid_values, set_t1_nnue_tl, GeneralingEval, SpecialTurn,
    T1Params, Tier1, TwoStageConfig,
};
use crate::turn::{realize, TurnSpec};
use crate::units::{
    asym4_kw_vs_rg_roster, classic_roster, sample_roster, sample_roster_for_wave, NecroSpec,
    RosterKind, RosterRef, NECRO_BASIC, NECRO_CATALOG_WAVE3,
};

pub const REC_BYTES_S16: usize = 16 + 2 * MAX_ACTIVE + 4 * N_SCALARS_S16; // 272 at 7x7
pub const REC_BYTES: usize = 16 + 2 * MAX_ACTIVE + 4 * N_SCALARS; // 296 at 7x7
static DEAD_SHOWN: AtomicU64 = AtomicU64::new(0);
pub const VERSION: u32 = 1;

#[derive(Clone, Debug)]
pub struct Config {
    pub workers: usize,
    pub params: Params,
    /// Leaf expansions per move.
    pub expansions: u64,
    /// Wall-clock cap per move, seconds (0 = none).
    pub move_secs: f64,
    pub min_visits: u32,
    pub temp: f32,
    pub dirichlet_alpha: f32,
    pub dirichlet_eps: f32,
    pub opening_max: u32,
    pub opening_decay: f32,
    /// Search with Descent ([`Tree::descent_wave`], `params.heads` descents in
    /// flight) instead of best-first.
    pub descent: bool,
    /// Walk each turn with [`Tree::pick_ordinal`] (ordinal distribution +
    /// completed action selection) instead of descents with temperature and
    /// Dirichlet noise.
    pub ordinal: bool,
    /// Keep each eligible node (and terminal) as a record with this
    /// probability: the trees produce far more records than the learner can
    /// take, so a uniform sample spreads a generation over more games.
    pub record_frac: f64,
    /// Sampling weight exponent on visits (see `record_nodes`).
    pub record_alpha: f64,
    /// Stop once this many records are written. Shared-tree self-play
    /// instead stops once `target_records / record_frac` nodes were eligible
    /// and writes exactly this many of them.
    pub target_records: u64,
    pub chunk_records: usize,
    pub seed: u64,
    /// Games sharing one search tree (with one worker); 1 = a tree per game.
    pub games: usize,
    /// Save each shared tree here ([`crate::tree_save`]).
    pub save_trees: Option<PathBuf>,
    /// Non-zero: the self-play trees only choose positions. Each sampled one
    /// gets its own best-first search of this many expansions at the end of
    /// the generation ([`resample`], the eval procedure), whose root value
    /// is the record's target.
    pub resample_expansions: u64,
    pub resample_heads: usize,
    pub resample_threads: usize,
    /// Search the sampled positions with [`crate::two_tier`] (the budget is
    /// still `resample_expansions` step expansions) instead of best-first.
    pub resample_two_tier: Option<crate::two_tier::TwoTierParams>,
}

/// A sampled position waiting for its own search ([`Config::resample_expansions`]).
struct Pending {
    state: StepState,
    /// A terminal's value needs no search.
    terminal: Option<f32>,
}

/// Shared-tree batches started, numbering the saved trees.
static BATCH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn encode_record(v: &View, target: f32, prior: f32, visits: u32, out: &mut Vec<u8>) {
    let mut act = Vec::with_capacity(MAX_ACTIVE);
    let mut sc = [0f32; N_SCALARS];
    v.features(&mut act, &mut sc);
    let start = out.len();
    out.push(act.len().min(MAX_ACTIVE) as u8);
    out.push(match v.stage {
        Stage::Fates => 0,
        Stage::Moves => 1,
        Stage::Spawns => 2,
        Stage::Terminal | Stage::PickNecro => 3,
        Stage::EndDurations => 4,
        Stage::CardSettlement => 5,
        Stage::PostCombatBoard => 6,
        Stage::CombatSpells => 7,
        Stage::PostMoves => 8,
        Stage::PostPortal => 9,
    });
    out.extend_from_slice(&(visits.min(u16::MAX as u32) as u16).to_le_bytes());
    out.extend_from_slice(&target.to_le_bytes());
    out.extend_from_slice(&prior.to_le_bytes());
    out.extend_from_slice(&v.board.virtual_turn().to_le_bytes());
    // Game outcome for this record's mover, patched in at game end
    // (`Writer::finish_game`): see [`outcome_code`]. 0 = unknown.
    out.extend_from_slice(&0u16.to_le_bytes());
    for i in 0..MAX_ACTIVE {
        let x = act.get(i).copied().unwrap_or(0);
        out.extend_from_slice(&x.to_le_bytes());
    }
    for x in sc {
        out.extend_from_slice(&x.to_le_bytes());
    }
    debug_assert_eq!(out.len() - start, REC_BYTES);
}

/// Byte offset of the outcome field in a record.
pub const OUTCOME_AT: usize = 14;

/// The outcome field: bits 0-1 the result for the record's mover (1 loss,
/// 2 draw, 3 win; 0 unknown), bits 2-15 the turns from the record's turn to
/// the end of the game.
pub fn outcome_code(mover: u8, winner: u8, turn: u16, end_turn: u16) -> u16 {
    let r = match winner {
        3 => 2,
        w if w == mover + 1 => 3,
        1 | 2 => 1,
        _ => 0,
    };
    if r == 0 {
        return 0;
    }
    r | (end_turn.saturating_sub(turn).min(0x3fff) << 2)
}

struct Writer {
    dir: PathBuf,
    tag: String,
    seq: u32,
    buf: Vec<u8>,
    n: usize,
    per_chunk: usize,
    /// This game's records so far, held until its outcome is known, with
    /// each record's real mover (0 = first player).
    game: Vec<u8>,
    movers: Vec<u8>,
    /// Keep every record in memory until [`Writer::finish_held`] (shared-tree
    /// self-play, which trims a generation to an exact count).
    hold: bool,
    /// With resampling: the sampled positions, searched and encoded at the end.
    pending: Option<Vec<Pending>>,
}

impl Writer {
    /// Records already encoded (by [`encode_record`]), with their movers.
    fn push_encoded(&mut self, recs: &[u8], movers: &[u8]) {
        self.game.extend_from_slice(recs);
        self.movers.extend_from_slice(movers);
    }

    /// Stamp the held records with the game's result (`winner` as in
    /// `MinionsState`, 0 = unfinished) and queue them for writing.
    fn finish_game(&mut self, winner: u8, end_turn: u16) -> anyhow::Result<()> {
        let game = std::mem::take(&mut self.game);
        for (i, rec) in game.chunks_exact(REC_BYTES).enumerate() {
            let at = self.buf.len();
            self.buf.extend_from_slice(rec);
            let turn = u16::from_le_bytes([rec[12], rec[13]]);
            let code = outcome_code(self.movers[i], winner, turn, end_turn);
            self.buf[at + OUTCOME_AT..at + OUTCOME_AT + 2].copy_from_slice(&code.to_le_bytes());
            self.n += 1;
            if !self.hold && self.n >= self.per_chunk {
                self.flush()?;
            }
        }
        self.movers.clear();
        Ok(())
    }

    /// Write a uniform sample of `keep` of the held records (all of them if
    /// there are fewer), in the order they were made, as chunks. Returns how
    /// many were written.
    fn finish_held(
        &mut self,
        keep: usize,
        rng: &mut rand_chacha::ChaCha8Rng,
    ) -> anyhow::Result<usize> {
        let all = std::mem::take(&mut self.buf);
        let n = all.len() / REC_BYTES;
        let mut idx: Vec<usize> = if n > keep {
            rand::seq::index::sample(rng, n, keep).into_vec()
        } else {
            (0..n).collect()
        };
        idx.sort_unstable();
        self.n = 0;
        for &i in &idx {
            self.buf
                .extend_from_slice(&all[i * REC_BYTES..(i + 1) * REC_BYTES]);
            self.n += 1;
            if self.n >= self.per_chunk {
                self.flush()?;
            }
        }
        self.flush()?;
        Ok(idx.len())
    }

    fn flush(&mut self) -> anyhow::Result<()> {
        if self.n == 0 {
            return Ok(());
        }
        let name = format!("chunk_{}_{:05}.bin", self.tag, self.seq);
        let tmp = self.dir.join(format!(".{name}.tmp"));
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(b"MSTP")?;
        f.write_all(&VERSION.to_le_bytes())?;
        f.write_all(&(self.n as u32).to_le_bytes())?;
        f.write_all(&(REC_BYTES as u32).to_le_bytes())?;
        f.write_all(&self.buf)?;
        drop(f);
        std::fs::rename(&tmp, self.dir.join(&name))?;
        self.seq += 1;
        self.buf.clear();
        self.n = 0;
        Ok(())
    }
}

#[derive(Default)]
pub struct Counters {
    pub games: AtomicU64,
    pub moves: AtomicU64,
    pub records: AtomicU64,
    /// Nodes eligible for recording (visited, or distinct terminals) so far.
    pub eligible: AtomicU64,
    /// Records written after trimming (shared-tree self-play).
    pub written: AtomicU64,
    pub expansions: AtomicU64,
    pub evals: AtomicU64,
    pub dead: AtomicU64,
    pub nodes_at_move: AtomicU64,
    pub search_ns: AtomicU64,
    pub eval_ns: AtomicU64,
    pub expand_ns: AtomicU64,
    pub select_ns: AtomicU64,
    pub backup_ns: AtomicU64,
    pub decisive: AtomicU64,
    pub turns: AtomicU64,
    pub stuck: AtomicU64,
    pub starved: AtomicU64,
    pub walk_ns: AtomicU64,
    /// Main-thread wait for the group in flight (see `SearchStats::wait_ns`).
    pub wait_ns: AtomicU64,
    pub take_ns: AtomicU64,
    pub land_ns: AtomicU64,
    /// Shared-tree work between rounds (thread-ns): snapshot, records,
    /// retain, and freeing the old tree (on a background thread).
    pub between_ns: [AtomicU64; 4],
    /// Starting bids, indexed from `BID_MIN`.
    pub bids: [AtomicU64; (crate::game::BID_MAX - crate::game::BID_MIN + 1) as usize],
}

impl Counters {
    fn add_stats(&self, s: &SearchStats) {
        self.expansions.fetch_add(s.expansions, Ordering::Relaxed);
        self.evals.fetch_add(s.evals, Ordering::Relaxed);
        self.dead.fetch_add(s.dead, Ordering::Relaxed);
        self.eval_ns.fetch_add(s.eval_ns, Ordering::Relaxed);
        self.expand_ns.fetch_add(s.expand_ns, Ordering::Relaxed);
        self.select_ns.fetch_add(s.select_ns, Ordering::Relaxed);
        self.backup_ns.fetch_add(s.backup_ns, Ordering::Relaxed);
        self.wait_ns.fetch_add(s.wait_ns, Ordering::Relaxed);
        self.take_ns.fetch_add(s.take_ns, Ordering::Relaxed);
        self.land_ns.fetch_add(s.land_ns, Ordering::Relaxed);
    }
}

/// Record the nodes of `tree` outside the subtree of `keep` (all nodes when
/// `keep` is `None`): every node with at least `min_visits` descents, and
/// every terminal node once per distinct position (many step orders reach
/// the same end). Each is kept with probability `frac * w / mean(w)` (capped
/// at 1), `w = max(visits, 1)^alpha`, so the expected count stays `frac` of
/// the eligible nodes while well-visited nodes are favoured (`alpha = 0` is
/// uniform).
/// Which nodes lie in `keep`'s subtrees.
pub(crate) fn inside_mask(tree: &Tree, keep: &[u32]) -> Vec<bool> {
    let mut inside = vec![false; tree.nodes.len()];
    // Children are always created after their parent, so one forward pass
    // marks the kept subtrees.
    for &k in keep {
        inside[k as usize] = true;
    }
    if let Some(&lo) = keep.iter().min() {
        for i in (lo as usize + 1)..tree.nodes.len() {
            let p = tree.nodes[i].parent;
            if p != u32::MAX && inside[p as usize] {
                inside[i] = true;
            }
        }
    }
    inside
}

fn record_nodes(
    tree: &Tree,
    keep: &[u32],
    min_visits: u32,
    frac: f64,
    alpha: f64,
    rng: &mut rand_chacha::ChaCha8Rng,
    w: &mut Writer,
) -> anyhow::Result<(u64, u64)> {
    use rand::Rng;
    let inside = inside_mask(tree, keep);
    let mut cand: Vec<u32> = tree
        .trained_nodes(min_visits)
        .into_iter()
        .filter(|&id| !inside[id as usize])
        .collect();
    let mut seen = std::collections::HashSet::new();
    for id in tree.terminal_nodes() {
        if !inside[id as usize] && seen.insert(tree.state_of(id).base.key()) {
            cand.push(id);
        }
    }
    let weight = |id: u32| f64::from(tree.nodes[id as usize].visits.max(1)).powf(alpha);
    let mean = if cand.is_empty() {
        1.0
    } else {
        cand.iter().map(|&id| weight(id)).sum::<f64>() / cand.len() as f64
    };
    // Forced steps are sampled like any node but do not count toward the
    // generation's eligible-node target: they are a quarter of the nodes and
    // over half of the visited ones (each inherits its parent's descents), so
    // counting them would end self-play at about half the moves.
    let eligible = cand.iter().filter(|&&id| !tree.is_forced(id)).count() as u64;
    let picked: Vec<u32> = cand
        .into_iter()
        .filter(|&id| frac >= 1.0 || rng.gen::<f64>() < frac * weight(id) / mean)
        .collect();
    if let Some(pending) = w.pending.as_mut() {
        for &id in &picked {
            let nd = &tree.nodes[id as usize];
            pending.push(Pending {
                state: tree.created_state(id),
                terminal: (nd.kind == 2).then_some(nd.value),
            });
        }
        return Ok((picked.len() as u64, eligible));
    }
    // Encoding (a state replay or copy, its view) in parallel over slices,
    // appended in order: the same bytes as one thread pushing each record.
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = picked.len().div_ceil(threads).max(1);
    let parts: Vec<(Vec<u8>, Vec<u8>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = picked
            .chunks(per)
            .map(|ids| {
                sc.spawn(move || {
                    let (mut recs, mut movers) = (Vec::new(), Vec::with_capacity(ids.len()));
                    for &id in ids {
                        let nd = &tree.nodes[id as usize];
                        // The view the node's prior was evaluated on, and the
                        // one search evaluates: before its expansion collapsed
                        // forced steps (e.g. the enemy necromancer's "spare"
                        // that starts nearly every turn) into the stored state.
                        let st = tree.created_state(id);
                        encode_record(&st.view(), nd.value, nd.prior, nd.visits, &mut recs);
                        movers.push(u8::from(st.flipped));
                    }
                    (recs, movers)
                })
            })
            .collect();
        hs.into_iter()
            .map(|h| h.join().expect("record encoder"))
            .collect()
    });
    for (recs, movers) in &parts {
        w.push_encoded(recs, movers);
    }
    Ok((picked.len() as u64, eligible))
}

fn play_game(
    cfg: &Config,
    eval: &dyn Evaluator,
    rng: &mut rand_chacha::ChaCha8Rng,
    w: &mut Writer,
    c: &Counters,
    stop: &AtomicBool,
) -> anyhow::Result<()> {
    use rand::Rng;
    let salt: u64 = rng.gen();
    // The standard opening starts at the net's own bid, so the game itself is
    // the only source of randomness.
    let start = if cfg.opening_max == 0 {
        let b = bid(eval, salt)?;
        c.bids[(b - crate::game::BID_MIN) as usize].fetch_add(1, Ordering::Relaxed);
        crate::game::MinionsState::with_bid(b)
    } else {
        crate::selfplay::random_opening(cfg.opening_max, cfg.opening_decay, rng).0
    };
    let mut tree = Tree::new(StepState::begin(&start, salt), cfg.params.clone(), eval)?;
    let mut turns = 0u64;
    while !tree.root.is_terminal() && !tree.is_solved() {
        if stop.load(Ordering::Relaxed) {
            return w.finish_game(0, 0);
        }
        let t = Instant::now();
        let before = tree.stats.expansions;
        let mut starved = 0;
        if cfg.descent && cfg.params.threads > 1 {
            // One tree with the whole machine: GPU and CPU overlapped.
            let (budget, secs) = (cfg.expansions, cfg.move_secs);
            tree.descent_run(eval, cfg.params.heads, &mut |tr| {
                tr.stats.expansions - before >= budget
                    || secs > 0.0 && t.elapsed().as_secs_f64() > secs
            })?;
        }
        while !(cfg.descent && cfg.params.threads > 1)
            && tree.stats.expansions - before < cfg.expansions
        {
            if cfg.move_secs > 0.0 && t.elapsed().as_secs_f64() > cfg.move_secs {
                break;
            }
            let got = if cfg.descent {
                tree.descent_wave(eval, cfg.params.heads)?
            } else {
                tree.iterate(eval)?
            };
            if got == 0 {
                break;
            }
            if cfg.descent {
                continue;
            }
            // The PV runs into decided positions (terminal lines) and the
            // candidate pool dries up: stop rather than trickle tiny batches.
            if got * 4 < cfg.params.heads {
                starved += 1;
                if starved >= 8 {
                    c.starved.fetch_add(1, Ordering::Relaxed);
                    break;
                }
            } else {
                starved = 0;
            }
        }
        tree.clear_descents();
        crate::steps::prof::flush();
        c.search_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if t.elapsed().as_secs_f64() > 10.0 {
            let st = &tree.stats;
            eprintln!(
                "slow move {:.1}s: iters {} expansions {} evals {} dead {} terminal-leaves {} nodes {} | select {:.1}s expand {:.1}s eval {:.1}s backup {:.1}s | turn {} units {}",
                t.elapsed().as_secs_f64(), st.iterations, st.expansions, st.evals, st.dead, st.terminal_leaves, tree.nodes.len(),
                st.select_ns as f64 * 1e-9, st.expand_ns as f64 * 1e-9, st.eval_ns as f64 * 1e-9, st.backup_ns as f64 * 1e-9,
                tree.root.base.turn, tree.root.friends.len() + tree.root.enemies.len(),
            );
        }
        c.nodes_at_move
            .fetch_add(tree.nodes.len() as u64, Ordering::Relaxed);
        let tp = Instant::now();
        let next = walk_turn(&mut tree, 0, cfg, eval, rng, c)?;
        c.walk_ns
            .fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let Some(next) = next else { break };
        let (rec, _) = record_nodes(
            &tree,
            &[next],
            cfg.min_visits,
            cfg.record_frac,
            cfg.record_alpha,
            rng,
            w,
        )?;
        c.records.fetch_add(rec, Ordering::Relaxed);
        c.add_stats(&tree.stats);
        tree = tree.reroot(next);
        c.moves.fetch_add(1, Ordering::Relaxed);
        turns += 1;
    }
    let (rec, _) = record_nodes(
        &tree,
        &[],
        cfg.min_visits,
        cfg.record_frac,
        cfg.record_alpha,
        rng,
        w,
    )?;
    let end = tree.root.real_base();
    w.finish_game(end.winner, end.virtual_turn())?;
    c.records.fetch_add(rec, Ordering::Relaxed);
    c.add_stats(&tree.stats);
    c.games.fetch_add(1, Ordering::Relaxed);
    c.turns.fetch_add(turns, Ordering::Relaxed);
    if tree.root.is_terminal() && tree.root.base.winner != 3 {
        c.decisive.fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}

/// Play one whole turn from `from`: steps until the move passes or the game
/// ends; the node reached, or `None` if the walk got stuck. A pick that
/// lands on a dead end is backed out of: expanding it marks it dead, and the
/// walk resumes from its parent.
fn walk_turn(
    tree: &mut Tree,
    from: u32,
    cfg: &Config,
    eval: &dyn Evaluator,
    rng: &mut rand_chacha::ChaCha8Rng,
    c: &Counters,
) -> anyhow::Result<Option<u32>> {
    let tp = Instant::now();
    let (mut walk_exp, mut walk_steps) = (0u32, 0u32);
    let mut n = from;
    let next = loop {
        walk_steps += 1;
        if tree.kind(n) == 0 {
            walk_exp += 1;
        }
        tree.ensure_expanded(n, eval)?;
        if tree.kind(n) == 3
            && std::env::var("STEPS_DEBUG_DEAD").is_ok()
            && DEAD_SHOWN.fetch_add(1, Ordering::Relaxed) < 6
        {
            eprintln!("dead in walk: {}", tree.state_of(n).debug_dead());
        }
        if tree.kind(n) == 3 {
            if n == from {
                break None;
            }
            n = tree.nodes[n as usize].parent;
            continue;
        }
        let pick = if cfg.ordinal {
            tree.pick_ordinal(n, rng)
        } else {
            tree.pick_child(n, cfg.temp, (cfg.dirichlet_alpha, cfg.dirichlet_eps), rng)
        };
        let Some(ch) = pick else {
            break None;
        };
        if tree.nodes[ch as usize].flip || tree.kind(ch) == 2 {
            break Some(ch);
        }
        n = ch;
    };
    if next.is_none() {
        c.stuck.fetch_add(1, Ordering::Relaxed);
    }
    if tp.elapsed().as_secs_f64() > 5.0 {
        eprintln!(
            "slow walk {:.1}s: {walk_steps} steps, {walk_exp} single expansions, turn {}",
            tp.elapsed().as_secs_f64(),
            tree.state_of(from).base.turn
        );
    }
    Ok(next)
}

/// `cfg.games` games from the same start, searched in one shared tree: each
/// round the descents are spread over the games' positions (games at the
/// same position share them), then every game plays one turn from its own
/// position. Afterwards only the subtrees under the games' new positions are
/// kept; everything else is recorded with its final values, as a rerooting
/// does for one game. Outcomes are left unknown in the records (they are
/// shared between games).
fn play_shared(
    cfg: &Config,
    eval: &dyn Evaluator,
    rng: &mut rand_chacha::ChaCha8Rng,
    w: &mut Writer,
    c: &Counters,
    stop: &AtomicBool,
) -> anyhow::Result<()> {
    use rand::Rng;
    let salt: u64 = rng.gen();
    let start = if cfg.opening_max == 0 {
        let b = bid(eval, salt)?;
        c.bids[(b - crate::game::BID_MIN) as usize].fetch_add(1, Ordering::Relaxed);
        crate::game::MinionsState::with_bid(b)
    } else {
        crate::selfplay::random_opening(cfg.opening_max, cfg.opening_decay, rng).0
    };
    let mut tree = Tree::new(StepState::begin(&start, salt), cfg.params.clone(), eval)?;
    let mut saver = match &cfg.save_trees {
        Some(dir) => Some(crate::tree_save::TreeSaver::new(
            dir,
            BATCH.fetch_add(1, Ordering::Relaxed),
            cfg.games.max(1),
            &start,
            salt,
            cfg.params.power,
        )?),
        None => None,
    };
    let mut mv = 0usize;
    // Each game's position, or None once it is over. Random openings
    // (`opening_max` > 0): every game starts from its own, as one more root
    // of the forest; otherwise all start at the standard opening (node 0).
    let mut games: Vec<Option<u32>> = vec![Some(0); cfg.games.max(1)];
    if cfg.opening_max != 0 {
        for (g, pos) in games.iter_mut().enumerate().skip(1) {
            let s = crate::selfplay::random_opening(cfg.opening_max, cfg.opening_decay, rng).0;
            *pos = Some(tree.add_root(StepState::begin(&s, salt ^ g as u64), eval)?);
        }
    }
    let mut turns = vec![0u64; games.len()];
    let over = |tree: &Tree, n: u32| {
        let nd = &tree.nodes[n as usize];
        nd.kind == 2 || nd.kind == 3 || nd.resolved
    };
    loop {
        for g in games.iter_mut() {
            if g.is_some_and(|n| over(&tree, n)) {
                *g = None;
            }
        }
        let mut at: Vec<u32> = games.iter().flatten().copied().collect();
        at.sort_unstable();
        at.dedup();
        // The generation ends once enough nodes were eligible, mid-game: the
        // subtrees under the games still going are recorded as they stand.
        // (Visit weighting caps some keep probabilities at 1, so the sample
        // can fall short of the target even with the oversampling.)
        let enough = c.eligible.load(Ordering::Relaxed) >= eligible_target(cfg)
            && c.records.load(Ordering::Relaxed) >= cfg.target_records;
        if at.is_empty() || enough || stop.load(Ordering::Relaxed) {
            if !at.is_empty() {
                let (rec, elig) = record_nodes(
                    &tree,
                    &[],
                    cfg.min_visits,
                    oversampled(cfg.record_frac),
                    cfg.record_alpha,
                    rng,
                    w,
                )?;
                w.finish_game(0, 0)?;
                c.records.fetch_add(rec, Ordering::Relaxed);
                c.eligible.fetch_add(elig, Ordering::Relaxed);
                c.add_stats(&tree.stats);
            }
            if enough {
                stop.store(true, Ordering::Relaxed);
            }
            if let Some(s) = saver.take() {
                let why = if at.is_empty() {
                    "games over"
                } else if enough {
                    "enough records"
                } else {
                    "stopped"
                };
                s.finish(&tree, why)?;
            }
            break;
        }
        let t = Instant::now();
        let before = tree.stats.expansions;
        tree.set_starts(&at);
        let (budget, secs) = (cfg.expansions, cfg.move_secs);
        tree.descent_run(eval, cfg.params.heads, &mut |tr| {
            tr.stats.expansions - before >= budget || secs > 0.0 && t.elapsed().as_secs_f64() > secs
        })?;
        tree.clear_descents();
        crate::steps::prof::flush();
        c.search_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        c.nodes_at_move
            .fetch_add(tree.nodes.len() as u64, Ordering::Relaxed);
        let tp = Instant::now();
        let froms = games.clone();
        for (g, pos) in games.iter_mut().enumerate() {
            let Some(n) = *pos else { continue };
            *pos = walk_turn(&mut tree, n, cfg, eval, rng, c)?;
            c.moves.fetch_add(1, Ordering::Relaxed);
            turns[g] += 1;
            if pos.is_none() {
                finished(c, &turns[g], None);
            }
        }
        c.walk_ns
            .fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let tb = Instant::now();
        if let Some(s) = saver.as_mut() {
            let moved: Vec<_> = froms
                .iter()
                .enumerate()
                .filter_map(|(g, from)| from.map(|f| (g, f, games[g])))
                .collect();
            s.snapshot(&tree, &format!("r{mv:03}.bin"), &moved)?;
        }
        c.between_ns[0].fetch_add(tb.elapsed().as_nanos() as u64, Ordering::Relaxed);
        mv += 1;
        // Games that just ended are counted; their positions are not kept.
        let mut keep = Vec::new();
        for (g, pos) in games.iter_mut().enumerate() {
            if let Some(n) = *pos {
                if over(&tree, n) {
                    finished(c, &turns[g], Some(&tree.state_of(n)));
                    *pos = None;
                } else {
                    keep.push(n);
                }
            }
        }
        keep.sort_unstable();
        keep.dedup();
        let tb = Instant::now();
        let (rec, elig) = record_nodes(
            &tree,
            &keep,
            cfg.min_visits,
            oversampled(cfg.record_frac),
            cfg.record_alpha,
            rng,
            w,
        )?;
        w.finish_game(0, 0)?;
        c.records.fetch_add(rec, Ordering::Relaxed);
        c.eligible.fetch_add(elig, Ordering::Relaxed);
        c.add_stats(&tree.stats);
        c.between_ns[1].fetch_add(tb.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let tb = Instant::now();
        let (t2, map) = tree.retain(&keep);
        if let Some(s) = saver.as_mut() {
            s.retained(&tree, &keep, &map);
        }
        c.between_ns[2].fetch_add(tb.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // Freeing millions of node states takes a while; the next round
        // does not wait for it.
        let old = std::mem::replace(&mut tree, t2);
        std::thread::spawn(move || {
            let tb = Instant::now();
            drop(old);
            BETWEEN_DROP_NS.fetch_add(tb.elapsed().as_nanos() as u64, Ordering::Relaxed);
        });
        for pos in games.iter_mut() {
            if let Some(n) = pos {
                *n = map[*n as usize];
            }
        }
    }
    Ok(())
}

/// Time spent freeing old trees in the background (see [`play_shared`]).
static BETWEEN_DROP_NS: AtomicU64 = AtomicU64::new(0);

/// Shared-tree self-play samples this much more than `record_frac` and then
/// trims the generation to exactly `target_records` ([`Writer::finish_held`]).
const OVERSAMPLE: f64 = 1.25;

fn oversampled(frac: f64) -> f64 {
    if frac < 1.0 {
        (frac * OVERSAMPLE).min(1.0)
    } else {
        frac
    }
}

/// Eligible nodes after which shared-tree self-play stops: `record_frac` of
/// them is the target.
fn eligible_target(cfg: &Config) -> u64 {
    (cfg.target_records as f64 / cfg.record_frac.min(1.0)).ceil() as u64
}

/// Count one finished game of [`play_shared`] (`end`: its final position,
/// `None` if its walk got stuck).
fn finished(c: &Counters, turns: &u64, end: Option<&StepState>) {
    c.games.fetch_add(1, Ordering::Relaxed);
    c.turns.fetch_add(*turns, Ordering::Relaxed);
    if let Some(e) = end {
        if e.is_terminal() && e.base.winner != 3 {
            c.decisive.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Run `cfg.workers` self-play threads until `cfg.target_records` are written.
pub fn run(cfg: Config, eval: Arc<dyn Evaluator>, out: &Path) -> anyhow::Result<()> {
    if std::env::var("STEPS_EXACT_DUP").is_ok() {
        let _ = crate::steps::EXACT_DUP.set(Default::default());
    }
    std::fs::create_dir_all(out)?;
    let c = Arc::new(Counters::default());
    let stop = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::new();
    for wi in 0..cfg.workers {
        let (cfg, eval, c, stop, out) = (
            cfg.clone(),
            eval.clone(),
            c.clone(),
            stop.clone(),
            out.to_path_buf(),
        );
        handles.push(std::thread::spawn(move || -> anyhow::Result<()> {
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(
                cfg.seed ^ (wi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            let mut w = Writer {
                dir: out,
                tag: format!("s{}w{}", cfg.seed, wi),
                seq: 0,
                buf: Vec::new(),
                n: 0,
                per_chunk: cfg.chunk_records,
                game: Vec::new(),
                movers: Vec::new(),
                hold: cfg.games > 1,
                pending: (cfg.resample_expansions > 0).then(Vec::new),
            };
            while !stop.load(Ordering::Relaxed) {
                if cfg.games > 1 {
                    play_shared(&cfg, eval.as_ref(), &mut rng, &mut w, &c, &stop)?;
                } else {
                    play_game(&cfg, eval.as_ref(), &mut rng, &mut w, &c, &stop)?;
                }
                if cfg.games <= 1 && c.records.load(Ordering::Relaxed) >= cfg.target_records {
                    stop.store(true, Ordering::Relaxed);
                }
            }
            if let Some(mut pending) = w.pending.take() {
                // Trim to the generation's count first: only kept positions
                // are searched.
                if w.hold && pending.len() > cfg.target_records as usize {
                    let mut idx = rand::seq::index::sample(
                        &mut rng,
                        pending.len(),
                        cfg.target_records as usize,
                    )
                    .into_vec();
                    idx.sort_unstable();
                    let mut keep = vec![false; pending.len()];
                    idx.iter().for_each(|&i| keep[i] = true);
                    let mut k = keep.into_iter();
                    pending.retain(|_| k.next().unwrap());
                }
                let (recs, movers) = resample(&cfg, eval.as_ref(), &pending)?;
                w.push_encoded(&recs, &movers);
                w.finish_game(0, 0)?;
            }
            if w.hold {
                let n = w.finish_held(cfg.target_records as usize, &mut rng)?;
                c.written.fetch_add(n as u64, Ordering::Relaxed);
                return Ok(());
            }
            w.flush()
        }));
    }
    let t0 = Instant::now();
    let mut last = (Instant::now(), 0u64, 0u64, 0u64, 0u64);
    while !handles.iter().all(|h| h.is_finished()) {
        std::thread::sleep(std::time::Duration::from_millis(500));
        if last.0.elapsed().as_secs() >= 60 {
            let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
            let dt = last.0.elapsed().as_secs_f64();
            let (e, v, r, m) = (g(&c.expansions), g(&c.evals), g(&c.records), g(&c.moves));
            let tot =
                (g(&c.select_ns) + g(&c.expand_ns) + g(&c.eval_ns) + g(&c.backup_ns)).max(1) as f64;
            println!(
                "[{:.0}s] games {} moves {} ({:.2}/s) | expansions {:.0}/s evals {:.0}/s | records {} ({:.0}/s) | dead {} | nodes/move {:.0} | select {:.0}% expand {:.0}% eval {:.0}% backup {:.0}% | decisive {} stuck {} starved {} avg turns {:.1} | search {:.0}s walk {:.0}s",
                t0.elapsed().as_secs_f64(),
                g(&c.games),
                m,
                (m - last.4) as f64 / dt,
                (e - last.1) as f64 / dt,
                (v - last.2) as f64 / dt,
                r,
                (r - last.3) as f64 / dt,
                g(&c.dead),
                g(&c.nodes_at_move) as f64 / m.max(1) as f64,
                100.0 * g(&c.select_ns) as f64 / tot,
                100.0 * g(&c.expand_ns) as f64 / tot,
                100.0 * g(&c.eval_ns) as f64 / tot,
                100.0 * g(&c.backup_ns) as f64 / tot,
                g(&c.decisive),
                g(&c.stuck),
                g(&c.starved),
                g(&c.turns) as f64 / g(&c.games).max(1) as f64,
                g(&c.search_ns) as f64 * 1e-9,
                g(&c.walk_ns) as f64 * 1e-9,
            );
            let x = &crate::steps::EXACT_STATS;
            println!(
                "  exact search: found {} impossible {} out-of-budget {} (deadline {}) | {:.0} thread-s",
                g(&x[0]),
                g(&x[1]),
                g(&x[2]),
                g(&crate::steps::DEADLINE_HITS),
                g(&x[3]) as f64 * 1e-9
            );
            let z = &crate::steps::EXACT_OUTCOME;
            println!(
                "  exact by outcome: found {:.0}s {:.0} nodes/call, impossible {:.0}s {:.0} nodes/call, out-of-budget {:.0}s | repeated queries {}",
                g(&z[0][0]) as f64 * 1e-9, g(&z[0][1]) as f64 / g(&x[0]).max(1) as f64,
                g(&z[1][0]) as f64 * 1e-9, g(&z[1][1]) as f64 / g(&x[1]).max(1) as f64,
                g(&z[2][0]) as f64 * 1e-9, g(&z[3][0])
            );
            let pr: Vec<String> = crate::steps::prof::NAMES
                .iter()
                .zip(crate::steps::prof::TOTAL.iter())
                .map(|(n, t)| format!("{n} {:.0}s", g(t) as f64 * 1e-9))
                .collect();
            println!("  profile (thread-s, nested): {}", pr.join(", "));
            let lz = &crate::steps::LAZY_STATS;
            if g(&lz[0]) > 0 {
                println!(
                    "  lazy witnesses: offered {} resolved {} dead {}",
                    g(&lz[0]),
                    g(&lz[1]),
                    g(&lz[2])
                );
            }
            let b = &c.between_ns;
            println!(
                "  between rounds (s): snapshot {:.1}, records {:.1}, retain {:.1}, free old tree {:.1} (background)",
                g(&b[0]) as f64 * 1e-9,
                g(&b[1]) as f64 * 1e-9,
                g(&b[2]) as f64 * 1e-9,
                g(&BETWEEN_DROP_NS) as f64 * 1e-9
            );
            let ep = &crate::bfs::EVAL_PROF;
            println!(
                "  evaluator (s): featurize {:.1}, wait for values {:.1}, in ONNX calls {:.1} (runners summed); main thread waited {:.1} for groups",
                g(&ep[0]) as f64 * 1e-9,
                g(&ep[1]) as f64 * 1e-9,
                g(&ep[2]) as f64 * 1e-9,
                g(&c.wait_ns) as f64 * 1e-9
            );
            println!(
                "  main thread (s): select {:.1}, take states {:.1}, wait for groups {:.1}, land {:.1}, backup {:.1}",
                g(&c.select_ns) as f64 * 1e-9,
                g(&c.take_ns) as f64 * 1e-9,
                g(&c.wait_ns) as f64 * 1e-9,
                g(&c.land_ns) as f64 * 1e-9,
                g(&c.backup_ns) as f64 * 1e-9
            );
            let y = &crate::steps::EXACT_SITES;
            println!(
                "  exact by site: fates {} calls {:.0}s, moves {} calls {:.0}s, complete {} calls {:.0}s",
                g(&y[0][0]), g(&y[0][1]) as f64 * 1e-9,
                g(&y[1][0]), g(&y[1][1]) as f64 * 1e-9,
                g(&y[2][0]), g(&y[2][1]) as f64 * 1e-9
            );
            last = (Instant::now(), e, v, r, m);
        }
    }
    for h in handles {
        h.join().map_err(|_| anyhow::anyhow!("worker panicked"))??;
    }
    if cfg.games > 1 {
        println!(
            "done: {} records ({} sampled from {} eligible nodes), {} games finished",
            c.written.load(Ordering::Relaxed),
            c.records.load(Ordering::Relaxed),
            c.eligible.load(Ordering::Relaxed),
            c.games.load(Ordering::Relaxed)
        );
    } else {
        println!(
            "done: {} records, {} games",
            c.records.load(Ordering::Relaxed),
            c.games.load(Ordering::Relaxed)
        );
    }
    let bids: Vec<String> = (c.bids.iter().zip(crate::game::BID_MIN..))
        .filter_map(|(n, b)| {
            let n = n.load(Ordering::Relaxed);
            (n > 0).then(|| format!("{b}:{n}"))
        })
        .collect();
    if !bids.is_empty() {
        println!("bids: {}", bids.join(" "));
    }
    Ok(())
}

/// Play one turn greedily: at every step, evaluate all options with `eval`
/// and take the best for the mover. Returns the position after the turn.
pub fn greedy_turn(
    real: &crate::game::MinionsState,
    eval: &dyn Evaluator,
    salt: u64,
) -> anyhow::Result<crate::game::MinionsState> {
    let mut s = StepState::begin(real, salt);
    let f0 = s.flipped;
    let start_stage = s.stage;
    while !s.is_terminal()
        && s.flipped == f0
        && !(start_stage == Stage::PickNecro && s.stage != Stage::PickNecro)
    {
        let opts = s.options();
        if opts.is_empty() {
            anyhow::bail!("dead end in a greedy turn");
        }
        if opts.len() == 1 {
            s.apply(opts[0]);
            continue;
        }
        let kids: Vec<StepState> = opts.iter().map(|&v| s.child(v)).collect();
        let live: Vec<usize> = (0..kids.len())
            .filter(|&i| !kids[i].is_terminal())
            .collect();
        let views: Vec<View> = live.iter().map(|&i| kids[i].view()).collect();
        let vals = if views.is_empty() {
            Vec::new()
        } else {
            eval.eval(&views)?
        };
        let mut q = vec![0f32; kids.len()];
        for (j, &i) in live.iter().enumerate() {
            q[i] = vals[j];
        }
        for (i, k) in kids.iter().enumerate() {
            if k.is_terminal() {
                q[i] = k.terminal_value();
            }
            if k.flipped != f0 {
                q[i] = 1.0 - q[i]; // the child is the opponent's to move
            }
        }
        // Best first; under lazy witnesses an option may defer its check
        // to the child, which can turn out a dead end: take the best child
        // whose check succeeds.
        let mut order: Vec<usize> = (0..kids.len()).collect();
        order.sort_by(|&a, &b| q[b].total_cmp(&q[a]));
        let mut kids: Vec<Option<StepState>> = kids.into_iter().map(Some).collect();
        let mut next = None;
        for i in order {
            let mut k = kids[i].take().expect("kid");
            if k.resolve_pending() {
                next = Some(k);
                break;
            }
        }
        s = next.ok_or_else(|| anyhow::anyhow!("every option of a greedy step is a dead end"))?;
    }
    Ok(s.real_base())
}

/// `n` uniformly random turns from `base` (preserving its map, roster, and `avail`),
/// resampled while they end the game.
pub fn short_opening_from(base: &MinionsState, n: u32, rng: &mut ChaCha8Rng) -> MinionsState {
    loop {
        let mut s = base.clone().with_turn_cap(0);
        for _ in 0..n {
            if Minions::outcome(&s).is_terminal() {
                break;
            }
            let spec = TurnSpec::random_playout(&s, rng);
            s = realize(&s, &spec).next;
        }
        if !Minions::outcome(&s).is_terminal() {
            return s.with_turn_cap(MAX_TURNS);
        }
    }
}

/// `n` uniformly random turns from `(graveyards, water)` with `handicap`
/// dollars to blue, resampled while they end the game.
pub fn short_opening_on_map(
    n: u32,
    handicap: i16,
    graveyards: Bb,
    water: Bb,
    rng: &mut ChaCha8Rng,
) -> MinionsState {
    let base = MinionsState::with_map_and_bid(handicap, graveyards, water);
    short_opening_from(&base, n, rng)
}

/// `n` uniformly random turns from the standard start with `handicap`
/// dollars to blue, resampled while they end the game: a match's short,
/// distinct opening.
pub fn short_opening(n: u32, handicap: i16, rng: &mut ChaCha8Rng) -> MinionsState {
    short_opening_on_map(n, handicap, DEFAULT_GRAVEYARD_BB, 0, rng)
}

/// `n` net-sampled opening turns starting from `base` (preserving its map, roster, and `avail`).
pub fn sampled_opening_from(
    base: &MinionsState,
    n: u32,
    eval: &dyn LatticeEval,
    rng: &mut ChaCha8Rng,
) -> Result<MinionsState> {
    'again: loop {
        let mut s = StepState::begin(&base.clone().with_turn_cap(0), rng.gen());
        for _ in 0..n {
            let mut lat = Lattice::new(s.clone())?;
            lat.use_match_equity = eval.use_match_equity_wrapper();
            if lat.terminal.is_some() {
                continue 'again;
            }
            let mut at = 0u32;
            loop {
                match lat.nodes[at as usize].kind {
                    Kind::Sink => break,
                    Kind::Dead => at = 0,
                    Kind::Inner => {
                        if let Some(Need::Expand(e)) = lat.ensure_expanded(at)? {
                            let (slots, node) = lat.request(e);
                            let req = ExpandReq {
                                root: &lat.start,
                                node,
                                slots: &slots,
                                trunk: lat.trunk.clone(),
                            };
                            let out = eval.expand(&[req])?.pop().expect("one output");
                            lat.feed_expand(e, &out);
                        }
                        let nd = &lat.nodes[at as usize];
                        if nd.kind != Kind::Inner {
                            continue;
                        }
                        let mut vars: Vec<u8> =
                            nd.kids.iter().filter(|k| !k.dead).map(|k| k.var).collect();
                        vars.dedup();
                        let var = vars[rng.gen_range(0..vars.len())];
                        let idx: Vec<usize> = (0..nd.kids.len())
                            .filter(|&i| nd.kids[i].var == var && !nd.kids[i].dead)
                            .collect();
                        let vals: Vec<f32> = idx.iter().map(|&i| nd.kids[i].v).collect();
                        let k = idx[pick_ordinal(&vals, rng)];
                        at = lat.child(at, k)?;
                    }
                }
            }
            s = lat.nodes[at as usize].state().clone();
            if s.is_terminal() {
                continue 'again;
            }
        }
        return Ok(s.real_base().with_turn_cap(MAX_TURNS));
    }
}

/// `n` turns from `(graveyards, water)` at `handicap`, each one tier-2 descent
/// of `eval`'s lattice with a random variable order and each choice drawn
/// by the ordinal rule over the net's values (self-play's opening sampler):
/// plausible turns, distinct per pair. Resampled while the game ends.
pub fn sampled_opening_on_map(
    n: u32,
    handicap: i16,
    graveyards: Bb,
    water: Bb,
    eval: &dyn LatticeEval,
    rng: &mut ChaCha8Rng,
) -> Result<MinionsState> {
    let base = MinionsState::with_map_and_bid(handicap, graveyards, water);
    sampled_opening_from(&base, n, eval, rng)
}

/// `n` turns from the standard start at `handicap` via [`sampled_opening_on_map`].
pub fn sampled_opening(
    n: u32,
    handicap: i16,
    eval: &dyn LatticeEval,
    rng: &mut ChaCha8Rng,
) -> Result<MinionsState> {
    sampled_opening_on_map(n, handicap, DEFAULT_GRAVEYARD_BB, 0, eval, rng)
}

/// `s` with `x` dollars added: to blue (the second player) if positive, to
/// yellow if negative. The adjudication window restarts from here.
pub fn with_money_bid(s: &crate::game::MinionsState, x: i16) -> crate::game::MinionsState {
    let mut t = s.clone();
    let side = if x >= 0 { 1 } else { 0 };
    t.money[side] = t.money[side].saturating_add(x.unsigned_abs());
    t.prime_nw_hist();
    t
}

/// Bids range over this many dollars either way.
pub const EVEN_BID_MAX: i16 = 30;

fn strip_spells_for_blind_player(s: &MinionsState) -> MinionsState {
    let mut stripped = s.clone();
    stripped.spells_enabled = false;
    stripped.spells = None;
    stripped
}

/// A player's [`even_bid_with_val`]: returns `(bid, yellow_value_at_bid)`.
fn player_even_bid_with_val(p: &Player, s: &MinionsState, salt: u64) -> Result<(i16, f32)> {
    match p.lattice.as_ref() {
        Some(l) if l.params.ignore_spells && s.spells_enabled => {
            let stripped = strip_spells_for_blind_player(s);
            lattice_even_bid_with_val(l.eval.as_ref(), &stripped, salt)
        }
        Some(l) => lattice_even_bid_with_val(l.eval.as_ref(), s, salt),
        None => even_bid_with_val(p.eval.as_ref(), s, salt),
    }
}

/// Evaluate yellow's static win probability at `s` under player `p`'s evaluator.
fn player_yellow_value(p: &Player, s: &MinionsState, salt: u64) -> Result<f32> {
    let v = match p.lattice.as_ref() {
        Some(l) if l.params.ignore_spells && s.spells_enabled => {
            let stripped = strip_spells_for_blind_player(s);
            l.eval.value(&[&StepState::begin(&stripped, salt)])?[0]
        }
        Some(l) => l.eval.value(&[&StepState::begin(s, salt)])?[0],
        None => p.eval.eval(&[StepState::begin(s, salt).view()])?[0],
    };
    Ok(if s.side == 0 { v } else { 1.0 - v })
}

/// A player's [`even_bid`]: a lattice player's by its lattice value
/// ([`lattice_even_bid`]; its `eval` is a stale steps-format head).
fn player_even_bid(p: &Player, s: &MinionsState, salt: u64) -> Result<i16> {
    Ok(player_even_bid_with_val(p, s, salt)?.0)
}

/// A player's opening bid on `(graveyards, water)` with explicit `turn_cap` (see [`player_even_bid`]).
fn player_bid_on_map(
    p: &Player,
    graveyards: Bb,
    water: Bb,
    turn_cap: u16,
    salt: u64,
) -> Result<i16> {
    match p.lattice.as_ref() {
        Some(l) => lattice_bid_on_map_cap(l.eval.as_ref(), graveyards, water, turn_cap),
        None => bid_on_map_cap(p.eval.as_ref(), graveyards, water, turn_cap, salt),
    }
}

/// A player's opening bid on the standard map (see [`player_bid_on_map`]).
fn player_bid(p: &Player, salt: u64) -> Result<i16> {
    player_bid_on_map(p, DEFAULT_GRAVEYARD_BB, 0, MAX_TURNS, salt)
}

/// Target yellow value for [`lattice_even_bid`] / [`even_bid`]: `EVEN_BID_TARGET` sets the
/// mover's target `v0` (default `0.5`; e.g. `0.60` compensates for `+0.10` mover-optimism).
pub(crate) fn even_bid_target(side: u8) -> f32 {
    static TARGET: OnceLock<f32> = OnceLock::new();
    let t = *TARGET.get_or_init(|| {
        env::var("EVEN_BID_TARGET")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5)
    });
    if side == 0 {
        t
    } else {
        1.0 - t
    }
}

/// [`lattice_even_bid`] returning both the winning bid `x` and yellow's static value `v_x` at `x`.
pub fn lattice_even_bid_with_val(
    lat: &dyn LatticeEval,
    s: &MinionsState,
    salt: u64,
) -> Result<(i16, f32)> {
    let target = even_bid_target(s.side);
    let yellow = |x: i16| -> Result<f32> {
        let t = with_money_bid(s, x);
        let v = lat.value(&[&StepState::begin(&t, salt)])?[0];
        Ok(if t.side == 0 { v } else { 1.0 - v })
    };
    let (mut lo, mut hi) = (-EVEN_BID_MAX, EVEN_BID_MAX);
    let mut v_lo = yellow(lo)?;
    if v_lo < target {
        return Ok((lo, v_lo));
    }
    let mut v_hi = yellow(hi)?;
    if v_hi >= target {
        return Ok((hi, v_hi));
    }
    while hi - lo > 1 {
        let mid = (lo + hi).div_euclid(2);
        let v_mid = yellow(mid)?;
        if v_mid >= target {
            lo = mid;
            v_lo = v_mid;
        } else {
            hi = mid;
            v_hi = v_mid;
        }
    }
    if (v_lo - target).abs() <= (target - v_hi).abs() {
        Ok((lo, v_lo))
    } else {
        Ok((hi, v_hi))
    }
}

/// [`even_bid`] by the lattice's own tier-1 value (what search reads). The
/// steps-format export in a lattice net dir (`value_sparse.onnx`) is the
/// trunk's own value head, which `--lview` training never updates (tier 1
/// reads the tier-2 head at the root): stale, and blind to money (slope ~0
/// vs 0.09 per dollar here, 2026-10-11). Bids and money probes read this.
pub fn lattice_even_bid(
    lat: &dyn LatticeEval,
    s: &MinionsState,
    salt: u64,
) -> Result<i16> {
    Ok(lattice_even_bid_with_val(lat, s, salt)?.0)
}

/// [`even_bid`] returning both the bid `x` and yellow's static value `v_x` at `x`.
pub fn even_bid_with_val(
    eval: &dyn Evaluator,
    s: &MinionsState,
    salt: u64,
) -> Result<(i16, f32)> {
    let target = even_bid_target(s.side);
    let yellow = |x: i16| -> Result<f32> {
        let t = with_money_bid(s, x);
        let v = eval.eval(&[StepState::begin(&t, salt).view()])?[0];
        Ok(if t.side == 0 { v } else { 1.0 - v })
    };
    if env::var_os("BID_DEBUG").is_some() {
        let mut c = Vec::new();
        for x in (-EVEN_BID_MAX..=EVEN_BID_MAX).step_by(5) {
            c.push(format!("{x}:{:.2}", yellow(x)?));
        }
        eprintln!(
            "yellow value by $ to blue (turn {}, money {:?}): {}",
            s.turn,
            s.money,
            c.join(" ")
        );
    }
    let (mut lo, mut hi) = (-EVEN_BID_MAX, EVEN_BID_MAX);
    let mut v_lo = yellow(lo)?;
    if v_lo < target {
        return Ok((lo, v_lo));
    }
    let mut v_hi = yellow(hi)?;
    if v_hi >= target {
        return Ok((hi, v_hi));
    }
    while hi - lo > 1 {
        let mid = (lo + hi).div_euclid(2);
        let v_mid = yellow(mid)?;
        if v_mid >= target {
            lo = mid;
            v_lo = v_mid;
        } else {
            hi = mid;
            v_hi = v_mid;
        }
    }
    // The closer of the two to even.
    if (v_lo - target).abs() <= (target - v_hi).abs() {
        Ok((lo, v_lo))
    } else {
        Ok((hi, v_hi))
    }
}

/// A side's bid for position `s`: the dollars `x` (to blue if positive, to
/// yellow if negative, on top of the money `s` has) at which its evaluator
/// rates the position even, by binary search on yellow's (decreasing) value.
pub fn even_bid(
    eval: &dyn Evaluator,
    s: &MinionsState,
    salt: u64,
) -> Result<i16> {
    Ok(even_bid_with_val(eval, s, salt)?.0)
}

/// How a net values money: over `positions` openings sampled as matches
/// sample them (`opening_turns` net-sampled turns at `handicap`), yellow's
/// value (by `value`, the tier-1 net) with extra dollars to blue (or yellow,
/// if negative) on top of the position's money; prints the mean curve, the
/// share of positions where it falls monotonically, its slope around 0 and
/// the even bids. A net that prices money: a steep, monotone curve and bids
/// off the +-EVEN_BID_MAX bounds.
pub fn money_probe(
    value: &dyn Evaluator,
    lat: &dyn crate::lattice::LatticeEval,
    positions: u32,
    opening_turns: u32,
    handicap: i16,
    seed: u64,
    turns_left: Option<u16>,
) -> anyhow::Result<()> {
    const GRID: [i16; 9] = [-10, -6, -4, -2, 0, 2, 4, 6, 10];
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let (mut sum, mut mono, mut slopes, mut bids) = ([0f64; 9], 0u32, Vec::new(), Vec::new());
    for i in 0..positions {
        let mut s = sampled_opening(opening_turns, handicap, lat, &mut rng)?;
        // --turns-left: the same position, but the cap that many turns away
        // (turn parity kept, so the side to move is unchanged).
        if let Some(k) = turns_left {
            let mut t = crate::game::MAX_TURNS.saturating_sub(k);
            if t % 2 != s.turn % 2 {
                t = t.saturating_sub(1);
            }
            s.turn = t;
            s.spawn_locked = t == 0;
        }
        let salt = seed ^ u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let ts: Vec<crate::game::MinionsState> =
            GRID.iter().map(|&x| with_money_bid(&s, x)).collect();
        let ss: Vec<StepState> = ts.iter().map(|t| StepState::begin(t, salt)).collect();
        let views: Vec<View> = ss.iter().map(|x| x.view()).collect();
        // MONEY_PROBE_STEPS=1: the old path, the tier-1 net exported as a
        // steps value net (value_sparse.onnx). By default the lattice's own
        // tier-1 value, as search reads it.
        let v = if std::env::var("MONEY_PROBE_STEPS").is_ok_and(|x| x == "1") {
            value.eval(&views)?
        } else {
            lat.value(&ss.iter().collect::<Vec<_>>())?
        };
        let y: Vec<f64> = ts
            .iter()
            .zip(&v)
            .map(|(t, &v)| f64::from(if t.side == 0 { v } else { 1.0 - v }))
            .collect();
        for k in 0..9 {
            sum[k] += y[k];
        }
        if y.windows(2).all(|w| w[1] <= w[0] + 0.005) {
            mono += 1;
        }
        slopes.push((y[2] - y[6]) / 8.0);
        bids.push(f64::from(
            if std::env::var("MONEY_PROBE_STEPS").is_ok_and(|x| x == "1") {
                even_bid(value, &s, salt)?
            } else {
                lattice_even_bid(lat, &s, salt)?
            },
        ));
    }
    let n = f64::from(positions.max(1));
    let curve: Vec<String> = GRID
        .iter()
        .zip(&sum)
        .map(|(x, s)| format!("{x}:{:.3}", s / n))
        .collect();
    let ms = |v: &[f64]| {
        let m = v.iter().sum::<f64>() / v.len().max(1) as f64;
        (
            m,
            (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt(),
        )
    };
    let ((sm, ssd), (bm, bsd)) = (ms(&slopes), ms(&bids));
    let bound = bids
        .iter()
        .filter(|b| b.abs() >= f64::from(EVEN_BID_MAX))
        .count();
    println!(
        "money probe: {positions} positions after {opening_turns} sampled turns at handicap {handicap}{}",
        turns_left.map_or(String::new(), |k| format!(", {k} turns left"))
    );
    println!("  yellow value by $ to blue: {}", curve.join(" "));
    println!(
        "  monotone (falling) in {:.0}% of positions",
        100.0 * f64::from(mono) / n
    );
    println!("  slope -4..+4: {sm:.4} per dollar (sd {ssd:.4})");
    println!("  even bid: mean {bm:.1}, sd {bsd:.1}, at the +-{EVEN_BID_MAX} bound in {bound} of {positions}");
    Ok(())
}

/// A side's bid on `(graveyards, water)` with explicit `turn_cap`: the handicap
/// (money to the second player, `BID_MIN..=BID_MAX`) at which its own evaluator rates
/// the opening even for the first player, found by binary search on the (decreasing)
/// first-player value.
pub fn bid_on_map_cap(
    eval: &dyn Evaluator,
    graveyards: Bb,
    water: Bb,
    turn_cap: u16,
    salt: u64,
) -> Result<i16> {
    let v = |b: i16| -> Result<f32> {
        let s = StepState::begin(
            &MinionsState::with_map_and_bid(b, graveyards, water).with_turn_cap(turn_cap),
            salt,
        );
        Ok(eval.eval(&[s.view()])?[0])
    };
    let (mut lo, mut hi) = (BID_MIN, BID_MAX);
    if v(lo)? < 0.5 {
        return Ok(lo);
    }
    if v(hi)? >= 0.5 {
        return Ok(hi);
    }
    // Invariant: v(lo) >= 0.5 > v(hi).
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if v(mid)? >= 0.5 {
            lo = mid
        } else {
            hi = mid
        }
    }
    Ok(lo)
}

/// A side's bid on `(graveyards, water)` at default `MAX_TURNS`.
pub fn bid_on_map(
    eval: &dyn Evaluator,
    graveyards: Bb,
    water: Bb,
    salt: u64,
) -> Result<i16> {
    bid_on_map_cap(eval, graveyards, water, MAX_TURNS, salt)
}

/// A side's bid on the standard map (see [`bid_on_map`]).
pub fn bid(eval: &dyn Evaluator, salt: u64) -> Result<i16> {
    bid_on_map(eval, DEFAULT_GRAVEYARD_BB, 0, salt)
}

/// A turn chosen by [`search_turn`].
pub struct SearchedTurn {
    /// The real position after the turn.
    pub next: crate::game::MinionsState,
    /// The turn's declaration, for [`crate::steps::turn_actions`].
    pub done: crate::turn::TurnSpec,
    /// The root's backed-up value for the mover.
    pub value: f32,
    pub expansions: u64,
}

/// Best-first iterations on `tree` until `expansions` leaf expansions (or
/// `secs` seconds if positive), the tree is solved, or the candidate pool
/// starves (fewer than a quarter of the heads filled 8 times in a row).
fn search_tree(
    tree: &mut Tree,
    eval: &dyn Evaluator,
    expansions: u64,
    secs: f64,
) -> anyhow::Result<()> {
    let t = Instant::now();
    let mut starved = 0;
    while !tree.is_solved() && tree.stats.expansions < expansions {
        if secs > 0.0 && t.elapsed().as_secs_f64() > secs {
            break;
        }
        let got = tree.iterate(eval)?;
        if got == 0 {
            break;
        }
        if got * 4 < tree.params.heads {
            starved += 1;
            if starved >= 8 {
                break;
            }
        } else {
            starved = 0;
        }
    }
    Ok(())
}

/// The end-of-generation searches of [`Config::resample_expansions`]: every
/// pending position gets a fresh tree searched like [`search_turn`] (best-first,
/// `resample_heads` leaves per iteration) for `resample_expansions`
/// expansions; its root value is the record's target and its static value the
/// prior. Positions run on `resample_threads` threads, which share `eval`'s
/// batching. Returns the records in the positions' order, with their movers.
fn resample(
    cfg: &Config,
    eval: &dyn Evaluator,
    pending: &[Pending],
) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
    let t0 = Instant::now();
    let params = Params {
        heads: cfg.resample_heads.max(1),
        power: cfg.params.power,
        threads: 1,
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    // Two-tier totals: tier-1 descents, tier-2 descents, tier-2 repeats,
    // widenings dropped, root turns, tier-1 nodes, evaluations.
    let tt_stats: [AtomicU64; 7] = Default::default();
    let parts: Vec<anyhow::Result<Vec<(usize, Vec<u8>, u64)>>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..cfg.resample_threads.max(1))
            .map(|_| {
                sc.spawn(|| -> anyhow::Result<Vec<(usize, Vec<u8>, u64)>> {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(p) = pending.get(i) else { break };
                        let (target, prior, exp) = match p.terminal {
                            Some(v) => (v, v, 0),
                            None if cfg.resample_two_tier.is_some() => {
                                let tt = cfg.resample_two_tier.clone().unwrap();
                                let mut s =
                                    crate::two_tier::TwoTier::new(p.state.clone(), tt, eval)?;
                                s.run(eval, cfg.resample_expansions)?;
                                let st = &s.stats;
                                for (a, v) in tt_stats.iter().zip([
                                    st.descents,
                                    st.t2_descents,
                                    st.t2_repeats,
                                    st.widen_dropped,
                                    s.nodes[0].children.len() as u64,
                                    s.nodes.len() as u64,
                                    st.evals,
                                ]) {
                                    a.fetch_add(v, Ordering::Relaxed);
                                }
                                (s.root_value(), s.nodes[0].prior, st.expansions)
                            }
                            None => {
                                let mut tree = Tree::new(p.state.clone(), params.clone(), eval)?;
                                search_tree(&mut tree, eval, cfg.resample_expansions, 0.0)?;
                                (
                                    tree.nodes[0].value,
                                    tree.nodes[0].prior,
                                    tree.stats.expansions,
                                )
                            }
                        };
                        let mut rec = Vec::with_capacity(REC_BYTES);
                        encode_record(
                            &p.state.view(),
                            target,
                            prior,
                            exp.min(u64::from(u32::MAX)) as u32,
                            &mut rec,
                        );
                        out.push((i, rec, exp));
                    }
                    Ok(out)
                })
            })
            .collect();
        hs.into_iter()
            .map(|h| h.join().expect("resample thread"))
            .collect()
    });
    let mut all = Vec::with_capacity(pending.len());
    for p in parts {
        all.extend(p?);
    }
    all.sort_unstable_by_key(|x| x.0);
    let exp: u64 = all.iter().map(|x| x.2).sum();
    let secs = t0.elapsed().as_secs_f64();
    let how = match &cfg.resample_two_tier {
        Some(tt) => format!("two-tier, c {} retries {}", tt.c_uct, tt.retries),
        None => format!("best-first, {} heads", params.heads),
    };
    println!(
        "  resample: {} positions x {} expansions ({how}, {} threads): {:.0}s, {:.0} expansions/s",
        pending.len(),
        cfg.resample_expansions,
        cfg.resample_threads,
        secs,
        exp as f64 / secs.max(1e-9)
    );
    if cfg.resample_two_tier.is_some() {
        let g: Vec<f64> = tt_stats
            .iter()
            .map(|a| a.load(Ordering::Relaxed) as f64 / pending.len().max(1) as f64)
            .collect();
        println!(
            "  two-tier per position: tier-1 descents {:.1}, tier-2 descents {:.1} ({:.1} repeats), widenings dropped {:.2}, root turns {:.1}, tier-1 nodes {:.1}, evals {:.0}",
            g[0], g[1], g[2], g[3], g[4], g[5], g[6]
        );
    }
    let mut recs = Vec::with_capacity(all.len() * REC_BYTES);
    let mut movers = Vec::with_capacity(all.len());
    for (i, rec, _) in all {
        recs.extend_from_slice(&rec);
        movers.push(u8::from(pending[i].state.flipped));
    }
    Ok((recs, movers))
}

/// One turn by search: a fresh tree searched for `expansions` leaf
/// expansions (or `secs` seconds if positive, or until the candidate pool
/// starves), then the principal variation played to the end of the turn.
pub fn search_turn(
    real: &crate::game::MinionsState,
    eval: &dyn Evaluator,
    params: &Params,
    expansions: u64,
    secs: f64,
    salt: u64,
) -> anyhow::Result<SearchedTurn> {
    let mut tree = Tree::new(StepState::begin(real, salt), params.clone(), eval)?;
    search_tree(&mut tree, eval, expansions, secs)?;
    let mut n = 0u32;
    loop {
        tree.ensure_expanded(n, eval)?;
        if tree.kind(n) == 3 {
            anyhow::ensure!(n != 0, "dead root in a search turn");
            n = tree.nodes[n as usize].parent;
            continue;
        }
        let Some(ch) = tree.best_child(n) else {
            let nd = &tree.nodes[n as usize];
            let kinds: Vec<u8> = tree.children(n).map(|c| tree.kind(c)).collect();
            anyhow::bail!(
                "no live child in a search turn: node {n} kind {} nch {} resolved {} comp {} children kinds {kinds:?}\n{}",
                nd.kind,
                nd.nch,
                nd.resolved,
                nd.comp,
                real.render()
            );
        };
        if tree.nodes[ch as usize].flip || tree.kind(ch) == 2 {
            let fin = tree.state_of(ch);
            return Ok(SearchedTurn {
                next: fin.real_base(),
                done: *fin.done(),
                value: tree.nodes[0].value,
                expansions: tree.stats.expansions,
            });
        }
        n = ch;
    }
}

/// One turn by [`crate::two_tier`] search: `expansions` step expansions from
/// the turn's start, then the best turn found played.
pub fn two_tier_turn(
    real: &crate::game::MinionsState,
    eval: &dyn Evaluator,
    params: &crate::two_tier::TwoTierParams,
    expansions: u64,
    salt: u64,
) -> anyhow::Result<SearchedTurn> {
    let mut s = crate::two_tier::TwoTier::new(StepState::begin(real, salt), params.clone(), eval)?;
    s.run(eval, expansions)?;
    let b = s
        .best_child()
        .ok_or_else(|| anyhow::anyhow!("no turn found\n{}", real.render()))?;
    let fin = s.end_state(b);
    Ok(SearchedTurn {
        next: fin.real_base(),
        done: *fin.done(),
        value: s.root_value(),
        expansions: s.stats.expansions,
    })
}

/// How one side plays its turns in a match.
#[derive(Clone)]
pub struct Player {
    pub eval: Arc<dyn Evaluator>,
    /// 0 = greedy (static values only); otherwise [`search_turn`] with this
    /// many expansions per turn.
    pub expansions: u64,
    pub params: Params,
    /// Search with [`crate::two_tier`] (budget `expansions`) instead of
    /// best-first.
    pub two_tier: Option<crate::two_tier::TwoTierParams>,
    /// Play by turn-lattice tier-1 search instead (`eval` then only bids).
    pub lattice: Option<LatticePlay>,
    /// Play the heuristic greedy solver ([`crate::solver::greedy_move`], one
    /// atomic move at a time) instead (`eval` then only bids).
    pub solver: bool,
}

/// A turn-lattice player: `n1` tier-1 visits, `inflight` at a time, then
/// the most visited turn.
#[derive(Clone)]
pub struct LatticePlay {
    pub eval: Arc<dyn crate::lattice::LatticeEval>,
    pub n1: u32,
    pub inflight: usize,
    pub params: crate::tier1::T1Params,
    /// > 0: search this many seconds a turn instead of `n1` visits.
    pub secs: f64,
    /// Play by the cheap two-tier search ([`crate::cheap`]; `eval` then only
    /// gives tier-1 values).
    pub cheap: Option<crate::cheap::CheapCfg>,
}

/// Parse the body of a `t1x=<key>=<value>[,|+...]` player spec into `(key, value)` pairs.
pub fn parse_t1x_pairs(spec: &str) -> Result<Vec<(String, f32)>> {
    let mut kv = Vec::new();
    // `+` also separates them (a match's `--b` list splits on commas).
    for e in spec.split([',', '+']) {
        let (k, v) = e
            .split_once('=')
            .ok_or_else(|| anyhow!("t1x: {e}: want key=value"))?;
        kv.push((k.to_string(), v.parse::<f32>()?));
    }
    Ok(kv)
}

/// Apply parsed `t1x=` `(key, value)` overrides to [`T1Params`].
pub fn apply_t1x(params: &mut T1Params, t1x: &[(String, f32)]) -> Result<()> {
    let has_pw_chance_key = t1x.iter().any(|(k, _)| {
        matches!(k.as_str(), "cch1" | "cch" | "ach1" | "ach2" | "chm")
    });
    for (k, v) in t1x {
        match k.as_str() {
            "wopt" => params.widen_option = *v != 0.0,
            "ww" => params.widen_weight = f64::from(*v),
            "fv" => params.frac_visits = *v as u8,
            "mut" => params.mutant_p = *v,
            "mf" => params.mutant_fast = *v != 0.0,
            "mc" => params.mutant_cap = *v as u32,
            "mgt" => params.mutant_guide_temp = *v,
            "vpnoinh" => params.var_priors_skip_inherit = *v != 0.0,
            "mutd" => params.mutant_p_deep = *v,
            "mutw" => params.mutant_warmup = *v as u32,
            "ftemp" => params.frac_temp = *v,
            "ov1" => params.option_value1 = *v != 0.0,
            "skid" => params.sink_from_kid = *v != 0.0,
            "az" => params.abort_z = *v,
            "as0" => params.abort_s0 = *v,
            "as1" => params.abort_s1 = *v,
            "ab" => params.abort_bias = *v,
            "wthru" => params.option_pw_through = *v != 0.0,
            "rp" => params.reuse_p = *v,
            "inh" => params.t2_inhibit = *v != 0.0,
            "take" => params.t2_take = *v != 0.0,
            "nh" => params.no_handoff = Some(*v != 0.0),
            "dp" => params.dp = Some(*v != 0.0),
            "si" => params.spawn_inherit = Some(*v != 0.0),
            "nw" => params.nnue_walk = Some(*v != 0.0),
            "t1n" => params.t1_nnue = Some(*v != 0.0),
            "wc" => params.widen_cap = *v as u32,
            "vlq" => params.vl_q = *v,
            "ifr" => params.if_ratio = *v,
            "ifm" => params.if_min = *v as u32,
            "wxr" => params.wx_ratio = *v,
            "wxm" => params.wx_min = *v as u32,
            "tail" => params.tail_frac = *v,
            "vls" => params.vl_scale = f64::from(*v),
            "lwc" => params.lattice_wcap = *v as u32,
            "rpar" => params.root_par = *v as u32,
            "plat" => params.par_lattice = *v as u32,
            "frr" => params.fresh_ret = *v != 0.0,
            "fdiv" => params.fresh_div = *v as u32,
            "async" => params.async_eval = *v != 0.0,
            "cb" => params.cb_rows = *v as usize,
            "ap" => params.async_prep = *v as usize,
            "ach" => {
                if has_pw_chance_key || (*v > 0.0 && *v < 1.0) {
                    params.alpha_ch = *v;
                } else {
                    params.async_child = *v != 0.0;
                }
            }
            "wake" => params.wake = *v != 0.0,
            "c2" => params.c2 = *v,
            "t2vp" => params.t2_value_prior_tau = *v,
            "t2pt" => params.t2_puct_temp = *v,
            "t2pc" => params.t2_puct_cool = *v,
            "t2pf" => params.t2_prior_floor = *v,
            "t2vo" => params.t2_var_order = *v as u8,
            "csplit" => params.combat_split = *v != 0.0,
            "t2rs" => params.t2_r_synergy = *v,
            "t2ec" => params.t2_exp_credit = *v as u8,
            "pd" => params.ply_dedup = *v != 0.0,
            "kws" => params.kill_reuse_dead = *v != 0.0,
            "t2si" => params.t2_spawn_buy_eval = *v != 0.0,
            "t2kr" => params.t2_keep_taken_returns = *v != 0.0,
            "cspawns" => params.canon_spawns = *v != 0.0,
            "pdc" => params.pri_denom_cap = f64::from(*v),
            "pkd" => params.pick_margin = *v,
            "rp1" => params.reuse_p1 = *v,
            "rps" => params.reuse_static = *v > 0.0,
            "pwf" => params.pw_final = *v as u32,
            "t2q" => params.t2_q_mode = *v as u8,
            "t2qa" => params.t2_q_alpha = *v,
            "t2fb" => params.t2_feedback = *v > 0.0,
            "bp" => params.backup_p = f64::from(*v),
            "dbp" => params.backup_p_deep = f64::from(*v),
            "bpn" => params.backup_p_min_n = *v as u32,
            "bpns" => params.backup_p_min_n_swap = *v != 0.0,
            "lpt" => params.lp_temp = f64::from(*v),
            "shr" => params.shrink_n0 = f64::from(*v),
            "shrk" => params.shrink_kappa = f64::from(*v),
            "dshr" => params.shrink_n0_deep = f64::from(*v),
            "shrm" => params.shrink_est_min = *v as u32,
            "dc" => params.pw_c_deep = *v,
            "da" => params.pw_alpha_deep = *v,
            "frw" => params.free_root_widen = *v != 0.0,
            "wms" => params.widen_ms_work = *v,
            "ews" => params.early_widen_stop = *v != 0.0,
            "rl" => params.reuse_level = *v as u8,
            "cth" => params.core_thompson = *v != 0.0,
            "fmf" => params.fmut_followup = *v != 0.0,
            "cpool" => params.core_pool = *v != 0.0,
            "cpcs" => params.core_pool_c = *v,
            "cpburst" => params.core_pool_burst = *v as u32,
            "cpew" => params.core_pool_ew = *v,
            "cpew_rel" => params.core_pool_ew_rel = *v,
            "cprcap" => params.core_pool_revisit_cap = *v != 0.0,
            "cpmaxpark" => params.core_pool_max_park = *v as u32,
            "cpbmin" => params.core_pool_burst_min_revisits = *v as u32,
            "cpbscreen" => params.core_pool_burst_screen = *v as u32,
            "cpdmin" => params.core_pool_deep_min = *v as u32,
            "cpbcap" => params.core_pool_burst_cap = *v,
            "cqs" => params.c_qspread = *v,
            "dcflat" => params.pw_c_deep_flat = *v,
            "pwflat" => params.pw_flat_std = *v,
            "pwin" => params.pick_proven_win = *v != 0.0,
            "mfh" => params.mutant_fast_hybrid = *v != 0.0,
            "cbandit" => params.core_bandit = *v != 0.0,
            "ccore" => params.core_c = *v,
            "cpdc" => params.core_pdc = f64::from(*v),
            "e1n" => params.energy_1n = *v,
            "e1nc" => params.energy_1n_core = *v != 0.0,
            "e1nstrict" => params.energy_1n_core_strict = *v != 0.0,
            "srep" => params.sib_reprice = *v != 0.0,
            "sreps" => params.sib_reprice_scale = *v,
            "srepnu" => params.sib_reprice_nu = *v,
            "srepm" => params.sib_reprice_mode = *v as u8,
            "srepcm" => params.sib_reprice_core_min = *v as u32,
            "srepme" => params.sib_reprice_min_evidence = *v as u32,
            "srepb" => params.sib_reprice_beta = *v,
            "srepi" => params.sib_reprice_interior = *v as u8,
            "srepmut" => params.sib_reprice_mut = *v != 0.0,
            "srepek" => params.sib_escape_k = *v,
            "srepemin" => params.sib_escape_min = *v,
            "srepec" => params.sib_escape_const = *v,
            "fp" => params.frontier_p = *v,
            "fsd" => params.frontier_sd = *v,
            "fb" => params.frontier_bias = *v,
            "fbs" => params.frontier_bias_shallow = *v,
            "fcorr" => params.frontier_corr = *v != 0.0,
            "fm" => params.frontier_est_min = *v as u32,
            "fg" => params.frontier_group = *v != 0.0,
            "bs" => {
                params.ts = true;
                params.bs_sd = *v;
            }
            "bsm" => params.bs_m = *v,
            // leaf sd without bs selection (for bsval)
            "bsd" => params.bs_sd = *v,
            "bsval" => params.bs_value = *v != 0.0,
            "bsr" => params.bs_r = *v as u32,
            "bswk" => params.bs_wk = *v,
            "bsg" => params.bs_g = *v,
            "tsa" => params.ts_a = *v,
            "tsb" => params.ts_b = *v,
            "bsn" => {
                params.ts = true;
                params.bs_sd = 0.15;
                params.bs_visit_sd = *v != 0.0;
            }
            "bspk" => params.bs_pick_min = *v as u32,
            "pkm" => params.pick_min_visits = *v as u32,
            "lcb" => params.pick_lcb_c = *v,
            "lcbn" => params.pick_lcb_min_n = v.max(0.0) as u32,
            "tsf" => params.ts_floor_c = *v,
            "tsso" => params.ts_select_only = *v != 0.0,
            "c" => params.c_puct = *v,
            "bsmc" => params.ts_min_children = *v as u32,
            "bsmw" => params.ts_max_widening = *v as u32,
            "cws" => params.cross_world_share = *v != 0.0,
            "cch1" => params.c_ch1 = *v,
            "ach1" => params.alpha_ch1 = *v,
            "cch" => params.c_ch = *v,
            "ach2" => params.alpha_ch = *v,
            "chm" => params.chance_merge = *v != 0.0,
            "chik" => params.pw_init_k = v.max(1.0) as u16,
            "chik2" => params.pw_init_k_deep = v.max(1.0) as u16,
            "smut" => params.spell_settle_mutant = *v != 0.0,
            "emut" => params.end_dur_mutant = *v != 0.0,
            "stbc" => params.spell_tail_bypass_cap = v.max(0.0) as u32,
            "amut" => params.amut = *v != 0.0,
            _ => bail!("t1x: unknown key {k}"),
        }
    }
    Ok(())
}

/// Parse a `t1x=` spec body (e.g. `"bp=16+lcb=0.12+lcbn=15"`) and apply it to [`T1Params`].
pub fn apply_t1x_spec(params: &mut T1Params, spec: &str) -> Result<()> {
    let kv = parse_t1x_pairs(spec)?;
    apply_t1x(params, &kv)
}

/// Match game logs for the data explorer (`steps-match --game-log`): the
/// file, and the current match's two players' names.
static MATCH_LOG: std::sync::OnceLock<
    std::sync::Mutex<(std::io::BufWriter<std::fs::File>, String, String)>,
> = std::sync::OnceLock::new();

/// Log every game of this process's matches to `path` (JSON lines).
pub fn set_match_log(path: &std::path::Path) -> anyhow::Result<()> {
    let f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let _ = MATCH_LOG.set(std::sync::Mutex::new((f, String::new(), String::new())));
    Ok(())
}

/// The players' names in the match log's next games.
pub fn set_match_names(a: &str, b: &str) {
    if let Some(m) = MATCH_LOG.get() {
        let mut g = m.lock().unwrap();
        g.1 = a.to_string();
        g.2 = b.to_string();
    }
}

fn match_logging() -> bool {
    MATCH_LOG.get().is_some()
}

/// `steps-match --shadow`: at every logged turn the player not moving also
/// searches the position (logged as the turn's "shadow"; never played), so
/// the explorer can set the two nets' beliefs side by side.
static MATCH_SHADOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_match_shadow(on: bool) {
    MATCH_SHADOW.store(on, Ordering::Relaxed);
}

/// `steps-match --adv-necro-sel`: enable board-reset advanced Necromancer selection (`s36/k73`).
static MATCH_ADV_NECRO_SEL: AtomicBool = AtomicBool::new(false);

pub fn set_match_adv_necro_sel(on: bool) {
    MATCH_ADV_NECRO_SEL.store(on, Ordering::Relaxed);
}

#[inline]
pub fn match_adv_necro_sel() -> bool {
    MATCH_ADV_NECRO_SEL.load(Ordering::Relaxed)
}

/// `steps-match --spells-wave`: Spell Era wave (`0` = off, `1..=6` = Waves 1..=6; `6` = Full 46).
static MATCH_SPELLS_WAVE: AtomicU8 = AtomicU8::new(0);

pub fn set_match_spells_wave(wave: u8) {
    assert!(
        wave <= MAX_SPELLS_WAVE,
        "steps-match: --spells-wave must be in 0..={MAX_SPELLS_WAVE}, got {wave}"
    );
    MATCH_SPELLS_WAVE.store(wave, Ordering::Relaxed);
}

#[inline]
pub fn match_spells_wave() -> u8 {
    MATCH_SPELLS_WAVE.load(Ordering::Relaxed)
}

/// `steps-match --spells-det-k`: number of PIMC root determinizations averaged per turn (`default = 4`).
static MATCH_SPELLS_DET_K: AtomicUsize = AtomicUsize::new(4);

pub fn set_match_spells_det_k(k: usize) {
    MATCH_SPELLS_DET_K.store(k.max(1), Ordering::Relaxed);
}

#[inline]
pub fn match_spells_det_k() -> usize {
    MATCH_SPELLS_DET_K.load(Ordering::Relaxed).max(1)
}

static SPELLS_EMPTY_ROOT_RETRIES: AtomicU64 = AtomicU64::new(0);
static SPELLS_EMPTY_ROOT_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Replay an immediate `necro_kill` found on a determinized state onto ground-truth `real`,
/// preserving `real`'s hidden `SpellColdState` and rotating back when `real.side == 1`.
fn realize_necro_kill_on_real(
    real: &MinionsState,
    start: &StepState,
    end: &StepState,
) -> (MinionsState, Option<Value>) {
    let canon = real.canonical();
    let mut cur = attack_part(&canon, end.done())
        .filter(|s| s.winner != 0)
        .unwrap_or_else(|| realize(&canon, end.done()).next);
    if real.side == 1 {
        cur = cur.rotated();
    }
    let log = match_logging().then(|| {
        json!({
            "necro_kill": true,
            "played": turn_label(start, end),
        })
    });
    (cur, log)
}

/// Guaranteed-legal fallback turn on ground-truth `real` (handles `PickNecro` and normal
/// Spell-Era pass + EOT offer/settlement) used only if both primary and conservative Tier-1
/// searches return an empty root.
fn legal_fallback_turn(real: &MinionsState) -> MinionsState {
    let canon = real.canonical();
    let mut cur = if canon.necro_pick_pending[0] {
        let avail = canon.avail_adv_necros_mask(0);
        let slot = avail.trailing_zeros() as u8;
        Minions::apply(&canon, &MinionsMove::PickNecro(slot))
    } else {
        realize(&canon, &TurnSpec::empty()).next
    };
    if real.side == 1 {
        cur = cur.rotated();
    }
    cur
}

/// Diagnostic `nospells:` turn: run a pre-spells (or spell-blind) lattice search on a
/// spell-stripped copy of `real`, then replay every still-legal board action onto ground-truth
/// `real` (auto-picking offer slot 0 without casting or discarding any spells).
fn lattice_turn_ignore_spells(
    real: &MinionsState,
    lp: &LatticePlay,
    salt: u64,
) -> Result<(MinionsState, Option<Value>)> {
    let t0 = Instant::now();
    let stripped = strip_spells_for_blind_player(real);
    let start = StepState::begin(&stripped, salt);
    let mut blind_params = lp.params.clone();
    blind_params.c_ch1 = 0.0;
    blind_params.c_ch = 0.0;
    blind_params.spells_det_k = 1;

    let acts: Vec<MinionsMove> = if !start.is_terminal() && necro_kill(&start).is_ok() {
        let end = necro_kill(&start).unwrap();
        turn_actions(&stripped.canonical(), end.done()).unwrap_or_default()
    } else {
        let mut t = Tier1::new(start.clone(), blind_params);
        if lp.secs > 0.0 {
            let dl = t0 + Duration::from_secs_f64(lp.secs);
            t.run_until(lp.eval.as_ref(), u32::MAX, lp.inflight, Some(dl))?;
        } else {
            t.run_inflight(lp.eval.as_ref(), lp.n1, lp.inflight)?;
        }
        if let Some(cid) = t.best_child() {
            let ch = &t.nodes[cid as usize];
            if let Some(special) = &ch.special_turn {
                match special {
                    SpecialTurn::NecroReset(a) | SpecialTurn::Resign(a) => a.clone(),
                }
            } else {
                turn_actions(&stripped.canonical(), ch.state.done()).unwrap_or_default()
            }
        } else {
            Vec::new()
        }
    };

    let mut cur = real.canonical();
    let mut skipped_illegal = 0usize;
    if cur.necro_pick_pending[0] {
        let picked = acts
            .iter()
            .copied()
            .find(|mv| matches!(mv, MinionsMove::PickNecro(_)) && Minions::is_legal(&cur, mv))
            .unwrap_or(MinionsMove::PickNecro(0));
        if Minions::is_legal(&cur, &picked) {
            cur = Minions::apply(&cur, &picked);
        }
    } else {
        // Satisfy any pending spell offer silently (never casts or discards spells).
        let pick0 = MinionsMove::PickSpell { idx: 0 };
        if Minions::is_legal(&cur, &pick0) {
            cur = Minions::apply(&cur, &pick0);
        }
        for mv in &acts {
            if Minions::outcome(&cur).is_terminal() || cur.side != 0 || cur.turn != real.turn {
                break;
            }
            if Minions::is_legal(&cur, mv) {
                cur = Minions::apply(&cur, mv);
            } else {
                skipped_illegal += 1;
            }
        }
        // Close out the turn cleanly if still active.
        for _ in 0..3 {
            if Minions::outcome(&cur).is_terminal() || cur.side != 0 || cur.turn != real.turn {
                break;
            }
            if Minions::is_legal(&cur, &pick0) {
                cur = Minions::apply(&cur, &pick0);
                continue;
            }
            if Minions::is_legal(&cur, &MinionsMove::EndPhase) {
                cur = Minions::apply(&cur, &MinionsMove::EndPhase);
            } else if cur.phase == PHASE_ATTACK {
                break;
            } else {
                break;
            }
        }
    }
    let next = if real.side == 1 { cur.rotated() } else { cur };
    let log = match_logging().then(|| {
        json!({
            "ignore_spells": true,
            "acts": acts.len(),
            "skipped_illegal": skipped_illegal,
            "secs": t0.elapsed().as_secs_f64(),
            "played": format!("nospells turn={} acts={} skip={}", real.turn, acts.len(), skipped_illegal),
        })
    });
    Ok((next, log))
}

/// Paired-CRN `K`-world root chance-node search for `spells_enabled` match play (`A2`):
/// runs ONE unified `Tier1` tree at the full `lp.n1` budget over `K` paired worlds
/// `w_0..w_{K-1}` (exact unweighted `p=1` expectation across worlds, zero majority-vote
/// bias, zero missing-world survival bias, zero `K×` duplicate root Lattice work), and
/// applies the winning action to ground-truth `real` via `turn::realize`.
fn lattice_turn_spells_det(
    real: &MinionsState,
    lp: &LatticePlay,
    salt: u64,
) -> Result<(MinionsState, Option<Value>)> {
    let t0 = Instant::now();
    let k = match_spells_det_k().max(1);
    let dl = (lp.secs > 0.0).then(|| t0 + Duration::from_secs_f64(lp.secs));
    let det_seed = salt ^ 0x9E37_79B9_7F4A_7C15;
    let use_pw_chance = lp.params.c_ch1 > 0.0;

    let (det_real, worlds) = if !use_pw_chance && k > 1 {
        let canon = real.canonical();
        let ws = canon.sample_spell_worlds(k, det_seed);
        let det_canon = canon.with_spell_cold(&ws[0]);
        let det_r = if real.side == 1 {
            det_canon.rotated()
        } else {
            det_canon
        };
        (det_r, ws)
    } else {
        (real.determinize_for_mover(det_seed), Vec::new())
    };
    let st = StepState::begin(&det_real, det_seed);
    // Check immediate match-ending necromancer kill on the determinized `st` before constructing
    // `Tier1` (zero hidden-opponent RNG leak and prevents `Lattice::new` from setting
    // `root.terminal = Some(1.0)` with 0 children).
    if !st.is_terminal() {
        if let Ok(end) = necro_kill(&st) {
            return Ok(realize_necro_kill_on_real(real, &st, &end));
        }
    }
    let mut params = lp.params.clone();
    params.spells_det_k = if use_pw_chance { 1 } else { k };

    let mut t = Tier1::new(st.clone(), params.clone());
    if !worlds.is_empty() {
        t.set_root_spell_worlds(worlds.clone());
    }
    if let Some(deadline) = dl {
        t.run_until(lp.eval.as_ref(), u32::MAX, lp.inflight, Some(deadline))?;
    } else {
        t.run_inflight(lp.eval.as_ref(), lp.n1, lp.inflight)?;
    }
    // If `Tier1::new`'s re-determinized root still hit `Lattice::new`'s `necro_kill` terminal
    // shortcut, recover the winning kill directly instead of retrying with an empty root.
    if t.nodes[0].terminal.is_some() {
        let root_st = t.nodes[0].state.clone();
        if !root_st.is_terminal() {
            if let Ok(end) = necro_kill(&root_st) {
                return Ok(realize_necro_kill_on_real(real, &root_st, &end));
            }
        }
    }
    if t.best_child().is_none() {
        let retry_n = SPELLS_EMPTY_ROOT_RETRIES.fetch_add(1, Relaxed) + 1;
        let r0 = &t.nodes[0];
        eprintln!(
            "[ALARM] spells empty root #{retry_n}: turn={} side={} root_n={} kids={} widen_done={} term={:?} t1_nodes={} det_seed={:#x} pos={}",
            real.turn,
            real.side,
            r0.n,
            r0.children.len(),
            r0.widen_done,
            r0.terminal,
            t.nodes.len(),
            det_seed,
            board_hex(real),
        );
        let mut p = params;
        p.no_handoff = Some(false);
        p.quick = false;
        p.t2_take = false;
        p.amut = false;
        p.spell_tail_bypass_cap = 0;
        p.core_pool = false;
        t = Tier1::new(st, p);
        if !worlds.is_empty() {
            t.set_root_spell_worlds(worlds);
        }
        t.run_inflight(lp.eval.as_ref(), lp.n1.max(16), 1)?;
        if t.nodes[0].terminal.is_some() {
            let root_st = t.nodes[0].state.clone();
            if !root_st.is_terminal() {
                if let Ok(end) = necro_kill(&root_st) {
                    return Ok(realize_necro_kill_on_real(real, &root_st, &end));
                }
            }
        }
    }

    let (next, fallback_used) = if let Some(picked_id) = t.best_child() {
        let chosen_node = &t.nodes[picked_id as usize];
        let chosen_spec = *chosen_node.state.done();
        let chosen_special = chosen_node.special_turn.clone();

        let nxt = if let Some(special) = chosen_special {
            let acts = match special {
                SpecialTurn::NecroReset(a) | SpecialTurn::Resign(a) => a,
            };
            let mut cur = real.canonical();
            for mv in &acts {
                cur = Minions::apply(&cur, mv);
            }
            if real.side == 1 {
                cur.rotated()
            } else {
                cur
            }
        } else {
            let mut cur = realize(&real.canonical(), &chosen_spec).next;
            if real.side == 1 {
                cur = cur.rotated();
            }
            cur
        };
        (nxt, false)
    } else {
        let fb_n = SPELLS_EMPTY_ROOT_FALLBACKS.fetch_add(1, Relaxed) + 1;
        let r0 = &t.nodes[0];
        eprintln!(
            "[ALARM] spells empty root fallback #{fb_n} after conservative retry: turn={} side={} root_n={} kids={} widen_done={} term={:?} t1_nodes={} det_seed={:#x} pos={}",
            real.turn,
            real.side,
            r0.n,
            r0.children.len(),
            r0.widen_done,
            r0.terminal,
            t.nodes.len(),
            det_seed,
            board_hex(real),
        );
        (legal_fallback_turn(real), true)
    };

    let log = match_logging().then(|| {
        let root0 = &t.nodes[0];
        json!({
            "spells_det_k": if use_pw_chance { 0 } else { k },
            "c_ch1": lp.params.c_ch1,
            "c_ch": lp.params.c_ch,
            "chance_merge": lp.params.chance_merge,
            "visits": root0.n,
            "kids": root0.children.len(),
            "value": t.root_value(),
            "secs": t0.elapsed().as_secs_f64(),
            "empty_root_fallback": fallback_used,
            "played": if fallback_used {
                format!("empty_root_fallback turn={}", root0.state.base.turn)
            } else if use_pw_chance {
                format!("pw_ch1={} turn={}", lp.params.c_ch1, root0.state.base.turn)
            } else {
                format!("spells_det_k={k} turn={}", root0.state.base.turn)
            },
        })
    });
    ensure!(
        Minions::outcome(&next).is_terminal()
            || next.turn != real.turn
            || next.side != real.side
            || next.scores != real.scores
            || next.necro_pick_pending != real.necro_pick_pending,
        "lattice_turn_spells_det returned no-progress non-terminal state (turn={}, side={}, scores={:?})",
        next.turn,
        next.side,
        next.scores,
    );
    Ok((next, log))
}

/// `steps-match --openings`: pair i starts from entry i.
static MATCH_STARTS: std::sync::OnceLock<Vec<crate::game::MinionsState>> =
    std::sync::OnceLock::new();

pub fn set_match_starts(starts: Vec<crate::game::MinionsState>) {
    let _ = MATCH_STARTS.set(starts);
}

/// One turn by tier-1 lattice search.
pub fn lattice_turn(
    real: &crate::game::MinionsState,
    lp: &LatticePlay,
    salt: u64,
) -> anyhow::Result<crate::game::MinionsState> {
    lattice_turn_logged(real, lp, salt).map(|x| x.0)
}

/// [`lattice_turn`], and (when match games are logged) its root search and
/// the turn played, for the explorer.
pub fn lattice_turn_logged(
    real: &MinionsState,
    lp: &LatticePlay,
    salt: u64,
) -> Result<(MinionsState, Option<Value>)> {
    // This player's hand-off setting for everything below on this thread (2026-11-04: it leaked from the other player).
    set_no_handoff_tl(lp.params.no_handoff);
    set_dp_tl(lp.params.dp);
    set_spawn_inherit_tl(lp.params.spawn_inherit);
    set_nnue_walk_tl(lp.params.nnue_walk);
    set_t1_nnue_tl(lp.params.t1_nnue);
    if real.spells_enabled {
        if lp.params.ignore_spells {
            return lattice_turn_ignore_spells(real, lp, salt);
        }
        return lattice_turn_spells_det(real, lp, salt);
    }
    let start = StepState::begin(real, salt);
    // The mover kills the enemy necromancer: that ends the game immediately.
    if !start.is_terminal() {
        if let Ok(end) = necro_kill(&start) {
            let log = match_logging().then(|| {
                json!({
                    "necro_kill": true,
                    "played": turn_label(&start, &end),
                })
            });
            return Ok((end.real_base(), log));
        }
    }
    if let Some(cc) = &lp.cheap {
        match crate::cheap::search(&start, cc, lp.eval.as_ref(), lp.n1, lp.inflight) {
            Ok((next, log)) => return Ok((next.real_base(), match_logging().then_some(log))),
            // no legal turn found: this turn by the lattice search
            Err(e) => eprintln!("cheap search failed ({e}); lattice search for this turn"),
        }
    }
    let mut t = crate::tier1::Tier1::new(start.clone(), lp.params.clone());
    let t0 = std::time::Instant::now();
    // STEPS_SLOW_DUMP=prefix:secs (2026-11-05, m109b hang): a search still running after secs saves its start position
    // to prefix_<pid>_<k>.bin (a pool file, latgen::save_pool) for an offline repro.
    let _slow_guard = std::env::var("STEPS_SLOW_DUMP").ok().and_then(|v| {
        let (pre, secs) = v.rsplit_once(':')?;
        let secs: u64 = secs.parse().ok()?;
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (d2, st, pre) = (done.clone(), start.clone(), pre.to_string());
        std::thread::spawn(move || {
            for _ in 0..secs {
                std::thread::sleep(std::time::Duration::from_secs(1));
                if d2.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
            }
            static K: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let k = K.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = format!("{pre}_{}_{k}.bin", std::process::id());
            let _ = crate::latgen::save_pool(std::path::Path::new(&path), std::slice::from_ref(&st));
            eprintln!("slow search: start position saved to {path}");
        });
        struct G(std::sync::Arc<std::sync::atomic::AtomicBool>);
        impl Drop for G {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Some(G(done))
    });
    // `t1x rpar=K` (2026-11-05, single-game CPU bound once CUDA graphs are on): K searches of n1/K visits on K threads
    // (different turn-order salts), sharing the evaluator; their root children are merged by the position they reach.
    let mut extra: Vec<crate::tier1::Tier1> = Vec::new();
    let k = lp.params.root_par.max(1) as usize;
    if lp.secs > 0.0 {
        let dl = t0 + std::time::Duration::from_secs_f64(lp.secs);
        t.run_until(lp.eval.as_ref(), u32::MAX, lp.inflight, Some(dl))?;
    } else if k > 1 {
        let n = (lp.n1 / k as u32).max(1);
        extra = std::thread::scope(|sc| -> anyhow::Result<Vec<crate::tier1::Tier1>> {
            let hs: Vec<_> = (1..k)
                .map(|i| {
                    let mut st = start.clone();
                    st.salt ^= (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    let (p, ev, inf) = (lp.params.clone(), lp.eval.clone(), lp.inflight);
                    sc.spawn(move || -> anyhow::Result<crate::tier1::Tier1> {
                        let mut tt = crate::tier1::Tier1::new(st, p);
                        tt.run_inflight(ev.as_ref(), n, inf)?;
                        Ok(tt)
                    })
                })
                .collect();
            t.run_inflight(lp.eval.as_ref(), n, lp.inflight)?;
            hs.into_iter().map(|h| h.join().expect("root-parallel search panicked")).collect()
        })?;
    } else {
        t.run_inflight(lp.eval.as_ref(), lp.n1, lp.inflight)?;
    }
    // Without the atomic hand-off (`nh=1`) a position whose every option the plan search leaves unknown has no
    // turn at all (2026-11-04, night73): search it again with the hand-off.
    if t.best_child().is_none() {
        if let Ok(path) = std::env::var("STEPS_NO_TURN_DUMP") {
            let _ =
                crate::latgen::save_pool(std::path::Path::new(&path), std::slice::from_ref(&start));
        }
        eprintln!(
            "no turn (nh {:?}, root children {}, tier-1 nodes {}); searching again with the atomic hand-off",
            lp.params.no_handoff,
            t.nodes[0].children.len(),
            t.nodes.len()
        );
        let mut p = lp.params.clone();
        p.no_handoff = Some(false);
        t = crate::tier1::Tier1::new(start, p);
        t.run_inflight(lp.eval.as_ref(), lp.n1, lp.inflight)?;
        eprintln!(
            "  again: root children {}, tier-1 nodes {}",
            t.nodes[0].children.len(),
            t.nodes.len()
        );
    }
    // STEPS_SLOW_TURN_SECS: report turns slower than that (match hangs).
    if let Some(lim) = std::env::var("STEPS_SLOW_TURN_SECS")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
    {
        let el = t0.elapsed().as_secs_f64();
        if el > lim {
            let nodes: usize = t
                .nodes
                .iter()
                .filter_map(|n| n.lattice.as_ref())
                .map(|l| l.nodes.len())
                .sum();
            eprintln!(
                "slow turn: {el:.1}s, turn {}, {} tier-1 nodes, {} root children, {nodes} lattice nodes; lazy {:?}; exact (found, impossible, unknown, ns) {:?}; exact sites {:?}; sat hand-offs {:?}; wit resolve {:?}; follow give-ups*1e6 + no-kid steps {}; lattices (expansions, dead, sat calls, sat refuted, quick chains, quick commits) {:?}\n{}",
                real.turn,
                t.nodes.len(),
                t.nodes[0].children.len(),
                crate::steps::LAZY_STATS.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect::<Vec<_>>(),
                crate::steps::EXACT_STATS.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect::<Vec<_>>(),
                crate::steps::EXACT_SITES.iter().map(|x| (x[0].load(std::sync::atomic::Ordering::Relaxed), x[1].load(std::sync::atomic::Ordering::Relaxed) / 1_000_000)).collect::<Vec<_>>(),
                crate::steps::SAT_HANDOFF.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect::<Vec<_>>(),
                crate::lattice::WIT_RESOLVE.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed)).collect::<Vec<_>>(),
                crate::lattice::FOLLOW_GIVEUP.load(std::sync::atomic::Ordering::Relaxed) * 1_000_000 + crate::lattice::FOLLOW_NO_KID.load(std::sync::atomic::Ordering::Relaxed),
                t.nodes.iter().filter_map(|n| n.lattice.as_ref()).fold([0u64; 6], |mut a, l| {
                    let x = &l.stats;
                    for (i, v) in [x.expansions, x.dead, x.sat_calls, x.sat_refuted, x.quick_chains, x.quick_commits].into_iter().enumerate() {
                        a[i] += v as u64;
                    }
                    a
                }),
                real.render()
            );
        }
    }
    let b = t.best_child().ok_or_else(|| {
        anyhow::anyhow!(
            "no turn found (nh {:?}, env {}, root children {}, tier-1 nodes {})\n{}",
            lp.params.no_handoff,
            crate::steps::no_handoff_env(),
            t.nodes[0].children.len(),
            t.nodes.len(),
            real.render()
        )
    })?;
    // root-parallel merge: visits summed over the searches by the position each root child reaches
    let mut b = b;
    let mut merged_pick: Option<crate::game::MinionsState> = None;
    if !extra.is_empty() {
        let mut agg: HashMap<u128, (u64, f64, MinionsState)> = HashMap::new();
        for tt in once(&t).chain(extra.iter()) {
            for &c in &tt.nodes[0].children {
                let nd = &tt.nodes[c as usize];
                let rb = nd.state.real_base();
                let e = agg.entry(rb.key()).or_insert((0, 0.0, rb));
                e.0 += u64::from(nd.n);
                e.1 += nd.q_for_parent() * f64::from(nd.n);
            }
        }
        let best_key = if lp.params.pick_lcb_c > 0.0 {
            let c_lcb = f64::from(lp.params.pick_lcb_c);
            let min_n = u64::from(lp.params.pick_lcb_min_n.max(1));
            let score = |e: &(u64, f64, MinionsState)| -> f64 {
                let n = e.0 as f64;
                (e.1 / n) - c_lcb / n.sqrt()
            };
            let cmp_lcb = |a: &(&u128, &(u64, f64, MinionsState)),
                           b: &(&u128, &(u64, f64, MinionsState))|
             -> CmpOrdering {
                score(a.1)
                    .total_cmp(&score(b.1))
                    .then_with(|| a.1 .0.cmp(&b.1 .0))
                    .then_with(|| b.0.cmp(a.0))
            };
            agg.iter()
                .filter(|(_, e)| e.0 >= min_n)
                .max_by(cmp_lcb)
                .or_else(|| agg.iter().filter(|(_, e)| e.0 >= 1).max_by(cmp_lcb))
                .map(|(k, _)| *k)
        } else {
            agg.iter()
                .max_by(|a, b| {
                    let qa = if a.1 .0 > 0 { a.1 .1 / a.1 .0 as f64 } else { 0.0 };
                    let qb = if b.1 .0 > 0 { b.1 .1 / b.1 .0 as f64 } else { 0.0 };
                    a.1 .0
                        .cmp(&b.1 .0)
                        .then_with(|| qa.total_cmp(&qb))
                        .then_with(|| b.0.cmp(a.0))
                })
                .map(|(k, _)| *k)
        };
        if let Some(key) = best_key {
            match t.nodes[0].children.iter().copied().find(|&c| t.nodes[c as usize].state.real_base().key() == key) {
                Some(c) => b = c,
                None => merged_pick = agg.remove(&key).map(|x| x.2),
            }
        }
    }
    let log = match_logging().then(|| {
        let root = &t.nodes[0];
        let pri = t.priors(0);
        let mut kids: Vec<(usize, u32)> = root.children.iter().copied().enumerate().collect();
        kids.sort_by_key(|&(_, c)| Reverse(t.nodes[c as usize].n));
        // Featured games (--shadow) log every root turn, so each net's view of
        // the other's choice is there however widely the visits spread.
        let top = if MATCH_SHADOW.load(Ordering::Relaxed) { usize::MAX } else { 12 };
        let cands: Vec<Value> = kids
            .iter()
            .take(top)
            .map(|&(i, c)| {
                let ch = &t.nodes[c as usize];
                json!({
                    "label": turn_label_node(&root.state, ch),
                    "n": ch.n,
                    "q": (ch.n > 0).then(|| ch.q_for_parent()),
                    "prior": pri.get(i),
                    "picked": c == b,
                    "found": ch.found,
                    "found_visit": ch.found_visit,
                    // --shadow: the position the turn leads to (for deep re-searches of disputed turns).
                    "post": MATCH_SHADOW.load(Ordering::Relaxed).then(|| board_hex(&ch.state.real_base())),
                })
            })
            .collect();
        json!({
            "visits": root.n,
            "kids": root.children.len(),
            "value": t.root_value(),
            "secs": t0.elapsed().as_secs_f64(),
            // in-flight diagnostics (2026-11-05)
            "t1": {"nodes": t.nodes.len(), "widenings": t.stats.widenings, "dropped": t.stats.widen_dropped,
                   "abandoned": t.stats.widen_abandoned, "waits": t.stats.waits, "tail_dropped": t.stats.tail_dropped, "expand_rows": t.stats.expand_rows,
                   "value_rows": t.stats.value_rows, "eval_calls": t.stats.eval_calls, "eval_secs": t.stats.eval_ns as f64 * 1e-9, "advance_secs": t.stats.advance_ns as f64 * 1e-9, "prep_secs": t.stats.prep_ns as f64 * 1e-9, "feed_secs": t.stats.feed_ns as f64 * 1e-9, "adv_calls": t.stats.adv_calls, "passes": t.stats.passes, "lat_secs": t.stats.lat_ns as f64 * 1e-9, "lat_root_secs": t.stats.lat_root_ns as f64 * 1e-9, "batch_vis": t.stats.batch_vis, "cb_used": t.stats.cb_used, "prep_jobs": t.stats.prep_jobs, "child_jobs": t.stats.child_jobs, "wake_skips": t.stats.wake_skips, "prep_main_secs": t.stats.prep_main_ns as f64 * 1e-9, "prep_pool_secs": t.stats.prep_pool_ns as f64 * 1e-9, "lat_by": t.stats.lat_by.to_vec(), "prep_hist": crate::lattice::PREP_HIST.iter().map(|x| [x[0].load(std::sync::atomic::Ordering::Relaxed), x[1].load(std::sync::atomic::Ordering::Relaxed)]).collect::<Vec<_>>(), "prep_cells": crate::lattice::PREP_CELLS.iter().map(|x| [x[0].load(std::sync::atomic::Ordering::Relaxed), x[1].load(std::sync::atomic::Ordering::Relaxed)]).collect::<Vec<_>>(), "batch_reqs": t.stats.batch_reqs, "wait_by": t.stats.wait_by.to_vec(), "prep_by": crate::lattice::PREP_BY.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed) as f64).collect::<Vec<f64>>(), "lat_calls": t.stats.lat_calls, "lat_root_calls": t.stats.lat_root_calls, "root_expand_rows": t.stats.root_expand_rows, "div_chains_total": crate::lattice::DIV_CHAINS.load(std::sync::atomic::Ordering::Relaxed), "prof_totals": crate::lattice::PROF.iter().map(|x| x.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9).collect::<Vec<f64>>(),
                   "max_depth": t.max_depth()},
            "cands": cands,
            "played": turn_label_node(&root.state, &t.nodes[b as usize]),
        })
    });
    let next = merged_pick.unwrap_or_else(|| t.nodes[b as usize].state.real_base());
    ensure!(
        Minions::outcome(&next).is_terminal()
            || next.turn != real.turn
            || next.side != real.side
            || next.scores != real.scores
            || next.necro_pick_pending != real.necro_pick_pending,
        "lattice_turn_logged returned no-progress non-terminal state (turn={}, side={}, scores={:?})",
        next.turn,
        next.side,
        next.scores,
    );
    Ok((next, log))
}

impl Player {
    /// [`Self::turn`], with a lattice player's search for the match log.
    fn turn_logged(
        &self,
        real: &crate::game::MinionsState,
        salt: u64,
    ) -> anyhow::Result<(crate::game::MinionsState, Option<serde_json::Value>)> {
        match &self.lattice {
            Some(lp) if !self.solver => lattice_turn_logged(real, lp, salt),
            _ => Ok((self.turn(real, salt)?, None)),
        }
    }

    fn turn(
        &self,
        real: &crate::game::MinionsState,
        salt: u64,
    ) -> anyhow::Result<crate::game::MinionsState> {
        if self.solver {
            use playground_core::Game;
            let mut s = real.clone();
            while !crate::game::Minions::outcome(&s).is_terminal() && s.side == real.side {
                let mv = crate::solver::greedy_move(&s).best_move;
                s = crate::game::Minions::apply(&s, &mv);
            }
            Ok(s)
        } else if let Some(lp) = &self.lattice {
            lattice_turn(real, lp, salt)
        } else if self.expansions == 0 {
            greedy_turn(real, self.eval.as_ref(), salt)
        } else if let Some(tt) = &self.two_tier {
            two_tier_turn(real, self.eval.as_ref(), tt, self.expansions, salt).map(|t| t.next)
        } else {
            search_turn(
                real,
                self.eval.as_ref(),
                &self.params,
                self.expansions,
                0.0,
                salt,
            )
            .map(|t| t.next)
        }
    }
}

/// Screening parameters for `steps-match` opening pre-screening (`#1375 §2.4`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvalScreenConfig {
    /// Reject openings whose `|bid - baseline| > bid_max` (`0` = off).
    pub bid_max: i16,
    /// Reject openings whose `|v_avg - target| > bid_tol` (`0.0` = off).
    pub bid_tol: f32,
    /// Total shallow Tier-1 visits split symmetrically across A and B (`0` = off).
    pub screen_n1: u32,
    /// Reject openings whose shallow-search yellow value `|v_search - 0.50| > screen_tol` (`0.0` = off).
    pub screen_tol: f32,
    /// Maximum screening attempts per pair before picking the closest candidate (min `1`).
    pub tries: u32,
}

impl Default for EvalScreenConfig {
    fn default() -> Self {
        Self {
            bid_max: 0,
            bid_tol: 0.0,
            screen_n1: 0,
            screen_tol: 0.15,
            tries: 6,
        }
    }
}

impl EvalScreenConfig {
    #[inline]
    pub fn enabled(&self) -> bool {
        self.bid_max > 0 || self.bid_tol > 0.0 || self.screen_n1 > 0
    }
}

/// One scheduled game's starting specification in [`play_match`].
#[derive(Clone, Debug)]
enum MatchStart {
    /// Fixed opening book position or pre-played opening (`opening_turns > 0` or `opening_max > 0`).
    /// When `opening_turns > 0 && even_bid_on`, [`even_bid`] is added on top of this state.
    State(MinionsState),
    /// Pre-screened and already even-bid-adjusted starting position ready to play verbatim
    /// by both color-swapped twin games (never re-bid in [`resolve_match_start`]).
    Ready {
        state: MinionsState,
        bid: Option<i16>,
    },
    /// Turn-0 opening on `(graveyards, water, roster, avail, necros)` that still needs opening bidding
    /// (`opening_turns == 0 && opening_max == 0`).
    BidOnMap {
        graveyards: Bb,
        water: Bb,
        roster: RosterRef,
        avail: [u32; 2],
        necros: [NecroSpec; 2],
    },
}

/// Parse `--eval-necros SPEC` (same syntax as `--necro-mix`) into normalized `(NecroMixRegime, weight)` pairs.
pub fn parse_eval_necros(spec: &str) -> Result<Vec<(NecroMixRegime, f64)>> {
    parse_necro_mix(spec)
}

/// Deterministically assign `pairs` pairs across `spec` Necro regimes via largest-remainder quotas,
/// interleaved round-robin so every prefix and chunk is balanced across regimes.
pub fn plan_pair_necros(pairs: usize, spec: &[(NecroMixRegime, f64)]) -> Vec<NecroMixRegime> {
    if pairs == 0 || spec.is_empty() {
        return Vec::new();
    }
    let w_sum: f64 = spec.iter().map(|&(_, w)| w).sum();
    let mut quotas = vec![0usize; spec.len()];
    let mut fracs: Vec<(usize, f64)> = Vec::with_capacity(spec.len());
    let mut used = 0usize;
    for (i, &(_, w)) in spec.iter().enumerate() {
        let exact = (pairs as f64) * w / w_sum;
        let fl = exact.floor() as usize;
        quotas[i] = fl;
        used += fl;
        fracs.push((i, exact - fl as f64));
    }
    fracs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for &(i, _) in fracs.iter().take(pairs.saturating_sub(used)) {
        quotas[i] += 1;
    }
    let mut out = Vec::with_capacity(pairs);
    let mut rem = quotas;
    while out.len() < pairs {
        for (i, r) in rem.iter_mut().enumerate() {
            if *r > 0 {
                out.push(spec[i].0);
                *r -= 1;
                if out.len() == pairs {
                    break;
                }
            }
        }
    }
    out
}

/// Human-readable label for a [`RosterKind`] in `--eval-rosters` reports & game logs.
pub fn eval_roster_label(kind: RosterKind) -> &'static str {
    match kind {
        RosterKind::TechlineVar => "techline_var",
        RosterKind::Classic => "classic",
        RosterKind::Asym4 => "asym4",
        RosterKind::Catalog => "catalog",
        RosterKind::Random => "random",
    }
}

/// Parse `--eval-rosters SPEC` (e.g. `"techline_var:2,random:2,classic:1"`) into positive-weight
/// `(RosterKind, weight)` pairs preserving the user's split order.
pub fn parse_eval_rosters(spec: &str) -> Result<Vec<(RosterKind, f64)>> {
    let mut out = Vec::new();
    let mut total = 0.0f64;
    for raw in spec.split(',') {
        let part = raw.trim();
        if part.is_empty() {
            continue;
        }
        let (kind_s, w_s) = part.split_once(':').ok_or_else(|| {
            anyhow!("invalid --eval-rosters entry '{part}' (expected kind:weight)")
        })?;
        let kind = match kind_s.trim().to_ascii_lowercase().as_str() {
            "techline_var" | "techline" => RosterKind::TechlineVar,
            "classic" => RosterKind::Classic,
            "asym4" => RosterKind::Asym4,
            "catalog" => RosterKind::Catalog,
            "random" => RosterKind::Random,
            other => bail!(
                "unknown --eval-rosters kind '{other}' (expected techline_var|techline|classic|asym4|catalog|random)"
            ),
        };
        let w: f64 = w_s
            .trim()
            .parse()
            .map_err(|_| anyhow!("invalid --eval-rosters weight '{w_s}' in '{part}'"))?;
        ensure!(
            w.is_finite() && w >= 0.0,
            "--eval-rosters weight must be finite and >= 0, got {w}"
        );
        if w > 0.0 {
            out.push((kind, w));
            total += w;
        }
    }
    ensure!(
        !out.is_empty() && total > 0.0,
        "--eval-rosters must specify at least one positive weight"
    );
    Ok(out)
}

/// Deterministically assign `pairs` pairs across `spec` splits via largest-remainder quotas,
/// interleaved round-robin so every prefix (and chunk) is balanced across splits.
pub fn plan_pair_rosters(pairs: usize, spec: &[(RosterKind, f64)]) -> Vec<RosterKind> {
    if pairs == 0 || spec.is_empty() {
        return Vec::new();
    }
    let w_sum: f64 = spec.iter().map(|&(_, w)| w).sum();
    let mut quotas = vec![0usize; spec.len()];
    let mut fracs: Vec<(usize, f64)> = Vec::with_capacity(spec.len());
    let mut used = 0usize;
    for (i, &(_, w)) in spec.iter().enumerate() {
        let exact = (pairs as f64) * w / w_sum;
        let fl = exact.floor() as usize;
        quotas[i] = fl;
        used += fl;
        fracs.push((i, exact - fl as f64));
    }
    fracs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for &(i, _) in fracs.iter().take(pairs.saturating_sub(used)) {
        quotas[i] += 1;
    }
    let mut plan = Vec::with_capacity(pairs);
    let mut rem = quotas;
    while plan.len() < pairs {
        for (i, &(kind, _)) in spec.iter().enumerate() {
            if rem[i] > 0 {
                plan.push(kind);
                rem[i] -= 1;
                if plan.len() == pairs {
                    break;
                }
            }
        }
    }
    plan
}

fn eval_roster_for_pair_wave(
    kind: RosterKind,
    wave: u8,
    rng: &mut ChaCha8Rng,
) -> (RosterRef, [u32; 2]) {
    if wave >= 1 {
        sample_roster_for_wave(rng, kind, wave)
    } else {
        match kind {
            RosterKind::TechlineVar => sample_roster(rng, RosterKind::TechlineVar),
            RosterKind::Classic => classic_roster(),
            RosterKind::Asym4 => asym4_kw_vs_rg_roster(),
            RosterKind::Catalog => sample_roster(rng, RosterKind::Catalog),
            RosterKind::Random => sample_roster(rng, RosterKind::Random),
        }
    }
}

#[cfg(test)]
fn eval_roster_for_pair(kind: RosterKind, rng: &mut ChaCha8Rng) -> (RosterRef, [u32; 2]) {
    eval_roster_for_pair_wave(kind, match_spells_wave(), rng)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PairMapSpec {
    Default,
    Random { with_water: bool },
    Standard(&'static StandardMap),
}

impl PairMapSpec {
    fn label(&self) -> String {
        match self {
            Self::Default => "default".to_string(),
            Self::Random { .. } => "random".to_string(),
            Self::Standard(m) => format!("std:{}", m.id),
        }
    }
}

fn map_label_for_state(s: &MinionsState) -> String {
    if let Some(m) = STANDARD_MAPS
        .iter()
        .find(|m| m.graveyards == s.graveyards && m.water == s.water)
    {
        format!("std:{}", m.id)
    } else if s.graveyards == DEFAULT_GRAVEYARD_BB && s.water == 0 {
        "default".to_string()
    } else {
        "random".to_string()
    }
}

/// Build a stratified map assignment for `pairs` match pairs:
/// computes `n_std = floor(pairs * f) + Bern(fract(pairs * f))` (when `STANDARD_MAPS` is non-empty),
/// draws `n_std` maps from shuffled standard-map decks without replacement, fills the remaining
/// `pairs - n_std` slots with random/default maps, and shuffles pair order across `0..pairs`.
fn plan_pair_maps(
    pairs: usize,
    random_maps: bool,
    water_maps: bool,
    std_map_frac: f64,
    rng: &mut impl Rng,
) -> Vec<PairMapSpec> {
    if pairs == 0 {
        return Vec::new();
    }
    let fallback = if water_maps {
        PairMapSpec::Random { with_water: true }
    } else if random_maps {
        PairMapSpec::Random { with_water: false }
    } else {
        PairMapSpec::Default
    };
    let n_std = if std_map_frac > 0.0 && !STANDARD_MAPS.is_empty() {
        let exact = (pairs as f64) * std_map_frac;
        let base = (exact.floor() as usize).min(pairs);
        let frac = exact - (base as f64);
        let extra = usize::from(base < pairs && frac > 0.0 && rng.gen::<f64>() < frac);
        (base + extra).min(pairs)
    } else {
        0
    };
    if n_std == 0 {
        return vec![fallback; pairs];
    }
    let mut plan = Vec::with_capacity(pairs);
    let mut deck: Vec<&'static StandardMap> = Vec::new();
    for _ in 0..n_std {
        if deck.is_empty() {
            deck.extend(STANDARD_MAPS.iter());
            deck.shuffle(rng);
        }
        plan.push(PairMapSpec::Standard(deck.pop().unwrap()));
    }
    for _ in n_std..pairs {
        plan.push(fallback);
    }
    plan.shuffle(rng);
    plan
}

#[inline]
fn stamp_opening_turn_cap_wave(
    mut s: MinionsState,
    turn_cap: u16,
    points_to_win: u8,
    wave: u8,
) -> MinionsState {
    s.points_to_win = points_to_win.max(1);
    s.adv_necro_sel = match_adv_necro_sel();
    if wave >= 1 && !s.spells_enabled {
        let seed = (s.key() as u64) ^ 0x5EED_59E1_1500_0001;
        s = s.with_spells_wave(wave, seed);
    }
    s.turn_cap = if turn_cap == 0 {
        0
    } else {
        s.turn.saturating_add(turn_cap)
    };
    s
}

#[inline]
fn stamp_opening_turn_cap(s: MinionsState, turn_cap: u16, points_to_win: u8) -> MinionsState {
    stamp_opening_turn_cap_wave(s, turn_cap, points_to_win, match_spells_wave())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn resolve_bid_on_map_state_wave(
    bid: i16,
    graveyards: Bb,
    water: Bb,
    roster: RosterRef,
    avail: [u32; 2],
    necros: [NecroSpec; 2],
    turn_cap: u16,
    points_to_win: u8,
    wave: u8,
    sp_seed: u64,
) -> MinionsState {
    let mut s = MinionsState::with_map_and_bid(bid, graveyards, water)
        .with_roster(roster, avail)
        .with_necros(necros)
        .with_adv_necro_sel(match_adv_necro_sel())
        .with_turn_cap(turn_cap)
        .with_points_to_win(points_to_win);
    if wave >= 1 {
        s = s.with_spells_wave(wave, sp_seed);
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn build_match_start(
    a: &Player,
    b: &Player,
    opening_turns: u32,
    handicap: i16,
    opening_max: u32,
    opening_decay: f32,
    turn_cap: u16,
    points_to_win: u8,
    map_spec: PairMapSpec,
    roster_kind: Option<RosterKind>,
    necro_regime: Option<NecroMixRegime>,
    fixed: Option<&[MinionsState]>,
    i: usize,
    rng: &mut ChaCha8Rng,
) -> (MatchStart, u64, String, Option<RosterKind>) {
    if let Some(fixed) = fixed {
        let s = stamp_opening_turn_cap(fixed[i % fixed.len()].clone(), turn_cap, points_to_win);
        let label = map_label_for_state(&s);
        return (MatchStart::State(s), rng.gen(), label, roster_kind);
    }
    let (gy, water) = match map_spec {
        PairMapSpec::Standard(m) => (m.graveyards, m.water),
        PairMapSpec::Random { with_water } => generate_random_map(rng, with_water),
        PairMapSpec::Default => (DEFAULT_GRAVEYARD_BB, 0),
    };
    let sp_wave = match_spells_wave();
    let (roster, avail) = match roster_kind {
        Some(kind) => eval_roster_for_pair_wave(kind, sp_wave, rng),
        None if sp_wave >= 1 => sample_roster_for_wave(rng, RosterKind::Classic, sp_wave),
        None => classic_roster(),
    };
    let necros = match necro_regime {
        Some(regime) => sample_necro_mix_for_wave(rng, &[(regime, 1.0)], sp_wave),
        None => [NECRO_BASIC; 2],
    };
    let label = map_spec.label();
    let mut base = MinionsState::with_map_and_bid(handicap, gy, water)
        .with_roster(roster, avail)
        .with_necros(necros)
        .with_adv_necro_sel(match_adv_necro_sel());
    if sp_wave >= 1 && (opening_turns > 0 || opening_max != 0) {
        let sp_seed: u64 = rng.gen();
        base = base.with_spells_wave(sp_wave, sp_seed);
    }
    let start = if opening_turns > 0 {
        let s = match a.lattice.as_ref().or(b.lattice.as_ref()) {
            // Both sides' nets in turn, so neither picks every opening.
            Some(_) => {
                let p = if rng.gen::<bool>() { a } else { b };
                let l = p
                    .lattice
                    .as_ref()
                    .or(a.lattice.as_ref())
                    .or(b.lattice.as_ref())
                    .expect("a lattice player");
                sampled_opening_from(&base, opening_turns, l.eval.as_ref(), rng)
                    .unwrap_or_else(|_| short_opening_from(&base, opening_turns, rng))
            }
            None => short_opening_from(&base, opening_turns, rng),
        };
        MatchStart::State(stamp_opening_turn_cap(s, turn_cap, points_to_win))
    } else if opening_max != 0 {
        let s = if base.is_canonical_classic() {
            random_opening_on_map(opening_max, opening_decay, gy, water, rng).0
        } else {
            let max = opening_max.max(1);
            let k = rng.gen_range(1..=max);
            short_opening_from(&base, k, rng)
        };
        MatchStart::State(stamp_opening_turn_cap(s, turn_cap, points_to_win))
    } else {
        MatchStart::BidOnMap {
            graveyards: gy,
            water,
            roster,
            avail,
            necros,
        }
    };
    (start, rng.gen(), label, roster_kind)
}

fn shallow_yellow_value(
    p: &Player,
    s: &MinionsState,
    salt: u64,
    visits: u32,
) -> Result<Option<f32>> {
    if p.solver {
        return Ok(None);
    }
    let Some(lp) = p.lattice.as_ref() else {
        return Ok(None);
    };
    let n = visits.max(1);
    let inflight = lp.inflight.min(n as usize).max(1);
    let mut t = Tier1::new(StepState::begin(s, salt), lp.params.clone());
    t.run_inflight(lp.eval.as_ref(), n, inflight)?;
    let rv = t.root_value() as f32;
    Ok(Some(if s.side == 0 { rv } else { 1.0 - rv }))
}

#[allow(clippy::too_many_arguments)]
fn build_match_start_screened(
    a: &Player,
    b: &Player,
    opening_turns: u32,
    handicap: i16,
    opening_max: u32,
    opening_decay: f32,
    turn_cap: u16,
    points_to_win: u8,
    map_spec: PairMapSpec,
    roster_kind: Option<RosterKind>,
    necro_regime: Option<NecroMixRegime>,
    jitter_i: i16,
    screen: EvalScreenConfig,
    rng: &mut ChaCha8Rng,
) -> Result<((MatchStart, u64, String, Option<RosterKind>), u32, bool)> {
    let tries = if screen.enabled() {
        screen.tries.max(1)
    } else {
        1
    };
    let baseline: i16 = if opening_turns == 0 { 3 } else { 0 };
    let label = map_spec.label();
    let mut best: Option<(f32, MinionsState, i16, u64)> = None;
    let mut used_tries = 0u32;

    for _ in 0..tries {
        used_tries += 1;
        let (gy, water) = match map_spec {
            PairMapSpec::Standard(m) => (m.graveyards, m.water),
            PairMapSpec::Random { with_water } => generate_random_map(rng, with_water),
            PairMapSpec::Default => (DEFAULT_GRAVEYARD_BB, 0),
        };
        let sp_wave = match_spells_wave();
        let (roster, avail) = match roster_kind {
            Some(kind) => eval_roster_for_pair_wave(kind, sp_wave, rng),
            None if sp_wave >= 1 => sample_roster_for_wave(rng, RosterKind::Classic, sp_wave),
            None => classic_roster(),
        };
        let necros = match necro_regime {
            Some(regime) => sample_necro_mix_for_wave(rng, &[(regime, 1.0)], sp_wave),
            None => [NECRO_BASIC; 2],
        };
        let base_h = if opening_turns == 0 && opening_max == 0 {
            0
        } else {
            handicap
        };
        let mut base = MinionsState::with_map_and_bid(base_h, gy, water)
            .with_roster(roster, avail)
            .with_necros(necros)
            .with_adv_necro_sel(match_adv_necro_sel());
        if sp_wave >= 1 {
            let sp_seed: u64 = rng.gen();
            base = base.with_spells_wave(sp_wave, sp_seed);
        }
        let s = if opening_turns > 0 {
            let opened = match a.lattice.as_ref().or(b.lattice.as_ref()) {
                Some(_) => {
                    let p = if rng.gen::<bool>() { a } else { b };
                    let l = p
                        .lattice
                        .as_ref()
                        .or(a.lattice.as_ref())
                        .or(b.lattice.as_ref())
                        .expect("a lattice player");
                    sampled_opening_from(&base, opening_turns, l.eval.as_ref(), rng)
                        .unwrap_or_else(|_| short_opening_from(&base, opening_turns, rng))
                }
                None => short_opening_from(&base, opening_turns, rng),
            };
            stamp_opening_turn_cap(opened, turn_cap, points_to_win)
        } else if opening_max != 0 {
            let opened = if base.is_canonical_classic() {
                random_opening_on_map(opening_max, opening_decay, gy, water, rng).0
            } else {
                let max = opening_max.max(1);
                let k = rng.gen_range(1..=max);
                short_opening_from(&base, k, rng)
            };
            stamp_opening_turn_cap(opened, turn_cap, points_to_win)
        } else {
            stamp_opening_turn_cap(base, turn_cap, points_to_win)
        };
        let salt: u64 = rng.gen();
        let (x, v_avg) = match (a.solver, b.solver) {
            (false, true) => player_even_bid_with_val(a, &s, salt)?,
            (true, false) => player_even_bid_with_val(b, &s, salt)?,
            _ => {
                let (xa, va) = player_even_bid_with_val(a, &s, salt)?;
                let (xb, vb) = player_even_bid_with_val(b, &s, salt)?;
                let x = (xa + xb) / 2;
                let v_avg = if xa == xb {
                    0.5 * (va + vb)
                } else {
                    let s_mid = with_money_bid(&s, x);
                    let yva = player_yellow_value(a, &s_mid, salt)?;
                    let yvb = player_yellow_value(b, &s_mid, salt)?;
                    0.5 * (yva + yvb)
                };
                (x, v_avg)
            }
        };

        let target = even_bid_target(s.side);
        let bid_excess = (x - baseline).abs();
        let val_err = (v_avg - target).abs();
        let static_ok = (screen.bid_max <= 0 || bid_excess <= screen.bid_max)
            && (screen.bid_tol <= 0.0 || val_err <= screen.bid_tol);

        let (search_ok, search_err) = if static_ok && screen.screen_n1 > 0 {
            let s_bid = with_money_bid(&s, x);
            let half = (screen.screen_n1 / 2).max(1);
            let va_s = shallow_yellow_value(a, &s_bid, salt, half)?;
            let vb_s = shallow_yellow_value(b, &s_bid, salt, half)?;
            let v_search = match (va_s, vb_s) {
                (Some(va), Some(vb)) => Some(0.5 * (va + vb)),
                (Some(v), None) | (None, Some(v)) => Some(v),
                (None, None) => None,
            };
            match v_search {
                Some(vs) => {
                    let err = (vs - 0.50).abs();
                    (screen.screen_tol <= 0.0 || err <= screen.screen_tol, err)
                }
                None => (true, 0.0),
            }
        } else {
            (true, 0.0)
        };

        if static_ok && search_ok {
            let x_final = (x + jitter_i).clamp(-EVEN_BID_MAX, EVEN_BID_MAX);
            return Ok((
                (
                    MatchStart::Ready {
                        state: with_money_bid(&s, x_final),
                        bid: Some(x_final),
                    },
                    salt,
                    label,
                    roster_kind,
                ),
                used_tries,
                true,
            ));
        }

        let bid_over = if screen.bid_max > 0 {
            bid_excess.saturating_sub(screen.bid_max) as f32
        } else {
            0.0
        };
        let val_over = if screen.bid_tol > 0.0 {
            (val_err - screen.bid_tol).max(0.0)
        } else {
            0.0
        };
        let search_over = if screen.screen_n1 > 0 && screen.screen_tol > 0.0 {
            (search_err - screen.screen_tol).max(0.0)
        } else {
            0.0
        };
        let static_pen = if static_ok { 0.0 } else { 1000.0 };
        let cand_score = static_pen
            + bid_over * 10.0
            + val_over * 100.0
            + search_over * 50.0
            + (bid_excess as f32) * 0.1
            + val_err
            + search_err;
        if best.as_ref().is_none_or(|b| cand_score < b.0) {
            best = Some((cand_score, s, x, salt));
        }
    }

    let (_, best_s, best_x, best_salt) = best.expect("at least one attempt");
    let x_final = (best_x + jitter_i).clamp(-EVEN_BID_MAX, EVEN_BID_MAX);
    Ok((
        (
            MatchStart::Ready {
                state: with_money_bid(&best_s, x_final),
                bid: Some(x_final),
            },
            best_salt,
            label,
            roster_kind,
        ),
        used_tries,
        false,
    ))
}

#[allow(clippy::too_many_arguments)]
fn build_starts_parallel(
    a: &Player,
    b: &Player,
    pairs: usize,
    opening_turns: u32,
    handicap: i16,
    opening_max: u32,
    opening_decay: f32,
    turn_cap: u16,
    points_to_win: u8,
    plan: &[PairMapSpec],
    rplan: Option<&[RosterKind]>,
    nplan: Option<&[NecroMixRegime]>,
    jitters: &[i16],
    screen: EvalScreenConfig,
    pair_seeds: &[u64],
    threads: usize,
) -> Result<Vec<(MatchStart, u64, String, Option<RosterKind>)>> {
    if pairs == 0 {
        return Ok(Vec::new());
    }
    let t0 = Instant::now();
    let slots: Mutex<Vec<Option<(MatchStart, u64, String, Option<RosterKind>)>>> =
        Mutex::new(vec![None; pairs]);
    let err: Mutex<Option<Error>> = Mutex::new(None);
    let next = AtomicUsize::new(0);
    let total_tries = AtomicU64::new(0);
    let accepted = AtomicU64::new(0);
    let fallbacks = AtomicU64::new(0);
    let n_workers = threads.max(1).min(pairs);

    thread_scope(|sc| {
        for _ in 0..n_workers {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= pairs || err.lock().unwrap().is_some() {
                    return;
                }
                let mut pair_rng = ChaCha8Rng::seed_from_u64(pair_seeds[i]);
                match build_match_start_screened(
                    a,
                    b,
                    opening_turns,
                    handicap,
                    opening_max,
                    opening_decay,
                    turn_cap,
                    points_to_win,
                    plan[i],
                    rplan.map(|p| p[i]),
                    nplan.map(|p| p[i]),
                    jitters[i],
                    screen,
                    &mut pair_rng,
                ) {
                    Ok((entry, tries, ok)) => {
                        total_tries.fetch_add(u64::from(tries), Relaxed);
                        if ok {
                            accepted.fetch_add(1, Relaxed);
                        } else {
                            fallbacks.fetch_add(1, Relaxed);
                        }
                        slots.lock().unwrap()[i] = Some(entry);
                    }
                    Err(e) => *err.lock().unwrap() = Some(e),
                }
            });
        }
    });

    if let Some(e) = err.into_inner().unwrap() {
        return Err(e);
    }
    if screen.enabled() {
        eprintln!(
            "  eval-screen: {pairs} pairs in {:.1}s ({} accepted, {} fallback, {} total tries)",
            t0.elapsed().as_secs_f64(),
            accepted.load(Relaxed),
            fallbacks.load(Relaxed),
            total_tries.load(Relaxed),
        );
    }
    Ok(slots
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|o| o.expect("pair start built"))
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn resolve_match_start(
    start: &MatchStart,
    salt: u64,
    a: &Player,
    b: &Player,
    opening_turns: u32,
    even_bid_on: bool,
    turn_cap: u16,
    points_to_win: u8,
    jitter: i16,
    unpaired: bool,
    a_first: bool,
    pair_bid_slot: &Mutex<Option<i16>>,
    bids_log: &Mutex<Vec<i16>>,
) -> Result<MinionsState> {
    match start {
        MatchStart::State(s) if opening_turns > 0 && even_bid_on => {
            // The greedy solver has no net of its own: its "bid" read A's stale steps-format value head
            // (money-blind), which pinned it near a bound and left one seat dollars ahead (gen 68 vs
            // greedy: the first mover won 30 of 32, 2026-11-13). A solver seat takes the other's bid.
            let compute_bid = || -> Result<i16> {
                let x = match (a.solver, b.solver) {
                    (false, true) => player_even_bid(a, s, salt)?,
                    (true, false) => player_even_bid(b, s, salt)?,
                    _ => (player_even_bid(a, s, salt)? + player_even_bid(b, s, salt)?) / 2,
                };
                Ok((x + jitter).clamp(-EVEN_BID_MAX, EVEN_BID_MAX))
            };
            let x = if !unpaired {
                let mut slot = pair_bid_slot.lock().unwrap();
                match *slot {
                    Some(v) => v,
                    None => {
                        let v = compute_bid()?;
                        *slot = Some(v);
                        v
                    }
                }
            } else {
                compute_bid()?
            };
            if a_first {
                bids_log.lock().unwrap().push(x);
            }
            Ok(with_money_bid(s, x))
        }
        MatchStart::Ready { state, bid } => {
            if a_first {
                if let Some(x) = *bid {
                    bids_log.lock().unwrap().push(x);
                }
            }
            Ok(state.clone())
        }
        MatchStart::State(s) => Ok(s.clone()),
        MatchStart::BidOnMap {
            graveyards,
            water,
            roster,
            avail,
            necros,
        } => {
            let sp_wave = match_spells_wave();
            let base0 = resolve_bid_on_map_state_wave(
                0,
                *graveyards,
                *water,
                *roster,
                *avail,
                *necros,
                turn_cap,
                points_to_win,
                sp_wave,
                salt ^ 0x5EED_59E1_1500_0002,
            );
            let compute_bid = || -> Result<i16> {
                if base0.is_canonical_classic() {
                    let x = match (a.solver, b.solver) {
                        (false, true) => player_bid_on_map(a, *graveyards, *water, turn_cap, salt)?,
                        (true, false) => player_bid_on_map(b, *graveyards, *water, turn_cap, salt)?,
                        _ => {
                            (player_bid_on_map(a, *graveyards, *water, turn_cap, salt)?
                                + player_bid_on_map(b, *graveyards, *water, turn_cap, salt)?)
                                / 2
                        }
                    };
                    Ok(x)
                } else {
                    let x = match (a.solver, b.solver) {
                        (false, true) => player_even_bid(a, &base0, salt)?,
                        (true, false) => player_even_bid(b, &base0, salt)?,
                        _ => (player_even_bid(a, &base0, salt)? + player_even_bid(b, &base0, salt)?)
                            / 2,
                    };
                    Ok(x.clamp(BID_MIN, BID_MAX))
                }
            };
            let x = if !unpaired {
                let mut slot = pair_bid_slot.lock().unwrap();
                match *slot {
                    Some(v) => v,
                    None => {
                        let v = compute_bid()?;
                        *slot = Some(v);
                        v
                    }
                }
            } else {
                compute_bid()?
            };
            let st = resolve_bid_on_map_state_wave(
                x,
                *graveyards,
                *water,
                *roster,
                *avail,
                *necros,
                turn_cap,
                points_to_win,
                sp_wave,
                salt ^ 0x5EED_59E1_1500_0003,
            );
            Ok(st)
        }
    }
}

/// Match between two players (classic rosters; see [`play_match_with_rosters`] for `--eval-rosters`).
#[allow(clippy::too_many_arguments)]
pub fn play_match(
    a: &Player,
    b: &Player,
    pairs: usize,
    opening_turns: u32,
    handicap: i16,
    even_bid_on: bool,
    opening_max: u32,
    opening_decay: f32,
    turn_cap: u16,
    points_to_win: u8,
    random_maps: bool,
    water_maps: bool,
    std_map_frac: f64,
    seed: u64,
    threads: usize,
) -> Result<(f64, [u32; 3])> {
    play_match_with_rosters(
        a,
        b,
        pairs,
        opening_turns,
        handicap,
        even_bid_on,
        opening_max,
        opening_decay,
        turn_cap,
        points_to_win,
        random_maps,
        water_maps,
        std_map_frac,
        None,
        seed,
        threads,
    )
}

/// Match between two players with optional `--eval-rosters` deterministic split scheduling.
/// Each pair's `(roster, avail)` is set on the base `MinionsState` BEFORE opening & color-swapping
/// so asymmetric matchups (e.g. `asym4` K+W vs R+G and asymmetric `random`) are strictly side-balanced.
#[allow(clippy::too_many_arguments)]
pub fn play_match_with_rosters(
    a: &Player,
    b: &Player,
    pairs: usize,
    opening_turns: u32,
    handicap: i16,
    even_bid_on: bool,
    opening_max: u32,
    opening_decay: f32,
    turn_cap: u16,
    points_to_win: u8,
    random_maps: bool,
    water_maps: bool,
    std_map_frac: f64,
    eval_rosters: Option<&[(RosterKind, f64)]>,
    seed: u64,
    threads: usize,
) -> Result<(f64, [u32; 3])> {
    play_match_with_rosters_screened(
        a,
        b,
        pairs,
        opening_turns,
        handicap,
        even_bid_on,
        opening_max,
        opening_decay,
        turn_cap,
        points_to_win,
        random_maps,
        water_maps,
        std_map_frac,
        eval_rosters,
        EvalScreenConfig::default(),
        seed,
        threads,
    )
}

/// Match between two players with optional `--eval-rosters` split scheduling and opening
/// pre-screening ([`EvalScreenConfig`]). When `fixed.is_none() && even_bid_on`, pair starts and
/// even-bid screening run in parallel across `pairs` via deterministic per-pair seeds.
#[allow(clippy::too_many_arguments)]
pub fn play_match_with_rosters_screened(
    a: &Player,
    b: &Player,
    pairs: usize,
    opening_turns: u32,
    handicap: i16,
    even_bid_on: bool,
    opening_max: u32,
    opening_decay: f32,
    turn_cap: u16,
    points_to_win: u8,
    random_maps: bool,
    water_maps: bool,
    std_map_frac: f64,
    eval_rosters: Option<&[(RosterKind, f64)]>,
    screen: EvalScreenConfig,
    seed: u64,
    threads: usize,
) -> Result<(f64, [u32; 3])> {
    play_match_with_rosters_necros_screened(
        a,
        b,
        pairs,
        opening_turns,
        handicap,
        even_bid_on,
        opening_max,
        opening_decay,
        turn_cap,
        points_to_win,
        random_maps,
        water_maps,
        std_map_frac,
        eval_rosters,
        None,
        screen,
        seed,
        threads,
    )
}

/// Match between two players with optional `--eval-rosters`, `--eval-necros`, and opening
/// pre-screening ([`EvalScreenConfig`]). When `fixed.is_none() && even_bid_on`, pair starts and
/// even-bid screening run in parallel across `pairs` via deterministic per-pair seeds.
#[allow(clippy::too_many_arguments)]
pub fn play_match_with_rosters_necros_screened(
    a: &Player,
    b: &Player,
    pairs: usize,
    opening_turns: u32,
    handicap: i16,
    even_bid_on: bool,
    opening_max: u32,
    opening_decay: f32,
    turn_cap: u16,
    points_to_win: u8,
    random_maps: bool,
    water_maps: bool,
    std_map_frac: f64,
    eval_rosters: Option<&[(RosterKind, f64)]>,
    eval_necros: Option<&[(NecroMixRegime, f64)]>,
    screen: EvalScreenConfig,
    seed: u64,
    threads: usize,
) -> Result<(f64, [u32; 3])> {
    ensure!(
        points_to_win >= 1,
        "steps-match: --points-to-win must be >= 1, got {points_to_win}"
    );
    ensure!(
        std_map_frac.is_finite() && (0.0..=1.0).contains(&std_map_frac),
        "steps-match: --std-map-frac must be in [0, 1], got {std_map_frac}"
    );
    let finish_fail0 = finish_moves_fail_count();
    let sat_fallback0 = exact_sat_fallback_count();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let jitter: i16 = env::var("MATCH_MONEY_JITTER").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let jitters: Vec<i16> = (0..pairs).map(|_| if jitter > 0 { rng.gen_range(-jitter..=jitter) } else { 0 }).collect();
    let unpaired = env::var("MATCH_NET_UNPAIRED").is_ok_and(|v| v == "1") && !a.solver && !b.solver;
    let fixed = MATCH_STARTS.get().map(Vec::as_slice);
    let plan1 = if fixed.is_none() {
        plan_pair_maps(pairs, random_maps, water_maps, std_map_frac, &mut rng)
    } else {
        vec![PairMapSpec::Default; pairs]
    };
    let rplan1: Option<Vec<RosterKind>> = eval_rosters
        .filter(|_| fixed.is_none())
        .map(|spec| plan_pair_rosters(pairs, spec));
    let nplan1: Option<Vec<NecroMixRegime>> = eval_necros
        .filter(|_| fixed.is_none())
        .map(|spec| plan_pair_necros(pairs, spec));
    let starts: Vec<(MatchStart, u64, String, Option<RosterKind>)> =
        if fixed.is_none() && even_bid_on {
            let pair_seeds: Vec<u64> = (0..pairs).map(|_| rng.gen()).collect();
            build_starts_parallel(
                a,
                b,
                pairs,
                opening_turns,
                handicap,
                opening_max,
                opening_decay,
                turn_cap,
                points_to_win,
                &plan1,
                rplan1.as_deref(),
                nplan1.as_deref(),
                &jitters,
                screen,
                &pair_seeds,
                threads,
            )?
        } else {
            (0..pairs)
                .map(|i| {
                    build_match_start(
                        a,
                        b,
                        opening_turns,
                        handicap,
                        opening_max,
                        opening_decay,
                        turn_cap,
                        points_to_win,
                        plan1[i],
                        rplan1.as_ref().map(|p| p[i]),
                        nplan1.as_ref().map(|p| p[i]),
                        fixed,
                        i,
                        &mut rng,
                    )
                })
                .collect()
        };
    let starts2: Vec<(MatchStart, u64, String, Option<RosterKind>)> = if unpaired {
        let plan2 = if fixed.is_none() {
            plan_pair_maps(pairs, random_maps, water_maps, std_map_frac, &mut rng)
        } else {
            vec![PairMapSpec::Default; pairs]
        };
        let rplan2: Option<Vec<RosterKind>> = eval_rosters
            .filter(|_| fixed.is_none())
            .map(|spec| plan_pair_rosters(pairs, spec));
        let nplan2: Option<Vec<NecroMixRegime>> = eval_necros
            .filter(|_| fixed.is_none())
            .map(|spec| plan_pair_necros(pairs, spec));
        if fixed.is_none() && even_bid_on {
            let pair_seeds2: Vec<u64> = (0..pairs).map(|_| rng.gen()).collect();
            build_starts_parallel(
                a,
                b,
                pairs,
                opening_turns,
                handicap,
                opening_max,
                opening_decay,
                turn_cap,
                points_to_win,
                &plan2,
                rplan2.as_deref(),
                nplan2.as_deref(),
                &jitters,
                screen,
                &pair_seeds2,
                threads,
            )?
        } else {
            (0..pairs)
                .map(|i| {
                    build_match_start(
                        a,
                        b,
                        opening_turns,
                        handicap,
                        opening_max,
                        opening_decay,
                        turn_cap,
                        points_to_win,
                        plan2[i],
                        rplan2.as_ref().map(|p| p[i]),
                        nplan2.as_ref().map(|p| p[i]),
                        fixed,
                        pairs + i,
                        &mut rng,
                    )
                })
                .collect()
        }
    } else {
        Vec::new()
    };
    let bids_log: Mutex<Vec<i16>> = Mutex::new(Vec::new());
    let pair_bids: Vec<Mutex<Option<i16>>> = (0..pairs).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let show = env::var("STEPS_SHOW").is_ok();
    let serial = env::var("STEPS_PAIR_SERIAL").is_ok_and(|v| v == "1");
    let pair_outcomes: Mutex<Vec<[Option<(Outcome, bool, [NecroSpec; 2])>; 2]>> =
        Mutex::new(vec![[None, None]; pairs]);
    let err: Mutex<Option<Error>> = Mutex::new(None);
    let max_turns = 200usize * usize::from(points_to_win.max(1));
    let run_game = |i: usize, a_first: bool| -> Result<(Outcome, bool, [NecroSpec; 2])> {
        let (start, salt, map_label, roster_kind) = if unpaired && !a_first {
            &starts2[i]
        } else {
            &starts[i]
        };
        let mut real = resolve_match_start(
            start,
            *salt,
            a,
            b,
            opening_turns,
            even_bid_on,
            turn_cap,
            points_to_win,
            jitters[i],
            unpaired,
            a_first,
            &pair_bids[i],
            &bids_log,
        )?;
        let game_necros = real.necros;
        let mut turns = 0;
        let mut log: Vec<Value> = Vec::new();
        while !Minions::outcome(&real).is_terminal() && turns < max_turns {
            let a_moves = (real.side == 0) == a_first;
            let p = if a_moves { a } else { b };
            if match_logging() {
                let t_salt = salt ^ turns as u64;
                let (next_state, search, shadow) = if MATCH_SHADOW.load(Ordering::Relaxed) {
                    let o = if a_moves { b } else { a };
                    if serial {
                        let sh = o.turn_logged(&real, t_salt)?.1;
                        let (nx, sr) = p.turn_logged(&real, t_salt)?;
                        (nx, sr, sh)
                    } else {
                        thread::scope(|ss| -> Result<_> {
                            let h = ss.spawn(|| o.turn_logged(&real, t_salt));
                            let (nx, sr) = p.turn_logged(&real, t_salt)?;
                            let sh = h
                                .join()
                                .unwrap_or_else(|_| Err(anyhow!("shadow turn thread panicked")))?
                                .1;
                            Ok((nx, sr, sh))
                        })?
                    }
                } else {
                    let (nx, sr) = p.turn_logged(&real, t_salt)?;
                    (nx, sr, None)
                };
                log.push(json!({
                    "pos": board_hex(&real),
                    "turn": real.turn,
                    "side": real.side,
                    "mover": if a_moves { "a" } else { "b" },
                    "search": search,
                    "shadow": shadow,
                }));
                real = next_state;
            } else {
                real = p.turn(&real, salt ^ turns as u64)?;
            }
            turns += 1;
            if show {
                eprintln!(
                    "--- pair {i} game {} turn {turns}: {} moved\n{}",
                    if a_first { 1 } else { 2 },
                    if a_moves { "A" } else { "B" },
                    real.render()
                );
            }
        }
        let res = Minions::outcome(&real);
        let adjudicated = real.at_turn_cap();
        if let Some(m) = MATCH_LOG.get() {
            let mut g = m.lock().unwrap();
            let roster_lbl = roster_kind.map_or("classic", eval_roster_label);
            let line = json!({
                "pair": i,
                "a_first": a_first,
                "map": map_label,
                "roster": roster_lbl,
                "necros": [game_necros[0].name(), game_necros[1].name()],
                "adjudicated": adjudicated,
                "a": g.1,
                "b": g.2,
                "winner": real.winner,
                "final": board_hex(&real),
                "final_turn": real.turn,
                "turns": log,
            });
            writeln!(g.0, "{line}")?;
            g.0.flush()?;
        }
        Ok((res, adjudicated, game_necros))
    };
    if serial {
        thread::scope(|sc| {
            for _ in 0..threads.max(1) {
                sc.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= pairs || err.lock().unwrap().is_some() {
                        return;
                    }
                    match run_game(i, true).and_then(|r1| Ok((r1, run_game(i, false)?))) {
                        Ok((r1, r2)) => {
                            pair_outcomes.lock().unwrap()[i] = [Some(r1), Some(r2)];
                        }
                        Err(e) => *err.lock().unwrap() = Some(e),
                    }
                });
            }
        });
    } else {
        // Flat `2 * pairs` work queue across `2 * threads` workers (same peak concurrency as
        // `threads` pairs × 2 nested games, without fast games stalling on slow pair twins).
        let total_games = 2 * pairs;
        let n_workers = (2 * threads.max(1)).min(total_games.max(1));
        thread::scope(|sc| {
            for _ in 0..n_workers {
                sc.spawn(|| loop {
                    let g = next.fetch_add(1, Ordering::Relaxed);
                    if g >= total_games || err.lock().unwrap().is_some() {
                        return;
                    }
                    let i = g / 2;
                    let a_first = (g % 2) == 0;
                    match run_game(i, a_first) {
                        Ok(r) => {
                            pair_outcomes.lock().unwrap()[i][usize::from(!a_first)] = Some(r);
                        }
                        Err(e) => *err.lock().unwrap() = Some(e),
                    }
                });
            }
        });
    }
    if let Some(e) = err.into_inner().unwrap() {
        return Err(e);
    }
    let mut wdl = [0u32; 3];
    let mut score = 0f64;
    let (mut std_score, mut std_games) = (0f64, 0u32);
    let (mut rand_score, mut rand_games) = (0f64, 0u32);
    let (mut first_wins, mut split_pairs) = (0u32, 0u32);
    let roster_idx = |k: RosterKind| -> usize {
        match k {
            RosterKind::TechlineVar => 0,
            RosterKind::Random => 1,
            RosterKind::Classic => 2,
            RosterKind::Asym4 => 3,
            RosterKind::Catalog => 4,
        }
    };
    let mut roster_scores = [0.0f64; 5];
    let mut roster_wdl = [[0u32; 3]; 5];
    // Per-necro stats (indexed by A's Necro name): (a_score_sum, [w, l, d], adjudicated_games).
    let mut necro_stats: HashMap<&'static str, (f64, [u32; 3], u32)> = HashMap::new();
    let mut saw_non_basic_necro = false;
    for (i, slot) in pair_outcomes.into_inner().unwrap().into_iter().enumerate() {
        let res = [slot[0].expect("game 1 outcome"), slot[1].expect("game 2 outcome")];
        let mut pair_a = 0;
        for (k, (r, adjudicated, necros)) in res.iter().enumerate() {
            let a_first = k == 0;
            let (label, rkind) = if unpaired && !a_first {
                (starts2[i].2.as_str(), starts2[i].3)
            } else {
                (starts[i].2.as_str(), starts[i].3)
            };
            first_wins += u32::from(*r == Outcome::FirstWins);
            let (g_score, wdl_idx) = match r {
                Outcome::FirstWins | Outcome::SecondWins => {
                    if (*r == Outcome::FirstWins) == a_first {
                        wdl[0] += 1;
                        pair_a += 1;
                        (1.0, 0)
                    } else {
                        wdl[1] += 1;
                        (0.0, 1)
                    }
                }
                _ => {
                    wdl[2] += 1;
                    (0.5, 2)
                }
            };
            score += g_score;
            if label.starts_with("std:") {
                std_score += g_score;
                std_games += 1;
            } else if label == "random" {
                rand_score += g_score;
                rand_games += 1;
            }
            if let Some(rk) = rkind {
                let ri = roster_idx(rk);
                roster_scores[ri] += g_score;
                roster_wdl[ri][wdl_idx] += 1;
            }
            if !necros[0].is_basic() || !necros[1].is_basic() {
                saw_non_basic_necro = true;
            }
            let a_necro = necros[usize::from(!a_first)].name();
            let entry = necro_stats.entry(a_necro).or_insert((0.0, [0; 3], 0));
            entry.0 += g_score;
            entry.1[wdl_idx] += 1;
            entry.2 += u32::from(*adjudicated);
        }
        if pair_a == 1 {
            split_pairs += 1;
        }
    }
    eprintln!(
        "first seat won {first_wins} of {} games; {split_pairs} of {pairs} pairs split 1-1 by seat",
        2 * pairs
    );
    if std_games > 0 || (std_map_frac > 0.0 && rand_games > 0) {
        let std_avg = if std_games > 0 {
            std_score / std_games as f64
        } else {
            0.0
        };
        let rand_avg = if rand_games > 0 {
            rand_score / rand_games as f64
        } else {
            0.0
        };
        eprintln!("  maps: std {std_avg:.3} ({std_games}g) / rand {rand_avg:.3} ({rand_games}g)");
    }
    if eval_rosters.is_some() {
        let kinds = [
            RosterKind::TechlineVar,
            RosterKind::Random,
            RosterKind::Classic,
            RosterKind::Asym4,
            RosterKind::Catalog,
        ];
        let mut parts = Vec::new();
        for kind in kinds {
            let ri = roster_idx(kind);
            let g = roster_wdl[ri][0] + roster_wdl[ri][1] + roster_wdl[ri][2];
            if g > 0 {
                let avg = roster_scores[ri] / f64::from(g);
                parts.push(format!(
                    "{} {:.3} ({g}g: {}-{}-{})",
                    eval_roster_label(kind),
                    avg,
                    roster_wdl[ri][0],
                    roster_wdl[ri][1],
                    roster_wdl[ri][2],
                ));
            }
        }
        if !parts.is_empty() {
            println!("  rosters: {}", parts.join(" | "));
        }
    }
    if eval_necros.is_some() || saw_non_basic_necro {
        let mut parts = Vec::new();
        for cat in &NECRO_CATALOG_WAVE3 {
            if let Some(&(ns, nwdl, adj)) = necro_stats.get(cat.name) {
                let g = nwdl[0] + nwdl[1] + nwdl[2];
                if g > 0 {
                    let avg = ns / f64::from(g);
                    let adj_pct = 100.0 * f64::from(adj) / f64::from(g);
                    parts.push(format!(
                        "{} {:.3} ({g}g: {}-{}-{}, adj {:.0}%)",
                        cat.name, avg, nwdl[0], nwdl[1], nwdl[2], adj_pct
                    ));
                }
            }
        }
        if !parts.is_empty() {
            println!("  necros: {}", parts.join(" | "));
        }
    }
    let mut bl = bids_log.into_inner().unwrap();
    if !bl.is_empty() {
        bl.sort_unstable();
        eprintln!(
            "post-opening bids ($ to blue): min {} median {} max {}",
            bl[0],
            bl[bl.len() / 2],
            bl[bl.len() - 1]
        );
    }
    let finish_moves_fail = finish_moves_fail_count().saturating_sub(finish_fail0);
    let sat_fallback = exact_sat_fallback_count().saturating_sub(sat_fallback0);
    eprintln!(
        "  realizer alarms: finish_moves_fail={finish_moves_fail} sat_fallback={sat_fallback}"
    );
    Ok((score / (2 * pairs) as f64, wdl))
}

/// One seat in a paired Generaling + Multi-Board match (`lattice-match --generaling`).
#[derive(Clone)]
pub struct GeneralingPlayer {
    pub board_eval: Arc<dyn LatticeEval>,
    pub gen_eval: Arc<dyn GeneralingEval>,
    pub n1_stage1: u32,
    pub n1_stage2: u32,
    pub inflight: usize,
    pub params: T1Params,
    pub ev_mode: EvMode,
    pub greedy_techline: bool,
    pub ply3_ebm: bool,
}

/// Configuration for [`play_generaling_match`].
#[derive(Clone, Debug)]
pub struct GeneralingMatchConfig {
    pub pairs: usize,
    pub num_boards: u8,
    pub points_to_win: u8,
    pub mp_probs: Vec<(u8, f64)>,
    pub turn_cap: u16,
    pub spells_wave: u8,
    pub handicap: i16,
    pub even_bid: bool,
    pub even_bid_min: i16,
    pub even_bid_max: i16,
    pub adv_necro_sel: bool,
    pub random_maps: bool,
    pub water_maps: bool,
    pub threads: usize,
    pub seed: u64,
}

/// Summary counts returned by [`play_generaling_match`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeneralingMatchResult {
    pub a_wins: u32,
    pub b_wins: u32,
    pub draws: u32,
    pub total_turns: u64,
    pub cap_hits: u32,
}

impl GeneralingMatchResult {
    #[inline]
    pub fn score_a(&self) -> f64 {
        let total = f64::from(self.a_wins + self.b_wins + self.draws);
        if total <= 0.0 {
            0.5
        } else {
            (f64::from(self.a_wins) + 0.5 * f64::from(self.draws)) / total
        }
    }
}

/// Play `cfg.pairs` color-swapped paired games between `a` and `b` using [`Tier1::run_two_stage`]
/// (supporting Phase 1.0 head-to-head vs `--greedy-techline`, Phase 1.1 `--ply3-ebm`, and
/// Phase 2 multi-board `B = 1..=5`).
///
/// Schedules `2 * pairs` individual game tasks across `cfg.threads.min(2 * pairs)` threads
/// (after initializing each pair's shared start state in parallel) so `GATE_THREADS=16`
/// utilizes all 16 physical cores with zero end-of-gate pair stragglers.
pub fn play_generaling_match(
    a: &GeneralingPlayer,
    b: &GeneralingPlayer,
    cfg: &GeneralingMatchConfig,
) -> Result<GeneralingMatchResult> {
    let pairs = cfg.pairs.max(1);
    let total_games = pairs.saturating_mul(2);
    let nb = cfg.num_boards.clamp(1, B_MAX as u8);
    let rmap_frac = if cfg.random_maps || cfg.water_maps {
        1.0
    } else {
        0.0
    };
    let water_frac = if cfg.water_maps { 1.0 } else { 0.0 };
    let min_h = cfg.even_bid_min.clamp(-EVEN_BID_MAX, EVEN_BID_MAX);
    let max_h = cfg.even_bid_max.clamp(min_h, EVEN_BID_MAX);

    // Phase 1: Initialize each pair's shared color-swapped Turn-0 start state once in parallel.
    let init_threads = cfg.threads.max(1).min(pairs);
    let next_init = AtomicUsize::new(0);
    let pair_starts_raw: Vec<Mutex<Option<(MatchState, u64, u32)>>> =
        (0..pairs).map(|_| Mutex::new(None)).collect();
    thread_scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(init_threads);
        for _ in 0..init_threads {
            let ni_ref = &next_init;
            let ps_ref = &pair_starts_raw;
            handles.push(scope.spawn(move || -> Result<()> {
                loop {
                    let pair_idx = ni_ref.fetch_add(1, Relaxed);
                    if pair_idx >= pairs {
                        break;
                    }
                    let pair_seed =
                        cfg.seed ^ ((pair_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut start_rng = ChaCha8Rng::seed_from_u64(pair_seed);
                    let p2w =
                        sample_p2w_from_probs(&cfg.mp_probs, cfg.points_to_win, &mut start_rng);
                    let eff_turn_cap = cfg.turn_cap.saturating_mul(u16::from(p2w));
                    let init_h = if cfg.even_bid { 0 } else { cfg.handicap };
                    let mut start_ms = init_generaling_match_state(
                        nb,
                        p2w,
                        eff_turn_cap,
                        cfg.spells_wave,
                        init_h,
                        rmap_frac,
                        water_frac,
                        cfg.adv_necro_sel,
                        &mut start_rng,
                    )?;
                    if cfg.even_bid {
                        let va = eval_generaling_bid_values(
                            &start_ms,
                            min_h,
                            max_h,
                            a.board_eval.as_ref(),
                            a.gen_eval.as_ref(),
                            pair_seed ^ 0x6269_6441,
                        )?;
                        let vb = eval_generaling_bid_values(
                            &start_ms,
                            min_h,
                            max_h,
                            b.board_eval.as_ref(),
                            b.gen_eval.as_ref(),
                            pair_seed ^ 0x6269_6442,
                        )?;
                        let avg: Vec<f32> = va
                            .iter()
                            .zip(vb.iter())
                            .map(|(&x, &y)| 0.5 * (x + y))
                            .collect();
                        let (fair_h, _) =
                            pick_best_generaling_bid(&avg, min_h, even_bid_target(0));
                        apply_generaling_bid_handicap(&mut start_ms, fair_h);
                    }
                    let max_plies = if eff_turn_cap == 0 {
                        200u32
                    } else {
                        u32::from(eff_turn_cap).saturating_mul(2).saturating_add(8)
                    };
                    *ps_ref[pair_idx].lock().unwrap() = Some((start_ms, pair_seed, max_plies));
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| anyhow!("generaling match init thread panicked"))??;
        }
        Ok(())
    })?;
    let mut pair_starts: Vec<(MatchState, u64, u32)> = pair_starts_raw
        .into_iter()
        .map(|m| m.into_inner().unwrap().expect("pair start initialized"))
        .collect();
    // Dispatch longest (`p2w=3`, then `p2w=2`, then `p2w=1`) pairs first so multi-point games
    // never land at the tail of the match and leave 15/16 threads idle waiting on 1 straggler.
    pair_starts.sort_by(|x, y| y.2.cmp(&x.2));

    // Phase 2: Schedule `2 * pairs` individual game tasks across `cfg.threads.min(2 * pairs)`.
    let threads = cfg.threads.max(1).min(total_games);
    let next_game = AtomicUsize::new(0);
    let per_thread: Result<Vec<GeneralingMatchResult>> = thread_scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let ng_ref = &next_game;
            let ps_ref = &pair_starts;
            handles.push(scope.spawn(move || -> Result<GeneralingMatchResult> {
                let mut acc = GeneralingMatchResult::default();
                loop {
                    let task_idx = ng_ref.fetch_add(1, Relaxed);
                    if task_idx >= total_games {
                        break;
                    }
                    let pair_idx = task_idx / 2;
                    let swap_idx = (task_idx % 2) as u8;
                    let (ref start_ms, pair_seed, max_plies) = ps_ref[pair_idx];
                    let mut ms = start_ms.clone();
                    let (p0, p1) = if swap_idx == 0 { (a, b) } else { (b, a) };
                    for ply in 0..max_plies {
                        if ms.winner != 0 {
                            break;
                        }
                        let mover = if ms.side == 0 { p0 } else { p1 };
                        let ts_cfg = TwoStageConfig {
                            t1_params: mover.params.clone(),
                            n1_stage1: mover.n1_stage1,
                            n1_stage2: mover.n1_stage2,
                            menu_visits: effective_menu_visits(mover.n1_stage2, None),
                            inflight: mover.inflight.max(1),
                            ev_mode: mover.ev_mode,
                            ply3_ebm: mover.ply3_ebm,
                            greedy_techline: mover.greedy_techline,
                            self_play: false,
                            seed: pair_seed
                                ^ (u64::from(swap_idx).wrapping_shl(48))
                                ^ (u64::from(ply).wrapping_mul(0x517c_c1b7_2722_0a95)),
                            ..TwoStageConfig::default()
                        };
                        let _ = Tier1::run_two_stage(
                            &mut ms,
                            mover.board_eval.as_ref(),
                            mover.gen_eval.as_ref(),
                            &ts_cfg,
                        )?;
                        acc.total_turns += 1;
                    }
                    if ms.turn_cap > 0 && ms.turn >= ms.turn_cap {
                        acc.cap_hits = acc.cap_hits.saturating_add(1);
                    }
                    let a_is_side0 = swap_idx == 0;
                    match ms.winner {
                        1 => {
                            if a_is_side0 {
                                acc.a_wins += 1;
                            } else {
                                acc.b_wins += 1;
                            }
                        }
                        2 => {
                            if a_is_side0 {
                                acc.b_wins += 1;
                            } else {
                                acc.a_wins += 1;
                            }
                        }
                        _ => acc.draws += 1,
                    }
                }
                Ok(acc)
            }));
        }
        let mut outs = Vec::with_capacity(handles.len());
        for h in handles {
            outs.push(h.join().map_err(|_| anyhow!("generaling match thread panicked"))??);
        }
        Ok(outs)
    });

    let mut total = GeneralingMatchResult::default();
    for r in per_thread? {
        total.a_wins += r.a_wins;
        total.b_wins += r.b_wins;
        total.draws += r.draws;
        total.total_turns += r.total_turns;
        total.cap_hits += r.cap_hits;
    }
    Ok(total)
}

/// The step player (seat A, `steps`) against the old sampled-AZ MCTS
/// (`seat` with `params`). Pairs share a bid start (each side's own bid,
/// averaged) with seats swapped. Each round, the old MCTS moves in every live
/// game where it is to move in one lockstep batch (as its own eval did), and
/// the step player moves in the rest on `threads` threads. Returns A's score
/// and (A wins, B wins, draws), plus mean turns of A's wins and losses.
pub fn play_vs_mcts(
    steps: &Player,
    seat: &crate::eval::Seat,
    params: &playground_core::sampled_mcts::SampledParams,
    pairs: usize,
    seed: u64,
    threads: usize,
    equal_time: bool,
) -> anyhow::Result<(f64, [u32; 3], (f64, f64))> {
    use crate::game::{Minions, MinionsState};
    use crate::turn::{realize, TurnSpec};
    use playground_core::{Game, Outcome};
    use rand::Rng;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let mcts_bid = crate::eval::bid_of(seat, params)?;
    struct G {
        real: MinionsState,
        steps_first: bool,
        salt: u64,
        turns: u32,
    }
    let mut games = Vec::with_capacity(2 * pairs);
    for _ in 0..pairs {
        let salt: u64 = rng.gen();
        let sb = f64::from(player_bid(steps, salt)?);
        let b = match mcts_bid {
            Some(m) => ((sb + m) / 2.0).trunc() as i16,
            None => sb as i16,
        };
        for steps_first in [true, false] {
            games.push(G {
                real: MinionsState::with_bid(b),
                steps_first,
                salt,
                turns: 0,
            });
        }
    }
    eprintln!("bids: steps per pair, mcts {mcts_bid:?}");
    let done = |g: &G| Minions::outcome(&g.real).is_terminal() || g.turns >= 200;
    let mut round = 0u32;
    // Wall time and moves per side; each side has the whole machine while it moves.
    let (mut t_mcts, mut n_mcts, mut t_steps, mut n_steps) = (0f64, 0usize, 0f64, 0usize);
    let per = |t: f64, n: usize| t / n.max(1) as f64;
    // Under `equal_time` the step budget is reset every round to what the
    // MCTS spent per move that round, at the step side's measured rate.
    let mut player = steps.clone();
    let mut expanded = 0f64;
    let mut last_rate = 0f64;
    let mut round_mcts = 0f64;
    loop {
        let live: Vec<usize> = (0..games.len()).filter(|&i| !done(&games[i])).collect();
        if live.is_empty() {
            break;
        }
        if round % 10 == 0 {
            eprintln!(
                "round {round}: {} live; s/move mcts {:.3} ({n_mcts}), steps {:.3} ({n_steps}); {} expansions",
                live.len(),
                per(t_mcts, n_mcts),
                per(t_steps, n_steps),
                player.expansions
            );
        }
        let steps_moves = |g: &G| (g.real.side == 0) == g.steps_first;
        // The old MCTS, batched over its games.
        let mi: Vec<usize> = live
            .iter()
            .copied()
            .filter(|&i| !steps_moves(&games[i]))
            .collect();
        if !mi.is_empty() {
            let t0 = std::time::Instant::now();
            let states: Vec<MinionsState> = mi.iter().map(|&i| games[i].real.clone()).collect();
            let plies: Vec<u32> = mi.iter().map(|&i| games[i].real.turn as u32).collect();
            let mut p = *params;
            p.seed = params.seed ^ (u64::from(round) << 32);
            let (specs, _, _) = crate::eval::pick_many(seat, &states, &plies, &p, false)?;
            for (&i, spec) in mi.iter().zip(specs) {
                let prev = games[i].real.clone();
                let next = realize(&prev, &spec).next;
                // A declaration that changes nothing would loop forever.
                games[i].real = if Minions::encode_state(&next) == Minions::encode_state(&prev) {
                    realize(&prev, &TurnSpec::empty()).next
                } else {
                    next
                };
                games[i].turns += 1;
            }
            round_mcts = t0.elapsed().as_secs_f64() / mi.len() as f64;
            t_mcts += t0.elapsed().as_secs_f64();
            n_mcts += mi.len();
        }
        // The step player, in parallel.
        // Games the old MCTS just finished are over.
        let si: Vec<usize> = live
            .iter()
            .copied()
            .filter(|&i| !mi.contains(&i) && !done(&games[i]) && steps_moves(&games[i]))
            .collect();
        if equal_time && last_rate > 0.0 && round_mcts > 0.0 {
            // Last round's rate (cost per expansion grows with the budget),
            // and a correction that pulls the cumulative totals together.
            let gap = (per(t_mcts, n_mcts) / per(t_steps, n_steps)).clamp(0.5, 2.0);
            player.expansions = ((last_rate * round_mcts * gap) as u64).clamp(100, 200_000);
        }
        let t0 = std::time::Instant::now();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let out: std::sync::Mutex<Vec<(usize, anyhow::Result<MinionsState>)>> =
            std::sync::Mutex::new(Vec::new());
        std::thread::scope(|sc| {
            for _ in 0..threads.max(1) {
                sc.spawn(|| loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&i) = si.get(k) else {
                        return;
                    };
                    let g = &games[i];
                    let r = player.turn(&g.real, g.salt ^ u64::from(g.turns));
                    out.lock().unwrap().push((i, r));
                });
            }
        });
        for (i, r) in out.into_inner().unwrap() {
            games[i].real = r?;
            games[i].turns += 1;
        }
        let dt = t0.elapsed().as_secs_f64();
        if !si.is_empty() && dt > 0.0 {
            last_rate = (player.expansions * si.len() as u64) as f64 / dt;
        }
        t_steps += dt;
        n_steps += si.len();
        expanded += (player.expansions * si.len() as u64) as f64;
        round += 1;
    }
    eprintln!(
        "time per move (machine-amortized): mcts {:.3}s over {n_mcts}, steps {:.3}s over {n_steps}; mean {:.0} expansions",
        per(t_mcts, n_mcts),
        per(t_steps, n_steps),
        expanded / n_steps.max(1) as f64
    );
    let (mut score, mut wdl) = (0f64, [0u32; 3]);
    let (mut win_turns, mut loss_turns) = (Vec::new(), Vec::new());
    for g in &games {
        match Minions::outcome(&g.real) {
            r @ (Outcome::FirstWins | Outcome::SecondWins) => {
                if (r == Outcome::FirstWins) == g.steps_first {
                    wdl[0] += 1;
                    score += 1.0;
                    win_turns.push(f64::from(g.real.turn));
                } else {
                    wdl[1] += 1;
                    loss_turns.push(f64::from(g.real.turn));
                }
            }
            _ => {
                wdl[2] += 1;
                score += 0.5;
            }
        }
    }
    let mean = |v: &[f64]| {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    };
    Ok((
        score / games.len() as f64,
        wdl,
        (mean(&win_turns), mean(&loss_turns)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::{ExpandOut, ExpandReq, LatticeEval, ValueOut};
    use crate::tier1::T1Params;

    #[test]
    fn outcome_codes() {
        // First player (mover 0) wins at turn 20; records from turn 12.
        assert_eq!(outcome_code(0, 1, 12, 20), 3 | (8 << 2));
        assert_eq!(outcome_code(1, 1, 12, 20), 1 | (8 << 2));
        assert_eq!(outcome_code(1, 2, 20, 20), 3);
        assert_eq!(outcome_code(0, 3, 5, 9), 2 | (4 << 2));
        // Unfinished game: unknown, whatever the turns.
        assert_eq!(outcome_code(0, 0, 5, 9), 0);
    }

    struct PanicEval;

    impl Evaluator for PanicEval {
        fn eval(&self, _views: &[View]) -> Result<Vec<f32>> {
            panic!("Player.eval must not be invoked when Player.lattice is Some");
        }
    }

    struct ConstLatticeEval;

    impl LatticeEval for ConstLatticeEval {
        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let exps = reqs
                .iter()
                .map(|r| ExpandOut {
                    logits: vec![0.0; r.slots.len()],
                    values: vec![0.5; r.slots.len()],
                    value: 0.5,
                    energy: f32::NAN,
                    trunk: None,
                })
                .collect();
            let vals = states
                .iter()
                .map(|_| ValueOut { v: 0.5, trunk: None })
                .collect();
            Ok((exps, vals))
        }
    }

    #[test]
    fn lattice_player_never_calls_steps_eval() {
        let lp = LatticePlay {
            eval: Arc::new(ConstLatticeEval),
            n1: 2,
            inflight: 1,
            params: T1Params::default(),
            secs: 0.0,
            cheap: None,
        };
        let p = Player {
            eval: Arc::new(PanicEval),
            expansions: 0,
            params: Params::default(),
            two_tier: None,
            lattice: Some(lp),
            solver: false,
        };
        let state = Minions::initial_state();
        let _ = player_bid(&p, 1).unwrap();
        let _ = player_even_bid(&p, &state, 1).unwrap();
        let _ = p.turn(&state, 1).unwrap();
    }

    #[test]
    fn t1x_spec_parses_lcb_and_lcbn() {
        let mut p = T1Params::default();
        assert_eq!(p.pick_lcb_c, 0.0);
        assert_eq!(p.pick_lcb_min_n, 15);

        // Single key leaves pick_lcb_min_n at its default of 15.
        apply_t1x_spec(&mut p, "lcb=0.12").unwrap();
        assert!((p.pick_lcb_c - 0.12).abs() < 1e-6);
        assert_eq!(p.pick_lcb_min_n, 15);

        // Comma-separated override of both keys.
        let mut p2 = T1Params::default();
        apply_t1x_spec(&mut p2, "bp=16,lcb=0.15,lcbn=20").unwrap();
        assert_eq!(p2.backup_p, 16.0);
        assert!((p2.pick_lcb_c - 0.15).abs() < 1e-6);
        assert_eq!(p2.pick_lcb_min_n, 20);

        // Plus-separated override (used in steps-match --b comma lists).
        let mut p3 = T1Params::default();
        apply_t1x_spec(&mut p3, "bp=16+lcb=0.12+lcbn=12+c=0.75").unwrap();
        assert_eq!(p3.backup_p, 16.0);
        assert!((p3.pick_lcb_c - 0.12).abs() < 1e-6);
        assert_eq!(p3.pick_lcb_min_n, 12);
        assert!((p3.c_puct - 0.75).abs() < 1e-6);

        // Explicit lcb=0 disables LCB; negative lcbn clamps cleanly to 0.
        apply_t1x_spec(&mut p3, "lcb=0,lcbn=-5").unwrap();
        assert_eq!(p3.pick_lcb_c, 0.0);
        assert_eq!(p3.pick_lcb_min_n, 0);

        // Error cases: malformed entry and unknown key.
        let mut p_err = T1Params::default();
        assert!(apply_t1x_spec(&mut p_err, "lcb").is_err());
        assert!(apply_t1x_spec(&mut p_err, "lcb_unknown=1").is_err());
    }

    #[test]
    fn t1x_spec_parses_stage2_gated_flags() {
        let p_def = T1Params::default();
        assert_eq!(p_def.core_pool_burst_cap, 0.0);
        assert_eq!(p_def.c_qspread, 0.0);
        assert_eq!(p_def.pw_c_deep_flat, 0.0);
        assert_eq!(p_def.pw_flat_std, 0.0);
        assert!(!p_def.pick_proven_win);
        assert!(!p_def.mutant_fast_hybrid);

        let mut p = T1Params::default();
        apply_t1x_spec(
            &mut p,
            "cpbcap=0.5+cqs=1.0+dcflat=2.0+pwflat=0.008+pwin=1+mfh=1",
        )
        .unwrap();
        assert!((p.core_pool_burst_cap - 0.5).abs() < 1e-6);
        assert!((p.c_qspread - 1.0).abs() < 1e-6);
        assert!((p.pw_c_deep_flat - 2.0).abs() < 1e-6);
        assert!((p.pw_flat_std - 0.008).abs() < 1e-6);
        assert!(p.pick_proven_win);
        assert!(p.mutant_fast_hybrid);

        // Explicit zero resets all flags back to OFF.
        apply_t1x_spec(&mut p, "cpbcap=0,cqs=0,dcflat=0,pwflat=0,pwin=0,mfh=0").unwrap();
        assert_eq!(p.core_pool_burst_cap, 0.0);
        assert_eq!(p.c_qspread, 0.0);
        assert_eq!(p.pw_c_deep_flat, 0.0);
        assert_eq!(p.pw_flat_std, 0.0);
        assert!(!p.pick_proven_win);
        assert!(!p.mutant_fast_hybrid);

        // `cws` defaults ON and toggles via `cws=0|1`.
        assert!(p_def.cross_world_share);
        apply_t1x_spec(&mut p, "cws=0").unwrap();
        assert!(!p.cross_world_share);
        apply_t1x_spec(&mut p, "cws=1").unwrap();
        assert!(p.cross_world_share);

        // Wave 44 PW chance keys (`cch1`, `ach1`, `cch`, `ach`/`ach2`, `chm`) + legacy `ap=1+ach=0`.
        assert_eq!(p_def.c_ch1, 0.0);
        assert_eq!(p_def.alpha_ch1, 0.5);
        assert_eq!(p_def.c_ch, 0.0);
        assert_eq!(p_def.alpha_ch, 0.5);
        assert!(!p_def.chance_merge);
        apply_t1x_spec(&mut p, "cch1=1.5+ach1=0.55+cch=1.0+ach=0.45+chm=1").unwrap();
        assert!((p.c_ch1 - 1.5).abs() < 1e-6);
        assert!((p.alpha_ch1 - 0.55).abs() < 1e-6);
        assert!((p.c_ch - 1.0).abs() < 1e-6);
        assert!((p.alpha_ch - 0.45).abs() < 1e-6);
        assert!(p.chance_merge);
        assert!(p.async_child);
        apply_t1x_spec(&mut p, "ach2=0.6+chm=0").unwrap();
        assert!((p.alpha_ch - 0.6).abs() < 1e-6);
        assert!(!p.chance_merge);
        // Legacy `ap=1+ach=0` still toggles `async_child`.
        let mut p_leg = T1Params::default();
        apply_t1x_spec(&mut p_leg, "ap=1+ach=0").unwrap();
        assert!(!p_leg.async_child);
        assert_eq!(p_leg.alpha_ch, 0.5);

        // Wave 46 keys (`chik`, `chik2`, `smut`): defaults 1, 1, false.
        assert_eq!(p_def.pw_init_k, 1);
        assert_eq!(p_def.pw_init_k_deep, 1);
        assert!(!p_def.spell_settle_mutant);
        assert!(!p_def.end_dur_mutant);
        apply_t1x_spec(&mut p, "chik=4+chik2=8+smut=1+emut=1").unwrap();
        assert_eq!(p.pw_init_k, 4);
        assert_eq!(p.pw_init_k_deep, 8);
        assert!(p.spell_settle_mutant);
        assert!(p.end_dur_mutant);
        apply_t1x_spec(&mut p, "chik=0+chik2=0+smut=0+emut=0").unwrap();
        assert_eq!(p.pw_init_k, 1);
        assert_eq!(p.pw_init_k_deep, 1);
        assert!(!p.spell_settle_mutant);
        assert!(!p.end_dur_mutant);

        // Track B1/B2 keys (`stbc`, `amut`): defaults 0, false; round-trip stbc=2, amut=1.
        assert_eq!(p_def.spell_tail_bypass_cap, 0);
        assert!(!p_def.amut);
        apply_t1x_spec(&mut p, "stbc=2+amut=1").unwrap();
        assert_eq!(p.spell_tail_bypass_cap, 2);
        assert!(p.amut);
        apply_t1x_spec(&mut p, "stbc=0+amut=0").unwrap();
        assert_eq!(p.spell_tail_bypass_cap, 0);
        assert!(!p.amut);
        apply_t1x_spec(&mut p, "stbc=-3").unwrap();
        assert_eq!(p.spell_tail_bypass_cap, 0);
    }

    #[test]
    fn lattice_turn_logged_accepts_lcb_params() {
        let mut params = T1Params::default();
        apply_t1x_spec(&mut params, "bp=16+lcb=0.12+lcbn=15").unwrap();
        let lp = LatticePlay {
            eval: Arc::new(ConstLatticeEval),
            n1: 8,
            inflight: 2,
            params,
            secs: 0.0,
            cheap: None,
        };
        let state = Minions::initial_state();
        let (next, _) = lattice_turn_logged(&state, &lp, 42).unwrap();
        assert_eq!(next.turn, state.turn + 1);
    }
}

/// `search-tree`: one tier-1 search of `real` (by `lp`), printed as a tree:
/// the root's `top` turns by visits, under each its `top2` most-visited
/// replies, then the most-visited line to its end with each position's money
/// and net worth. Values are the root mover's (yellow or blue, as `real`).
pub fn print_search_tree(
    real: &crate::game::MinionsState,
    lp: &LatticePlay,
    salt: u64,
    top: usize,
    top2: usize,
) -> anyhow::Result<()> {
    use crate::game::net_worth;
    let start = StepState::begin(real, salt);
    let mut t = crate::tier1::Tier1::new(start, lp.params.clone());
    t.run_inflight(lp.eval.as_ref(), lp.n1, lp.inflight)?;
    let me = real.side;
    let name = |s: u8| if s == 0 { "yellow" } else { "blue" };
    let money = |s: &crate::game::MinionsState| {
        format!(
            "${}/${} nw {}/{} (yellow/blue)",
            s.money[0],
            s.money[1],
            net_worth(s, 0),
            net_worth(s, 1)
        )
    };
    let root_flipped = t.nodes[0].state.flipped;
    // Node c's value in the root mover's POV (robust to same-side NecroReset edges).
    let mine = |c: u32| {
        let cn = &t.nodes[c as usize];
        let q = cn.q();
        if cn.state.flipped == root_flipped {
            q
        } else {
            1.0 - q
        }
    };
    let sorted = |p: u32| {
        let mut k: Vec<u32> = t.nodes[p as usize].children.clone();
        k.sort_by_key(|&c| Reverse(t.nodes[c as usize].n));
        k
    };
    println!(
        "turn {} {} to move, {}; root value for {} {:.3}, {} visits, {} root turns",
        real.turn,
        name(me),
        money(real),
        name(me),
        t.root_value(),
        t.nodes[0].n,
        t.nodes[0].children.len()
    );
    for &c in sorted(0).iter().take(top) {
        let ch = &t.nodes[c as usize];
        let cs = ch.state.real_base();
        println!(
            "  n {:4}  v {:.3}  {}  -> {}",
            ch.n,
            mine(c),
            turn_label_node(&t.nodes[0].state, ch),
            money(&cs)
        );
        for &g in sorted(c).iter().take(top2) {
            let gn = &t.nodes[g as usize];
            if gn.n == 0 {
                continue;
            }
            println!(
                "      n {:4}  v {:.3}  {}  -> {}",
                gn.n,
                mine(g),
                turn_label_node(&ch.state, gn),
                money(&gn.state.real_base())
            );
        }
    }
    println!("  most-visited line:");
    let (mut p, mut d) = (0u32, 0usize);
    loop {
        let Some(&c) = sorted(p).first() else { break };
        let cn = &t.nodes[c as usize];
        if cn.n == 0 {
            break;
        }
        d += 1;
        let cs = cn.state.real_base();
        println!(
            "    {d}. turn {} {} n {:4} v {:.3}  {} -> {}{}",
            t.nodes[p as usize].state.real_base().turn,
            name(t.nodes[p as usize].state.real_base().side),
            cn.n,
            mine(c),
            turn_label_node(&t.nodes[p as usize].state, cn),
            money(&cs),
            if cs.winner != 0 {
                format!("  [ends: winner {}]", cs.winner)
            } else {
                String::new()
            }
        );
        p = c;
    }
    Ok(())
}

#[cfg(test)]
mod rmap_match_tests {
    #[cfg(feature = "board10")]
    use std::collections::HashMap;
    use std::collections::HashSet;
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Mutex};

    use anyhow::Result;
    use playground_core::Game;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::{
        build_match_start, build_match_start_screened, build_starts_parallel,
        eval_roster_for_pair, eval_roster_for_pair_wave, eval_roster_label, lattice_even_bid,
        lattice_even_bid_with_val, lattice_turn_logged, lattice_turn_spells_det,
        legal_fallback_turn, parse_eval_necros, parse_eval_rosters, plan_pair_maps,
        plan_pair_necros, plan_pair_rosters, play_match, play_match_with_rosters,
        play_match_with_rosters_necros_screened, play_match_with_rosters_screened,
        resolve_bid_on_map_state_wave, resolve_match_start, short_opening_from,
        stamp_opening_turn_cap_wave, with_money_bid, EvalScreenConfig, LatticePlay, MatchStart,
        NecroMixRegime, PairMapSpec, Player, SPELLS_EMPTY_ROOT_RETRIES,
    };
    use crate::bfs::{Evaluator, Params};
    use crate::bitboard::{bit, cells, Bb};
    use crate::game::{encode_cell, Minions, MinionsState, MAX_TURNS};
    use crate::lattice::{ExpandOut, ExpandReq, LatticeEval, ValueOut};
    #[cfg(feature = "board10")]
    use crate::map::STANDARD_MAPS;
    use crate::map::{idx, DEFAULT_GRAVEYARD_BB, NUM_CELLS};
    use crate::spells::{
        multiset_total, FULL_46_SPELL_MASK, WAVE1_SPELL_MASK, WAVE3_SPELL_MASK,
    };
    use crate::steps::{StepState, View};
    use crate::tier1::T1Params;
    use crate::units::{
        RosterKind, TerrainKind, Unit, NECRO_ARCANE, NECRO_BASIC, NECRO_CATALOG_WAVE3,
        NECRO_DEADLY, NECRO_FLURRY, NECRO_MANA, NECRO_RANGED, NECRO_TERRAIN, NECRO_ZOMBIE,
    };

    /// Deterministic map-sensitive evaluator whose even-bid point depends on the graveyard layout
    /// so tests can prove Turn-0 and Turn-2 bidding inspect the pair's actual random map.
    struct MapSensitiveEval;

    impl MapSensitiveEval {
        fn target_bid_for(gy: Bb) -> i16 {
            let sum: u32 = cells(gy).map(u32::from).sum();
            // Distinct bids in 1..=7 based on the map's graveyard sum.
            1 + (sum % 7) as i16
        }

        fn score_board(gy: Bb, money: [u16; 2]) -> f32 {
            let target = Self::target_bid_for(gy) as f32;
            let diff = money[1] as f32 - money[0] as f32;
            // Strictly decreasing in blue's money advantage, crossing 0.50 at `diff == target`.
            (0.5 + 0.05 * (target - diff)).clamp(0.01, 0.99)
        }
    }

    impl Evaluator for MapSensitiveEval {
        fn eval(&self, views: &[View]) -> Result<Vec<f32>> {
            Ok(views
                .iter()
                .map(|v| Self::score_board(v.board.graveyards, v.board.money))
                .collect())
        }
    }

    impl LatticeEval for MapSensitiveEval {
        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let ex = reqs
                .iter()
                .map(|r| ExpandOut {
                    logits: vec![0.0; r.slots.len()],
                    values: vec![0.5; r.slots.len()],
                    value: 0.5,
                    energy: f32::NAN,
                    trunk: None,
                })
                .collect();
            let vals = states
                .iter()
                .map(|s| {
                    let b = s.real_base();
                    let y = Self::score_board(b.graveyards, b.money);
                    ValueOut {
                        v: if b.side == 0 { y } else { 1.0 - y },
                        trunk: None,
                    }
                })
                .collect();
            Ok((ex, vals))
        }
    }

    fn make_player(use_lattice: bool) -> Player {
        let eval: Arc<dyn Evaluator> = Arc::new(MapSensitiveEval);
        let lattice = use_lattice.then(|| LatticePlay {
            eval: Arc::new(MapSensitiveEval),
            n1: 8,
            inflight: 1,
            params: T1Params::default(),
            secs: 0.0,
            cheap: None,
        });
        Player {
            eval,
            expansions: 0,
            params: Params::default(),
            two_tier: None,
            lattice,
            solver: false,
        }
    }

    #[test]
    fn steps_match_random_maps_opening_turns_zero_bids_and_pairs_cleanly() {
        for use_lattice in [false, true] {
            let a = make_player(use_lattice);
            let b = make_player(use_lattice);
            let mut rng = ChaCha8Rng::seed_from_u64(4242);

            let mut saw_non_default = 0usize;
            let mut distinct_bids = HashSet::new();
            for i in 0..12 {
                let (start, salt, label, _) = build_match_start(
                    &a,
                    &b,
                    0, // opening_turns == 0
                    3,
                    0, // opening_max == 0 -> Turn-0 bidding!
                    1.0,
                    MAX_TURNS,
                    1,
                    PairMapSpec::Random { with_water: false },
                    None,
                    None,
                    None,
                    i,
                    &mut rng,
                );
                assert_eq!(label, "random");
                let MatchStart::BidOnMap { graveyards, water, .. } = start else {
                    panic!("opening_turns==0 && opening_max==0 must produce BidOnMap, not skip Turn-0 bid");
                };
                assert_eq!(water, 0);
                if graveyards != DEFAULT_GRAVEYARD_BB {
                    saw_non_default += 1;
                }

                let pair_slot = Mutex::new(None);
                let bids_log = Mutex::new(Vec::new());
                let g1 = resolve_match_start(
                    &start, salt, &a, &b, 0, false, MAX_TURNS, 1, 0, false, true, &pair_slot,
                    &bids_log,
                )
                .unwrap();
                let g2 = resolve_match_start(
                    &start, salt, &a, &b, 0, false, MAX_TURNS, 1, 0, false, false, &pair_slot,
                    &bids_log,
                )
                .unwrap();

                // Both games of pair i must share the exact random map AND exact computed bid!
                assert_eq!(g1, g2);
                assert_eq!(g1.graveyards, graveyards);
                assert_eq!(g1.turn, 0);
                let expected_bid = MapSensitiveEval::target_bid_for(graveyards) as u16;
                assert_eq!(
                    g1.money,
                    [0, expected_bid],
                    "Turn-0 bid must be computed on the pair's actual random map"
                );
                distinct_bids.insert(expected_bid);
            }
            assert!(saw_non_default >= 10);
            assert!(
                distinct_bids.len() >= 2,
                "map-sensitive bids must vary across random maps"
            );
        }
    }

    #[test]
    fn steps_match_random_maps_opening_turns_two_with_even_bid_pairs_cleanly() {
        let a = make_player(true);
        let b = make_player(true);
        let mut rng = ChaCha8Rng::seed_from_u64(8080);

        let mut maps = HashSet::new();
        for i in 0..8 {
            let (start, salt, label, _) = build_match_start(
                &a,
                &b,
                2, // opening_turns == 2 (live gate mode)
                3,
                22,
                1.0884,
                MAX_TURNS,
                1,
                PairMapSpec::Random { with_water: false },
                None,
                None,
                None,
                i,
                &mut rng,
            );
            assert_eq!(label, "random");
            let MatchStart::State(ref opened) = start else {
                panic!("opening_turns > 0 must yield MatchStart::State");
            };
            assert_eq!(opened.turn, 2);
            maps.insert(opened.graveyards);

            let pair_slot = Mutex::new(None);
            let bids_log = Mutex::new(Vec::new());
            let g1 = resolve_match_start(
                &start, salt, &a, &b, 2, true, MAX_TURNS, 1, 0, false, true, &pair_slot, &bids_log,
            )
            .unwrap();
            let g2 = resolve_match_start(
                &start, salt, &a, &b, 2, true, MAX_TURNS, 1, 0, false, false, &pair_slot, &bids_log,
            )
            .unwrap();
            assert_eq!(g1, g2, "both games of pair {i} must start on identical map + bid");
            assert_eq!(g1.graveyards, opened.graveyards);
            assert_eq!(bids_log.lock().unwrap().len(), 1);
        }
        assert!(maps.len() >= 6, "pairs must receive distinct random maps, got {}", maps.len());
    }

    #[test]
    fn steps_match_water_maps_turn0_and_turn2_pair_cleanly() {
        let a = make_player(true);
        let b = make_player(true);
        let mut rng = ChaCha8Rng::seed_from_u64(9090);

        // 1. Turn-0 bidding with both random_maps=true and water_maps=true (water_maps takes precedence).
        let plan_t0 = plan_pair_maps(6, true, true, 0.0, &mut rng);
        for (i, &spec) in plan_t0.iter().enumerate() {
            assert_eq!(spec, PairMapSpec::Random { with_water: true });
            let (start, salt, label, _) = build_match_start(
                &a,
                &b,
                0,
                3,
                0,
                1.0,
                MAX_TURNS,
                1,
                spec,
                None,
                None,
                None,
                i,
                &mut rng,
            );
            assert_eq!(label, "random");
            let MatchStart::BidOnMap { graveyards, water, .. } = start else {
                panic!("expected BidOnMap");
            };
            assert_ne!(water, 0, "water_maps must sample non-empty water");
            assert_eq!(graveyards & water, 0);

            let pair_slot = Mutex::new(None);
            let bids_log = Mutex::new(Vec::new());
            let g1 = resolve_match_start(
                &start, salt, &a, &b, 0, false, MAX_TURNS, 1, 0, false, true, &pair_slot, &bids_log,
            )
            .unwrap();
            let g2 = resolve_match_start(
                &start, salt, &a, &b, 0, false, MAX_TURNS, 1, 0, false, false, &pair_slot, &bids_log,
            )
            .unwrap();
            assert_eq!(g1, g2);
            assert_eq!(g1.graveyards, graveyards);
            assert_eq!(g1.water, water);
        }

        // 2. Turn-2 even-bid opening with water_maps=true and random_maps=false.
        let plan_t2 = plan_pair_maps(6, false, true, 0.0, &mut rng);
        for (i, &spec) in plan_t2.iter().enumerate() {
            assert_eq!(spec, PairMapSpec::Random { with_water: true });
            let (start, salt, label, _) = build_match_start(
                &a,
                &b,
                2,
                3,
                22,
                1.0884,
                MAX_TURNS,
                1,
                spec,
                None,
                None,
                None,
                i,
                &mut rng,
            );
            assert_eq!(label, "random");
            let MatchStart::State(ref opened) = start else {
                panic!("expected MatchStart::State");
            };
            assert_eq!(opened.turn, 2);
            assert_ne!(opened.water, 0);
            let pair_slot = Mutex::new(None);
            let bids_log = Mutex::new(Vec::new());
            let g1 = resolve_match_start(
                &start, salt, &a, &b, 2, true, MAX_TURNS, 1, 0, false, true, &pair_slot, &bids_log,
            )
            .unwrap();
            let g2 = resolve_match_start(
                &start, salt, &a, &b, 2, true, MAX_TURNS, 1, 0, false, false, &pair_slot, &bids_log,
            )
            .unwrap();
            assert_eq!(g1, g2);
            assert_eq!(g1.water, opened.water);
        }
    }

    #[test]
    fn play_match_rejects_invalid_std_map_frac() {
        let a = make_player(true);
        let b = make_player(true);
        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            let res = play_match(&a, &b, 1, 2, 3, true, 0, 1.0, MAX_TURNS, 1, false, true, bad, 1, 1);
            assert!(res.is_err(), "expected error for std_map_frac={bad}");
        }
    }

    #[cfg(feature = "board10")]
    #[test]
    fn steps_match_stratified_standard_map_plan_and_pairing() {
        let mut rng = ChaCha8Rng::seed_from_u64(2026_1203);

        // pairs=16, f=0.5 -> exact 8 distinct standard maps + 8 random water maps across many seeds.
        for seed in 0..32u64 {
            let mut r = ChaCha8Rng::seed_from_u64(seed);
            let plan = plan_pair_maps(16, false, true, 0.5, &mut r);
            assert_eq!(plan.len(), 16);
            let mut std_ids = HashSet::new();
            let mut n_std = 0usize;
            let mut n_rand = 0usize;
            for spec in plan {
                match spec {
                    PairMapSpec::Standard(m) => {
                        n_std += 1;
                        std_ids.insert(m.id);
                    }
                    PairMapSpec::Random { with_water: true } => n_rand += 1,
                    other => panic!("unexpected spec {other:?}"),
                }
            }
            assert_eq!(n_std, 8, "seed {seed}: expected exact 8 std pairs");
            assert_eq!(n_rand, 8, "seed {seed}: expected exact 8 rand pairs");
            assert_eq!(std_ids.len(), 8, "seed {seed}: 8 std pairs must be 8 distinct maps");
        }

        // pairs=2, f=0.5 -> exact 1 std + 1 rand; pairs=14, f=0.5 -> exact 7 distinct std + 7 rand.
        for &(pairs, want_std) in &[(2usize, 1usize), (14, 7)] {
            let plan = plan_pair_maps(pairs, false, true, 0.5, &mut rng);
            let std_ids: HashSet<&str> = plan
                .iter()
                .filter_map(|s| match s {
                    PairMapSpec::Standard(m) => Some(m.id),
                    _ => None,
                })
                .collect();
            let n_std = plan
                .iter()
                .filter(|s| matches!(s, PairMapSpec::Standard(_)))
                .count();
            assert_eq!(n_std, want_std);
            assert_eq!(std_ids.len(), want_std);
        }

        // pairs=16, f=1.0 -> all 10 standard maps at least once + 6 distinct from the second deck.
        let plan_full = plan_pair_maps(16, false, true, 1.0, &mut rng);
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for spec in plan_full {
            let PairMapSpec::Standard(m) = spec else {
                panic!("f=1.0 must produce only standard maps");
            };
            *counts.entry(m.id).or_default() += 1;
        }
        assert_eq!(counts.len(), STANDARD_MAPS.len(), "all 10 maps must appear");
        assert!(counts.values().all(|&c| c == 1 || c == 2));
        assert_eq!(counts.values().filter(|&&c| c == 2).count(), 6);

        // Paired map identity across both seat orders on a 50/50 Turn-2 even-bid match.
        let a = make_player(true);
        let b = make_player(true);
        let plan = plan_pair_maps(16, false, true, 0.5, &mut rng);
        for (i, &spec) in plan.iter().enumerate() {
            let (start, salt, label, _) = build_match_start(
                &a,
                &b,
                2,
                3,
                22,
                1.0884,
                MAX_TURNS,
                1,
                spec,
                None,
                None,
                None,
                i,
                &mut rng,
            );
            let MatchStart::State(ref opened) = start else {
                panic!("expected MatchStart::State");
            };
            match spec {
                PairMapSpec::Standard(m) => {
                    assert_eq!(label, format!("std:{}", m.id));
                    assert_eq!(opened.graveyards, m.graveyards);
                    assert_eq!(opened.water, m.water);
                }
                PairMapSpec::Random { with_water: true } => {
                    assert_eq!(label, "random");
                    assert_ne!(opened.water, 0);
                }
                other => panic!("unexpected spec {other:?}"),
            }
            let pair_slot = Mutex::new(None);
            let bids_log = Mutex::new(Vec::new());
            let g1 = resolve_match_start(
                &start, salt, &a, &b, 2, true, MAX_TURNS, 1, 0, false, true, &pair_slot, &bids_log,
            )
            .unwrap();
            let g2 = resolve_match_start(
                &start, salt, &a, &b, 2, true, MAX_TURNS, 1, 0, false, false, &pair_slot, &bids_log,
            )
            .unwrap();
            assert_eq!(g1, g2, "pair {i}: both seat orders must share exact map, opening, and bid");
            assert_eq!(g1.graveyards, opened.graveyards);
            assert_eq!(g1.water, opened.water);
        }
    }

    #[cfg(not(feature = "board10"))]
    #[test]
    fn steps_match_std_map_frac_falls_back_cleanly_on_board7() {
        let mut rng = ChaCha8Rng::seed_from_u64(7007);
        let plan = plan_pair_maps(8, false, true, 0.5, &mut rng);
        assert_eq!(plan.len(), 8);
        assert!(plan
            .iter()
            .all(|&s| s == PairMapSpec::Random { with_water: true }));
    }

    #[test]
    fn steps_match_stamps_opening_invariant_turn_cap_before_bidding() {
        let a = make_player(true);
        let b = make_player(true);
        let mut rng = ChaCha8Rng::seed_from_u64(2026_1204);

        // 1. opening_turns=2 with turn_cap=40 -> stamped to turn_cap = 2 + 40 = 42.
        let (start40, salt40, _, _) = build_match_start(
            &a,
            &b,
            2,
            3,
            0,
            1.0,
            40,
            1,
            PairMapSpec::Default,
            None,
            None,
            None,
            0,
            &mut rng,
        );
        let MatchStart::State(ref opened40) = start40 else {
            panic!("expected MatchStart::State");
        };
        assert_eq!(opened40.turn, 2);
        assert_eq!(opened40.turn_cap, 42);
        let pair_slot = Mutex::new(None);
        let bids_log = Mutex::new(Vec::new());
        let g40 = resolve_match_start(
            &start40, salt40, &a, &b, 2, true, 40, 1, 0, false, true, &pair_slot, &bids_log,
        )
        .unwrap();
        assert_eq!(g40.turn_cap, 42);

        // 2. opening_turns=2 with turn_cap=0 (No cap) -> stamped to 0.
        let (start0, salt0, _, _) = build_match_start(
            &a,
            &b,
            2,
            3,
            0,
            1.0,
            0,
            1,
            PairMapSpec::Default,
            None,
            None,
            None,
            1,
            &mut rng,
        );
        let pair_slot0 = Mutex::new(None);
        let g0 = resolve_match_start(
            &start0, salt0, &a, &b, 2, true, 0, 1, 0, false, true, &pair_slot0, &bids_log,
        )
        .unwrap();
        assert_eq!(g0.turn_cap, 0);

        // 3. --openings book state (turn=4, default v2 cap=30) with --turn-cap 40 -> stamped to 44.
        let mut book_state = MinionsState::with_bid(3);
        book_state.turn = 4;
        let fixed = vec![book_state];
        let (start_bk, salt_bk, _, _) = build_match_start(
            &a,
            &b,
            0,
            3,
            0,
            1.0,
            40,
            1,
            PairMapSpec::Default,
            None,
            None,
            Some(&fixed),
            0,
            &mut rng,
        );
        let pair_slot_bk = Mutex::new(None);
        let g_bk = resolve_match_start(
            &start_bk, salt_bk, &a, &b, 0, false, 40, 1, 0, false, true, &pair_slot_bk, &bids_log,
        )
        .unwrap();
        assert_eq!(g_bk.turn, 4);
        assert_eq!(g_bk.turn_cap, 44);

        // 4. Multi-point points_to_win=2/3 stamps cleanly across Turn-0, Turn-2, and --openings starts.
        let (start_mp, salt_mp, _, _) = build_match_start(
            &a,
            &b,
            2,
            3,
            0,
            1.0,
            60,
            2,
            PairMapSpec::Default,
            None,
            None,
            None,
            2,
            &mut rng,
        );
        let pair_slot_mp = Mutex::new(None);
        let g_mp = resolve_match_start(
            &start_mp, salt_mp, &a, &b, 2, true, 60, 2, 0, false, true, &pair_slot_mp, &bids_log,
        )
        .unwrap();
        assert_eq!(g_mp.points_to_win, 2);
        assert_eq!(g_mp.turn_cap, 62);

        let (start_t0, salt_t0, _, _) = build_match_start(
            &a,
            &b,
            0,
            3,
            0,
            1.0,
            90,
            3,
            PairMapSpec::Default,
            None,
            None,
            None,
            3,
            &mut rng,
        );
        let pair_slot_t0 = Mutex::new(None);
        let g_t0 = resolve_match_start(
            &start_t0, salt_t0, &a, &b, 0, false, 90, 3, 0, false, true, &pair_slot_t0, &bids_log,
        )
        .unwrap();
        assert_eq!(g_t0.points_to_win, 3);
        assert_eq!(g_t0.turn_cap, 90);

        assert!(
            play_match(&a, &b, 1, 2, 3, true, 0, 1.0, MAX_TURNS, 0, false, false, 0.0, 1, 1)
                .is_err()
        );
    }

    #[test]
    fn eval_rosters_splits_and_side_balance() {
        // 1. parse_eval_rosters and exact 1/3-1/3-1/3 quotas.
        let spec = parse_eval_rosters("classic:1,asym4:1,random:1").unwrap();
        assert_eq!(spec.len(), 3);
        assert!(parse_eval_rosters("bogus:1").is_err());
        assert!(parse_eval_rosters("classic:0,asym4:0").is_err());

        for pairs in [6usize, 18, 24] {
            let plan = plan_pair_rosters(pairs, &spec);
            assert_eq!(plan.len(), pairs);
            let n_cl = plan.iter().filter(|&&k| k == RosterKind::Classic).count();
            let n_as = plan.iter().filter(|&&k| k == RosterKind::Asym4).count();
            let n_rn = plan.iter().filter(|&&k| k == RosterKind::Random).count();
            assert_eq!(n_cl, pairs / 3);
            assert_eq!(n_as, pairs / 3);
            assert_eq!(n_rn, pairs / 3);
        }

        // 2. eval_roster_for_pair produces canonical classic, K+W vs R+G asym4, and valid random.
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let (r_cl, a_cl) = eval_roster_for_pair(RosterKind::Classic, &mut rng);
        assert!(MinionsState::with_bid(0).with_roster(r_cl, a_cl).is_canonical_classic());
        let (r_as, a_as) = eval_roster_for_pair(RosterKind::Asym4, &mut rng);
        assert_eq!(
            a_as[0],
            (1u32 << 1) | (1u32 << 2) | (1u32 << 4),
            "asym4 side 0 must be Z+K+W"
        );
        assert_eq!(
            a_as[1],
            (1u32 << 1) | (1u32 << 3) | (1u32 << 5),
            "asym4 side 1 must be Z+R+G"
        );
        assert!(!MinionsState::with_bid(0).with_roster(r_as, a_as).is_canonical_classic());

        let mut saw_sym = false;
        let mut saw_asym = false;
        for _ in 0..32 {
            let (_r, av) = eval_roster_for_pair(RosterKind::Random, &mut rng);
            assert_ne!(av[0], 0);
            assert_ne!(av[1], 0);
            if av[0] == av[1] {
                saw_sym = true;
            } else {
                saw_asym = true;
            }
        }
        assert!(saw_sym && saw_asym, "random eval split must sample both sym and asym");

        // 3. Base state stamps identical roster+avail BEFORE color-swapping nets in play_match_with_rosters.
        let a = make_player(true);
        let b = make_player(true);
        let (start_as, salt_as, _, rkind) = build_match_start(
            &a,
            &b,
            0,
            0,
            0,
            1.0,
            4,
            1,
            PairMapSpec::Default,
            Some(RosterKind::Asym4),
            None,
            None,
            0,
            &mut rng,
        );
        assert_eq!(rkind, Some(RosterKind::Asym4));
        let pair_slot = Mutex::new(None);
        let bids_log = Mutex::new(Vec::new());
        let g0 = resolve_match_start(
            &start_as, salt_as, &a, &b, 0, false, 4, 1, 0, false, true, &pair_slot, &bids_log,
        )
        .unwrap();
        let g1 = resolve_match_start(
            &start_as, salt_as, &b, &a, 0, false, 4, 1, 0, false, false, &pair_slot, &bids_log,
        )
        .unwrap();
        assert_eq!(g0.avail, a_as);
        assert_eq!(g1.avail, a_as, "both games in an asym4 pair must share exact base avail");
        assert_eq!(g0.roster.hash64, r_as.hash64);
        assert_eq!(g1.roster.hash64, r_as.hash64);

        let (score, wdl) = play_match_with_rosters(
            &a,
            &b,
            3,
            0,
            0,
            false,
            0,
            1.0,
            4,
            1,
            false,
            false,
            0.0,
            Some(&spec),
            77,
            1,
        )
        .unwrap();
        assert!((0.0..=1.0).contains(&score));
        assert_eq!(wdl[0] + wdl[1] + wdl[2], 6);
    }

    #[test]
    fn techline_eval_rosters_plan_and_screen_accept_fallback() {
        // 1. parse_eval_rosters accepts techline_var & techline, and plan_pair_rosters(20, 2:2:1) -> 8/8/4.
        let spec = parse_eval_rosters("techline_var:2,random:2,classic:1").unwrap();
        assert_eq!(spec.len(), 3);
        assert_eq!(spec[0].0, RosterKind::TechlineVar);
        assert_eq!(eval_roster_label(RosterKind::TechlineVar), "techline_var");
        let alias = parse_eval_rosters("techline:1,catalog:1").unwrap();
        assert_eq!(alias[0].0, RosterKind::TechlineVar);
        assert_eq!(alias[1].0, RosterKind::Catalog);

        let plan = plan_pair_rosters(20, &spec);
        assert_eq!(plan.len(), 20);
        assert_eq!(
            plan.iter().filter(|&&k| k == RosterKind::TechlineVar).count(),
            8
        );
        assert_eq!(plan.iter().filter(|&&k| k == RosterKind::Random).count(), 8);
        assert_eq!(plan.iter().filter(|&&k| k == RosterKind::Classic).count(), 4);

        // 2. lattice_even_bid_with_val matches lattice_even_bid and returns exact static value at bid.
        let s0 = MinionsState::with_bid(0);
        let (x, vx) = lattice_even_bid_with_val(&MapSensitiveEval, &s0, 123).unwrap();
        let x_only = lattice_even_bid(&MapSensitiveEval, &s0, 123).unwrap();
        assert_eq!(x, x_only);
        let s_bid = with_money_bid(&s0, x);
        let v_direct = MapSensitiveEval
            .value(&[&StepState::begin(&s_bid, 123)])
            .unwrap()[0];
        let yv_direct = if s_bid.side == 0 {
            v_direct
        } else {
            1.0 - v_direct
        };
        assert!((vx - yv_direct).abs() < 1e-6);

        // 3. Eval pre-screen acceptance (within bid_max & tol & shallow search) and twin invariance.
        let a = make_player(true);
        let b = make_player(true);
        let screen_ok = EvalScreenConfig {
            bid_max: 8,
            bid_tol: 0.08,
            screen_n1: 8,
            screen_tol: 0.25,
            tries: 4,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let ((start_ok, salt_ok, _, rk_ok), tries_ok, accepted_ok) = build_match_start_screened(
            &a,
            &b,
            0,
            0,
            0,
            1.0,
            4,
            1,
            PairMapSpec::Default,
            Some(RosterKind::TechlineVar),
            None,
            0,
            screen_ok,
            &mut rng,
        )
        .unwrap();
        assert_eq!(rk_ok, Some(RosterKind::TechlineVar));
        assert!(accepted_ok, "balanced MapSensitiveEval should pass screen");
        assert_eq!(tries_ok, 1);
        assert!(matches!(start_ok, MatchStart::Ready { bid: Some(_), .. }));

        // Twin games via resolve_match_start receive the exact same screened state without re-bidding.
        let pair_slot = Mutex::new(None);
        let bids_log = Mutex::new(Vec::new());
        let g0 = resolve_match_start(
            &start_ok, salt_ok, &a, &b, 2, true, 4, 1, 0, false, true, &pair_slot, &bids_log,
        )
        .unwrap();
        let g1 = resolve_match_start(
            &start_ok, salt_ok, &b, &a, 2, true, 4, 1, 0, false, false, &pair_slot, &bids_log,
        )
        .unwrap();
        assert_eq!(g0, g1, "color-swapped twin games must share identical screened start");
        assert_eq!(bids_log.lock().unwrap().len(), 1, "bid must be logged once per pair");

        // 4. Eval pre-screen fallback when bid_max is tighter than evaluator's bid.
        struct BiasedEval {
            bias_yellow: f32,
        }
        impl LatticeEval for BiasedEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let (outs, _) = MapSensitiveEval.both(reqs, &[])?;
                let vals = states
                    .iter()
                    .map(|s| {
                        let real = s.real_base();
                        let diff = f32::from(real.money[0]) - f32::from(real.money[1]);
                        let yv = (0.5 + self.bias_yellow + 0.05 * diff).clamp(0.01, 0.99);
                        let v = if real.side == 0 { yv } else { 1.0 - yv };
                        ValueOut { v, trunk: None }
                    })
                    .collect();
                Ok((outs, vals))
            }
        }
        let biased_lp = LatticePlay {
            eval: Arc::new(BiasedEval { bias_yellow: 0.70 }),
            n1: 2,
            inflight: 1,
            params: T1Params::default(),
            secs: 0.0,
            cheap: None,
        };
        let p_biased = Player {
            eval: Arc::new(MapSensitiveEval),
            expansions: 0,
            params: Params::default(),
            two_tier: None,
            lattice: Some(biased_lp),
            solver: false,
        };
        let screen_tight = EvalScreenConfig {
            bid_max: 2,
            bid_tol: 0.08,
            screen_n1: 0,
            screen_tol: 0.15,
            tries: 3,
        };
        let ((start_fb, _, _, _), tries_fb, accepted_fb) = build_match_start_screened(
            &p_biased,
            &p_biased,
            0,
            0,
            0,
            1.0,
            4,
            1,
            PairMapSpec::Default,
            Some(RosterKind::Classic),
            None,
            0,
            screen_tight,
            &mut rng,
        )
        .unwrap();
        assert!(!accepted_fb, "extreme biased eval must fail tight bid_max=2");
        assert_eq!(tries_fb, 3, "must exhaust all configured tries before fallback");
        assert!(matches!(start_fb, MatchStart::Ready { bid: Some(14), .. }));

        // 5. Parallel start builder + 5-element roster reporting table end-to-end with TechlineVar.
        let parallel = build_starts_parallel(
            &a,
            &b,
            5,
            0,
            0,
            0,
            1.0,
            4,
            1,
            &vec![PairMapSpec::Default; 5],
            Some(&plan_pair_rosters(5, &spec)),
            None,
            &[0; 5],
            screen_ok,
            &[11, 22, 33, 44, 55],
            2,
        )
        .unwrap();
        assert_eq!(parallel.len(), 5);
        assert_eq!(parallel[0].3, Some(RosterKind::TechlineVar));

        let (score, wdl) = play_match_with_rosters_screened(
            &a,
            &b,
            5,
            0,
            0,
            true,
            0,
            1.0,
            4,
            1,
            false,
            false,
            0.0,
            Some(&spec),
            EvalScreenConfig {
                bid_max: 8,
                bid_tol: 0.10,
                screen_n1: 4,
                screen_tol: 0.30,
                tries: 3,
            },
            101,
            2,
        )
        .unwrap();
        assert!((0.0..=1.0).contains(&score));
        assert_eq!(wdl[0] + wdl[1] + wdl[2], 10);
    }

    #[test]
    fn eval_necros_parsing_planning_screening_and_match_roundtrip() {
        // 1. parse_eval_necros + plan_pair_necros deterministic quotas and interleaving.
        let spec = parse_eval_necros("basic:0.25,arcane:0.25,deadly_vs_zombie:0.50").unwrap();
        assert_eq!(spec.len(), 3);
        assert!(parse_eval_necros("unknown_necro:1").is_err());

        let plan = plan_pair_necros(8, &spec);
        assert_eq!(plan.len(), 8);
        assert_eq!(plan.iter().filter(|&&r| r == NecroMixRegime::Basic).count(), 2);
        assert_eq!(plan.iter().filter(|&&r| r == NecroMixRegime::Arcane).count(), 2);
        assert_eq!(
            plan.iter()
                .filter(|&&r| r == NecroMixRegime::Fixed([NECRO_DEADLY, NECRO_ZOMBIE]))
                .count(),
            4
        );

        // 2. build_match_start + resolve_match_start preserve asymmetric Necros across twins.
        let lp = LatticePlay {
            eval: Arc::new(MapSensitiveEval),
            n1: 2,
            inflight: 1,
            params: T1Params::default(),
            secs: 0.0,
            cheap: None,
        };
        let p = Player {
            eval: Arc::new(MapSensitiveEval),
            expansions: 0,
            params: Params::default(),
            two_tier: None,
            lattice: Some(lp),
            solver: false,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(0x57E9_5220);
        let (start, salt, _, _) = build_match_start(
            &p,
            &p,
            0,
            0,
            0,
            1.0,
            4,
            1,
            PairMapSpec::Default,
            Some(RosterKind::Classic),
            Some(NecroMixRegime::Fixed([NECRO_DEADLY, NECRO_ZOMBIE])),
            None,
            0,
            &mut rng,
        );
        let MatchStart::BidOnMap { necros, .. } = &start else {
            panic!("expected MatchStart::BidOnMap");
        };
        assert_eq!(*necros, [NECRO_DEADLY, NECRO_ZOMBIE]);

        let pair_bid = Mutex::new(None);
        let bids_log = Mutex::new(Vec::new());
        let resolved = resolve_match_start(
            &start,
            salt,
            &p,
            &p,
            0,
            true,
            4,
            1,
            0,
            false,
            true,
            &pair_bid,
            &bids_log,
        )
        .unwrap();
        assert_eq!(resolved.necros, [NECRO_DEADLY, NECRO_ZOMBIE]);

        // 3. Screened start builder & full play_match_with_rosters_necros_screened with non-basic Necros.
        let ((screened, _, _, _), tries, accepted) = build_match_start_screened(
            &p,
            &p,
            0,
            0,
            0,
            1.0,
            4,
            1,
            PairMapSpec::Default,
            Some(RosterKind::Classic),
            Some(NecroMixRegime::Fixed([NECRO_ARCANE, NECRO_FLURRY])),
            0,
            EvalScreenConfig {
                bid_max: 6,
                bid_tol: 0.15,
                screen_n1: 0,
                screen_tol: 0.25,
                tries: 3,
            },
            &mut rng,
        )
        .unwrap();
        assert!(accepted && tries >= 1);
        let MatchStart::Ready { state, .. } = screened else {
            panic!("expected MatchStart::Ready");
        };
        assert_eq!(state.necros, [NECRO_ARCANE, NECRO_FLURRY]);

        let (score, wdl) = play_match_with_rosters_necros_screened(
            &p,
            &p,
            4,
            0,
            0,
            true,
            0,
            1.0,
            4,
            1,
            false,
            false,
            0.0,
            None,
            Some(&spec),
            EvalScreenConfig::default(),
            2026,
            2,
        )
        .unwrap();
        assert!((0.0..=1.0).contains(&score));
        assert_eq!(wdl[0] + wdl[1] + wdl[2], 8);
    }

    #[test]
    fn stepsp_wave_dispatch_routes_wave6_to_full46_and_wave3_rosters() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x57E9_6600);

        // 1. eval_roster_for_pair_wave: Wave 0 = spell-less, Wave 1 = ward only, Wave 3/6 = ward + Flood Ghost.
        let (r0, _) = eval_roster_for_pair_wave(RosterKind::Classic, 0, &mut rng);
        assert!(!r0.stats.iter().any(|d| d.is_ward()));
        let (r1, _) = eval_roster_for_pair_wave(RosterKind::Classic, 1, &mut rng);
        assert!(r1.stats.iter().any(|d| d.is_ward()));
        assert!(!r1
            .stats
            .iter()
            .any(|d| d.can_spawn_terrain(TerrainKind::Flood)));
        let (r6, avail6) = eval_roster_for_pair_wave(RosterKind::Classic, 6, &mut rng);
        assert!(r6
            .stats
            .iter()
            .any(|d| d.is_ward() && d.can_spawn_terrain(TerrainKind::Flood)));

        // 2. stamp_opening_turn_cap_wave routes wave 1, 3, 6 to exact masks & preserves pre-enabled spells.
        let base_plain = MinionsState::with_map_and_bid(0, DEFAULT_GRAVEYARD_BB, 0);
        let s1 = stamp_opening_turn_cap_wave(base_plain.clone(), 40, 2, 1);
        assert_eq!(
            s1.spells.as_deref().unwrap().cold.active_mask,
            WAVE1_SPELL_MASK
        );
        let s3 = stamp_opening_turn_cap_wave(base_plain.clone(), 40, 2, 3);
        assert_eq!(
            s3.spells.as_deref().unwrap().cold.active_mask,
            WAVE3_SPELL_MASK
        );
        let s6 = stamp_opening_turn_cap_wave(base_plain.clone(), 40, 2, 6);
        let sp6 = s6.spells.as_deref().unwrap();
        assert_eq!(sp6.cold.active_mask, FULL_46_SPELL_MASK);
        assert!(sp6.cold.check_conservation());
        let total6 = multiset_total(&sp6.cold.deck_counts)
            + multiset_total(&sp6.cold.hands[0])
            + multiset_total(&sp6.cold.hands[1])
            + sp6.cold.offered.map_or(0u16, |p| p.len() as u16);
        assert_eq!(total6, 132);
        // Existing spells on an opened state are preserved verbatim (not overwritten by fallback).
        let s6_preserved = stamp_opening_turn_cap_wave(s6.clone(), 40, 2, 6);
        assert_eq!(
            s6_preserved.spells.as_deref().unwrap().cold.deck_seed,
            sp6.cold.deck_seed
        );

        // 3. resolve_bid_on_map_state_wave routes wave 6 to Full-46 (132 cards) and preserves NECRO_TERRAIN/NECRO_MANA.
        let bid_st = resolve_bid_on_map_state_wave(
            3,
            DEFAULT_GRAVEYARD_BB,
            0,
            r6,
            avail6,
            [NECRO_MANA, NECRO_TERRAIN],
            50,
            2,
            6,
            0xBEEF_0006,
        );
        assert!(bid_st.spells_enabled);
        assert_eq!(bid_st.adv_necro_count(), 8);
        assert_eq!(
            bid_st.spells.as_deref().unwrap().cold.active_mask,
            FULL_46_SPELL_MASK
        );
        assert_eq!(bid_st.necros, [NECRO_MANA, NECRO_TERRAIN]);
        assert_eq!(bid_st.necros_used, [1 << 6, 1 << 7]);

        // Wave 0 stays spell-less.
        let bid_st0 = resolve_bid_on_map_state_wave(
            3,
            DEFAULT_GRAVEYARD_BB,
            0,
            r0,
            avail6,
            [NECRO_BASIC, NECRO_BASIC],
            50,
            1,
            0,
            0xBEEF_0000,
        );
        assert!(!bid_st0.spells_enabled);
        assert!(bid_st0.spells.is_none());

        // 4. NECRO_CATALOG_WAVE3 includes mana & terrain for match reporting.
        assert!(NECRO_CATALOG_WAVE3.iter().any(|c| c.name == "mana"));
        assert!(NECRO_CATALOG_WAVE3.iter().any(|c| c.name == "terrain"));

        // 5. Wave-6 opening play preserves Full-46 active_mask and deck conservation across 2 turns.
        let opened6 = short_opening_from(&s6, 2, &mut rng);
        assert!(opened6.spells_enabled);
        let opened_sp6 = opened6.spells.as_deref().unwrap();
        assert_eq!(opened_sp6.cold.active_mask, FULL_46_SPELL_MASK);
        assert!(opened_sp6.cold.check_conservation());
    }

    #[test]
    fn lattice_turn_logged_handles_spell_enabled_ptw1_necro_kill() {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_points_to_win(1)
            .with_spells_wave(6, 0xDEAD_BEEF_0103);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.side = 0;
        s.cells[idx(3, 3) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(3, 4) as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[idx(4, 3) as usize] = encode_cell(0, Unit::WARG);
        s.set_damage_on(idx(3, 4), 5);

        let mut params = T1Params::default();
        params.spells_det_k = 4;
        struct DummyLatEval;
        impl LatticeEval for DummyLatEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let exps = reqs
                    .iter()
                    .map(|r| ExpandOut {
                        logits: vec![0.0; r.slots.len()],
                        values: vec![0.5; r.slots.len()],
                        value: 0.5,
                        energy: 0.0,
                        trunk: None,
                    })
                    .collect();
                let vals = states
                    .iter()
                    .map(|_| ValueOut {
                        v: 0.5,
                        trunk: None,
                    })
                    .collect();
                Ok((exps, vals))
            }
        }
        let lp = LatticePlay {
            eval: Arc::new(DummyLatEval),
            n1: 16,
            inflight: 1,
            params,
            secs: 0.0,
            cheap: None,
        };
        let (next, _) = lattice_turn_logged(&s, &lp, 42)
            .expect("ptw=1 spell-enabled immediate necro_kill must succeed without error");
        assert_eq!(next.winner, 1, "side 0 must win immediately via necro_kill");
    }

    struct UniformDummyLatEval;

    impl LatticeEval for UniformDummyLatEval {
        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let exps = reqs
                .iter()
                .map(|r| ExpandOut {
                    logits: vec![0.0; r.slots.len()],
                    values: vec![0.5; r.slots.len()],
                    value: 0.5,
                    energy: 0.0,
                    trunk: None,
                })
                .collect();
            let vals = states
                .iter()
                .map(|_| ValueOut {
                    v: 0.5,
                    trunk: None,
                })
                .collect();
            Ok((exps, vals))
        }
    }

    fn stack_confirm_t1_params() -> T1Params {
        let mut params = T1Params::default();
        params.quick = true;
        params.t2_take = true;
        params.core_pool = true;
        params.c_ch1 = 2.0;
        params.alpha_ch1 = 0.5;
        params.c_ch = 1.0;
        params.alpha_ch = 0.5;
        params.chance_merge = true;
        params.spell_settle_mutant = true;
        params.spell_tail_bypass_cap = 2;
        params.amut = true;
        params.combat_split = true;
        params
    }

    #[test]
    fn lattice_turn_spells_det_handles_root_terminal_necro_kill_both_sides() {
        for mover_side in [0u8, 1u8] {
            let opp_side = 1 - mover_side;
            let mut s = MinionsState::with_map_and_bid(0, 0, 0)
                .with_points_to_win(1)
                .with_spells_wave(6, 0xDEAD_BEEF_0200 + u64::from(mover_side));
            s.cells = [0; NUM_CELLS];
            s.pstate = [0; NUM_CELLS];
            s.water = 0;
            s.side = mover_side;
            s.cells[idx(3, 3) as usize] = encode_cell(mover_side, Unit::NECROMANCER);
            s.cells[idx(3, 4) as usize] = encode_cell(opp_side, Unit::NECROMANCER);
            s.cells[idx(4, 3) as usize] = encode_cell(mover_side, Unit::WARG);
            s.set_damage_on(idx(3, 4), 5);
            let orig_opp_hand = s.spells.as_deref().unwrap().cold.hands[opp_side as usize];
            let orig_deck_seed = s.spells.as_deref().unwrap().cold.deck_seed;

            let lp = LatticePlay {
                eval: Arc::new(UniformDummyLatEval),
                n1: 16,
                inflight: 4,
                params: stack_confirm_t1_params(),
                secs: 0.0,
                cheap: None,
            };
            // Direct call to `lattice_turn_spells_det` previously crashed with
            // `Error: spells determinized search found no legal turn` because `Lattice::new`
            // set `root.terminal = Some(1.0)` with 0 children and `best_child()` returned `None`.
            let (next, _) = lattice_turn_spells_det(&s, &lp, 404_317)
                .expect("lattice_turn_spells_det must recover root terminal necro_kill");
            assert_eq!(
                next.winner,
                mover_side + 1,
                "side {mover_side} must win immediately via necro_kill"
            );
            assert_eq!(
                next.spells.as_deref().unwrap().cold.hands[opp_side as usize],
                orig_opp_hand,
                "ground-truth opponent hand must be preserved on necro_kill"
            );
            assert_eq!(
                next.spells.as_deref().unwrap().cold.deck_seed,
                orig_deck_seed,
                "ground-truth deck_seed must be preserved on necro_kill"
            );
        }
    }

    #[test]
    fn lattice_turn_spells_det_recovers_from_empty_root_retry_and_fallback() {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0)
            .with_points_to_win(1)
            .with_necros([NECRO_RANGED, NECRO_RANGED])
            .with_spells_wave(6, 0x4043_1738);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = bit(idx(0, 3)) | bit(idx(1, 2));
        s.graveyards = bit(idx(1, 1)) | bit(idx(4, 1));
        s.side = 1;
        s.turn = 35;
        s.money = [4, 12];
        // Pair-38-like threatened mover Necromancer (`side = 1` lowercase `n`) surrounded by
        // enemy (`side = 0` uppercase `K`/`G`) units, with safe enemy Necromancer `N`.
        s.cells[idx(4, 5) as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[idx(2, 5) as usize] = encode_cell(1, Unit::SKELETON);
        s.cells[idx(2, 4) as usize] = encode_cell(1, Unit::SKELETON);
        s.cells[idx(3, 4) as usize] = encode_cell(1, Unit::SKELETON);
        s.cells[idx(4, 4) as usize] = encode_cell(1, Unit::SKELETON);
        s.cells[idx(5, 3) as usize] = encode_cell(1, Unit::SKELETON);
        s.cells[idx(1, 5) as usize] = encode_cell(1, Unit::WARG);
        s.cells[idx(4, 6) as usize] = encode_cell(0, Unit::GHOST);
        s.cells[idx(5, 6) as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[idx(5, 5) as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[idx(6, 5) as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[idx(6, 4) as usize] = encode_cell(0, Unit::NECROMANCER);

        // 1. Force primary search to leave an empty root (`n1 = 0`): conservative retry
        //    (`n1.max(16), inflight = 1, quick = false, t2_take = false, amut = false, stbc = 0`)
        //    must recover cleanly and increment `SPELLS_EMPTY_ROOT_RETRIES`.
        let retries_before = SPELLS_EMPTY_ROOT_RETRIES.load(Relaxed);
        let lp_zero = LatticePlay {
            eval: Arc::new(UniformDummyLatEval),
            n1: 0,
            inflight: 4,
            params: stack_confirm_t1_params(),
            secs: 0.0,
            cheap: None,
        };
        let (next_retry, _) = lattice_turn_logged(&s, &lp_zero, 404_317)
            .expect("empty primary root must recover via conservative retry");
        assert!(
            SPELLS_EMPTY_ROOT_RETRIES.load(Relaxed) > retries_before,
            "empty primary root must bump SPELLS_EMPTY_ROOT_RETRIES"
        );
        assert!(
            Minions::outcome(&next_retry).is_terminal() || next_retry.side != s.side,
            "conservative retry must make legal turn progress"
        );

        // 2. Normal `cch1=2.0 + stbc=2 + amut=1 + take=1 + cpool=1` search on the same board.
        let lp_norm = LatticePlay {
            eval: Arc::new(UniformDummyLatEval),
            n1: 16,
            inflight: 4,
            params: stack_confirm_t1_params(),
            secs: 0.0,
            cheap: None,
        };
        let (next_norm, _) = lattice_turn_logged(&s, &lp_norm, 404_317)
            .expect("normal stack-confirm search on Pair-38-like board must succeed");
        assert!(
            Minions::outcome(&next_norm).is_terminal() || next_norm.side != s.side,
            "normal stack-confirm search must make legal turn progress"
        );

        // 3. `legal_fallback_turn` produces legal progress for both Attack phase and PickNecro.
        let fb_attack = legal_fallback_turn(&s);
        assert_ne!(fb_attack.side, s.side, "fallback must advance turn from Attack phase");
        let mut s_pick = s.clone();
        s_pick.adv_necro_sel = true;
        s_pick.necro_pick_pending[1] = true;
        let fb_pick = legal_fallback_turn(&s_pick);
        assert!(
            !fb_pick.necro_pick_pending[1],
            "fallback must resolve pending PickNecro cleanly"
        );
    }

    #[test]
    fn lattice_turn_logged_spells_zero_hidden_state_rng_leak() {
        let mut s1 = MinionsState::with_map_and_bid(0, DEFAULT_GRAVEYARD_BB, 0)
            .with_points_to_win(1)
            .with_spells_wave(6, 0xFACE_0001);
        s1.side = 0;
        let mut s2 = s1.clone();
        {
            let c = s2.spells.as_deref_mut().unwrap().cold_mut();
            c.deck_seed ^= 0x1234_5678_9ABC_DEF0;
            // Mutate hidden opponent hand only (keeping identical mover-observable view).
            let opp_cards: Vec<usize> = c.deck_counts
                .iter()
                .enumerate()
                .filter_map(|(i, &cnt)| (cnt > 0).then_some(i))
                .collect();
            if let Some(&first_i) = opp_cards.first() {
                c.deck_counts[first_i] -= 1;
                c.hands[1][first_i] += 1;
                // Keep opp_hand_size identical by moving one card back if another existed.
                if let Some(&other_i) = opp_cards.get(1) {
                    c.hands[1][first_i] -= 1;
                    c.deck_counts[first_i] += 1;
                    c.deck_counts[other_i] -= 1;
                    c.hands[1][other_i] += 1;
                    // Also swap one card into s1's opp hand so both have opp_hand_size == 1.
                    let c1 = s1.spells.as_deref_mut().unwrap().cold_mut();
                    c1.deck_counts[first_i] -= 1;
                    c1.hands[1][first_i] += 1;
                }
            }
        }
        assert_eq!(
            s1.observable_spell_view(),
            s2.observable_spell_view(),
            "test fixture must share exact mover-observable spell view"
        );
        let lp = LatticePlay {
            eval: Arc::new(UniformDummyLatEval),
            n1: 12,
            inflight: 1,
            params: stack_confirm_t1_params(),
            secs: 0.0,
            cheap: None,
        };
        let (n1, _) = lattice_turn_logged(&s1, &lp, 999).expect("s1 turn");
        let (n2, _) = lattice_turn_logged(&s2, &lp, 999).expect("s2 turn");
        assert_eq!(n1.cells, n2.cells, "chosen board cells must not depend on hidden opp state");
        assert_eq!(n1.money, n2.money, "chosen money must not depend on hidden opp state");
    }
}
