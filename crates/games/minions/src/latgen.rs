//! Turn-lattice generation: games whose every turn is a tier-1 search, plus
//! a tier-2 walk per turn for the tier-2 net's data. See
//! `docs/minions-lattice.md` ("Generation").
//!
//! Each worker thread runs many games at once as resumable tasks: a game's
//! opening, its tier-1 searches, and the tier-2 walk of each turn already
//! searched (which runs alongside the game's next tier-1 search). A round
//! advances every task to its next net request, evaluates all of them in one
//! batched call per kind, and feeds the results back; several workers keep
//! the batcher's GPU runners busy.
//!
//! Output under `out`:
//! - `t1/chunk_W_NNNNN.bin`: steps-format value records
//!   ([`crate::stepsp::encode_record`]) of each searched turn start, target =
//!   the tier-1 root value after the search, prior = the root's own value,
//!   visits = the root's visits.
//! - `t2/chunk_W_NNNNN.bin` + `.kids`: tier-2 records, header
//!   `b"MLT2", version, count, T2_REC_BYTES`, then per record:
//!
//! | off | type | field |
//! |---|---|---|
//! | 0 | u8 | root active count |
//! | 1 | u8 | node active count |
//! | 2 | u8 | node stage (0 fates, 1 moves, 2 spawns) |
//! | 4 | u16 | kids |
//! | 6 | u16 | turn |
//! | 8 | f32 | node visits (indirect included) |
//! | 12 | f32 | node mean value |
//! | 16 | u16 × 96 | root (turn start) active indices |
//! | 208 | f32 × 16 | root scalars |
//! | 272 | u16 × 96 | node active indices (`next` plane left out) |
//! | 464 | f32 × 16 | node scalars |
//!
//!   The `.kids` file (header `b"MLTK", version, count, 12`) holds each
//!   record's kids in order: `u8 cell, u8 slot, u16 pad, f32 visits, f32
//!   mean value`.

use std::any::Any;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::env::{self, var as env_var};
#[cfg(target_env = "gnu")]
use std::ffi::c_int;
use std::fs::{self, create_dir_all, write as fs_write, OpenOptions};
use std::hash::{BuildHasher, Hash, Hasher};
use std::io::{ErrorKind, Write};
use std::mem::{self, replace, swap, take};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, panicking, ScopedJoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, bail, ensure, Result};
use foldhash::fast::FixedState as FastFixedState;
use foldhash::quality::FixedState;
use playground_core::Game;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};
use serde_json::{from_slice, json, to_vec, Value};

use crate::bitboard::Bb;
use crate::cdf::CdfHead;
use crate::direct_spell_dp::{
    clear_direct_dp_memo, direct_spell_dp_stats, disp_zone_decline_stats,
};
use crate::game::{
    match_equity_even, match_equity_slope, Minions, MinionsState, BID_MAX, BID_MIN,
    LEGACY_STATE_BYTES, MAX_TURNS, STATE_BYTES, STATE_BYTES_V2, STATE_BYTES_V3, STATE_BYTES_V5,
    STATE_BYTES_V6, STATE_BYTES_V7,
};
use crate::lattice::{
    clear_global_lat_return, clear_worker_tls_pools, follow_sat_exhausted_count, keep_sink_trunks,
    keep_sink_trunks_at, necro_kill, noisy_pick, reclaim_mimalloc_heap, CarriedPcbNogoods,
    CsNodeKey, ExpandReq, Key, Kind, KthMode, Lattice, LatticeEval, Need, PcbNodeKey, Pending,
    ReachFailDiag, Rooted, RootedParams, SinkTrunks, SpellNodeKey, T2Record, Trunk, Walk,
    WalkParams, AMUT_STAGE_NAMES, AMUT_STATS, DEATH_CAUSE, KTH_KID_BYTES, NONE,
    T1_CS_MIN_KID_VISITS, T1_CS_MIN_TOTAL_VISITS,
};
use crate::lattice_ort::{clear_ort_tls_caches, eval_arb_roster, eval_lview_v2_opt};
use crate::lattice_ui::{board_hex, post_position, turn_label_node};
use crate::lview::{
    arb_decl_inputs, arb_node_inputs, arb_turn_inputs, decl_features_ver, decl_state,
    net_slot_for, node_features_ver, push_features, ArbNodeInputs, ArbTurnInputs, NET_SLOTS,
    NET_SLOTS_ARB_K104, NET_SLOTS_ARB_K73, N_GLOBAL_SCALARS, N_GLOBAL_SCALARS_S18,
    N_GLOBAL_SCALARS_S22, N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50,
};
use crate::map::{
    generate_random_map, pick_standard_map, DEFAULT_GRAVEYARD_BB, NUM_CELLS, STANDARD_MAPS,
};
use crate::sat::{
    clear_pareto_memo, clear_terrain_sat_caches, maybe_log_sat_cache_stats, sat_cache_stats,
    SAT_UNKNOWN,
};
use crate::spells::{MAX_SPELLS_WAVE, NUM_SPELLS, RDUR_CHANNELS, RSPELL_CHANNELS};
use crate::steps::{
    exact_sat_fallback_count, finish_moves_fail_count, undec_reason_snapshot, Stage, StepState,
    View, MAX_ACTIVE, N_SCALARS, N_SCALARS_S16,
};
use crate::stepsp::{
    encode_record, even_bid_target, outcome_code, with_money_bid, EVEN_BID_MAX, OUTCOME_AT,
    REC_BYTES, REC_BYTES_S16, VERSION,
};
use crate::t2route;
use crate::tally::flush as flush_tally;
use crate::tier1::{
    edge_v, ChanceKind, Need1, SpecialTurn, T1Params, Tier1, Visit, XWORLD_SHARED_STATS,
};
use crate::turn::{realize as realize_turn, TurnSpec, NO_MOVE};
use crate::units::{
    sample_roster_for_wave, NecroKind, NecroSpec, RosterKind, RosterRef, ADV_NECROS_FULL,
    ALL_ADV_NECROS_MASK, ALL_ADV_NECROS_WAVE1_MASK, ALL_ADV_NECROS_WAVE3_MASK, MAX_ROSTER_SLOTS,
    NECRO_ARCANE, NECRO_BASIC, NECRO_CATALOG, NECRO_CATALOG_WAVE1, NECRO_CATALOG_WAVE3,
    N_ADV_NECROS,
};

pub const T2_VERSION: u32 = 1;

/// Maximum spell-era interior T1 value targets emitted per `RootWorld` or `MergedWorld`
/// chance parent (`Wave 48`): keeps at most one counterfactual sampled-hand/offer decision
/// child per distinct board (deterministic tie-break: `(done_n desc, world_idx asc, node_idx asc)`).
pub const MAX_SPELL_INTERIOR_PER_CHANCE: usize = 1;

#[cfg(target_env = "gnu")]
extern "C" {
    fn malloc_trim(pad: usize) -> c_int;
}

/// Return freed glibc heap pages (primarily C++ CaDiCaL arenas) back to the OS.
#[inline]
fn trim_glibc_heap() {
    #[cfg(target_env = "gnu")]
    unsafe {
        let _ = malloc_trim(0);
    }
}

/// RAII guard declared FIRST in each scoped worker closure so it runs LAST (after `Worker` and
/// its `Tier1`/`Lattice` buffers drop), freeing all worker TLS pools on the owning mimalloc theap
/// and force-collecting its pages before the thread exits.
struct WorkerTlsCleanupGuard;

impl Drop for WorkerTlsCleanupGuard {
    fn drop(&mut self) {
        clear_worker_tls_pools();
        clear_ort_tls_caches();
        clear_pareto_memo();
        clear_terrain_sat_caches();
        clear_direct_dp_memo();
        reclaim_mimalloc_heap();
    }
}

/// Reclaim global return buffers, abandoned mimalloc segments, and freed glibc heap pages
/// at phase boundaries (openings -> T1, T1 -> T2 handoff, T2 exit).
#[inline]
fn reclaim_phase_handoff_memory() {
    clear_global_lat_return();
    reclaim_mimalloc_heap();
    trim_glibc_heap();
}

fn latgen_mem_enabled(v: &str) -> bool {
    let s = v.trim();
    s == "1" || s.eq_ignore_ascii_case("true")
}

fn latgen_mem_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_var("LATGEN_MEM").is_ok_and(|v| latgen_mem_enabled(&v)))
}
/// Random handicaps (`GenConfig::random_handicap`): centred on the even
/// point of equal-net matches (~3).
pub const HANDICAP_MEAN: f64 = 3.5;
/// The default spread (--handicap-std). 3 for a few hours on 2026-10-11,
/// "until money is understood" (user): that ~0 money slope was a probe
/// artefact (the steps-format export), the nets price money at ~0.09 value
/// per dollar, so a std of 3 mostly made lopsided games. Back to 1.
pub const HANDICAP_STD: f64 = 1.0;
pub const T2_REC_BYTES_S16: usize = 16 + 4 * MAX_ACTIVE + 8 * N_SCALARS_S16; // 528 at 7x7
pub const T2_REC_BYTES: usize = 16 + 4 * MAX_ACTIVE + 8 * N_SCALARS; // 576 at 7x7
pub const T2_KID_BYTES: usize = 12;

// ── Frozen `arb24` on-disk binary constants (exact match with #1239 / arb-ml-py) ──

pub const ARB_BIN_VERSION: u32 = 1;
/// Spell Era Wave 1 `v2` header version for `MSTA`/`MLA2`/`MLAE` (`s50/k98/d16` + `rspell/rdur`).
pub const ARB_BIN_VERSION_V2: u32 = 2;
/// `MLRS` v2 `.rosters` header version (220B records with per-side Necromancers).
pub const MLRS_VERSION: u32 = 2;
pub const MLRS_MAGIC: &[u8; 4] = b"MLRS";
pub const MSTA_MAGIC: &[u8; 4] = b"MSTA";
pub const MLA2_MAGIC: &[u8; 4] = b"MLA2";
pub const MLAE_MAGIC: &[u8; 4] = b"MLAE";

/// Legacy `MLRS` v1 `.rosters` record size: `avail: [u32; 2]` (8B) + `24 * 8B UnitDef` (192B) = 200B.
pub const MLRS_V1_REC_BYTES: usize = 8 + MAX_ROSTER_SLOTS * 8;
/// `MLRS` v2 `.rosters` record size: `200B` + `2 * 8B Necro UnitDef` + `4B econ` = `220B`.
pub const MLRS_REC_BYTES: usize = MLRS_V1_REC_BYTES + 20;
const ARB_TAIL_PAD: usize = if NUM_CELLS % 2 == 1 { 2 } else { 0 };
const RSPELL_BYTES: usize = RSPELL_CHANNELS * NUM_SPELLS;
const RDUR_BYTES: usize = NUM_CELLS * RDUR_CHANNELS;
/// Legacy `s18` `MSTA` record size (`340B` at `N=10` / `240B` at `N=7`).
const MSTA_REC_BYTES_S18: usize =
    20 + N_GLOBAL_SCALARS_S18 * 4 + 2 * NUM_CELLS + MAX_ROSTER_SLOTS * 2 + ARB_TAIL_PAD;
/// Legacy `s22` `MSTA` record size (`356B` at `N=10` / `256B` at `N=7`).
const MSTA_REC_BYTES_S22: usize =
    20 + N_GLOBAL_SCALARS_S22 * 4 + 2 * NUM_CELLS + MAX_ROSTER_SLOTS * 2 + ARB_TAIL_PAD;
/// `MSTA` v1 (`t1/chunk_*.bin`) record size: `412B` at `N=10` / `312B` at `N=7` (`s36`).
pub const MSTA_REC_BYTES: usize =
    20 + N_GLOBAL_SCALARS_S36 * 4 + 2 * NUM_CELLS + MAX_ROSTER_SLOTS * 2 + ARB_TAIL_PAD;
/// `MLA2` v1 (`t2/chunk_*.bin`) record size: `804B` at `N=10` / `600B` at `N=7` (`s36`).
pub const MLA2_REC_BYTES: usize =
    20 + 2 * N_GLOBAL_SCALARS_S36 * 4 + 4 * NUM_CELLS + 2 * MAX_ROSTER_SLOTS * 2;
/// `MLAE` v1 (`t1e/chunk_*.bin`) record size: `412B` at `N=10` / `312B` at `N=7` (`s36`).
pub const MLAE_REC_BYTES: usize =
    20 + N_GLOBAL_SCALARS_S36 * 4 + 2 * NUM_CELLS + MAX_ROSTER_SLOTS * 2 + ARB_TAIL_PAD;
/// `MSTA` v2 (`t1/chunk_*.bin`) record size: `1052B` at `N=10` / `748B` at `N=7` (`s50/k98/d16`).
pub const MSTA_REC_BYTES_V2: usize = 20
    + N_GLOBAL_SCALARS_S50 * 4
    + 2 * NUM_CELLS
    + MAX_ROSTER_SLOTS * 2
    + ARB_TAIL_PAD
    + RSPELL_BYTES
    + RDUR_BYTES;
/// `MLA2` v2 (`t2/chunk_*.bin`) record size: `2084B` at `N=10` / `1472B` at `N=7` (`s50/k98/d16`).
pub const MLA2_REC_BYTES_V2: usize = 20
    + 2 * N_GLOBAL_SCALARS_S50 * 4
    + 4 * NUM_CELLS
    + 2 * MAX_ROSTER_SLOTS * 2
    + 2 * (RSPELL_BYTES + RDUR_BYTES);
/// `MLAE` v2 (`t1e/chunk_*.bin`) record size: `1052B` at `N=10` / `748B` at `N=7` (`s50/k98/d16`).
pub const MLAE_REC_BYTES_V2: usize = MSTA_REC_BYTES_V2;
/// Legacy `s18` pending `lv_t1_pending` buffer size (`MSTA_s18 + MLRS_v1`).
const MSTA_PENDING_BYTES_S18: usize = MSTA_REC_BYTES_S18 + MLRS_V1_REC_BYTES;
/// Legacy `s22` pending `lv_t1_pending` buffer size (`MSTA_s22 + MLRS_v2`).
const MSTA_PENDING_BYTES_S22: usize = MSTA_REC_BYTES_S22 + MLRS_REC_BYTES;
/// Pending `lv_t1_pending` buffer size under `arb24` `s36`: `MSTA_REC_BYTES` + trailing 220B `MLRS` v2 entry
/// so delayed outcome flushes always re-intern into the active chunk's `.rosters` table.
const MSTA_PENDING_BYTES: usize = MSTA_REC_BYTES + MLRS_REC_BYTES;
/// Pending `lv_t1_pending` buffer size under `arb24` v2 `s50`: `MSTA_REC_BYTES_V2` + trailing 220B `MLRS` v2 entry.
const MSTA_PENDING_BYTES_V2: usize = MSTA_REC_BYTES_V2 + MLRS_REC_BYTES;

const _: () = assert!(MLRS_V1_REC_BYTES == 200);
const _: () = assert!(MLRS_REC_BYTES == 220);
const _: () = assert!(MSTA_REC_BYTES % 4 == 0);
const _: () = assert!(MLA2_REC_BYTES % 4 == 0);
const _: () = assert!(MLAE_REC_BYTES % 4 == 0);
const _: () = assert!(MSTA_REC_BYTES_V2 % 4 == 0);
const _: () = assert!(MLA2_REC_BYTES_V2 % 4 == 0);
const _: () = assert!(MLAE_REC_BYTES_V2 % 4 == 0);
#[cfg(feature = "board10")]
const _: () = assert!(
    MSTA_REC_BYTES_V2 == 1052 && MLA2_REC_BYTES_V2 == 2084 && MLAE_REC_BYTES_V2 == 1052
);
#[cfg(not(feature = "board10"))]
const _: () = assert!(
    MSTA_REC_BYTES_V2 == 748 && MLA2_REC_BYTES_V2 == 1472 && MLAE_REC_BYTES_V2 == 748
);

/// Sampling regime for `--necro-mix`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NecroMixRegime {
    /// Symmetric Basic Necromancer (`[NECRO_BASIC; 2]`).
    Basic,
    /// Symmetric Arcane Necromancer (`[NECRO_ARCANE; 2]`).
    Arcane,
    /// Uniform symmetric specialist from `{zombie, deadly, ranged, flurry, mounted}`.
    SymSpecialist,
    /// Uniform symmetric variant from all 7 canonical Necromancers.
    SymAny,
    /// Uniform asymmetric pair `(p0 != p1)` drawn without replacement from all 7 variants.
    AsymAny,
    /// Explicit fixed `(p0, p1)` Necromancer pair.
    Fixed([NecroSpec; 2]),
}

/// Backward-compatible default `--necro-mix` when unset (Basic Necros only).
pub const DEFAULT_NECRO_MIX: &str = "basic:1";
/// Track 2 balanced overnight `--necro-mix` preset (`#1376`).
pub const TRACK2_NECRO_MIX: &str = "basic:0.25,arcane:0.15,sym_specialist:0.20,asym:0.40";

/// Default normalized `(NecroMixRegime, weight)` mix (`basic:1`).
pub fn default_necro_mix() -> Vec<(NecroMixRegime, f64)> {
    vec![(NecroMixRegime::Basic, 1.0)]
}

/// Parse a `--necro-mix` specification (e.g. `"basic:1"`,
/// `"basic:0.25,arcane:0.15,sym_specialist:0.20,asym:0.40"`,
/// `"sym_any:0.40,asym_any:0.40,basic:0.20"`, or `"deadly_vs_basic:0.5,flurry:0.5"`).
pub fn parse_necro_mix(spec: &str) -> Result<Vec<(NecroMixRegime, f64)>> {
    let mut out = Vec::new();
    let mut total = 0.0f64;
    for raw in spec.split(',') {
        let part = raw.trim();
        if part.is_empty() {
            continue;
        }
        let (kind_s, w_s) = part.split_once(':').ok_or_else(|| {
            anyhow!("invalid --necro-mix entry '{part}' (expected regime:weight)")
        })?;
        let key = kind_s.trim().to_ascii_lowercase();
        let regime = match key.as_str() {
            "basic" | "sym_basic" => NecroMixRegime::Basic,
            "arcane" | "sym_arcane" | "basic_def10" => NecroMixRegime::Arcane,
            "sym_specialist" | "specialist" | "sym_spec" => NecroMixRegime::SymSpecialist,
            "sym_any" | "sym" => NecroMixRegime::SymAny,
            "asym" | "asym_any" | "asym_pair" => NecroMixRegime::AsymAny,
            other => {
                if let Some((a, b)) = other.split_once("_vs_").or_else(|| other.split_once('+')) {
                    let n0 = NecroSpec::from_name(a).ok_or_else(|| {
                        anyhow!("unknown necro '{a}' in --necro-mix entry '{part}'")
                    })?;
                    let n1 = NecroSpec::from_name(b).ok_or_else(|| {
                        anyhow!("unknown necro '{b}' in --necro-mix entry '{part}'")
                    })?;
                    NecroMixRegime::Fixed([n0, n1])
                } else if let Some(n) = NecroSpec::from_name(other) {
                    NecroMixRegime::Fixed([n, n])
                } else {
                    bail!(
                        "unknown --necro-mix regime '{other}' (expected basic|arcane|sym_specialist|sym_any|asym|asym_any|<necro>|<p0>_vs_<p1>)"
                    );
                }
            }
        };
        let w: f64 = w_s
            .trim()
            .parse()
            .map_err(|_| anyhow!("invalid --necro-mix weight '{w_s}' in '{part}'"))?;
        ensure!(
            w.is_finite() && w >= 0.0,
            "--necro-mix weight must be finite and >= 0, got {w}"
        );
        if w > 0.0 {
            out.push((regime, w));
            total += w;
        }
    }
    ensure!(
        !out.is_empty() && total > 0.0,
        "--necro-mix must specify at least one positive weight"
    );
    for (_, w) in &mut out {
        *w /= total;
    }
    Ok(out)
}

/// Sample a random proper subset (`c ∈ 0..6`, never `0x3F`) of the 6 advanced Necromancers.
pub fn sample_necros_used_subset<R: Rng + ?Sized>(rng: &mut R) -> u8 {
    let c = rng.gen_range(0..N_ADV_NECROS);
    let mut slots = [0u8, 1, 2, 3, 4, 5];
    slots.shuffle(rng);
    let mut mask = 0u8;
    for &k in &slots[..c] {
        mask |= 1u8 << k;
    }
    mask & ALL_ADV_NECROS_MASK
}

/// Sample a random proper subset (`c ∈ 0..7`, never `0x7F`) of all 7 Wave-1/2 advanced Necromancers.
pub fn sample_necros_used_subset_spells<R: Rng + ?Sized>(rng: &mut R) -> u8 {
    sample_necros_used_subset_for_wave(rng, 1)
}

/// Wave-aware proper subset sampler of selectable advanced Necromancers:
/// - `spells_wave == 0`: `c ∈ 0..6` over slots `0..6` (`& 0x3F`, never `0x3F`)
/// - `spells_wave in 1..=2`: `c ∈ 0..7` over slots `0..7` (`& 0x7F`, never `0x7F`)
/// - `spells_wave >= 3`: `c ∈ 0..8` over slots `0..8` (`& 0xFF`, never `0xFF`)
pub fn sample_necros_used_subset_for_wave<R: Rng + ?Sized>(rng: &mut R, spells_wave: u8) -> u8 {
    if spells_wave == 0 {
        return sample_necros_used_subset(rng);
    }
    if spells_wave >= 3 {
        let c = rng.gen_range(0..8usize);
        let mut slots = [0u8, 1, 2, 3, 4, 5, 6, 7];
        slots.shuffle(rng);
        let mut mask = 0u8;
        for &k in &slots[..c] {
            mask |= 1u8 << k;
        }
        mask & ALL_ADV_NECROS_WAVE3_MASK
    } else {
        let c = rng.gen_range(0..7usize);
        let mut slots = [0u8, 1, 2, 3, 4, 5, 6];
        slots.shuffle(rng);
        let mut mask = 0u8;
        for &k in &slots[..c] {
            mask |= 1u8 << k;
        }
        mask & ALL_ADV_NECROS_WAVE1_MASK
    }
}

/// Sample a `(P0, P1)` Necromancer pair from a normalized `--necro-mix` (spell-less 7-necro catalog).
pub fn sample_necro_mix<R: Rng + ?Sized>(
    rng: &mut R,
    mix: &[(NecroMixRegime, f64)],
) -> [NecroSpec; 2] {
    sample_necro_mix_for_wave(rng, mix, 0)
}

/// Wave-aware `(P0, P1)` Necromancer pair sampler from a normalized `--necro-mix`:
/// - `spells_wave == 0`: 7-necro [`NECRO_CATALOG`] / 5 specialists
/// - `spells_wave in 1..=2`: 8-necro [`NECRO_CATALOG_WAVE1`] (`+mana`) / 6 specialists
/// - `spells_wave >= 3`: 9-necro [`NECRO_CATALOG_WAVE3`] (`+mana`, `+terrain`) / 7 specialists
pub fn sample_necro_mix_for_wave<R: Rng + ?Sized>(
    rng: &mut R,
    mix: &[(NecroMixRegime, f64)],
    spells_wave: u8,
) -> [NecroSpec; 2] {
    if mix.is_empty() {
        return [NECRO_BASIC; 2];
    }
    let mut u = rng.gen::<f64>();
    let mut chosen = mix.last().unwrap().0;
    for &(r, w) in mix {
        if u < w {
            chosen = r;
            break;
        }
        u -= w;
    }
    let catalog = if spells_wave >= 3 {
        &NECRO_CATALOG_WAVE3[..]
    } else if spells_wave >= 1 {
        &NECRO_CATALOG_WAVE1[..]
    } else {
        &NECRO_CATALOG[..]
    };
    match chosen {
        NecroMixRegime::Basic => [NECRO_BASIC; 2],
        NecroMixRegime::Arcane => [NECRO_ARCANE; 2],
        NecroMixRegime::SymSpecialist => {
            if spells_wave >= 3 {
                let specs = &ADV_NECROS_FULL[1..8];
                let spec = specs[rng.gen_range(0..specs.len())];
                [spec, spec]
            } else if spells_wave >= 1 {
                let specs = &ADV_NECROS_FULL[1..7];
                let spec = specs[rng.gen_range(0..specs.len())];
                [spec, spec]
            } else {
                let idx = rng.gen_range(0..NecroKind::SPECIALISTS.len());
                let spec = NecroKind::SPECIALISTS[idx].spec();
                [spec, spec]
            }
        }
        NecroMixRegime::SymAny => {
            let idx = rng.gen_range(0..catalog.len());
            let spec = catalog[idx].spec;
            [spec, spec]
        }
        NecroMixRegime::AsymAny => {
            let n = catalog.len();
            let i0 = rng.gen_range(0..n);
            let mut i1 = rng.gen_range(0..(n - 1));
            if i1 >= i0 {
                i1 += 1;
            }
            [catalog[i0].spec, catalog[i1].spec]
        }
        NecroMixRegime::Fixed(pair) => pair,
    }
}

/// Default `--roster-mix` weights for `--arb-roster` self-play.
pub const DEFAULT_ROSTER_MIX: &str = "techline_var:0.45,random:0.40,classic:0.10,asym4:0.05";

/// Default normalized `(RosterKind, weight)` mix for `--arb-roster`.
pub fn default_roster_mix() -> Vec<(RosterKind, f64)> {
    vec![
        (RosterKind::TechlineVar, 0.45),
        (RosterKind::Random, 0.40),
        (RosterKind::Classic, 0.10),
        (RosterKind::Asym4, 0.05),
    ]
}

/// Parse a `--roster-mix` specification (`"techline_var:0.45,random:0.40,classic:0.10,asym4:0.05"`)
/// into normalized positive-weight `(RosterKind, weight)` pairs.
pub fn parse_roster_mix(spec: &str) -> Result<Vec<(RosterKind, f64)>> {
    let mut out = Vec::new();
    let mut total = 0.0f64;
    for raw in spec.split(',') {
        let part = raw.trim();
        if part.is_empty() {
            continue;
        }
        let (kind_s, w_s) = part.split_once(':').ok_or_else(|| {
            anyhow!("invalid --roster-mix entry '{part}' (expected kind:weight)")
        })?;
        let kind = match kind_s.trim().to_ascii_lowercase().as_str() {
            "techline_var" | "techline" => RosterKind::TechlineVar,
            "random" => RosterKind::Random,
            "catalog" => RosterKind::Catalog,
            "classic" => RosterKind::Classic,
            "asym4" => RosterKind::Asym4,
            other => bail!(
                "unknown --roster-mix kind '{other}' (expected techline_var|techline|random|catalog|classic|asym4)"
            ),
        };
        let w: f64 = w_s
            .trim()
            .parse()
            .map_err(|_| anyhow!("invalid --roster-mix weight '{w_s}' in '{part}'"))?;
        ensure!(
            w.is_finite() && w >= 0.0,
            "--roster-mix weight must be finite and >= 0, got {w}"
        );
        if w > 0.0 {
            out.push((kind, w));
            total += w;
        }
    }
    ensure!(
        !out.is_empty() && total > 0.0,
        "--roster-mix must specify at least one positive weight"
    );
    for (_, w) in &mut out {
        *w /= total;
    }
    Ok(out)
}

/// Parse a `--mp-probs` / `--ptw-mix` specification (`"1:0.5,2:0.35,3:0.15"`) into
/// positive-weight `(points_to_win, weight)` pairs.
pub fn parse_mp_probs(spec: &str) -> Result<Vec<(u8, f64)>> {
    let mut out = Vec::new();
    let mut total = 0.0f64;
    for raw in spec.split(',') {
        let part = raw.trim();
        if part.is_empty() {
            continue;
        }
        let (ptw_s, w_s) = part
            .split_once(':')
            .ok_or_else(|| anyhow!("invalid --mp-probs entry '{part}' (expected ptw:weight)"))?;
        let ptw: u8 = ptw_s
            .trim()
            .parse()
            .map_err(|_| anyhow!("invalid points_to_win '{ptw_s}' in --mp-probs"))?;
        ensure!(ptw >= 1, "--mp-probs points_to_win must be >= 1, got {ptw}");
        let w: f64 = w_s
            .trim()
            .parse()
            .map_err(|_| anyhow!("invalid weight '{w_s}' in --mp-probs"))?;
        ensure!(
            w.is_finite() && w >= 0.0,
            "--mp-probs weight must be finite and >= 0, got {w}"
        );
        if w > 0.0 {
            out.push((ptw, w));
            total += w;
        }
    }
    ensure!(
        !out.is_empty() && total > 0.0,
        "--mp-probs '{spec}' must contain at least one positive weight"
    );
    Ok(out)
}

/// Widenings in flight per game now: `LATTICE_FLIP_WHAT=inflight` uses `LATTICE_INFLIGHT2` in arm 1 (in-process A/B).
fn inflight_now(base: usize) -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if crate::lattice::flip_applies("inflight") && crate::lattice::flip_arm() == 1 {
        *V.get_or_init(|| {
            std::env::var("LATTICE_INFLIGHT2")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(base)
        })
    } else {
        base
    }
}

#[derive(Clone, Debug)]

pub struct GenConfig {
    pub out: PathBuf,
    pub workers: usize,
    /// Games per worker.
    pub games: usize,
    /// Tier-1 visits per turn.
    pub n1: u32,
    /// Tier-1 visits in flight per search.
    pub inflight1: usize,
    pub t1: T1Params,
    pub walk: WalkParams,
    /// The next turn: tempered root visits plus Dirichlet noise.
    pub temp1: f64,
    /// Root `temp1` tail truncation: zero out selection weight for any root child
    /// with visits `< temp1_min_frac * max_visits` (`0.0` = off; always keeps kids
    /// at `max_visits` so the distribution is never empty).
    pub temp1_min_frac: f32,
    /// Early-turn root temperature applied for `turn < temp1_early_turns` when both
    /// `temp1_early > 0.0` and `temp1_early_turns > 0` (`0.0` = off, use `temp1`).
    pub temp1_early: f64,
    /// Exclusive upper turn bound for `temp1_early` (`0` = off).
    pub temp1_early_turns: u32,
    /// Turn at which root selection switches to greedy (`effective temp1 = 0.0` for
    /// `turn >= temp1_greedy_turn`, also activating `pick_lcb_c` when Dirichlet is off;
    /// `0` = off).
    pub temp1_greedy_turn: u32,
    /// Smooth exponential decay timescale in turns for root visit temperature
    /// (`0.0` = legacy piecewise schedule; when `> 0.0`,
    /// `tau(t) = temp1 + (max(temp1_early, temp1) - temp1) * exp(-t / temp1_decay)`
    /// across all turns with no hard greedy turn cliff).
    pub temp1_decay: f64,
    /// Boltzmann-Q root selection initial temperature (`0.0` = off / legacy visit-temp):
    /// samples root child `i` with weight `exp((q_i - q_max) / tau(played))` across all
    /// visited root children (`done_n >= 1`, fallback all children) with no `min_frac`
    /// truncation and no turn-10 greedy cliff.
    pub root_q_temp: f64,
    /// Asymptotic floor temperature for Boltzmann-Q root selection (`0.0` = decays to 0).
    pub root_q_temp_min: f64,
    /// Exponential decay timescale in turns for Boltzmann-Q root selection
    /// (`tau(t) = tau_min + (tau0 - tau_min) * exp(-t / decay)` when `> 0.0`, else constant `tau0`).
    pub root_q_decay: f64,
    /// Per-turn full-support exploratory tail draw probability (`0.0` = off): independent
    /// of turn number, samples from uniform (when `traj_eps_temp <= 0.0`) or Boltzmann-Q
    /// (at `traj_eps_temp`) over visited root children and marks `was_explore_tail = true`.
    pub traj_eps: f64,
    /// Temperature for `traj_eps` exploratory tail draws (`0.0` = uniform over root children).
    pub traj_eps_temp: f64,
    /// Off-policy outcome masking threshold (`< 0.0` = off): when `>= 0.0`, if
    /// `was_explore_tail || (q_best - q_picked > mask_explore_dq)`, flush `lv_t1_pending`
    /// for this game as unlabeled (`winner = 0`, preserving clean MCTS Bellman `root_v`)
    /// so subsequent turns start a clean-outcome suffix.
    pub mask_explore_dq: f32,
    /// KataGo playout-cap randomization: probability of a full (`n1`) recorded turn
    /// (`1.0` = off; when `< 1.0 && pcr_n1 > 0 && pcr_n1 < n1`, remaining turns
    /// search to `pcr_n1`, play a move, and skip recording `t1`/`t1e`/`t2`).
    pub pcr_prob: f32,
    /// Fast-turn visit cap under playout-cap randomization (`0` = off / use `n1`).
    pub pcr_n1: u32,
    /// When `true` with `--lview` and PCR, also push fast-turn roots into `lv_t1_pending`
    /// with `visits = 0` sentinel (stamped with exact `outcome_code` + `z` at game end)
    /// without incrementing `t1_records`/`turns` or emitting `t1e/`/`t2/`/`rooted_q`.
    pub pcr_fast_value: bool,
    /// Adaptive fast-budget probe visits on decided full turns (`0` = legacy off; recommended `200..250`).
    pub decided_n1: u32,
    /// Decided-turn margin: triggers when `(root_q - 0.5).abs() >= decided_margin` (default `0.23`).
    pub decided_margin: f32,
    /// Decided-turn child Q spread cap: triggers when `q_best - q_p75 <= decided_spread` (default `0.02`).
    pub decided_spread: f32,
    /// When `true`, skip queueing `rooted_q` T2 roots on decided-stopped turns (default `false`).
    pub decided_skip_rooted: bool,
    /// Probability in `[0.0, 1.0]` of queueing `rooted_q` T2 roots on decided-stopped turns
    /// (`< 0.0` = legacy `decided_skip_rooted` bool).
    pub decided_rooted_prob: f32,
    /// Dedicated per-variable uniform prior floor for `advance_rooted` downstream PUCT
    /// (`< 0.0` = inherit `t1.t2_prior_floor`; allows full rooted combo coverage at zero Tier-1 search cost).
    pub rooted_prior_floor: f32,
    /// Minimum `state.turn` to allow `decided_n1` early stop and `decided_skip_rooted` (`0` = legacy all turns;
    /// anchored to `turns_left <= MAX_TURNS - decided_min_turn` so it stays cap-invariant at cap 30/40/50).
    pub decided_min_turn: u32,
    /// Adjudication turn cap for newly generated games (`0` = no turn cap / unlimited; default `MAX_TURNS = 30`).
    /// Opening-invariant: stamped as `real.turn + turn_cap * points_to_win` once the opening completes (never re-stamped on carried/pool games).
    pub turn_cap: u16,
    /// Match target points for newly generated games (`>= 1`, default `1`).
    pub points_to_win: u8,
    /// Optional mixture `(points_to_win, weight)` sampled per newly generated game
    /// (overrides `points_to_win` when non-empty).
    pub mp_probs: Vec<(u8, f64)>,
    /// Minimum completed child visits (`done_n >= n`) to include a root child in `is_decided_turn`'s
    /// `q_best - q_p75` spread check, requiring at least 2 verified children (`0` = legacy all children).
    pub decided_min_child_visits: u32,
    /// When `true`, decided-stopped turns do not count toward `--target-t1` stop quota
    /// (`t1_records - decided_stops >= target_t1`), while still emitting their `t1` records
    /// and preserving exact carryover flow conservation (`false` = legacy).
    pub decided_skip_quota: bool,
    /// Per-turn Tier-1 visit target for early full turns (`state.turn < t1_early_turns`; `0` = disabled, use `n1`).
    pub t1_early_n1: u32,
    /// Exclusive upper turn bound for `t1_early_n1` (default `8`, i.e., turns `0..7`).
    pub t1_early_turns: u32,
    /// Protect the top-K root children by visit count from cold interior lattice compaction
    /// (`0` = legacy off; recommended `4`).
    pub keep_tree_protect_top: usize,
    /// Wire `CorePool` followup bursts (`--core-pool-burst`) into self-play (`false` = legacy off).
    pub latgen_core_pool_burst: bool,
    pub dir1_alpha: f64,
    pub dir1_frac: f64,
    /// Exclusive upper turn bound for applying `dir1_frac` (`0` = legacy all turns).
    pub dir1_early_turns: u32,
    /// Games start `MAX_TURNS - G` turns in, G geometric on 1, 2, ... with
    /// this mean (the opening is played ply by ply from the net's values).
    pub from_end_mean: f64,
    /// If positive, G's median instead (overrides the mean): turn
    /// `MAX_TURNS - median` is the median start.
    pub from_end_median: f64,
    /// If positive, overrides both: the start turn itself is geometric on
    /// 0, 1, 2, ... (below `MAX_TURNS`) with this mean.
    pub start_turn_mean: f64,
    /// If positive, overrides the above: the start turn is uniform on
    /// 0..=min(this, MAX_TURNS - 2).
    pub start_turn_max: u32,
    /// If positive, overrides the above: openings of D turns from the start, D geometric on 1, 2, ... with this
    /// median (redrawn above `MAX_TURNS - 2`).
    pub open_turns_median: f64,
    /// If positive: D centred on `open_turns_median` instead, `median +- G` with G geometric on 0, 1, ... with this
    /// median and a fair sign (redrawn outside 1..=MAX_TURNS - 2).
    pub open_turns_spread: f64,
    /// With `open_turns_median`: this fraction of games starts at the start position (depth 0).
    pub open_turns_zero_frac: f64,
    /// With `open_turns_median`: the opening's end position gets L turns left (counter `MAX_TURNS - L`, the side to
    /// move's parity kept), L geometric on 1, 2, ... with this median (redrawn at `MAX_TURNS` or more), whatever D.
    pub turns_left_median: f64,
    /// If positive (user 2026-11-14: the nets misjudge opening money differences, too few seen): every game's start
    /// position, at the end of its opening (depth 0 too), gets d extra dollars for one side, d uniform on -J..=J
    /// (positive: side 0), the adjudication window shifted by d to match.
    pub open_money_jitter: u16,
    /// Final-result value targets (user 2026-11-14: unbiased, unlike search values): a searched turn's tier-1
    /// record waits for its game to end and takes the game's result for its mover (`StepState::terminal_value`,
    /// depth reinforcement included); at the stop every game in play is finished instead of dropped (dropping
    /// would over-represent short games). Not with `stepwise`, `anchor` or `keep_tree`.
    pub t1_final: bool,
    /// Drain all in-flight games to terminal once `secs` / `target_t1` / `target_t2` triggers,
    /// without starting new games, so 100% of recorded full turns get exact `outcome_code`
    /// without short-game truncation bias. Works cleanly with `--keep-tree` and `--pcr-prob`.
    pub drain_games: bool,
    /// Optional `MCAR` carryover file loaded into initial game slots before popping from `--pool`.
    pub carryover_in: Option<PathBuf>,
    /// Optional `MCAR` carryover file written atomically on success with all paused in-flight
    /// games (zero-drain cross-gen carryover; mutually exclusive with `--drain-games`).
    pub carryover_out: Option<PathBuf>,
    /// Optional `MVAR` output path for per-step variation harvesting (`None` = off).
    pub var_out: Option<PathBuf>,
    /// Base expected number of random variations harvested per turn (beyond the chosen move).
    pub var_per_turn: f32,
    /// Multiplier on expected random variations for early turns (`post_turn <= 10`, tapering
    /// linearly down to `1.0` over `10..=15`) so early opening tranches self-stabilize.
    pub var_early_mult: f32,
    /// Probability that a harvested random variation is drawn from Tier-1 root visits (`source=1`)
    /// vs Tier-2 root lattice sinks (`source=2`).
    pub var_t1_prob: f32,
    /// Softmax/power temperature for Tier-1 variation sampling (`noisy_pick` on root visits).
    pub var_t1_temp: f64,
    /// Softmax temperature for Tier-2 variation sampling (`softmax(sink_logp / var_t2_temp)`).
    pub var_t2_temp: f64,
    /// Dirichlet alpha mixed into T1 and T2 variation sampling.
    pub var_dir_alpha: f64,
    /// Dirichlet noise fraction mixed into T1 and T2 variation sampling.
    pub var_dir_frac: f64,
    /// Omit the chosen move (`source=0`) from harvested variations when `true`.
    pub var_no_chosen: bool,
    /// Half the games start with the turn counter at 1 (user 2026-11-14): with the cap fixed at `MAX_TURNS`, the
    /// parity of the turns left otherwise tells the net which seat it is (first or second mover).
    pub random_start_parity: bool,
    /// Visits that end by adding a root child (its first value) do not count toward the tier-1 budget (user
    /// 2026-11-14): with a fixed root widening (root `pw_alpha` 0, `pw_c` K; `pw_*_deep` below) the root finds K
    /// turns, then spends the whole budget choosing among them.
    pub free_root_widen: bool,
    /// Deep policy games in the same process (user 2026-11-15: their GPU calls batch with the value games'):
    /// `deep_workers` extra workers x `deep_games` games each search `deep_n1` visits per turn with tier-1 backup
    /// `deep_backup_p` and keep the played turn's subtree (keep_tree), writing under `out/deep/` (policy: deep/t1e).
    pub deep_workers: usize,
    pub deep_games: usize,
    pub deep_n1: u32,
    pub deep_backup_p: f64,
    /// (2026-11-17, user: distil deep trees into tier 2 too) The deep games' [`GenConfig::t2_backfill`]: records in
    /// out/deep/t2b/ whose node `n` is the node's share of the root's tier-1 visits (the prior from the root, for a
    /// root-mass head) rather than a count; kids keep their visits below (the child-prior target).
    pub deep_t2_backfill: u32,
    /// This config is the deep policy games' (set on the derived config only): tier-1 requests are never held.
    pub deep_game: bool,
    /// If positive, opening commitments are drawn with weight
    /// exp(-|v - 0.5| / this), v the net's value right after the commitment
    /// (the kid's), so the position stays even, instead of by rank.
    pub even_open_tau: f64,
    /// If positive (with `even_open_tau`), an opening whose last turn ends
    /// further than this from even (the last commitment's value) is dropped
    /// and the game restarted.
    pub even_open_tol: f64,
    /// Self-play seconds (0 = no limit).
    pub secs: f64,
    /// Stop after this many tier-2 records (0 = no limit).
    pub target_t2: u64,
    /// Stop self-play after this many tier-1 records (0 = no limit).
    pub target_t1: u64,
    pub seed: u64,
    pub chunk_records: usize,
    /// Also record every non-root tier-1 node with at least this many
    /// visits as a tier-1 value target (0 = the root only).
    pub t1_min_visits: u32,
    /// Tier-2 records back-filled from each searched turn's tier-1 search
    /// (at most this many a turn, in t2b/; 0 = none): the root lattice's
    /// expanded nodes with found turns below, the node's target the best
    /// found turn's tier-1 value, each kid's the best below it (-1 if
    /// none) and its visits the tier-1 visits below it (the prior target).
    pub t2_backfill: u32,
    /// Stepwise self-play's harvest ([`GenConfig::stepwise`] with step
    /// searches; 0 = off): whenever the base moves from a lattice node to a
    /// child, every expanded tier-2 node that leaves it (below the old base,
    /// not below the new one) with at least this many tier-1 visits below it
    /// becomes a record in t2h/: its value the best (max-backup) value of
    /// the turns below it, each kid's target the child node's own net value
    /// (-1 if the child was never expanded), each kid's visits the tier-1
    /// visits below it. The lattices of tier-1 subtrees that leave the
    /// search (dropped turns, and at the end of a turn everything below the
    /// played one) are harvested the same way, wholly.
    pub harvest_min: u32,
    /// A harvested record's value is the max over the turns below it with at
    /// least this many tier-1 visits (all turns if none has; 1 = plain max):
    /// thinly visited turns are single noisy net values, and their max is
    /// biased up (+0.12 at 400 visits on the max-backup deep trees, ~0 with 16).
    pub harvest_turn_min: u32,
    /// Tier-1 record targets (the root's and interior turns'): the max over
    /// children with at least this many visits ([`Tier1::max_value_min`];
    /// 0 = the search's own value, e.g. a plain max under --backup-p inf).
    pub t1_turn_min: u32,
    /// Harvested records keep kid targets (the children's own net values;
    /// -1 otherwise: they train node values only).
    pub harvest_kids: bool,
    /// Harvested records keep their kids' visits (the tier-1 visits below
    /// each kid) as prior targets whatever the kid-target mode (2026-10-26:
    /// with `harvest_kid_turns` they were 0, so in the exclusive large-tree
    /// chain only 0.35% of tier-2 records trained the prior -- about 2 per
    /// batch -- and one round broke the tier-2 net: 0.117 vs its start).
    pub harvest_prior: bool,
    /// Harvested tier-2 records built as tier 2's own (2026-10-27, user:
    /// show large trees do at least as well with the same targets first):
    /// `harvest_min` counts widenings (turns found) below a lattice node
    /// instead of tier-1 visits; the node's value is the max of those turns'
    /// initial tier-1 values (not their searched values); each kid's prior
    /// target counts one per turn below it and its value target is the max
    /// initial value below it. No implicit records are implied.
    pub harvest_t2like: bool,
    /// With `harvest_t2like`: count tier-2 descents instead of turns -- a
    /// node qualifies with `harvest_min` sink returns below it and each kid's
    /// prior target is the sink returns through it (2026-10-27: counting
    /// distinct turns left spawn-stage nodes with a median of 1 turn below,
    /// so t2like records were 88% fates and 0.5% spawns).
    pub harvest_t2desc: bool,
    /// With `harvest_t2like`: also harvest every exhausted node (all
    /// completions below it known: expanded, every live kid a sink or
    /// exhausted) with turns below, whatever its count (2026-10-27, user: a
    /// widening that exhausts all children should always count).
    pub harvest_exhausted: bool,
    /// Harvested kid targets (0 = off): every node target also trains the
    /// matching kid output of each of the node's parents (the user's design,
    /// 2026-10-25). Kid (v, c) of harvested node P gets P + (v, c)'s own
    /// harvest target whenever P + (v, c) would qualify as a harvested node
    /// itself (at least `harvest_min` visits below it, value as a node's) and
    /// at least this many of its turns have `harvest_turn_min` visits (1 = the
    /// node rule exactly). Every parent of a qualifying node qualifies (its
    /// turns are a superset), so each trained node trains all its parents'
    /// kid outputs. Kid visits stay 0 (no prior targets from abandoned
    /// branches). Overrides `harvest_kids`.
    pub harvest_kid_turns: u32,
    /// With `harvest_kid_turns`: also the IMPLICIT parents of every
    /// harvested node X -- X minus any one commitment, whether or not the
    /// lattice ever created or expanded that node (it is reached and
    /// prepared for the purpose) -- get X's target on their kid towards X,
    /// in kid-only records (node value -1), unless the parent is an expanded
    /// node harvested in the same pass (its own record has the kid target).
    pub harvest_implicit: bool,
    /// Self-play keeps the played turn's tier-1 search for the next turn
    /// (`Tier1::reroot`; its visits count toward the next budget) instead of
    /// a fresh tree with only the lattice kept.
    pub keep_tree: bool,
    /// Stepwise large trees as the only data (2026-10-25, user: visits
    /// should not be wasted): every tier-1 node is a tier-1 record once,
    /// with its final statistics -- when it leaves the search (turns dropped
    /// at a base move, with their subtrees, at least `t1_min_visits` deep),
    /// or, for the turn's root, at the end of its turn with every child back
    /// (not from the first step's search, as plain stepwise records it).
    /// Energy groups likewise: the root's at the end of its turn, and
    /// leaving nodes with at least `energy_min_visits` (> 0).
    pub harvest_t1: bool,
    /// Tier-1 record targets under the consistent shrinkage (n0, kappa,
    /// est_min; `Tier1::shrink_value`) while the search keeps its own backup.
    /// Overrides `t1_turn_min` for those records.
    pub target_shrink: Option<(f64, f64, u32)>,
    /// Stepwise self-play with step searches (0 = off): before the base
    /// moves, every live kid of it gets at least this many tier-1 visits
    /// below it (the root focused on the kid, [`Tier1::focus`]), and the base
    /// becomes a t2k/ record whose kid targets are each kid's max-backup
    /// value after its first `kid_floor` visits (the same budget for every
    /// sibling, so their noise biases match and their ranking is fair; -1
    /// for kids that got fewer) and whose node value is the harvest's.
    pub kid_floor: u32,
    /// Also record each tier-2 record's node, and each of its kids, with at
    /// least this many sink returns below it as tier-1 value targets on
    /// their (partial turn) views, at the returns' mean: the targets a
    /// bridge evaluator needs (0 = none).
    pub view_min_visits: u32,
    /// Tier-2 records from the tier-1 search (see
    /// [`Lattice::tier1_records`]) instead of the walk.
    pub t2_from_t1: bool,
    /// Distillation (if positive): the tier-2 records are the expansions
    /// themselves, a `distill_frac` sample of them, with the evaluator's
    /// child and node values as value targets and a softmax of the child
    /// values within each cell at this temperature as prior targets. Run
    /// with a steps value net (the bridge) to distill it into tier 2; no
    /// other tier-2 records are written.
    pub distill_tau: f64,
    pub distill_frac: f64,
    /// Self-distillation (if positive): tier-2 records from
    /// [`Lattice::advance_sd`] at each node on the path to the chosen turn
    /// with this probability, instead of any other tier-2 records.
    pub sd_frac: f64,
    /// Records in the lattice view (`crate::lview`: original position plus
    /// decisions, per-kind output slots), and energy records (`t1e/`: each
    /// turn start, then its tier-1 children's complete declarations with
    /// their visits).
    pub lview: bool,
    /// Interior tier-1 turns with at least this many visits also write
    /// energy groups (0: the root's only).
    pub energy_min_visits: u32,
    /// Tier-2 records also carry the old (steps) view of root and node in a
    /// `.old` side file: targets from an old-view teacher net.
    pub teacher_view: bool,
    /// Groups of games per worker taking turns, so that the worker advances
    /// one group while another's net call is in flight (1 = no overlap).
    pub pipeline: usize,
    /// Openings played up front, in a phase of their own, before the search
    /// workers start: all at once across `open_workers` threads, so their
    /// net calls batch (an opening ply is one row; played inline, an opening
    /// held a game slot for ~20 sequential calls a turn). Searches start
    /// from this pool and play their openings inline only once it is empty.
    pub openings: usize,
    pub open_workers: usize,
    /// A saved opening pool: searches start from it (oldest first) and the
    /// rest is written back at the end, so openings are played in large,
    /// infrequent batches (and may be a few generations stale). With a pool,
    /// `openings` is ignored.
    pub pool: Option<PathBuf>,
    /// Refill mode: play openings until the pool holds this many, save it,
    /// and stop (no searches).
    pub refill_to: usize,
    /// The separate tier-2 phase (if positive): self-play writes no tier-2
    /// records; each searched turn hands the nodes on a path to its chosen
    /// turn, each with this probability, to a second phase run after the
    /// self-play one (`secs`), which records each node from a search of its
    /// own rooted there ([`Lattice::advance_rooted`]) for up to
    /// `rooted_secs` (nodes in random order: the ones left are dropped).
    pub rooted_frac: f64,
    /// Stepwise self-play (the user's design, 2026-10-09): a turn is played
    /// one lattice commitment at a time. After each full tier-1 + tier-2
    /// search (`n1` root visits, the subtree below the chosen commitment
    /// kept), the node is a tier-2 record (each kid's tier-1 marginal
    /// visits and value), one open variable (at random) is committed by
    /// sampling its kids' marginal visits at `step_temp` with
    /// Dirichlet(`step_dir_alpha`) noise at weight `step_dir_frac`, and the
    /// search is restricted to the turns below. Forced variables are
    /// committed without a search. Replaces the walks and the rooted phase.
    pub stepwise: bool,
    /// Anchored turn choice (the user's design, 2026-10-10): after the
    /// search, a turn is picked as usual (visits, temp1, Dirichlet) and
    /// one node of a random path to it in the searched lattice is the
    /// anchor. A rooted search runs there (its record a tier-2 target),
    /// and the played turn is drawn from the complete turns it reached
    /// (descents, temp1, Dirichlet). The path's other nodes go to the
    /// rooted phase with probability `rooted_frac`, as before.
    pub anchor: bool,
    /// Explorer logs: every finished game (each turn's position, search,
    /// picked, anchor and played turn) to `<out>/games/w<i>.jsonl`, and the
    /// rooted phase's records, one in `game_log_t2_every`, to
    /// `<out>/games/t2_w<i>.jsonl`.
    pub game_log: bool,
    pub game_log_t2_every: u32,
    /// Every game starts at the initial position (no openings, no pool).
    pub from_start: bool,
    /// Each worker starts its games spread over this many seconds.
    pub ramp_secs: f64,
    /// The random handicap's standard deviation (dollars).
    pub handicap_std: f64,
    /// A fixed handicap for every game (else the net's bid, or random).
    pub handicap: Option<i16>,
    /// Uniform inclusive handicap range `(min, max)` (dollars to Blue) for starting games,
    /// overriding `handicap` and `random_handicap` and suppressing turn-0 `open_money_jitter`.
    pub handicap_range: Option<(i16, i16)>,
    /// Each game's handicap drawn from N(HANDICAP_MEAN, handicap_std),
    /// rounded and clipped to BID_MIN..=BID_MAX (else the bid).
    pub random_handicap: bool,
    /// Fraction of new games (`0.0..=1.0`, `0.0` = off) that play `open_even_bid_turns`
    /// ordinal-sampled opening turns and then apply `lattice_even_bid` (`EVEN_BID_TARGET`).
    pub open_even_bid_frac: f64,
    /// Number of opening turns played before applying even-bid (default `2`).
    pub open_even_bid_turns: u32,
    /// Conditional fraction of even-bid games (`0.0..=1.0`, default `0.0`) that start at
    /// Turn 0 (`h = 0`, `open_turns = 0`, screen `baseline = 3`) instead of `open_even_bid_turns`.
    pub open_even_bid_zero_frac: f64,
    /// Fraction of even-bid openings (`0.0..=1.0`, `0.0` = off) that get `+-1` dollar cash
    /// jitter on top of the even bid for money-slope calibration.
    pub open_even_bid_jitter_frac: f64,
    /// Reject even-bid openings with `|bid - baseline| > even_bid_screen_max` (`0` = off).
    pub even_bid_screen_max: i16,
    /// Reject even-bid openings with `|v_x - target| > even_bid_screen_tol` (`0.0` = off).
    pub even_bid_screen_tol: f32,
    /// Maximum even-bid screening retries before picking the closest candidate (min `1`).
    pub even_bid_screen_tries: u32,
    /// Stepwise with a search at each commitment (above). Off (the default
    /// since 2026-10-10, user): one search a turn, then the turn is chosen
    /// by stepping down its lattice, each commitment sampled from the
    /// search's tier-1 marginals (the tier-2 prior where no searched turn
    /// lies below) with the same noise; no stepwise tier-2 records, and the
    /// rooted phase (`rooted_frac`) samples its nodes from that path.
    pub step_search: bool,
    /// Root visits for each search after a turn's first (visits kept from
    /// the previous search count; 0: `n1`).
    pub step_n1: u32,
    pub step_temp: f64,
    pub step_dir_alpha: f64,
    pub step_dir_frac: f64,
    /// Step searches: with this probability a base move takes a uniformly
    /// random live choice of its variable instead of the noisy pick, so the
    /// large trees also search (and harvest, and give kid targets for)
    /// choices the search ranks low.
    pub step_uniform_frac: f64,
    pub rooted: RootedParams,
    /// The tier-2 phase's seconds (0 = no limit).
    pub rooted_secs: f64,
    /// Per-search wall-time cap in seconds during the rooted T2 phase (`0.0` = no cap; default `20.0`).
    /// Cleanly abandons any pathological tail straggler instead of stalling the whole generation.
    pub rooted_search_max_secs: f64,
    /// If positive, the tier-2 phase searches this many nodes per tier-1
    /// record written by self-play, drawn at random from the queue (all of
    /// it if shorter), instead of the whole queue.
    pub rooted_per_t1: f64,
    /// Balance rooted T2 target selection across the 3 stages (`~33%` Fates, `~33%` Moves,
    /// `~33%` Spawns, redistributing any stage deficit cleanly across remaining stages).
    pub rooted_stage_balance: bool,
    /// Searches per worker at a time in that phase.
    pub rooted_tasks: usize,
    /// Variant tier-2 records (2026-10-27, user): each rooted search runs
    /// `rooted.n` descents (e.g. 1024) and writes, in t2/, the record of its
    /// first `rooted_keep` (today's search), in t2x/ that of the best
    /// `rooted_keep` by static value; with `rank_visits` > 0 a tier-1 search
    /// of that many visits then runs at the turn start over the distinct
    /// turns found (no further root widening) and writes, in t2y/, the
    /// record of the best `rooted_keep` descents at their searched values,
    /// and in t2r/ the record of all descents at their searched values with
    /// the found turns' searched values sorted descending (the rank targets,
    /// up to `RANKS`) in a `.rank` side file.
    pub rooted_keep: u32,
    pub rank_visits: u32,
    /// With `rank_visits`: also the ordered selections (t2v/ by visits then
    /// value; t2l<i>/ by the lower bound at each of these c, t2u<i>/ the same
    /// turns with the lower bound as their values).
    pub rank_orders: bool,
    pub rank_lcb_c: Vec<f64>,
    /// A tier-1 --cdf head (`cdf.bin`): also write the rooted records in
    /// t2c/ with k-th birth CDF targets ([`Lattice::kth_targets`]).
    pub kth_cdf: Option<PathBuf>,
    /// With `kth_cdf`: a kid's turns only from the descents started
    /// through it ([`Rooted::sink_kids`]).
    pub kth_own: bool,
    /// Probability (`0.0..=1.0`, default `0.0`) that a newly started game samples a random
    /// symmetric graveyard map via [`generate_random_map`] instead of the default static map.
    pub random_map_frac: f64,
    /// Conditional probability (`0.0..=1.0`, default `0.0`) that a randomly generated map
    /// includes water tiles (`with_water = true`). Requires `random_map_frac > 0.0` when nonzero.
    pub water_frac: f64,
    /// Probability (`0.0..=1.0`, default `0.0`) that a newly started game draws uniformly from
    /// the 10 standard 10×10 maps ([`STANDARD_MAPS`]) instead of random/default maps.
    pub std_map_frac: f64,
    /// Enable arbitrary 24-slot variable rosters (`--arb-roster`), sampling rosters via
    /// [`Self::roster_mix`], writing `MLRS`/`MSTA`/`MLA2`/`MLAE` chunks, and stamping `ARB24`.
    pub arb_roster: bool,
    /// Normalized `(RosterKind, weight)` mix sampled on each new game when [`Self::arb_roster`] is set.
    pub roster_mix: Vec<(RosterKind, f64)>,
    /// Normalized `(NecroMixRegime, weight)` mix sampled on each new game (empty => Basic Necros).
    pub necro_mix: Vec<(NecroMixRegime, f64)>,
    /// Enable board-reset advanced Necromancer selection (`--adv-necro-sel`, `s36/k73` models only).
    pub adv_necro_sel: bool,
    /// Probability (`0.0..=1.0`) of starting directly on a fresh post-reset `Stage::PickNecro` board
    /// (`--necro-pick-start-prob`, runs with `open_turns = 0`).
    pub necro_pick_start_prob: f64,
    /// Probability (`0.0..=1.0`) of sampling artificial `necros_used` subsets on non-Board-1 /
    /// advanced-Necromancer starts (`--necro-used-sample-prob`).
    pub necro_used_sample_prob: f64,
    /// Spell Era wave (`0` = off / legacy v1 `s36`, `1..=6` = Waves 1..=6 + v2 binary records; `6` = Full 46 `s50/k104/d20`).
    pub spells_wave: u8,
    /// Paired-CRN PIMC root determinization count `K` for Spell Era self-play & rooted T2 (`1` = legacy single-world).
    pub spells_det_k: usize,
    /// Opt-in rooted T2 determinization count override (`0` = inherit `spells_det_k`; `1` = single-world; `>= 2` = `K` paired-CRN worlds).
    pub rooted_det_k: usize,
    /// Wave 47: Harvest real multi-ply `Stage::CardSettlement` T2 policy targets from T1 root
    /// sibling children (default `true` when `spells_enabled`; replaces 1-ply opponent-POV rooted T2).
    pub t1_card_settle_t2: bool,
    /// Track A5 (Phase 1a): Write multi-ply T1 joint-stage (`EndDurations` + diagnostic
    /// `CardSettlement`) telemetry records to non-trained `t2j/` and log `done_n >= 2` vs
    /// `ply2_n >= 2` summary lines (default `false`; strictly 0 change to live `t2/` or search).
    pub t1_joint_telemetry: bool,
    /// Track A5 (Phase 1b): Switch live `t2/` `CardSettlement` harvest from legacy
    /// `mean=false` (`kbest`) + `done_n >= 2` to `mean=true` + `ply2_n >= 2` searched-world Q +
    /// Empirical-Bayes policy shrinkage (default `false`).
    pub t1_cs_ply2_eb: bool,
    /// Track A5: Empirical-Bayes shrinkage pseudocount `n0` for `--t1-cs-ply2-eb` /
    /// `--t1-joint-telemetry` (default `8.0`).
    pub t1_cs_eb_n0: f64,
    /// Wave 47: Enable zero-SAT `Stage::EndDurations` target-mutant (`emut`, default `false`).
    pub end_dur_mutant: bool,
}

impl GenConfig {
    #[inline]
    pub fn carryover_enabled(&self) -> bool {
        self.carryover_in.is_some() || self.carryover_out.is_some()
    }

    /// Effective paired-CRN PIMC determinization count `K` for rooted tier-2 searches.
    /// Returns `self.rooted_det_k` when nonzero, otherwise inherits `self.spells_det_k` (clamped `>= 1`).
    #[inline]
    pub fn effective_rooted_det_k(&self) -> usize {
        let raw = if self.rooted_det_k > 0 {
            self.rooted_det_k
        } else {
            self.spells_det_k
        };
        raw.max(1)
    }
}

/// The `keep` descents with the highest values (all if fewer), in order.
fn best_descents(sinks: &[(u32, f32)], keep: usize) -> Vec<(u32, f32)> {
    let mut v = sinks.to_vec();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.truncate(keep);
    v
}

/// The continuation probability q of a geometric on 0..n (P(k) ∝ q^k)
/// whose mean is `mean`, by bisection.
/// G geometric on 1, 2, ... with median `m` (P(G <= g) = 1 - (1 - p)^g, (1 - p)^m = 1/2), redrawn above `max`.
fn geometric_median(rng: &mut impl rand::Rng, m: f64, max: u32) -> u32 {
    let p = 1.0 - 0.5f64.powf(1.0 / m.max(1.0));
    loop {
        let mut g = 1u32;
        while g <= max && rng.gen::<f64>() >= p {
            g += 1;
        }
        if g <= max {
            return g;
        }
    }
}

fn truncated_geometric_q(mean: f64, n: u32) -> f64 {
    let m = |q: f64| {
        let (mut num, mut den, mut w) = (0.0, 0.0, 1.0);
        for k in 0..n {
            num += k as f64 * w;
            den += w;
            w *= q;
        }
        num / den
    };
    let (mut lo, mut hi) = (0.0, 1.0 - 1e-9);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if m(mid) < mean {
            lo = mid
        } else {
            hi = mid
        }
    }
    0.5 * (lo + hi)
}

const POOL_MAGIC: &[u8; 4] = b"MOPN";

/// The pool file: magic, record size, then each opening's real position
/// (`Game::encode_state`), oldest first. Read back with fresh salts.
pub fn load_pool(path: &Path) -> Result<Vec<StepState>> {
    use playground_core::Game;
    let b = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };
    anyhow::ensure!(
        b.len() >= 8 && &b[..4] == POOL_MAGIC,
        "{}: not an opening pool",
        path.display()
    );
    let rec = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    if b.len() == 8 {
        return Ok(Vec::new());
    }
    let salt = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    if rec == 0 {
        // Variable-length v8 pool (`MOPN` + `0u32` + `count: u32` + `[len: u32, raw_bytes]*`).
        if b.len() == 8 {
            return Ok(Vec::new());
        }
        ensure!(b.len() >= 12, "{}: truncated v8 pool header", path.display());
        let count = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        let mut pos = 12usize;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            ensure!(
                b.len().saturating_sub(pos) >= 4,
                "{}: truncated v8 pool entry {i}",
                path.display()
            );
            let len = u32::from_le_bytes(b[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            ensure!(
                b.len().saturating_sub(pos) >= len,
                "{}: truncated v8 pool payload {i}",
                path.display()
            );
            let real = Minions::decode_state(&b[pos..pos + len])?;
            pos += len;
            out.push(StepState::begin(
                &real,
                salt ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            ));
        }
        ensure!(pos == b.len(), "{}: trailing bytes in v8 pool", path.display());
        return Ok(out);
    }
    ensure!(
        (b.len() - 8) % rec == 0,
        "{}: truncated",
        path.display()
    );
    let mut out = Vec::with_capacity((b.len() - 8) / rec);
    for (i, r) in b[8..].chunks(rec).enumerate() {
        let real = Minions::decode_state(r)?;
        out.push(StepState::begin(
            &real,
            salt ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        ));
    }
    Ok(out)
}

/// Append `.tmp` to `path` (even if `path` already ends in `.tmp`) for atomic write-and-rename.
fn atomic_tmp_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(".tmp");
    PathBuf::from(s)
}

/// Write `pool` (oldest first), atomically.
///
/// If any state in `pool` has `spells_enabled`, writes variable-length v8 entries (`rec_len = 0`
/// sentinel + `count: u32` + `[len: u32, raw_bytes]*`). Otherwise, if any state needs v7
/// (`adv_necro_sel` / `necros_used` / `necro_pick_pending`), promotes ALL records to fixed-size
/// `encode_state_v7()`; else v6/v5 so `MOPN` stride is uniform.
pub fn save_pool(path: &Path, pool: &[StepState]) -> Result<()> {
    let has_spells = pool.iter().any(|s| s.real_base().spells_enabled);
    let mut b = POOL_MAGIC.to_vec();
    if has_spells {
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&(pool.len() as u32).to_le_bytes());
        for s in pool {
            let real = s.real_base();
            let raw = Minions::encode_state(&real);
            b.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            b.extend_from_slice(&raw);
        }
    } else {
        let promote_v7 = pool.iter().any(|s| s.real_base().needs_v7_encoding());
        let promote_v6 = !promote_v7 && pool.iter().any(|s| !s.real_base().has_basic_necros());
        let promote_v5 =
            !promote_v7 && !promote_v6 && pool.iter().any(|s| !s.real_base().is_canonical_classic());
        let recs: Vec<Vec<u8>> = pool
            .iter()
            .map(|s| {
                let real = s.real_base();
                if promote_v7 {
                    real.encode_state_v7()
                } else if promote_v6 {
                    real.encode_state_v6()
                } else if promote_v5 {
                    real.encode_state_v5()
                } else {
                    Minions::encode_state(&real)
                }
            })
            .collect();
        let rec_len = recs.first().map_or(0, Vec::len);
        b.extend_from_slice(&(rec_len as u32).to_le_bytes());
        for r in &recs {
            debug_assert_eq!(r.len(), rec_len);
            b.extend_from_slice(r);
        }
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = atomic_tmp_path(path);
    fs::write(&tmp, &b)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

pub const CARRYOVER_MAGIC: &[u8; 4] = b"MCAR";
pub const CARRYOVER_VERSION_V1: u32 = 1;
pub const CARRYOVER_VERSION: u32 = 2;
const CARRYOVER_HEADER_BYTES: usize = 24;
const CARRYOVER_FLAG_LVIEW: u8 = 1 << 0;
const CARRYOVER_FLAG_LVIEW_V2: u8 = 1 << 1;
const CARRYOVER_FLAG_T1_FINAL: u8 = 1 << 2;
const CARRYOVER_FLAG_ARB_ROSTER: u8 = 1 << 3;
const CARRYOVER_FLAG_SPELLS_V2: u8 = 1 << 4;

/// Feature and record-mode flags stored in the `MCAR` carryover header so
/// incompatible runs (e.g., V1 vs V2 features, `--t1-final`, or `arb24` mismatch) fail fast
/// or safely drop incompatible pending records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CarryoverMeta {
    pub lview: bool,
    pub lview_v2: bool,
    pub t1_final: bool,
    pub arb_roster: bool,
    pub spells_v2: bool,
}

impl CarryoverMeta {
    fn to_flags(self) -> u8 {
        u8::from(self.lview) * CARRYOVER_FLAG_LVIEW
            | u8::from(self.lview_v2) * CARRYOVER_FLAG_LVIEW_V2
            | u8::from(self.t1_final) * CARRYOVER_FLAG_T1_FINAL
            | u8::from(self.arb_roster) * CARRYOVER_FLAG_ARB_ROSTER
            | u8::from(self.spells_v2) * CARRYOVER_FLAG_SPELLS_V2
    }

    fn from_flags(flags: u8) -> Result<Self> {
        let known = CARRYOVER_FLAG_LVIEW
            | CARRYOVER_FLAG_LVIEW_V2
            | CARRYOVER_FLAG_T1_FINAL
            | CARRYOVER_FLAG_ARB_ROSTER
            | CARRYOVER_FLAG_SPELLS_V2;
        ensure!(
            flags & !known == 0,
            "carryover: unknown header flags 0x{flags:02x}"
        );
        Ok(Self {
            lview: flags & CARRYOVER_FLAG_LVIEW != 0,
            lview_v2: flags & CARRYOVER_FLAG_LVIEW_V2 != 0,
            t1_final: flags & CARRYOVER_FLAG_T1_FINAL != 0,
            arb_roster: flags & CARRYOVER_FLAG_ARB_ROSTER != 0,
            spells_v2: flags & CARRYOVER_FLAG_SPELLS_V2 != 0,
        })
    }

    #[inline]
    fn pending_rec_bytes(self) -> usize {
        if self.arb_roster && self.spells_v2 {
            MSTA_PENDING_BYTES_V2
        } else if self.arb_roster {
            MSTA_PENDING_BYTES
        } else {
            REC_BYTES
        }
    }
}

#[inline]
fn is_valid_carryover_v2_state_len(len: usize) -> bool {
    len == STATE_BYTES
        || len == STATE_BYTES_V5
        || len == STATE_BYTES_V6
        || len == STATE_BYTES_V7
        || len > STATE_BYTES_V7
}

/// One paused in-flight game serialized across generations (`MCAR` v1 / v2).
///
/// Carries the unrecorded start-of-turn position (`state` + `salt`) and all
/// outcome-dependent per-game buffers (`lv_pending`, `final_pending`, `glog_turns`).
/// Partial `Tier1` search trees are discarded on pause so the next generation
/// builds a fresh search tree on the newly trained net.
#[derive(Clone, Debug)]
pub struct CarriedGame {
    pub salt: u64,
    pub gens_carried: u16,
    /// Match turn at which the current board began (`0` for board 1; updated on multi-point
    /// board resets). Stored in the 2-byte reserved header slot of `MCAR` v1/v2 for full
    /// forward/backward compatibility with existing `carryover.bin` files.
    pub board_start_turn: u16,
    pub state: Vec<u8>,
    pub lv_pending: Vec<(Vec<u8>, u8)>,
    pub final_pending: Vec<(Vec<u8>, u32)>,
    pub glog_turns: Vec<Value>,
}

impl CarriedGame {
    #[inline]
    pub fn pending_records(&self) -> usize {
        self.lv_pending.len() + self.final_pending.len()
    }
}

/// Write paused in-flight games atomically in `MCAR` v1 (canonical classic fixed-size)
/// or `MCAR` v2 (variable-length v4/v5 states + `arb24` `MSTA`+`MLRS` pending buffers).
pub fn save_carryover(path: &Path, meta: CarryoverMeta, games: &[CarriedGame]) -> Result<()> {
    let need_v2 = meta.arb_roster
        || games.iter().any(|g| {
            g.state.len() != STATE_BYTES
                || g.final_pending.iter().any(|(st, _)| st.len() != STATE_BYTES)
        });
    let version = if need_v2 {
        CARRYOVER_VERSION
    } else {
        CARRYOVER_VERSION_V1
    };
    let rec_bytes = meta.pending_rec_bytes();
    let hdr_state_bytes: u32 = if need_v2 { 0 } else { STATE_BYTES as u32 };

    let mut seen_salts: HashSet<u64> = HashSet::with_capacity(games.len());
    let mut b = Vec::with_capacity(
        CARRYOVER_HEADER_BYTES + games.len() * (16 + STATE_BYTES_V5 + 12),
    );
    b.extend_from_slice(CARRYOVER_MAGIC);
    b.extend_from_slice(&version.to_le_bytes());
    b.extend_from_slice(&(NUM_CELLS as u16).to_le_bytes());
    b.push(meta.to_flags());
    b.push(0u8);
    b.extend_from_slice(&(rec_bytes as u32).to_le_bytes());
    b.extend_from_slice(&hdr_state_bytes.to_le_bytes());
    b.extend_from_slice(&(games.len() as u32).to_le_bytes());
    debug_assert_eq!(b.len(), CARRYOVER_HEADER_BYTES);

    for g in games {
        ensure!(
            seen_salts.insert(g.salt),
            "carryover: duplicate game salt {} while saving",
            g.salt
        );
        if need_v2 {
            ensure!(
                is_valid_carryover_v2_state_len(g.state.len()),
                "carryover v2: invalid state length {}",
                g.state.len()
            );
        } else {
            ensure!(
                g.state.len() == STATE_BYTES,
                "carryover: state length {} != expected {}",
                g.state.len(),
                STATE_BYTES
            );
        }
        b.extend_from_slice(&g.salt.to_le_bytes());
        b.extend_from_slice(&g.gens_carried.to_le_bytes());
        b.extend_from_slice(&g.board_start_turn.to_le_bytes());
        if need_v2 {
            b.extend_from_slice(&(g.state.len() as u32).to_le_bytes());
        }
        b.extend_from_slice(&g.state);
        b.extend_from_slice(&(g.lv_pending.len() as u32).to_le_bytes());
        for (rec, mover) in &g.lv_pending {
            ensure!(
                *mover <= 1,
                "carryover: invalid mover {} for salt {}",
                mover,
                g.salt
            );
            ensure!(
                rec.len() == rec_bytes,
                "carryover: lv_pending record length {} != expected {}",
                rec.len(),
                rec_bytes
            );
            b.push(*mover);
            b.extend_from_slice(rec);
        }
        b.extend_from_slice(&(g.final_pending.len() as u32).to_le_bytes());
        for (st, visits) in &g.final_pending {
            if need_v2 {
                ensure!(
                    is_valid_carryover_v2_state_len(st.len()),
                    "carryover v2: invalid final_pending state length {}",
                    st.len()
                );
            } else {
                ensure!(
                    st.len() == STATE_BYTES,
                    "carryover: final_pending state length {} != expected {}",
                    st.len(),
                    STATE_BYTES
                );
            }
            b.extend_from_slice(&visits.to_le_bytes());
            if need_v2 {
                b.extend_from_slice(&(st.len() as u32).to_le_bytes());
            }
            b.extend_from_slice(st);
        }
        let glog_bytes = if g.glog_turns.is_empty() {
            Vec::new()
        } else {
            to_vec(&g.glog_turns)?
        };
        b.extend_from_slice(&(glog_bytes.len() as u32).to_le_bytes());
        b.extend_from_slice(&glog_bytes);
    }

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = atomic_tmp_path(path);
    fs::write(&tmp, &b)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Result of loading an `MCAR` carryover file.
#[derive(Clone, Debug)]
pub struct CarryoverLoad {
    pub games: Vec<CarriedGame>,
    /// Header mode of the loaded file (`None` when the file did not exist).
    pub file_meta: Option<CarryoverMeta>,
    /// Pending records dropped because the file's `(lview, lview_v2, t1_final)` differed
    /// from the current run (game board positions are still resumed cleanly).
    pub dropped_pending_records: u64,
}

fn decode_hex_bytes(hex: &str) -> Option<Vec<u8>> {
    if hex.len() % 2 != 0 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

fn upgrade_glog_hex_field(entry: &mut Value, key: &str) -> Result<()> {
    let Some(obj) = entry.as_object_mut() else {
        return Ok(());
    };
    let Some(hex) = obj.get(key).and_then(Value::as_str) else {
        return Ok(());
    };
    if hex.len() == STATE_BYTES * 2 {
        return Ok(());
    }
    if hex.len() != LEGACY_STATE_BYTES * 2
        && hex.len() != STATE_BYTES_V2 * 2
        && hex.len() != STATE_BYTES_V3 * 2
    {
        return Ok(());
    }
    let Some(raw) = decode_hex_bytes(hex) else {
        bail!("carryover glog field `{key}` has invalid hex");
    };
    let state = Minions::decode_state(&raw)?;
    obj.insert(key.to_string(), Value::String(board_hex(&state)));
    Ok(())
}

/// Load paused in-flight games from an `MCAR` v1 carryover file (returns empty if missing).
///
/// Structural mismatches (bad magic/version, wrong board cell count or record/state sizes,
/// truncation, trailing bytes, duplicate salts, terminal states) return `Err`.
/// Legacy `LEGACY_STATE_BYTES` carryover files are accepted and transparently upgraded to
/// `STATE_BYTES` across `state`, `final_pending`, and `glog_turns`.
/// Feature/mode changes (`lview`, `lview_v2`, `t1_final`) preserve the paused board positions
/// while dropping incompatible pre-encoded pending record buffers (counted in
/// [`CarryoverLoad::dropped_pending_records`]) so a net V1->V2 upgrade or mode switch never
/// aborts a training cycle.
pub fn load_carryover(path: &Path, expected: CarryoverMeta) -> Result<CarryoverLoad> {
    let b = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == ErrorKind::NotFound => {
            return Ok(CarryoverLoad {
                games: Vec::new(),
                file_meta: None,
                dropped_pending_records: 0,
            })
        }
        Err(e) => return Err(e.into()),
    };
    ensure!(
        b.len() >= CARRYOVER_HEADER_BYTES && &b[..4] == CARRYOVER_MAGIC,
        "{}: not an MCAR carryover file",
        path.display()
    );
    let version = u32::from_le_bytes(b[4..8].try_into().unwrap());
    ensure!(
        version == CARRYOVER_VERSION_V1 || version == CARRYOVER_VERSION,
        "{}: unsupported carryover version {version} (expected {CARRYOVER_VERSION_V1} or {CARRYOVER_VERSION})",
        path.display()
    );
    let is_v2 = version == CARRYOVER_VERSION;
    let num_cells = u16::from_le_bytes(b[8..10].try_into().unwrap());
    ensure!(
        usize::from(num_cells) == NUM_CELLS,
        "{}: carryover board has {num_cells} cells, binary expects {NUM_CELLS}",
        path.display()
    );
    let meta = CarryoverMeta::from_flags(b[10])?;
    let rec_bytes = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    ensure!(
        rec_bytes == REC_BYTES
            || rec_bytes == REC_BYTES_S16
            || rec_bytes == MSTA_PENDING_BYTES
            || rec_bytes == MSTA_PENDING_BYTES_V2
            || rec_bytes == MSTA_PENDING_BYTES_S22
            || rec_bytes == MSTA_PENDING_BYTES_S18,
        "{}: carryover rec_bytes {rec_bytes} != expected {REC_BYTES} / {MSTA_PENDING_BYTES} / {MSTA_PENDING_BYTES_V2}",
        path.display()
    );
    let want_rec_bytes = expected.pending_rec_bytes();
    let drop_lv = meta.lview != expected.lview
        || meta.lview_v2 != expected.lview_v2
        || meta.t1_final != expected.t1_final
        || meta.arb_roster != expected.arb_roster
        || meta.spells_v2 != expected.spells_v2
        || rec_bytes != want_rec_bytes;
    let drop_final = meta.t1_final != expected.t1_final;
    let state_bytes = u32::from_le_bytes(b[16..20].try_into().unwrap()) as usize;
    let var_state_len = is_v2 && state_bytes == 0;
    if !var_state_len {
        ensure!(
            state_bytes == STATE_BYTES
                || state_bytes == STATE_BYTES_V5
                || state_bytes == STATE_BYTES_V6
                || state_bytes == STATE_BYTES_V7
                || state_bytes == STATE_BYTES_V3
                || state_bytes == STATE_BYTES_V2
                || state_bytes == LEGACY_STATE_BYTES,
            "{}: carryover state_bytes {state_bytes} != expected {STATE_BYTES} / {STATE_BYTES_V5} / {STATE_BYTES_V6} / {STATE_BYTES_V7} (or v3 {STATE_BYTES_V3} / v2 {STATE_BYTES_V2} / legacy {LEGACY_STATE_BYTES})",
            path.display()
        );
    }
    let upgrade = !var_state_len
        && state_bytes != STATE_BYTES
        && state_bytes != STATE_BYTES_V5
        && state_bytes != STATE_BYTES_V6
        && state_bytes != STATE_BYTES_V7;
    let game_count = u32::from_le_bytes(b[20..24].try_into().unwrap()) as usize;

    let mut pos = CARRYOVER_HEADER_BYTES;
    let min_game_bytes = if var_state_len {
        12 + 4 + STATE_BYTES + 12
    } else {
        12 + state_bytes + 12
    };
    ensure!(
        game_count <= (b.len() - pos) / min_game_bytes,
        "{}: carryover game_count {game_count} exceeds file size {}",
        path.display(),
        b.len()
    );
    let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
        ensure!(
            b.len().saturating_sub(*pos) >= n,
            "{}: truncated carryover file at byte {}",
            path.display(),
            *pos
        );
        let s = &b[*pos..*pos + n];
        *pos += n;
        Ok(s)
    };

    let mut seen_salts: HashSet<u64> = HashSet::with_capacity(game_count);
    let mut games = Vec::with_capacity(game_count);
    let mut dropped_pending_records = 0u64;
    for gi in 0..game_count {
        let salt = u64::from_le_bytes(take(&mut pos, 8)?.try_into().unwrap());
        ensure!(
            seen_salts.insert(salt),
            "{}: duplicate game salt {salt} at entry {gi}",
            path.display()
        );
        let gens_carried = u16::from_le_bytes(take(&mut pos, 2)?.try_into().unwrap());
        let raw_board_start = u16::from_le_bytes(take(&mut pos, 2)?.try_into().unwrap());
        let st_len = if var_state_len {
            let l = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
            ensure!(
                is_valid_carryover_v2_state_len(l)
                    || l == STATE_BYTES_V3
                    || l == STATE_BYTES_V2
                    || l == LEGACY_STATE_BYTES,
                "{}: carryover v2 game {gi} invalid state_len {l}",
                path.display()
            );
            l
        } else {
            state_bytes
        };
        let raw_state = take(&mut pos, st_len)?;
        let real = Minions::decode_state(raw_state)?;
        let board_start_turn = if raw_board_start == 0 && real.scores != [0, 0] {
            // Legacy MCAR v1 files wrote `0u16` padding; conservatively anchor resumed
            // multi-point boards (`scores != [0, 0]`) at `real.turn` so decided early-stop
            // never triggers prematurely on a freshly reset board.
            real.turn
        } else {
            raw_board_start.min(real.turn)
        };
        let state = if upgrade || !is_valid_carryover_v2_state_len(st_len) {
            Minions::encode_state(&real)
        } else {
            raw_state.to_vec()
        };
        ensure!(
            real.winner == 0 && !real.at_turn_cap(),
            "{}: carried game {gi} (salt {salt}) is already terminal (winner={}, turn={}, cap={})",
            path.display(),
            real.winner,
            real.turn,
            real.turn_cap
        );
        let lv_count = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        ensure!(
            lv_count <= (b.len() - pos) / (1 + rec_bytes),
            "{}: carryover game {gi} lv_count {lv_count} exceeds remaining bytes",
            path.display()
        );
        let mut lv_pending = Vec::with_capacity(if drop_lv { 0 } else { lv_count });
        for ri in 0..lv_count {
            let mover = take(&mut pos, 1)?[0];
            ensure!(
                mover <= 1,
                "{}: invalid mover {mover} at game {gi} record {ri}",
                path.display()
            );
            let rec = take(&mut pos, rec_bytes)?;
            if !drop_lv {
                lv_pending.push((rec.to_vec(), mover));
            }
        }
        if drop_lv {
            dropped_pending_records += lv_count as u64;
        }
        let final_count = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        let min_final_entry = if var_state_len {
            4 + 4 + LEGACY_STATE_BYTES
        } else {
            4 + state_bytes
        };
        ensure!(
            final_count <= (b.len() - pos) / min_final_entry,
            "{}: carryover game {gi} final_count {final_count} exceeds remaining bytes",
            path.display()
        );
        let mut final_pending = Vec::with_capacity(if drop_final { 0 } else { final_count });
        for _ in 0..final_count {
            let visits = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap());
            let f_len = if var_state_len {
                let l = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
                ensure!(
                    is_valid_carryover_v2_state_len(l)
                        || l == STATE_BYTES_V3
                        || l == STATE_BYTES_V2
                        || l == LEGACY_STATE_BYTES,
                    "{}: carryover v2 game {gi} invalid final_pending state_len {l}",
                    path.display()
                );
                l
            } else {
                state_bytes
            };
            let st = take(&mut pos, f_len)?;
            let dec = Minions::decode_state(st)?;
            if !drop_final {
                let norm = if upgrade || !is_valid_carryover_v2_state_len(f_len) {
                    Minions::encode_state(&dec)
                } else {
                    st.to_vec()
                };
                final_pending.push((norm, visits));
            }
        }
        if drop_final {
            dropped_pending_records += final_count as u64;
        }
        let glog_len = u32::from_le_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
        let mut glog_turns = if glog_len == 0 {
            Vec::new()
        } else {
            let raw = take(&mut pos, glog_len)?;
            from_slice::<Vec<Value>>(raw)?
        };
        if upgrade {
            for entry in &mut glog_turns {
                upgrade_glog_hex_field(entry, "pos")?;
                upgrade_glog_hex_field(entry, "final")?;
            }
        }
        games.push(CarriedGame {
            salt,
            gens_carried,
            board_start_turn,
            state,
            lv_pending,
            final_pending,
            glog_turns,
        });
    }
    ensure!(
        pos == b.len(),
        "{}: trailing {} bytes after {game_count} carried games",
        path.display(),
        b.len() - pos
    );
    Ok(CarryoverLoad {
        games,
        file_meta: Some(meta),
        dropped_pending_records,
    })
}

pub const MVAR_MAGIC: &[u8; 4] = b"MVAR";
pub const VAR_SRC_CHOSEN: u8 = 0;
pub const VAR_SRC_T1: u8 = 1;
pub const VAR_SRC_T2: u8 = 2;

/// One harvested post-turn variation written to `MVAR` files.
/// `state` is `Minions::encode_state(&post_real)`, `turn` is `post_real.turn`,
/// `value` is the estimated win probability from `post_real`'s mover perspective,
/// and `source` is `0 = chosen, 1 = t1_var, 2 = t2_var`.
#[derive(Clone, Debug)]
pub struct VarRec {
    pub state: Vec<u8>,
    pub turn: u16,
    pub value: f32,
    pub source: u8,
}

/// Write `MVAR` variation records atomically:
/// `[b"MVAR": 4B][state_len: u32 LE]`, then `[state: state_len][turn: u16 LE][value: f32 LE][source: u8][pad: u8]`.
///
/// If a batch mixes canonical v4 (`STATE_BYTES`), v5 (`STATE_BYTES_V5`), and v6 (`STATE_BYTES_V6`)
/// records (e.g. under `--arb-roster --roster-mix --necro-mix`), promotes ALL records in the file to
/// the widest fixed-size format (`STATE_BYTES_V6` or `STATE_BYTES_V5`) so the uniform stride invariant always holds.
pub fn save_mvar(path: &Path, recs: &[VarRec]) -> Result<()> {
    let any_v7 = recs.iter().any(|r| r.state.len() == STATE_BYTES_V7);
    let any_v6 = !any_v7 && recs.iter().any(|r| r.state.len() == STATE_BYTES_V6);
    let any_v5 = !any_v7 && !any_v6 && recs.iter().any(|r| r.state.len() == STATE_BYTES_V5);
    let state_len = if any_v7 {
        STATE_BYTES_V7
    } else if any_v6 {
        STATE_BYTES_V6
    } else if any_v5 {
        STATE_BYTES_V5
    } else {
        recs.first().map_or(0, |r| r.state.len())
    };
    let mut b = Vec::with_capacity(8 + recs.len() * (state_len + 8));
    b.extend_from_slice(MVAR_MAGIC);
    b.extend_from_slice(&(state_len as u32).to_le_bytes());
    for r in recs {
        if r.state.len() == state_len {
            b.extend_from_slice(&r.state);
        } else if any_v7 {
            let dec = Minions::decode_state(&r.state)?;
            let v7 = dec.encode_state_v7();
            debug_assert_eq!(v7.len(), STATE_BYTES_V7);
            b.extend_from_slice(&v7);
        } else if any_v6 {
            let dec = Minions::decode_state(&r.state)?;
            let v6 = dec.encode_state_v6();
            debug_assert_eq!(v6.len(), STATE_BYTES_V6);
            b.extend_from_slice(&v6);
        } else if any_v5 {
            let dec = Minions::decode_state(&r.state)?;
            let v5 = dec.encode_state_v5();
            debug_assert_eq!(v5.len(), STATE_BYTES_V5);
            b.extend_from_slice(&v5);
        } else {
            bail!(
                "MVAR state length mismatch: {} vs {}",
                r.state.len(),
                state_len
            );
        }
        b.extend_from_slice(&r.turn.to_le_bytes());
        b.extend_from_slice(&r.value.to_le_bytes());
        b.push(r.source);
        b.push(0u8);
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = atomic_tmp_path(path);
    fs::write(&tmp, &b)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Read an `MVAR` variation file produced by `lattice-gen --var-out`.
pub fn load_mvar(path: &Path) -> Result<Vec<VarRec>> {
    let b = fs::read(path)?;
    ensure!(
        b.len() >= 8 && &b[..4] == MVAR_MAGIC,
        "{}: not an MVAR file",
        path.display()
    );
    let state_len = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    if b.len() == 8 {
        return Ok(Vec::new());
    }
    let rec_len = state_len + 8;
    ensure!(
        state_len > 0 && (b.len() - 8) % rec_len == 0,
        "{}: truncated MVAR file",
        path.display()
    );
    let mut out = Vec::with_capacity((b.len() - 8) / rec_len);
    for chunk in b[8..].chunks_exact(rec_len) {
        let state = chunk[..state_len].to_vec();
        let turn = u16::from_le_bytes(chunk[state_len..state_len + 2].try_into().unwrap());
        let value = f32::from_le_bytes(chunk[state_len + 2..state_len + 6].try_into().unwrap());
        let source = chunk[state_len + 6];
        out.push(VarRec {
            state,
            turn,
            value,
            source,
        });
    }
    Ok(out)
}

/// Smooth early-turn variation multiplier: full `early_mult` for `post_turn <= 10`,
/// linear taper down to `1.0` over `10..=15` (preventing a supply cliff at `d = 10 -> 11`),
/// and `1.0` for `post_turn >= 15`.
#[inline]
pub fn var_early_mult_at(post_turn: u16, early_mult: f32) -> f32 {
    if post_turn <= 10 {
        early_mult
    } else if post_turn < 15 {
        let frac = f32::from(15 - post_turn) / 5.0;
        1.0 + (early_mult - 1.0) * frac
    } else {
        1.0
    }
}

/// Configuration for building the next generation's `MOPN` opening pool from `MVAR` variations.
#[derive(Clone, Debug)]
pub struct VarPoolConfig {
    pub inputs: Vec<PathBuf>,
    pub out: PathBuf,
    pub count: usize,
    pub seed: u64,
    pub start_frac: f64,
    pub peak_turn: u16,
    pub exp_base: f64,
    pub even_tau: f64,
    pub even_tol: f64,
    pub handicap_mean: f64,
    pub handicap_std: f64,
    pub random_handicap: bool,
    pub random_map_frac: f64,
    pub water_frac: f64,
    pub turn_cap: u16,
}

/// Summary statistics returned and printed by [`build_var_pool`].
#[derive(Clone, Debug)]
pub struct VarPoolSummary {
    pub total: usize,
    pub start_count: usize,
    pub raw_inputs: usize,
    pub dedup_supply: Vec<usize>,
    pub quotas: Vec<usize>,
    pub taken: Vec<usize>,
    pub source_counts: [usize; 3],
    pub mean_abs_evenness: f64,
    pub low_supply_depths: Vec<usize>,
}

/// Target opening counts per depth `0..max_t`:
/// `start_frac` at `t = 0`, `exp_base^t` for `1 <= t <= peak_turn`,
/// and linear decay `exp_base^peak_turn * (max_t - t) / (max_t - peak_turn)`
/// for `peak_turn < t < max_t`, rounded with largest-remainder to sum to `count`.
pub fn var_pool_quotas_cap(
    count: usize,
    start_frac: f64,
    peak_turn: u16,
    exp_base: f64,
    turn_cap: u16,
) -> Vec<usize> {
    let max_t = usize::from(if turn_cap == 0 { MAX_TURNS } else { turn_cap });
    let mut quotas = vec![0usize; max_t];
    if count == 0 || max_t == 0 {
        return quotas;
    }
    let start_q = ((count as f64) * start_frac.clamp(0.0, 1.0))
        .round()
        .clamp(0.0, count as f64) as usize;
    quotas[0] = start_q;
    let rem = count - start_q;
    if rem == 0 || max_t <= 1 {
        return quotas;
    }
    let peak = usize::from(peak_turn).clamp(1, max_t - 1);
    let peak_w = exp_base.powi(peak as i32);
    let mut weights = vec![0.0f64; max_t];
    let mut w_sum = 0.0f64;
    for t in 1..max_t {
        let w = if t <= peak {
            exp_base.powi(t as i32)
        } else {
            peak_w * ((max_t - t) as f64) / ((max_t - peak) as f64)
        };
        weights[t] = w.max(0.0);
        w_sum += weights[t];
    }
    if w_sum <= 0.0 {
        quotas[0] = count;
        return quotas;
    }
    let mut fracs: Vec<(usize, f64)> = Vec::with_capacity(max_t - 1);
    let mut used = 0usize;
    for t in 1..max_t {
        let exact = (rem as f64) * weights[t] / w_sum;
        let fl = exact.floor() as usize;
        quotas[t] = fl;
        used += fl;
        fracs.push((t, exact - fl as f64));
    }
    fracs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for &(t, _) in fracs.iter().take(rem - used) {
        quotas[t] += 1;
    }
    quotas
}

/// Target opening counts per depth `0..MAX_TURNS` (see [`var_pool_quotas_cap`]).
pub fn var_pool_quotas(count: usize, start_frac: f64, peak_turn: u16, exp_base: f64) -> Vec<usize> {
    var_pool_quotas_cap(count, start_frac, peak_turn, exp_base, MAX_TURNS)
}

/// Build an `MOPN` opening pool from one or more `MVAR` variation files using depth stratification,
/// per-tranche state deduplication, evenness weighting without replacement, smooth neighbor
/// shortfall redistribution, and fresh turn-0 starting positions.
pub fn build_var_pool(cfg: &VarPoolConfig) -> Result<VarPoolSummary> {
    ensure!(!cfg.inputs.is_empty(), "var-pool: need at least one --in file");
    ensure!(
        cfg.start_frac.is_finite() && (0.0..=1.0).contains(&cfg.start_frac),
        "var-pool: --start-frac must be in [0, 1]"
    );
    ensure!(
        cfg.exp_base.is_finite() && cfg.exp_base > 0.0,
        "var-pool: --exp-base must be > 0"
    );
    ensure!(
        cfg.handicap_mean.is_finite() && cfg.handicap_std.is_finite() && cfg.handicap_std >= 0.0,
        "var-pool: invalid handicap parameters"
    );
    ensure!(
        cfg.random_map_frac.is_finite() && (0.0..=1.0).contains(&cfg.random_map_frac),
        "var-pool: --random-map-frac must be in [0, 1]"
    );
    ensure!(
        cfg.water_frac.is_finite() && (0.0..=1.0).contains(&cfg.water_frac),
        "var-pool: --water-frac must be in [0, 1]"
    );
    ensure!(
        cfg.water_frac == 0.0 || cfg.random_map_frac > 0.0,
        "var-pool: --water-frac > 0 requires --random-map-frac > 0"
    );

    let cap_t = if cfg.turn_cap == 0 { MAX_TURNS } else { cfg.turn_cap };
    let max_t = usize::from(cap_t);
    let mut raw_inputs = 0usize;
    // Per depth tranche: dedup exact canonical v3 encoded state -> (value_sum, count, min_source).
    let mut per_depth_map: Vec<HashMap<Vec<u8>, (f64, u32, u8)>> =
        (0..max_t).map(|_| HashMap::new()).collect();

    for path in &cfg.inputs {
        let recs = load_mvar(path)?;
        raw_inputs += recs.len();
        for r in recs {
            ensure!(
                r.state.len() == STATE_BYTES
                    || r.state.len() == STATE_BYTES_V5
                    || r.state.len() == STATE_BYTES_V6
                    || r.state.len() == STATE_BYTES_V7
                    || r.state.len() == STATE_BYTES_V3
                    || r.state.len() == STATE_BYTES_V2
                    || r.state.len() == LEGACY_STATE_BYTES,
                "{}: MVAR state_len {} != expected {} / {} / {} / {} (or v3 {} / v2 {} / legacy {})",
                path.display(),
                r.state.len(),
                STATE_BYTES,
                STATE_BYTES_V5,
                STATE_BYTES_V6,
                STATE_BYTES_V7,
                STATE_BYTES_V3,
                STATE_BYTES_V2,
                LEGACY_STATE_BYTES
            );
            let t = usize::from(r.turn);
            if t == 0 || t >= max_t || !r.value.is_finite() {
                continue;
            }
            let state = if r.state.len() != STATE_BYTES
                && r.state.len() != STATE_BYTES_V5
                && r.state.len() != STATE_BYTES_V6
                && r.state.len() != STATE_BYTES_V7
            {
                Minions::encode_state(&Minions::decode_state(&r.state)?)
            } else {
                r.state
            };
            let entry = per_depth_map[t]
                .entry(state)
                .or_insert((0.0, 0, r.source));
            entry.0 += f64::from(r.value);
            entry.1 += 1;
            entry.2 = entry.2.min(r.source);
        }
    }

    // Materialize deterministic sorted buckets per depth, applying optional `even_tol` filter.
    let mut buckets: Vec<Vec<(Vec<u8>, f64, u8)>> = (0..max_t).map(|_| Vec::new()).collect();
    for t in 1..max_t {
        let mut items: Vec<(Vec<u8>, f64, u8)> = per_depth_map[t]
            .drain()
            .filter_map(|(st, (vsum, cnt, src))| {
                let v = (vsum / f64::from(cnt)).clamp(0.0, 1.0);
                if cfg.even_tol > 0.0 && (v - 0.5).abs() > cfg.even_tol {
                    None
                } else {
                    Some((st, v, src))
                }
            })
            .collect();
        items.sort_by(|a, b| a.0.cmp(&b.0));
        buckets[t] = items;
    }

    let dedup_supply: Vec<usize> = buckets.iter().map(Vec::len).collect();
    let quotas = var_pool_quotas_cap(
        cfg.count,
        cfg.start_frac,
        cfg.peak_turn,
        cfg.exp_base,
        cfg.turn_cap,
    );

    let mut low_supply_depths = Vec::new();
    for t in 1..max_t {
        if quotas[t] > 0 && (dedup_supply[t] as f64) < 1.5 * (quotas[t] as f64) {
            low_supply_depths.push(t);
        }
    }

    // Allocate initial takes and smoothly redistribute any tranche shortfalls to nearest neighbors.
    // For early tranches (`t <= peak`), strictly prefer earlier depths (`t - dist`) before spilling
    // rightward (`t + dist`) so early shortfalls do not drift rightward across generations.
    let peak = usize::from(cfg.peak_turn).clamp(1, max_t.saturating_sub(1));
    let mut taken = vec![0usize; max_t];
    taken[0] = quotas[0];
    let mut shortfalls = Vec::new();
    for t in 1..max_t {
        taken[t] = quotas[t].min(dedup_supply[t]);
        if taken[t] < quotas[t] {
            shortfalls.push((t, quotas[t] - taken[t]));
        }
    }
    let mut global_leftover = 0usize;
    for (t, mut need) in shortfalls {
        for dist in 1..max_t {
            if need == 0 {
                break;
            }
            let lo = (t >= 1 + dist).then(|| t - dist);
            let hi = (t + dist < max_t).then(|| t + dist);
            if t <= peak {
                // Early tranche: backfill leftward (`t - dist`) first, then rightward (`t + dist`).
                for nb in [lo, hi].into_iter().flatten() {
                    if need == 0 {
                        break;
                    }
                    let spare = dedup_supply[nb] - taken[nb];
                    if spare > 0 {
                        let give = need.min(spare);
                        taken[nb] += give;
                        need -= give;
                    }
                }
                continue;
            }
            let mut cands = Vec::with_capacity(2);
            if let Some(nb) = lo {
                if dedup_supply[nb] > taken[nb] {
                    cands.push(nb);
                }
            }
            if let Some(nb) = hi {
                if dedup_supply[nb] > taken[nb] {
                    cands.push(nb);
                }
            }
            if cands.is_empty() {
                continue;
            }
            if cands.len() == 1 {
                let nb = cands[0];
                let give = need.min(dedup_supply[nb] - taken[nb]);
                taken[nb] += give;
                need -= give;
            } else {
                // Split smoothly across both equidistant neighbors by target quota weight,
                // then fill any remainder from whichever side still has spare supply.
                let (a, b) = (cands[0], cands[1]);
                let wa = quotas[a].max(1) as f64;
                let wb = quotas[b].max(1) as f64;
                let want_a = ((need as f64) * wa / (wa + wb)).round() as usize;
                let give_a = want_a.min(dedup_supply[a] - taken[a]);
                taken[a] += give_a;
                need -= give_a;
                let give_b = need.min(dedup_supply[b] - taken[b]);
                taken[b] += give_b;
                need -= give_b;
                if need > 0 {
                    let extra_a = need.min(dedup_supply[a] - taken[a]);
                    taken[a] += extra_a;
                    need -= extra_a;
                }
            }
        }
        global_leftover += need;
    }
    // If total unique variations across all depths fell short of `count - quotas[0]`,
    // pad with fresh turn-0 starting positions so the pool always hits exact `cfg.count`.
    taken[0] += global_leftover;

    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let mut pool: Vec<StepState> = Vec::with_capacity(cfg.count);
    let mut source_counts = [0usize; 3];
    let mut abs_even_sum = 0.0f64;
    let mut var_selected = 0usize;

    // 1. Fresh turn-0 starting positions.
    let normal = (cfg.random_handicap && cfg.handicap_std > 0.0)
        .then(|| Normal::new(cfg.handicap_mean, cfg.handicap_std).expect("valid normal params"));
    for _ in 0..taken[0] {
        let h = match normal {
            Some(dist) => (dist.sample(&mut rng).round() as i16).clamp(BID_MIN, BID_MAX),
            None => (cfg.handicap_mean.round() as i16).clamp(BID_MIN, BID_MAX),
        };
        let ms = if cfg.random_map_frac > 0.0 && rng.gen::<f64>() < cfg.random_map_frac {
            let with_water =
                cfg.water_frac > 0.0 && (cfg.water_frac >= 1.0 || rng.gen::<f64>() < cfg.water_frac);
            let (gy, water) = generate_random_map(&mut rng, with_water);
            MinionsState::with_map_and_bid(h, gy, water)
        } else {
            MinionsState::with_bid(h)
        }
        .with_turn_cap(cfg.turn_cap);
        let salt: u64 = rng.gen();
        pool.push(StepState::begin(&ms, salt));
    }

    // 2. Weighted sampling without replacement (Efraimidis-Spirakis in log space) per depth tranche.
    for t in 1..max_t {
        let k = taken[t];
        if k == 0 {
            continue;
        }
        let items = &buckets[t];
        let mut keyed: Vec<(f64, usize)> = Vec::with_capacity(items.len());
        for (i, &(_, v, _)) in items.iter().enumerate() {
            let wt = if cfg.even_tau > 0.0 {
                (-(v - 0.5).abs() / cfg.even_tau).exp().max(1e-30)
            } else {
                1.0
            };
            let u = (1.0 - rng.gen::<f64>()).clamp(1e-15, 1.0);
            keyed.push((u.ln() / wt, i));
        }
        keyed.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, idx) in keyed.iter().take(k) {
            let (ref st_bytes, v, src) = items[idx];
            let real = Minions::decode_state(st_bytes)?;
            let salt: u64 = rng.gen();
            pool.push(StepState::begin(&real, salt));
            if usize::from(src) < source_counts.len() {
                source_counts[usize::from(src)] += 1;
            }
            abs_even_sum += (v - 0.5).abs();
            var_selected += 1;
        }
    }

    pool.shuffle(&mut rng);
    save_pool(&cfg.out, &pool)?;

    let mean_abs_evenness = if var_selected > 0 {
        abs_even_sum / (var_selected as f64)
    } else {
        0.0
    };
    let summary = VarPoolSummary {
        total: pool.len(),
        start_count: taken[0],
        raw_inputs,
        dedup_supply,
        quotas,
        taken,
        source_counts,
        mean_abs_evenness,
        low_supply_depths,
    };

    let dedup_total: usize = summary.dedup_supply.iter().sum();
    eprintln!(
        "var-pool: wrote {} openings ({} start t=0 [{:.1}%], {} vars from {} raw / {} unique) -> {}",
        summary.total,
        summary.start_count,
        100.0 * summary.start_count as f64 / summary.total.max(1) as f64,
        var_selected,
        summary.raw_inputs,
        dedup_total,
        cfg.out.display(),
    );
    eprintln!(
        "  sources: chosen={} t1={} t2={} | mean |v-0.5|={:.4}",
        summary.source_counts[0],
        summary.source_counts[1],
        summary.source_counts[2],
        summary.mean_abs_evenness,
    );
    let mut hist = String::new();
    for t in 0..max_t {
        if summary.quotas[t] > 0 || summary.taken[t] > 0 || summary.dedup_supply[t] > 0 {
            if !hist.is_empty() {
                hist.push(' ');
            }
            if t == 0 {
                hist.push_str(&format!("t0:{}/{}", summary.taken[0], summary.quotas[0]));
            } else {
                hist.push_str(&format!(
                    "t{t}:{}/{}(sup={})",
                    summary.taken[t], summary.quotas[t], summary.dedup_supply[t]
                ));
            }
        }
    }
    eprintln!("  depths: {hist}");
    if !summary.low_supply_depths.is_empty() {
        eprintln!(
            "  WARNING: post-dedup supply < 1.5x quota at depths {:?}",
            summary.low_supply_depths
        );
    }

    Ok(summary)
}

#[derive(Default)]
pub struct GenCounters {
    /// [`GenConfig::kid_floor`]: visits asked for, kids given up, records.
    pub floor_visits: AtomicU64,
    pub floor_stuck: AtomicU64,
    pub kid_records: AtomicU64,
    /// [`GenConfig::harvest_min`] records written.
    pub harvested: AtomicU64,
    /// [`GenConfig::harvest_t1`]: tier-1 records of nodes leaving the search.
    pub t1_harvested: AtomicU64,
    /// `harvest_implicit`: kid-only records of implicit parents, kid targets
    /// in them, and the time spent reaching and preparing those parents.
    pub harvested_implicit: AtomicU64,
    /// `harvest_exhausted`: records harvested only for being exhausted.
    pub harvested_exhausted: AtomicU64,
    /// [`GenConfig::rank_visits`]: rank passes begun, t2r records written.
    pub rank_passes: AtomicU64,
    pub rank_records: AtomicU64,
    /// `keep_tree`: turns searched on a kept tree, and the visits inherited.
    pub kept_turns: AtomicU64,
    pub kept_visits: AtomicU64,
    pub implicit_kids: AtomicU64,
    pub implicit_ns: AtomicU64,
    /// [`GenConfig::t2_backfill`] records written.
    pub t2_backfilled: AtomicU64,
    pub games: AtomicU64,
    pub turns: AtomicU64,
    /// Fast (unrecorded) turns played under playout-cap randomization (`pcr_prob < 1.0`).
    pub pcr_fast_turns: AtomicU64,
    /// Fast-turn outcome-only root records written with `visits = 0` (`--pcr-fast-value`).
    pub pcr_fast_value_records: AtomicU64,
    /// Full turns stopped early by adaptive decided-turn check (`--decided-n1 > 0`).
    pub decided_stops: AtomicU64,
    /// Turns where `--traj-eps` drew an exploratory tail root child.
    pub explore_tail_picks: AtomicU64,
    /// Turns where `--mask-explore-dq` flushed pending `lv_t1_pending` outcomes as unlabeled.
    pub explore_outcome_masks: AtomicU64,
    pub t1_records: AtomicU64,
    /// Interior (`i > 0`) tier-1 value records written via `--t1-min-visits` (`outcome == 0`).
    /// Excluded from `--target-t1` stopping progress and `--rooted-per-t1` T2 quota scaling.
    pub t1_interior_records: AtomicU64,
    /// `lview` root tier-1 records stamped with a finished game outcome vs flushed unfinished (`outcome == 0`).
    pub t1_outcomes_labeled: AtomicU64,
    pub t1_outcomes_unlabeled: AtomicU64,
    /// Cross-gen carryover games and pending records resumed at startup / paused at stop.
    pub carryover_in_games: AtomicU64,
    pub carryover_in_records: AtomicU64,
    pub carryover_out_games: AtomicU64,
    pub carryover_out_records: AtomicU64,
    /// Pending carryover records dropped on an intentional mode/feature switch (e.g. V1 -> V2).
    pub carryover_dropped_records: AtomicU64,
    /// Harvested variations written to `--var-out` by source (`0=chosen, 1=t1, 2=t2`).
    pub var_chosen: AtomicU64,
    pub var_t1: AtomicU64,
    pub var_t2: AtomicU64,
    /// [`GenConfig::t1_final`]: records written with game results, and the finished games they came from.
    pub final_records: AtomicU64,
    pub final_games: AtomicU64,
    /// [`GenConfig::t1_final`]: records left pending when a worker ended (games cut off: should be 0).
    pub final_dropped: AtomicU64,
    /// [`GenConfig::free_root_widen`]: root widenings not counted as visits.
    pub free_widens: AtomicU64,
    pub t2_records: AtomicU64,
    /// Wave 47: Multi-ply T1-harvested `Stage::CardSettlement` T2 records written directly to `t2/`.
    pub t1_cs_t2_records: AtomicU64,
    /// Track B1/B2 diagnostics: top-2 root Cores with non-forced `EndDurations`,
    /// distinct active (`done_n >= 1`) and visited (`done_n >= 2`) ED siblings across those Cores,
    /// and bounded `CorePool` spell-tail bypass admissions (`stbc > 0`).
    pub amut_top2_ed_cores: AtomicU64,
    pub amut_top2_ed_sibs_active: AtomicU64,
    pub amut_top2_ed_sibs_visited: AtomicU64,
    pub stbc_bypasses: AtomicU64,
    pub energy_groups: AtomicU64,
    pub expansions: AtomicU64,
    pub kids: AtomicU64,
    pub values: AtomicU64,
    pub rounds: AtomicU64,
    pub eval_ns: AtomicU64,
    pub cpu_ns: AtomicU64,
    pub opening_turns: AtomicU64,
    /// Openings dropped for ending uneven (`even_open_tol`).
    pub open_rejects: AtomicU64,
    /// Even-bid openings rejected by pre-screening (`even_bid_screen_max` / `even_bid_screen_tol`).
    pub even_bid_rejects: AtomicU64,
    /// Even-bid openings that exhausted `even_bid_screen_tries` and fell back to best candidate.
    pub even_bid_fallbacks: AtomicU64,
    /// Games started from the opening pool (the rest played theirs inline).
    pub pooled: AtomicU64,
    /// Tier-1 records on partial-turn views (`view_min_visits`).
    pub view_records: AtomicU64,
    /// The tier-2 phase: nodes queued, searched, not reachable in a fresh
    /// lattice, and searches abandoned over budget.
    pub rooted_queued: AtomicU64,
    pub rooted_done: AtomicU64,
    /// Stepwise self-play: commitments sampled (forced ones not counted),
    /// and those that took a choice other than the most visited.
    pub steps: AtomicU64,
    pub steps_off_top: AtomicU64,
    /// Anchored turn choice: rooted searches the played turn came from.
    pub anchors: AtomicU64,
    pub rooted_unreached: AtomicU64,
    pub rooted_abandoned: AtomicU64,
    /// Rooted T2 searches abandoned by the per-search wall-time cap (`rooted_search_max_secs`).
    pub rooted_timed_out: AtomicU64,
    /// Rooted T2 per-task lattice errors (logged with key/context; must be 0 in gate runs).
    pub rooted_errors: AtomicU64,
    /// Energy-weighted rooted targets: sums of `Rooted::ediag`, of |weighted
    /// minus per-descent node value|, and the searches counted.
    pub rooted_ediag: Mutex<[f64; 11]>,
    /// Track A5: Multi-ply T1 joint-stage telemetry (`--t1-joint-telemetry`).
    pub t1_joint_telem: Mutex<T1JointTelemetry>,
}

const T1_JOINT_SAMPLE_CAP: usize = 65_536;

#[derive(Default)]
pub struct T1JointBucketStats {
    pub records: u64,
    pub turns_with_rec: u64,
    pub rec_n_sum: f64,
    /// `[<24, 24..40, 40..80, 80..160, >=160]`.
    pub rec_n_bins: [u64; 5],
    pub rec_n_samples: Vec<f32>,
    pub q_spr_sum: f64,
    pub q_spr_samples: Vec<f32>,
    pub snr_sum: f64,
    pub snr_samples: Vec<f32>,
    pub snr_ge_1: u64,
}

impl T1JointBucketStats {
    fn record_batch(&mut self, recs: &[T2Record]) {
        if recs.is_empty() {
            return;
        }
        self.turns_with_rec += 1;
        for rec in recs {
            self.records += 1;
            self.rec_n_sum += f64::from(rec.n);
            let bin = if rec.n < 24.0 {
                0
            } else if rec.n < 40.0 {
                1
            } else if rec.n < 80.0 {
                2
            } else if rec.n < 160.0 {
                3
            } else {
                4
            };
            self.rec_n_bins[bin] += 1;
            if self.rec_n_samples.len() < T1_JOINT_SAMPLE_CAP {
                self.rec_n_samples.push(rec.n);
            }
            let mut max_q = f32::NEG_INFINITY;
            let mut max_n = 1.0f32;
            let mut min_q = f32::INFINITY;
            let mut min_n = 1.0f32;
            for &(_, _, _, kq, kn) in &rec.kids {
                if kq > max_q {
                    max_q = kq;
                    max_n = kn.max(1.0);
                }
                if kq < min_q {
                    min_q = kq;
                    min_n = kn.max(1.0);
                }
            }
            if max_q.is_finite() && min_q.is_finite() {
                let q_spr = (max_q - min_q).max(0.0);
                let se = (0.25 * (1.0 / f64::from(max_n) + 1.0 / f64::from(min_n))).sqrt();
                let snr = if se > 0.0 { f64::from(q_spr) / se } else { 0.0 };
                self.q_spr_sum += f64::from(q_spr);
                self.snr_sum += snr;
                if snr >= 1.0 {
                    self.snr_ge_1 += 1;
                }
                if self.q_spr_samples.len() < T1_JOINT_SAMPLE_CAP {
                    self.q_spr_samples.push(q_spr);
                    self.snr_samples.push(snr as f32);
                }
            }
        }
    }

    fn summary_line(&self, label: &str, turns: u64) -> String {
        let recs = self.records;
        let denom_r = recs.max(1) as f64;
        let denom_t = turns.max(1) as f64;
        let rec_n_mean = self.rec_n_sum / denom_r;
        let rec_n_p50 = percentile_f32(&self.rec_n_samples, 0.50);
        let rec_n_p90 = percentile_f32(&self.rec_n_samples, 0.90);
        let q_spr_mean = self.q_spr_sum / denom_r;
        let q_spr_p50 = percentile_f32(&self.q_spr_samples, 0.50);
        let snr_mean = self.snr_sum / denom_r;
        let snr_p50 = percentile_f32(&self.snr_samples, 0.50);
        let snr_ge_1_pct = 100.0 * (self.snr_ge_1 as f64) / denom_r;
        let turn_hit_pct = 100.0 * (self.turns_with_rec as f64) / denom_t;
        format!(
            "    {label}: recs={recs} ({:.3}/turn, {} turns {:.1}%) | rec_n mean={rec_n_mean:.1} p50={rec_n_p50:.1} p90={rec_n_p90:.1} bins[16..24/24..40/40..80/80..160/160+]={:?} | qSpr mean={q_spr_mean:.4} p50={q_spr_p50:.4} snr_mean={snr_mean:.3} snr_p50={snr_p50:.3} snr>=1={snr_ge_1_pct:.1}%",
            (recs as f64) / denom_t,
            self.turns_with_rec,
            turn_hit_pct,
            self.rec_n_bins,
        )
    }
}

#[derive(Default)]
pub struct T1JointTelemetry {
    pub turns_checked: u64,
    pub t2j_written: u64,
    pub ed_done: T1JointBucketStats,
    pub ed_ply2: T1JointBucketStats,
    pub cs_done: T1JointBucketStats,
    pub cs_ply2: T1JointBucketStats,
}

fn percentile_f32(samples: &[f32], q: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut v = samples.to_vec();
    v.sort_unstable_by(|a, b| a.total_cmp(b));
    let idx = (((v.len() - 1) as f64) * q.clamp(0.0, 1.0)).round() as usize;
    f64::from(v[idx.min(v.len() - 1)])
}

#[inline]
fn ply2_powp(x: f64, p: f64) -> f64 {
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
fn ply2_inv_powp(x: f64, p: f64) -> f64 {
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

/// Pure Ply-2 value of a searched world child `wid` under a `ChanceKind::RootWorld` node
/// in its parent chance node's POV, strictly stripping `wn`'s blind 1-ply creation sample
/// (`wn.log[0]`, which under both `backup_p = 0` and live `backup_p = 16` would otherwise
/// contaminate small-visit searched worlds with 1-ply hand-blind `v1`).
fn world_ply2_q_for_parent(t1: &Tier1, wid: u32) -> Option<f64> {
    let wn = &t1.nodes[wid as usize];
    let done_n = wn.done_n();
    if done_n < 2 {
        return None;
    }
    if wn.terminal.is_some() {
        return wn.done_q_for_parent();
    }
    let p0 = if wid != 0 && t1.params.backup_p_deep >= 0.0 {
        t1.params.backup_p_deep
    } else {
        t1.params.backup_p
    };
    let p = if t1.params.backup_p_min_n > 0 && p0 > 0.0 {
        let thin = (wn.log.len() as u32) < t1.params.backup_p_min_n;
        if thin != t1.params.backup_p_min_n_swap {
            f64::INFINITY
        } else {
            p0
        }
    } else {
        p0
    };
    if !wn.children.is_empty() {
        let mut sw = 0.0f64;
        let mut sx = 0.0f64;
        let mut best = f64::NEG_INFINITY;
        for &rc in &wn.children {
            let rcn = &t1.nodes[rc as usize];
            let w_rc = if rcn.short > 0.0 {
                (rcn.ne() - f64::from(rcn.inflight)).max(0.0)
            } else {
                f64::from(rcn.done_n())
            };
            if w_rc <= 0.0 {
                continue;
            }
            let Some(vq) = rcn.done_q_for_parent() else {
                continue;
            };
            let v = vq.clamp(0.0, 1.0);
            if p.is_infinite() && p > 0.0 {
                if v > best {
                    best = v;
                }
                sw += w_rc;
            } else if p > 0.0 {
                sw += w_rc;
                sx += w_rc * ply2_powp(v, p);
            } else {
                sw += w_rc;
                sx += w_rc * v;
            }
        }
        if sw > 0.0 {
            let q_mover = if p.is_infinite() && p > 0.0 {
                best
            } else if p > 0.0 {
                ply2_inv_powp((sx / sw).max(0.0), p)
            } else {
                sx / sw
            };
            if q_mover.is_finite() {
                return Some(edge_v(wn.same_side, q_mover.clamp(0.0, 1.0)));
            }
        }
    }
    // Fallback when `wn.children` is empty (synthetic worlds without reply child nodes):
    // strip `wn.log.first()` (the 1-ply creation value) from `w_done / denom`.
    if let Some(&(_, own_v)) = wn.log.first() {
        let w_done = if wn.same_side {
            wn.w.max(0.0)
        } else {
            (wn.w - f64::from(wn.inflight)).max(0.0)
        };
        let denom = if wn.short == 0.0 {
            f64::from(done_n)
        } else {
            (wn.ne() - f64::from(wn.inflight)).max(0.0)
        };
        if denom > 1.0 {
            let q_mover = ((w_done - f64::from(own_v)) / (denom - 1.0)).clamp(0.0, 1.0);
            if q_mover.is_finite() {
                return Some(edge_v(wn.same_side, q_mover));
            }
        }
    }
    wn.done_q_for_parent()
}

/// Extract completed Tier-1 root sibling turns `(sink, n, q_root_pov)` for multi-ply
/// joint-stage harvesting.
///
/// When `ply2_only` is true and a root child `cn` is a PW chance node
/// (`cn.chance_kind == ChanceKind::RootWorld`), aggregates `(ply2_n, q_ply2)` over searched
/// worlds only (`w.done_n() >= 2`, weight `w.done_n() - 1`, requiring `ply2_n >= min_kid_n`),
/// stripping each world's blind 1-ply creation value via [`world_ply2_q_for_parent`].
/// When `cn.chance_kind != ChanceKind::RootWorld` (terminal turns, deterministic / non-PW
/// configs, or direct decision nodes), falls back to `(cn.done_n(), cn.done_q_for_parent())`.
pub(crate) fn extract_t1_root_turns(
    t1: &Tier1,
    ply2_only: bool,
    min_kid_n: u32,
) -> Vec<(u32, u32, f64)> {
    let min_kid_n = min_kid_n.max(1);
    let mut turns = Vec::new();
    for &c in &t1.nodes[0].children {
        let cn = &t1.nodes[c as usize];
        if cn.sink == NONE || cn.is_synthetic() {
            continue;
        }
        if ply2_only && cn.chance_kind == ChanceKind::RootWorld {
            let mut ply2_n = 0u32;
            let mut ply2_w = 0.0f64;
            for &wid in &cn.children {
                let wn = &t1.nodes[wid as usize];
                let wn_done = wn.done_n();
                if wn_done < 2 {
                    continue;
                }
                if let Some(wq) = world_ply2_q_for_parent(t1, wid) {
                    let q_root = edge_v(cn.same_side, wq);
                    if q_root.is_finite() {
                        let wt = wn_done - 1;
                        ply2_n = ply2_n.saturating_add(wt);
                        ply2_w += f64::from(wt) * q_root;
                    }
                }
            }
            if ply2_n >= min_kid_n {
                let q_ply2 = ply2_w / f64::from(ply2_n);
                if q_ply2.is_finite() {
                    turns.push((cn.sink, ply2_n, q_ply2));
                }
            }
        } else {
            let dn = cn.done_n();
            if dn < min_kid_n {
                continue;
            }
            if let Some(dq) = cn.done_q_for_parent() {
                if dq.is_finite() {
                    turns.push((cn.sink, dn, dq));
                }
            }
        }
    }
    turns
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecidedState {
    Pending,
    CheckedContinue,
    Stopped,
}

/// Screening state carried across `Task::Opening` -> `Task::EvenBid` retries.
struct EvenBidScreen {
    attempt: u32,
    baseline: i16,
    open_turns: u32,
    best: Option<(f32, MinionsState, i16, u64)>,
}

enum Task {
    Opening {
        lat: Lattice,
        at: u32,
        left: u32,
        /// The value right after the last commitment (`even_open_tau`).
        v: f32,
        /// When `Some`, finish this opening with async `Task::EvenBid` carrying its screen state.
        even_bid: Option<EvenBidScreen>,
    },
    /// Asynchronous binary search matching `stepsp::lattice_even_bid` (`EVEN_BID_TARGET`),
    /// followed by pre-screen filtering and optional `+-1` dollar cash jitter.
    EvenBid {
        base: MinionsState,
        salt: u64,
        target: f32,
        lo: i16,
        hi: i16,
        v_lo: Option<f32>,
        v_hi: Option<f32>,
        probe_x: i16,
        probe_state: StepState,
        probe_val: Option<f32>,
        /// True while a `Req::EvenBidValue` for `probe_state` is already in-flight or held in
        /// `t1_batch` `deferred`, preventing duplicate value requests on intervening rounds.
        probe_pending: bool,
        screen: EvenBidScreen,
    },
    /// `started` of `n1` visits begun; `vis` those in flight. Stepwise:
    /// `step` commitments made, `recorded` the lattice node last recorded.
    Search {
        t1: Tier1,
        /// Ground-truth real-frame `MinionsState` isolated from determinized `t1` (`W4`, `Some` iff `spells_enabled`).
        real_state: Option<MinionsState>,
        started: u32,
        vis: Vec<Visit>,
        step: u32,
        recorded: u32,
        /// Stepwise without searches: the lattice node reached and the path
        /// to it (node, whether a sampled commitment was made there).
        cur: u32,
        trail: Vec<(u32, bool)>,
        /// The tier-2 phase's rank pass ([`GenConfig::rank_visits`]).
        rank: Option<Box<RankJob>>,
        /// Playout-cap randomization: `true` = full (`n1`) recorded turn,
        /// `false` = fast (`pcr_n1`) unrecorded turn.
        full_turn: bool,
        /// Adaptive decided-turn early-stop state for this turn.
        decided: DecidedState,
    },
    Walk {
        lat: Lattice,
        walk: Walk,
    },
    /// The tier-2 phase: a search rooted at one node, in a fresh lattice.
    Rooted {
        lat: Lattice,
        r: Rooted,
        /// (2026-11-10) Twin mode (`LATTICE_ROOTED_TWIN`): the queued node's id and this search's descents in flight.
        tw: Option<(u64, usize)>,
        /// Remaining queued keys for the same turn start (`lat.start`), run sequentially in this slot
        /// so `lat.trunk` and `T2Cache` entries stay hot without concurrent miss races.
        group_keys: Vec<RootedKey>,
        /// Optional fallback `TurnSpec` witness shared across keys of this turn start
        /// (used only when an individual `RootedKey`'s own witness is `None`).
        group_witness: Option<Arc<TurnSpec>>,
        /// Wall-clock start time (for diagnostic `wall_ms` reporting).
        started_at: Instant,
        /// Last wall-clock time `r.sinks().len()` or `r.expansions` advanced, used for the `4x`
        /// progress-stall cap (`last_progress_at.elapsed() >= 4.0 * max_secs`) so healthy siblings
        /// making progress aren't falsely killed when another sibling in the 8-task group is slow.
        last_progress_at: Instant,
        /// Snapshot `(r.sinks().len(), r.expansions)` at `last_progress_at`.
        last_progress: (usize, u32),
        /// Per-task active CPU time (ns) accumulated only during this task's own `advance_rooted`
        /// calls, decoupling sibling tasks from another task's stall or transient host load.
        active_ns: u64,
    },
    /// Anchored turn choice: the rooted search whose turns the played turn
    /// is drawn from; `fallback` (the turn picked from the full search,
    /// and its terminal value if it ends the game) if it reaches none.
    Anchor {
        lat: Lattice,
        r: Rooted,
        fallback: (StepState, Option<f32>),
    },
}

/// A rank pass: the rooted search's node and descents (turn, static value).
struct RankJob {
    at: u32,
    sinks: Vec<(u32, f32)>,
}

/// Rank targets per t2r record: the count, then that many searched values
/// (descending), NaN-padded.
pub const RANKS: usize = 512;
const RANK_BYTES: usize = 4 + 4 * RANKS;

#[derive(Clone, Copy)]
enum Req {
    /// Expand node `n` of tier-1 node `t1`'s lattice (`NONE`: the task's own).
    Expand { t1: u32, n: u32 },
    /// A tier-1 search's sink value (`n`) or node value (`n` = `NONE`).
    T1Value { t1: u32, n: u32 },
    /// Energy-only evaluation for a root `CorePool` burst screening sink.
    T1Energy { t1: u32, n: u32 },
    /// A sink of the task's own lattice.
    LatValue { n: u32 },
    /// A single value probe for an async `Task::EvenBid` binary search step.
    EvenBidValue,
}

enum Next {
    /// Requests to evaluate this round (possibly none: everything in flight
    /// waits on requests already queued).
    Wait(Vec<Req>),
    /// The task is finished; run these instead.
    Replace(Vec<Task>),
}

/// Per-chunk deduplicated `MLRS` (`.rosters`, 200B/entry) sidecar buffer.
struct RosterChunkBuf {
    map: HashMap<[u8; MLRS_REC_BYTES], u16, FastFixedState>,
    buf: Vec<u8>,
}

impl RosterChunkBuf {
    fn new() -> Self {
        RosterChunkBuf {
            map: HashMap::with_hasher(FastFixedState::with_seed(0x6d6c_7273_6275_6631)),
            buf: Vec::new(),
        }
    }

    fn intern(&mut self, entry: [u8; MLRS_REC_BYTES]) -> u16 {
        if let Some(&idx) = self.map.get(&entry) {
            return idx;
        }
        let idx = (self.buf.len() / MLRS_REC_BYTES) as u16;
        self.map.insert(entry, idx);
        self.buf.extend_from_slice(&entry);
        idx
    }

    #[inline]
    fn near_full(&self) -> bool {
        self.map.len() >= 65_000
    }

    fn clear(&mut self) {
        self.map.clear();
        self.buf.clear();
    }
}

/// Encode one canonical `MLRS` v2 (`220B`) entry from `(roster, avail_canon, necros_canon)` where
/// `avail_canon = [avail_p0, avail_p1]` and `necros_canon = [necro_p0, necro_p1]` in game-canonical
/// perspective (exact parity with `python/minions_lattice_learner.py` `MLRS_V2_DTYPE`).
pub fn encode_mlrs_entry(
    roster: RosterRef,
    avail_canon: [u32; 2],
    necros_canon: [NecroSpec; 2],
) -> [u8; MLRS_REC_BYTES] {
    let mut out = [0u8; MLRS_REC_BYTES];
    out[0..4].copy_from_slice(&avail_canon[0].to_le_bytes());
    out[4..8].copy_from_slice(&avail_canon[1].to_le_bytes());
    for (s, def) in roster.slots().iter().enumerate() {
        let off = 8 + s * 8;
        out[off..off + 8].copy_from_slice(&def.to_bytes());
    }
    out[200..208].copy_from_slice(&necros_canon[0].def.to_bytes());
    out[208..216].copy_from_slice(&necros_canon[1].def.to_bytes());
    out[216] = necros_canon[0].base_income;
    out[217] = necros_canon[0].extra_zombies;
    out[218] = necros_canon[1].base_income;
    out[219] = necros_canon[1].extra_zombies;
    out
}

/// Extract canonical game `(avail_p0, avail_p1, necro_p0, necro_p1)` and mover `side` (`0=P0, 1=P1`) from `s`.
#[inline]
pub fn canonical_roster_entry(s: &StepState) -> ([u8; MLRS_REC_BYTES], u8) {
    let side = u8::from(s.flipped);
    let (avail_canon, necros_canon) = if s.flipped {
        (
            [s.base.avail[1], s.base.avail[0]],
            [s.base.necros[1], s.base.necros[0]],
        )
    } else {
        (s.base.avail, s.base.necros)
    };
    (encode_mlrs_entry(s.base.roster, avail_canon, necros_canon), side)
}

/// Append one `MSTA` v1 (`t1/chunk_*.bin`) record (`412B` at `N=10` / `312B` at `N=7`, `s36`).
#[allow(clippy::too_many_arguments)]
pub fn encode_msta_record(
    roster_idx: u16,
    side: u8,
    stage: u8,
    visits: u32,
    turn: u16,
    outcome: u16,
    target: f32,
    prior: f32,
    t: &ArbTurnInputs,
    out: &mut Vec<u8>,
) {
    let start = out.len();
    out.extend_from_slice(&roster_idx.to_le_bytes());
    out.push(side);
    out.push(stage);
    out.extend_from_slice(&(visits.min(u16::MAX as u32) as u16).to_le_bytes());
    out.extend_from_slice(&turn.to_le_bytes());
    out.extend_from_slice(&outcome.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&target.to_le_bytes());
    out.extend_from_slice(&prior.to_le_bytes());
    for &x in &t.rscal[..N_GLOBAL_SCALARS_S36] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(&t.rboard);
    out.extend_from_slice(&t.rterr);
    for pair in &t.rreinf {
        out.extend_from_slice(pair);
    }
    if ARB_TAIL_PAD > 0 {
        out.extend_from_slice(&[0u8; 2]);
    }
    debug_assert_eq!(out.len() - start, MSTA_REC_BYTES);
}

/// Append one `MSTA` v2 (`t1/chunk_*.bin`) record (`1052B` at `N=10` / `748B` at `N=7`, `s50/k98/d16`).
#[allow(clippy::too_many_arguments)]
pub fn encode_msta_record_v2(
    roster_idx: u16,
    side: u8,
    stage: u8,
    visits: u32,
    turn: u16,
    outcome: u16,
    target: f32,
    prior: f32,
    t: &ArbTurnInputs,
    out: &mut Vec<u8>,
) {
    let start = out.len();
    out.extend_from_slice(&roster_idx.to_le_bytes());
    out.push(side);
    out.push(stage);
    out.extend_from_slice(&(visits.min(u16::MAX as u32) as u16).to_le_bytes());
    out.extend_from_slice(&turn.to_le_bytes());
    out.extend_from_slice(&outcome.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&target.to_le_bytes());
    out.extend_from_slice(&prior.to_le_bytes());
    for &x in &t.rscal[..N_GLOBAL_SCALARS_S50] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(&t.rboard);
    out.extend_from_slice(&t.rterr);
    for pair in &t.rreinf {
        out.extend_from_slice(pair);
    }
    if ARB_TAIL_PAD > 0 {
        out.extend_from_slice(&[0u8; 2]);
    }
    for ch in &t.rspell {
        out.extend_from_slice(ch);
    }
    for cell in &t.rdur {
        out.extend_from_slice(cell);
    }
    debug_assert_eq!(out.len() - start, MSTA_REC_BYTES_V2);
}

/// Append one `MLA2` v1 (`t2/chunk_*.bin`) record (`804B` at `N=10` / `600B` at `N=7`, `s36`).
#[allow(clippy::too_many_arguments)]
pub fn encode_mla2_record(
    roster_idx: u16,
    side: u8,
    stage: u8,
    sink: u8,
    kids: u16,
    turn: u16,
    n: f32,
    q: f32,
    t: &ArbTurnInputs,
    node: &ArbNodeInputs,
    out: &mut Vec<u8>,
) {
    let start = out.len();
    out.extend_from_slice(&roster_idx.to_le_bytes());
    out.push(side);
    out.push(stage);
    out.push(sink);
    out.push(0u8);
    out.extend_from_slice(&kids.to_le_bytes());
    out.extend_from_slice(&turn.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&q.to_le_bytes());
    for &x in &t.rscal[..N_GLOBAL_SCALARS_S36] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &node.nscal[..N_GLOBAL_SCALARS_S36] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(&t.rboard);
    out.extend_from_slice(&t.rterr);
    for pair in &t.rreinf {
        out.extend_from_slice(pair);
    }
    out.extend_from_slice(&node.nfinal);
    out.extend_from_slice(&node.nflags);
    for pair in &node.nreinf {
        out.extend_from_slice(pair);
    }
    debug_assert_eq!(out.len() - start, MLA2_REC_BYTES);
}

/// Append one `MLA2` v2 (`t2/chunk_*.bin`) record (`2084B` at `N=10` / `1472B` at `N=7`, `s50/k98/d16`).
#[allow(clippy::too_many_arguments)]
pub fn encode_mla2_record_v2(
    roster_idx: u16,
    side: u8,
    stage: u8,
    sink: u8,
    kids: u16,
    turn: u16,
    n: f32,
    q: f32,
    t: &ArbTurnInputs,
    node: &ArbNodeInputs,
    out: &mut Vec<u8>,
) {
    let start = out.len();
    out.extend_from_slice(&roster_idx.to_le_bytes());
    out.push(side);
    out.push(stage);
    out.push(sink);
    out.push(0u8);
    out.extend_from_slice(&kids.to_le_bytes());
    out.extend_from_slice(&turn.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&q.to_le_bytes());
    for &x in &t.rscal[..N_GLOBAL_SCALARS_S50] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &node.nscal[..N_GLOBAL_SCALARS_S50] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(&t.rboard);
    out.extend_from_slice(&t.rterr);
    for pair in &t.rreinf {
        out.extend_from_slice(pair);
    }
    out.extend_from_slice(&node.nfinal);
    out.extend_from_slice(&node.nflags);
    for pair in &node.nreinf {
        out.extend_from_slice(pair);
    }
    for ch in &t.rspell {
        out.extend_from_slice(ch);
    }
    for cell in &t.rdur {
        out.extend_from_slice(cell);
    }
    for ch in &node.nspell {
        out.extend_from_slice(ch);
    }
    for cell in &node.ndur {
        out.extend_from_slice(cell);
    }
    debug_assert_eq!(out.len() - start, MLA2_REC_BYTES_V2);
}

/// Append one `MLAE` v1 (`t1e/chunk_*.bin`) record (`412B` at `N=10` / `312B` at `N=7`, `s36`).
#[allow(clippy::too_many_arguments)]
pub fn encode_mlae_record(
    kind: u8,
    side: u8,
    roster_idx: u16,
    st: EStats,
    scal: &[f32; N_GLOBAL_SCALARS],
    c0: &[u8; NUM_CELLS],
    c1: &[u8; NUM_CELLS],
    reinf: &[[u8; 2]; MAX_ROSTER_SLOTS],
    out: &mut Vec<u8>,
) {
    let start = out.len();
    out.push(kind);
    out.push(side);
    out.extend_from_slice(&roster_idx.to_le_bytes());
    for x in st {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &scal[..N_GLOBAL_SCALARS_S36] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(c0);
    out.extend_from_slice(c1);
    for pair in reinf {
        out.extend_from_slice(pair);
    }
    if ARB_TAIL_PAD > 0 {
        out.extend_from_slice(&[0u8; 2]);
    }
    debug_assert_eq!(out.len() - start, MLAE_REC_BYTES);
}

/// Append one `MLAE` v2 (`t1e/chunk_*.bin`) record (`1052B` at `N=10` / `748B` at `N=7`, `s50/k98/d16`).
#[allow(clippy::too_many_arguments)]
pub fn encode_mlae_record_v2(
    kind: u8,
    side: u8,
    roster_idx: u16,
    st: EStats,
    scal: &[f32; N_GLOBAL_SCALARS],
    c0: &[u8; NUM_CELLS],
    c1: &[u8; NUM_CELLS],
    reinf: &[[u8; 2]; MAX_ROSTER_SLOTS],
    spell: &[[u8; NUM_SPELLS]; RSPELL_CHANNELS],
    dur: &[[u8; RDUR_CHANNELS]; NUM_CELLS],
    out: &mut Vec<u8>,
) {
    let start = out.len();
    out.push(kind);
    out.push(side);
    out.extend_from_slice(&roster_idx.to_le_bytes());
    for x in st {
        out.extend_from_slice(&x.to_le_bytes());
    }
    for &x in &scal[..N_GLOBAL_SCALARS_S50] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(c0);
    out.extend_from_slice(c1);
    for pair in reinf {
        out.extend_from_slice(pair);
    }
    if ARB_TAIL_PAD > 0 {
        out.extend_from_slice(&[0u8; 2]);
    }
    for ch in spell {
        out.extend_from_slice(ch);
    }
    for cell in dur {
        out.extend_from_slice(cell);
    }
    debug_assert_eq!(out.len() - start, MLAE_REC_BYTES_V2);
}

struct ChunkWriter {
    dir: PathBuf,
    tag: usize,
    seq: usize,
    magic: &'static [u8; 4],
    version: u32,
    rec_bytes: usize,
    buf: Vec<u8>,
    n: usize,
    side: Option<(&'static [u8; 4], Vec<u8>, usize)>,
    /// A second side file (`.old`), one record per main record.
    side2: Option<(&'static [u8; 4], Vec<u8>, usize)>,
    /// A third side file (`.rank`, or `side3_ext`), one record per main
    /// record (`.kth`: one per kid).
    side3: Option<(&'static [u8; 4], Vec<u8>, usize)>,
    side3_ext: &'static str,
    /// Optional deduplicated `MLRS` (`.rosters`) sidecar for `arb24` chunks.
    rosters: Option<RosterChunkBuf>,
    per_chunk: usize,
    /// Written into each kid's pad bytes (0; the harvest's record source,
    /// and the number of turns its value is the max over, capped at 255).
    kid_tag: u8,
    kid_tag2: u8,
}

impl ChunkWriter {
    fn new(
        dir: PathBuf,
        tag: usize,
        magic: &'static [u8; 4],
        version: u32,
        rec_bytes: usize,
        per_chunk: usize,
    ) -> Self {
        ChunkWriter {
            dir,
            tag,
            seq: 0,
            magic,
            version,
            rec_bytes,
            buf: Vec::new(),
            n: 0,
            side: None,
            side2: None,
            side3: None,
            side3_ext: "rank",
            rosters: None,
            per_chunk,
            kid_tag: 0,
            kid_tag2: 0,
        }
    }

    fn with_rosters(mut self) -> Self {
        self.rosters = Some(RosterChunkBuf::new());
        self
    }

    fn intern_roster(&mut self, entry: [u8; MLRS_REC_BYTES]) -> Result<u16> {
        if self.rosters.as_ref().is_some_and(RosterChunkBuf::near_full) {
            self.flush()?;
        }
        Ok(self
            .rosters
            .as_mut()
            .expect("arb ChunkWriter missing rosters buffer")
            .intern(entry))
    }

    fn added(&mut self) -> Result<()> {
        self.n += 1;
        if self.n >= self.per_chunk {
            self.flush()?;
        }
        Ok(())
    }

    fn write(
        path: &Path,
        magic: &[u8; 4],
        version: u32,
        count: usize,
        rec: usize,
        body: &[u8],
    ) -> Result<()> {
        let tmp = path.with_extension("tmp");
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(magic)?;
        f.write_all(&version.to_le_bytes())?;
        f.write_all(&(count as u32).to_le_bytes())?;
        f.write_all(&(rec as u32).to_le_bytes())?;
        f.write_all(body)?;
        drop(f);
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.n == 0 {
            return Ok(());
        }
        let stem = self.dir.join(format!("chunk_{}_{:05}", self.tag, self.seq));
        // Side files first: a reader keys on the main `.bin` file.
        if let Some(rosters) = self.rosters.as_mut() {
            Self::write(
                &stem.with_extension("rosters"),
                MLRS_MAGIC,
                MLRS_VERSION,
                rosters.buf.len() / MLRS_REC_BYTES,
                MLRS_REC_BYTES,
                &rosters.buf,
            )?;
            rosters.clear();
        }
        if let Some((magic, body, rec)) = self.side.as_mut() {
            Self::write(
                &stem.with_extension("kids"),
                magic,
                self.version,
                body.len() / *rec,
                *rec,
                body,
            )?;
            body.clear();
        }
        if let Some((magic, body, rec)) = self.side2.as_mut() {
            Self::write(
                &stem.with_extension("old"),
                magic,
                self.version,
                body.len() / *rec,
                *rec,
                body,
            )?;
            body.clear();
        }
        if let Some((magic, body, rec)) = self.side3.as_mut() {
            Self::write(
                &stem.with_extension(self.side3_ext),
                magic,
                self.version,
                body.len() / *rec,
                *rec,
                body,
            )?;
            body.clear();
        }
        Self::write(
            &stem.with_extension("bin"),
            self.magic,
            self.version,
            self.n,
            self.rec_bytes,
            &self.buf,
        )?;
        self.seq += 1;
        self.buf.clear();
        self.n = 0;
        Ok(())
    }
}

fn push_view(v: &View, out: &mut Vec<u8>) -> u8 {
    let mut act = Vec::with_capacity(MAX_ACTIVE);
    let mut sc = [0f32; N_SCALARS];
    v.features(&mut act, &mut sc);
    for i in 0..MAX_ACTIVE {
        out.extend_from_slice(&act.get(i).copied().unwrap_or(0).to_le_bytes());
    }
    for x in sc {
        out.extend_from_slice(&x.to_le_bytes());
    }
    act.len().min(MAX_ACTIVE) as u8
}

/// A turn record (the steps record layout) with lattice-view features.
fn encode_turn_lv(
    s: &StepState,
    target: f32,
    prior: f32,
    outcome: u16,
    visits: u32,
    lview_v2: bool,
    out: &mut Vec<u8>,
) {
    let (mut act, mut sc) = (Vec::with_capacity(MAX_ACTIVE), [0f32; N_SCALARS]);
    node_features_ver(s, lview_v2, &mut act, &mut sc);
    let start = out.len();
    out.push(act.len().min(MAX_ACTIVE) as u8);
    out.push(stage_code(s.stage));
    out.extend_from_slice(&(visits.min(u16::MAX as u32) as u16).to_le_bytes());
    out.extend_from_slice(&target.to_le_bytes());
    out.extend_from_slice(&prior.to_le_bytes());
    out.extend_from_slice(&s.base.virtual_turn().to_le_bytes());
    out.extend_from_slice(&outcome.to_le_bytes());
    push_features(&act, &sc, out);
    debug_assert_eq!(out.len() - start, REC_BYTES);
}

#[inline]
fn outcome_z(code: u16) -> f32 {
    match code & 3 {
        3 => 1.0,
        2 => 0.5,
        _ => 0.0,
    }
}

fn terminal_winner_turn(
    from: Option<&StepState>,
    last: &StepState,
    v_for_last: Option<f32>,
) -> (u8, u16) {
    let mut real = last.real_base();
    if real.winner == 0 && !last.is_terminal() {
        if let Ok(end) = necro_kill(last) {
            let er = end.real_base();
            if er.winner != 0 {
                return (er.winner, er.virtual_turn());
            }
        }
        if let Some(p) = from.and_then(|f| post_position(f, last)) {
            if p.winner != 0 {
                real = p;
            }
        }
    }
    if real.winner != 0 {
        return (real.winner, real.virtual_turn());
    }
    let winner = match v_for_last {
        Some(v) if v > 0.5 + 1e-5 => u8::from(last.flipped) + 1,
        Some(v) if v < 0.5 - 1e-5 => u8::from(!last.flipped) + 1,
        Some(_) => 3,
        None => 0,
    };
    (winner, real.virtual_turn())
}

/// An energy record: kind (0 = turn start, 1 = one of its tier-1 children,
/// as its complete declaration), active count, 2 pad bytes, visits, then
/// (version 2) its searched value and static value for the turn start's
/// mover (a turn start: its own, NaN) and its tier-1 prior (a turn start:
/// 1), all f32, then the features.
pub const E_REC_BYTES_S16: usize = 20 + MAX_ACTIVE * 2 + N_SCALARS_S16 * 4;
pub const E_REC_BYTES: usize = 20 + MAX_ACTIVE * 2 + N_SCALARS * 4;
pub const E_VERSION: u32 = 2;

/// One energy record's statistics: visits, searched value, static value,
/// tier-1 prior.
type EStats = [f32; 4];

/// Append one energy record's bytes (the caller counts the records).
fn encode_energy(kind: u8, st: EStats, act: &[u16], sc: &[f32; N_SCALARS], buf: &mut Vec<u8>) {
    let start = buf.len();
    buf.extend_from_slice(&[kind, 0, 0, 0]);
    for x in st {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    let n = push_features(act, sc, buf);
    buf[start + 1] = n;
    debug_assert_eq!(buf.len() - start, E_REC_BYTES);
}

fn stage_code(s: Stage) -> u8 {
    match s {
        Stage::Fates => 0,
        Stage::Moves => 1,
        Stage::Spawns => 2,
        Stage::Terminal | Stage::PickNecro => 3,
        Stage::EndDurations => 4,
        Stage::CardSettlement => 5,
        Stage::PostCombatBoard => 6,
        Stage::CombatSpells => 7,
    }
}

/// The tier-2 net's view of a lattice node: the steps view without the
/// `next` plane (the lattice has no variable order).
pub fn t2_view(s: &StepState) -> View {
    let mut v = s.view();
    v.next = 0;
    v
}

/// Header byte 3 of a tier-2 record: its values average sink returns only
/// (-1 = no target). Older records (0) averaged every visit.
const T2_SINK_TARGETS: u8 = 1;

/// A `.old` side record (`--teacher-view`): the root and node in the old
/// (steps) view, for a teacher net reading it: active counts, 2 pad bytes,
/// then root and node features.
pub const OLD_REC_BYTES_S16: usize = 4 + 2 * (MAX_ACTIVE * 2 + N_SCALARS_S16 * 4);
pub const OLD_REC_BYTES: usize = 4 + 2 * (MAX_ACTIVE * 2 + N_SCALARS * 4);

fn encode_t2(
    root: &StepState,
    r: &T2Record,
    w: &mut ChunkWriter,
    lview: bool,
    lview_v2: bool,
) -> Result<()> {
    if w.rosters.is_some() {
        let (mlrs_entry, side) = canonical_roster_entry(root);
        let ridx = w.intern_roster(mlrs_entry)?;
        let turn_in = arb_turn_inputs(&root.base);
        let node_in = arb_node_inputs(&r.node);
        let is_v2 = w.version == ARB_BIN_VERSION_V2;
        if is_v2 {
            encode_mla2_record_v2(
                ridx,
                side,
                stage_code(r.node.stage),
                T2_SINK_TARGETS,
                r.kids.len() as u16,
                r.node.base.turn,
                r.n,
                r.q,
                &turn_in,
                &node_in,
                &mut w.buf,
            );
        } else {
            encode_mla2_record(
                ridx,
                side,
                stage_code(r.node.stage),
                T2_SINK_TARGETS,
                r.kids.len() as u16,
                r.node.base.turn,
                r.n,
                r.q,
                &turn_in,
                &node_in,
                &mut w.buf,
            );
        }
        let (kid_tag, kid_tag2) = (w.kid_tag, w.kid_tag2);
        let side_buf = &mut w.side.as_mut().expect("kids file").1;
        let lv_slots = if is_v2 {
            NET_SLOTS_ARB_K104
        } else {
            NET_SLOTS_ARB_K73
        };
        for &(cell, slot, n, q, _) in &r.kids {
            let slot = net_slot_for(lv_slots, r.node.stage, slot);
            side_buf.extend_from_slice(&[cell, slot, kid_tag, kid_tag2]);
            side_buf.extend_from_slice(&n.to_le_bytes());
            side_buf.extend_from_slice(&q.to_le_bytes());
        }
        return w.added();
    }
    if let Some((_, body, _)) = w.side2.as_mut() {
        let at = body.len();
        body.extend_from_slice(&[0, 0, 0, 0]);
        let mut tmp = Vec::with_capacity(512);
        let ra = push_view(&root.view(), &mut tmp);
        let na = push_view(&t2_view(&r.node), &mut tmp);
        body.extend_from_slice(&tmp);
        body[at] = ra;
        body[at + 1] = na;
        debug_assert_eq!(body.len() - at, OLD_REC_BYTES);
    }
    let start = w.buf.len();
    w.buf
        .extend_from_slice(&[0, 0, stage_code(r.node.stage), T2_SINK_TARGETS]);
    w.buf
        .extend_from_slice(&(r.kids.len() as u16).to_le_bytes());
    w.buf.extend_from_slice(&r.node.base.turn.to_le_bytes());
    w.buf.extend_from_slice(&r.n.to_le_bytes());
    w.buf.extend_from_slice(&r.q.to_le_bytes());
    let mut tmp = Vec::with_capacity(512);
    let (ra, na) = if lview {
        let (mut act, mut sc) = (Vec::with_capacity(MAX_ACTIVE), [0f32; N_SCALARS]);
        node_features_ver(root, lview_v2, &mut act, &mut sc);
        let ra = push_features(&act, &sc, &mut tmp);
        node_features_ver(&r.node, lview_v2, &mut act, &mut sc);
        (ra, push_features(&act, &sc, &mut tmp))
    } else {
        (
            push_view(&root.view(), &mut tmp),
            push_view(&t2_view(&r.node), &mut tmp),
        )
    };
    w.buf.extend_from_slice(&tmp);
    w.buf[start] = ra;
    w.buf[start + 1] = na;
    debug_assert_eq!(w.buf.len() - start, T2_REC_BYTES);
    let (kid_tag, kid_tag2) = (w.kid_tag, w.kid_tag2);
    let side = &mut w.side.as_mut().expect("kids file").1;
    for &(cell, slot, n, q, _) in &r.kids {
        let slot = if lview {
            net_slot_for(NET_SLOTS, r.node.stage, slot)
        } else {
            slot
        };
        side.extend_from_slice(&[cell, slot, kid_tag, kid_tag2]);
        side.extend_from_slice(&n.to_le_bytes());
        side.extend_from_slice(&q.to_le_bytes());
    }
    w.added()
}

/// The ordinal distribution over `vals` ranked best first: the i-th best of
/// m, given no better one was taken, with probability `e + (1 - e) / (m -
/// i)`, `e` uniform per choice.
pub(crate) fn pick_ordinal(vals: &[f32], rng: &mut impl Rng) -> usize {
    let mut idx: Vec<usize> = (0..vals.len()).collect();
    idx.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]));
    let e: f64 = rng.gen();
    let m = idx.len();
    for (i, &k) in idx.iter().enumerate() {
        if rng.gen::<f64>() < e + (1.0 - e) / (m - i) as f64 {
            return k;
        }
    }
    *idx.last().expect("nonempty")
}

fn lat_of(task: &Task, t1: u32) -> &Lattice {
    match task {
        Task::Search { t1: s, .. } => s.lattice(t1),
        Task::Opening { lat, .. }
        | Task::Walk { lat, .. }
        | Task::Rooted { lat, .. }
        | Task::Anchor { lat, .. } => lat,
        Task::EvenBid { .. } => unreachable!("EvenBid has no lattice"),
    }
}

/// Queued rooted searches sharing one turn start (`start`), processed sequentially in a single worker slot
/// to reuse the turn start's Tier-1 `Trunk` and keep `T2Cache` entries hot. When the shared pool runs low
/// near the tail of the phase, remaining keys are split back into the pool carrying `trunk` so stealing
/// workers reuse the computed Tier-1 trunk with zero duplicate trunk evals.
type RootedKey = (
    Key,
    Option<CsNodeKey>,
    Option<PcbNodeKey>,
    Option<SpellNodeKey>,
    Option<Arc<TurnSpec>>,
);

struct RootedGroup {
    start: StepState,
    keys: Vec<RootedKey>,
    /// Per-key stage tags captured at push time for stage-balanced rooted selection,
    /// cleared once the group moves into [`RootedPool`].
    stages: Vec<Stage>,
    trunk: Option<Trunk>,
    /// Optional fallback witness used only when an individual key's own witness is `None`.
    witness: Option<Arc<TurnSpec>>,
}

/// Shared rooted-phase work queue with lock-free queue-length, remaining-key counters, and
/// abort signaling for tail work-stealing, fail-fast shutdown, and progress/dropped reporting.
struct RootedPool {
    groups: Mutex<Vec<RootedGroup>>,
    q_len: AtomicU64,
    left: AtomicU64,
    aborted: AtomicBool,
}

impl RootedPool {
    fn new(groups: Vec<RootedGroup>, total_keys: usize) -> Self {
        let q_len = AtomicU64::new(groups.len() as u64);
        RootedPool {
            groups: Mutex::new(groups),
            q_len,
            left: AtomicU64::new(total_keys as u64),
            aborted: AtomicBool::new(false),
        }
    }

    #[inline]
    fn q_len(&self) -> u64 {
        self.q_len.load(Relaxed)
    }

    #[inline]
    fn left(&self) -> u64 {
        self.left.load(Relaxed)
    }

    #[inline]
    fn is_aborted(&self) -> bool {
        self.aborted.load(Acquire)
    }

    #[inline]
    fn abort(&self) {
        self.aborted.store(true, Release);
    }

    fn pop(&self) -> Option<RootedGroup> {
        let mut g = self.groups.lock().unwrap();
        let item = g.pop();
        self.q_len.store(g.len() as u64, Relaxed);
        item
    }

    fn push_one(&self, grp: RootedGroup) {
        let mut g = self.groups.lock().unwrap();
        g.push(grp);
        self.q_len.store(g.len() as u64, Relaxed);
    }

    fn push_many(&self, iter: impl IntoIterator<Item = RootedGroup>) {
        let mut g = self.groups.lock().unwrap();
        g.extend(iter);
        self.q_len.store(g.len() as u64, Relaxed);
    }

    #[inline]
    fn dec_left(&self) {
        self.dec_left_by(1);
    }

    #[inline]
    fn dec_left_by(&self, n: u64) {
        if n > 0 {
            self.left.fetch_sub(n, Relaxed);
        }
    }
}

/// Drain and count undonated `group_keys` held inside `Task::Rooted` entries.
fn drain_held_rooted_keys(tasks: &mut [Task]) -> u64 {
    let mut n = 0u64;
    for t in tasks.iter_mut() {
        if let Task::Rooted { group_keys, .. } = t {
            n += group_keys.len() as u64;
            group_keys.clear();
        }
    }
    n
}

/// Panic- and early-return-safe guard for in-flight `group_keys` inside `start_rooted_from_group`.
/// Decrements `pool.left` for any unpopped keys unless disarmed (via `into_inner` or deadline exit).
struct RootedKeysGuard<'a> {
    keys: Vec<RootedKey>,
    pool: Option<&'a RootedPool>,
    disarmed: bool,
}

impl<'a> RootedKeysGuard<'a> {
    fn new(keys: Vec<RootedKey>, pool: Option<&'a RootedPool>) -> Self {
        RootedKeysGuard {
            keys,
            pool,
            disarmed: false,
        }
    }

    fn pop(&mut self) -> Option<RootedKey> {
        self.keys.pop()
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }

    fn into_inner(mut self) -> Vec<RootedKey> {
        self.disarmed = true;
        take(&mut self.keys)
    }
}

impl Drop for RootedKeysGuard<'_> {
    fn drop(&mut self) {
        if !self.disarmed && !self.keys.is_empty() {
            if let Some(pool) = self.pool {
                pool.dec_left_by(self.keys.len() as u64);
            }
            self.keys.clear();
        }
    }
}

/// Panic- and early-return-safe guard owning `Worker::rooted_phase`'s `groups`.
/// On early `Err` return or panic, decrements `pool.left` for all held undonated `group_keys`
/// and sets `pool.aborted = true` so peer workers exit immediately instead of deadlocking.
struct RootedPhaseGroups<'a> {
    groups: Vec<Group>,
    pool: Option<&'a RootedPool>,
    abort_on_drop: bool,
}

impl<'a> RootedPhaseGroups<'a> {
    fn new(p: usize, pool: Option<&'a RootedPool>) -> Self {
        RootedPhaseGroups {
            groups: (0..p).map(|_| Group::default()).collect(),
            pool,
            abort_on_drop: true,
        }
    }

    fn release_held(&mut self) {
        let mut held = 0u64;
        for grp in &mut self.groups {
            held += drain_held_rooted_keys(&mut grp.tasks);
        }
        if let Some(pool) = self.pool {
            pool.dec_left_by(held);
        }
    }
}

impl Drop for RootedPhaseGroups<'_> {
    fn drop(&mut self) {
        self.release_held();
        if self.abort_on_drop {
            if let Some(pool) = self.pool {
                pool.abort();
            }
        }
    }
}

/// Worker-level RAII guard for `rooted_phase_with`: guarantees `wk.twin` undonated keys are
/// accounted for and `pool.abort()` is triggered even if a worker thread panics outside `groups`.
struct RootedWorkerGuard<'a, 'b> {
    wk: Worker<'a>,
    pool: &'b RootedPool,
    wid: usize,
    armed: bool,
}

impl Drop for RootedWorkerGuard<'_, '_> {
    fn drop(&mut self) {
        let held = drain_held_rooted_keys(&mut self.wk.twin);
        self.pool.dec_left_by(held);
        if self.armed {
            if panicking() {
                eprintln!("rooted worker {} panicked; aborting rooted pool", self.wid);
            }
            self.pool.abort();
        }
    }
}

struct Worker<'a> {
    cfg: &'a GenConfig,
    c: &'a GenCounters,
    rng: rand_chacha::ChaCha8Rng,
    bid: i16,
    t1w: ChunkWriter,
    t2w: ChunkWriter,
    /// Rooted records with mean targets (`RootedParams::mean_too`), in t2m/.
    t2m: Option<ChunkWriter>,
    /// Multi-ply T1 joint-stage telemetry records (`--t1-joint-telemetry`), in non-trained t2j/.
    t2j: Option<ChunkWriter>,
    /// [`GenConfig::rooted_keep`]'s variant records, in t2x/, t2y/, t2r/.
    t2x: Option<ChunkWriter>,
    t2y: Option<ChunkWriter>,
    t2r: Option<ChunkWriter>,
    t2v: Option<ChunkWriter>,
    t2l: Vec<ChunkWriter>,
    t2u: Vec<ChunkWriter>,
    t2n: Vec<ChunkWriter>,
    t2p: Vec<ChunkWriter>,
    t2s: Option<ChunkWriter>,
    /// k-th birth CDF records (`kth_cdf`): t2/'s records, with a `.kth` file.
    t2c: Option<ChunkWriter>,
    /// The same with the k-th BEST turns per kid (t2d/).
    t2d: Option<ChunkWriter>,
    /// With `kth_own`: each kid's own descents' turn locations in arrival
    /// order (t2e/).
    t2e: Option<ChunkWriter>,
    kth_head: Option<std::sync::Arc<crate::cdf::CdfHead>>,
    /// Back-filled tier-2 records ([`GenConfig::t2_backfill`]), in t2b/.
    t2b: Option<ChunkWriter>,
    /// Harvested tier-2 records ([`GenConfig::harvest_min`]), in t2h/.
    t2h: Option<ChunkWriter>,
    /// Kid-floor records ([`GenConfig::kid_floor`]), in t2k/.
    t2k: Option<ChunkWriter>,
    t1e: ChunkWriter,
    /// The opening phase: finished openings go here, not into searches.
    collect: Option<Vec<StepState>>,
    /// The search phase: games start from these.
    pool: Option<&'a Mutex<Vec<StepState>>>,
    /// The tier-2 phase's queue `(turn start, node key, node stage, optional TurnSpec witness)`,
    /// and when it stops starting searches.
    rooted_q: Option<&'a Mutex<Vec<RootedGroup>>>,
    /// Grouped rooted pool (by turn start) used by `rooted_phase` for trunk + `T2Cache` locality
    /// and tail work-stealing.
    rooted_pool: Option<&'a RootedPool>,
    /// Twin searches waiting to start, the next node id, and the twin log (`LATTICE_ROOTED_TWIN`).
    twin: Vec<Task>,
    wid: usize,
    twin_n: u64,
    twin_w: Option<std::io::BufWriter<std::fs::File>>,
    deadline: Option<Instant>,
    glog: Option<GameLogs>,
    /// Whether the evaluating model uses `lview_v2` features.
    lview_v2: bool,
    /// Whether this run writes `arb24` (`MLRS`/`MSTA`/`MLA2`/`MLAE`) records.
    arb_data: bool,
    /// Whether this run writes Spell Era Wave 1 `v2` (`s50/k98/d16`) `MSTA`/`MLA2`/`MLAE` records.
    spells_v2: bool,
    /// Normalized roster-mix distribution used by `start_state` when `cfg.arb_roster` is set.
    roster_mix: Vec<(RosterKind, f64)>,
    necro_mix: Vec<(NecroMixRegime, f64)>,
    /// Whether the evaluating model needs the Wave 1 affine `match_equity` wrapper
    /// (`true` for 16-scalar nets, `false` for native 22-scalar multi-point nets).
    use_match_equity: bool,
    /// Buffered `lview` tier-1 root records `(encoded_bytes, mover)` by game `salt`, stamped with `outcome_code` + `z` at game end.
    lv_t1_pending: HashMap<u64, Vec<(Vec<u8>, u8)>>,
    /// [`GenConfig::t1_final`]: each game's searched turn starts (and visits), by the game's salt.
    pending: HashMap<u64, Vec<(StepState, u32)>>,
    /// Shared queue of carried-over games to resume before popping from `pool` (oldest popped first).
    carryover_in: Option<&'a Mutex<Vec<CarriedGame>>>,
    /// Shared collector for active games paused at stop time when `--carryover-out` is enabled.
    carryover_out: Option<&'a Mutex<Vec<CarriedGame>>>,
    /// Number of prior generations each active carried-over game (keyed by `salt`) has crossed.
    carryover_age: HashMap<u64, u16>,
    /// Match turn at which the current board started for each active game (keyed by `salt`;
    /// absent or `0` on board 1, updated to `child.state.base.turn` on multi-point board resets).
    board_start_turn: HashMap<u64, u16>,
    /// [`GenConfig::t1_final`] / [`GenConfig::drain_games`]: stopping -- no new games, the ones in play finish.
    draining: bool,
    /// Hard abort flag set when another worker hits an `Err`, bypassing drain so workers exit at once.
    abort: Option<&'a AtomicBool>,
    /// Shared T1 stop flag (`Arc` from `generate`, checked inside `advance`/`submit_round`).
    stop: Option<Arc<AtomicBool>>,
    /// True only while inside `Worker::run`, guarding `should_stop_t1_now` from firing in
    /// `open_phase` / `rooted_phase`.
    in_t1_run: bool,
    /// Test-only override for `(k, wait, epoch_us, hold_idle)` so unit tests can exercise `t1_batch`
    /// without mutating process-global `OnceLock` env vars.
    #[cfg(test)]
    t1_batch_override: Option<(usize, Duration, u64, bool)>,
    /// Test-only override for `LATTICE_T1_ALL` (`t1_all()`).
    #[cfg(test)]
    t1_all_override: Option<bool>,
    /// Dedicated RNG for variation harvesting so `--var-out` never perturbs game play RNG.
    var_rng: ChaCha8Rng,
    /// Per-worker harvested variations flushed to `var_buf` on exit.
    var_local: Vec<VarRec>,
    /// Shared variation collector across workers when `--var-out` is enabled.
    var_buf: Option<&'a Mutex<Vec<VarRec>>>,
    /// LATGEN_ROOT_DUMP: root children by position, per searched turn (`energy_group`).
    rootdump: Option<std::io::BufWriter<std::fs::File>>,
    /// Reusable flat `(cell, slot)` scratch buffer for `submit_round` (eliminates per-expansion Vecs).
    slots_buf: Vec<(u8, u8)>,
    /// Per-expansion ranges into `slots_buf` for the active `submit_round`.
    slot_ranges: Vec<Range<usize>>,
    /// Reusable declaration `StepState` scratch buffer for energy requests in `submit_round`.
    decls_buf: Vec<StepState>,
    /// Recycled `InFlight` request/index buffers across `submit_round` / `feed` rounds.
    inflight_pool: Vec<InFlightBufs>,
    /// Reusable per-task request filter buffer inside `submit_round`'s CPU-inherit loop.
    kept_buf: Vec<Req>,
    /// Reusable split buffer for `t1_batch` deferral in `submit_round`.
    t1_keep_buf: Vec<(usize, Req)>,
    /// Reusable `state_trunks` flag buffer in `submit_round`.
    state_trunks_buf: Vec<bool>,
    /// Per-turn-start-group carried `ctx_id`-keyed proven-`Infeasible` PCB nogoods (evicted as
    /// soon as the turn-start group finishes; bounded to active rooted slots).
    rooted_group_pcb_ng: HashMap<u64, CarriedPcbNogoods>,
}

/// A worker's explorer logs ([`GenConfig::game_log`]): the games in play,
/// by their salt (it stays with a game from turn to turn), and the files.
struct GameLogs {
    games: std::io::BufWriter<std::fs::File>,
    t2: std::io::BufWriter<std::fs::File>,
    live: HashMap<u64, Vec<serde_json::Value>>,
    t2_seen: u32,
}

impl GameLogs {
    fn new(dir: &Path, w: usize) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let f = |name: String| -> Result<_> {
            Ok(std::io::BufWriter::new(std::fs::File::create(
                dir.join(name),
            )?))
        };
        Ok(Self {
            games: f(format!("w{w:02}.jsonl"))?,
            t2: f(format!("t2_w{w:02}.jsonl"))?,
            live: HashMap::new(),
            t2_seen: 0,
        })
    }
}

/// A tier-2 record for the explorer: the turn start, the commitments made,
/// and per kid its visits and target.
fn t2_json(start: &StepState, r: &T2Record, mean: Option<&T2Record>) -> serde_json::Value {
    let kids: Vec<serde_json::Value> = r
        .kids
        .iter()
        .enumerate()
        .map(|(i, &(cell, slot, n, q, ns))| {
            // `n` / `w_mean`: the policy weights the learner reads (per variable,
            // exp((target - the variable's best) / tau), or descents at tau
            // 0) of the max and mean records.
            let m = mean.and_then(|m| m.kids.get(i));
            serde_json::json!({
                "var": cell,
                "label": r.node.with_next(cell).step_label(slot),
                "n": n,
                "target": (q >= 0.0).then_some(q),
                "w_mean": m.map(|k| k.2),
                "mean": m.and_then(|k| (k.3 >= 0.0).then_some(k.3)),
                "returns": ns,
            })
        })
        .collect();
    serde_json::json!({
        "pos": crate::lattice_ui::board_hex(&start.real_base()),
        "turn": start.base.turn,
        "side": start.real_base().side,
        "commits": r.node.decided_labels(),
        "n": r.n,
        "q": (r.q >= 0.0).then_some(r.q),
        "kids": kids,
    })
}

impl Worker<'_> {
    /// Explorer log: the searched turn at `t1`'s root and the turn picked.
    fn log_turn(&mut self, t1: &Tier1, pick: u32, fast: bool) {
        let Some(g) = self.glog.as_mut() else {
            return;
        };
        let root = &t1.nodes[0];
        let pri = t1.priors(0);
        let mut kids: Vec<(usize, u32)> = root.children.iter().copied().enumerate().collect();
        kids.sort_by_key(|&(_, c)| Reverse(t1.nodes[c as usize].n));
        let label = |c: u32| turn_label_node(&root.state, &t1.nodes[c as usize]);
        let cands: Vec<Value> = kids
            .iter()
            .take(12)
            .map(|&(i, c)| {
                let ch = &t1.nodes[c as usize];
                json!({
                    "label": label(c),
                    "n": ch.n,
                    "q": (ch.n > 0).then(|| ch.q_for_parent()),
                    "prior": pri.get(i),
                    "picked": c == pick,
                    "found": ch.found,
                    "found_visit": ch.found_visit,
                })
            })
            .collect();
        let real = root.state.real_base();
        let mut e = json!({
            "pos": board_hex(&real),
            "turn": real.turn,
            "side": real.side,
            "visits": root.n,
            "kids": root.children.len(),
            "value": t1.root_value(),
            "cands": cands,
            "picked": label(pick),
            "picked_n": t1.nodes[pick as usize].n,
        });
        if fast {
            e["fast"] = true.into();
        }
        g.live.entry(root.state.salt).or_default().push(e);
    }

    /// Explorer log: the turn played in game `salt` (and the anchored
    /// search it came from).
    fn log_played(&mut self, salt: u64, played: String, anchor: Option<serde_json::Value>) {
        let Some(g) = self.glog.as_mut() else {
            return;
        };
        if let Some(e) = g.live.get_mut(&salt).and_then(|t| t.last_mut()) {
            e["played"] = played.into();
            if let Some(a) = anchor {
                e["anchor"] = a;
            }
        }
    }

    /// Explorer log: game `salt` ended with the turn from `from` to `last`
    /// (or at `last` itself); write it out.
    fn log_end(&mut self, salt: u64, from: Option<&StepState>, last: &StepState) -> Result<()> {
        let Some(g) = self.glog.as_mut() else {
            return Ok(());
        };
        let Some(turns) = g.live.remove(&salt) else {
            return Ok(());
        };
        let mut real = last.real_base();
        if real.winner == 0 && !last.is_terminal() {
            if let Ok(end) = necro_kill(last) {
                let er = end.real_base();
                if er.winner != 0 {
                    real = er;
                }
            }
        }
        if real.winner == 0 {
            if let Some(p) = from.and_then(|f| post_position(f, last)) {
                real = p;
            }
        }
        let line = json!({
            "final": board_hex(&real),
            "final_turn": real.turn,
            "winner": real.winner,
            "turns": turns,
        });
        writeln!(g.games, "{line}")?;
        Ok(())
    }

    /// Write the explorer logs' unfinished games (marked) and flush.
    fn flush_logs(&mut self) -> Result<()> {
        let Some(g) = self.glog.as_mut() else {
            return Ok(());
        };
        use std::io::Write;
        for (_, turns) in g.live.drain() {
            if turns.is_empty() {
                continue;
            }
            let line = serde_json::json!({ "unfinished": true, "winner": 0, "turns": turns });
            writeln!(g.games, "{line}")?;
        }
        g.games.flush()?;
        g.t2.flush()?;
        Ok(())
    }

    /// Draw `points_to_win` for a new game from `cfg.mp_probs` (or `cfg.points_to_win`).
    fn sample_points_to_win(&mut self) -> u8 {
        if self.cfg.mp_probs.is_empty() {
            return self.cfg.points_to_win.max(1);
        }
        let total: f64 = self.cfg.mp_probs.iter().map(|&(_, w)| w).sum();
        let mut r = self.rng.gen::<f64>() * total;
        for &(ptw, w) in &self.cfg.mp_probs {
            if r < w {
                return ptw.max(1);
            }
            r -= w;
        }
        self.cfg
            .mp_probs
            .last()
            .map_or(self.cfg.points_to_win, |&(ptw, _)| ptw)
            .max(1)
    }

    /// A new game's start position with handicap `h`; with `random_start_parity`, half of them start at turn 1
    /// (the game one turn shorter), so turns left no longer tells which seat moves.
    fn start_state(&mut self, h: i16, salt: u64) -> StepState {
        let mut s = if !STANDARD_MAPS.is_empty()
            && self.cfg.std_map_frac > 0.0
            && (self.cfg.std_map_frac >= 1.0 || self.rng.gen::<f64>() < self.cfg.std_map_frac)
        {
            let m = pick_standard_map(&mut self.rng);
            MinionsState::with_map_and_bid(h, m.graveyards, m.water)
        } else if self.cfg.random_map_frac > 0.0
            && (self.cfg.random_map_frac >= 1.0
                || self.rng.gen::<f64>() < self.cfg.random_map_frac)
        {
            let with_water = self.cfg.water_frac > 0.0
                && (self.cfg.water_frac >= 1.0 || self.rng.gen::<f64>() < self.cfg.water_frac);
            let (gy, water) = generate_random_map(&mut self.rng, with_water);
            MinionsState::with_map_and_bid(h, gy, water)
        } else {
            MinionsState::with_bid(h)
        };
        if self.cfg.arb_roster {
            let mut u = self.rng.gen::<f64>();
            let mut kind = RosterKind::Random;
            for &(k, w) in &self.roster_mix {
                if u < w {
                    kind = k;
                    break;
                }
                u -= w;
            }
            let (roster, avail) = sample_roster_for_wave(&mut self.rng, kind, self.cfg.spells_wave);
            s = s.with_roster(roster, avail);
        }
        if !self.necro_mix.is_empty() {
            let necros =
                sample_necro_mix_for_wave(&mut self.rng, &self.necro_mix, self.cfg.spells_wave);
            s = s.with_necros(necros);
        }
        s.adv_necro_sel = self.cfg.adv_necro_sel;
        if self.cfg.spells_wave >= 1 {
            let sp_seed: u64 = self.rng.gen();
            s = s.with_spells_wave(self.cfg.spells_wave, sp_seed);
        }
        if self.cfg.necro_used_sample_prob > 0.0
            && !s.has_basic_necros()
            && self.rng.gen::<f64>() < self.cfg.necro_used_sample_prob
        {
            let u0 = sample_necros_used_subset_for_wave(&mut self.rng, self.cfg.spells_wave);
            let u1 = sample_necros_used_subset_for_wave(&mut self.rng, self.cfg.spells_wave);
            s = s.with_necros_used([u0, u1]);
        }
        if self.cfg.random_start_parity && self.rng.gen::<bool>() {
            s.turn = 1;
            s.spawn_locked = false;
            s.prime_nw_hist();
        }
        s.points_to_win = self.sample_points_to_win();
        // Start with `turn_cap = 0` during opening play so openings never prematurely adjudicate;
        // `stamp_opening_cap` stamps the real opening-invariant cap once the opening completes.
        s.turn_cap = 0;
        StepState::begin(&s, salt)
    }

    /// Direct post-reset `Stage::PickNecro` start (`--necro-pick-start-prob`): fresh post-reset
    /// board (`necros = [NECRO_BASIC; 2]`, `adv_necro_sel = true`, `necro_pick_pending = [true, true]`,
    /// `spawn_locked = true`), realistic carried-over money, non-terminal post-reset scores,
    /// and random proper `necros_used` subsets (`!= 0x3F`).
    fn sample_necro_pick_start(&mut self, salt: u64) -> StepState {
        let h = self.handicap();
        let mut s = if !STANDARD_MAPS.is_empty()
            && self.cfg.std_map_frac > 0.0
            && (self.cfg.std_map_frac >= 1.0 || self.rng.gen::<f64>() < self.cfg.std_map_frac)
        {
            let m = pick_standard_map(&mut self.rng);
            MinionsState::with_map_and_bid(h, m.graveyards, m.water)
        } else if self.cfg.random_map_frac > 0.0
            && (self.cfg.random_map_frac >= 1.0
                || self.rng.gen::<f64>() < self.cfg.random_map_frac)
        {
            let with_water = self.cfg.water_frac > 0.0
                && (self.cfg.water_frac >= 1.0 || self.rng.gen::<f64>() < self.cfg.water_frac);
            let (gy, water) = generate_random_map(&mut self.rng, with_water);
            MinionsState::with_map_and_bid(h, gy, water)
        } else {
            MinionsState::with_bid(h)
        };
        if self.cfg.arb_roster {
            let mut u = self.rng.gen::<f64>();
            let mut kind = RosterKind::Random;
            for &(k, w) in &self.roster_mix {
                if u < w {
                    kind = k;
                    break;
                }
                u -= w;
            }
            let (roster, avail) = sample_roster_for_wave(&mut self.rng, kind, self.cfg.spells_wave);
            s = s.with_roster(roster, avail);
        }
        // Sample realistic carried-over money pool on top of the bid differential.
        let carry_gold = self.rng.gen_range(0u16..=6);
        s.money[0] = s.money[0].saturating_add(carry_gold);
        s.money[1] = s.money[1].saturating_add(carry_gold);
        // Sample `points_to_win >= 2` from `mp_probs` if present, else uniform in `{2, 3}`.
        let mp_ge2: Vec<(u8, f64)> = self
            .cfg
            .mp_probs
            .iter()
            .copied()
            .filter(|&(ptw, w)| ptw >= 2 && w > 0.0)
            .collect();
        let ptw = if !mp_ge2.is_empty() {
            let total: f64 = mp_ge2.iter().map(|&(_, w)| w).sum();
            let mut r = self.rng.gen::<f64>() * total;
            let mut chosen = mp_ge2.last().unwrap().0;
            for &(p, w) in &mp_ge2 {
                if r < w {
                    chosen = p;
                    break;
                }
                r -= w;
            }
            chosen
        } else if self.cfg.points_to_win >= 2 {
            self.cfg.points_to_win
        } else if self.rng.gen::<bool>() {
            2
        } else {
            3
        };
        s.points_to_win = ptw;
        let mut score_pairs: Vec<[u8; 2]> = Vec::new();
        for a in 0..ptw {
            for b in 0..ptw {
                if a + b >= 1 {
                    score_pairs.push([a, b]);
                }
            }
        }
        s.scores = score_pairs[self.rng.gen_range(0..score_pairs.len())];
        if self.cfg.spells_wave >= 1 {
            let sp_seed: u64 = self.rng.gen();
            s = s.with_spells_wave(self.cfg.spells_wave, sp_seed);
        }
        let u0 = sample_necros_used_subset_for_wave(&mut self.rng, self.cfg.spells_wave);
        let u1 = sample_necros_used_subset_for_wave(&mut self.rng, self.cfg.spells_wave);
        s = s
            .with_adv_necro_sel(true)
            .with_necro_pick_pending([true, true])
            .with_necros_used([u0, u1]);
        s.spawn_locked = true;
        s.turn = 0;
        s.turn_cap = 0;
        s.prime_nw_hist();
        StepState::begin(&s, salt)
    }

    /// Stamp the opening-invariant `turn_cap` (`0` = no cap; else `real.turn + cfg.turn_cap * points_to_win`)
    /// on a freshly opened position right before `EvenBid` / game search starts.
    fn stamp_opening_cap(&self, s: StepState) -> StepState {
        let mut real = s.real_base();
        real.turn_cap = if self.cfg.turn_cap == 0 {
            0
        } else {
            real.turn.saturating_add(
                self.cfg
                    .turn_cap
                    .saturating_mul(u16::from(real.points_to_win.max(1))),
            )
        };
        StepState::begin(&real, s.salt)
    }

    #[inline]
    fn curriculum_cap(&self) -> u32 {
        u32::from(if self.cfg.turn_cap == 0 {
            MAX_TURNS
        } else {
            self.cfg.turn_cap
        })
    }

    /// A new game's handicap: drawn from `handicap_range`, `random_handicap`, or the fixed/net bid.
    fn handicap(&mut self) -> i16 {
        if let Some((lo, hi)) = self.cfg.handicap_range {
            let lo = lo.clamp(BID_MIN, BID_MAX);
            let hi = hi.clamp(lo, BID_MAX);
            self.rng.gen_range(lo..=hi)
        } else if self.cfg.random_handicap {
            // Normal around the even point, rounded and clipped to the bid
            // range: 3 and 4 dollars ~38% each, 2 and 5 ~12% each.
            let x = Normal::new(HANDICAP_MEAN, self.cfg.handicap_std)
                .unwrap()
                .sample(&mut self.rng);
            (x.round() as i16).clamp(BID_MIN, BID_MAX)
        } else {
            self.bid
        }
    }

    fn fresh_salt(&mut self) -> u64 {
        loop {
            let salt: u64 = self.rng.gen();
            let taken = self.lv_t1_pending.contains_key(&salt)
                || self.pending.contains_key(&salt)
                || self.carryover_age.contains_key(&salt)
                || self.board_start_turn.contains_key(&salt)
                || self.glog.as_ref().is_some_and(|g| g.live.contains_key(&salt));
            if !taken {
                return salt;
            }
        }
    }

    fn resume_carried(&mut self, cg: CarriedGame) -> Result<Task> {
        let real = Minions::decode_state(&cg.state)?;
        let s = StepState::begin(&real, cg.salt);
        let pending_n = cg.pending_records() as u64;
        if !cg.lv_pending.is_empty() {
            self.lv_t1_pending.insert(cg.salt, cg.lv_pending);
        }
        if !cg.final_pending.is_empty() {
            let mut v = Vec::with_capacity(cg.final_pending.len());
            for (st_bytes, visits) in cg.final_pending {
                let r = Minions::decode_state(&st_bytes)?;
                v.push((StepState::begin(&r, cg.salt), visits));
            }
            self.pending.insert(cg.salt, v);
        }
        if !cg.glog_turns.is_empty() {
            if let Some(g) = self.glog.as_mut() {
                g.live.insert(cg.salt, cg.glog_turns);
            }
        }
        self.carryover_age.insert(cg.salt, cg.gens_carried);
        if cg.board_start_turn > 0 {
            self.board_start_turn.insert(cg.salt, cg.board_start_turn);
        }
        self.c.carryover_in_games.fetch_add(1, Relaxed);
        self.c.carryover_in_records.fetch_add(pending_n, Relaxed);
        Ok(self.search(s, None))
    }

    fn pause_active_games(&mut self, groups: &mut [Group], co_buf: &Mutex<Vec<CarriedGame>>) {
        let mut paused = Vec::new();
        let mut paused_recs = 0u64;
        for grp in groups.iter_mut() {
            for task in grp.tasks.drain(..) {
                if let Task::Search {
                    t1,
                    real_state,
                    rank: None,
                    ..
                } = task
                {
                    // Intentionally discard the partial `Tier1` tree (even under `--keep-tree`)
                    // without calling `record_interior_skip`: unlike a PCR fast turn (which plays
                    // a move and leaves `S_{t+1}` behind), pause does NOT advance the game — the
                    // next gen resumes at `S_{t+1}` with a full fresh `n1` search on the new net,
                    // so rescuing aborted `S_{t+2}` children here would emit cross-gen duplicates.
                    let st = &t1.nodes[0].state;
                    let salt = st.salt;
                    let real = real_state.unwrap_or_else(|| st.real_base());
                    if real.winner != 0 || real.at_turn_cap() {
                        continue;
                    }
                    let lv_pending = self.lv_t1_pending.remove(&salt).unwrap_or_default();
                    let final_pending: Vec<(Vec<u8>, u32)> = self
                        .pending
                        .remove(&salt)
                        .unwrap_or_default()
                        .into_iter()
                        .map(|(s, n)| (Minions::encode_state(&s.real_base()), n))
                        .collect();
                    let glog_turns = self
                        .glog
                        .as_mut()
                        .and_then(|g| g.live.remove(&salt))
                        .unwrap_or_default();
                    let gens_carried = self
                        .carryover_age
                        .remove(&salt)
                        .unwrap_or(0)
                        .saturating_add(1);
                    let board_start_turn = self.board_start_turn.remove(&salt).unwrap_or(0);
                    paused_recs += (lv_pending.len() + final_pending.len()) as u64;
                    paused.push(CarriedGame {
                        salt,
                        gens_carried,
                        board_start_turn,
                        state: Minions::encode_state(&real),
                        lv_pending,
                        final_pending,
                        glog_turns,
                    });
                }
            }
        }
        debug_assert!(
            self.lv_t1_pending.is_empty(),
            "orphan lv_t1_pending entries left after pausing active games"
        );
        debug_assert!(
            self.pending.is_empty(),
            "orphan t1_final pending entries left after pausing active games"
        );
        self.c
            .carryover_out_games
            .fetch_add(paused.len() as u64, Relaxed);
        self.c
            .carryover_out_records
            .fetch_add(paused_recs, Relaxed);
        if !paused.is_empty() {
            co_buf.lock().unwrap().append(&mut paused);
        }
    }

    fn new_game(&mut self) -> Result<Task> {
        if self.collect.is_none() {
            if let Some(cg) = self.carryover_in.and_then(|q| q.lock().unwrap().pop()) {
                return self.resume_carried(cg);
            }
        }
        if self.cfg.from_start && self.collect.is_none() {
            self.c.games.fetch_add(1, Relaxed);
            if self.cfg.necro_pick_start_prob > 0.0
                && self.rng.gen::<f64>() < self.cfg.necro_pick_start_prob
            {
                let salt = self.fresh_salt();
                let s = self.sample_necro_pick_start(salt);
                return self.start(s, 0);
            }
            if self.cfg.open_even_bid_frac > 0.0
                && self.rng.gen::<f64>() < self.cfg.open_even_bid_frac
            {
                return self.start_even_bid_rolled();
            }
            let salt = self.fresh_salt();
            let h = self.handicap();
            let s = self.start_state(h, salt);
            return self.start(s, 0);
        }
        if self.collect.is_none() {
            self.c.games.fetch_add(1, Relaxed);
            if self.cfg.necro_pick_start_prob > 0.0
                && self.rng.gen::<f64>() < self.cfg.necro_pick_start_prob
            {
                let salt = self.fresh_salt();
                let s = self.sample_necro_pick_start(salt);
                return self.start(s, 0);
            }
            if let Some(mut s) = self.pool.and_then(|p| p.lock().unwrap().pop()) {
                if self.lv_t1_pending.contains_key(&s.salt)
                    || self.pending.contains_key(&s.salt)
                    || self.carryover_age.contains_key(&s.salt)
                    || self.board_start_turn.contains_key(&s.salt)
                    || self.glog.as_ref().is_some_and(|g| g.live.contains_key(&s.salt))
                {
                    s.salt = self.fresh_salt();
                }
                self.c.pooled.fetch_add(1, Relaxed);
                return Ok(self.search(s, None));
            }
        }
        if self.cfg.open_even_bid_frac > 0.0
            && self.rng.gen::<f64>() < self.cfg.open_even_bid_frac
        {
            return self.start_even_bid_rolled();
        }
        let salt = self.fresh_salt();
        let h = self.handicap();
        let s = self.start_state(h, salt);
        let cap_u32 = self.curriculum_cap();
        if self.cfg.open_turns_median > 0.0 {
            let max = cap_u32.saturating_sub(2).max(1);
            let k = if self.cfg.open_turns_zero_frac > 0.0 && self.rng.gen::<f64>() < self.cfg.open_turns_zero_frac {
                0
            } else if self.cfg.open_turns_spread > 0.0 {
                let c = self.cfg.open_turns_median.round() as i64;
                let p = 1.0 - 0.5f64.powf(1.0 / self.cfg.open_turns_spread.max(0.5));
                loop {
                    let mut g = 0i64;
                    while g < 1000 && self.rng.gen::<f64>() >= p {
                        g += 1;
                    }
                    let d = if self.rng.gen::<bool>() { c + g } else { c - g };
                    if (1..=i64::from(max)).contains(&d) {
                        break d as u32;
                    }
                }
            } else {
                geometric_median(&mut self.rng, self.cfg.open_turns_median, max)
            };
            return self.start(s, k);
        }
        if self.cfg.start_turn_max > 0 {
            let hi = self
                .cfg
                .start_turn_max
                .min(cap_u32.saturating_sub(2));
            // With even openings, at least one turn: a 0-turn opening skips
            // the evenness check, so it flooded the pool (~13% of it was the
            // initial position at a 28-turn range; 2026-10-11).
            let lo = u32::from(self.cfg.even_open_tau > 0.0).min(hi);
            let k = self.rng.gen_range(lo..=hi);
            return self.start(s, k);
        }
        if self.cfg.start_turn_mean > 0.0 {
            let q = truncated_geometric_q(self.cfg.start_turn_mean, cap_u32);
            let k = loop {
                let mut k = 0u32;
                while self.rng.gen::<f64>() < q {
                    k += 1;
                }
                if k < cap_u32 {
                    break k;
                }
            };
            return self.start(s, k);
        }
        // P(G <= g) = 1 - (1 - p)^g: a median of m needs (1 - p)^m = 1/2.
        let p = if self.cfg.from_end_median > 0.0 {
            1.0 - 0.5f64.powf(1.0 / self.cfg.from_end_median.max(1.0))
        } else {
            1.0 / self.cfg.from_end_mean.max(1.0)
        };
        let mut g = 1u32;
        while g < 1000 && self.rng.gen::<f64>() >= p {
            g += 1;
        }
        let k = cap_u32.saturating_sub(g);
        self.start(s, k)
    }

    /// With `turns_left_median`: the opening's end position with L turns left (its counter `cap - L`), L drawn
    /// afresh, whatever the board's depth: a position is defined by the turns left. The side to move's parity is kept
    /// (moving L by one if needed, never to 0 left or to turn 0, which has no spawn phase).
    fn relabel(&mut self, s: StepState) -> StepState {
        if self.cfg.turns_left_median <= 0.0 || self.cfg.open_turns_median <= 0.0 {
            return self.stamp_opening_cap(s);
        }
        let cap = self.curriculum_cap();
        let left = geometric_median(&mut self.rng, self.cfg.turns_left_median, cap - 1);
        let mut real = if s.flipped { s.base.rotated() } else { s.base.state.clone() };
        let mut t = cap - left;
        if (t + u32::from(real.turn)) % 2 == 1 {
            // Up or down a turn at random (2026-11-13: always down skewed the turns left, 1 -> 2 had twice its share).
            let up = t + 1 < cap && (t <= 1 || self.rng.gen::<bool>());
            t = if up { t + 1 } else { t - 1 };
        }
        real.turn = t as u16;
        real.spawn_locked = real.turn == 0;
        real.turn_cap = self
            .cfg
            .turn_cap
            .saturating_mul(u16::from(real.points_to_win.max(1)));
        StepState::begin(&real, s.salt)
    }

    /// With `open_money_jitter` J: `s` with d extra dollars for one side, d uniform on -J..=J (positive: side 0),
    /// its adjudication window (net-worth differences, side 0 minus side 1) shifted by d to match.
    /// Guarded off when `handicap_range` is set so `(0, min..=max)` starts never get turned into `(1, 3)` / `(0, 4)`.
    fn jitter_money(&mut self, s: StepState) -> StepState {
        let j = i32::from(self.cfg.open_money_jitter);
        if j == 0 || self.cfg.handicap_range.is_some() {
            return s;
        }
        let d = self.rng.gen_range(-j..=j);
        if d == 0 {
            return s;
        }
        let mut real = if s.flipped { s.base.rotated() } else { s.base.state.clone() };
        let side = usize::from(d < 0);
        real.money[side] = real.money[side].saturating_add(d.unsigned_abs() as u16);
        for h in real.nw_hist.iter_mut() {
            *h = h.saturating_add(d as i16);
        }
        StepState::begin(&real, s.salt)
    }

    /// [`GenConfig::t1_final`]: game `salt` ended with value `v` for the mover of `last`; its searched turn starts
    /// get that result, each for its own mover.
    fn finish_pending(
        &mut self,
        salt: u64,
        from: Option<&StepState>,
        last: &StepState,
        v: f32,
    ) -> Result<()> {
        let Some(recs) = self.pending.remove(&salt) else {
            return Ok(());
        };
        let (winner, end_turn) = terminal_winner_turn(from, last, Some(v));
        let mut rec = Vec::new();
        for (s, n) in recs {
            let z = if s.flipped != last.flipped { 1.0 - v } else { v };
            let code = outcome_code(u8::from(s.flipped), winner, s.base.virtual_turn(), end_turn);
            let zo = outcome_z(code);
            rec.clear();
            if self.arb_data {
                let (mlrs_entry, side) = canonical_roster_entry(&s);
                let ridx = self.t1w.intern_roster(mlrs_entry)?;
                let turn_in = arb_turn_inputs(&s.base);
                encode_msta_record(
                    ridx,
                    side,
                    stage_code(s.stage),
                    n,
                    s.base.virtual_turn(),
                    code,
                    z,
                    zo,
                    &turn_in,
                    &mut rec,
                );
            } else if self.cfg.lview {
                encode_turn_lv(&s, z, zo, code, n, self.lview_v2, &mut rec);
            } else {
                encode_record(&s.view(), z, 0.0, n, &mut rec);
                rec[OUTCOME_AT..OUTCOME_AT + 2].copy_from_slice(&code.to_le_bytes());
            }
            self.t1w.buf.extend_from_slice(&rec);
            self.t1w.added()?;
            self.c.final_records.fetch_add(1, Relaxed);
        }
        self.c.final_games.fetch_add(1, Relaxed);
        Ok(())
    }

    fn push_lv_t1_pending(&mut self, s: &StepState, target: f32, visits: u32) {
        let mut rec = Vec::new();
        if self.arb_data {
            let (mlrs_entry, side) = canonical_roster_entry(s);
            let turn_in = arb_turn_inputs(&s.base);
            if self.spells_v2 {
                rec.reserve(MSTA_PENDING_BYTES_V2);
                encode_msta_record_v2(
                    0,
                    side,
                    stage_code(s.stage),
                    visits,
                    s.base.virtual_turn(),
                    0,
                    target,
                    0.0,
                    &turn_in,
                    &mut rec,
                );
                rec.extend_from_slice(&mlrs_entry);
                debug_assert_eq!(rec.len(), MSTA_PENDING_BYTES_V2);
            } else {
                rec.reserve(MSTA_PENDING_BYTES);
                encode_msta_record(
                    0,
                    side,
                    stage_code(s.stage),
                    visits,
                    s.base.virtual_turn(),
                    0,
                    target,
                    0.0,
                    &turn_in,
                    &mut rec,
                );
                rec.extend_from_slice(&mlrs_entry);
                debug_assert_eq!(rec.len(), MSTA_PENDING_BYTES);
            }
        } else {
            encode_turn_lv(s, target, 0.0, 0, visits, self.lview_v2, &mut rec);
        }
        self.lv_t1_pending
            .entry(s.salt)
            .or_default()
            .push((rec, u8::from(s.flipped)));
    }

    fn push_t1_direct(&mut self, s: &StepState, target: f32, visits: u32) -> Result<()> {
        let mut rec = Vec::new();
        if self.arb_data {
            let (mlrs_entry, side) = canonical_roster_entry(s);
            let ridx = self.t1w.intern_roster(mlrs_entry)?;
            let turn_in = arb_turn_inputs(&s.base);
            if self.spells_v2 {
                encode_msta_record_v2(
                    ridx,
                    side,
                    stage_code(s.stage),
                    visits,
                    s.base.virtual_turn(),
                    0,
                    target,
                    0.0,
                    &turn_in,
                    &mut rec,
                );
            } else {
                encode_msta_record(
                    ridx,
                    side,
                    stage_code(s.stage),
                    visits,
                    s.base.virtual_turn(),
                    0,
                    target,
                    0.0,
                    &turn_in,
                    &mut rec,
                );
            }
        } else if self.cfg.lview {
            encode_turn_lv(s, target, 0.0, 0, visits, self.lview_v2, &mut rec);
        } else {
            encode_record(&s.view(), target, 0.0, visits, &mut rec);
        }
        self.t1w.buf.extend_from_slice(&rec);
        self.t1w.added()
    }

    fn finish_lv_t1(&mut self, salt: u64, winner: u8, end_turn: u16) -> Result<()> {
        let Some(recs) = self.lv_t1_pending.remove(&salt) else {
            return Ok(());
        };
        let n = recs.len() as u64;
        if winner != 0 {
            self.c.t1_outcomes_labeled.fetch_add(n, Relaxed);
        } else {
            self.c.t1_outcomes_unlabeled.fetch_add(n, Relaxed);
        }
        let (msta_bytes, pend_bytes) = if self.spells_v2 {
            (MSTA_REC_BYTES_V2, MSTA_PENDING_BYTES_V2)
        } else {
            (MSTA_REC_BYTES, MSTA_PENDING_BYTES)
        };
        for (mut rec, mover) in recs {
            if self.arb_data {
                debug_assert_eq!(rec.len(), pend_bytes);
                let turn = u16::from_le_bytes([rec[6], rec[7]]);
                let code = outcome_code(mover, winner, turn, end_turn);
                let z = outcome_z(code);
                let mut mlrs_entry = [0u8; MLRS_REC_BYTES];
                mlrs_entry.copy_from_slice(&rec[msta_bytes..pend_bytes]);
                let ridx = self.t1w.intern_roster(mlrs_entry)?;
                rec[0..2].copy_from_slice(&ridx.to_le_bytes());
                rec[8..10].copy_from_slice(&code.to_le_bytes());
                rec[16..20].copy_from_slice(&z.to_le_bytes());
                self.t1w.buf.extend_from_slice(&rec[..msta_bytes]);
                self.t1w.added()?;
            } else {
                let turn = u16::from_le_bytes([rec[12], rec[13]]);
                let code = outcome_code(mover, winner, turn, end_turn);
                let z = outcome_z(code);
                rec[8..12].copy_from_slice(&z.to_le_bytes());
                rec[OUTCOME_AT..OUTCOME_AT + 2].copy_from_slice(&code.to_le_bytes());
                self.t1w.buf.extend_from_slice(&rec);
                self.t1w.added()?;
            }
        }
        Ok(())
    }

    fn flush_unfinished_lv_t1(&mut self) -> Result<()> {
        let mut salts: Vec<u64> = self.lv_t1_pending.keys().copied().collect();
        salts.sort_unstable();
        for salt in salts {
            self.finish_lv_t1(salt, 0, 0)?;
        }
        Ok(())
    }

    /// The next game, or none once draining ([`GenConfig::t1_final`] / [`GenConfig::drain_games`]).
    fn fresh(&mut self) -> Result<Vec<Task>> {
        if self.draining {
            if self.carryover_out.is_none() {
                if let Some(cg) = self.carryover_in.and_then(|q| q.lock().unwrap().pop()) {
                    return Ok(vec![self.resume_carried(cg)?]);
                }
            }
            return Ok(Vec::new());
        }
        Ok(vec![self.new_game()?])
    }

    /// A game at the start position `s` after `k` opening turns.
    fn start(&mut self, s: StepState, k: u32) -> Result<Task> {
        if k == 0 {
            let s = self.stamp_opening_cap(s);
            let s = self.jitter_money(s);
            if let Some(out) = self.collect.as_mut() {
                out.push(s);
                return self.new_game();
            }
            return Ok(self.search(s, None));
        }
        let mut lat = Lattice::new(s)?;
        // Bounded 10k-node rooted lattices cap eviction at level 1 (dead / never-visited / closed
        // nodes only) so global `LATTICE_EVICT=3` never causes evict-then-rebuild `ensure_state`
        // churn on open active inner nodes during `make_child`.
        lat.set_max_evict_level(1);
        lat.use_match_equity = self.use_match_equity;
        Ok(Task::Opening {
            lat,
            at: 0,
            left: k,
            v: 0.5,
            even_bid: None,
        })
    }

    /// Build an async `Task::EvenBid` binary search for `s` (matching `stepsp::lattice_even_bid`).
    fn make_even_bid_task(s: &StepState, screen: EvenBidScreen) -> Task {
        let base = s.real_base();
        let target = even_bid_target(base.side);
        let lo = -EVEN_BID_MAX;
        let hi = EVEN_BID_MAX;
        let probe_state = StepState::begin(&with_money_bid(&base, lo), s.salt);
        Task::EvenBid {
            base,
            salt: s.salt,
            target,
            lo,
            hi,
            v_lo: None,
            v_hi: None,
            probe_x: lo,
            probe_state,
            probe_val: None,
            probe_pending: false,
            screen,
        }
    }

    /// Roll Turn-0 (`open_even_bid_zero_frac`: `h = 0`, `open_turns = 0`, `baseline = 3`) vs
    /// N-turn (`h = handicap()`, `open_turns = open_even_bid_turns`, `baseline = 0`) even-bid start.
    fn start_even_bid_rolled(&mut self) -> Result<Task> {
        let is_zero = self.cfg.open_even_bid_zero_frac > 0.0
            && self.rng.gen::<f64>() < self.cfg.open_even_bid_zero_frac;
        let (h, open_turns, baseline) = if is_zero {
            (0i16, 0u32, 3i16)
        } else {
            (self.handicap(), self.cfg.open_even_bid_turns, 0i16)
        };
        let salt = self.fresh_salt();
        let s = self.start_state(h, salt);
        let screen = EvenBidScreen {
            attempt: 0,
            baseline,
            open_turns,
            best: None,
        };
        self.start_even_bid(s, open_turns, screen)
    }

    /// A game that plays `k` ordinal-sampled opening turns and then applies async `Task::EvenBid`.
    fn start_even_bid(&mut self, s: StepState, k: u32, screen: EvenBidScreen) -> Result<Task> {
        if k == 0 {
            let s = self.stamp_opening_cap(s);
            return Ok(Self::make_even_bid_task(&s, screen));
        }
        let mut lat = Lattice::new(s)?;
        // Bounded 10k-node rooted lattices cap eviction at level 1 (dead / never-visited / closed
        // nodes only) so global `LATTICE_EVICT=3` never causes evict-then-rebuild `ensure_state`
        // churn on open active inner nodes during `make_child`.
        lat.set_max_evict_level(1);
        lat.use_match_equity = self.use_match_equity;
        Ok(Task::Opening {
            lat,
            at: 0,
            left: k,
            v: 0.5,
            even_bid: Some(screen),
        })
    }

    /// Self-play `T1Params`: enables `fv2_root_energy` because `record_turn` records `t1.root_value()`
    /// (`nodes[0].pm`) and `t1e` root child `ne()` weights.
    fn t1_params(&self) -> T1Params {
        let mut p = self.cfg.t1.clone();
        p.fv2_root_energy = true;
        p.spells_det_k = if self.cfg.spells_wave >= 1 && p.c_ch1 == 0.0 {
            self.cfg.spells_det_k.max(1)
        } else {
            1
        };
        if self.cfg.keep_tree_protect_top > 0 {
            p.keep_tree_protect_top = self.cfg.keep_tree_protect_top;
        }
        if self.cfg.end_dur_mutant && self.cfg.spells_wave >= 1 {
            p.end_dur_mutant = true;
        }
        p
    }

    /// Whether KataGo playout-cap randomization is enabled for this worker.
    #[inline]
    fn pcr_active(&self) -> bool {
        !self.cfg.deep_game
            && !self.cfg.stepwise
            && !self.cfg.anchor
            && self.cfg.pcr_prob < 1.0
            && self.cfg.pcr_n1 > 0
            && self.cfg.pcr_n1 < self.cfg.n1
    }

    /// Deterministic per-(seed, game salt, turn, side) draw for PCR full vs fast turn.
    fn pcr_draw_full(&self, s: &StepState) -> bool {
        if s.stage == Stage::PickNecro || !self.pcr_active() {
            return true;
        }
        let mut x = self
            .cfg
            .seed
            .wrapping_add(0x9E37_79B9_7F4A_7C15)
            ^ s.salt.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ ((u64::from(s.base.state.turn) << 1) | u64::from(s.flipped))
                .wrapping_mul(0x94D0_49BB_1331_11EB);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        let u = ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        u < f64::from(self.cfg.pcr_prob.clamp(0.0, 1.0))
    }

    /// Full-turn Tier-1 visit target for a turn at `turn`, applying the
    /// early-turn visit boost (`t1_early_n1` for `turn < t1_early_turns`) when enabled.
    #[inline]
    fn full_turn_n1(&self, turn: u16) -> u32 {
        if !self.cfg.deep_game
            && self.cfg.t1_early_n1 > 0
            && u32::from(turn) < self.cfg.t1_early_turns
        {
            self.cfg.t1_early_n1
        } else {
            self.cfg.n1
        }
    }

    /// Visit budget for a normal (non-stepwise, non-rank) turn at `turn`.
    #[inline]
    fn turn_budget(&self, full_turn: bool, turn: u16) -> u32 {
        if full_turn || !self.pcr_active() {
            self.full_turn_n1(turn)
        } else {
            self.cfg.pcr_n1
        }
    }

    fn search(&mut self, s: StepState, mut lat: Option<Box<Lattice>>) -> Task {
        let (real_state, mut s, root_worlds) = if s.base.spells_enabled {
            let real = s.real_base();
            let det_seed: u64 = self.rng.gen();
            let use_pw_chance = self.cfg.t1.c_ch1 > 0.0;
            let k = self.cfg.spells_det_k.max(1);
            if !use_pw_chance && k > 1 {
                let canon = real.canonical();
                let worlds = canon.sample_spell_worlds(k, det_seed);
                let det_canon = canon.with_spell_cold(&worlds[0]);
                let det_real = if real.side == 1 {
                    det_canon.rotated()
                } else {
                    det_canon
                };
                let det_step = StepState::begin_after(&det_real, s.salt, *s.done());
                lat = None;
                (Some(real), det_step, worlds)
            } else {
                let det_real = real.determinize_for_mover(det_seed);
                let det_step = StepState::begin_after(&det_real, s.salt, *s.done());
                lat = None;
                (Some(real), det_step, Vec::new())
            }
        } else {
            (None, s, Vec::new())
        };
        let new_root_turn = s.base.turn;
        s.root_turn = new_root_turn;
        if let Some(l) = lat.as_mut() {
            l.set_root_turn(new_root_turn);
        }
        let full_turn = self.pcr_draw_full(&s);
        let mut t1 = Tier1::new(s, self.t1_params());
        if !root_worlds.is_empty() {
            t1.set_root_spell_worlds(root_worlds);
        }
        t1.set_use_match_equity(self.use_match_equity);
        // A lattice with taken turns (`--t2-take`) would hide the turns the
        // played child had found from the new root, which does not inherit
        // its children: start afresh. (The rooted records' paths to the
        // played turn's sink under `--t2-take` are not checked yet.)
        t1.nodes[0].lattice = lat.filter(|l| !l.taken_any()).map(|mut l| {
            l.use_match_equity = self.use_match_equity;
            l
        });
        Task::Search {
            t1,
            real_state,
            started: 0,
            vis: Vec::new(),
            step: 0,
            recorded: NONE,
            cur: 0,
            trail: Vec::new(),
            rank: None,
            full_turn,
            decided: DecidedState::Pending,
        }
    }

    /// Whether `stop` should drain active games to terminal instead of stopping immediately.
    #[inline]
    fn want_drain(&self) -> bool {
        (self.cfg.t1_final && self.carryover_out.is_none()) || self.cfg.drain_games
    }

    /// True when T1 generation should stop immediately without waiting for in-flight turns to
    /// finish (or emitting partial records): either an explicit abort fired, or `stop` triggered
    /// while full-game draining is not requested.
    #[inline]
    fn should_stop_t1_now(&self) -> bool {
        if self.abort.is_some_and(|a| a.load(Relaxed)) {
            return true;
        }
        if !self.in_t1_run || self.want_drain() {
            return false;
        }
        self.stop.as_deref().is_some_and(|s| s.load(Relaxed))
    }

    fn advance(&mut self, task: &mut Task) -> Result<Next> {
        match task {
            Task::Opening {
                lat,
                at,
                left,
                v,
                even_bid,
            } => loop {
                if self.collect.is_none() && self.should_stop_t1_now() {
                    return Ok(Next::Wait(Vec::new()));
                }
                if self.draining && self.collect.is_none() {
                    return Ok(Next::Replace(Vec::new()));
                }
                if lat.terminal.is_some() {
                    return Ok(Next::Replace(self.fresh()?));
                }
                let n = *at;
                match lat.nodes[n as usize].kind {
                    Kind::Sink => {
                        let s = lat.nodes[n as usize].state().clone();
                        self.c.opening_turns.fetch_add(1, Relaxed);
                        if s.is_terminal() {
                            return Ok(Next::Replace(self.fresh()?));
                        }
                        if lat.start.stage != Stage::PickNecro {
                            *left -= 1;
                        }
                        if *left == 0 {
                            if let Some(screen) = even_bid.take() {
                                let s = self.stamp_opening_cap(s);
                                return Ok(Next::Replace(vec![Self::make_even_bid_task(&s, screen)]));
                            }
                        }
                        if *left == 0
                            && self.cfg.even_open_tau > 0.0
                            && self.cfg.even_open_tol > 0.0
                            && (f64::from(*v) - 0.5).abs() > self.cfg.even_open_tol
                        {
                            self.c.open_rejects.fetch_add(1, Relaxed);
                            return Ok(Next::Replace(self.fresh()?));
                        }
                        let mut s = if *left == 0 {
                            let s = self.relabel(s);
                            self.jitter_money(s)
                        } else {
                            s
                        };
                        if *left == 0 {
                            s.ensure_turn_lists();
                            if let Some(out) = self.collect.as_mut() {
                                out.push(s);
                                return Ok(Next::Replace(Vec::new()));
                            }
                            return Ok(Next::Replace(vec![self.search(s, None)]));
                        }
                        *lat = Lattice::new(s)?;
                        lat.use_match_equity = self.use_match_equity;
                        *at = 0;
                    }
                    Kind::Dead => *at = 0,
                    Kind::Inner => {
                        if let Some(Need::Expand(e)) = lat.ensure_expanded(n)? {
                            crate::tally::add(crate::tally::BRANCH + 12, 1);
                            return Ok(Next::Wait(vec![Req::Expand { t1: NONE, n: e }]));
                        }
                        let nd = &lat.nodes[n as usize];
                        if nd.kind != Kind::Inner {
                            continue;
                        }
                        let mut vars: Vec<u8> =
                            nd.kids.iter().filter(|k| !k.dead).map(|k| k.var).collect();
                        vars.dedup();
                        let var = vars[self.rng.gen_range(0..vars.len())];
                        let idx: Vec<usize> = (0..nd.kids.len())
                            .filter(|&i| nd.kids[i].var == var && !nd.kids[i].dead)
                            .collect();
                        let vals: Vec<f32> = idx.iter().map(|&i| nd.kids[i].v).collect();
                        let j = if even_bid.is_none() && self.cfg.even_open_tau > 0.0 {
                            // Keep it even: weight by closeness to 0.5.
                            let w: Vec<f64> = vals
                                .iter()
                                .map(|&x| {
                                    (-(f64::from(x) - 0.5).abs() / self.cfg.even_open_tau).exp()
                                })
                                .collect();
                            let mut r = self.rng.gen::<f64>() * w.iter().sum::<f64>();
                            let mut j = w.len() - 1;
                            for (i, &x) in w.iter().enumerate() {
                                if r < x {
                                    j = i;
                                    break;
                                }
                                r -= x;
                            }
                            j
                        } else {
                            pick_ordinal(&vals, &mut self.rng)
                        };
                        *v = vals[j];
                        *at = lat.child(n, idx[j])?;
                    }
                }
            },
            Task::EvenBid {
                base,
                salt,
                target,
                lo,
                hi,
                v_lo,
                v_hi,
                probe_x,
                probe_state,
                probe_val,
                probe_pending,
                screen,
            } => {
                if self.collect.is_none() && self.should_stop_t1_now() {
                    return Ok(Next::Wait(Vec::new()));
                }
                if self.draining && self.collect.is_none() {
                    return Ok(Next::Replace(Vec::new()));
                }
                let Some(v) = probe_val.take() else {
                    if *probe_pending {
                        return Ok(Next::Wait(Vec::new()));
                    }
                    *probe_pending = true;
                    return Ok(Next::Wait(vec![Req::EvenBidValue]));
                };
                *probe_pending = false;
                let yv = if base.side == 0 { v } else { 1.0 - v };
                let done_xv: Option<(i16, f32)> = if v_lo.is_none() {
                    if yv < *target {
                        Some((*lo, yv))
                    } else {
                        *v_lo = Some(yv);
                        *probe_x = *hi;
                        *probe_state = StepState::begin(&with_money_bid(base, *hi), *salt);
                        None
                    }
                } else if v_hi.is_none() {
                    if yv >= *target {
                        Some((*hi, yv))
                    } else {
                        *v_hi = Some(yv);
                        if *hi - *lo <= 1 {
                            let vl = v_lo.expect("v_lo set");
                            if (vl - *target).abs() <= (*target - yv).abs() {
                                Some((*lo, vl))
                            } else {
                                Some((*hi, yv))
                            }
                        } else {
                            let mid = (*lo + *hi).div_euclid(2);
                            *probe_x = mid;
                            *probe_state = StepState::begin(&with_money_bid(base, mid), *salt);
                            None
                        }
                    }
                } else {
                    if yv >= *target {
                        *lo = *probe_x;
                        *v_lo = Some(yv);
                    } else {
                        *hi = *probe_x;
                        *v_hi = Some(yv);
                    }
                    if *hi - *lo <= 1 {
                        let vl = v_lo.expect("v_lo set");
                        let vh = v_hi.expect("v_hi set");
                        if (vl - *target).abs() <= (*target - vh).abs() {
                            Some((*lo, vl))
                        } else {
                            Some((*hi, vh))
                        }
                    } else {
                        let mid = (*lo + *hi).div_euclid(2);
                        *probe_x = mid;
                        *probe_state = StepState::begin(&with_money_bid(base, mid), *salt);
                        None
                    }
                };
                let Some((x, v_x)) = done_xv else {
                    *probe_pending = true;
                    return Ok(Next::Wait(vec![Req::EvenBidValue]));
                };
                let max_bid = self.cfg.even_bid_screen_max;
                let tol = self.cfg.even_bid_screen_tol;
                let tries = self.cfg.even_bid_screen_tries.max(1);
                let bid_excess = (x - screen.baseline).abs();
                let val_err = (v_x - *target).abs();
                let accepted =
                    (max_bid <= 0 || bid_excess <= max_bid) && (tol <= 0.0 || val_err <= tol);
                let (chosen_base, mut chosen_x, chosen_salt) = if accepted {
                    (base.clone(), x, *salt)
                } else {
                    let bid_over = if max_bid > 0 {
                        bid_excess.saturating_sub(max_bid) as f32
                    } else {
                        0.0
                    };
                    let val_over = if tol > 0.0 {
                        (val_err - tol).max(0.0)
                    } else {
                        0.0
                    };
                    let cand_score =
                        bid_over * 10.0 + val_over * 100.0 + (bid_excess as f32) * 0.1 + val_err;
                    if screen.best.as_ref().is_none_or(|b| cand_score < b.0) {
                        screen.best = Some((cand_score, base.clone(), x, *salt));
                    }
                    self.c.even_bid_rejects.fetch_add(1, Relaxed);
                    screen.attempt += 1;
                    if screen.attempt < tries {
                        let fresh_salt = self.fresh_salt();
                        let h_retry = if screen.open_turns == 0 {
                            0
                        } else {
                            self.handicap()
                        };
                        let retry_s = self.start_state(h_retry, fresh_salt);
                        let next_screen = EvenBidScreen {
                            attempt: screen.attempt,
                            baseline: screen.baseline,
                            open_turns: screen.open_turns,
                            best: screen.best.take(),
                        };
                        return Ok(Next::Replace(vec![self.start_even_bid(
                            retry_s,
                            next_screen.open_turns,
                            next_screen,
                        )?]));
                    }
                    self.c.even_bid_fallbacks.fetch_add(1, Relaxed);
                    let (_, best_base, best_x, best_salt) =
                        screen.best.take().expect("best candidate set");
                    (best_base, best_x, best_salt)
                };
                if self.cfg.open_even_bid_jitter_frac > 0.0
                    && self.rng.gen::<f64>() < self.cfg.open_even_bid_jitter_frac
                {
                    let d: i16 = if self.rng.gen::<bool>() { 1 } else { -1 };
                    chosen_x = (chosen_x + d).clamp(-EVEN_BID_MAX, EVEN_BID_MAX);
                }
                let final_s = StepState::begin(&with_money_bid(&chosen_base, chosen_x), chosen_salt);
                if let Some(out) = self.collect.as_mut() {
                    out.push(final_s);
                    return Ok(Next::Replace(Vec::new()));
                }
                Ok(Next::Replace(vec![self.search(final_s, None)]))
            }
            Task::Search {
                t1,
                real_state,
                started,
                vis,
                step,
                recorded,
                cur,
                trail,
                rank,
                full_turn,
                decided,
            } => {
                // Visits that already handed in a request wait on it (the
                // node is busy) when advanced again, so passes repeat until
                // none finishes and every request is collected once.
                let mut reqs = Vec::new();
                // Visits that already handed out a GPU request in this `advance` call are skipped
                // on inner passes driven by in-place CPU `inherit_expand` or `Need1::Done`.
                let mut asked: u64 = 0;
                loop {
                    if rank.is_none() && self.should_stop_t1_now() {
                        return Ok(Next::Wait(Vec::new()));
                    }
                    if let Some(job) = rank.as_ref() {
                        if *started >= self.cfg.rank_visits && vis.is_empty() {
                            return self.rank_done(t1, job);
                        }
                    } else if t1.nodes[0].terminal.is_some() {
                        return self.finish_turn_with_real(
                            t1,
                            real_state.as_ref(),
                            *full_turn,
                            false,
                        );
                    }
                    let root_state = &t1.nodes[0].state.base;
                    let played = played_turns(self.cfg, root_state);
                    let base_budget = if rank.is_some() {
                        self.cfg.rank_visits
                    } else if *step > 0 && self.cfg.step_n1 > 0 {
                        self.cfg.step_n1
                    } else {
                        self.turn_budget(*full_turn, played)
                    };
                    let salt = t1.nodes[0].state.salt;
                    let board_start = self.board_start_turn.get(&salt).copied().unwrap_or(0);
                    let decided_eligible = rank.is_none()
                        && *full_turn
                        && t1.nodes[0].state.stage != Stage::PickNecro
                        && !self.cfg.stepwise
                        && !self.cfg.anchor
                        && !self.cfg.deep_game
                        && self.cfg.decided_n1 > 0
                        && decided_turn_ok(root_state, board_start, self.cfg.decided_min_turn)
                        && self.cfg.decided_n1 < base_budget;
                    if decided_eligible
                        && *decided == DecidedState::Pending
                        && t1.nodes[0].n >= self.cfg.decided_n1.saturating_add(1)
                        && !t1.nodes[0].children.is_empty()
                    {
                        *decided = if is_decided_turn(
                            t1,
                            self.cfg.decided_margin,
                            self.cfg.decided_spread,
                            self.cfg.decided_min_child_visits,
                        ) {
                            t1.budget_left = 0;
                            DecidedState::Stopped
                        } else {
                            DecidedState::CheckedContinue
                        };
                    }
                    let budget = if *decided == DecidedState::Stopped {
                        *started
                    } else {
                        base_budget
                    };
                    if *started >= budget && vis.is_empty() {
                        if !self.cfg.stepwise {
                            return self.finish_turn_with_real(
                                t1,
                                real_state.as_ref(),
                                *full_turn,
                                *decided == DecidedState::Stopped,
                            );
                        }
                        if self.cfg.latgen_core_pool_burst {
                            t1.clear_core_pool();
                        }
                        if !self.cfg.step_search {
                            if *recorded == NONE {
                                self.record_turn(t1)?;
                                *recorded = NONE - 1;
                            }
                            return self.step_pick(t1, cur, trail);
                        }
                        if let Some(next) = self.step(t1, started, step, recorded)? {
                            return Ok(next);
                        }
                        continue;
                    }
                    // the per-search in-flight ramp (t1x ifr/ifm; lattice-gen: LATTICE_IFR / LATTICE_IFM) in self-play
                    let cap = t1.inflight_cap(inflight_now(self.cfg.inflight1));
                    while *started < budget && vis.len() < cap.max(1) {
                        vis.push(t1.visit());
                        *started += 1;
                        t1.budget_left = budget - *started;
                    }
                    let mut progressed = false;
                    let mut i = 0;
                    while i < vis.len() {
                        if rank.is_none() && self.should_stop_t1_now() {
                            return Ok(Next::Wait(Vec::new()));
                        }
                        if i < 64 && (asked & (1u64 << i)) != 0 {
                            i += 1;
                            continue;
                        }
                        match t1.advance(&mut vis[i])? {
                            Need1::Expand { t, n } => {
                                if t1.inherit_expand(t, n) {
                                    progressed = true;
                                } else {
                                    reqs.push(Req::Expand { t1: t, n });
                                    if i < 64 {
                                        asked |= 1u64 << i;
                                    }
                                }
                            }
                            Need1::SinkValue { t, n } => {
                                reqs.push(Req::T1Value { t1: t, n });
                                if i < 64 {
                                    asked |= 1u64 << i;
                                }
                            }
                            Need1::NodeValue { t } => {
                                reqs.push(Req::T1Value { t1: t, n: NONE });
                                if i < 64 {
                                    asked |= 1u64 << i;
                                }
                            }
                            Need1::Wait => {}
                            Need1::Done => {
                                // A root widening is the new turn's value, not a visit (user 2026-11-14).
                                if self.cfg.free_root_widen && vis[i].widened_root {
                                    *started -= 1;
                                    self.c.free_widens.fetch_add(1, Relaxed);
                                }
                                let last = vis.len() - 1;
                                vis.swap_remove(i);
                                if i < 64 {
                                    let last_bit = if last < 64 && (asked & (1u64 << last)) != 0 {
                                        1u64 << i
                                    } else {
                                        0
                                    };
                                    asked = (asked & !(1u64 << i)) | last_bit;
                                    if last < 64 {
                                        asked &= !(1u64 << last);
                                    }
                                }
                                progressed = true;
                                continue;
                            }
                        }
                        i += 1;
                    }
                    if !progressed {
                        if self.cfg.latgen_core_pool_burst
                            && rank.is_none()
                            && !self.cfg.stepwise
                            && t1.params.core_pool
                            && t1.params.core_pool_burst > 0
                        {
                            let (e_sinks, v_sinks) = t1.poll_core_pool_burst();
                            for n in e_sinks {
                                reqs.push(Req::T1Energy { t1: 0, n });
                            }
                            for n in v_sinks {
                                reqs.push(Req::T1Value { t1: 0, n });
                            }
                        }
                        return Ok(Next::Wait(reqs));
                    }
                }
            }
            Task::Walk { lat, walk } => {
                let mut needs = Vec::new();
                let over = if self.cfg.sd_frac > 0.0 {
                    lat.advance_sd(walk, &self.cfg.walk, &mut needs)?
                } else {
                    lat.advance_walk(walk, &self.cfg.walk, &mut self.rng, &mut needs)?
                };
                if !over {
                    return Ok(Next::Wait(
                        needs
                            .into_iter()
                            .map(|n| match n {
                                Need::Expand(n) => Req::Expand { t1: NONE, n },
                                Need::Value(n) => Req::LatValue { n },
                                _ => unreachable!("walks only hand out requests"),
                            })
                            .collect(),
                    ));
                }
                for r in &walk.records {
                    encode_t2(&lat.start, r, &mut self.t2w, self.cfg.lview, self.lview_v2)?;
                    self.view_targets(r)?;
                }
                self.c
                    .t2_records
                    .fetch_add(walk.records.len() as u64, Relaxed);
                Ok(Next::Replace(Vec::new()))
            }
            Task::Anchor { lat, r, fallback } => {
                let mut needs = Vec::new();
                if !lat.advance_rooted(r, &self.cfg.rooted, &mut needs)? {
                    return Ok(Next::Wait(
                        needs
                            .into_iter()
                            .map(|n| match n {
                                Need::Expand(n) => Req::Expand { t1: NONE, n },
                                Need::Value(n) => Req::LatValue { n },
                                _ => unreachable!("searches only hand out requests"),
                            })
                            .collect(),
                    ));
                }
                let logged = self.glog.is_some().then(|| {
                    r.record
                        .as_ref()
                        .map(|x| t2_json(&lat.start, x, r.record_mean.as_ref()))
                });
                if let Some(rec) = r.record.take() {
                    encode_t2(&lat.start, &rec, &mut self.t2w, self.cfg.lview, self.lview_v2)?;
                    self.view_targets(&rec)?;
                    self.c.t2_records.fetch_add(1, Relaxed);
                    self.c.anchors.fetch_add(1, Relaxed);
                }
                if let (Some(rec), Some(w)) = (r.record_mean.take(), self.t2m.as_mut()) {
                    encode_t2(&lat.start, &rec, w, self.cfg.lview, self.lview_v2)?;
                }
                let reached = r.reached();
                let mut chosen = None;
                let (s, end_v) = if reached.is_empty() {
                    fallback.clone()
                } else {
                    let w: Vec<f64> = reached.iter().map(|x| f64::from(x.1)).collect();
                    let (eff_temp1, eff_dir1_frac) =
                        effective_temp1_dir1(self.cfg, u32::from(lat.start.base.turn));
                    let i = pick_root_child(
                        &w,
                        eff_temp1,
                        self.cfg.temp1_min_frac,
                        self.cfg.dir1_alpha,
                        eff_dir1_frac,
                        &mut self.rng,
                    );
                    chosen = Some(i);
                    let sn = &lat.nodes[reached[i].0 as usize];
                    let st = sn.state().clone();
                    let tv = sn.terminal.then(|| {
                        sn.value.map_or_else(
                            || st.terminal_value(),
                            |v| if st.flipped != lat.start.flipped { 1.0 - v } else { v },
                        )
                    });
                    (st, tv)
                };
                let salt = lat.start.salt;
                if let Some(record) = logged {
                    use crate::lattice_ui::turn_label;
                    let mut order: Vec<usize> = (0..reached.len()).collect();
                    order.sort_by_key(|&i| std::cmp::Reverse(reached[i].1));
                    let rs: Vec<serde_json::Value> = order
                        .iter()
                        .take(12)
                        .map(|&i| {
                            serde_json::json!({
                                "label": turn_label(&lat.start, &lat.nodes[reached[i].0 as usize].state()),
                                "n": reached[i].1,
                                "v": reached[i].2,
                                "played": Some(i) == chosen,
                            })
                        })
                        .collect();
                    let a = serde_json::json!({
                        "from": if chosen.is_some() { "anchor" } else { "fallback" },
                        "reached": rs,
                        "n_reached": reached.len(),
                        "record": record,
                    });
                    self.log_played(salt, turn_label(&lat.start, &s), Some(a));
                }
                let ended = end_v.is_some() || s.is_terminal();
                let next = if ended || first_turn_only() {
                    let from = lat.start.clone();
                    if ended {
                        let (winner, end_turn) = terminal_winner_turn(Some(&from), &s, end_v);
                        self.finish_lv_t1(salt, winner, end_turn)?;
                    } else {
                        self.finish_lv_t1(salt, 0, 0)?;
                    }
                    self.log_end(salt, Some(&from), &s)?;
                    self.new_game()?
                } else {
                    self.search(s, None)
                };
                Ok(Next::Replace(vec![next]))
            }
            Task::Rooted {
                lat,
                r,
                tw,
                group_keys,
                group_witness,
                started_at,
                last_progress_at,
                last_progress,
                active_ns,
            } => {
                const ROOTED_STALL_SAFETY_MULT: f64 = 4.0;
                let max_secs = self.cfg.rooted_search_max_secs;
                let max_active_ns = if max_secs > 0.0 {
                    (max_secs * 1e9) as u64
                } else {
                    u64::MAX
                };
                let stall_cap_secs = max_secs * ROOTED_STALL_SAFETY_MULT;
                let is_timed_out = |active: u64, last_prog: Instant| -> bool {
                    max_secs > 0.0
                        && (active >= max_active_ns
                            || last_prog.elapsed().as_secs_f64() >= stall_cap_secs)
                };
                let cur_prog = (r.sinks().len(), r.expansions);
                if cur_prog != *last_progress {
                    *last_progress = cur_prog;
                    *last_progress_at = Instant::now();
                }
                let mut timed_out = is_timed_out(*active_ns, *last_progress_at);
                if !timed_out {
                    let mut needs = Vec::new();
                    let twin_params = tw.filter(|t| t.1 != self.cfg.rooted.inflight).map(|t| {
                        let mut p = self.cfg.rooted.clone();
                        p.inflight = t.1;
                        p
                    });
                    let step_t0 = Instant::now();
                    let done = match lat.advance_rooted(
                        r,
                        twin_params.as_ref().unwrap_or(&self.cfg.rooted),
                        &mut needs,
                    ) {
                        Ok(d) => d,
                        Err(e) => {
                            let nd = &lat.nodes[r.at as usize];
                            self.c.rooted_errors.fetch_add(1, Relaxed);
                            self.c.rooted_abandoned.fetch_add(1, Relaxed);
                            eprintln!(
                                "rooted task error [advance] (w={}, turn={}, side={}, stage={:?}, at={}, key={:?}, cs={:?}, pcb={:?}, spell={:?}, exp={}, sinks={}): {e:#}",
                                self.wid,
                                lat.start.base.turn,
                                lat.start.base.state.side,
                                nd.stage,
                                r.at,
                                nd.key,
                                lat.node_cs_key(r.at),
                                lat.node_pcb_key(r.at),
                                lat.node_spell_key(r.at),
                                r.expansions,
                                r.sinks().len(),
                            );
                            let next =
                                self.next_rooted_after(lat, group_keys, group_witness.clone())?;
                            return Ok(Next::Replace(next.into_iter().collect()));
                        }
                    };
                    *active_ns = active_ns.saturating_add(step_t0.elapsed().as_nanos() as u64);
                    let after_prog = (r.sinks().len(), r.expansions);
                    if after_prog != *last_progress {
                        *last_progress = after_prog;
                        *last_progress_at = Instant::now();
                    }
                    if !done {
                        timed_out = is_timed_out(*active_ns, *last_progress_at);
                        if !timed_out {
                            return Ok(Next::Wait(
                                needs
                                    .into_iter()
                                    .map(|n| match n {
                                        Need::Expand(n) => Req::Expand { t1: NONE, n },
                                        Need::Value(n) => Req::LatValue { n },
                                        _ => unreachable!("searches only hand out requests"),
                                    })
                                    .collect(),
                            ));
                        }
                    }
                }
                if timed_out {
                    self.c.rooted_timed_out.fetch_add(1, Relaxed);
                    let at_stage = lat
                        .nodes
                        .get(r.at as usize)
                        .map_or(lat.start.stage, |nd| nd.stage);
                    let active_ms = *active_ns / 1_000_000;
                    let wall_ms = started_at.elapsed().as_millis();
                    let stall_ms = last_progress_at.elapsed().as_millis();
                    eprintln!(
                        "rooted-t2 timeout: turn={} stage={:?} active_ms={} stall_ms={} wall_ms={} sinks={} exp={} board={}",
                        lat.start.base.turn,
                        at_stage,
                        active_ms,
                        stall_ms,
                        wall_ms,
                        r.sinks().len(),
                        r.expansions,
                        board_hex(&lat.start.base.state),
                    );
                    r.abandoned = true;
                    // Recover valid descents already completed before timeout instead of discarding them
                    // (require >= 16 completed descents so noisy low-sample partial records aren't emitted).
                    if r.record.is_none() && r.sinks().len() >= 16 {
                        r.record = lat.rooted_record_from(r.at, r.sinks(), &self.cfg.rooted, false);
                        if self.cfg.rooted.mean_too && r.record_mean.is_none() {
                            r.record_mean =
                                lat.rooted_record_from(r.at, r.sinks(), &self.cfg.rooted, true);
                        }
                    }
                }
                if let (Some((id, inf)), Some(w)) = (*tw, self.twin_w.as_mut()) {
                    let rec = r.record.as_ref();
                    let j = json!({
                        "id": id,
                        "w": self.wid,
                        "inflight": inf,
                        "q": rec.map(|x| x.q),
                        "n": rec.map(|x| x.n),
                        "expansions": r.expansions,
                        "kids": rec.map(|x| x.kids.iter().map(|k| (k.0, k.1, k.2, k.3)).collect::<Vec<_>>()),
                    });
                    writeln!(w, "{j}")?;
                    if inf != self.cfg.rooted.inflight {
                        // a twin: only its log line, no training records
                        let next =
                            self.next_rooted_after(lat, group_keys, group_witness.clone())?;
                        return Ok(Next::Replace(next.into_iter().collect()));
                    }
                }
                self.c.rooted_done.fetch_add(1, Relaxed);
                if let Some(d) = r.ediag {
                    let mut a = self.c.rooted_ediag.lock().unwrap();
                    for i in 0..4 {
                        a[i] += d[i];
                    }
                    a[4] += d[3].abs();
                    a[5] += 1.0;
                    for i in 4..9 {
                        a[i + 2] += d[i];
                    }
                }
                if r.abandoned {
                    self.c.rooted_abandoned.fetch_add(1, Relaxed);
                }
                if let (Some(g), Some(rec)) = (self.glog.as_mut(), r.record.as_ref()) {
                    g.t2_seen += 1;
                    if g.t2_seen % self.cfg.game_log_t2_every.max(1)
                        == 1 % self.cfg.game_log_t2_every.max(1)
                    {
                        writeln!(g.t2, "{}", t2_json(&lat.start, rec, r.record_mean.as_ref()))?;
                    }
                }
                if self.cfg.rooted_keep > 0 {
                    // Variant records: today's (the first `rooted_keep`
                    // descents) in t2/, the best `rooted_keep` by static
                    // value in t2x/, then the rank pass.
                    let keep = self.cfg.rooted_keep as usize;
                    let sinks = r.sinks().to_vec();
                    let first = &sinks[..sinks.len().min(keep)];
                    if let Some(rec) = lat.rooted_record_from(r.at, first, &self.cfg.rooted, false)
                    {
                        encode_t2(&lat.start, &rec, &mut self.t2w, self.cfg.lview, self.lview_v2)?;
                        self.view_targets(&rec)?;
                        self.c.t2_records.fetch_add(1, Relaxed);
                    }
                    let top = best_descents(&sinks, keep);
                    if let (Some(rec), Some(w)) = (
                        lat.rooted_record_from(r.at, &top, &self.cfg.rooted, false),
                        self.t2x.as_mut(),
                    ) {
                        encode_t2(&lat.start, &rec, w, self.cfg.lview, self.lview_v2)?;
                    }
                    // The rank pass takes this search's slot and starts the
                    // next one when it ends (no pile-up of passes).
                    let mut next: Vec<Task> = Vec::new();
                    if timed_out || self.cfg.rank_visits == 0 || sinks.is_empty() {
                        next.extend(self.next_rooted_after(
                            lat,
                            group_keys,
                            group_witness.clone(),
                        )?);
                    } else {
                        if !group_keys.is_empty() {
                            if let Some(pool) = self.rooted_pool {
                                pool.push_one(RootedGroup {
                                    start: lat.start.clone(),
                                    keys: take(group_keys),
                                    stages: Vec::new(),
                                    trunk: lat.trunk.clone(),
                                    witness: group_witness.clone(),
                                });
                            }
                        }
                        let start = lat.start.clone();
                        let lat = mem::replace(lat, Lattice::new(start.clone())?);
                        let mut turns: Vec<(u32, f32)> = Vec::new();
                        for &(sk, v) in &sinks {
                            if !turns.iter().any(|t| t.0 == sk) {
                                turns.push((sk, v));
                            }
                        }
                        let mut t1 = Tier1::new(start, self.t1_params());
                        t1.nodes[0].lattice = Some(Box::new(lat));
                        t1.set_use_match_equity(self.use_match_equity);
                        t1.seed_root(&turns);
                        self.c.rank_passes.fetch_add(1, Relaxed);
                        next.push(Task::Search {
                            t1,
                            real_state: None,
                            started: 0,
                            vis: Vec::new(),
                            step: 0,
                            recorded: NONE,
                            cur: 0,
                            trail: Vec::new(),
                            rank: Some(Box::new(RankJob { at: r.at, sinks })),
                            full_turn: true,
                            decided: DecidedState::Pending,
                        });
                    }
                    return Ok(Next::Replace(next));
                }
                if let Some(rec) = r.record.take() {
                    encode_t2(&lat.start, &rec, &mut self.t2w, self.cfg.lview, self.lview_v2)?;
                    self.view_targets(&rec)?;
                    self.c.t2_records.fetch_add(1, Relaxed);
                    for (w, best) in [
                        (self.t2c.as_mut(), KthMode::Birth),
                        (self.t2d.as_mut(), KthMode::Best),
                        (self.t2e.as_mut(), KthMode::Seq),
                    ] {
                        if let (Some(w), Some(h)) = (w, self.kth_head.as_ref()) {
                            // The side entries first: encode_t2 may flush the chunk.
                            let own = self.cfg.kth_own.then(|| r.sink_kids());
                            let side = lat.kth_targets(r.at, r.sinks(), own, &rec, h, best);
                            w.side3
                                .as_mut()
                                .expect("the .kth file")
                                .1
                                .extend_from_slice(&side);
                            encode_t2(&lat.start, &rec, w, self.cfg.lview, self.lview_v2)?;
                        }
                    }
                }
                if let (Some(rec), Some(w)) = (r.record_mean.take(), self.t2m.as_mut()) {
                    encode_t2(&lat.start, &rec, w, self.cfg.lview, self.lview_v2)?;
                }
                let next = self.next_rooted_after(lat, group_keys, group_witness.clone())?;
                Ok(Next::Replace(next.into_iter().collect()))
            }
        }
    }

    /// Whether `Task::Rooted` sink value queries need their tier-1 trunk image cached.
    /// Normal rooted searches never read `sink_trunk()`; only `--kth-cdf` (`kth_targets`) and
    /// `--rooted-keep` rank passes (which hand the rooted lattice to `Tier1` as a root) use them.
    #[inline]
    fn rooted_needs_sink_trunks(&self) -> bool {
        (self.kth_head.is_some() && keep_sink_trunks())
            || (self.cfg.rooted_keep > 0 && self.cfg.rank_visits > 0 && keep_sink_trunks_at(true))
    }

    /// Build a fresh rooted lattice for `s` with all configured tier-2 search flags and optional cached `trunk`.
    fn make_rooted_lattice(&self, s: StepState, trunk: Option<Trunk>) -> Result<Lattice> {
        let mut lat = Lattice::new(s)?;
        // Bounded 10k-node rooted lattices cap eviction at level 1 (dead / never-visited / closed
        // nodes only) so global `LATTICE_EVICT=3` never causes evict-then-rebuild `ensure_state`
        // churn on open active inner nodes during `make_child`.
        lat.set_max_evict_level(1);
        if self.cfg.rooted_keep > 0 && self.cfg.rank_visits > 0 {
            lat.set_root_lattice(true);
        } else if self.kth_head.is_some() {
            lat.set_root_lattice(false);
        } else {
            lat.set_sink_trunks_override(Some(SinkTrunks::Off));
        }
        lat.use_match_equity = self.use_match_equity;
        lat.quick = self.cfg.t1.quick;
        lat.quick_stages = self.cfg.t1.quick_stages;
        lat.value_prior_tau = self.cfg.t1.t2_value_prior_tau;
        lat.puct_temp = self.cfg.t1.t2_puct_temp;
        lat.puct_cool = self.cfg.t1.t2_puct_cool;
        lat.prior_floor = if self.cfg.rooted_prior_floor >= 0.0 {
            self.cfg.rooted_prior_floor
        } else {
            self.cfg.t1.t2_prior_floor
        };
        lat.var_order = self.cfg.t1.t2_var_order;
        lat.combat_split = self.cfg.t1.combat_split;
        lat.r_synergy = self.cfg.t1.t2_r_synergy;
        lat.exp_credit = self.cfg.t1.t2_exp_credit;
        lat.ply_dedup = self.cfg.t1.ply_dedup;
        lat.quick_visited_plain = self.cfg.t1.quick_visited_plain;
        lat.inhibit_repeats = self.cfg.t1.t2_inhibit;
        lat.spawn_inherit_buy_eval = self.cfg.t1.t2_spawn_buy_eval;
        lat.keep_taken_returns = self.cfg.t1.t2_keep_taken_returns;
        lat.canon_spawns = self.cfg.t1.canon_spawns;
        lat.incremental = true;
        lat.trunk = trunk;
        let rk = self.cfg.effective_rooted_det_k();
        if lat.start.base.spells_enabled && rk > 1 {
            let seed = self.cfg.seed
                ^ lat.start.salt
                ^ u64::from(lat.start.base.turn).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ 0xA1A2_51E1_1D37_0001;
            let worlds = lat.start.base.state.sample_spell_worlds(rk, seed);
            let keep_sinks = self.cfg.rooted_keep > 0 && self.cfg.rank_visits > 0;
            lat.set_spell_worlds(worlds, keep_sinks);
        } else if self.cfg.rooted_keep > 0
            && self.cfg.rank_visits > 0
            && self.cfg.t1.c_ch1 > 0.0
            && lat.start.base.spells_enabled
        {
            lat.keep_pre_done_sinks = true;
        }
        Ok(lat)
    }

    #[inline]
    fn rooted_group_hash(start: &StepState) -> u64 {
        let mut h = FastFixedState::with_seed(0x5247_5043_424E_4731).build_hasher();
        start.flipped.hash(&mut h);
        start.salt.hash(&mut h);
        start.base.key().hash(&mut h);
        h.finish()
    }

    /// Continue with the next key in the same turn-start group (reusing `lat.trunk` and carried
    /// `ctx_id`-keyed proven-`Infeasible` PCB nogoods), or pop a new group.
    fn next_rooted_after(
        &mut self,
        lat: &mut Lattice,
        group_keys: &mut Vec<RootedKey>,
        group_witness: Option<Arc<TurnSpec>>,
    ) -> Result<Option<Task>> {
        let gh = Self::rooted_group_hash(&lat.start);
        if !group_keys.is_empty() {
            let entry = self.rooted_group_pcb_ng.entry(gh).or_default();
            lat.export_carried_pcb_nogoods(entry);
            let start = lat.start.clone();
            let trunk = lat.trunk.take();
            let keys = take(group_keys);
            if let Some(t) = self.start_rooted_from_group(start, keys, trunk, group_witness)? {
                return Ok(Some(t));
            }
        }
        self.rooted_group_pcb_ng.remove(&gh);
        self.next_rooted()
    }

    /// Increment `rooted_unreached` and emit a single structured diagnostic line (capped at the
    /// first 8 occurrences per run) showing target keys, failure reason, and deepest reached state.
    #[allow(clippy::too_many_arguments)]
    fn record_rooted_unreached(
        &self,
        site: &'static str,
        lat: &Lattice,
        key: &Key,
        cs_key: Option<&CsNodeKey>,
        pcb_key: Option<&PcbNodeKey>,
        spell_key: Option<&SpellNodeKey>,
        has_wit: bool,
        diag: &ReachFailDiag,
    ) {
        const MAX_UNREACHED_LOGS: u64 = 8;
        let idx = self.c.rooted_unreached.fetch_add(1, Relaxed);
        if idx >= MAX_UNREACHED_LOGS {
            return;
        }
        let stage = lat.target_stage_hint(key, cs_key, pcb_key, spell_key);
        let cs_s = cs_key.map_or_else(|| "None".to_string(), CsNodeKey::compact_summary);
        let pcb_s = pcb_key.map_or_else(|| "None".to_string(), PcbNodeKey::compact_summary);
        let sp_s = spell_key.map_or_else(|| "None".to_string(), SpellNodeKey::compact_summary);
        let last_pcb_s = diag
            .last_reached_pcb_key
            .as_ref()
            .map_or_else(|| "None".to_string(), PcbNodeKey::compact_summary);
        let last_sp_s = diag
            .last_reached_spell_key
            .as_ref()
            .map_or_else(|| "None".to_string(), SpellNodeKey::compact_summary);
        eprintln!(
            "rooted_unreached[{}/{}] site={} w={} turn={} side={} has_wit={} stage={:?} key_bits={} cs_key={} pcb_key={} spell_key={} fail_reason={} wit_reason={:?} last_reached_stage={:?} last_reached_bits={} last_reached_pcb_key={} last_reached_spell_key={}",
            idx + 1,
            MAX_UNREACHED_LOGS,
            site,
            self.wid,
            lat.start.base.turn,
            lat.start.base.state.side,
            has_wit,
            stage,
            key.mask.count_ones(),
            cs_s,
            pcb_s,
            sp_s,
            diag.fail_reason,
            diag.wit_reason,
            diag.last_reached_stage,
            diag.last_reached_key_bits,
            last_pcb_s,
            last_sp_s,
        );
    }

    /// Pop keys from one turn-start group sequentially, reusing `trunk` across all keys in the group.
    fn start_rooted_from_group(
        &mut self,
        start: StepState,
        group_keys: Vec<RootedKey>,
        trunk: Option<Trunk>,
        witness: Option<Arc<TurnSpec>>,
    ) -> Result<Option<Task>> {
        let mut keys_guard = RootedKeysGuard::new(group_keys, self.rooted_pool);
        loop {
            if self.rooted_pool.is_some_and(RootedPool::is_aborted) {
                return Ok(None);
            }
            if self.deadline.is_some_and(|d| Instant::now() >= d) {
                keys_guard.disarm();
                return Ok(None);
            }
            let Some((key, cs_key, pcb_key, spell_key, key_wit)) = keys_guard.pop() else {
                break;
            };
            if let Some(pool) = self.rooted_pool {
                pool.dec_left();
            }
            let eff_wit = key_wit.as_deref().or(witness.as_deref());
            let gh = Self::rooted_group_hash(&start);
            let mut lat = match self.make_rooted_lattice(start.clone(), trunk.clone()) {
                Ok(mut l) => {
                    if let Some(carried) = self.rooted_group_pcb_ng.get(&gh) {
                        l.import_carried_pcb_nogoods(carried);
                    }
                    l
                }
                Err(e) => {
                    self.c.rooted_errors.fetch_add(1, Relaxed);
                    self.c.rooted_abandoned.fetch_add(1, Relaxed);
                    eprintln!(
                        "rooted task error [make_lattice] (w={}, turn={}, side={}, key={:?}, cs={:?}, pcb={:?}, spell={:?}): {e:#}",
                        self.wid,
                        start.base.turn,
                        start.base.state.side,
                        key,
                        cs_key,
                        pcb_key,
                        spell_key,
                    );
                    continue;
                }
            };
            if lat.terminal.is_some() {
                continue;
            }
            let reached = match lat.reach_with_witness_full_diag(
                &key,
                cs_key.as_ref(),
                pcb_key.as_ref(),
                spell_key.as_ref(),
                eff_wit,
            ) {
                Ok(r) => r,
                Err(e) => {
                    self.c.rooted_errors.fetch_add(1, Relaxed);
                    self.c.rooted_abandoned.fetch_add(1, Relaxed);
                    eprintln!(
                        "rooted task error [reach] (w={}, turn={}, side={}, key={:?}, cs={:?}, pcb={:?}, spell={:?}): {e:#}",
                        self.wid,
                        start.base.turn,
                        start.base.state.side,
                        key,
                        cs_key,
                        pcb_key,
                        spell_key,
                    );
                    continue;
                }
            };
            match reached {
                Ok(at) => {
                    let mut tw = None;
                    if let Some(infs) = rooted_twin() {
                        let id = self.twin_n * 64 + self.wid as u64;
                        self.twin_n += 1;
                        tw = Some((id, self.cfg.rooted.inflight));
                        for &inf in infs {
                            let mut l2 = self.make_rooted_lattice(start.clone(), trunk.clone())?;
                            if let Some(at2) = l2.reach_with_witness_full(
                                &key,
                                cs_key.as_ref(),
                                pcb_key.as_ref(),
                                spell_key.as_ref(),
                                eff_wit,
                            )? {
                                let now = Instant::now();
                                self.twin.push(Task::Rooted {
                                    lat: l2,
                                    r: Rooted::new(at2),
                                    tw: Some((id, inf)),
                                    group_keys: Vec::new(),
                                    group_witness: None,
                                    started_at: now,
                                    last_progress_at: now,
                                    last_progress: (0, 0),
                                    active_ns: 0,
                                });
                            }
                        }
                    }
                    let remaining_keys = keys_guard.into_inner();
                    let now = Instant::now();
                    return Ok(Some(Task::Rooted {
                        lat,
                        r: Rooted::new(at),
                        tw,
                        group_keys: remaining_keys,
                        group_witness: witness.clone().or(key_wit),
                        started_at: now,
                        last_progress_at: now,
                        last_progress: (0, 0),
                        active_ns: 0,
                    }));
                }
                Err(diag) => {
                    let entry = self.rooted_group_pcb_ng.entry(gh).or_default();
                    lat.export_carried_pcb_nogoods(entry);
                    self.record_rooted_unreached(
                        "group",
                        &lat,
                        &key,
                        cs_key.as_ref(),
                        pcb_key.as_ref(),
                        spell_key.as_ref(),
                        eff_wit.is_some(),
                        &diag,
                    );
                }
            }
        }
        Ok(None)
    }

    /// Queue-depth threshold below which active rooted slots donate remaining `group_keys`
    /// back into `rooted_pool` so all workers stay saturated through the tail.
    #[inline]
    fn rooted_low_water(&self) -> u64 {
        (self.cfg.workers.max(1) * self.cfg.rooted_tasks.max(1)) as u64
    }

    /// Tail work-stealing: when `rooted_pool` runs low, split remaining `group_keys` from active
    /// `Task::Rooted` tasks back into the shared pool as single-key `RootedGroup`s carrying the
    /// already-computed `lat.trunk`, preserving shallowest-first LIFO pop order and zero extra
    /// Tier-1 trunk evaluations.
    fn donate_rooted_tail(&self, tasks: &mut [Task]) {
        let Some(pool) = self.rooted_pool else {
            return;
        };
        let q_len = pool.q_len();
        if q_len >= self.rooted_low_water() {
            return;
        }
        let mut donated: Vec<RootedGroup> = Vec::new();
        for t in tasks.iter_mut() {
            if let Task::Rooted {
                lat,
                r,
                group_keys,
                group_witness,
                ..
            } = t
            {
                if group_keys.is_empty() {
                    continue;
                }
                // Wait 1 expansion (~5ms) for `lat.trunk` to be populated before donating so stolen
                // keys reuse the Tier-1 trunk with zero duplicate CNN evals; if the queue is empty
                // and `r.expansions > 0`, donate even when `trunk` is None (mock/hash evals).
                if lat.trunk.is_none() && (r.expansions == 0 || q_len > 0) {
                    continue;
                }
                let start = lat.start.clone();
                let trunk = lat.trunk.clone();
                for key in group_keys.drain(..) {
                    let fb_wit = key.4.clone().or_else(|| group_witness.clone());
                    donated.push(RootedGroup {
                        start: start.clone(),
                        keys: vec![key],
                        stages: Vec::new(),
                        trunk: trunk.clone(),
                        witness: fb_wit,
                    });
                }
            }
        }
        if !donated.is_empty() {
            pool.push_many(donated);
        }
    }

    /// The tier-2 phase's next search: the next queued node reachable in a
    /// fresh lattice of its turn (None: the queue is empty or time is up).
    fn next_rooted(&mut self) -> Result<Option<Task>> {
        if let Some(t) = self.twin.pop() {
            return Ok(Some(t));
        }
        if let Some(pool) = self.rooted_pool {
            loop {
                if pool.is_aborted() || self.deadline.is_some_and(|d| Instant::now() >= d) {
                    return Ok(None);
                }
                let Some(grp) = pool.pop() else {
                    return Ok(None);
                };
                if let Some(t) =
                    self.start_rooted_from_group(grp.start, grp.keys, grp.trunk, grp.witness)?
                {
                    return Ok(Some(t));
                }
            }
        }
        let Some(q) = self.rooted_q else {
            return Ok(None);
        };
        loop {
            if self.deadline.is_some_and(|d| Instant::now() >= d) {
                return Ok(None);
            }
            let popped = {
                let mut gq = q.lock().unwrap();
                loop {
                    let Some(last) = gq.last_mut() else {
                        break None;
                    };
                    let Some(rk) = last.keys.pop() else {
                        gq.pop();
                        continue;
                    };
                    let _ = last.stages.pop();
                    if last.keys.is_empty() {
                        let grp = gq.pop().expect("nonempty");
                        break Some((grp.start, rk, grp.witness));
                    } else {
                        break Some((last.start.clone(), rk, last.witness.clone()));
                    }
                }
            };
            let Some((s, (key, cs_key, pcb_key, spell_key, key_wit), fallback_wit)) = popped else {
                return Ok(None);
            };
            let eff_wit = key_wit.as_deref().or(fallback_wit.as_deref());
            let mut lat = self.make_rooted_lattice(s, None)?;
            if lat.terminal.is_some() {
                continue;
            }
            match lat.reach_with_witness_full_diag(
                &key,
                cs_key.as_ref(),
                pcb_key.as_ref(),
                spell_key.as_ref(),
                eff_wit,
            )? {
                Ok(at) => {
                    let mut tw = None;
                    if let Some(infs) = rooted_twin() {
                        let id = self.twin_n * 64 + self.wid as u64;
                        self.twin_n += 1;
                        tw = Some((id, self.cfg.rooted.inflight));
                        for &inf in infs {
                            let mut l2 = self.make_rooted_lattice(lat.start.clone(), None)?;
                            if let Some(at2) = l2.reach_with_witness_full(
                                &key,
                                cs_key.as_ref(),
                                pcb_key.as_ref(),
                                spell_key.as_ref(),
                                eff_wit,
                            )? {
                                let now = Instant::now();
                                self.twin.push(Task::Rooted {
                                    lat: l2,
                                    r: Rooted::new(at2),
                                    tw: Some((id, inf)),
                                    group_keys: Vec::new(),
                                    group_witness: None,
                                    started_at: now,
                                    last_progress_at: now,
                                    last_progress: (0, 0),
                                    active_ns: 0,
                                });
                            }
                        }
                    }
                    let now = Instant::now();
                    return Ok(Some(Task::Rooted {
                        lat,
                        r: Rooted::new(at),
                        tw,
                        group_keys: Vec::new(),
                        group_witness: None,
                        started_at: now,
                        last_progress_at: now,
                        last_progress: (0, 0),
                        active_ns: 0,
                    }));
                }
                Err(diag) => {
                    let gh = Self::rooted_group_hash(&lat.start);
                    let entry = self.rooted_group_pcb_ng.entry(gh).or_default();
                    lat.export_carried_pcb_nogoods(entry);
                    self.record_rooted_unreached(
                        "queue",
                        &lat,
                        &key,
                        cs_key.as_ref(),
                        pcb_key.as_ref(),
                        spell_key.as_ref(),
                        eff_wit.is_some(),
                        &diag,
                    );
                }
            }
        }
    }

    /// The tier-2 phase: searches from the queue until it is empty or the
    /// deadline passes (searches already started finish).
    fn rooted_phase(&mut self, eval: &dyn LatticeEval) -> Result<()> {
        self.use_match_equity = eval.use_match_equity_wrapper();
        let p = self.cfg.pipeline.max(1);
        let mut phase = RootedPhaseGroups::new(p, self.rooted_pool);
        let res = self.rooted_phase_inner(eval, &mut phase);
        match &res {
            Ok(()) => {
                phase.abort_on_drop = false;
            }
            Err(e) => {
                let twin_held = drain_held_rooted_keys(&mut self.twin);
                if let Some(pool) = self.rooted_pool {
                    pool.dec_left_by(twin_held);
                    pool.abort();
                }
                eprintln!("rooted worker {} error: {e:#}", self.wid);
            }
        }
        res
    }

    fn rooted_phase_inner(
        &mut self,
        eval: &dyn LatticeEval,
        phase: &mut RootedPhaseGroups<'_>,
    ) -> Result<()> {
        let p = phase.groups.len().max(1);
        let target_tasks = self.cfg.rooted_tasks.max(1);
        for i in 0..target_tasks {
            if self.rooted_pool.is_some_and(RootedPool::is_aborted) {
                break;
            }
            match self.next_rooted()? {
                Some(t) => phase.groups[i % p].tasks.push(t),
                None => break,
            }
        }
        let mut g = 0;
        loop {
            if self.rooted_pool.is_some_and(RootedPool::is_aborted) {
                phase.release_held();
                let twin_held = drain_held_rooted_keys(&mut self.twin);
                if let Some(pool) = self.rooted_pool {
                    pool.dec_left_by(twin_held);
                }
                return Ok(());
            }
            let any_active = phase
                .groups
                .iter()
                .any(|x| !x.tasks.is_empty() || x.inflight.is_some());
            let more_pending = !self.deadline.is_some_and(|d| Instant::now() >= d)
                && self
                    .rooted_pool
                    .is_some_and(|pool| !pool.is_aborted() && pool.left() > 0);
            if !any_active && !more_pending {
                break;
            }
            let grp = &mut phase.groups[g];
            if let Some(f) = grp.inflight.take() {
                self.feed(&mut grp.tasks, f)?;
            }
            if self.rooted_pool.is_some_and(RootedPool::is_aborted) {
                continue;
            }
            self.donate_rooted_tail(&mut grp.tasks);
            let grp_cap = (target_tasks + p - 1 - g) / p;
            if grp.tasks.len() < grp_cap {
                let can_pop = !self.twin.is_empty()
                    || self
                        .rooted_pool
                        .is_some_and(|pool| !pool.is_aborted() && pool.q_len() > 0);
                if can_pop {
                    let need = grp_cap - grp.tasks.len();
                    for _ in 0..need {
                        match self.next_rooted()? {
                            Some(t) => grp.tasks.push(t),
                            None => break,
                        }
                    }
                }
            }
            if !grp.tasks.is_empty() {
                let f = self.submit_round(&mut grp.tasks, &mut grp.deferred, eval)?;
                grp.idle = f.idle;
                grp.inflight = Some(f);
            } else {
                grp.idle = false;
            }
            let all_empty = phase
                .groups
                .iter()
                .all(|x| x.tasks.is_empty() && x.inflight.is_none());
            if all_empty
                || (phase.groups.iter().all(|x| x.tasks.is_empty() || x.idle)
                    && phase.groups.iter().any(|x| x.idle))
            {
                thread::sleep(Duration::from_micros(250));
            }
            g = (g + 1) % p;
        }
        self.t1w.flush()?;
        if let Some(w) = self.t2m.as_mut() {
            w.flush()?;
        }
        if let Some(w) = self.t2j.as_mut() {
            w.flush()?;
        }
        for w in self
            .t2l
            .iter_mut()
            .chain(self.t2u.iter_mut())
            .chain(self.t2n.iter_mut())
            .chain(self.t2p.iter_mut())
        {
            w.flush()?;
        }
        for w in [
            self.t2x.as_mut(),
            self.t2y.as_mut(),
            self.t2r.as_mut(),
            self.t2v.as_mut(),
            self.t2s.as_mut(),
            self.t2c.as_mut(),
            self.t2d.as_mut(),
            self.t2e.as_mut(),
        ]
        .into_iter()
        .flatten()
        {
            w.flush()?;
        }
        self.flush_logs()?;
        if let Some(b) = self.t2b.as_mut() {
            b.flush()?;
        }
        if let Some(h) = self.t2h.as_mut() {
            h.flush()?;
        }
        if let Some(k) = self.t2k.as_mut() {
            k.flush()?;
        }
        self.t2w.flush()
    }

    /// Partial-turn value targets from a tier-2 record (see
    /// `GenConfig::view_min_visits`). Values are the turn mover's, as the
    /// bridge reads them: a kid that starts the next turn is flipped.
    fn view_targets(&mut self, r: &T2Record) -> Result<()> {
        let min = self.cfg.view_min_visits;
        if min == 0 {
            return Ok(());
        }
        let mut rec = Vec::new();
        let mut put = |w: &mut ChunkWriter, c: &StepState, v: f32, n: f32| -> Result<()> {
            rec.clear();
            crate::stepsp::encode_record(&c.view(), v, 0.0, n as u32, &mut rec);
            w.buf.extend_from_slice(&rec);
            w.added()
        };
        let mut k = 0;
        // Sink-return means only, from at least `min` returns.
        if r.ns >= min as f32 && !r.node.is_terminal() {
            put(&mut self.t1w, &r.node, r.q, r.ns)?;
            k += 1;
        }
        for &(cell, slot, _, q, ns) in &r.kids {
            if ns < min as f32 {
                continue;
            }
            let c = r.node.with_next(cell).child_unchecked(slot);
            if c.is_terminal() {
                continue;
            }
            let v = if c.flipped != r.node.flipped {
                1.0 - q
            } else {
                q
            };
            put(&mut self.t1w, &c, v, ns)?;
            k += 1;
        }
        self.c.t1_records.fetch_add(k, Relaxed);
        self.c.view_records.fetch_add(k, Relaxed);
        Ok(())
    }

    /// A searched turn's tier-1 records: the root's value, energy groups,
    /// and interior turns searched deeply enough.
    fn record_turn(&mut self, t1: &mut Tier1) -> Result<()> {
        self.record_turn_skip(t1, None)
    }

    /// Record qualifying interior (`i > 0`) `t1e` and `t1_min_visits` targets
    /// outside `skip_subtree`, so pruned subtrees are recorded once (including
    /// when a `--keep-tree` fast PCR turn prunes nodes inherited from a full turn).
    fn record_interior_skip(&mut self, t1: &Tier1, skip_subtree: Option<u32>) -> Result<()> {
        self.record_interior_skip_ex(t1, skip_subtree, true)
    }

    fn record_interior_skip_ex(
        &mut self,
        t1: &Tier1,
        skip_subtree: Option<u32>,
        allow_energy: bool,
    ) -> Result<()> {
        let is_spells = t1.nodes[0].state.base.spells_enabled;
        // Under spells, interior T1 harvesting requires active PW chance (`c_ch1 > 0.0`);
        // legacy Wave-4 single-world determinization (`c_ch1 == 0.0`) must never emit
        // interior training targets. Interior `t1e` energy groups stay OFF under spells.
        if is_spells && t1.params.c_ch1 <= 0.0 {
            return Ok(());
        }
        let want_e = !is_spells && allow_energy && self.cfg.lview && self.cfg.energy_min_visits > 0;
        let want_v = self.cfg.t1_min_visits > 0 && !self.cfg.harvest_t1;
        if (!want_e && !want_v) || t1.nodes.len() <= 1 {
            return Ok(());
        }
        let mut skip = vec![false; t1.nodes.len()];
        if let Some(root_skip) = skip_subtree {
            let mut stack = vec![root_skip];
            while let Some(u) = stack.pop() {
                let ui = u as usize;
                if ui < skip.len() && !skip[ui] {
                    skip[ui] = true;
                    for &c in &t1.nodes[ui].children {
                        stack.push(c);
                    }
                    // Mirror `Tier1::reroot`: a `MergeProxy` inside `skip_subtree` carries its
                    // canonical `MergedWorld` (and all its descendants) into the next turn, so
                    // mark `canon_chance` skipped to prevent double-recording across turns.
                    if t1.nodes[ui].chance_kind == ChanceKind::MergeProxy {
                        let cc = t1.nodes[ui].canon_chance;
                        if cc != NONE {
                            stack.push(cc);
                        }
                    }
                }
            }
        }
        if want_e {
            let min = self.cfg.energy_min_visits;
            for (i, nd) in t1.nodes.iter().enumerate().skip(1) {
                if skip[i]
                    || nd.n < min
                    || nd.children.len() < 2
                    || nd.terminal.is_some()
                    || nd.state.is_terminal()
                    || nd.state.stage == Stage::PickNecro
                {
                    continue;
                }
                self.energy_group(t1, i as u32)?;
            }
        }
        if want_v {
            if is_spells {
                self.record_spell_interior_v(t1, &skip)?;
            } else {
                for (i, node) in t1.nodes.iter().enumerate().skip(1) {
                    if skip[i]
                        || node.n < self.cfg.t1_min_visits
                        || node.terminal.is_some()
                        || node.state.is_terminal()
                    {
                        continue;
                    }
                    let v = match (self.cfg.target_shrink, self.cfg.t1_turn_min) {
                        (Some((a, b, m)), _) => t1.shrink_value(i as u32, a, b, m),
                        (None, 0) => node.q(),
                        (None, m) => t1.max_value_min(i as u32, m).unwrap_or_else(|| node.q()),
                    };
                    self.push_t1_direct(&node.state, v as f32, node.n)?;
                    self.c.t1_records.fetch_add(1, Relaxed);
                    self.c.t1_interior_records.fetch_add(1, Relaxed);
                }
            }
        }
        Ok(())
    }

    /// Wave 48: Spell-safe interior T1 value harvesting (`outcome == 0`).
    ///
    /// Emits ONLY expanded, non-chance, non-terminal, non-skipped interior decision nodes
    /// (`done_n >= t1_min_visits`, `!children.is_empty()`, finite `done_q`) from three leak-free
    /// buckets:
    /// 1. Pre-chance Hero nodes (`!has_chance_ancestor(i)` and `node.state.flipped == root.flipped`,
    ///    e.g. `PickNecro -> Turn 0` or `same_side` multi-point board resets).
    /// 2. Ply-1 Opponent decision children of `ChanceKind::RootWorld` (`<= MAX_SPELL_INTERIOR_PER_CHANCE`
    ///    per `RootWorld` parent, tie-broken by `(done_n desc, world_idx asc, node_idx asc)`).
    /// 3. Ply-2 Hero decision children of `ChanceKind::MergedWorld` (`<= MAX_SPELL_INTERIOR_PER_CHANCE`
    ///    per `MergedWorld` parent, same deterministic tie-break).
    ///
    /// Never emits `is_chance` nodes, `ChanceKind::OfferDraw` descendants, or `LegacyFixedK` children.
    fn record_spell_interior_v(&mut self, t1: &Tier1, skip: &[bool]) -> Result<()> {
        let min_visits = self.cfg.t1_min_visits;
        let root_flipped = t1.nodes[0].state.flipped;
        let mut pre_chance: Vec<(u32, u32, f64)> = Vec::new();
        let mut by_chance_parent: HashMap<u32, Vec<(u32, u16, u32, f64)>> = HashMap::new();

        for (i, node) in t1.nodes.iter().enumerate().skip(1) {
            if skip[i]
                || node.is_chance
                || node.terminal.is_some()
                || node.state.is_terminal()
                || node.children.is_empty()
            {
                continue;
            }
            let done_n = node.done_n();
            if done_n < min_visits {
                continue;
            }
            let Some(q_done) = node.done_q() else {
                continue;
            };
            let idx = i as u32;
            let parent = node.parent;
            let eligible_chance_parent = if parent != NONE {
                matches!(
                    t1.nodes[parent as usize].chance_kind,
                    ChanceKind::RootWorld | ChanceKind::MergedWorld
                )
            } else {
                false
            };
            let is_pre_chance_hero = !eligible_chance_parent
                && !t1.has_chance_ancestor(idx)
                && node.state.flipped == root_flipped;
            if !eligible_chance_parent && !is_pre_chance_hero {
                continue;
            }
            let v = match (self.cfg.target_shrink, self.cfg.t1_turn_min) {
                (Some((a, b, m)), _) => t1.shrink_value(idx, a, b, m),
                (None, 0) => q_done,
                (None, m) => t1.max_value_min(idx, m).unwrap_or(q_done),
            };
            if !v.is_finite() {
                continue;
            }
            if is_pre_chance_hero {
                pre_chance.push((idx, done_n, v));
            } else {
                by_chance_parent
                    .entry(parent)
                    .or_default()
                    .push((done_n, node.world_idx, idx, v));
            }
        }

        for (idx, done_n, v) in pre_chance {
            self.push_t1_direct(&t1.nodes[idx as usize].state, v as f32, done_n)?;
            self.c.t1_records.fetch_add(1, Relaxed);
            self.c.t1_interior_records.fetch_add(1, Relaxed);
        }

        let mut chance_parents: Vec<(u32, Vec<(u32, u16, u32, f64)>)> =
            by_chance_parent.into_iter().collect();
        chance_parents.sort_unstable_by_key(|&(par, _)| par);
        for (_par, mut cands) in chance_parents {
            cands.sort_unstable_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            for (done_n, _wi, idx, v) in cands.into_iter().take(MAX_SPELL_INTERIOR_PER_CHANCE) {
                self.push_t1_direct(&t1.nodes[idx as usize].state, v as f32, done_n)?;
                self.c.t1_records.fetch_add(1, Relaxed);
                self.c.t1_interior_records.fetch_add(1, Relaxed);
            }
        }
        Ok(())
    }

    /// Like [`Self::record_turn`], skipping interior records in `skip_subtree`
    /// when `--keep-tree` carries that subtree into the next turn (so kept nodes
    /// are recorded once at their final visit count rather than twice).
    fn record_turn_skip(&mut self, t1: &mut Tier1, skip_subtree: Option<u32>) -> Result<()> {
        self.record_turn_skip_ex(t1, skip_subtree, false)
    }

    fn record_turn_skip_ex(
        &mut self,
        t1: &mut Tier1,
        skip_subtree: Option<u32>,
        decided_stopped: bool,
    ) -> Result<()> {
        dump_t1_log(t1);
        let root = &t1.nodes[0];
        self.c.turns.fetch_add(1, Relaxed);
        let rv = match (self.cfg.target_shrink, self.cfg.t1_turn_min) {
            (Some((a, b, m)), _) => t1.shrink_value(0, a, b, m),
            (None, 0) => t1.root_value(),
            (None, m) => t1.max_value_min(0, m).unwrap_or_else(|| t1.root_value()),
        };
        if self.cfg.t1_final {
            self.pending.entry(root.state.salt).or_default().push((root.state.clone(), root.n));
        } else if self.cfg.lview || self.arb_data {
            self.push_lv_t1_pending(&root.state, rv as f32, root.n);
        } else {
            self.push_t1_direct(&root.state, rv as f32, root.n)?;
        }
        // Root energy target (i == 0). Always skip `t1e` on decided-stopped turns
        // (even when `energy_min_visits == 0`), since training's `--energy-min-group-visits`
        // drops low-visit decided stops anyway.
        let emit_root_e = !decided_stopped;
        if self.cfg.lview
            && emit_root_e
            && root.n >= 1
            && root.children.len() >= 2
            && root.terminal.is_none()
            && !root.state.is_terminal()
            && root.state.stage != Stage::PickNecro
        {
            self.energy_group(t1, 0)?;
        }
        self.c.t1_records.fetch_add(1, Relaxed);
        if self.cfg.t2_backfill > 0 {
            self.backfill_t2(t1)?;
        }
        // Interior energy & value targets (`i > 0`, omitting kept `skip_subtree`).
        self.record_interior_skip_ex(t1, skip_subtree, !decided_stopped)?;
        Ok(())
    }

    /// [`GenConfig::t2_backfill`]: tier-2 records from the root lattice of a
    /// finished tier-1 search, targets from the turns it found (values for
    /// the lattice's mover), the most visited nodes first.
    fn backfill_t2(&mut self, t1: &mut Tier1) -> Result<()> {
        if t1.nodes[0].children.len() < 2 {
            return Ok(());
        }
        let turns: Vec<(u32, Key, f32, f32)> = t1.nodes[0]
            .children
            .iter()
            .filter_map(|&c| {
                let ch = &t1.nodes[c as usize];
                if ch.sink == NONE {
                    return None;
                }
                Some((
                    ch.sink,
                    t1.lattice(0).nodes[ch.sink as usize].key,
                    ch.q_for_parent() as f32,
                    ch.ne() as f32,
                ))
            })
            .collect();
        let l = t1.lattice(0);
        // deep games: each record's n is its share of the root's visits (GenConfig::deep_t2_backfill)
        let ntot: f32 = turns.iter().map(|t| t.3).sum();
        // (visits below, node) for expanded inner nodes with a turn below.
        let mut cand: Vec<(f32, u32)> = Vec::new();
        for (j, nd) in l.nodes.iter().enumerate() {
            if nd.kind != Kind::Inner || !nd.expanded || nd.kids.len() < 2 {
                continue;
            }
            let is_spell = nd.stage.is_joint_stage();
            let n: f32 = turns
                .iter()
                .filter(|t| {
                    if is_spell {
                        l.joint_node_is_ancestor(j as u32, t.0)
                    } else {
                        t.1.includes(&nd.key)
                            && (nd.stage != Stage::Spawns || l.nodes[t.0 as usize].cs_id == nd.cs_id)
                    }
                })
                .map(|t| t.3)
                .sum();
            if n > 0.0 {
                cand.push((n, j as u32));
            }
        }
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut k = 0;
        for &(n, j) in cand.iter().take(self.cfg.t2_backfill as usize) {
            t1.lattice_mut(0).ensure_state(j);
            let l = t1.lattice(0);
            let nd = &l.nodes[j as usize];
            let is_spell = nd.stage.is_joint_stage();
            let below: Vec<&(u32, Key, f32, f32)> = turns
                .iter()
                .filter(|t| {
                    if is_spell {
                        l.joint_node_is_ancestor(j, t.0)
                    } else {
                        t.1.includes(&nd.key)
                            && (nd.stage != Stage::Spawns || l.nodes[t.0 as usize].cs_id == nd.cs_id)
                    }
                })
                .collect();
            let q = below.iter().map(|t| t.2).fold(f32::NEG_INFINITY, f32::max);
            let kids = nd
                .kids
                .iter()
                .filter(|kd| !kd.dead)
                .map(|kd| {
                    let (mut kn, mut kq, mut ks) = (0f32, f32::NEG_INFINITY, 0f32);
                    for t in &below {
                        let matched = if is_spell {
                            l.joint_kid_matches_node(j, kd.choice, kd.cell, t.0)
                        } else {
                            t.1.mask >> kd.var & 1 == 1 && t.1.get(kd.var as usize) == kd.choice
                        };
                        if matched {
                            kn += t.3;
                            kq = kq.max(t.2);
                            ks += 1.0;
                        }
                    }
                    (kd.cell, kd.choice, kn, if ks > 0.0 { kq } else { -1.0 }, ks)
                })
                .collect::<Vec<_>>();
            if kids.iter().filter(|x| x.4 > 0.0).count() == 0 {
                continue;
            }
            let rec = T2Record {
                node: nd.state().clone(),
                kids,
                n: if self.cfg.deep_game { n / ntot.max(1.0) } else { n },
                q,
                ns: below.len() as f32,
            };
            let lview = self.cfg.lview;
            let w = self.t2b.as_mut().expect("t2b writer");
            encode_t2(&l.start, &rec, w, lview, self.lview_v2)?;
            k += 1;
        }
        self.c.t2_backfilled.fetch_add(k, Relaxed);
        Ok(())
    }

    /// [`GenConfig::kid_floor`]: bring the next live kid of the base `at`
    /// short of the floor up to it, the root focused on that kid. Returns
    /// whether visits are wanted (`started` set for them); the focus is off
    /// once every kid is done or given up (no progress since its last turn).
    fn kid_floor(&mut self, t1: &mut Tier1, at: u32, started: &mut u32) -> Result<bool> {
        let floor = self.cfg.kid_floor;
        let nk = t1.lattice(0).nodes[at as usize].kids.len();
        for i in 0..nk {
            if t1.lattice(0).nodes[at as usize].kids[i].dead {
                continue;
            }
            let Some(c) = t1.lattice_mut(0).step_to(at, i)? else {
                continue;
            };
            if t1.floor_skip.contains(&c) {
                continue;
            }
            t1.focus = c;
            let (_, have) = t1.focus_counts();
            let stuck = t1.floor_last == (c, have) || (t1.focus_dead && t1.floor_last.0 == c);
            if have >= floor || stuck {
                t1.floor_skip.push(c);
                t1.focus = NONE;
                t1.focus_dead = false;
                if stuck && have < floor {
                    self.c.floor_stuck.fetch_add(1, Relaxed);
                }
                continue;
            }
            t1.floor_last = (c, have);
            t1.focus_dead = false;
            *started = self.step_budget().saturating_sub(floor - have);
            self.c
                .floor_visits
                .fetch_add(u64::from(floor - have), Relaxed);
            return Ok(true);
        }
        t1.focus = NONE;
        t1.focus_dead = false;
        Ok(false)
    }

    /// [`GenConfig::kid_floor`]: the base `at`'s t2k/ record (see there).
    fn kid_record(&mut self, t1: &mut Tier1, at: u32) -> Result<()> {
        let m = self.cfg.kid_floor as usize;
        t1.lattice_mut(0).ensure_state(at);
        let lat = t1.lattice(0);
        let ln = &lat.nodes[at as usize];
        // The root's turns (all below `at`): key and tier-1 node.
        let turns: Vec<(Key, u32)> = t1.nodes[0]
            .children
            .iter()
            .filter_map(|&c| {
                let sink = t1.nodes[c as usize].sink;
                (sink != NONE).then(|| (lat.nodes[sink as usize].key, c))
            })
            .collect();
        let mut kids = Vec::new();
        for kd in ln.kids.iter().filter(|k| !k.dead) {
            let under: Vec<u32> = turns
                .iter()
                .filter(|t| t.0.mask >> kd.var & 1 == 1 && t.0.get(kd.var as usize) == kd.choice)
                .map(|t| t.1)
                .collect();
            let mut times: Vec<u32> = under
                .iter()
                .flat_map(|&c| t1.nodes[c as usize].log.iter().map(|e| e.0))
                .collect();
            let kn = times.len() as f32;
            let tv = if times.len() >= m {
                times.select_nth_unstable(m - 1);
                let tm = times[m - 1];
                under
                    .iter()
                    .filter(|&&c| {
                        t1.nodes[c as usize]
                            .log
                            .first()
                            .map_or(false, |e| e.0 <= tm)
                    })
                    .map(|&c| 1.0 - t1.max_value_at(c, tm))
                    .fold(f32::NEG_INFINITY, f32::max)
            } else {
                -1.0
            };
            kids.push((kd.cell, kd.choice, kn, tv, if tv < 0.0 { 0.0 } else { 1.0 }));
        }
        if kids.iter().filter(|k| k.3 >= 0.0).count() < 2 {
            return Ok(());
        }
        // The node value: as the harvest's.
        let vals: Vec<(f32, f32)> = turns
            .iter()
            .map(|t| {
                let ch = &t1.nodes[t.1 as usize];
                ((1.0 - ch.q()) as f32, ch.ne() as f32)
            })
            .filter(|x| x.1 > 0.0)
            .collect();
        let tmin = self.cfg.harvest_turn_min as f32;
        let q = vals
            .iter()
            .filter(|x| x.1 >= tmin)
            .map(|x| x.0)
            .fold(f32::NEG_INFINITY, f32::max);
        let q = if q.is_finite() {
            q
        } else {
            vals.iter().map(|x| x.0).fold(f32::NEG_INFINITY, f32::max)
        };
        let rec = T2Record {
            node: ln.state().clone(),
            kids,
            n: vals.iter().map(|x| x.1).sum(),
            q,
            ns: vals.len() as f32,
        };
        let lview = self.cfg.lview;
        encode_t2(
            &lat.start,
            &rec,
            self.t2k.as_mut().expect("t2k writer"),
            lview,
            self.lview_v2,
        )?;
        self.c.kid_records.fetch_add(1, Relaxed);
        Ok(())
    }

    /// [`GenConfig::harvest_min`]: the base moves from lattice node `at` to
    /// its child `c`: the root lattice's nodes below `at` but not `c`, and
    /// the subtrees of the turns that leave the search.
    fn harvest_move(&mut self, t1: &mut Tier1, at: u32, c: u32) -> Result<()> {
        let lat = t1.lattice(0);
        let (ak, ck) = (lat.nodes[at as usize].key, lat.nodes[c as usize].key);
        let dropped: Vec<u32> = t1.nodes[0]
            .children
            .iter()
            .copied()
            .filter(|&x| {
                let sink = t1.nodes[x as usize].sink;
                sink == NONE || !lat.nodes[sink as usize].key.includes(&ck)
            })
            .collect();
        self.harvest_lattice(t1, 0, 1, |k: &Key| k.includes(&ak) && !k.includes(&ck))?;
        for x in dropped {
            self.harvest_subtree(t1, x)?;
        }
        Ok(())
    }

    /// Harvest the lattices of tier-1 node `x` and its descendants (those
    /// with fewer visits than [`GenConfig::harvest_min`] hold no node that
    /// qualifies, nor do their descendants).
    fn harvest_subtree(&mut self, t1: &mut Tier1, x: u32) -> Result<()> {
        let t1min = if self.cfg.harvest_t1 {
            self.cfg.t1_min_visits.max(1)
        } else {
            u32::MAX
        };
        let mut stack = vec![x];
        while let Some(y) = stack.pop() {
            let nd = &t1.nodes[y as usize];
            if (nd.n < self.cfg.harvest_min && nd.n < t1min) || nd.terminal.is_some() {
                continue;
            }
            stack.extend(nd.children.iter().copied());
            if nd.n >= t1min && !nd.state.is_terminal() {
                self.t1_node_record(t1, y)?;
            }
            if t1.nodes[y as usize].n >= self.cfg.harvest_min {
                self.harvest_lattice(t1, y, 2, |_: &Key| true)?;
            }
        }
        Ok(())
    }

    /// Tier-1 node `i`'s energy group: its children (complete turns), their
    /// visits and values.
    fn energy_group(&mut self, t1: &Tier1, i: u32) -> Result<()> {
        let nd = &t1.nodes[i as usize];
        if i == 0 {
            if let Some(w) = self.rootdump.as_mut() {
                // LATGEN_ROOT_DUMP (2026-11-14, repeatability): the root and each child by position (resulting state),
                // with visits -- turns that reach one position are one child, whatever their declarations.
                use playground_core::Game;
                use std::hash::{Hash, Hasher};
                use std::io::Write;
                let h = |s: &StepState| {
                    let mut x = std::collections::hash_map::DefaultHasher::new();
                    crate::game::Minions::encode_state(&s.real_base()).hash(&mut x);
                    x.finish()
                };
                write!(w, "{:016x}", h(&nd.state))?;
                for &c in &nd.children {
                    let ch = &t1.nodes[c as usize];
                    write!(w, " {:016x}:{}", h(&ch.state), ch.n)?;
                    if ch.n >= 3 {
                        // Well-visited children's whole position (near-duplicate turns, 2026-11-14).
                        let b = crate::game::Minions::encode_state(&ch.state.real_base());
                        write!(w, ":")?;
                        for x in b {
                            write!(w, "{x:02x}")?;
                        }
                    }
                }
                writeln!(w)?;
            }
        }
        let (real_kids_cnt, real_kids_ne) = nd.children.iter().fold((0usize, 0.0f64), |(cnt, ne), &c| {
            let ch = &t1.nodes[c as usize];
            if ch.sink != NONE {
                (cnt + 1, ne + ch.ne())
            } else {
                (cnt, ne)
            }
        });
        if real_kids_cnt < 2 {
            return Ok(());
        }
        if self.cfg.energy_min_visits > 0 && real_kids_ne < f64::from(self.cfg.energy_min_visits) {
            return Ok(());
        }
        let root_ne = if real_kids_cnt < nd.children.len() {
            real_kids_ne
        } else {
            nd.ne()
        };
        let pri = t1.priors(i);
        let lat = t1.lattice(i);
        // LATGEN_ENERGY_SMOOTH=D (2026-11-14): near-duplicate turns (positions within D board cells, cell or unit
        // state) split a plan's visits, and two searches' top turns are the same plan only half the time. Each
        // child's record then carries, in its static-value slot, the visits beyond the first pooled over its
        // siblings within D cells (learner --energy-target smooth).
        let smooth: Option<Vec<f32>> = std::env::var("LATGEN_ENERGY_SMOOTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|d| {
                let n = NUM_CELLS;
                let pos: Vec<Vec<u8>> = nd
                    .children
                    .iter()
                    .map(|&c| Minions::encode_state(&t1.nodes[c as usize].state.real_base())[..2 * n].to_vec())
                    .collect();
                let vis: Vec<f32> = nd.children.iter().map(|&c| (t1.nodes[c as usize].n as f32 - 1.0).max(0.0)).collect();
                (0..pos.len())
                    .map(|a| {
                        (0..pos.len())
                            .filter(|&b| {
                                vis[b] > 0.0
                                    && (0..n).filter(|&x| pos[a][x] != pos[b][x] || pos[a][n + x] != pos[b][n + x]).count() <= d
                            })
                            .map(|b| vis[b])
                            .sum()
                    })
                    .collect()
            });
        let mut emitted = 0usize;
        if self.arb_data {
            let (mlrs_entry, side) = canonical_roster_entry(&nd.state);
            let ridx = self.t1e.intern_roster(mlrs_entry)?;
            let turn_in = arb_turn_inputs(&nd.state.base);
            if self.spells_v2 {
                encode_mlae_record_v2(
                    0,
                    side,
                    ridx,
                    [root_ne as f32, nd.q() as f32, f32::NAN, 1.0],
                    &turn_in.rscal,
                    &turn_in.rboard,
                    &turn_in.rterr,
                    &turn_in.rreinf,
                    &turn_in.rspell,
                    &turn_in.rdur,
                    &mut self.t1e.buf,
                );
            } else {
                encode_mlae_record(
                    0,
                    side,
                    ridx,
                    [root_ne as f32, nd.q() as f32, f32::NAN, 1.0],
                    &turn_in.rscal,
                    &turn_in.rboard,
                    &turn_in.rterr,
                    &turn_in.rreinf,
                    &mut self.t1e.buf,
                );
            }
            for (k, &c) in nd.children.iter().enumerate() {
                let ch = &t1.nodes[c as usize];
                if ch.sink == NONE {
                    continue;
                }
                let node_in = arb_decl_inputs(&nd.state, ch.state.done());
                let sv = match &smooth {
                    Some(s) => s[k],
                    None => lat.nodes[ch.sink as usize].value.unwrap_or(f32::NAN),
                };
                if self.spells_v2 {
                    encode_mlae_record_v2(
                        1,
                        side,
                        ridx,
                        [ch.ne() as f32, ch.q_for_parent() as f32, sv, pri[k] as f32],
                        &node_in.nscal,
                        &node_in.nfinal,
                        &node_in.nflags,
                        &node_in.nreinf,
                        &node_in.nspell,
                        &node_in.ndur,
                        &mut self.t1e.buf,
                    );
                } else {
                    encode_mlae_record(
                        1,
                        side,
                        ridx,
                        [ch.ne() as f32, ch.q_for_parent() as f32, sv, pri[k] as f32],
                        &node_in.nscal,
                        &node_in.nfinal,
                        &node_in.nflags,
                        &node_in.nreinf,
                        &mut self.t1e.buf,
                    );
                }
                emitted += 1;
            }
        } else {
            let (mut act, mut sc) = (Vec::with_capacity(MAX_ACTIVE), [0f32; N_SCALARS]);
            node_features_ver(&nd.state, self.lview_v2, &mut act, &mut sc);
            encode_energy(
                0,
                [root_ne as f32, nd.q() as f32, f32::NAN, 1.0],
                &act,
                &sc,
                &mut self.t1e.buf,
            );
            for (k, &c) in nd.children.iter().enumerate() {
                let ch = &t1.nodes[c as usize];
                if ch.sink == NONE {
                    continue;
                }
                decl_features_ver(&nd.state, ch.state.done(), self.lview_v2, &mut act, &mut sc);
                let sv = match &smooth {
                    Some(s) => s[k],
                    None => lat.nodes[ch.sink as usize].value.unwrap_or(f32::NAN),
                };
                encode_energy(
                    1,
                    [ch.ne() as f32, ch.q_for_parent() as f32, sv, pri[k] as f32],
                    &act,
                    &sc,
                    &mut self.t1e.buf,
                );
                emitted += 1;
            }
        }
        // Whole groups per chunk: flush only between groups.
        self.t1e.n += 1 + emitted;
        if self.t1e.n >= self.t1e.per_chunk {
            self.t1e.flush()?;
        }
        self.c.energy_groups.fetch_add(1, Relaxed);
        Ok(())
    }

    /// [`GenConfig::harvest_t1`]: tier-1 node `i`'s value record (as an
    /// interior turn's in [`Self::record_turn`]) and, with at least
    /// `energy_min_visits` (> 0), its energy group.
    fn t1_node_record(&mut self, t1: &Tier1, i: u32) -> Result<()> {
        let node = &t1.nodes[i as usize];
        let v = match (self.cfg.target_shrink, self.cfg.t1_turn_min) {
            (Some((a, b, m)), _) => t1.shrink_value(i, a, b, m),
            (None, 0) => node.q(),
            (None, m) => t1.max_value_min(i, m).unwrap_or_else(|| node.q()),
        };
        self.push_t1_direct(&node.state, v as f32, node.n)?;
        self.c.t1_records.fetch_add(1, Relaxed);
        self.c.t1_harvested.fetch_add(1, Relaxed);
        let em = self.cfg.energy_min_visits;
        if self.cfg.lview
            && em > 0
            && node.n >= em
            && node.children.len() >= 2
            && node.state.stage != Stage::PickNecro
        {
            self.energy_group(t1, i)?;
        }
        Ok(())
    }

    /// Records for tier-1 node `x`'s expanded lattice nodes that `keep`
    /// accepts and that have at least [`GenConfig::harvest_min`] tier-1
    /// visits below them (see there for the targets).
    /// `src` tags the records' kids (pad byte): 1 the root lattice's nodes,
    /// 2 a subtree's inner nodes, 3 a subtree lattice's own root.
    fn harvest_lattice(
        &mut self,
        t1: &mut Tier1,
        x: u32,
        src: u8,
        keep: impl Fn(&Key) -> bool,
    ) -> Result<()> {
        // `harvest_t2desc`: tier-2 sink returns below each candidate node and
        // through each of its kids (parallel to the node's kids).
        let desc: std::collections::HashMap<u32, (f32, Vec<f32>)> =
            match t1.nodes[x as usize].lattice.as_mut() {
                Some(l) if self.cfg.harvest_t2desc => {
                    let cand: Vec<u32> = (0..l.nodes.len() as u32)
                        .filter(|&i| {
                            let ln = &l.nodes[i as usize];
                            ln.kind == Kind::Inner && ln.expanded && keep(&ln.key)
                        })
                        .collect();
                    cand.into_iter()
                        .map(|i| {
                            let st = l.stats(i);
                            (
                                i,
                                (st.sn as f32, st.skids.iter().map(|k| k.0 as f32).collect()),
                            )
                        })
                        .collect()
                }
                _ => Default::default(),
            };
        if let Some(lat) = t1.nodes[x as usize].lattice.as_mut() {
            lat.restore_states();
        }
        let nd = &t1.nodes[x as usize];
        let Some(lat) = nd.lattice.as_ref() else {
            return Ok(());
        };
        // The searched turns: key, value for the lattice's mover, visits.
        let turns: Vec<(Key, f32, f32)> = nd
            .children
            .iter()
            .filter_map(|&c| {
                let ch = &t1.nodes[c as usize];
                (ch.n > 0 && ch.sink != NONE).then(|| {
                    if self.cfg.harvest_t2like {
                        // As tier 2's own records: the turn's initial
                        // (static) tier-1 value, one count per turn.
                        let v0 = ch
                            .terminal
                            .or_else(|| ch.log.first().map(|e| e.1))
                            .map_or(ch.q(), f64::from);
                        (
                            lat.nodes[ch.sink as usize].key,
                            edge_v(ch.same_side, v0) as f32,
                            1.0,
                        )
                    } else {
                        (
                            lat.nodes[ch.sink as usize].key,
                            ch.q_for_parent() as f32,
                            ch.n as f32,
                        )
                    }
                })
            })
            .collect();
        let min = self.cfg.harvest_min as f32;
        if !self.cfg.harvest_t2desc && turns.iter().map(|t| t.2).sum::<f32>() < min {
            return Ok(());
        }
        let lview = self.cfg.lview;
        let mut k = 0;
        // Exhausted nodes: expanded, and every live kid leads to a sink or an
        // exhausted node (memo: 0 unknown, 1 yes, 2 no; the lattice is a DAG).
        fn exhausted(lat: &Lattice, i: u32, memo: &mut Vec<u8>) -> bool {
            match memo[i as usize] {
                1 => return true,
                2 => return false,
                _ => {}
            }
            let ln = &lat.nodes[i as usize];
            let r = match ln.kind {
                Kind::Sink => true,
                Kind::Dead => false,
                Kind::Inner => {
                    ln.expanded
                        && ln.kids.iter().filter(|kd| !kd.dead).all(|kd| {
                            kd.node != NONE
                                && (lat.nodes[kd.node as usize].kind == Kind::Dead
                                    || exhausted(lat, kd.node, memo))
                        })
                }
            };
            memo[i as usize] = if r { 1 } else { 2 };
            r
        }
        let mut memo = vec![0u8; lat.nodes.len()];
        // Harvested nodes (key, node target) and their keys, for the implicit
        // parents.
        let mut trained: Vec<(Key, f32)> = Vec::new();
        let mut written: std::collections::HashSet<Key> = std::collections::HashSet::new();
        for (li, ln) in lat.nodes.iter().enumerate() {
            if ln.kind != Kind::Inner || !ln.expanded || !keep(&ln.key) {
                continue;
            }
            let below: Vec<&(Key, f32, f32)> =
                turns.iter().filter(|t| t.0.includes(&ln.key)).collect();
            let dsc = desc.get(&(li as u32));
            let n: f32 = match dsc {
                Some(d) => d.0,
                None => below.iter().map(|t| t.2).sum(),
            };
            // `harvest_exhausted`: every completion below is known, so the
            // targets are exact whatever the count.
            let full = self.cfg.harvest_exhausted && exhausted(lat, li as u32, &mut memo);
            if (n < min && !full) || below.is_empty() {
                continue;
            }
            if full && n < min {
                self.c
                    .harvested_exhausted
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let tm = if self.cfg.harvest_t2like {
                1.0
            } else {
                self.cfg.harvest_turn_min as f32
            };
            let q = below
                .iter()
                .filter(|t| t.2 >= tm)
                .map(|t| t.1)
                .fold(f32::NEG_INFINITY, f32::max);
            let q = if q.is_finite() {
                q
            } else {
                below.iter().map(|t| t.1).fold(f32::NEG_INFINITY, f32::max)
            };
            let kids = ln
                .kids
                .iter()
                .enumerate()
                .filter(|(_, kd)| !kd.dead)
                .map(|(ki, kd)| {
                    let kn: f32 = below
                        .iter()
                        .filter(|t| {
                            t.0.mask >> kd.var & 1 == 1 && t.0.get(kd.var as usize) == kd.choice
                        })
                        .map(|t| t.2)
                        .sum();
                    // The child's own net value: an inner node's expansion
                    // value, a sink's value.
                    let hk = self.cfg.harvest_kid_turns;
                    let tv = if self.cfg.harvest_t2like {
                        // The max initial value of the turns below the kid.
                        below
                            .iter()
                            .filter(|t| {
                                t.0.mask >> kd.var & 1 == 1 && t.0.get(kd.var as usize) == kd.choice
                            })
                            .map(|t| t.1)
                            .fold(-1.0, f32::max)
                    } else if hk > 0 {
                        // The child's turns: as a node's harvest target.
                        let ct: Vec<&&(Key, f32, f32)> = below
                            .iter()
                            .filter(|t| {
                                t.0.mask >> kd.var & 1 == 1 && t.0.get(kd.var as usize) == kd.choice
                            })
                            .collect();
                        let deep = ct.iter().filter(|t| t.2 >= tm).count();
                        if ct.iter().map(|t| t.2).sum::<f32>() < min
                            || (hk > 1 && deep < hk as usize)
                        {
                            -1.0
                        } else if deep > 0 {
                            ct.iter()
                                .filter(|t| t.2 >= tm)
                                .map(|t| t.1)
                                .fold(f32::NEG_INFINITY, f32::max)
                        } else {
                            ct.iter().map(|t| t.1).fold(f32::NEG_INFINITY, f32::max)
                        }
                    } else if !self.cfg.harvest_kids || kd.node == NONE {
                        -1.0
                    } else {
                        let cn = &lat.nodes[kd.node as usize];
                        match cn.kind {
                            Kind::Sink => cn.value.unwrap_or(-1.0),
                            _ if cn.own_v.is_finite() => cn.own_v,
                            _ => -1.0,
                        }
                    };
                    // Node values only (no --harvest-kids): no visits either,
                    // so no prior targets from abandoned branches.
                    let kn = if let Some(d) = dsc {
                        d.1.get(ki).copied().unwrap_or(0.0)
                    } else if self.cfg.harvest_t2like
                        || self.cfg.harvest_prior
                        || (self.cfg.harvest_kids && hk == 0)
                    {
                        kn
                    } else {
                        0.0
                    };
                    (kd.cell, kd.choice, kn, tv, if tv < 0.0 { 0.0 } else { 1.0 })
                })
                .collect();
            let rec = T2Record {
                node: ln.state().clone(),
                kids,
                n,
                q,
                ns: below.len() as f32,
            };
            let w = self.t2h.as_mut().expect("t2h writer");
            w.kid_tag = if ln.key.mask == 0 { src + 1 } else { src };
            let deep = below.iter().filter(|t| t.2 >= tm).count();
            w.kid_tag2 = (if deep > 0 { deep } else { below.len() }).min(255) as u8;
            encode_t2(&lat.start, &rec, w, lview, self.lview_v2)?;
            k += 1;
            if self.cfg.harvest_implicit {
                trained.push((ln.key, q));
                written.insert(ln.key);
            }
        }
        self.c.harvested.fetch_add(k, Relaxed);
        if self.cfg.harvest_implicit && !trained.is_empty() {
            self.harvest_implicit(t1, x, &turns, &trained, &written)?;
        }
        Ok(())
    }

    /// [`GenConfig::harvest_implicit`]: every parent of each trained node
    /// (key minus one commitment) that has no record of its own here gets a
    /// kid-only record: the trained node's target on its kid towards it.
    fn harvest_implicit(
        &mut self,
        t1: &mut Tier1,
        x: u32,
        turns: &[(Key, f32, f32)],
        trained: &[(Key, f32)],
        written: &std::collections::HashSet<Key>,
    ) -> Result<()> {
        let t0 = std::time::Instant::now();
        let mut want: HashMap<Key, Vec<(u8, u8, f32)>> = HashMap::new();
        for &(key, q) in trained {
            let mut m = key.mask;
            while m != 0 {
                let v = m.trailing_zeros() as usize;
                m &= m - 1;
                let p = key.without(v);
                if !written.contains(&p) {
                    want.entry(p).or_default().push((v as u8, key.get(v), q));
                }
            }
        }
        let mut parents: Vec<(Key, Vec<(u8, u8, f32)>)> = want.into_iter().collect();
        parents.sort_unstable_by_key(|p| (p.0.mask, p.0.packed));
        let lview = self.cfg.lview;
        let tm = self.cfg.harvest_turn_min as f32;
        let (mut recs, mut kids_t) = (0u64, 0u64);
        let lat = t1.lattice_mut(x);
        for (pk, targets) in parents {
            let n = match lat.find(&pk) {
                Some(n) if lat.nodes[n as usize].prepared => {
                    Some(n).filter(|&n| lat.nodes[n as usize].kind == Kind::Inner)
                }
                _ => lat.reach_prepared(pk)?,
            };
            let Some(n) = n else { continue };
            lat.ensure_state(n);
            let nd = &lat.nodes[n as usize];
            let mut hit = 0u64;
            let kids: Vec<(u8, u8, f32, f32, f32)> = nd
                .kids
                .iter()
                .filter(|kd| !kd.dead)
                .map(|kd| {
                    let tv = targets
                        .iter()
                        .find(|t| t.0 == kd.var && t.1 == kd.choice)
                        .map_or(-1.0, |t| t.2);
                    if tv >= 0.0 {
                        hit += 1;
                    }
                    (
                        kd.cell,
                        kd.choice,
                        0.0,
                        tv,
                        if tv < 0.0 { 0.0 } else { 1.0 },
                    )
                })
                .collect();
            if hit == 0 {
                continue;
            }
            let below: Vec<&(Key, f32, f32)> = turns.iter().filter(|t| t.0.includes(&pk)).collect();
            let rec = T2Record {
                node: nd.state().clone(),
                kids,
                n: below.iter().map(|t| t.2).sum(),
                q: -1.0,
                ns: below.len() as f32,
            };
            let w = self.t2h.as_mut().expect("t2h writer");
            w.kid_tag = 4;
            let deep = below.iter().filter(|t| t.2 >= tm).count();
            w.kid_tag2 = (if deep > 0 { deep } else { below.len() }).min(255) as u8;
            encode_t2(&lat.start, &rec, w, lview, self.lview_v2)?;
            recs += 1;
            kids_t += hit;
        }
        self.c.harvested_implicit.fetch_add(recs, Relaxed);
        self.c.implicit_kids.fetch_add(kids_t, Relaxed);
        self.c
            .implicit_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }

    /// Stepwise self-play ([`GenConfig::stepwise`]), after the search at
    /// `t1.root_at`: record it, commit one variable, and restrict the search
    /// below it. Some: the turn is over (the next task); None: search on.
    fn step(
        &mut self,
        t1: &mut Tier1,
        started: &mut u32,
        step: &mut u32,
        recorded: &mut u32,
    ) -> Result<Option<Next>> {
        if *step == 0 && t1.root_at == 0 && *recorded == NONE {
            // The whole turn's search: the records a plain search writes
            // (with `harvest_t1`, at the end of the turn instead).
            if !self.cfg.harvest_t1 {
                self.record_turn(t1)?;
            }
            *recorded = NONE - 1;
        }
        loop {
            if t1.root_dead {
                // The last commitment no turn completes (refuted after it
                // was offered): back up and choose again there.
                t1.unrestrict();
                *recorded = t1.root_at;
            }
            let at = t1.root_at;
            if self.cfg.kid_floor > 0
                && t1.lattice(0).nodes[at as usize].kind == Kind::Inner
                && self.kid_floor(t1, at, started)?
            {
                return Ok(None);
            }
            let turns = t1.turns(0);
            let lat = t1.nodes[0].lattice.as_mut().expect("the root's lattice");
            if lat.nodes[at as usize].kind == Kind::Sink {
                let found = t1.nodes[0]
                    .children
                    .iter()
                    .copied()
                    .find(|&c| t1.nodes[c as usize].sink == at);
                if let Some(c) = found {
                    if self.cfg.harvest_t1 {
                        // The root's records with every child back, as the
                        // whole turn's search finally stands.
                        t1.unrestrict_all();
                        self.record_turn(t1)?;
                    }
                    return self.play_turn(t1, c).map(Some);
                }
                // Not a turn of the search yet: one more visit finds it.
                *started = self.step_budget().saturating_sub(1);
                return Ok(None);
            }
            let Some(rec) = lat.marginal_record(at, &turns)? else {
                anyhow::ensure!(at != 0, "a turn start that no turn completes");
                t1.root_dead = true;
                continue;
            };
            let nd = &lat.nodes[at as usize];
            let live: Vec<usize> = (0..nd.kids.len()).filter(|&i| !nd.kids[i].dead).collect();
            let mut vars: Vec<u8> = live.iter().map(|&i| nd.kids[i].var).collect();
            vars.sort_unstable();
            vars.dedup();
            let open: Vec<u8> = vars
                .iter()
                .copied()
                .filter(|&v| live.iter().filter(|&&i| nd.kids[i].var == v).count() > 1)
                .collect();
            if !open.is_empty() && *recorded != at {
                encode_t2(&lat.start, &rec, &mut self.t2w, self.cfg.lview, self.lview_v2)?;
                self.c.t2_records.fetch_add(1, Relaxed);
                *recorded = at;
            }
            let var = if open.is_empty() {
                vars[0]
            } else {
                open[self.rng.gen_range(0..open.len())]
            };
            // `rec.kids` are the live kids, in order.
            let pick: Vec<(usize, f64)> = live
                .iter()
                .zip(&rec.kids)
                .filter(|(&i, _)| nd.kids[i].var == var)
                .map(|(&i, k)| (i, f64::from(k.2)))
                .collect();
            let k = if pick.len() == 1 {
                pick[0].0
            } else {
                self.c.steps.fetch_add(1, Relaxed);
                let w: Vec<f64> = pick.iter().map(|x| x.1).collect();
                let j = if self.rng.gen::<f64>() < self.cfg.step_uniform_frac {
                    self.rng.gen_range(0..w.len())
                } else {
                    noisy_pick(
                        &w,
                        self.cfg.step_temp,
                        self.cfg.step_dir_alpha,
                        self.cfg.step_dir_frac,
                        &mut self.rng,
                    )
                };
                let top = w.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                if w[j] < top {
                    self.c.steps_off_top.fetch_add(1, Relaxed);
                }
                pick[j].0
            };
            let Some(c) = lat.step_to(at, k)? else {
                continue; // a dead end: choose again here
            };
            if self.cfg.kid_floor > 0 {
                self.kid_record(t1, at)?;
            }
            if self.cfg.harvest_min > 0 {
                self.harvest_move(t1, at, c)?;
            }
            t1.restrict_root(c);
            *step += 1;
            *started = t1.nodes[0].n.saturating_sub(1);
            if *started < self.step_budget() {
                return Ok(None);
            }
        }
    }

    /// Stepwise without searches ([`GenConfig::step_search`] off): from the
    /// lattice node `cur`, commit variables one at a time, each sampled from
    /// the search's tier-1 marginals (the tier-2 prior where no searched
    /// turn lies below; the net expands such nodes first) with the step
    /// noise, down to a complete turn, which is played.
    fn step_pick(
        &mut self,
        t1: &mut Tier1,
        cur: &mut u32,
        trail: &mut Vec<(u32, bool)>,
    ) -> Result<Next> {
        let turns = t1.turns(0);
        loop {
            let at = *cur;
            let lat = t1.nodes[0].lattice.as_mut().expect("the root's lattice");
            if lat.nodes[at as usize].kind == Kind::Sink {
                return self.pick_done(t1, at, trail);
            }
            let Some(rec) = lat.marginal_record(at, &turns)? else {
                // A dead end (refuted after it was offered): back up.
                let Some((p, _)) = trail.pop() else {
                    anyhow::bail!("a turn start that no turn completes");
                };
                *cur = p;
                continue;
            };
            let unseen = rec.kids.iter().all(|k| k.2 <= 0.0);
            if unseen {
                if let Some(Need::Expand(e)) = lat.ensure_expanded(at)? {
                    crate::tally::add(crate::tally::BRANCH + 13, 1);
                    return Ok(Next::Wait(vec![Req::Expand { t1: 0, n: e }]));
                }
                if !lat.nodes[at as usize].expanded {
                    continue; // killed by its preparation: backed up above
                }
            }
            let nd = &lat.nodes[at as usize];
            let live: Vec<usize> = (0..nd.kids.len()).filter(|&i| !nd.kids[i].dead).collect();
            let mut vars: Vec<u8> = live.iter().map(|&i| nd.kids[i].var).collect();
            vars.sort_unstable();
            vars.dedup();
            let open: Vec<u8> = vars
                .iter()
                .copied()
                .filter(|&v| live.iter().filter(|&&i| nd.kids[i].var == v).count() > 1)
                .collect();
            let var = if open.is_empty() {
                vars[0]
            } else {
                open[self.rng.gen_range(0..open.len())]
            };
            // `rec.kids` are the live kids, in order.
            let pick: Vec<(usize, f64)> = live
                .iter()
                .zip(&rec.kids)
                .filter(|(&i, _)| nd.kids[i].var == var)
                .map(|(&i, k)| {
                    let w = if unseen {
                        f64::from(nd.kids[i].logp).exp()
                    } else {
                        f64::from(k.2)
                    };
                    (i, w)
                })
                .collect();
            let k = if pick.len() == 1 {
                pick[0].0
            } else {
                self.c.steps.fetch_add(1, Relaxed);
                let w: Vec<f64> = pick.iter().map(|x| x.1).collect();
                pick[noisy_pick(
                    &w,
                    self.cfg.step_temp,
                    self.cfg.step_dir_alpha,
                    self.cfg.step_dir_frac,
                    &mut self.rng,
                )]
                .0
            };
            if let Some(c) = lat.step_to(at, k)? {
                trail.push((at, pick.len() > 1));
                *cur = c;
            }
        }
    }

    /// The stepwise turn ends at sink `at`: queue the rooted phase's nodes
    /// from its path and play it.
    fn pick_done(&mut self, t1: &mut Tier1, at: u32, trail: &[(u32, bool)]) -> Result<Next> {
        t1.nodes[0]
            .lattice
            .as_mut()
            .expect("the root's lattice")
            .ensure_state(at);
        let lat = t1.nodes[0].lattice.as_ref().expect("the root's lattice");
        if let (true, Some(q)) = (self.cfg.rooted_frac > 0.0, self.rooted_q) {
            let f = self.cfg.rooted_frac;
            let nodes: Vec<u32> = trail
                .iter()
                .filter(|&&(n, d)| {
                    d && lat.nodes[n as usize].stage != Stage::CardSettlement
                        && (lat.start.stage == Stage::PickNecro || self.rng.gen::<f64>() < f)
                })
                .map(|&(n, _)| n)
                .collect();
            if !nodes.is_empty() {
                let wit = Some(Arc::new(*lat.nodes[at as usize].state().done()));
                let mut keys = Vec::with_capacity(nodes.len());
                let mut stages = Vec::with_capacity(nodes.len());
                for n in nodes {
                    let nd = &lat.nodes[n as usize];
                    keys.push((
                        nd.key,
                        lat.node_cs_key(n),
                        lat.node_pcb_key(n),
                        lat.node_spell_key(n),
                        wit.clone(),
                    ));
                    stages.push(nd.stage);
                }
                self.c.rooted_queued.fetch_add(keys.len() as u64, Relaxed);
                q.lock().unwrap().push(RootedGroup {
                    start: lat.start.clone(),
                    keys,
                    stages,
                    trunk: None,
                    witness: wit,
                });
            }
        }
        if let Some(c) = t1.nodes[0]
            .children
            .iter()
            .copied()
            .find(|&c| t1.nodes[c as usize].sink == at)
        {
            return self.play_turn(t1, c);
        }
        // A turn the search never visited.
        let salt = lat.start.salt;
        let from = lat.start.clone();
        let sn = &lat.nodes[at as usize];
        let s = sn.state().clone();
        let ended = sn.terminal || s.is_terminal();
        let next = if ended || first_turn_only() {
            if ended {
                let tv = sn.terminal.then(|| {
                    sn.value.map_or_else(
                        || s.terminal_value(),
                        |v| if s.flipped != from.flipped { 1.0 - v } else { v },
                    )
                });
                let (winner, end_turn) = terminal_winner_turn(Some(&from), &s, tv);
                self.finish_lv_t1(salt, winner, end_turn)?;
            } else {
                self.finish_lv_t1(salt, 0, 0)?;
            }
            self.new_game()?
        } else {
            self.search(s, None)
        };
        Ok(Next::Replace(vec![next]))
    }

    /// Anchored turn choice ([`GenConfig::anchor`]): the rooted search at a
    /// random node of a random path to the picked turn `pick` (the path's
    /// other nodes queued for the rooted phase). None: no such path.
    fn anchor_task(&mut self, t1: &mut Tier1, pick: u32) -> Result<Option<Task>> {
        let ch = &t1.nodes[pick as usize];
        let fallback = (
            ch.state.clone(),
            ch.terminal
                .or_else(|| ch.state.is_terminal().then(|| ch.state.terminal_value())),
        );
        let target = ch.sink;
        if target == NONE {
            return Ok(None);
        }
        let Some(mut lat) = t1.nodes[0].lattice.take() else {
            return Ok(None);
        };
        let mut nodes = lat.path_to_filtered(target, self.cfg.rooted.skip_forced, &mut self.rng)?;
        // Wave 47: Never queue `Stage::CardSettlement` into 1-ply opponent-POV rooted T2.
        nodes.retain(|&n| lat.nodes[n as usize].stage != Stage::CardSettlement);
        if nodes.is_empty() {
            return Ok(None);
        }
        let a = self.rng.gen_range(0..nodes.len());
        let key = lat.nodes[nodes[a] as usize].key;
        let cs_key = lat.node_cs_key(nodes[a]);
        let pcb_key = lat.node_pcb_key(nodes[a]);
        let spell_key = lat.node_spell_key(nodes[a]);
        lat.ensure_state(target);
        let wit = Some(*lat.nodes[target as usize].state().done());
        if let (true, Some(q)) = (self.cfg.rooted_frac > 0.0, self.rooted_q) {
            let f = self.cfg.rooted_frac;
            let rest: Vec<u32> = nodes
                .iter()
                .enumerate()
                .filter(|&(i, _)| {
                    i != a && (lat.start.stage == Stage::PickNecro || self.rng.gen::<f64>() < f)
                })
                .map(|(_, &n)| n)
                .collect();
            if !rest.is_empty() {
                let wit_arc = wit.map(Arc::new);
                let mut keys = Vec::with_capacity(rest.len());
                let mut stages = Vec::with_capacity(rest.len());
                for n in rest {
                    let nd = &lat.nodes[n as usize];
                    keys.push((
                        nd.key,
                        lat.node_cs_key(n),
                        lat.node_pcb_key(n),
                        lat.node_spell_key(n),
                        wit_arc.clone(),
                    ));
                    stages.push(nd.stage);
                }
                self.c.rooted_queued.fetch_add(keys.len() as u64, Relaxed);
                q.lock().unwrap().push(RootedGroup {
                    start: lat.start.clone(),
                    keys,
                    stages,
                    trunk: None,
                    witness: wit_arc,
                });
            }
        }
        // From scratch, as the rooted phase searches.
        let mut fresh = self.make_rooted_lattice(lat.start.clone(), lat.trunk.clone())?;
        fresh.set_sink_trunks_override(Some(SinkTrunks::Off));
        if fresh.terminal.is_some() {
            return Ok(None);
        }
        let at = match fresh.reach_with_witness_full_diag(
            &key,
            cs_key.as_ref(),
            pcb_key.as_ref(),
            spell_key.as_ref(),
            wit.as_ref(),
        )? {
            Ok(at) => at,
            Err(diag) => {
                self.record_rooted_unreached(
                    "anchor",
                    &fresh,
                    &key,
                    cs_key.as_ref(),
                    pcb_key.as_ref(),
                    spell_key.as_ref(),
                    wit.is_some(),
                    &diag,
                );
                return Ok(None);
            }
        };
        Ok(Some(Task::Anchor {
            lat: fresh,
            r: Rooted::new(at),
            fallback,
        }))
    }

    /// Root visits for a search after a turn's first.
    fn step_budget(&self) -> u32 {
        if self.cfg.step_n1 > 0 {
            self.cfg.step_n1
        } else {
            self.cfg.n1
        }
    }

    /// Play the turn of root child `pick`: the next search, or a new game.
    fn play_turn(&mut self, t1: &mut Tier1, pick: u32) -> Result<Next> {
        ensure!(
            !t1.nodes[0].state.base.spells_enabled,
            "lattice-gen: --stepwise play_turn is forbidden under spells_enabled (W4 ground-truth isolation)"
        );
        let ended = {
            let child = &t1.nodes[pick as usize];
            child.terminal.is_some() || child.state.is_terminal()
        };
        if self.cfg.keep_tree && !ended {
            // The played turn's search goes on as the next turn's.
            let salt = t1.nodes[0].state.salt;
            let prev_scores = t1.nodes[0].state.real_base().scores;
            let s = t1.nodes[pick as usize].state.clone();
            if s.base.points_to_win > 1 && s.real_base().scores != prev_scores {
                self.board_start_turn.insert(salt, s.base.turn);
            }
            let mut t = mem::replace(t1, Tier1::new(s, self.t1_params()));
            t.reroot(pick);
            let started = t.nodes[0].n.saturating_sub(1);
            self.c
                .kept_turns
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.c.kept_visits.fetch_add(
                u64::from(started.min(self.step_budget())),
                std::sync::atomic::Ordering::Relaxed,
            );
            return Ok(Next::Replace(vec![Task::Search {
                t1: t,
                real_state: None,
                started,
                vis: Vec::new(),
                step: 0,
                recorded: NONE,
                cur: 0,
                trail: Vec::new(),
                rank: None,
                full_turn: true,
                decided: DecidedState::Pending,
            }]));
        }
        if self.cfg.harvest_min > 0 {
            // Everything below the played turn leaves with this search; the
            // played turn's own lattice goes on to the next one.
            for g in t1.nodes[pick as usize].children.clone() {
                self.harvest_subtree(t1, g)?;
            }
        }
        let salt = t1.nodes[0].state.salt;
        let from = t1.nodes[0].state.clone();
        let (ended, last, term_v) = {
            let child = &t1.nodes[pick as usize];
            (
                child.terminal.is_some() || child.state.is_terminal(),
                child.state.clone(),
                child.terminal,
            )
        };
        let next = if ended || first_turn_only() {
            if ended {
                let v = term_v.unwrap_or_else(|| last.terminal_value());
                let (winner, end_turn) = terminal_winner_turn(Some(&from), &last, Some(v));
                self.finish_lv_t1(salt, winner, end_turn)?;
            } else {
                self.finish_lv_t1(salt, 0, 0)?;
            }
            self.board_start_turn.remove(&salt);
            self.new_game()?
        } else {
            let prev_scores = from.real_base().scores;
            let child = &mut t1.nodes[pick as usize];
            if child.state.base.points_to_win > 1
                && child.state.real_base().scores != prev_scores
            {
                self.board_start_turn.insert(salt, child.state.base.turn);
            }
            let s = child.state.clone();
            let lat = child.lattice.take();
            self.search(s, lat)
        };
        Ok(Next::Replace(vec![next]))
    }

    /// Record the searched turn (when `full_turn`), pick the next one, and hand
    /// the root's lattice to a walk / rooted queue.
    #[cfg_attr(not(test), allow(dead_code))]
    fn finish_turn(&mut self, t1: &mut Tier1, full_turn: bool) -> Result<Next> {
        self.finish_turn_ex(t1, full_turn, false)
    }

    fn finish_turn_ex(
        &mut self,
        t1: &mut Tier1,
        full_turn: bool,
        decided_stopped: bool,
    ) -> Result<Next> {
        self.finish_turn_with_real(t1, None, full_turn, decided_stopped)
    }

    fn finish_turn_with_real(
        &mut self,
        t1: &mut Tier1,
        real_state: Option<&MinionsState>,
        full_turn: bool,
        decided_stopped: bool,
    ) -> Result<Next> {
        self.finish_turn_inner(t1, real_state, full_turn, decided_stopped)
    }

    /// A rank pass is over: the t2y/ and t2r/ records of its rooted node
    /// from the turns' searched values ([`GenConfig::rank_visits`]).
    fn rank_done(&mut self, t1: &mut Tier1, job: &RankJob) -> Result<Next> {
        let rv = t1.root_values();
        let searched: HashMap<u32, f32> = rv.iter().map(|x| (x.0, x.1)).collect();
        let sinks: Vec<(u32, f32)> = job
            .sinks
            .iter()
            .map(|&(sk, v)| (sk, searched.get(&sk).copied().unwrap_or(v)))
            .collect();
        let lat = t1.nodes[0]
            .lattice
            .as_ref()
            .expect("the rank pass's lattice");
        let keep = self.cfg.rooted_keep as usize;
        let top = best_descents(&sinks, keep);
        if let (Some(rec), Some(w)) = (
            lat.rooted_record_from(job.at, &top, &self.cfg.rooted, false),
            self.t2y.as_mut(),
        ) {
            encode_t2(&lat.start, &rec, w, self.cfg.lview, self.lview_v2)?;
        }
        if let (Some(rec), Some(w)) = (
            lat.rooted_record_from(job.at, &sinks, &self.cfg.rooted, false),
            self.t2r.as_mut(),
        ) {
            let mut vals: Vec<f32> = searched.values().copied().collect();
            vals.sort_by(|a, b| b.total_cmp(a));
            vals.truncate(RANKS);
            if let Some((_, body, _)) = w.side3.as_mut() {
                body.extend_from_slice(&(vals.len() as u32).to_le_bytes());
                for i in 0..RANKS {
                    body.extend_from_slice(&vals.get(i).copied().unwrap_or(f32::NAN).to_le_bytes());
                }
            }
            encode_t2(&lat.start, &rec, w, self.cfg.lview, self.lview_v2)?;
            self.c.rank_records.fetch_add(1, Relaxed);
        }
        // Ordered selections (2026-10-28, user: sorting by searched value
        // favoured unexamined turns): the best `rooted_keep` descents by the
        // turn's (visits, then value) in t2v/, and by a PUCT-style lower bound
        // value - c sqrt(N) / (1 + visits) for each `rank_lcb_c` in t2l<i>/;
        // targets at the searched values.
        if self.t2v.is_some() || !self.t2l.is_empty() {
            let n_root: f64 = rv.iter().map(|x| f64::from(x.2)).sum::<f64>().max(1.0);
            let visits: HashMap<u32, u32> = rv.iter().map(|x| (x.0, x.2)).collect();
            let by = |key: &dyn Fn(u32, f32) -> f64| -> Vec<(u32, f32)> {
                let mut v = sinks.clone();
                v.sort_by(|a, b| key(b.0, b.1).total_cmp(&key(a.0, a.1)));
                v.truncate(keep);
                v
            };
            if let Some(w) = self.t2v.as_mut() {
                let top = by(&|sk, v| {
                    f64::from(visits.get(&sk).copied().unwrap_or(0)) * 4.0 + f64::from(v)
                });
                if let Some(rec) = lat.rooted_record_from(job.at, &top, &self.cfg.rooted, false) {
                    encode_t2(&lat.start, &rec, w, self.cfg.lview, self.lview_v2)?;
                }
            }
            for (i, &c) in self.cfg.rank_lcb_c.clone().iter().enumerate() {
                let lcb = |sk: u32, v: f32| {
                    let n = f64::from(visits.get(&sk).copied().unwrap_or(0));
                    f64::from(v) - c * n_root.sqrt() / (1.0 + n)
                };
                let top = by(&lcb);
                if let (Some(rec), Some(w)) = (
                    lat.rooted_record_from(job.at, &top, &self.cfg.rooted, false),
                    self.t2l.get_mut(i),
                ) {
                    encode_t2(&lat.start, &rec, w, self.cfg.lview, self.lview_v2)?;
                }
                // The same selection with the lower bound itself (clamped to
                // [0, 1]) as the turn values, so the targets are the ordering
                // score (user, 2026-10-28) -- t2u<i>/.
                let topm: Vec<(u32, f32)> = top
                    .iter()
                    .map(|&(sk, v)| (sk, lcb(sk, v).clamp(0.0, 1.0) as f32))
                    .collect();
                if let (Some(rec), Some(w)) = (
                    lat.rooted_record_from(job.at, &topm, &self.cfg.rooted, false),
                    self.t2u.get_mut(i),
                ) {
                    encode_t2(&lat.start, &rec, w, self.cfg.lview, self.lview_v2)?;
                }
                // No selection: every descent, valued by the lower bound --
                // t2n<i>/ (2026-10-28: each best-K selection halved the kids
                // per record and lost 0.20-0.30).
                let allw: Vec<(u32, f32)> = sinks
                    .iter()
                    .map(|&(sk, v)| (sk, lcb(sk, v).clamp(0.0, 1.0) as f32))
                    .collect();
                if let (Some(rec), Some(w)) = (
                    lat.rooted_record_from(job.at, &allw, &self.cfg.rooted, false),
                    self.t2n.get_mut(i),
                ) {
                    encode_t2(&lat.start, &rec, w, self.cfg.lview, self.lview_v2)?;
                }
            }
            // Every descent at its static value: the no-selection control
            // for t2r/ and t2n<i>/ (as many descents) -- t2s/.
            if let (Some(rec), Some(w)) = (
                lat.rooted_record_from(job.at, &job.sinks, &self.cfg.rooted, false),
                self.t2s.as_mut(),
            ) {
                encode_t2(&lat.start, &rec, w, self.cfg.lview, self.lview_v2)?;
            }
            // Best-move priors (2026-10-28, user: tier 2 learns from search,
            // first order): t2s with each cell's prior target on the searched
            // best descendant (most visits, then searched value) -- t2p0/
            // one-hot, t2p1/ half and half with the static target.
            let best = rv
                .iter()
                .max_by(|a, b| a.2.cmp(&b.2).then(a.1.total_cmp(&b.1)))
                .map(|x| x.0);
            if let Some(best) = best {
                for (i, mix) in [0.0f32, 0.5].into_iter().enumerate() {
                    if let (Some(mut rec), Some(w)) = (
                        lat.rooted_record_from(job.at, &job.sinks, &self.cfg.rooted, false),
                        self.t2p.get_mut(i),
                    ) {
                        lat.best_move_targets(job.at, &mut rec, best, mix);
                        encode_t2(&lat.start, &rec, w, self.cfg.lview, self.lview_v2)?;
                    }
                }
            }
        }
        Ok(Next::Replace(self.next_rooted()?.into_iter().collect()))
    }

    /// Harvest post-turn variations (`source=0` chosen, `1` T1 noisy root pick, `2` T2 noisy sink
    /// pick from `t1.nodes[0].lattice`) with zero extra GPU calls and zero RNG work when off.
    /// Apply a chosen `TurnSpec` (or synthetic `SpecialTurn`) onto ground-truth `real` (`W4`),
    /// returning the post-turn state in the original seat frame.
    fn realize_onto_real(
        real: &MinionsState,
        spec: &TurnSpec,
        special: Option<&SpecialTurn>,
    ) -> MinionsState {
        if let Some(sp) = special {
            let actions = match sp {
                SpecialTurn::NecroReset(a) | SpecialTurn::Resign(a) => a,
            };
            let mut cur = real.canonical();
            for mv in actions {
                cur = Minions::apply(&cur, mv);
            }
            if real.side == 1 {
                cur.rotated()
            } else {
                cur
            }
        } else {
            let mut cur = realize_turn(&real.canonical(), spec).next;
            if real.side == 1 {
                cur = cur.rotated();
            }
            cur
        }
    }

    /// Wave 47 / Track A5 Phase 1b: Harvest real multi-ply `Stage::CardSettlement` T2 records
    /// directly from completed root Tier-1 sibling children before dropping root's [`Lattice`].
    ///
    /// When `self.cfg.t1_cs_ply2_eb` is false (default), uses exact legacy `mean=false` (`kbest`)
    /// + `done_n >= 2` (100% bit-identical to pre-Track-A5). When `self.cfg.t1_cs_ply2_eb` is
    /// true, switches live `t2/` harvest to `mean=true` + searched-world `ply2_n >= 2` Q +
    /// Empirical-Bayes shrinkage (`self.cfg.t1_cs_eb_n0`) on policy weight `wt` only.
    fn harvest_t1_card_settlement(&mut self, lat: &mut Lattice, t1: &Tier1) -> Result<usize> {
        let (recs, mean_recs) = if self.cfg.t1_cs_ply2_eb {
            let turns = extract_t1_root_turns(t1, true, T1_CS_MIN_KID_VISITS);
            let recs = lat.t1_joint_stage_records(
                Stage::CardSettlement,
                &turns,
                self.cfg.rooted.tau,
                true,
                T1_CS_MIN_KID_VISITS,
                T1_CS_MIN_TOTAL_VISITS,
                self.cfg.t1_cs_eb_n0,
            );
            (recs, Vec::new())
        } else {
            let turns = extract_t1_root_turns(t1, false, T1_CS_MIN_KID_VISITS);
            let recs = lat.t1_card_settlement_records(&turns, self.cfg.rooted.tau, false);
            let mean_recs = if !recs.is_empty()
                && self.cfg.rooted.mean_too
                && (self.t2m.is_some() || self.glog.is_some())
            {
                lat.t1_card_settlement_records(&turns, self.cfg.rooted.tau, true)
            } else {
                Vec::new()
            };
            (recs, mean_recs)
        };
        if recs.is_empty() {
            return Ok(0);
        }
        let need_mean_side = self.cfg.rooted.mean_too && (self.t2m.is_some() || self.glog.is_some());
        for (i, rec) in recs.iter().enumerate() {
            let mean_ref = if self.cfg.t1_cs_ply2_eb {
                need_mean_side.then_some(rec)
            } else {
                mean_recs.get(i)
            };
            encode_t2(&lat.start, rec, &mut self.t2w, self.cfg.lview, self.lview_v2)?;
            self.view_targets(rec)?;
            self.c.t2_records.fetch_add(1, Relaxed);
            self.c.t1_cs_t2_records.fetch_add(1, Relaxed);
            if let (Some(mrec), Some(w)) = (mean_ref, self.t2m.as_mut()) {
                encode_t2(&lat.start, mrec, w, self.cfg.lview, self.lview_v2)?;
            }
            if let Some(g) = self.glog.as_mut() {
                g.t2_seen += 1;
                if g.t2_seen % self.cfg.game_log_t2_every.max(1)
                    == 1 % self.cfg.game_log_t2_every.max(1)
                {
                    writeln!(g.t2, "{}", t2_json(&lat.start, rec, mean_ref))?;
                }
            }
        }
        Ok(recs.len())
    }

    /// Track A5 Phase 1a: Harvest multi-ply T1 joint-stage (`EndDurations` + diagnostic
    /// `CardSettlement`) telemetry records into non-trained `t2j/` and accumulate `done_n >= 2`
    /// vs `ply2_n >= 2` summary statistics — with strictly ZERO change to live `t2/` or search.
    fn harvest_t1_joint_telemetry(&mut self, lat: &mut Lattice, t1: &Tier1) -> Result<usize> {
        let done_turns = extract_t1_root_turns(t1, false, T1_CS_MIN_KID_VISITS);
        let ply2_turns = extract_t1_root_turns(t1, true, T1_CS_MIN_KID_VISITS);
        let tau = self.cfg.rooted.tau;
        let eb_n0 = self.cfg.t1_cs_eb_n0;

        let ed_done = lat.t1_joint_stage_records(
            Stage::EndDurations,
            &done_turns,
            tau,
            true,
            T1_CS_MIN_KID_VISITS,
            T1_CS_MIN_TOTAL_VISITS,
            eb_n0,
        );
        let ed_ply2 = lat.t1_joint_stage_records(
            Stage::EndDurations,
            &ply2_turns,
            tau,
            true,
            T1_CS_MIN_KID_VISITS,
            T1_CS_MIN_TOTAL_VISITS,
            eb_n0,
        );
        let cs_done = lat.t1_joint_stage_records(
            Stage::CardSettlement,
            &done_turns,
            tau,
            true,
            T1_CS_MIN_KID_VISITS,
            T1_CS_MIN_TOTAL_VISITS,
            eb_n0,
        );
        let cs_ply2 = lat.t1_joint_stage_records(
            Stage::CardSettlement,
            &ply2_turns,
            tau,
            true,
            T1_CS_MIN_KID_VISITS,
            T1_CS_MIN_TOTAL_VISITS,
            eb_n0,
        );

        let mut written = 0usize;
        if let Some(w) = self.t2j.as_mut() {
            for rec in ed_ply2.iter().chain(cs_ply2.iter()) {
                encode_t2(&lat.start, rec, w, self.cfg.lview, self.lview_v2)?;
                written += 1;
            }
        }
        if let Ok(mut telem) = self.c.t1_joint_telem.lock() {
            telem.turns_checked += 1;
            telem.t2j_written += written as u64;
            telem.ed_done.record_batch(&ed_done);
            telem.ed_ply2.record_batch(&ed_ply2);
            telem.cs_done.record_batch(&cs_done);
            telem.cs_ply2.record_batch(&cs_ply2);
        }
        Ok(written)
    }

    /// Must run BEFORE `t1.nodes[0].lattice.take()`.
    fn harvest_variations(
        &mut self,
        t1: &mut Tier1,
        real_state: Option<&MinionsState>,
        pick: u32,
    ) {
        if self.var_buf.is_none() {
            return;
        }
        if t1.nodes[0].state.stage == Stage::PickNecro {
            return;
        }
        let mut seen: HashSet<Vec<u8>> = HashSet::new();

        // Helper: value of a T1 child from the child's mover perspective (clamped to [0, 1]).
        let t1_child_val = |t1_ref: &Tier1, child_idx: u32| -> f32 {
            let ch = &t1_ref.nodes[child_idx as usize];
            let v = if ch.n > 0 && ch.ne() > 0.0 {
                ch.q() as f32
            } else {
                t1_ref.nodes[0]
                    .lattice
                    .as_ref()
                    .and_then(|l| l.nodes.get(ch.sink as usize))
                    .and_then(|nd| nd.value)
                    .map(|sv| edge_v(ch.same_side, f64::from(sv)) as f32)
                    .unwrap_or(0.5)
            };
            if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.5 }
        };
        let t1_child_real = |t1_ref: &Tier1, child_idx: u32| -> MinionsState {
            let ch = &t1_ref.nodes[child_idx as usize];
            if let Some(real) = real_state {
                Self::realize_onto_real(real, ch.state.done(), ch.special_turn.as_ref())
            } else {
                ch.state.real_base()
            }
        };

        // 0. Chosen move (`source = 0`), unless `--var-no-chosen` or terminal.
        let pick_sink = {
            let pick_node = &t1.nodes[pick as usize];
            let ps = pick_node.sink;
            if !self.cfg.var_no_chosen
                && pick_node.terminal.is_none()
                && !pick_node.state.is_terminal()
            {
                let post_real = t1_child_real(t1, pick);
                if post_real.winner == 0 && !post_real.at_turn_cap() {
                    let bytes = Minions::encode_state(&post_real);
                    if seen.insert(bytes.clone()) {
                        self.var_local.push(VarRec {
                            state: bytes,
                            turn: post_real.turn,
                            value: t1_child_val(t1, pick),
                            source: VAR_SRC_CHOSEN,
                        });
                        self.c.var_chosen.fetch_add(1, Relaxed);
                    }
                }
            }
            ps
        };

        // Determine how many random variations to harvest this turn (`floor + Bernoulli`).
        let post_turn = t1.nodes[0].state.base.turn.saturating_add(1);
        if t1.nodes[0].state.base.turn_cap > 0 && post_turn >= t1.nodes[0].state.base.turn_cap {
            return;
        }
        let mult = var_early_mult_at(post_turn, self.cfg.var_early_mult);
        let expected = (self.cfg.var_per_turn * mult).max(0.0);
        let base = expected.floor() as usize;
        let extra = usize::from(self.var_rng.gen::<f32>() < (expected - base as f32));
        let n_vars = base + extra;
        if n_vars == 0 {
            return;
        }

        // 1. Eligible T1 root children (non-terminal; exclude `pick` when chosen was saved).
        let mut t1_cands: Vec<(u32, f64)> = t1.nodes[0]
            .children
            .iter()
            .copied()
            .filter(|&c| {
                if !self.cfg.var_no_chosen && c == pick {
                    return false;
                }
                let ch = &t1.nodes[c as usize];
                ch.terminal.is_none()
                    && !ch.state.is_terminal()
                    && ch.state.base.winner == 0
                    && !ch.state.base.at_turn_cap()
            })
            .map(|c| (c, f64::from(t1.nodes[c as usize].n)))
            .collect();

        // 2. Eligible T2 realized sinks from `t1.nodes[0].lattice` (both live `Kind::Sink`
        //    and taken sinks under `--t2-take`, all of which have `flipped != start.flipped`
        //    and evaluated `value`; evicted taken sinks are rebuilt lazily on pick via
        //    `ensure_state`). Prefer real T2-descent sinks (`lp_n > 0`) so `fast_mutant` sinks
        //    (`lp_n == 0` -> `sink_logp == 0.0`) never skew softmax weights; fall back to
        //    `lp_n == 0` sinks only if no descent sinks exist.
        let mut t2_cands: Vec<(u32, f64, f32)> = Vec::new();
        if let Some(lat) = t1.nodes[0].lattice.as_ref() {
            let start_flipped = lat.start.flipped;
            let mut descent_sinks: Vec<(u32, f64, f32)> = Vec::new();
            let mut other_sinks: Vec<(u32, f64, f32)> = Vec::new();
            for (idx, nd) in lat.nodes.iter().enumerate() {
                if nd.flipped == start_flipped || nd.stage == Stage::Terminal || nd.terminal {
                    continue;
                }
                if !self.cfg.var_no_chosen && (idx as u32) == pick_sink {
                    continue;
                }
                let Some(sv) = nd.value else {
                    continue;
                };
                if !sv.is_finite() {
                    continue;
                }
                if nd.has_state() {
                    let st = nd.state();
                    if st.is_terminal() || st.base.winner != 0 || st.base.at_turn_cap() {
                        continue;
                    }
                }
                let val = (1.0 - sv).clamp(0.0, 1.0);
                if nd.lp_n > 0 {
                    let v = lat.sink_logp(idx as u32);
                    if v.is_finite() {
                        descent_sinks.push((idx as u32, v, val));
                    } else {
                        other_sinks.push((idx as u32, 0.0, val));
                    }
                } else {
                    other_sinks.push((idx as u32, 0.0, val));
                }
            }
            t2_cands = if !descent_sinks.is_empty() {
                descent_sinks
            } else {
                other_sinks
            };
        }

        let t1_prob = self.cfg.var_t1_prob.clamp(0.0, 1.0);
        for _ in 0..n_vars {
            if t1_cands.is_empty() && t2_cands.is_empty() {
                break;
            }
            let prefer_t1 = if t2_cands.is_empty() {
                true
            } else if t1_cands.is_empty() {
                false
            } else {
                self.var_rng.gen::<f32>() < t1_prob
            };

            let mut emitted = false;
            if prefer_t1 {
                while !t1_cands.is_empty() {
                    let ws: Vec<f64> = t1_cands.iter().map(|x| x.1).collect();
                    let j = noisy_pick(
                        &ws,
                        self.cfg.var_t1_temp,
                        self.cfg.var_dir_alpha,
                        self.cfg.var_dir_frac,
                        &mut self.var_rng,
                    );
                    let (child_idx, _) = t1_cands.swap_remove(j);
                    let post_real = t1_child_real(t1, child_idx);
                    if post_real.winner == 0 && !post_real.at_turn_cap() {
                        let bytes = Minions::encode_state(&post_real);
                        if seen.insert(bytes.clone()) {
                            self.var_local.push(VarRec {
                                state: bytes,
                                turn: post_real.turn,
                                value: t1_child_val(t1, child_idx),
                                source: VAR_SRC_T1,
                            });
                            self.c.var_t1.fetch_add(1, Relaxed);
                            emitted = true;
                            break;
                        }
                    }
                }
            }
            if !emitted && !t2_cands.is_empty() {
                if let Some(lat) = t1.nodes[0].lattice.as_mut() {
                    while !t2_cands.is_empty() {
                        let max_lp = t2_cands
                            .iter()
                            .map(|x| x.1)
                            .fold(f64::NEG_INFINITY, f64::max);
                        let ws: Vec<f64> = if self.cfg.var_t2_temp <= 0.0 {
                            t2_cands
                                .iter()
                                .map(|x| f64::from(u8::from(x.1 == max_lp)))
                                .collect()
                        } else {
                            t2_cands
                                .iter()
                                .map(|x| ((x.1 - max_lp) / self.cfg.var_t2_temp).exp())
                                .collect()
                        };
                        let j = noisy_pick(
                            &ws,
                            1.0,
                            self.cfg.var_dir_alpha,
                            self.cfg.var_dir_frac,
                            &mut self.var_rng,
                        );
                        let (sink_idx, _, val) = t2_cands.swap_remove(j);
                        lat.ensure_state(sink_idx);
                        let st = lat.nodes[sink_idx as usize].state();
                        if st.is_terminal() || st.base.winner != 0 || st.base.at_turn_cap() {
                            continue;
                        }
                        let post_real = if let Some(real) = real_state {
                            Self::realize_onto_real(real, st.done(), None)
                        } else {
                            st.real_base()
                        };
                        if post_real.winner == 0 && !post_real.at_turn_cap() {
                            let bytes = Minions::encode_state(&post_real);
                            if seen.insert(bytes.clone()) {
                                self.var_local.push(VarRec {
                                    state: bytes,
                                    turn: post_real.turn,
                                    value: val,
                                    source: VAR_SRC_T2,
                                });
                                self.c.var_t2.fetch_add(1, Relaxed);
                                emitted = true;
                                break;
                            }
                        }
                    }
                }
            }
            if !emitted && !prefer_t1 && !t1_cands.is_empty() {
                while !t1_cands.is_empty() {
                    let ws: Vec<f64> = t1_cands.iter().map(|x| x.1).collect();
                    let j = noisy_pick(
                        &ws,
                        self.cfg.var_t1_temp,
                        self.cfg.var_dir_alpha,
                        self.cfg.var_dir_frac,
                        &mut self.var_rng,
                    );
                    let (child_idx, _) = t1_cands.swap_remove(j);
                    let post_real = t1_child_real(t1, child_idx);
                    if post_real.winner == 0 && !post_real.at_turn_cap() {
                        let bytes = Minions::encode_state(&post_real);
                        if seen.insert(bytes.clone()) {
                            self.var_local.push(VarRec {
                                state: bytes,
                                turn: post_real.turn,
                                value: t1_child_val(t1, child_idx),
                                source: VAR_SRC_T1,
                            });
                            self.c.var_t1.fetch_add(1, Relaxed);
                            break;
                        }
                    }
                }
            }
        }
    }

    fn finish_turn_inner(
        &mut self,
        t1: &mut Tier1,
        real_state: Option<&MinionsState>,
        full_turn: bool,
        decided_stopped: bool,
    ) -> Result<Next> {
        if self.cfg.latgen_core_pool_burst {
            // Release `busy` on any pending or deferred Stage-1/Stage-2 burst sinks before
            // `t1.nodes[0].lattice.take()` hands the root lattice to `Task::Walk` / `rooted_q`.
            t1.clear_core_pool();
        }
        let salt = t1.nodes[0].state.salt;
        if t1.nodes[0].terminal.is_some() {
            // The mover kills the necromancer: the game ends here.
            let last = t1.nodes[0].state.clone();
            let v = t1.nodes[0].terminal.unwrap_or(1.0);
            let (winner, end_turn) = terminal_winner_turn(None, &last, Some(v));
            self.finish_lv_t1(salt, winner, end_turn)?;
            self.log_end(salt, None, &last)?;
            if self.cfg.t1_final {
                self.finish_pending(salt, None, &last, v)?;
            }
            self.carryover_age.remove(&salt);
            self.board_start_turn.remove(&salt);
            return Ok(Next::Replace(self.fresh()?));
        }
        let root = &t1.nodes[0];
        let eq_slope =
            match_equity_slope(root.state.base.scores, root.state.base.points_to_win);
        let played = u32::from(played_turns(self.cfg, &root.state.base));
        let board_start = self.board_start_turn.get(&salt).copied().unwrap_or(0);
        let root_decided_ok =
            decided_turn_ok(&root.state.base, board_start, self.cfg.decided_min_turn);
        let (eff_temp1, eff_dir1_frac) = effective_temp1_dir1(self.cfg, played);
        if decided_stopped {
            self.c.decided_stops.fetch_add(1, Relaxed);
        }
        let mut was_explore_tail = false;
        let pick = if self.cfg.traj_eps > 0.0
            && root.children.len() > 1
            && self.rng.gen::<f64>() < self.cfg.traj_eps
        {
            was_explore_tail = true;
            self.c.explore_tail_picks.fetch_add(1, Relaxed);
            let (cands, qs) = root_children_qs(t1);
            if self.cfg.traj_eps_temp > 0.0 {
                cands[pick_boltzmann_q(
                    &qs,
                    self.cfg.traj_eps_temp * eq_slope,
                    &mut self.rng,
                )]
            } else {
                cands[self.rng.gen_range(0..cands.len())]
            }
        } else if self.cfg.root_q_temp > 0.0
            && (!decided_stopped || self.cfg.root_q_temp_min > 0.0)
        {
            let tau = boltzmann_q_tau(
                self.cfg.root_q_temp,
                self.cfg.root_q_temp_min,
                self.cfg.root_q_decay,
                played,
            ) * eq_slope;
            let (cands, qs) = root_children_qs(t1);
            cands[pick_boltzmann_q(&qs, tau, &mut self.rng)]
        } else if decided_stopped {
            if self.cfg.t1.pick_lcb_c > 0.0 {
                t1.best_child().expect("root has children")
            } else {
                // Greedy argmax over root children (highest visits, breaking ties by root-mover Q),
                // ignoring `temp1`/`dir1` to avoid garbage-time blunders.
                root.children
                    .iter()
                    .copied()
                    .max_by(|&a, &b| {
                        let na = &t1.nodes[a as usize];
                        let nb = &t1.nodes[b as usize];
                        na.n.cmp(&nb.n)
                            .then_with(|| na.q_for_parent().total_cmp(&nb.q_for_parent()))
                            .then_with(|| b.cmp(&a))
                    })
                    .expect("root has children")
            }
        } else if self.cfg.t1.pick_lcb_c > 0.0
            && eff_temp1 <= 0.0
            && (eff_dir1_frac <= 0.0 || self.cfg.dir1_alpha <= 0.0)
        {
            t1.best_child().expect("root has children")
        } else {
            let visits: Vec<f64> = root
                .children
                .iter()
                .map(|&c| f64::from(t1.nodes[c as usize].n))
                .collect();
            root.children[pick_root_child(
                &visits,
                eff_temp1,
                self.cfg.temp1_min_frac,
                self.cfg.dir1_alpha,
                eff_dir1_frac,
                &mut self.rng,
            )]
        };
        let should_mask = if self.cfg.mask_explore_dq >= 0.0 {
            if was_explore_tail {
                true
            } else {
                let mut q_best_2 = f64::NEG_INFINITY;
                let mut q_best_1 = f64::NEG_INFINITY;
                let mut any_visited = false;
                for &c in &root.children {
                    let ch = &t1.nodes[c as usize];
                    let dn = ch.done_n();
                    if dn >= 1 {
                        any_visited = true;
                        let q = ch.done_q_for_parent().unwrap_or_else(|| ch.q_for_parent());
                        if q.is_finite() {
                            if dn >= 2 {
                                q_best_2 = q_best_2.max(q);
                            }
                            q_best_1 = q_best_1.max(q);
                        }
                    }
                }
                let pn = &t1.nodes[pick as usize];
                match pn.done_q_for_parent() {
                    None => any_visited,
                    Some(q_picked) => {
                        let q_best = if q_best_2.is_finite() {
                            q_best_2
                        } else {
                            q_best_1
                        };
                        q_best.is_finite()
                            && q_picked.is_finite()
                            && (q_best - q_picked)
                                > f64::from(self.cfg.mask_explore_dq) * eq_slope
                    }
                }
            }
        } else {
            false
        };
        let is_spells = real_state.is_some() || t1.nodes[0].state.base.spells_enabled;
        let keep_pick = self.cfg.keep_tree
            && !is_spells
            && !self.cfg.anchor
            && !first_turn_only()
            && t1.nodes[pick as usize].terminal.is_none()
            && !t1.nodes[pick as usize].state.is_terminal();
        self.harvest_variations(t1, real_state, pick);
        let mut out = Vec::with_capacity(2);
        self.log_turn(t1, pick, !full_turn);
        if full_turn {
            if (self.cfg.t1.amut || self.cfg.t1.spell_tail_bypass_cap > 0)
                && t1.nodes[0].state.base.spells_enabled
                && t1.nodes[0].state.stage != Stage::PickNecro
            {
                let (ed_cores, ed_act, ed_vis) = t1.top2_core_ed_sibling_stats();
                self.c
                    .amut_top2_ed_cores
                    .fetch_add(u64::from(ed_cores), Relaxed);
                self.c
                    .amut_top2_ed_sibs_active
                    .fetch_add(u64::from(ed_act), Relaxed);
                self.c
                    .amut_top2_ed_sibs_visited
                    .fetch_add(u64::from(ed_vis), Relaxed);
                self.c
                    .stbc_bypasses
                    .fetch_add(t1.stats.core_pool_spell_tail_bypasses, Relaxed);
            }
            self.record_turn_skip_ex(t1, keep_pick.then_some(pick), decided_stopped)?;
            if self.cfg.anchor {
                if let Some(task) = self.anchor_task(t1, pick)? {
                    if should_mask && self.lv_t1_pending.contains_key(&salt) {
                        self.finish_lv_t1(salt, 0, 0)?;
                        self.c.explore_outcome_masks.fetch_add(1, Relaxed);
                    }
                    return Ok(Next::Replace(vec![task]));
                }
                // No path to the picked turn: play it.
            } else if self.cfg.distill_tau > 0.0 {
                // Distilling: the expansions are the tier-2 records.
            } else if self.cfg.rooted_frac > 0.0 {
                let queue_rooted = if decided_stopped && root_decided_ok {
                    if self.cfg.decided_rooted_prob >= 0.0 {
                        let p = f64::from(self.cfg.decided_rooted_prob.clamp(0.0, 1.0));
                        p >= 1.0 || (p > 0.0 && self.rng.gen::<f64>() < p)
                    } else {
                        !self.cfg.decided_skip_rooted
                    }
                } else {
                    true
                };
                if queue_rooted {
                    if let Some(mut lat) = t1.nodes[0].lattice.take() {
                        // Wave 47: Harvest REAL multi-ply `Stage::CardSettlement` T2 records
                        // directly from completed T1 root sibling children (where Ply-2 actually
                        // saw Hero's settled hand) before dropping `lat`.
                        if self.cfg.t1_card_settle_t2
                            && lat.start.base.spells_enabled
                            && lat.start.stage != Stage::PickNecro
                        {
                            self.harvest_t1_card_settlement(&mut lat, t1)?;
                        }
                        if self.cfg.t1_joint_telemetry
                            && lat.start.base.spells_enabled
                            && lat.start.stage != Stage::PickNecro
                        {
                            self.harvest_t1_joint_telemetry(&mut lat, t1)?;
                        }
                        let target = t1.nodes[pick as usize].sink;
                        if target != NONE {
                            if let Some(q) = self.rooted_q {
                                let mut nodes = lat.path_to_filtered(
                                    target,
                                    self.cfg.rooted.skip_forced,
                                    &mut self.rng,
                                )?;
                                // Wave 47: NEVER push `Stage::CardSettlement` into 1-ply
                                // opponent-POV rooted T2 (opponent's `v1` is 100% blind to
                                // Hero's hidden hand change via `observable_spell_view()`).
                                nodes.retain(|&n| {
                                    lat.nodes[n as usize].stage != Stage::CardSettlement
                                });
                                let f = self.cfg.rooted_frac;
                                if lat.start.stage != Stage::PickNecro {
                                    nodes.retain(|_| self.rng.gen::<f64>() < f);
                                }
                                let mut keys = Vec::with_capacity(nodes.len());
                                let mut stages = Vec::with_capacity(nodes.len());
                                let mut seen_nodes: HashSet<u32> =
                                    HashSet::with_capacity(nodes.len());
                                let mut seen_keys: HashSet<(
                                    Key,
                                    Option<CsNodeKey>,
                                    Option<PcbNodeKey>,
                                    Option<SpellNodeKey>,
                                )> = HashSet::with_capacity(nodes.len());
                                let wit = if !nodes.is_empty() {
                                    lat.ensure_state(target);
                                    let w =
                                        Some(Arc::new(*lat.nodes[target as usize].state().done()));
                                    for n in nodes {
                                        let nd = &lat.nodes[n as usize];
                                        let cs_k = lat.node_cs_key(n);
                                        let pcb_k = lat.node_pcb_key(n);
                                        let sp_k = lat.node_spell_key(n);
                                        seen_nodes.insert(n);
                                        if seen_keys.insert((
                                            nd.key,
                                            cs_k.clone(),
                                            pcb_k.clone(),
                                            sp_k.clone(),
                                        )) {
                                            keys.push((nd.key, cs_k, pcb_k, sp_k, w.clone()));
                                            stages.push(nd.stage);
                                        }
                                    }
                                    w
                                } else {
                                    None
                                };
                                // Alongside the picked turn's path, scan the top-4 root children
                                // by visits and also harvest any non-forced `Stage::CombatSpells`
                                // nodes on their paths (`CombatSpells` modifies the public board
                                // and mana cleanly; `CardSettlement` is harvested from multi-ply
                                // T1 above and excluded from 1-ply rooted T2).
                                if lat.start.base.spells_enabled
                                    && lat.start.stage != Stage::PickNecro
                                {
                                    let mut top4: Vec<(u32, u32, u32)> = t1.nodes[0]
                                        .children
                                        .iter()
                                        .filter_map(|&c| {
                                            let cn = &t1.nodes[c as usize];
                                            let csink = cn.sink;
                                            if csink == NONE
                                                || csink == target
                                                || (csink as usize) >= lat.nodes.len()
                                            {
                                                return None;
                                            }
                                            let done_n = cn.n.saturating_sub(cn.inflight);
                                            Some((done_n, cn.n, csink))
                                        })
                                        .collect();
                                    top4.sort_unstable_by(|a, b| {
                                        b.0.cmp(&a.0)
                                            .then_with(|| b.1.cmp(&a.1))
                                            .then_with(|| a.2.cmp(&b.2))
                                    });
                                    top4.truncate(4);
                                    for (_, _, c_sink) in top4 {
                                        let extra =
                                            lat.path_to_filtered(c_sink, true, &mut self.rng)?;
                                        let mut spell_nodes: Vec<u32> = extra
                                            .into_iter()
                                            .filter(|&n| {
                                                !seen_nodes.contains(&n)
                                                    && lat.nodes[n as usize].stage
                                                        == Stage::CombatSpells
                                                    && (f >= 1.0 || self.rng.gen::<f64>() < f)
                                            })
                                            .collect();
                                        if spell_nodes.is_empty() {
                                            continue;
                                        }
                                        lat.ensure_state(c_sink);
                                        let wit_c = Some(Arc::new(
                                            *lat.nodes[c_sink as usize].state().done(),
                                        ));
                                        for n in spell_nodes.drain(..) {
                                            let nd = &lat.nodes[n as usize];
                                            let cs_k = lat.node_cs_key(n);
                                            let pcb_k = lat.node_pcb_key(n);
                                            let sp_k = lat.node_spell_key(n);
                                            seen_nodes.insert(n);
                                            if seen_keys.insert((
                                                nd.key,
                                                cs_k.clone(),
                                                pcb_k.clone(),
                                                sp_k.clone(),
                                            )) {
                                                keys.push((
                                                    nd.key,
                                                    cs_k,
                                                    pcb_k,
                                                    sp_k,
                                                    wit_c.clone(),
                                                ));
                                                stages.push(nd.stage);
                                            }
                                        }
                                    }
                                }
                                if !keys.is_empty() {
                                    let grp_wit = wit.or_else(|| keys[0].4.clone());
                                    self.c.rooted_queued.fetch_add(keys.len() as u64, Relaxed);
                                    q.lock().unwrap().push(RootedGroup {
                                        start: lat.start.clone(),
                                        keys,
                                        stages,
                                        trunk: None,
                                        witness: grp_wit,
                                    });
                                }
                            }
                        }
                    }
                }
            } else if self.cfg.sd_frac > 0.0 {
                let target = t1.nodes[pick as usize].sink;
                if target != NONE {
                    if let Some(mut lat) = t1.nodes[0].lattice.take() {
                        let mut nodes = lat.path_to(target, &mut self.rng)?;
                        let f = self.cfg.sd_frac;
                        nodes.retain(|_| self.rng.gen::<f64>() < f);
                        if !nodes.is_empty() {
                            lat.set_sink_trunks_override(Some(SinkTrunks::Off));
                            out.push(Task::Walk {
                                lat: *lat,
                                walk: Walk::self_distill(&self.cfg.walk, nodes),
                            });
                        }
                    }
                }
            } else if self.cfg.t2_from_t1 {
                let target = t1.nodes[pick as usize].sink;
                if target != NONE {
                    if let Some(mut lat) = t1.nodes[0].lattice.take() {
                        let turns = t1.turns(0);
                        let recs = lat.tier1_records(&turns, target, &mut self.rng)?;
                        for r in &recs {
                            encode_t2(&lat.start, r, &mut self.t2w, self.cfg.lview, self.lview_v2)?;
                        }
                        self.c.t2_records.fetch_add(recs.len() as u64, Relaxed);
                    }
                }
            } else if let Some(mut lat) = t1.nodes[0].lattice.take() {
                lat.set_sink_trunks_override(Some(SinkTrunks::Off));
                out.push(Task::Walk {
                    lat: *lat,
                    walk: Walk::new(&self.cfg.walk),
                });
            }
        } else {
            self.c.pcr_fast_turns.fetch_add(1, Relaxed);
            // Opt-in `--pcr-fast-value`: record the fast turn's root with `visits = 0`
            // sentinel so game-end `finish_lv_t1` stamps it with exact `outcome_code` + `z`,
            // without counting toward `turns`/`t1_records` or emitting `t1e/`/`t2/`/`rooted_q`.
            if self.cfg.pcr_fast_value && (self.cfg.lview || self.arb_data) && !self.cfg.t1_final {
                let root = &t1.nodes[0];
                let rv = match (self.cfg.target_shrink, self.cfg.t1_turn_min) {
                    (Some((a, b, m)), _) => t1.shrink_value(0, a, b, m),
                    (None, 0) => t1.root_value(),
                    (None, m) => t1.max_value_min(0, m).unwrap_or_else(|| t1.root_value()),
                };
                self.push_lv_t1_pending(&root.state, rv as f32, 0);
                self.c.pcr_fast_value_records.fetch_add(1, Relaxed);
            }
            // Under `--keep-tree`, rescue pruned interior nodes (`i > 0` outside
            // `keep_pick`) inherited from prior full turns with 0 duplicates.
            if self.cfg.keep_tree && !is_spells {
                self.record_interior_skip(t1, keep_pick.then_some(pick))?;
            }
        }
        if should_mask && self.lv_t1_pending.contains_key(&salt) {
            self.finish_lv_t1(salt, 0, 0)?;
            self.c.explore_outcome_masks.fetch_add(1, Relaxed);
        }
        if self.glog.is_some() {
            let label = turn_label_node(&t1.nodes[0].state, &t1.nodes[pick as usize]);
            self.log_played(salt, label, None);
        }
        if let Some(real) = real_state {
            // W4: Apply the chosen TurnSpec (or synthetic special turn) directly onto the
            // ground-truth `real_state`, never reading opponent's determinized world.
            let prev_scores = real.scores;
            let chosen_spec = *t1.nodes[pick as usize].state.done();
            let mut next_real = Self::realize_onto_real(
                real,
                &chosen_spec,
                t1.nodes[pick as usize].special_turn.as_ref(),
            );
            let next_step = StepState::begin_after(&next_real, salt, chosen_spec);
            if next_real.winner != 0 || next_real.at_turn_cap() {
                let v = next_step.terminal_value();
                let from = StepState::begin(real, salt);
                let (winner, end_turn) = terminal_winner_turn(Some(&from), &next_step, Some(v));
                self.finish_lv_t1(salt, winner, end_turn)?;
                self.log_end(salt, Some(&from), &next_step)?;
                if self.cfg.t1_final {
                    self.finish_pending(salt, Some(&from), &next_step, v)?;
                }
                self.carryover_age.remove(&salt);
                self.board_start_turn.remove(&salt);
                out.extend(self.fresh()?);
            } else if first_turn_only() {
                self.finish_lv_t1(salt, 0, 0)?;
                self.carryover_age.remove(&salt);
                self.board_start_turn.remove(&salt);
                out.extend(self.fresh()?);
            } else {
                let board_reset =
                    next_real.points_to_win > 1 && next_real.scores != prev_scores;
                if board_reset {
                    self.board_start_turn.insert(salt, next_real.turn);
                    if self.cfg.turn_cap > 0 {
                        clamp_reset_turn_cap(&mut next_real, self.cfg.turn_cap);
                    }
                }
                let s = StepState::begin_after(&next_real, salt, chosen_spec);
                out.push(self.search(s, None));
            }
            return Ok(Next::Replace(out));
        }
        let prev_scores = t1.nodes[0].state.real_base().scores;
        let child = &mut t1.nodes[pick as usize];
        if child.terminal.is_some() || child.state.is_terminal() {
            let last = child.state.clone();
            let v = child.terminal.unwrap_or_else(|| last.terminal_value());
            let from = t1.nodes[0].state.clone();
            let (winner, end_turn) = terminal_winner_turn(Some(&from), &last, Some(v));
            self.finish_lv_t1(salt, winner, end_turn)?;
            self.log_end(salt, Some(&from), &last)?;
            if self.cfg.t1_final {
                self.finish_pending(salt, Some(&from), &last, v)?;
            }
            self.carryover_age.remove(&salt);
            self.board_start_turn.remove(&salt);
            out.extend(self.fresh()?);
        } else if first_turn_only() {
            // LATGEN_FIRST_TURN_ONLY: the game ends after its one searched turn; first_turns.jsonl gets the start
            // position and the played turn's resulting one (2026-11-19: deep verdicts on each search's choice)
            self.finish_lv_t1(salt, 0, 0)?;
            self.carryover_age.remove(&salt);
            self.board_start_turn.remove(&salt);
            let root = &t1.nodes[0];
            let ch = &t1.nodes[pick as usize];
            let line = json!({
                "pos": board_hex(&root.state.real_base()),
                "post": board_hex(&ch.state.real_base()),
                "root_n": root.n, "root_ne": root.ne(), "root_v": root.q(),
                "n": ch.n, "ne": ch.ne(), "v": ch.q_for_parent(), "kids": root.children.len(),
                // the search's own choice (played turns are drawn by temp1): LCB when enabled, else most visits as evidence
                "best": if self.cfg.t1.pick_lcb_c > 0.0 {
                    t1.best_child()
                } else {
                    root.children.iter().copied().max_by(|&a, &b| t1.nodes[a as usize].ne().total_cmp(&t1.nodes[b as usize].ne()))
                }.map(|b| {
                    let bn = &t1.nodes[b as usize];
                    json!({"post": board_hex(&bn.state.real_base()), "n": bn.n, "ne": bn.ne(), "v": bn.q_for_parent()})
                }),
            });
            let buf = format!("{line}\n");
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.cfg.out.join("first_turns.jsonl"))
                .and_then(|mut f| f.write_all(buf.as_bytes()))?;
            out.extend(self.fresh()?);
        } else {
            let board_reset = child.state.base.points_to_win > 1
                && child.state.real_base().scores != prev_scores;
            if board_reset {
                self.board_start_turn.insert(salt, child.state.base.turn);
            }
            // When a multi-point match scores a board point and resets the board, clamp `turn_cap`
            // to `turn + cfg.turn_cap * rem_boards` (e.g. `turn + cfg.turn_cap` on a deciding 1-1
            // or 2-2 board) so unused earlier-board budget cannot turn the deciding board into a
            // 100+ turn unit-heavy stalemate. If `turn_cap` shrank, start a fresh root rather than
            // reusing a subtree stamped with the old `turn_cap`.
            let clamped = if self.cfg.turn_cap > 0 && board_reset {
                let mut next_real = child.state.real_base();
                if clamp_reset_turn_cap(&mut next_real, self.cfg.turn_cap) {
                    let s = StepState::begin_after(&next_real, salt, *child.state.done());
                    out.push(self.search(s, None));
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !clamped {
                if self.cfg.keep_tree {
                    // The played turn's search goes on as the next turn's (its
                    // visits count toward the next budget).
                    let s = child.state.clone();
                    let mut t = replace(t1, Tier1::new(s, self.t1_params()));
                    t.reroot(pick);
                    let next_full = self.pcr_draw_full(&t.nodes[0].state);
                    let next_cap = if self.cfg.step_n1 > 0 {
                        self.step_budget()
                    } else {
                        let next_played = played_turns(self.cfg, &t.nodes[0].state.base);
                        self.turn_budget(next_full, next_played)
                    };
                    // Guard: an interior node may have abandoned widening with 0 children
                    // (`widen_done = true`) while still holding `n >= pcr_n1 + 1` backup visits;
                    // reset `widen_done` and `started = 0` so at least 1 root widening runs
                    // before `finish_turn` indexes `root.children`.
                    let started = if t.nodes[0].children.is_empty() {
                        t.nodes[0].widen_done = false;
                        0
                    } else {
                        t.nodes[0].n.saturating_sub(1).min(next_cap)
                    };
                    self.c.kept_turns.fetch_add(1, Relaxed);
                    self.c.kept_visits.fetch_add(u64::from(started), Relaxed);
                    out.push(Task::Search {
                        t1: t,
                        real_state: None,
                        started,
                        vis: Vec::new(),
                        step: 0,
                        recorded: NONE,
                        cur: 0,
                        trail: Vec::new(),
                        rank: None,
                        full_turn: next_full,
                        decided: DecidedState::Pending,
                    });
                } else {
                    let s = child.state.clone();
                    let lat = child.lattice.take();
                    out.push(self.search(s, lat));
                }
            }
        }
        Ok(Next::Replace(out))
    }

    /// Play `n` openings at once (a game that ends inside its opening is
    /// replaced) and return their final positions.
    fn open_phase(&mut self, eval: &dyn LatticeEval, n: usize) -> Result<Vec<StepState>> {
        self.use_match_equity = eval.use_match_equity_wrapper();
        self.collect = Some(Vec::with_capacity(n));
        let p = self.cfg.pipeline.max(1);
        let mut groups: Vec<Group> = (0..p).map(|_| Group::default()).collect();
        for i in 0..n {
            groups[i % p].tasks.push(self.new_game()?);
        }
        let mut g = 0;
        while groups
            .iter()
            .any(|x| !x.tasks.is_empty() || x.inflight.is_some())
        {
            let grp = &mut groups[g];
            if let Some(f) = grp.inflight.take() {
                self.feed(&mut grp.tasks, f)?;
            }
            if !grp.tasks.is_empty() {
                grp.inflight = Some(self.submit_round(&mut grp.tasks, &mut grp.deferred, eval)?);
            }
            g = (g + 1) % p;
        }
        Ok(self.collect.take().unwrap_or_default())
    }

    fn run(&mut self, eval: &dyn LatticeEval, stop: &AtomicBool) -> Result<()> {
        self.in_t1_run = true;
        let res = self.run_inner(eval, stop);
        self.in_t1_run = false;
        res
    }

    fn run_inner(&mut self, eval: &dyn LatticeEval, stop: &AtomicBool) -> Result<()> {
        self.use_match_equity = eval.use_match_equity_wrapper();
        // The games in groups that take turns: while one group's net call is
        // in flight, the worker advances the next group.
        let n = self.cfg.pipeline.max(1);
        let mut groups: Vec<Group> = (0..n).map(|_| Group::default()).collect();
        // Games start spread over `ramp_secs`: started together, every
        // search would reach its full size (memory) at the same moment, and
        // the games would stay in step.
        let t0 = Instant::now();
        let ramp = self.cfg.ramp_secs.max(0.0);
        let mut started = 0usize;
        let mut g = 0;
        let mut scanned = Instant::now();
        let mut mine = [0f64; 28];
        loop {
            if self.should_stop_t1_now() {
                break;
            }
            if stop.load(Relaxed) {
                let want_drain = self.want_drain();
                if !want_drain {
                    break;
                }
                self.draining = true;
                if self.carryover_out.is_none() {
                    let mut active: usize = groups.iter().map(|x| x.tasks.len()).sum();
                    while active < self.cfg.games {
                        let Some(cg) = self.carryover_in.and_then(|q| q.lock().unwrap().pop())
                        else {
                            break;
                        };
                        let gi = active % n;
                        groups[gi].tasks.push(self.resume_carried(cg)?);
                        groups[gi].idle = false;
                        active += 1;
                    }
                }
                if groups.iter().all(|x| x.tasks.is_empty() && x.inflight.is_none()) {
                    break;
                }
            }
            while !self.draining
                && started < self.cfg.games
                && (ramp == 0.0
                    || t0.elapsed().as_secs_f64() >= ramp * started as f64 / self.cfg.games as f64)
            {
                let gi = started % n;
                groups[gi].tasks.push(self.new_game()?);
                groups[gi].idle = false;
                started += 1;
            }
            if latgen_mem_on() && scanned.elapsed().as_secs_f64() > 10.0 {
                // Memory accounting: this worker's live searches, by category.
                scanned = Instant::now();
                let mut m = [0f64; 28];
                for grp in &groups {
                    for t in &grp.tasks {
                        match t {
                            Task::Search { t1, .. } => t1.mem(&mut m),
                            Task::Opening { lat, .. }
                            | Task::Walk { lat, .. }
                            | Task::Rooted { lat, .. }
                            | Task::Anchor { lat, .. } => lat.mem(&mut m),
                            Task::EvenBid { .. } => {}
                        }
                    }
                }
                for i in 0..m.len() {
                    let (new, old) = (m[i] as i64, mine[i] as i64);
                    if new >= old {
                        crate::lattice::MEM[i].fetch_add((new - old) as u64, Relaxed);
                    } else {
                        crate::lattice::MEM[i].fetch_sub((old - new) as u64, Relaxed);
                    }
                }
                mine = m;
            }
            let grp = &mut groups[g];
            if let Some(f) = grp.inflight.take() {
                self.feed(&mut grp.tasks, f)?;
            }
            let skip_idle = grp.idle
                && !self.draining
                && !self.cfg.deep_game
                && self.t1_batch_cfg().is_some_and(|(k, wait, ep, hold_idle)| {
                    let epoch_turned = ep > 0
                        && grp
                            .deferred
                            .first()
                            .is_some_and(|d| epoch_of(d.2, ep) != epoch_of(Instant::now(), ep));
                    !t1_batch_should_send(
                        ep,
                        k,
                        0,
                        grp.deferred.len(),
                        0,
                        epoch_turned,
                        grp.deferred.first().map(|d| d.2.elapsed()),
                        wait,
                        hold_idle,
                        false,
                    )
                });
            if !grp.tasks.is_empty() && !skip_idle {
                let f = self.submit_round(&mut grp.tasks, &mut grp.deferred, eval)?;
                grp.idle = f.idle;
                grp.inflight = Some(f);
            } else if grp.tasks.is_empty() {
                grp.idle = false;
            }
            if groups.iter().all(|x| x.tasks.is_empty() || x.idle)
                && groups.iter().any(|x| x.idle)
            {
                thread::sleep(Duration::from_micros(250));
            }
            g = (g + 1) % n;
        }
        for grp in &mut groups {
            if let Some(f) = grp.inflight.take() {
                f.pending.wait()?;
            }
        }
        let aborted = self.abort.is_some_and(|a| a.load(Relaxed));
        if !aborted {
            if let Some(co_buf) = self.carryover_out {
                self.pause_active_games(&mut groups, co_buf);
            }
        }
        if let Some(buf) = self.var_buf {
            if !self.var_local.is_empty() {
                buf.lock().unwrap().append(&mut self.var_local);
            }
        }
        let cut: usize = self.pending.values().map(Vec::len).sum();
        self.c.final_dropped.fetch_add(cut as u64, Relaxed);
        self.flush_unfinished_lv_t1()?;
        self.t1w.flush()?;
        self.t1e.flush()?;
        if let Some(w) = self.t2m.as_mut() {
            w.flush()?;
        }
        if let Some(w) = self.t2j.as_mut() {
            w.flush()?;
        }
        for w in self
            .t2l
            .iter_mut()
            .chain(self.t2u.iter_mut())
            .chain(self.t2n.iter_mut())
            .chain(self.t2p.iter_mut())
        {
            w.flush()?;
        }
        for w in [
            self.t2x.as_mut(),
            self.t2y.as_mut(),
            self.t2r.as_mut(),
            self.t2v.as_mut(),
            self.t2s.as_mut(),
            self.t2c.as_mut(),
            self.t2d.as_mut(),
            self.t2e.as_mut(),
        ]
        .into_iter()
        .flatten()
        {
            w.flush()?;
        }
        self.flush_logs()?;
        if let Some(b) = self.t2b.as_mut() {
            b.flush()?;
        }
        if let Some(h) = self.t2h.as_mut() {
            h.flush()?;
        }
        if let Some(k) = self.t2k.as_mut() {
            k.flush()?;
        }
        self.t2w.flush()
    }

    /// Resolve active tier-1 batching parameters `(k, wait, epoch_us, hold_idle)`.
    #[inline]
    fn t1_batch_cfg(&self) -> Option<(usize, Duration, u64, bool)> {
        #[cfg(test)]
        if let Some(ov) = self.t1_batch_override {
            return Some(ov);
        }
        t1_batch().map(|(k, wait)| (k, wait, t1_epoch(), t1_hold_idle()))
    }

    /// Resolve `LATTICE_T1_ALL` (`t1_all()`), honoring test-only overrides.
    #[inline]
    fn t1_all_cfg(&self) -> bool {
        #[cfg(test)]
        if let Some(ov) = self.t1_all_override {
            return ov;
        }
        t1_all()
    }

    /// Recycle `InFlight`'s per-round buffers into `self.inflight_pool` for reuse.
    #[inline]
    fn recycle_inflight(
        &mut self,
        mut reqs: Vec<(usize, Req)>,
        mut ex_idx: Vec<usize>,
        mut val_idx: Vec<usize>,
        mut val_counts: Vec<usize>,
        mut en_idx: Vec<usize>,
    ) {
        if self.inflight_pool.len() < 8 {
            reqs.clear();
            ex_idx.clear();
            val_idx.clear();
            val_counts.clear();
            en_idx.clear();
            self.inflight_pool.push(InFlightBufs {
                reqs,
                ex_idx,
                val_idx,
                val_counts,
                en_idx,
            });
        }
    }

    /// Advance `tasks` until each waits on the net, and submit their
    /// requests as one call.
    fn submit_round(
        &mut self,
        tasks: &mut Vec<Task>,
        deferred: &mut Vec<(usize, Req, Instant)>,
        eval: &dyn LatticeEval,
    ) -> Result<InFlight> {
        let t0 = Instant::now();
        let router = t2route::global();
        let mut bufs = self.inflight_pool.pop().unwrap_or_default();
        bufs.reqs.clear();
        bufs.ex_idx.clear();
        bufs.val_idx.clear();
        bufs.val_counts.clear();
        bufs.en_idx.clear();
        let mut reqs = bufs.reqs;
        let mut i = 0;
        while i < tasks.len() {
            if self.should_stop_t1_now() {
                break;
            }
            match self.advance(&mut tasks[i])? {
                Next::Wait(mut r) => {
                    if self.should_stop_t1_now() {
                        break;
                    }
                    // Resolve CPU-satisfied expansions (`LATTICE_SPAWN_INHERIT=1` / NNUE router)
                    // immediately in an inner loop before calling `eval.submit`: collapses
                    // multi-step spawn chains to 0 GPU rounds and eliminates empty submits,
                    // capped at 8 iterations before yielding to the next sibling task.
                    const SUBMIT_CPU_FED_MAX_ITERS: usize = 8;
                    let mut kept = take(&mut self.kept_buf);
                    let mut cpu_iters = 0usize;
                    loop {
                        if self.should_stop_t1_now() {
                            kept.clear();
                            self.kept_buf = kept;
                            break;
                        }
                        let mut cpu_fed = false;
                        kept.clear();
                        for req in r.drain(..) {
                            if let Req::Expand { t1, n } = req {
                                let inherited = match &mut tasks[i] {
                                    Task::Search { t1: s, .. } => s.inherit_expand(t1, n),
                                    Task::Opening { lat, .. }
                                    | Task::Walk { lat, .. }
                                    | Task::Rooted { lat, .. }
                                    | Task::Anchor { lat, .. } => lat.inherit_expand(n),
                                    Task::EvenBid { .. } => false,
                                };
                                if inherited {
                                    cpu_fed = true;
                                    continue;
                                }
                                let routed = router.and_then(|rt| {
                                    let l = lat_of(&tasks[i], t1);
                                    rt.routes(l.nodes[n as usize].state()).then(|| {
                                        let (sl, st) = l.request(n);
                                        rt.expand(st, &sl)
                                    })
                                });
                                if let Some(out) = routed {
                                    match &mut tasks[i] {
                                        Task::Search { t1: s, .. } => s.feed_expand(t1, n, &out),
                                        Task::Opening { lat, .. }
                                        | Task::Walk { lat, .. }
                                        | Task::Rooted { lat, .. }
                                        | Task::Anchor { lat, .. } => lat.feed_expand(n, &out),
                                        Task::EvenBid { .. } => {
                                            unreachable!("EvenBid does not request Expand")
                                        }
                                    }
                                    cpu_fed = true;
                                    continue;
                                }
                            }
                            kept.push(req);
                        }
                        if !cpu_fed {
                            reqs.extend(kept.drain(..).map(|req| (i, req)));
                            self.kept_buf = kept;
                            i += 1;
                            break;
                        }
                        cpu_iters += 1;
                        match self.advance(&mut tasks[i])? {
                            Next::Wait(more) => {
                                kept.extend(more);
                                if cpu_iters >= SUBMIT_CPU_FED_MAX_ITERS {
                                    reqs.extend(kept.drain(..).map(|req| (i, req)));
                                    self.kept_buf = kept;
                                    i += 1;
                                    break;
                                }
                                swap(&mut r, &mut kept);
                            }
                            Next::Replace(v) => {
                                kept.clear();
                                self.kept_buf = kept;
                                let last = tasks.len() - 1;
                                deferred.retain(|d| d.0 != i);
                                for d in deferred.iter_mut() {
                                    if d.0 == last {
                                        d.0 = i;
                                    }
                                }
                                let retired = tasks.swap_remove(i);
                                // Drop retired `Tier1` / `Lattice` / `StepState` directly on the
                                // owning worker thread so allocations recycle into L2-hot TLS pools
                                // instead of leaving cross-thread mimalloc arenas uncollected.
                                drop(retired);
                                tasks.extend(v);
                                break;
                            }
                        }
                    }
                }
                Next::Replace(v) => {
                    // Queued requests are all for tasks before `i`; the
                    // one moved into `i` and the new ones come next.
                    let last = tasks.len() - 1;
                    deferred.retain(|d| d.0 != i);
                    for d in deferred.iter_mut() {
                        if d.0 == last {
                            d.0 = i;
                        }
                    }
                    let retired = tasks.swap_remove(i);
                    // Drop directly on the owning worker thread to keep TLS pools L2-hot and
                    // avoid cross-thread mimalloc arena retention into Rooted T2.
                    drop(retired);
                    tasks.extend(v);
                }
            }
        }
        // tier-1 batching: hold sink values (and optionally trunk-less first expansions via
        // `LATTICE_T1_TRUNKS=1`) back until enough are waiting or the epoch/wait releases;
        // never for deep policy games (GenConfig::deep_workers) or `open_phase` (`self.collect.is_some()`,
        // which has no idle-sleep loop and already batches all openings together).
        if let Some((k, wait, ep, hold_idle)) = self
            .t1_batch_cfg()
            .filter(|_| !self.cfg.deep_game && self.collect.is_none())
        {
            // `LATTICE_T1_ALL=1`: every value request (openings' and rooted searches' sinks, node values), not only
            // tier-1 search sinks
            let all = self.t1_all_cfg();
            let trunks = t1_trunks();
            let is_t1 = |ti: usize, r: &Req| req_is_t1(tasks, ti, r, all, trunks);
            let fresh = reqs.iter().filter(|&&(ti, ref r)| is_t1(ti, r)).count();
            let oldest = deferred.first().map(|d| d.2.elapsed());
            let others = reqs.len() - fresh;
            // `LATTICE_T1_EPOCH_US` > 0: every group releases at the same clock boundaries (one period), so the
            // tier-1 rows of all groups meet in the same calls and the calls between carry none.
            let epoch_turned = ep > 0
                && deferred
                    .first()
                    .is_some_and(|d| epoch_of(d.2, ep) != epoch_of(Instant::now(), ep));
            let send = t1_batch_should_send(
                ep,
                k,
                fresh,
                deferred.len(),
                others,
                epoch_turned,
                oldest,
                wait,
                hold_idle,
                self.draining,
            );
            if send {
                if !deferred.is_empty() {
                    T1_BATCH[1].fetch_add(1, Relaxed);
                }
                reqs.extend(deferred.drain(..).map(|(ti, r, _)| (ti, r)));
            } else if fresh > 0 {
                T1_BATCH[0].fetch_add(1, Relaxed);
                let now = Instant::now();
                self.t1_keep_buf.clear();
                for (ti, r) in reqs.drain(..) {
                    if is_t1(ti, &r) {
                        deferred.push((ti, r, now));
                    } else {
                        self.t1_keep_buf.push((ti, r));
                    }
                }
                swap(&mut reqs, &mut self.t1_keep_buf);
            }
        }
        // Expansions and values, one call (reusing flat `slots_buf` / `slot_ranges` / `decls_buf`
        // and recycled `InFlight` index buffers).
        self.slots_buf.clear();
        self.slot_ranges.clear();
        let mut ex_idx = bufs.ex_idx;
        let mut val_idx = bufs.val_idx;
        for (k, &(ti, r)) in reqs.iter().enumerate() {
            match r {
                Req::Expand { t1, n } => {
                    let l = lat_of(&tasks[ti], t1);
                    let rng = l.push_request_slots(n, &mut self.slots_buf);
                    self.slot_ranges.push(rng);
                    ex_idx.push(k);
                }
                Req::T1Energy { .. } => {}
                Req::T1Value { .. } | Req::LatValue { .. } | Req::EvenBidValue => val_idx.push(k),
            }
        }
        // Energy priors: each tier-1 sink value request also asks for its
        // declaration's energy (a kid-less tier-2 row); so does each rooted
        // search's sink value request for energy-weighted targets, plus any
        // Stage-1 `CorePool` burst screening `Req::T1Energy` requests.
        let mut en_idx = bufs.en_idx;
        self.decls_buf.clear();
        for (k, &(ti, r)) in reqs.iter().enumerate() {
            if let (Req::T1Energy { t1, n }, Task::Search { t1: s, .. }) = (r, &tasks[ti]) {
                let l = s.lattice(t1);
                self.decls_buf
                    .push(decl_state(&l.start, l.nodes[n as usize].state().done()));
                en_idx.push(k);
            }
        }
        let rooted_energy = self.cfg.rooted.mean_too && self.cfg.rooted.energy_temp > 0.0;
        if self.cfg.t1.wants_energy() || rooted_energy {
            for &k in &val_idx {
                let (ti, r) = reqs[k];
                let l = match (r, &tasks[ti]) {
                    (Req::T1Value { t1, n }, Task::Search { t1: s, .. })
                        if n != NONE
                            && s.wants_energy_node(t1)
                            && s.lattice(t1).nodes[n as usize].energy.is_none() =>
                    {
                        Some((s.lattice(t1), n))
                    }
                    (Req::LatValue { n }, Task::Rooted { lat, .. } | Task::Anchor { lat, .. })
                        if rooted_energy =>
                    {
                        Some((lat, n))
                    }
                    _ => None,
                };
                if let Some((l, n)) = l {
                    self.decls_buf
                        .push(decl_state(&l.start, l.nodes[n as usize].state().done()));
                    en_idx.push(k);
                }
            }
        }
        for &k in &val_idx {
            let (ti, r) = reqs[k];
            match (r, &mut tasks[ti]) {
                (Req::T1Value { t1, n }, Task::Search { t1: s, .. }) if n != NONE => {
                    s.ensure_sink_worlds(t1, n);
                }
                (
                    Req::LatValue { n },
                    Task::Rooted { lat, .. } | Task::Walk { lat, .. } | Task::Anchor { lat, .. },
                ) => {
                    lat.ensure_sink_worlds(n);
                }
                _ => {}
            }
        }
        let mut ex_reqs = Vec::with_capacity(ex_idx.len() + en_idx.len());
        for (j, &k) in ex_idx.iter().enumerate() {
            let (ti, Req::Expand { t1, n }) = reqs[k] else {
                unreachable!()
            };
            let l = lat_of(&tasks[ti], t1);
            let sr = self.slot_ranges[j].clone();
            ex_reqs.push(ExpandReq {
                root: &l.start,
                node: l.nodes[n as usize].state(),
                slots: &self.slots_buf[sr],
                trunk: l.trunk.clone(),
            });
        }
        for (&k, d) in en_idx.iter().zip(&self.decls_buf) {
            let (ti, r) = reqs[k];
            let t1 = match r {
                Req::T1Value { t1, .. } | Req::T1Energy { t1, .. } => t1,
                _ => NONE,
            };
            let l = lat_of(&tasks[ti], t1);
            ex_reqs.push(ExpandReq {
                root: &l.start,
                node: d,
                slots: &[],
                trunk: l.trunk.clone(),
            });
        }
        let rooted_st = self.rooted_needs_sink_trunks();
        let mut states: Vec<&StepState> = Vec::with_capacity(val_idx.len());
        let mut val_counts = bufs.val_counts;
        val_counts.reserve(val_idx.len());
        self.state_trunks_buf.clear();
        for &k in &val_idx {
            let (ti, r) = reqs[k];
            let before = states.len();
            match (r, &tasks[ti]) {
                (Req::T1Value { t1, n }, Task::Search { t1: s, .. }) => {
                    if n == NONE {
                        s.push_node_value_states(t1, &mut states, &mut self.state_trunks_buf);
                    } else {
                        let ws = s.sink_value_states(t1, n);
                        let need_tr = ws.len() <= 1 && keep_sink_trunks_at(t1 == 0);
                        for st in ws {
                            states.push(st);
                            self.state_trunks_buf.push(need_tr);
                        }
                    }
                }
                (Req::LatValue { n }, Task::Rooted { lat, .. }) => {
                    let ws = lat.sink_value_states(n);
                    let multi = ws.len() > 1;
                    let kth_tr = self.kth_head.is_some() && keep_sink_trunks();
                    for (wi, st) in ws.iter().enumerate() {
                        states.push(st);
                        self.state_trunks_buf
                            .push(if multi { wi == 0 && kth_tr } else { rooted_st });
                    }
                }
                (Req::LatValue { n }, Task::Walk { lat, .. } | Task::Anchor { lat, .. }) => {
                    for st in lat.sink_value_states(n) {
                        states.push(st);
                        self.state_trunks_buf.push(false);
                    }
                }
                (Req::EvenBidValue, Task::EvenBid { probe_state, .. }) => {
                    states.push(probe_state);
                    self.state_trunks_buf.push(false);
                }
                _ => unreachable!("request and task disagree"),
            }
            val_counts.push(states.len() - before);
        }
        // Skip empty `eval.submit(&[], &[])` (either all work is held in `deferred`, all
        // tasks completed on CPU/drain, or T1 stop triggered mid-round).
        if self.should_stop_t1_now() || (ex_reqs.is_empty() && states.is_empty()) {
            let idle = !self.should_stop_t1_now() && !deferred.is_empty();
            self.c
                .cpu_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
            return Ok(InFlight {
                pending: Pending::ready(Ok((Vec::new(), Vec::new()))),
                reqs,
                ex_idx,
                val_idx,
                val_counts,
                en_idx,
                kids: 0,
                idle,
            });
        }
        let pending = eval.submit_with_trunks(&ex_reqs, &states, &self.state_trunks_buf)?;
        drop(ex_reqs);
        drop(states);
        let kids = self.slots_buf.len();
        self.c
            .cpu_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(InFlight {
            pending,
            reqs,
            ex_idx,
            val_idx,
            val_counts,
            en_idx,
            kids,
            idle: false,
        })
    }

    /// Wait for a submitted call and hand its results to the tasks.
    fn feed(&mut self, tasks: &mut [Task], f: InFlight) -> Result<()> {
        let InFlight {
            pending,
            reqs,
            ex_idx,
            val_idx,
            val_counts,
            en_idx,
            kids,
            idle,
        } = f;
        if idle || (ex_idx.is_empty() && val_idx.is_empty() && en_idx.is_empty()) {
            self.recycle_inflight(reqs, ex_idx, val_idx, val_counts, en_idx);
            return Ok(());
        }
        let t1 = Instant::now();
        let (outs, vals) = pending.wait()?;
        let t2 = Instant::now();
        for (j, &k) in ex_idx.iter().enumerate() {
            let (ti, Req::Expand { t1, n }) = reqs[k] else {
                unreachable!()
            };
            if self.cfg.distill_tau > 0.0 && self.rng.gen::<f64>() < self.cfg.distill_frac {
                let l = lat_of(&tasks[ti], t1);
                let o = &outs[j];
                let slots = l.request(n).0;
                if !slots.is_empty() {
                    let tau = self.cfg.distill_tau;
                    let mut best: HashMap<u8, f32> = HashMap::new();
                    for (&(cell, _), &v) in slots.iter().zip(&o.values) {
                        let b = best.entry(cell).or_insert(v);
                        *b = b.max(v);
                    }
                    let kids = slots
                        .iter()
                        .zip(&o.values)
                        .map(|(&(cell, slot), &v)| {
                            let w = (f64::from(v - best[&cell]) / tau).exp() as f32;
                            (cell, slot, w, v, 1.0)
                        })
                        .collect();
                    let rec = T2Record {
                        node: l.nodes[n as usize].state().clone(),
                        kids,
                        n: 1.0,
                        q: o.value,
                        ns: 1.0,
                    };
                    encode_t2(&l.start, &rec, &mut self.t2w, self.cfg.lview, self.lview_v2)?;
                    self.c.t2_records.fetch_add(1, Relaxed);
                }
            }
            match &mut tasks[ti] {
                Task::Search { t1: s, .. } => s.feed_expand(t1, n, &outs[j]),
                Task::Opening { lat, .. }
                | Task::Walk { lat, .. }
                | Task::Rooted { lat, .. }
                | Task::Anchor { lat, .. } => lat.feed_expand(n, &outs[j]),
                Task::EvenBid { .. } => unreachable!("EvenBid does not request Expand"),
            }
        }
        for (j, &k) in en_idx.iter().enumerate() {
            let e = outs[ex_idx.len() + j].energy;
            let (ti, r) = reqs[k];
            match (r, &mut tasks[ti]) {
                (Req::T1Value { t1, n }, Task::Search { t1: s, .. }) => {
                    s.lattice_mut(t1).feed_energy(n, e)
                }
                (Req::T1Energy { t1, n }, Task::Search { t1: s, .. }) => {
                    s.feed_burst_energy(t1, n, e);
                }
                (Req::LatValue { n }, Task::Rooted { lat, .. } | Task::Anchor { lat, .. }) => {
                    lat.feed_energy(n, e)
                }
                _ => unreachable!("energy request and task disagree"),
            }
        }
        let mut vpos = 0usize;
        for (j, &k) in val_idx.iter().enumerate() {
            let cnt = val_counts[j];
            let slice = &vals[vpos..vpos + cnt];
            vpos += cnt;
            let (ti, r) = reqs[k];
            match (r, &mut tasks[ti]) {
                (Req::T1Value { t1, n }, Task::Search { t1: s, .. }) => {
                    if n == NONE {
                        s.feed_node_value_multi(t1, slice);
                    } else {
                        s.feed_sink_value_multi(t1, n, slice);
                    }
                }
                (
                    Req::LatValue { n },
                    Task::Walk { lat, .. } | Task::Rooted { lat, .. } | Task::Anchor { lat, .. },
                ) => lat.feed_value_multi(n, slice),
                (Req::EvenBidValue, Task::EvenBid { probe_val, .. }) => {
                    *probe_val = Some(slice[0].v);
                }
                _ => unreachable!(),
            }
        }
        if self.cfg.latgen_core_pool_burst {
            for task in tasks.iter_mut() {
                if let Task::Search { t1: s, .. } = task {
                    s.finish_core_pool_burst_batch();
                }
            }
        }
        let ex_len = ex_idx.len() as u64;
        let val_len = vpos as u64;
        self.recycle_inflight(reqs, ex_idx, val_idx, val_counts, en_idx);
        let c = self.c;
        c.rounds.fetch_add(1, Relaxed);
        c.expansions.fetch_add(ex_len, Relaxed);
        c.kids.fetch_add(kids as u64, Relaxed);
        c.values.fetch_add(val_len, Relaxed);
        c.eval_ns.fetch_add((t2 - t1).as_nanos() as u64, Relaxed);
        c.cpu_ns.fetch_add(t2.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }
}

/// A worker's share of games that submit their net calls together.
#[derive(Default)]
struct Group {
    tasks: Vec<Task>,
    inflight: Option<InFlight>,
    /// Tier-1 sink value requests held back for a bigger tier-1 batch ([`t1_batch`]): (task, request, since).
    deferred: Vec<(usize, Req, Instant)>,
    /// True when the latest `submit_round` sent nothing because all work is deferred on `t1_batch`.
    idle: bool,
}

/// Tier-1 batching (2026-11-04): a group holds its tier-1 sink value requests until it has `LATTICE_T1_MIN` of them
/// or the oldest has waited `LATTICE_T1_WAIT_US` (default 3000), so most calls carry no tier-1 rows and skip the
/// tier-1 replay (a fixed ~0.6-0.85 ms however few rows). 0 = off. `LATTICE_FLIP_WHAT=t1b`: on in arm 1 only.
fn t1_batch() -> Option<(usize, std::time::Duration)> {
    static V: std::sync::OnceLock<(usize, u64)> = std::sync::OnceLock::new();
    let (k, us) = *V.get_or_init(|| {
        let f = |n: &str, d: u64| {
            std::env::var(n)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        (
            f("LATTICE_T1_MIN", 0) as usize,
            f("LATTICE_T1_WAIT_US", 3000),
        )
    });
    if k == 0 || (crate::lattice::flip_applies("t1b") && crate::lattice::flip_arm() == 0) {
        return None;
    }
    Some((k, std::time::Duration::from_micros(us)))
}

/// `LATTICE_T1_HOLD_IDLE=1`: keep holding even when the group has nothing else to send (its round is then an empty
/// call, a one-call delay); the wait cap still releases.
fn t1_all() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env::var("LATTICE_T1_ALL").is_ok_and(|v| v == "1"))
}

/// Sample a root child index with temperature `temp` and optional Dirichlet noise,
/// zeroing out any child with visits `< min_frac * max_visits` when `min_frac > 0.0`
/// (always keeping children at `max_visits` so the distribution is never empty).
fn pick_root_child(
    visits: &[f64],
    temp: f64,
    min_frac: f32,
    alpha: f64,
    frac: f64,
    rng: &mut impl Rng,
) -> usize {
    if min_frac <= 0.0 || visits.len() <= 1 {
        return noisy_pick(visits, temp, alpha, frac, rng);
    }
    let max_v = visits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let thresh = f64::from(min_frac * (max_v as f32));
    let kept: Vec<usize> = visits
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v >= thresh || v >= max_v).then_some(i))
        .collect();
    let kept_visits: Vec<f64> = kept.iter().map(|&i| visits[i]).collect();
    kept[noisy_pick(&kept_visits, temp, alpha, frac, rng)]
}

/// Smooth exponential temperature schedule for Boltzmann-Q root selection:
/// `tau(t) = tau_min + (tau0 - tau_min) * exp(-t / decay)` when `decay > 0.0`,
/// else constant `tau0`.
#[inline]
fn boltzmann_q_tau(tau0: f64, tau_min: f64, decay: f64, played: u32) -> f64 {
    let t0 = if tau0 > 0.0 { tau0 } else { 0.0 };
    let tmin = if tau_min > 0.0 { tau_min.min(t0) } else { 0.0 };
    if decay > 0.0 {
        tmin + (t0 - tmin) * (-(f64::from(played)) / decay).exp()
    } else {
        t0
    }
}

/// Sample an index from `qs` via Boltzmann softmax `w_i = exp((q_i - q_max) / tau)`.
/// Preserves strictly positive probability for all entries whenever `tau > 0.0`.
fn pick_boltzmann_q(qs: &[f64], tau: f64, rng: &mut impl Rng) -> usize {
    if qs.len() <= 1 {
        return 0;
    }
    let mut best = 0usize;
    let mut q_max = f64::NEG_INFINITY;
    for (i, &q) in qs.iter().enumerate() {
        if q > q_max {
            q_max = q;
            best = i;
        }
    }
    if tau <= 0.0 || !q_max.is_finite() {
        return best;
    }
    let mut sum = 0.0f64;
    let mut ws = Vec::with_capacity(qs.len());
    for &q in qs {
        let w = if q.is_finite() {
            ((q - q_max) / tau).exp()
        } else {
            0.0
        };
        ws.push(w);
        sum += w;
    }
    if !(sum > 0.0 && sum.is_finite()) {
        return best;
    }
    let mut u = rng.gen::<f64>() * sum;
    for (i, &w) in ws.iter().enumerate() {
        u -= w;
        if u < 0.0 {
            return i;
        }
    }
    ws.len() - 1
}

/// Return `(child_ids, child_root_qs)` for all visited root children (`done_n >= 1`),
/// or all root children if none have `done_n >= 1`.
fn root_children_qs(t1: &Tier1) -> (Vec<u32>, Vec<f64>) {
    let root = &t1.nodes[0];
    let mut cands = Vec::with_capacity(root.children.len());
    let mut qs = Vec::with_capacity(root.children.len());
    for &c in &root.children {
        let ch = &t1.nodes[c as usize];
        if ch.done_n() >= 1 {
            cands.push(c);
            qs.push(ch.done_q_for_parent().unwrap_or_else(|| ch.q_for_parent()));
        }
    }
    if cands.is_empty() {
        for &c in &root.children {
            let ch = &t1.nodes[c as usize];
            cands.push(c);
            let q = if ch.n == 0 && ch.pm.is_none() {
                0.5
            } else {
                ch.q_for_parent()
            };
            qs.push(q);
        }
    }
    (cands, qs)
}

/// Clamp `state.turn_cap` after a multi-point board reset to at most
/// `state.turn + base_turn_cap * rem_boards`, where `rem_boards` is the maximum
/// number of boards that can still be played (`(ptw - sc0) + (ptw - sc1) - 1`).
/// Returns `true` iff `state.turn_cap` was strictly reduced.
#[inline]
fn clamp_reset_turn_cap(state: &mut MinionsState, base_turn_cap: u16) -> bool {
    if base_turn_cap == 0 || state.turn_cap == 0 || state.points_to_win <= 1 {
        return false;
    }
    let rem_boards = u16::from(state.points_to_win.saturating_sub(state.scores[0]))
        .saturating_add(u16::from(state.points_to_win.saturating_sub(state.scores[1])))
        .saturating_sub(1)
        .max(1);
    let max_cap = state
        .turn
        .saturating_add(base_turn_cap.saturating_mul(rem_boards));
    if max_cap < state.turn_cap {
        state.turn_cap = max_cap;
        true
    } else {
        false
    }
}

/// Cap-relative turns played since game start: `cfg.turn_cap - state.turns_left()` when
/// `cfg.turn_cap > 0` (opening-invariant at `turn_cap = opening_turns + cfg.turn_cap`),
/// or `state.turn` when uncapped (`cfg.turn_cap == 0`).
#[inline]
fn played_turns(cfg: &GenConfig, state: &MinionsState) -> u16 {
    if cfg.turn_cap > 0 {
        let cap = if state.turn_cap > cfg.turn_cap {
            cfg.turn_cap
                .saturating_mul(u16::from(state.points_to_win.max(1)))
        } else {
            cfg.turn_cap
        };
        cap.saturating_sub(state.turns_left())
    } else {
        state.turn
    }
}

/// Whether `decided_n1` early stop / `decided_skip_rooted` is eligible at `state`:
/// gates on per-board turns played (`state.turn - board_start_turn >= decided_min_turn`)
/// uniformly across 1-pt and multi-point boards (non-deciding `0-0`/`0-1` and deciding
/// `1-1`/`2-2` boards) regardless of `turn_cap`.
#[inline]
fn decided_turn_ok(state: &MinionsState, board_start_turn: u16, decided_min_turn: u32) -> bool {
    if decided_min_turn == 0 {
        return true;
    }
    let board_turn = state.turn.saturating_sub(board_start_turn);
    u32::from(board_turn) >= decided_min_turn
}

/// Compute turn-scheduled `(temp1, dir1_frac)` for a root search at `turn`.
///
/// - When `temp1_greedy_turn > 0 && turn >= temp1_greedy_turn`: effective `temp1 = 0.0`.
/// - Else when `temp1_early_turns > 0 && temp1_early > 0.0 && turn < temp1_early_turns`:
///   effective `temp1 = temp1_early`.
/// - Otherwise: `cfg.temp1`.
/// - When `dir1_early_turns > 0 && turn >= dir1_early_turns`: effective `dir1_frac = 0.0`;
///   otherwise `cfg.dir1_frac`.
#[inline]
fn effective_temp1_dir1(cfg: &GenConfig, turn: u32) -> (f64, f64) {
    let temp1 = if cfg.temp1_decay > 0.0 {
        let tmin = if cfg.temp1 > 0.0 { cfg.temp1 } else { 0.0 };
        let t0 = if cfg.temp1_early > tmin {
            cfg.temp1_early
        } else {
            tmin
        };
        tmin + (t0 - tmin) * (-f64::from(turn) / cfg.temp1_decay).exp()
    } else if cfg.temp1_greedy_turn > 0 && turn >= cfg.temp1_greedy_turn {
        0.0
    } else if cfg.temp1_early_turns > 0 && cfg.temp1_early > 0.0 && turn < cfg.temp1_early_turns {
        cfg.temp1_early
    } else {
        cfg.temp1
    };
    let dir1_frac = if cfg.dir1_early_turns > 0 && turn >= cfg.dir1_early_turns {
        0.0
    } else {
        cfg.dir1_frac
    };
    (temp1, dir1_frac)
}

/// Progress toward `cfg.target_t1`: counts real root T1 turns (excluding bonus interior
/// `--t1-min-visits` records so `--target-t1` never cuts real game turns short), and also
/// excludes decided-stopped turns when `cfg.decided_skip_quota` is set (preserving exact
/// `t1_records` and carryover conservation).
#[inline]
fn t1_quota_progress(cfg: &GenConfig, c: &GenCounters) -> u64 {
    let total = c
        .t1_records
        .load(Relaxed)
        .saturating_sub(c.t1_interior_records.load(Relaxed));
    if cfg.decided_skip_quota {
        total.saturating_sub(c.decided_stops.load(Relaxed))
    } else {
        total
    }
}

/// Return `true` when root `t1.nodes[0]` is decisively won/lost for BOTH the current board
/// (`|root_q - even_q| >= margin * eq_slope`) AND the overall match (`|root_q - 0.5| >= margin`),
/// AND the visited root children have flat top-quarter Q spread (`q_best - q_p75 <= spread * eq_slope`).
///
/// Requiring both `|root_q - even_q| >= margin * eq_slope` and `|root_q - 0.5| >= margin` ensures:
/// - Even multi-point boards (`Q ≈ even_q`, e.g. 0.75 at 2-pt 1-0) never trigger.
/// - Close-match multi-point boards where the leader is losing the current board (`Q ≈ 0.60` at 1-0,
///   heading to deciding 1-1 where bankroll carry matters) never trigger.
/// - Truly decided boards/matches (`Q >= 0.747` / `<= 0.253` on 1-pt or `Q >= 0.874` on 2-pt 1-0) do.
///
/// When `min_child_visits > 0`, restricts the spread check to verified children with
/// `done_n >= min_child_visits` and requires at least 2 verified children when multiple
/// root children exist (keeping a verified 1-child root eligible for decided stop).
/// When `min_child_visits == 0`, preserves legacy behavior across all visited children.
fn is_decided_turn(t1: &Tier1, margin: f32, spread: f32, min_child_visits: u32) -> bool {
    let root = &t1.nodes[0];
    let scores = root.state.base.scores;
    let ptw = root.state.base.points_to_win;
    let even_q = match_equity_even(scores, ptw);
    let eq_slope = match_equity_slope(scores, ptw);
    let root_q = t1.root_value();
    if !root_q.is_finite()
        || (root_q - even_q).abs() < f64::from(margin) * eq_slope
        || (root_q - 0.5).abs() < f64::from(margin)
    {
        return false;
    }
    if root.children.is_empty() {
        return false;
    }
    let mut qs: Vec<f64> = Vec::with_capacity(root.children.len());
    for &c in &root.children {
        let ch = &t1.nodes[c as usize];
        if min_child_visits > 0 && ch.done_n() < min_child_visits {
            continue;
        }
        let Some(q_root) = ch.done_q_for_parent() else {
            continue;
        };
        if q_root.is_finite() {
            qs.push(q_root);
        }
    }
    if qs.is_empty() {
        return false;
    }
    if qs.len() == 1 {
        return (min_child_visits == 0 || root.children.len() == 1)
            && 0.0 <= f64::from(spread) * eq_slope;
    }
    qs.sort_by(|a, b| a.total_cmp(b));
    let q_best = qs[qs.len() - 1];
    let p75_idx = ((qs.len() - 1) * 3) / 4;
    let q_p75 = qs[p75_idx];
    (q_best - q_p75) <= f64::from(spread) * eq_slope
}

/// Classify whether request `r` for `tasks[ti]` needs a tier-1 GPU pass and should be held by
/// `t1_batch` (`trunks = LATTICE_T1_TRUNKS=1` includes trunk-less `Req::Expand`s).
#[inline]
fn req_is_t1(tasks: &[Task], ti: usize, r: &Req, all: bool, trunks: bool) -> bool {
    match r {
        Req::T1Value { n, .. } => all || *n != NONE,
        Req::T1Energy { .. } => false,
        Req::LatValue { .. } | Req::EvenBidValue => all,
        // Defer trunk-less expands for Search (`t1 != NONE`) and Rooted/Walk/Anchor
        // (all of which set `node.busy = true` on `Need::Expand`). Only `Task::Opening`
        // uses `ensure_expanded` without `busy` and would otherwise re-emit duplicate expands.
        Req::Expand { t1, .. } => {
            trunks
                && match &tasks[ti] {
                    Task::Opening { .. } => false,
                    Task::Search { .. } => *t1 != NONE && lat_of(&tasks[ti], *t1).trunk.is_none(),
                    _ => lat_of(&tasks[ti], *t1).trunk.is_none(),
                }
        }
    }
}

/// Whether `submit_round` should flush deferred + fresh tier-1 requests now rather than holding.
/// When `draining` is true and `others == 0`, bypasses `hold_idle` (`LATTICE_T1_HOLD_IDLE=1`) so
/// tail-drain straggler rounds flush immediately instead of sleeping `LATTICE_T1_EPOCH_US` per wave.
#[inline]
#[allow(clippy::too_many_arguments)]
fn t1_batch_should_send(
    ep: u64,
    k: usize,
    fresh: usize,
    deferred_len: usize,
    others: usize,
    epoch_turned: bool,
    oldest_elapsed: Option<Duration>,
    wait: Duration,
    hold_idle: bool,
    draining: bool,
) -> bool {
    (ep == 0 && fresh + deferred_len >= k)
        || epoch_turned
        || oldest_elapsed.is_some_and(|a| a >= wait)
        || (others == 0 && fresh + deferred_len > 0 && (!hold_idle || draining))
}

/// `LATTICE_T1_TRUNKS=1`: hold trunk-less `Req::Expand`s (`l.trunk.is_none()`) in `t1_batch`
/// alongside tier-1 value requests so they coalesce into epoch tier-1 replays instead of
/// triggering tiny 1..15-row tier-1 replays between epochs.
fn t1_trunks() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env::var("LATTICE_T1_TRUNKS").is_ok_and(|v| v == "1"))
}

fn t1_hold_idle() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env::var("LATTICE_T1_HOLD_IDLE").is_ok_and(|v| v == "1"))
}

fn t1_epoch() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        env::var("LATTICE_T1_EPOCH_US")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// The release period `t` falls in (microseconds since the process's first call).
fn epoch_of(t: Instant, period_us: u64) -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    let t0 = *T0.get_or_init(Instant::now);
    t.saturating_duration_since(t0).as_micros() as u64 / period_us
}

/// Tier-1 batching: rounds that held their sink values back, and that sent them.
pub static T1_BATCH: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Reusable `InFlight` request/index buffers pooled on [`Worker`].
#[derive(Default)]
struct InFlightBufs {
    reqs: Vec<(usize, Req)>,
    ex_idx: Vec<usize>,
    val_idx: Vec<usize>,
    val_counts: Vec<usize>,
    en_idx: Vec<usize>,
}

/// A submitted round: the call, and which task asked for each result.
struct InFlight {
    pending: Pending,
    reqs: Vec<(usize, Req)>,
    ex_idx: Vec<usize>,
    val_idx: Vec<usize>,
    /// Number of batched `ValueOut` rows per entry in `val_idx` (`K` for paired spell sinks, else `1`).
    val_counts: Vec<usize>,
    /// Sink value requests that also asked for their declaration's energy
    /// (outputs after the expansions').
    en_idx: Vec<usize>,
    kids: usize,
    idle: bool,
}

/// The bid at which the tier-1 values rate the opening on `(graveyards, water)` even
/// under explicit `turn_cap` (as [`crate::stepsp::bid_on_map_cap`]).
pub fn lattice_bid_on_map_cap(
    eval: &dyn LatticeEval,
    graveyards: Bb,
    water: Bb,
    turn_cap: u16,
) -> Result<i16> {
    let v = |b: i16| -> Result<f32> {
        let s = StepState::begin(
            &MinionsState::with_map_and_bid(b, graveyards, water).with_turn_cap(turn_cap),
            0,
        );
        Ok(eval.value(&[&s])?[0])
    };
    let (mut lo, mut hi) = (BID_MIN, BID_MAX);
    if v(lo)? < 0.5 {
        return Ok(lo);
    }
    if v(hi)? >= 0.5 {
        return Ok(hi);
    }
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

/// The bid at which the tier-1 values rate the opening on `(graveyards, water)` even
/// at default `MAX_TURNS` (as [`crate::stepsp::bid_on_map`]).
pub fn lattice_bid_on_map(eval: &dyn LatticeEval, graveyards: Bb, water: Bb) -> Result<i16> {
    lattice_bid_on_map_cap(eval, graveyards, water, MAX_TURNS)
}

/// The bid at which the tier-1 values rate the opening even (as
/// [`crate::stepsp::bid`]).
pub fn lattice_bid(eval: &dyn LatticeEval) -> Result<i16> {
    lattice_bid_on_map(eval, DEFAULT_GRAVEYARD_BB, 0)
}

fn make_t2_writer(
    dir: PathBuf,
    w: usize,
    per_chunk: usize,
    arb_data: bool,
    spells_v2: bool,
) -> ChunkWriter {
    let mut x = if arb_data && spells_v2 {
        ChunkWriter::new(
            dir,
            w,
            MLA2_MAGIC,
            ARB_BIN_VERSION_V2,
            MLA2_REC_BYTES_V2,
            per_chunk,
        )
        .with_rosters()
    } else if arb_data {
        ChunkWriter::new(dir, w, MLA2_MAGIC, ARB_BIN_VERSION, MLA2_REC_BYTES, per_chunk)
            .with_rosters()
    } else {
        ChunkWriter::new(dir, w, b"MLT2", T2_VERSION, T2_REC_BYTES, per_chunk)
    };
    x.side = Some((b"MLTK", Vec::new(), T2_KID_BYTES));
    x
}

fn make_worker<'a>(
    cfg: &'a GenConfig,
    bid: i16,
    lview_v2: bool,
    w: usize,
    t1_dir: &Path,
    t2_dir: &Path,
    c: &'a GenCounters,
) -> Worker<'a> {
    make_worker_with(cfg, bid, lview_v2, cfg.arb_roster, w, t1_dir, t2_dir, c)
}

#[allow(clippy::too_many_arguments)]
fn make_worker_with<'a>(
    cfg: &'a GenConfig,
    bid: i16,
    lview_v2: bool,
    arb_data: bool,
    w: usize,
    t1_dir: &Path,
    t2_dir: &Path,
    c: &'a GenCounters,
) -> Worker<'a> {
    let spells_v2 = arb_data && cfg.spells_wave >= 1;
    let roster_mix = if cfg.roster_mix.is_empty() {
        default_roster_mix()
    } else {
        cfg.roster_mix.clone()
    };
    let necro_mix = cfg.necro_mix.clone();
    Worker {
        cfg,
        c,
        rng: ChaCha8Rng::seed_from_u64(
            cfg.seed ^ (w as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        ),
        bid,
        t1w: if arb_data && spells_v2 {
            ChunkWriter::new(
                t1_dir.to_path_buf(),
                w,
                MSTA_MAGIC,
                ARB_BIN_VERSION_V2,
                MSTA_REC_BYTES_V2,
                cfg.chunk_records,
            )
            .with_rosters()
        } else if arb_data {
            ChunkWriter::new(
                t1_dir.to_path_buf(),
                w,
                MSTA_MAGIC,
                ARB_BIN_VERSION,
                MSTA_REC_BYTES,
                cfg.chunk_records,
            )
            .with_rosters()
        } else {
            ChunkWriter::new(
                t1_dir.to_path_buf(),
                w,
                b"MSTP",
                VERSION,
                REC_BYTES,
                cfg.chunk_records,
            )
        },
        t2w: {
            let mut x = make_t2_writer(
                t2_dir.to_path_buf(),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            );
            if cfg.teacher_view && !arb_data {
                x.side2 = Some((b"MLTO", Vec::new(), OLD_REC_BYTES));
            }
            x
        },
        t2x: (cfg.rooted_keep > 0).then(|| {
            make_t2_writer(
                t2_dir.with_file_name("t2x"),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            )
        }),
        t2v: (cfg.rooted_keep > 0 && cfg.rank_visits > 0 && cfg.rank_orders).then(|| {
            make_t2_writer(
                t2_dir.with_file_name("t2v"),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            )
        }),
        t2l: if cfg.rooted_keep > 0 && cfg.rank_visits > 0 && cfg.rank_orders {
            (0..cfg.rank_lcb_c.len())
                .map(|i| {
                    make_t2_writer(
                        t2_dir.with_file_name(format!("t2l{i}")),
                        w,
                        cfg.chunk_records,
                        arb_data,
                        spells_v2,
                    )
                })
                .collect()
        } else {
            Vec::new()
        },
        t2u: if cfg.rooted_keep > 0 && cfg.rank_visits > 0 && cfg.rank_orders {
            (0..cfg.rank_lcb_c.len())
                .map(|i| {
                    make_t2_writer(
                        t2_dir.with_file_name(format!("t2u{i}")),
                        w,
                        cfg.chunk_records,
                        arb_data,
                        spells_v2,
                    )
                })
                .collect()
        } else {
            Vec::new()
        },
        t2n: if cfg.rooted_keep > 0 && cfg.rank_visits > 0 && cfg.rank_orders {
            (0..cfg.rank_lcb_c.len())
                .map(|i| {
                    make_t2_writer(
                        t2_dir.with_file_name(format!("t2n{i}")),
                        w,
                        cfg.chunk_records,
                        arb_data,
                        spells_v2,
                    )
                })
                .collect()
        } else {
            Vec::new()
        },
        t2p: if cfg.rooted_keep > 0 && cfg.rank_visits > 0 && cfg.rank_orders {
            (0..2)
                .map(|i| {
                    make_t2_writer(
                        t2_dir.with_file_name(format!("t2p{i}")),
                        w,
                        cfg.chunk_records,
                        arb_data,
                        spells_v2,
                    )
                })
                .collect()
        } else {
            Vec::new()
        },
        t2c: cfg.kth_cdf.as_ref().map(|_| {
            let mut x = make_t2_writer(
                t2_dir.with_file_name("t2c"),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            );
            x.side3 = Some((b"MLTC", Vec::new(), KTH_KID_BYTES));
            x.side3_ext = "kth";
            x
        }),
        t2d: cfg.kth_cdf.as_ref().map(|_| {
            let mut x = make_t2_writer(
                t2_dir.with_file_name("t2d"),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            );
            x.side3 = Some((b"MLTC", Vec::new(), KTH_KID_BYTES));
            x.side3_ext = "kth";
            x
        }),
        t2e: cfg.kth_cdf.as_ref().filter(|_| cfg.kth_own).map(|_| {
            let mut x = make_t2_writer(
                t2_dir.with_file_name("t2e"),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            );
            x.side3 = Some((b"MLTC", Vec::new(), KTH_KID_BYTES));
            x.side3_ext = "kth";
            x
        }),
        kth_head: cfg
            .kth_cdf
            .as_ref()
            .map(|p| Arc::new(CdfHead::load(p).expect("the --kth-cdf head (cdf.bin)"))),
        t2s: (cfg.rooted_keep > 0 && cfg.rank_visits > 0 && cfg.rank_orders).then(|| {
            make_t2_writer(
                t2_dir.with_file_name("t2s"),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            )
        }),
        t2y: (cfg.rooted_keep > 0 && cfg.rank_visits > 0).then(|| {
            make_t2_writer(
                t2_dir.with_file_name("t2y"),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            )
        }),
        t2r: (cfg.rooted_keep > 0 && cfg.rank_visits > 0).then(|| {
            let mut x = make_t2_writer(
                t2_dir.with_file_name("t2r"),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            );
            x.side3 = Some((b"MLTR", Vec::new(), RANK_BYTES));
            x
        }),
        t2m: cfg.rooted.mean_too.then(|| {
            make_t2_writer(
                t2_dir.with_file_name("t2m"),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            )
        }),
        t2j: cfg.t1_joint_telemetry.then(|| {
            make_t2_writer(
                t2_dir.with_file_name("t2j"),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            )
        }),
        t2k: (cfg.kid_floor > 0).then(|| {
            make_t2_writer(
                t2_dir.with_file_name("t2k"),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            )
        }),
        t2h: (cfg.harvest_min > 0).then(|| {
            make_t2_writer(
                t2_dir.with_file_name("t2h"),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            )
        }),
        t2b: (cfg.t2_backfill > 0).then(|| {
            make_t2_writer(
                t2_dir.with_file_name("t2b"),
                w,
                cfg.chunk_records,
                arb_data,
                spells_v2,
            )
        }),
        t1e: if arb_data && spells_v2 {
            ChunkWriter::new(
                t1_dir.with_file_name("t1e"),
                w,
                MLAE_MAGIC,
                ARB_BIN_VERSION_V2,
                MLAE_REC_BYTES_V2,
                cfg.chunk_records * 16,
            )
            .with_rosters()
        } else if arb_data {
            ChunkWriter::new(
                t1_dir.with_file_name("t1e"),
                w,
                MLAE_MAGIC,
                ARB_BIN_VERSION,
                MLAE_REC_BYTES,
                cfg.chunk_records * 16,
            )
            .with_rosters()
        } else {
            ChunkWriter::new(
                t1_dir.with_file_name("t1e"),
                w,
                b"MLTE",
                E_VERSION,
                E_REC_BYTES,
                cfg.chunk_records * 16,
            )
        },
        collect: None,
        pool: None,
        rooted_q: None,
        rooted_pool: None,
        twin: Vec::new(),
        wid: w,
        twin_n: 0,
        twin_w: rooted_twin().is_some().then(|| {
            std::io::BufWriter::new(
                std::fs::File::create(t1_dir.with_file_name(format!("twin_w{w:02}.jsonl")))
                    .expect("twin log"),
            )
        }),
        deadline: None,
        glog: cfg
            .game_log
            .then(|| GameLogs::new(&t1_dir.with_file_name("games"), w))
            .transpose()
            .expect("the explorer game logs"),
        lview_v2,
        arb_data,
        spells_v2,
        roster_mix,
        necro_mix,
        use_match_equity: true,
        lv_t1_pending: Default::default(),
        pending: Default::default(),
        carryover_in: None,
        carryover_out: None,
        carryover_age: HashMap::new(),
        board_start_turn: HashMap::new(),
        draining: false,
        abort: None,
        stop: None,
        in_t1_run: false,
        #[cfg(test)]
        t1_batch_override: None,
        #[cfg(test)]
        t1_all_override: None,
        var_rng: ChaCha8Rng::seed_from_u64(
            cfg.seed
                .wrapping_add(0x5641_5250_4F4F_4C00)
                ^ (w as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        ),
        var_local: Vec::new(),
        var_buf: None,
        rootdump: std::env::var_os("LATGEN_ROOT_DUMP").map(|_| {
            let d = t1_dir.with_file_name("rootdump");
            std::fs::create_dir_all(&d).expect("rootdump dir");
            std::io::BufWriter::new(std::fs::File::create(d.join(format!("w{w}.txt"))).expect("rootdump file"))
        }),
        slots_buf: Vec::new(),
        slot_ranges: Vec::new(),
        decls_buf: Vec::new(),
        inflight_pool: Vec::new(),
        kept_buf: Vec::new(),
        t1_keep_buf: Vec::new(),
        state_trunks_buf: Vec::new(),
        rooted_group_pcb_ng: HashMap::new(),
    }
}

/// Fail-fast drop guard for worker threads: sets `abort` and `stop` if the worker
/// returns an error or unwinds via panic, so sibling workers abort within seconds.
struct WorkerAbortGuard<'a> {
    abort: &'a AtomicBool,
    stop: &'a AtomicBool,
    armed: bool,
}

impl Drop for WorkerAbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.abort.store(true, Relaxed);
            self.stop.store(true, Relaxed);
        }
    }
}

pub fn generate(cfg: &GenConfig, eval: Arc<dyn LatticeEval>) -> Result<()> {
    let finish_fail0 = finish_moves_fail_count();
    let sat_fallback0 = exact_sat_fallback_count();
    ensure!(
        cfg.points_to_win >= 1,
        "lattice-gen: --points-to-win must be >= 1, got {}",
        cfg.points_to_win
    );
    if cfg.mask_explore_dq >= 0.0 && cfg.t1_final {
        bail!("lattice-gen: --mask-explore-dq cannot be combined with --t1-final");
    }
    ensure!(
        cfg.spells_wave <= MAX_SPELLS_WAVE,
        "lattice-gen: --spells-wave must be in 0..={MAX_SPELLS_WAVE}, got {}",
        cfg.spells_wave
    );
    ensure!(
        !(cfg.stepwise && cfg.spells_wave >= 1),
        "lattice-gen: --stepwise cannot be combined with --spells-wave >= 1 (violates W4 determinized ground-truth isolation)"
    );
    if !cfg.mp_probs.is_empty() {
        let sum: f64 = cfg.mp_probs.iter().map(|&(_, w)| w).sum();
        ensure!(
            cfg.mp_probs
                .iter()
                .all(|&(ptw, w)| ptw >= 1 && w.is_finite() && w >= 0.0)
                && sum > 0.0,
            "lattice-gen: invalid --mp-probs distribution"
        );
    }
    ensure!(
        cfg.random_map_frac.is_finite() && (0.0..=1.0).contains(&cfg.random_map_frac),
        "lattice-gen: --random-map-frac must be in [0, 1], got {}",
        cfg.random_map_frac
    );
    ensure!(
        cfg.water_frac.is_finite() && (0.0..=1.0).contains(&cfg.water_frac),
        "lattice-gen: --water-frac must be in [0, 1], got {}",
        cfg.water_frac
    );
    ensure!(
        cfg.water_frac == 0.0 || cfg.random_map_frac > 0.0,
        "lattice-gen: --water-frac > 0 requires --random-map-frac > 0"
    );
    ensure!(
        cfg.std_map_frac.is_finite() && (0.0..=1.0).contains(&cfg.std_map_frac),
        "lattice-gen: --std-map-frac must be in [0, 1], got {}",
        cfg.std_map_frac
    );
    ensure!(
        cfg.necro_pick_start_prob.is_finite()
            && (0.0..=1.0).contains(&cfg.necro_pick_start_prob),
        "lattice-gen: --necro-pick-start-prob must be in [0, 1], got {}",
        cfg.necro_pick_start_prob
    );
    ensure!(
        cfg.necro_used_sample_prob.is_finite()
            && (0.0..=1.0).contains(&cfg.necro_used_sample_prob),
        "lattice-gen: --necro-used-sample-prob must be in [0, 1], got {}",
        cfg.necro_used_sample_prob
    );
    ensure!(
        cfg.t1_cs_eb_n0.is_finite() && cfg.t1_cs_eb_n0 >= 0.0,
        "lattice-gen: --t1-cs-eb-n0 must be finite and >= 0, got {}",
        cfg.t1_cs_eb_n0
    );
    if env::var("STEPS_EXACT_DUP").is_ok() {
        let _ = crate::steps::EXACT_DUP.set(Default::default());
    }
    let t1_dir = cfg.out.join("t1");
    let t2_dir = cfg.out.join("t2");
    std::fs::create_dir_all(&t1_dir)?;
    std::fs::create_dir_all(&t2_dir)?;
    if cfg.rooted.mean_too {
        std::fs::create_dir_all(cfg.out.join("t2m"))?;
    }
    if cfg.t1_joint_telemetry {
        create_dir_all(cfg.out.join("t2j"))?;
    }
    if cfg.rooted_keep > 0 {
        std::fs::create_dir_all(cfg.out.join("t2x"))?;
        if cfg.rank_visits > 0 {
            std::fs::create_dir_all(cfg.out.join("t2y"))?;
            if cfg.rank_orders {
                std::fs::create_dir_all(cfg.out.join("t2v"))?;
                std::fs::create_dir_all(cfg.out.join("t2s"))?;
                for i in 0..cfg.rank_lcb_c.len() {
                    std::fs::create_dir_all(cfg.out.join(format!("t2l{i}")))?;
                    std::fs::create_dir_all(cfg.out.join(format!("t2u{i}")))?;
                    std::fs::create_dir_all(cfg.out.join(format!("t2n{i}")))?;
                }
                for i in 0..2 {
                    std::fs::create_dir_all(cfg.out.join(format!("t2p{i}")))?;
                }
            }
            std::fs::create_dir_all(cfg.out.join("t2r"))?;
        }
    }
    if cfg.kth_cdf.is_some() {
        std::fs::create_dir_all(cfg.out.join("t2c"))?;
        std::fs::create_dir_all(cfg.out.join("t2d"))?;
        std::fs::create_dir_all(cfg.out.join("t2e"))?;
    }
    if cfg.t2_backfill > 0 {
        std::fs::create_dir_all(cfg.out.join("t2b"))?;
    }
    if cfg.harvest_min > 0 {
        std::fs::create_dir_all(cfg.out.join("t2h"))?;
    }
    if cfg.kid_floor > 0 {
        std::fs::create_dir_all(cfg.out.join("t2k"))?;
    }
    if cfg.lview {
        std::fs::create_dir_all(cfg.out.join("t1e"))?;
    }
    ensure!(
        !(cfg.t1_final && (cfg.stepwise || cfg.anchor)),
        "--t1-final finishes games only on the plain turn path (not --stepwise or --anchor)"
    );
    ensure!(
        !(cfg.drain_games && (cfg.stepwise || cfg.anchor)),
        "--drain-games finishes games only on the plain turn path (not --stepwise or --anchor)"
    );
    ensure!(
        !(cfg.carryover_enabled() && (cfg.stepwise || cfg.anchor)),
        "--carryover supports only the plain turn path (not --stepwise or --anchor)"
    );
    ensure!(
        !(cfg.drain_games && cfg.carryover_out.is_some()),
        "--drain-games and --carryover-out are mutually exclusive"
    );
    let bid = match cfg.handicap {
        Some(h) => h,
        None => lattice_bid_on_map_cap(eval.as_ref(), DEFAULT_GRAVEYARD_BB, 0, cfg.turn_cap)?,
    };
    let arb_data = cfg.arb_roster || eval_arb_roster(eval.as_ref());
    let lview_v2 = if arb_data {
        true
    } else if cfg.lview {
        match eval_lview_v2_opt(eval.as_ref()) {
            Some(v) => v,
            None => {
                eprintln!(
                    "WARNING: lattice-gen --lview: evaluator did not answer lview_v2 probe \
                     (wrapper swallowed empty submit?); defaulting to V1 — set LATTICE_LVIEW_V2=1 if using a V2 net"
                );
                false
            }
        }
    } else {
        false
    };
    let early_str = if cfg.t1_early_n1 > 0 {
        format!(", early_n1 {} (turns <{})", cfg.t1_early_n1, cfg.t1_early_turns)
    } else {
        String::new()
    };
    eprintln!(
        "lattice-gen: bid {bid}, {} workers x {} games, n1 {}{early_str}, n2 {}{}",
        cfg.workers,
        cfg.games,
        cfg.n1,
        cfg.walk.n2,
        if arb_data {
            " (arb24)"
        } else if lview_v2 {
            " (lview_v2)"
        } else {
            ""
        },
    );
    let c = Arc::new(GenCounters::default());
    // The opening phase. Its workers write no records; their seeds (and
    // writer tags) follow the search workers'.
    let loaded = match &cfg.pool {
        Some(p) => load_pool(p)?,
        None => Vec::new(),
    };
    let n_open = if cfg.from_start {
        0
    } else if cfg.refill_to > 0 {
        cfg.refill_to.saturating_sub(loaded.len())
    } else if cfg.pool.is_some() {
        0
    } else {
        cfg.openings
    };
    if cfg.pool.is_some() {
        eprintln!("  opening pool: {} loaded", loaded.len());
    }
    let pool = Mutex::new(Vec::new());
    if n_open > 0 {
        let t = Instant::now();
        let ow = cfg.open_workers.max(1);
        let res: Vec<Result<Vec<StepState>>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..ow)
                .map(|w| {
                    let (c, eval) = (c.clone(), eval.clone());
                    let (t1_dir, t2_dir) = (t1_dir.clone(), t2_dir.clone());
                    let n = n_open / ow + usize::from(w < n_open % ow);
                    sc.spawn(move || {
                        let _tls_cleanup = WorkerTlsCleanupGuard;
                        let mut wk = make_worker(
                            cfg,
                            bid,
                            lview_v2,
                            cfg.workers + w,
                            &t1_dir,
                            &t2_dir,
                            &c,
                        );
                        wk.open_phase(eval.as_ref(), n)
                    })
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().expect("opening worker"))
                .collect()
        });
        reclaim_phase_handoff_memory();
        let mut p = pool.lock().unwrap();
        for r in res {
            p.extend(r?);
        }
        eprintln!(
            "  openings: {} in {:.1}s ({} turns, {} dropped uneven, {} rounds, {} expansions) on {ow} threads",
            p.len(),
            t.elapsed().as_secs_f64(),
            c.opening_turns.load(Relaxed),
            c.open_rejects.load(Relaxed),
            c.rounds.load(Relaxed),
            c.expansions.load(Relaxed),
        );
        for x in [
            &c.rounds,
            &c.expansions,
            &c.kids,
            &c.values,
            &c.eval_ns,
            &c.cpu_ns,
        ] {
            x.store(0, Relaxed);
        }
    }
    // Searches pop from the end, so the vector is newest first: fresh
    // openings, then the loaded ones reversed (the oldest pops first).
    {
        let mut p = pool.lock().unwrap();
        p.extend(loaded.into_iter().rev());
    }
    let save = |p: &[StepState]| -> Result<()> {
        if let Some(path) = &cfg.pool {
            let v: Vec<StepState> = p.iter().rev().cloned().collect();
            save_pool(path, &v)?;
            eprintln!("  opening pool: {} saved", v.len());
        }
        Ok(())
    };
    if cfg.refill_to > 0 {
        return save(&pool.lock().unwrap());
    }
    let co_meta = CarryoverMeta {
        lview: cfg.lview,
        lview_v2,
        t1_final: cfg.t1_final,
        arb_roster: arb_data,
        spells_v2: arb_data && cfg.spells_wave >= 1,
    };
    let co_load = match &cfg.carryover_in {
        Some(p) => load_carryover(p, co_meta)?,
        None => CarryoverLoad {
            games: Vec::new(),
            file_meta: None,
            dropped_pending_records: 0,
        },
    };
    if co_load.dropped_pending_records > 0 {
        c.carryover_dropped_records
            .fetch_add(co_load.dropped_pending_records, Relaxed);
    }
    if let (Some(p), Some(fm)) = (&cfg.carryover_in, co_load.file_meta) {
        if fm != co_meta {
            eprintln!(
                "  WARNING: carryover mode changed ({fm:?} -> {co_meta:?}) in {}; resumed {} game positions, dropped {} incompatible pending records",
                p.display(),
                co_load.games.len(),
                co_load.dropped_pending_records,
            );
        }
    }
    let loaded_co = co_load.games;
    if !loaded_co.is_empty() {
        let mut used_salts: HashSet<u64> = loaded_co.iter().map(|g| g.salt).collect();
        let mut p = pool.lock().unwrap();
        for s in p.iter_mut() {
            while !used_salts.insert(s.salt) {
                s.salt = s.salt.wrapping_add(0x9E37_79B9_7F4A_7C15);
            }
        }
    }
    if let Some(p) = &cfg.carryover_in {
        let rec_n: usize = loaded_co.iter().map(CarriedGame::pending_records).sum();
        eprintln!(
            "  carryover in: {} games ({} pending records) from {}",
            loaded_co.len(),
            rec_n,
            p.display()
        );
    }
    // Reverse so workers pop the oldest carried-over games first.
    let carryover_in: Option<Mutex<Vec<CarriedGame>>> = cfg
        .carryover_in
        .as_ref()
        .map(|_| Mutex::new(loaded_co.into_iter().rev().collect()));
    let carryover_in_ref = carryover_in.as_ref();
    let carryover_out: Option<Mutex<Vec<CarriedGame>>> =
        cfg.carryover_out.as_ref().map(|_| Mutex::new(Vec::new()));
    let carryover_out_ref = carryover_out.as_ref();
    let pool = &pool;
    let rooted_q: Mutex<Vec<RootedGroup>> = Mutex::new(Vec::new());
    let rooted_q = &rooted_q;
    let stop = Arc::new(AtomicBool::new(false));
    let t0 = Instant::now();
    // Deep policy games beside the value games (GenConfig::deep_workers): their own config, counters and out/deep/.
    let dcfg: Option<GenConfig> = (cfg.deep_workers > 0).then(|| {
        let mut d = cfg.clone();
        d.out = cfg.out.join("deep");
        d.workers = cfg.deep_workers;
        d.games = cfg.deep_games.max(1);
        d.n1 = cfg.deep_n1;
        d.t1.backup_p = cfg.deep_backup_p;
        d.keep_tree = true;
        d.t2_backfill = cfg.deep_t2_backfill;
        d.deep_workers = 0;
        d.deep_game = true;
        d.pcr_prob = 1.0;
        d.pcr_n1 = 0;
        d.pcr_fast_value = false;
        d.decided_n1 = 0;
        d.decided_min_turn = 0;
        d.decided_min_child_visits = 0;
        d.decided_skip_quota = false;
        d.t1_early_n1 = 0;
        d.drain_games = false;
        d.carryover_in = None;
        d.carryover_out = None;
        d.var_out = None;
        d
    });
    let dc = Arc::new(GenCounters::default());
    let (dt1_dir, dt2_dir) = (cfg.out.join("deep/t1"), cfg.out.join("deep/t2"));
    if dcfg.is_some() && cfg.deep_t2_backfill > 0 {
        std::fs::create_dir_all(cfg.out.join("deep/t2b"))?;
    }
    if dcfg.is_some() {
        // the same record directories as the value games'
        for e in std::fs::read_dir(&cfg.out)? {
            let e = e?;
            if e.file_type()?.is_dir() && e.file_name() != "deep" {
                std::fs::create_dir_all(cfg.out.join("deep").join(e.file_name()))?;
            }
        }
    }
    let dcfg = dcfg.as_ref();
    let abort = AtomicBool::new(false);
    let abort_ref = &abort;
    let var_buf: Option<Mutex<Vec<VarRec>>> = cfg.var_out.as_ref().map(|_| Mutex::new(Vec::new()));
    let var_buf_ref = var_buf.as_ref();
    let mut drain_started: Option<(Instant, u64)> = None;
    let res: Vec<Result<()>> = std::thread::scope(|sc| {
        let mut deep_hs = Vec::new();
        if let Some(d) = dcfg {
            for w in 0..d.workers {
                let (dc, stop, eval) = (dc.clone(), stop.clone(), eval.clone());
                let (t1_dir, t2_dir) = (dt1_dir.clone(), dt2_dir.clone());
                deep_hs.push(sc.spawn(move || {
                    let _tls_cleanup = WorkerTlsCleanupGuard;
                    let mut guard = WorkerAbortGuard {
                        abort: abort_ref,
                        stop: &stop,
                        armed: true,
                    };
                    let mut wk = make_worker_with(d, bid, lview_v2, arb_data, 2000 + w, &t1_dir, &t2_dir, &dc);
                    wk.pool = Some(pool);
                    wk.rooted_q = Some(rooted_q);
                    wk.abort = Some(abort_ref);
                    wk.stop = Some(stop.clone());
                    let r = wk.run(eval.as_ref(), &stop);
                    if r.is_ok() {
                        guard.armed = false;
                    }
                    // (2026-11-16) this worker's tallies before it reports finished (the final stats line)
                    flush_tally();
                    r
                }));
            }
        }
        let hs: Vec<_> = (0..cfg.workers)
            .map(|w| {
                let (c, stop, eval) = (c.clone(), stop.clone(), eval.clone());
                let (t1_dir, t2_dir) = (t1_dir.clone(), t2_dir.clone());
                sc.spawn(move || {
                    let _tls_cleanup = WorkerTlsCleanupGuard;
                    let mut guard = WorkerAbortGuard {
                        abort: abort_ref,
                        stop: &stop,
                        armed: true,
                    };
                    let mut wk = make_worker_with(cfg, bid, lview_v2, arb_data, w, &t1_dir, &t2_dir, &c);
                    wk.pool = Some(pool);
                    wk.rooted_q = Some(rooted_q);
                    wk.abort = Some(abort_ref);
                    wk.stop = Some(stop.clone());
                    wk.var_buf = var_buf_ref;
                    wk.carryover_in = carryover_in_ref;
                    wk.carryover_out = carryover_out_ref;
                    let r = wk.run(eval.as_ref(), &stop);
                    if r.is_ok() {
                        guard.armed = false;
                    }
                    // (2026-11-16) this worker's tallies before it reports finished (the final stats line)
                    flush_tally();
                    r
                })
            })
            .collect();
        let mut last = (Instant::now(), 0u64, 0u64, 0u64);
        let mut last_sat_stats = Instant::now();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(500));
            let el = t0.elapsed().as_secs_f64();
            let t2r = c.t2_records.load(Relaxed);
            if (cfg.secs > 0.0 && el >= cfg.secs)
                || (cfg.target_t2 > 0 && t2r >= cfg.target_t2)
                || (cfg.target_t1 > 0 && t1_quota_progress(cfg, &c) >= cfg.target_t1)
            {
                if !stop.swap(true, Relaxed) && cfg.drain_games {
                    drain_started = Some((Instant::now(), c.t1_records.load(Relaxed)));
                }
            }
            let done = hs.iter().all(|h| h.is_finished()) && deep_hs.iter().all(|h| h.is_finished());
            if last.0.elapsed().as_secs_f64() >= 10.0 || stop.load(Relaxed) && done {
                trim_glibc_heap();
                let dt = last.0.elapsed().as_secs_f64();
                let ex = c.expansions.load(Relaxed);
                let va = c.values.load(Relaxed);
                let kids = c.kids.load(Relaxed);
                // (2026-11-17) with the deep games' workers: the thread-time shares below divide global timers (all
                // workers') by this, and a deep-only run (--workers 0) printed them over ~0 (10^15 %)
                let ev = (c.eval_ns.load(Relaxed) + dc.eval_ns.load(Relaxed)) as f64;
                let cpu = (c.cpu_ns.load(Relaxed) + dc.cpu_ns.load(Relaxed)) as f64;
                eprintln!(
                    "  {el:.0}s: games {} ({} pooled) turns {} (+{} opening, {} steps ({} off top), {} anchors), t1 {} ({} interior, {} views, {} t1-harvested, {} t2 back-filled, {} harvested ({} exhausted, {} implicit, {} kid targets, {:.0}s), kept trees {} ({:.0} visits each), {} kid records, {} floor visits, {} kids stuck) t2 {} ({:.0}/s), expansions {:.0}/s ({:.1} kids), values {:.0}/s, eval share {:.0}%, rounds {}, widening descents {} ({:.1}% repeats)",
                    c.games.load(Relaxed),
                    c.pooled.load(Relaxed),
                    c.turns.load(Relaxed),
                    c.opening_turns.load(Relaxed),
                    c.steps.load(Relaxed),
                    c.steps_off_top.load(Relaxed),
                    c.anchors.load(Relaxed),
                    c.t1_records.load(Relaxed),
                    c.t1_interior_records.load(Relaxed),
                    c.view_records.load(Relaxed),
                    c.t1_harvested.load(Relaxed),
                    c.t2_backfilled.load(Relaxed),
                    c.harvested.load(Relaxed),
                    c.harvested_exhausted.load(Relaxed),
                    c.harvested_implicit.load(Relaxed),
                    c.implicit_kids.load(Relaxed),
                    c.implicit_ns.load(Relaxed) as f64 * 1e-9,
                    c.kept_turns.load(Relaxed),
                    c.kept_visits.load(Relaxed) as f64 / c.kept_turns.load(Relaxed).max(1) as f64,
                    c.kid_records.load(Relaxed),
                    c.floor_visits.load(Relaxed),
                    c.floor_stuck.load(Relaxed),
                    t2r,
                    (t2r - last.3) as f64 / dt,
                    (ex - last.1) as f64 / dt,
                    kids as f64 / ex.max(1) as f64,
                    (va - last.2) as f64 / dt,
                    100.0 * ev / (ev + cpu).max(1.0),
                    c.rounds.load(Relaxed),
                    crate::tier1::T2_COUNTS[0].load(Relaxed),
                    100.0 * crate::tier1::T2_COUNTS[1].load(Relaxed) as f64
                        / crate::tier1::T2_COUNTS[0].load(Relaxed).max(1) as f64,
                );
                let eb_rej = c.even_bid_rejects.load(Relaxed);
                let eb_fb = c.even_bid_fallbacks.load(Relaxed);
                if eb_rej > 0 || eb_fb > 0 {
                    eprintln!(
                        "  even-bid screen: rejects={eb_rej} fallbacks={eb_fb} games={}",
                        c.games.load(Relaxed)
                    );
                }
                let pcr_fast = c.pcr_fast_turns.load(Relaxed);
                if pcr_fast > 0 {
                    let pcr_fv = c.pcr_fast_value_records.load(Relaxed);
                    if pcr_fv > 0 {
                        eprintln!(
                            "  pcr: fast_turns={pcr_fast} full_turns={} fast_val_records={pcr_fv}",
                            c.turns.load(Relaxed)
                        );
                    } else {
                        eprintln!(
                            "  pcr: fast_turns={pcr_fast} full_turns={}",
                            c.turns.load(Relaxed)
                        );
                    }
                }
                let pr: Vec<f64> = crate::lattice::PROF
                    .iter()
                    .map(|x| x.load(Relaxed) as f64)
                    .collect();
                let tot = (ev + cpu).max(1.0);
                eprintln!(
                    "    thread time: prepare {:.0}% stats {:.0}% child {:.0}% bridge-views {:.0}%; {:.0} nodes per scan; live lattices {} nodes {} kids {} witness exceptions {}",
                    100.0 * pr[0] / tot,
                    100.0 * pr[1] / tot,
                    100.0 * pr[2] / tot,
                    100.0 * pr[3] / tot,
                    pr[4] / (crate::lattice::SCANS.load(Relaxed).max(1) as f64),
                    crate::lattice::LIVE[0].load(Relaxed),
                    crate::lattice::LIVE[1].load(Relaxed),
                    crate::lattice::LIVE[2].load(Relaxed),
                    crate::lattice::LIVE[3].load(Relaxed),
                );
                if latgen_mem_on() {
                    let m: Vec<String> = crate::lattice::MEM
                        .iter()
                        .zip(crate::lattice::MEM_NAMES)
                        .enumerate()
                        .map(|(i, (x, n))| {
                            if i == 21 || i == 23 {
                                format!("{n} {:.2}M", x.load(Relaxed) as f64 / 1e6)
                            } else {
                                format!("{n} {:.2}", x.load(Relaxed) as f64 / 1e9)
                            }
                        })
                        .collect();
                    // the first 12 categories are disjoint (the rest re-slice them)
                    let tot: f64 = crate::lattice::MEM
                        .iter()
                        .take(12)
                        .map(|x| x.load(Relaxed) as f64)
                        .sum();
                    eprintln!(
                        "    memory (GB): {} = {:.2} accounted",
                        m.join(", "),
                        tot / 1e9
                    );
                    let ev = |i: usize| crate::lattice::ST_EVICT[i].load(Relaxed);
                    eprintln!(
                        "    state eviction: evicted {} rebuilt {} witnesses kept {} rebuild {:.2} s",
                        ev(0),
                        ev(1),
                        ev(4),
                        ev(3) as f64 / 1e9
                    );
                    let pb = |i: usize| crate::lattice::PREP_BY[i].load(Relaxed) as f64;
                    let tot = (0..4).map(pb).sum::<f64>().max(1.0);
                    eprintln!(
                        "    prepare by fate (dropped lattices): never visited {:.1} s ({:.0}%, {:.0} nodes) | visited unexpanded {:.1} s ({:.0}%) | expanded {:.1} s ({:.0}%, {:.0} nodes) | dead {:.1} s ({:.0}%)",
                        pb(0) / 1e9, 100.0 * pb(0) / tot, pb(4),
                        pb(1) / 1e9, 100.0 * pb(1) / tot,
                        pb(2) / 1e9, 100.0 * pb(2) / tot, pb(6),
                        pb(3) / 1e9, 100.0 * pb(3) / tot
                    );
                }
                {
                    use crate::lattice::{WIT_CLASS, WIT_INHERIT, WIT_RESOLVE};
                    use crate::steps::cand_log::NAMES;
                    let cls: Vec<(u64, u64)> = WIT_CLASS
                        .iter()
                        .map(|x| (x[0].load(Relaxed), x[1].load(Relaxed)))
                        .collect();
                    let ns_all: u64 = cls.iter().map(|x| x.1).sum();
                    let n_all: u64 = cls.iter().map(|x| x.0).sum();
                    let mut line = String::new();
                    for (name, (n, ns)) in NAMES.iter().zip(&cls) {
                        if *n > 0 {
                            line += &format!(
                                " {name} {:.0}%/{:.0}%t",
                                100.0 * *n as f64 / n_all.max(1) as f64,
                                100.0 * *ns as f64 / ns_all.max(1) as f64
                            );
                        }
                    }
                    let r: Vec<u64> = WIT_RESOLVE.iter().map(|x| x.load(Relaxed)).collect();
                    let ih: Vec<u64> = WIT_INHERIT.iter().map(|x| x.load(Relaxed)).collect();
                    let dc: Vec<u64> = DEATH_CAUSE.iter().map(|x| x.load(Relaxed)).collect();
                    eprintln!(
                        "    witnesses: {:.0}% of thread time in option checks, {:.0}% in resolutions ({} found, {} dead, {} from the pool; {} nodes refuted by nogoods); deaths: taken={} exact_fm={} lazy_pcb={} undec={} inh_no_ng={} joint={}; candidates (share of count / of check time):{line}; not live at the parent: {:.0}% of candidates, {:.0}% of check time, {} of them offered here",
                        100.0 * ns_all as f64 / tot,
                        100.0 * r[2] as f64 / tot,
                        r[0],
                        r[1],
                        r[4],
                        r[3],
                        dc[0],
                        dc[1],
                        dc[2],
                        dc[3],
                        dc[4],
                        dc[5],
                        100.0 * ih[0] as f64 / n_all.max(1) as f64,
                        100.0 * ih[1] as f64 / ns_all.max(1) as f64,
                        ih[2]
                    );
                    let (dp_w, dp_r, dp_e) = direct_spell_dp_stats();
                    if dp_w + dp_r + dp_e > 0 {
                        let dp_tot = (dp_w + dp_r + dp_e).max(1) as f64;
                        eprintln!(
                            "    direct_spell_dp: {} witness, {} refuted, {} escalate ({:.1}% direct, {:.1}% escalate)",
                            dp_w,
                            dp_r,
                            dp_e,
                            100.0 * (dp_w + dp_r) as f64 / dp_tot,
                            100.0 * dp_e as f64 / dp_tot
                        );
                    }
                    let ur = undec_reason_snapshot();
                    if ur.iter().sum::<u64>() > 0 {
                        eprintln!(
                            "    undec_reason: disp={} terrain_relaxed={} midturn={} necro_open={} sat_unknown={} other={}",
                            ur[0], ur[1], ur[2], ur[3], ur[4], ur[5]
                        );
                    }
                    let dz = disp_zone_decline_stats();
                    if dz.iter().sum::<u64>() > 0 {
                        eprintln!(
                            "    disp_zone: midturn_other={} w5_unsafe={} b3_gate={} relaxed_sat={} refuted={} static_bypass={}",
                            dz[0], dz[1], dz[2], dz[3], dz[4], dz[5]
                        );
                    }
                    if last_sat_stats.elapsed().as_secs_f64() >= 60.0 || (stop.load(Relaxed) && done)
                    {
                        maybe_log_sat_cache_stats();
                        last_sat_stats = Instant::now();
                    }
                }
                let rp: Vec<f64> = crate::lattice_ort::RUN_PROF
                    .iter()
                    .map(|x| x.load(Relaxed) as f64)
                    .collect();
                if rp[1] > 0.0 {
                    eprintln!(
                        "    lattice runner (of wall): merge {:.0}% run {:.0}% (tier 1 {:.0}%, tier-2 inputs {:.0}%, tier-2 session {:.0}%) split {:.0}%; {:.0} calls/s, {:.0} rows/call, {:.2} ms/call",
                        100.0 * rp[0] / (el * 1e9),
                        100.0 * rp[1] / (el * 1e9),
                        100.0 * rp[3] / (el * 1e9),
                        100.0 * rp[6] / (el * 1e9),
                        100.0 * rp[7] / (el * 1e9),
                        100.0 * rp[2] / (el * 1e9),
                        rp[4] / el,
                        rp[5] / rp[4].max(1.0),
                        1e-6 * rp[1] / rp[4].max(1.0)
                    );
                }
                if stop.load(Relaxed) && done {
                    eprintln!(
                        "    runner calls: {}{}",
                        crate::lattice_ort::call_hist_report(&[]),
                        crate::lattice_ort::cg_report()
                    );
                }
                if dcfg.is_some() {
                    let kt = dc.kept_turns.load(Relaxed);
                    eprintln!(
                        "  deep policy games: games {} turns {} ({:.2}/s), kept trees {} ({:.0} visits each), energy groups {}",
                        dc.games.load(Relaxed),
                        dc.turns.load(Relaxed),
                        dc.turns.load(Relaxed) as f64 / el.max(1.0),
                        kt,
                        dc.kept_visits.load(Relaxed) as f64 / kt.max(1) as f64,
                        dc.energy_groups.load(Relaxed)
                    );
                }
                last = (Instant::now(), ex, va, t2r);
            }
            if done {
                break;
            }
        }
        hs.into_iter()
            .chain(deep_hs)
            .map(|h| join_worker("worker panicked", h))
            .collect()
    });
    reclaim_phase_handoff_memory();
    for r in res {
        r?;
    }
    let unpopped_co: Vec<CarriedGame> = carryover_in
        .map(|m| m.into_inner().unwrap().into_iter().rev().collect())
        .unwrap_or_default();
    let final_co: Option<Vec<CarriedGame>> = carryover_out.map(|m| {
        let mut paused = m.into_inner().unwrap();
        let mut combined = Vec::with_capacity(unpopped_co.len() + paused.len());
        let mut extra_recs = 0u64;
        for g in unpopped_co.iter().cloned() {
            extra_recs += g.pending_records() as u64;
            combined.push(g);
        }
        if !unpopped_co.is_empty() {
            c.carryover_out_games
                .fetch_add(unpopped_co.len() as u64, Relaxed);
            c.carryover_out_records.fetch_add(extra_recs, Relaxed);
        }
        combined.append(&mut paused);
        combined
    });
    if final_co.is_none() && !unpopped_co.is_empty() {
        let lost_recs: usize = unpopped_co.iter().map(CarriedGame::pending_records).sum();
        eprintln!(
            "  WARNING: carryover-in had {} unpopped games ({} pending records) left with no --carryover-out",
            unpopped_co.len(),
            lost_recs
        );
    }
    if cfg.carryover_enabled() {
        let dropped = c.carryover_dropped_records.load(Relaxed);
        if dropped > 0 {
            eprintln!(
                "  carryover: in {} games ({} pending records, {} dropped on mode change), out {} games ({} pending records)",
                c.carryover_in_games.load(Relaxed),
                c.carryover_in_records.load(Relaxed),
                dropped,
                c.carryover_out_games.load(Relaxed),
                c.carryover_out_records.load(Relaxed),
            );
        } else {
            eprintln!(
                "  carryover: in {} games ({} pending records), out {} games ({} pending records)",
                c.carryover_in_games.load(Relaxed),
                c.carryover_in_records.load(Relaxed),
                c.carryover_out_games.load(Relaxed),
                c.carryover_out_records.load(Relaxed),
            );
        }
    }
    if let (Some(path), Some(buf)) = (&cfg.var_out, var_buf) {
        let recs = buf.into_inner().unwrap();
        save_mvar(path, &recs)?;
        eprintln!(
            "  variations (--var-out): {} saved (chosen {}, t1 {}, t2 {}) -> {}",
            recs.len(),
            c.var_chosen.load(Relaxed),
            c.var_t1.load(Relaxed),
            c.var_t2.load(Relaxed),
            path.display(),
        );
    }
    if let Some((t_drain, t1_at_stop)) = drain_started {
        let t1_final_n = c.t1_records.load(Relaxed);
        eprintln!(
            "  drain (--drain-games): {:.1}s, +{} t1 records during drain ({} -> {}), {} unfinished",
            t_drain.elapsed().as_secs_f64(),
            t1_final_n.saturating_sub(t1_at_stop),
            t1_at_stop,
            t1_final_n,
            c.t1_outcomes_unlabeled.load(Relaxed),
        );
    }
    let left = mem::take(&mut *pool.lock().unwrap());
    save(&left)?;
    eprintln!(
        "  self-play totals: {} expansions, {} values, {} turns, {} games",
        c.expansions.load(Relaxed),
        c.values.load(Relaxed),
        c.turns.load(Relaxed),
        c.games.load(Relaxed)
    );
    if cfg.free_root_widen {
        eprintln!("  root widenings not counted as visits (--free-root-widen): {}", c.free_widens.load(Relaxed));
    }
    if cfg.decided_n1 > 0 {
        let min_turn_str = if cfg.decided_min_turn > 0 {
            format!(" min-turn {}", cfg.decided_min_turn)
        } else {
            String::new()
        };
        let rooted_str = if cfg.decided_rooted_prob >= 0.0 {
            format!(" rooted-prob {:.2}", cfg.decided_rooted_prob.clamp(0.0, 1.0))
        } else if cfg.decided_skip_rooted {
            " skip-rooted".to_string()
        } else {
            String::new()
        };
        eprintln!(
            "  decided-turn early stops (--decided-n1 {} margin {:.3} spread {:.3}{min_turn_str}{rooted_str}{}): {} / {} turns",
            cfg.decided_n1,
            cfg.decided_margin,
            cfg.decided_spread,
            if cfg.decided_skip_quota {
                " skip-quota"
            } else {
                ""
            },
            c.decided_stops.load(Relaxed),
            c.turns.load(Relaxed),
        );
    }
    let explore_tail_picks = c.explore_tail_picks.load(Relaxed);
    let explore_outcome_masks = c.explore_outcome_masks.load(Relaxed);
    if explore_tail_picks > 0 || explore_outcome_masks > 0 {
        eprintln!(
            "  principled explore: {explore_tail_picks} tail picks, {explore_outcome_masks} outcome-mask flushes"
        );
    }
    if std::env::var("STEPS_INC_VERIFY").is_ok_and(|v| v == "1") {
        eprintln!(
            "  STEPS_INC_VERIFY: incremental accepts realized {}, not realized {}",
            crate::legal::INC_VERIFY[0].load(Relaxed),
            crate::legal::INC_VERIFY[1].load(Relaxed)
        );
    }
    if cfg.t1_final {
        eprintln!(
            "  final-result targets (--t1-final): {} records from {} finished games, {} cut off",
            c.final_records.load(Relaxed),
            c.final_games.load(Relaxed),
            c.final_dropped.load(Relaxed)
        );
    }
    if cfg.t1_cs_ply2_eb {
        eprintln!(
            "  t1-cs-ply2-eb (--t1-cs-ply2-eb, eb_n0={:.2}): {} live CardSettlement T2 records written to t2/",
            cfg.t1_cs_eb_n0,
            c.t1_cs_t2_records.load(Relaxed)
        );
    }
    if cfg.t1_joint_telemetry {
        if let Ok(telem) = c.t1_joint_telem.lock() {
            eprintln!(
                "  t1-joint-telemetry (--t1-joint-telemetry, turns={}, t2j_written={}, eb_n0={:.2}):",
                telem.turns_checked, telem.t2j_written, cfg.t1_cs_eb_n0
            );
            eprintln!(
                "{}",
                telem
                    .ed_done
                    .summary_line("EndDurations   done_n>=2", telem.turns_checked)
            );
            eprintln!(
                "{}",
                telem
                    .ed_ply2
                    .summary_line("EndDurations   ply2_n>=2", telem.turns_checked)
            );
            eprintln!(
                "{}",
                telem
                    .cs_done
                    .summary_line("CardSettlement done_n>=2", telem.turns_checked)
            );
            eprintln!(
                "{}",
                telem
                    .cs_ply2
                    .summary_line("CardSettlement ply2_n>=2", telem.turns_checked)
            );
        }
    }
    if cfg.t1.spell_tail_bypass_cap > 0 || cfg.t1.amut {
        let ed_cores = c.amut_top2_ed_cores.load(Relaxed);
        let ed_act = c.amut_top2_ed_sibs_active.load(Relaxed);
        let ed_vis = c.amut_top2_ed_sibs_visited.load(Relaxed);
        let stbc_byp = c.stbc_bypasses.load(Relaxed);
        let denom = ed_cores.max(1) as f64;
        if cfg.t1.amut {
            let stage_str = AMUT_STAGE_NAMES
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let att = AMUT_STATS[i][0].load(Relaxed);
                    let ok = AMUT_STATS[i][1].load(Relaxed);
                    let ret = AMUT_STATS[i][2].load(Relaxed);
                    format!("{name}={ok}/{att}(r={ret})")
                })
                .collect::<Vec<_>>()
                .join(" ");
            eprintln!(
                "  amut (stbc={}): {stage_str} | top2_ed_cores={ed_cores} ed_sibs_active/core={:.2} ed_sibs_visited(n>=2)/core={:.2} stbc_bypasses={stbc_byp}",
                cfg.t1.spell_tail_bypass_cap,
                ed_act as f64 / denom,
                ed_vis as f64 / denom,
            );
        } else {
            eprintln!(
                "  stbc={}: stbc_bypasses={stbc_byp} | top2_ed_cores={ed_cores} ed_sibs_active/core={:.2} ed_sibs_visited(n>=2)/core={:.2}",
                cfg.t1.spell_tail_bypass_cap,
                ed_act as f64 / denom,
                ed_vis as f64 / denom,
            );
        }
    }
    eprintln!(
        "  fast-realizer memo: {} hits, {} misses",
        crate::steps::KR_MEMO[0].load(Relaxed),
        crate::steps::KR_MEMO[1].load(Relaxed)
    );
    eprintln!(
        "  cross-world shared opp turns (1A+): published {}, injected {}, rejected {}",
        XWORLD_SHARED_STATS[0].load(Relaxed),
        XWORLD_SHARED_STATS[1].load(Relaxed),
        XWORLD_SHARED_STATS[2].load(Relaxed)
    );
    eprintln!(
        "  expansions requested by descents: {}, by descents that ended at a new turn: {}; opening walk {}, played-turn pick {}",
        crate::lattice::BRANCH_STATS[10].load(Relaxed),
        crate::lattice::BRANCH_STATS[11].load(Relaxed),
        crate::lattice::BRANCH_STATS[12].load(Relaxed),
        crate::lattice::BRANCH_STATS[13].load(Relaxed)
    );
    eprintln!(
        "  pruned before expansion: {} dead kids, {} nodes left with none",
        crate::lattice::PRUNE_DEAD[0].load(Relaxed),
        crate::lattice::PRUNE_DEAD[1].load(Relaxed)
    );
    eprintln!(
        "  kill sites (root unexp/exp, cascade unexp/exp): other {:?} transposed-dead {:?} no-kid {:?} quick-0 {:?} take {:?}",
        &crate::lattice::KILL_SITE[0..4].iter().map(|a| a.load(Relaxed)).collect::<Vec<_>>(),
        &crate::lattice::KILL_SITE[4..8].iter().map(|a| a.load(Relaxed)).collect::<Vec<_>>(),
        &crate::lattice::KILL_SITE[8..12].iter().map(|a| a.load(Relaxed)).collect::<Vec<_>>(),
        &crate::lattice::KILL_SITE[12..16].iter().map(|a| a.load(Relaxed)).collect::<Vec<_>>(),
        &crate::lattice::KILL_SITE[16..20].iter().map(|a| a.load(Relaxed)).collect::<Vec<_>>()
    );
    eprintln!(
        "  kills: {:?} (infeasible unexpanded/expanded, taken unexpanded/expanded, sinks infeasible/taken)",
        crate::lattice::KILLS.iter().map(|a| a.load(Relaxed)).collect::<Vec<_>>()
    );
    eprintln!(
        "  dead-end backtracks: {:?} (total, dead node created by the descent, expanded by it, whole descent dead)",
        crate::lattice::BACKTRACK.iter().map(|a| a.load(Relaxed)).collect::<Vec<_>>()
    );
    eprintln!(
        "  new-turn descents: {} | mean path {:.2}, first created node at depth {:.2}, created {:.2}, expanded {:.2} | first-new quarter of path [0-1/4, 1/4-1/2, 1/2-3/4, 3/4-1, none]: {:?}",
        { let b = &crate::lattice::BRANCH_STATS; b[0].load(Relaxed) },
        { let b = &crate::lattice::BRANCH_STATS; b[1].load(Relaxed) as f64 / b[0].load(Relaxed).max(1) as f64 },
        { let b = &crate::lattice::BRANCH_STATS; b[2].load(Relaxed) as f64 / b[0].load(Relaxed).max(1) as f64 },
        { let b = &crate::lattice::BRANCH_STATS; b[3].load(Relaxed) as f64 / b[0].load(Relaxed).max(1) as f64 },
        { let b = &crate::lattice::BRANCH_STATS; b[4].load(Relaxed) as f64 / b[0].load(Relaxed).max(1) as f64 },
        crate::lattice::BRANCH_STATS[5..10].iter().map(|a| a.load(Relaxed)).collect::<Vec<_>>()
    );
    eprintln!(
        "  expansions by lattice age (turns already taken: 0 / 1-3 / 4-15 / 16-63 / 64+): {:?}",
        crate::lattice::EXP_BY_AGE
            .iter()
            .map(|a| a.load(Relaxed))
            .collect::<Vec<_>>()
    );
    eprintln!(
        "  flip arms (LATTICE_FLIP_SECS): new t1 turns arm0 {} arm1 {} (arm1/arm0 {:.4}) in {:.0} / {:.0} s; per-second ratio {:.4}",
        crate::lattice::FLIP_TURNS[0].load(Relaxed),
        crate::lattice::FLIP_TURNS[1].load(Relaxed),
        crate::lattice::FLIP_TURNS[1].load(Relaxed) as f64
            / crate::lattice::FLIP_TURNS[0].load(Relaxed).max(1) as f64,
        crate::lattice::flip_arm_secs()[0],
        crate::lattice::flip_arm_secs()[1],
        (crate::lattice::FLIP_TURNS[1].load(Relaxed) as f64 / crate::lattice::flip_arm_secs()[1].max(1e-9))
            / (crate::lattice::FLIP_TURNS[0].load(Relaxed).max(1) as f64 / crate::lattice::flip_arm_secs()[0].max(1e-9))
    );
    eprintln!(
        "  exact search nodes (atomic dfs): found {} impossible {} out-of-budget {}",
        crate::steps::EXACT_OUTCOME[0][1].load(Relaxed),
        crate::steps::EXACT_OUTCOME[1][1].load(Relaxed),
        crate::steps::EXACT_OUTCOME[2][1].load(Relaxed)
    );
    {
        let w = &crate::lattice::WALK_STATS;
        let e = &crate::t2route::WALK_EVAL_STATS;
        let walks = w[0].load(Relaxed);
        eprintln!(
            "  NNUE walks (LATTICE_NNUE_WALK): {} walks, {} fell back to the net, {:.1} steps per walk, {:.1} thread-s \
             ({:.1} us each); NNUE {} steps / {} children / {} refreshes, {:.1} thread-s",
            walks,
            w[2].load(Relaxed),
            w[1].load(Relaxed) as f64 / (walks - w[2].load(Relaxed)).max(1) as f64,
            w[3].load(Relaxed) as f64 * 1e-9,
            w[3].load(Relaxed) as f64 * 1e-3 / walks.max(1) as f64,
            e[0].load(Relaxed),
            e[1].load(Relaxed),
            e[3].load(Relaxed),
            e[2].load(Relaxed) as f64 * 1e-9
        );
    }
    {
        let t = &crate::lattice_ort::T1_SRC;
        eprintln!(
            "  tier-1 rows by source: {} values, {} trunk rows (for {} trunk-less expansion requests), over {} submits",
            t[0].load(Relaxed),
            t[1].load(Relaxed),
            t[2].load(Relaxed),
            t[3].load(Relaxed)
        );
    }
    eprintln!(
        "  tier-1 batching (LATTICE_T1_MIN): {} rounds held sink values back, {} sent held ones",
        T1_BATCH[0].load(Relaxed),
        T1_BATCH[1].load(Relaxed)
    );
    eprintln!(
        "  tier-1 NNUE hybrid (LATTICE_T1_NNUE): {} sink values from the CPU leaf net",
        crate::tier1::T1_NNUE_STATS.load(Relaxed)
    );
    if let Some(d) = crate::lattice::t1_dump() {
        use std::io::Write;
        let _ = d.lock().unwrap().flush();
    }
    {
        let m = *crate::lattice::T1_CMP.lock().unwrap();
        let n = m[0].max(1.0);
        let cov = m[5] / n - (m[1] / n) * (m[2] / n);
        let vx = m[3] / n - (m[1] / n).powi(2);
        let vy = m[4] / n - (m[2] / n).powi(2);
        eprintln!(
            "  tier-1 vs NNUE sink values (T1_CMP): {} sinks, r {:.4}, MAE {:.4} (same side) / {:.4} (flipped); \
             tier-1 lattices built below roots {}",
            m[0],
            cov / (vx * vy).sqrt().max(1e-12),
            m[6] / n,
            m[7] / n,
            crate::lattice::T1_LATTICES.load(Relaxed)
        );
    }
    eprintln!(
        "  spawn-prior inheritance (LATTICE_SPAWN_INHERIT): {} expansions without a tier-2 row",
        crate::lattice::INHERIT_STATS.load(Relaxed)
    );
    eprintln!(
        "  NNUE tier-2 router (LATTICE_NNUE): {} expansions, {} kids, {:.1} thread-s",
        crate::t2route::ROUTE_STATS[0].load(Relaxed),
        crate::t2route::ROUTE_STATS[1].load(Relaxed),
        crate::t2route::ROUTE_STATS[2].load(Relaxed) as f64 * 1e-9
    );
    if crate::lattice::census_on() {
        let c = &crate::lattice::EXP_CENSUS;
        let g = |s: usize, b: usize| c[s][b].load(Relaxed);
        eprintln!(
            "  expansion census (dropped lattices; none / top-only / non-top child created): fates {}/{}/{} moves \
             {}/{}/{} spawns {}/{}/{} other {}/{}/{}",
            g(0, 0), g(0, 1), g(0, 2), g(1, 0), g(1, 1), g(1, 2), g(2, 0), g(2, 1), g(2, 2), g(3, 0), g(3, 1), g(3, 2)
        );
    }
    eprintln!(
        "  relaxed DP pre-check (STEPS_RELAXED_DP): {} partial queries, {} refuted, {:.1} thread-s",
        crate::steps::RELAXED_DP_STATS[0].load(Relaxed),
        crate::steps::RELAXED_DP_STATS[1].load(Relaxed),
        crate::steps::RELAXED_DP_STATS[2].load(Relaxed) as f64 * 1e-9
    );
    {
        let st = sat_cache_stats();
        let unk = SAT_UNKNOWN.load(Relaxed);
        eprintln!(
            "  sat_fallback: builds={} recycles={} (degraded={}) cap_hits={} fallback_solves={} fallback_ms={:.1} unknown={} (to={} cap={} vmax={} blk={} uav={} | cmp={} p0={} pl={} can={})",
            st.solver_builds,
            st.recycles,
            st.degraded_recycles,
            st.cap_hits,
            st.fallback_solves,
            st.fallback_ns as f64 / 1e6,
            unk,
            st.unknown_by_cause[0],
            st.unknown_by_cause[1],
            st.unknown_by_cause[2],
            st.unknown_by_cause[3],
            st.unknown_by_cause[4],
            st.unknown_by_caller[0],
            st.unknown_by_caller[1],
            st.unknown_by_caller[2],
            st.unknown_by_caller[3],
        );
    }
    eprintln!(
        "  exact-search timeouts handed to SAT: {:?} (calls, witness, refuted, capped); long-ring models {}; nodes ended undecided (no nogood) {}; follow give-ups {} (follow_sat_exhausted {}, dead spawn links swept {}, steps without a kid {})",
        crate::steps::SAT_HANDOFF.iter().map(|x| x.load(Relaxed)).collect::<Vec<_>>(),
        crate::sat::SAT_LONG_RING.load(Relaxed),
        crate::lattice::UNDECIDED_ENDS.load(Relaxed),
        crate::lattice::FOLLOW_GIVEUP.load(Relaxed),
        follow_sat_exhausted_count(),
        crate::lattice::FOLLOW_SWEPT.load(Relaxed),
        crate::lattice::FOLLOW_NO_KID.load(Relaxed)
    );
    eprintln!(
        "  plan hand-offs to the atomic search: found {} ({:.1}s) impossible {} ({:.1}s) unknown {} ({:.1}s)",
        crate::steps::PLAN_HANDOFF[0][0].load(Relaxed),
        crate::steps::PLAN_HANDOFF[0][1].load(Relaxed) as f64 * 1e-9,
        crate::steps::PLAN_HANDOFF[1][0].load(Relaxed),
        crate::steps::PLAN_HANDOFF[1][1].load(Relaxed) as f64 * 1e-9,
        crate::steps::PLAN_HANDOFF[2][0].load(Relaxed),
        crate::steps::PLAN_HANDOFF[2][1].load(Relaxed) as f64 * 1e-9
    );
    eprintln!(
        "  exact dfs by budget (queries/knodes/s for found|impossible|unknown): {}",
        ["<=100", "<=1k", "<=10k", ">10k"]
            .iter()
            .enumerate()
            .map(|(b, l)| {
                let e = &crate::steps::EXACT_BY_BUDGET[b];
                format!(
                    "{l}: {}/{}/{:.1} | {}/{}/{:.1} | {}/{}/{:.1}",
                    e[0][0].load(Relaxed),
                    e[0][1].load(Relaxed) / 1000,
                    e[0][2].load(Relaxed) as f64 * 1e-9,
                    e[1][0].load(Relaxed),
                    e[1][1].load(Relaxed) / 1000,
                    e[1][2].load(Relaxed) as f64 * 1e-9,
                    e[2][0].load(Relaxed),
                    e[2][1].load(Relaxed) / 1000,
                    e[2][2].load(Relaxed) as f64 * 1e-9
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    );
    eprintln!(
        "  exact memo: {} hits, {} misses",
        crate::steps::XMEMO_STATS[0].load(Relaxed),
        crate::steps::XMEMO_STATS[1].load(Relaxed)
    );
    eprintln!(
        "  exact search: queries found {} impossible {} unknown {} ({:.1} thread-s); plan-space found {} impossible {} handed on {}; time by outcome found {:.1}s impossible {:.1}s unknown {:.1}s; repeated queries {} (STEPS_EXACT_DUP); sites fates {} ({:.1}s) moves {} ({:.1}s) complete {} ({:.1}s)",
        crate::steps::EXACT_STATS[0].load(Relaxed),
        crate::steps::EXACT_STATS[1].load(Relaxed),
        crate::steps::EXACT_STATS[2].load(Relaxed),
        crate::steps::EXACT_STATS[3].load(Relaxed) as f64 * 1e-9,
        crate::steps::PLAN_STATS[0].load(Relaxed),
        crate::steps::PLAN_STATS[1].load(Relaxed),
        crate::steps::PLAN_STATS[2].load(Relaxed),
        crate::steps::EXACT_OUTCOME[0][0].load(Relaxed) as f64 * 1e-9,
        crate::steps::EXACT_OUTCOME[1][0].load(Relaxed) as f64 * 1e-9,
        crate::steps::EXACT_OUTCOME[2][0].load(Relaxed) as f64 * 1e-9,
        crate::steps::EXACT_OUTCOME[3][0].load(Relaxed),
        crate::steps::EXACT_SITES[0][0].load(Relaxed),
        crate::steps::EXACT_SITES[0][1].load(Relaxed) as f64 * 1e-9,
        crate::steps::EXACT_SITES[1][0].load(Relaxed),
        crate::steps::EXACT_SITES[1][1].load(Relaxed) as f64 * 1e-9,
        crate::steps::EXACT_SITES[2][0].load(Relaxed),
        crate::steps::EXACT_SITES[2][1].load(Relaxed) as f64 * 1e-9
    );
    eprintln!(
        "  necro_kill memo: {} hits, {} misses",
        crate::lattice::NK_STATS[0].load(Relaxed),
        crate::lattice::NK_STATS[1].load(Relaxed)
    );
    eprintln!(
        "  sinks taken on arrival (in-flight repeats + transpositions): {}",
        crate::lattice::TAKE_ON_ARRIVAL.load(Relaxed)
    );
    eprintln!(
        "  deferred legality: {} prefix checks, {} prefixes killed, {} sinks certified paths",
        crate::lattice::DEFER_STATS[0].load(Relaxed),
        crate::lattice::DEFER_STATS[1].load(Relaxed),
        crate::lattice::DEFER_STATS[2].load(Relaxed)
    );
    if cfg.lview && !cfg.t1_final {
        let lab = c.t1_outcomes_labeled.load(Relaxed);
        let unl = c.t1_outcomes_unlabeled.load(Relaxed);
        let tot = lab + unl;
        eprintln!(
            "  t1 outcomes: {lab} of {tot} labeled ({:.1}%, {unl} unfinished/flushed)",
            100.0 * lab as f64 / tot.max(1) as f64,
        );
    }
    if cfg.rooted_frac > 0.0 {
        rooted_phase_with(cfg, bid, lview_v2, arb_data, eval, &c, rooted_q, &t1_dir, &t2_dir)?;
    }
    if arb_data {
        fs_write(cfg.out.join("ARB24"), b"")?;
    }
    // Persist carryover ONLY after both self-play and rooted_phase succeed, so retries
    // after a mid-gen crash see the untouched carryover file from the prior generation.
    if let (Some(path), Some(games)) = (&cfg.carryover_out, final_co.as_ref()) {
        save_carryover(path, co_meta, games)?;
        let rec_n: usize = games.iter().map(CarriedGame::pending_records).sum();
        let max_age = games.iter().map(|g| g.gens_carried).max().unwrap_or(0);
        let multi_gen = games.iter().filter(|g| g.gens_carried > 1).count();
        eprintln!(
            "  carryover saved: {} games ({} pending records, max_age {}, multi_gen {}) -> {}",
            games.len(),
            rec_n,
            max_age,
            multi_gen,
            path.display()
        );
    }
    let finish_moves_fail = finish_moves_fail_count().saturating_sub(finish_fail0);
    let sat_fallback = exact_sat_fallback_count().saturating_sub(sat_fallback0);
    eprintln!(
        "  realizer alarms: finish_moves_fail={finish_moves_fail} sat_fallback={sat_fallback}"
    );
    Ok(())
}

/// (2026-11-10) `LATTICE_ROOTED_TWIN=4,16`: every tier-2-phase search also runs at these descents in flight on the
/// same node (twins write only a line to twin_w*.jsonl; the main search writes its records as usual and a line too).
fn rooted_twin() -> Option<&'static [usize]> {
    static V: OnceLock<Vec<usize>> = OnceLock::new();
    let v = V.get_or_init(|| {
        env::var("LATTICE_ROOTED_TWIN")
            .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
            .unwrap_or_default()
    });
    (!v.is_empty()).then_some(v.as_slice())
}

/// Format a caught thread panic payload (`&str` / `String`) instead of `Any { .. }` (Wave 46).
fn format_panic_payload(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

/// Join a scoped worker thread, preserving its real panic message if it panicked (Wave 46).
fn join_worker<T>(label: &str, h: ScopedJoinHandle<'_, T>) -> T {
    match h.join() {
        Ok(v) => v,
        Err(payload) => panic!("{label}: {}", format_panic_payload(payload.as_ref())),
    }
}

/// Select up to `want` rooted T2 candidates, retaining 100% of `Stage::PickNecro` items
/// FIRST (up to `want`) and then balancing the remaining budget across 6 stage buckets:
/// `[0: Fates, 1: Moves, 2: Spawns|PostCombatBoard, 3: EndDurations, 4: CardSettlement, 5: CombatSpells]`.
/// Returns `(selected, taken_per_stage, avail_per_stage)`.
fn select_stage_balanced_6<T>(
    items: Vec<(T, Stage)>,
    want: usize,
) -> (Vec<T>, [usize; 6], [usize; 6]) {
    let mut pick_necro: Vec<T> = Vec::new();
    let mut buckets: [Vec<T>; 6] = [
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ];
    let mut other: Vec<T> = Vec::new();
    for (item, stage) in items {
        match stage {
            Stage::PickNecro => pick_necro.push(item),
            Stage::Fates => buckets[0].push(item),
            Stage::Moves => buckets[1].push(item),
            Stage::Spawns | Stage::PostCombatBoard => buckets[2].push(item),
            Stage::EndDurations => buckets[3].push(item),
            Stage::CardSettlement => buckets[4].push(item),
            Stage::CombatSpells => buckets[5].push(item),
            Stage::Terminal => other.push(item),
        }
    }
    let avail = [
        buckets[0].len(),
        buckets[1].len(),
        buckets[2].len(),
        buckets[3].len(),
        buckets[4].len(),
        buckets[5].len(),
    ];
    let pn_take = pick_necro.len().min(want);
    let mut take = [0usize; 6];
    let mut rem = want - pn_take;
    while rem > 0 {
        let mut active = [0usize; 6];
        let mut n_active = 0usize;
        for i in 0..6 {
            if take[i] < avail[i] {
                active[n_active] = i;
                n_active += 1;
            }
        }
        if n_active == 0 {
            break;
        }
        let share = rem / n_active;
        let extra = rem % n_active;
        let mut progress = 0usize;
        for pos in 0..n_active {
            let i = active[pos];
            let cap = avail[i] - take[i];
            let add = (share + usize::from(pos < extra)).min(cap);
            take[i] += add;
            rem -= add;
            progress += add;
        }
        if progress == 0 {
            break;
        }
    }
    let sum_take: usize = take.iter().sum();
    let mut out = Vec::with_capacity(pn_take + sum_take + rem.min(other.len()));
    out.extend(pick_necro.drain(..pn_take));
    for (bucket, &k) in buckets.iter_mut().zip(&take) {
        out.extend(bucket.drain(..k));
    }
    if rem > 0 && !other.is_empty() {
        let add = rem.min(other.len());
        out.extend(other.drain(..add));
    }
    (out, take, avail)
}

#[cfg(test)]
fn select_stage_balanced<T>(
    items: Vec<(T, Stage)>,
    want: usize,
) -> (Vec<T>, [usize; 3], [usize; 3]) {
    let (out, take6, avail6) = select_stage_balanced_6(items, want);
    (
        out,
        [take6[0], take6[1], take6[2]],
        [avail6[0], avail6[1], avail6[2]],
    )
}

/// The separate tier-2 phase: every queued node (in random order; with
/// `cfg.rooted_per_t1`, that many per tier-1 record) gets a search of its own
/// rooted there, until the queue is empty or `cfg.rooted_secs` pass.
#[allow(clippy::too_many_arguments)]
fn rooted_phase(
    cfg: &GenConfig,
    bid: i16,
    lview_v2: bool,
    eval: Arc<dyn LatticeEval>,
    c: &GenCounters,
    q: &Mutex<Vec<RootedGroup>>,
    t1_dir: &Path,
    t2_dir: &Path,
) -> Result<()> {
    rooted_phase_with(cfg, bid, lview_v2, cfg.arb_roster, eval, c, q, t1_dir, t2_dir)
}

/// Merge surviving [`RootedGroup`]s that share the same `(flipped, salt, base.key())` into a
/// single turn-start group (sharing `trunk` and `T2Cache` locality) while preserving each key's
/// own `Option<Arc<TurnSpec>>` witness across merging and shallowest-first sorting.
fn merge_rooted_groups(mut surviving: Vec<RootedGroup>, seed: u64) -> Vec<RootedGroup> {
    for grp in &mut surviving {
        if grp.witness.is_some() {
            for k in &mut grp.keys {
                if k.4.is_none() {
                    k.4 = grp.witness.clone();
                }
            }
        }
    }
    let hasher = FixedState::with_seed(seed);
    surviving.sort_by_cached_key(|g| {
        let bk = g.start.base.key();
        let stg = g.start.stage as u8;
        let mut h = hasher.build_hasher();
        bk.hash(&mut h);
        g.start.flipped.hash(&mut h);
        g.start.salt.hash(&mut h);
        stg.hash(&mut h);
        g.start.idx.hash(&mut h);
        (h.finish(), bk, g.start.flipped, g.start.salt, stg, g.start.idx)
    });
    let mut groups: Vec<RootedGroup> = Vec::with_capacity(surviving.len());
    for grp in surviving {
        let same = groups.last().is_some_and(|g| {
            g.start.flipped == grp.start.flipped
                && g.start.salt == grp.start.salt
                && g.start.stage == grp.start.stage
                && g.start.idx == grp.start.idx
                && g.start.base.key() == grp.start.base.key()
        });
        if same {
            let dst = groups.last_mut().expect("nonempty");
            dst.keys.extend(grp.keys);
            if dst.witness.is_none() {
                dst.witness = grp.witness;
            }
            if dst.trunk.is_none() {
                dst.trunk = grp.trunk;
            }
        } else {
            groups.push(grp);
        }
    }
    // Shallowest keys popped first (deepest commitment tuple at front, shallowest at back for
    // `.pop()`) so upper-subtree expansions — including shallow `CombatSpells` / `PostCombatBoard` /
    // `EndDurations` / `CardSettlement` ancestors — warm `T2Cache` for deeper nodes of the same turn start.
    for g in &mut groups {
        g.keys
            .sort_by(|a, b| rooted_key_depth(b).cmp(&rooted_key_depth(a)));
    }
    // LPT scheduling: put heaviest groups (most keys, shallowest root key) at the back so
    // `RootedPool::pop` launches them first and leaves only fast deep singletons for the tail.
    groups.sort_by_key(|g| {
        (
            g.keys.len(),
            Reverse(
                g.keys
                    .last()
                    .map_or((u32::MAX, u32::MAX, u32::MAX, u32::MAX), rooted_key_depth),
            ),
        )
    });
    groups
}

/// Monotonic commitment depth tuple `(key_bits, cs_depth, pcb_depth, spell_depth)` for sorting
/// rooted keys shallowest-first within a turn-start group so shallow joint-stage nodes warm
/// `T2Cache` for deeper descendants sharing the same `Key.mask`.
#[inline]
fn rooted_key_depth(k: &RootedKey) -> (u32, u32, u32, u32) {
    let key_bits = k.0.mask.count_ones();
    let cs_depth = k.1.as_ref().map_or(0, |ck| {
        (u32::from(ck.cs_done) << 8) + u32::from(ck.n_cs_terrain) + u32::from(ck.n_disps)
    });
    let pcb_depth = k.2.as_ref().map_or(0, |pk| {
        (u32::from(pk.pcb_done) << 8) + pk.mask.count_ones() + u32::from(pk.necro_move != NO_MOVE)
    });
    let spell_depth = k.3.as_ref().map_or(0, |sk| {
        let alt_sum: u32 = sk
            .combat_alt
            .iter()
            .chain(sk.cat2a_alt.iter())
            .chain(sk.terr_alt.iter())
            .chain(sk.pcb_alt_committed.iter())
            .map(|&c| u32::from(c))
            .sum();
        (u32::from(sk.is_sink) << 20)
            + (u32::from(sk.durs_done) << 16)
            + (u32::from(sk.pcb_alt_done) << 12)
            + (u32::from(sk.well_state != 0) << 10)
            + (u32::from(sk.debt_done) << 8)
            + (u32::from(sk.offer_pick != 0) << 7)
            + u32::from(sk.n_durs)
            + u32::from(sk.n_end_terrain)
            + alt_sum
            + u32::from(sk.n_discards)
    });
    (key_bits, cs_depth, pcb_depth, spell_depth)
}

#[allow(clippy::too_many_arguments)]
fn rooted_phase_with(
    cfg: &GenConfig,
    bid: i16,
    lview_v2: bool,
    arb_data: bool,
    eval: Arc<dyn LatticeEval>,
    c: &GenCounters,
    q: &Mutex<Vec<RootedGroup>>,
    t1_dir: &Path,
    t2_dir: &Path,
) -> Result<()> {
    let (n, groups_vec) = {
        let raw_groups = take(&mut *q.lock().unwrap());
        let mut handles: Vec<(usize, usize, Stage)> = Vec::new();
        for (gi, g) in raw_groups.iter().enumerate() {
            for ki in 0..g.keys.len() {
                let st = g.stages.get(ki).copied().unwrap_or(g.start.stage);
                handles.push((gi, ki, st));
            }
        }
        handles.shuffle(&mut ChaCha8Rng::seed_from_u64(cfg.seed ^ 0x7007));
        let selected_handles: Vec<(usize, usize)> = if cfg.rooted_per_t1 > 0.0 {
            let t1 = c
                .t1_records
                .load(Relaxed)
                .saturating_sub(c.t1_interior_records.load(Relaxed));
            let want = (cfg.rooted_per_t1 * t1 as f64).round() as usize;
            let queued_len = handles.len();
            if cfg.rooted_stage_balance {
                let items: Vec<((usize, usize), Stage)> = handles
                    .into_iter()
                    .map(|(gi, ki, st)| ((gi, ki), st))
                    .collect();
                let (selected, take_cnt, avail) = select_stage_balanced_6(items, want);
                eprintln!(
                    "  tier-2 phase: target {want} nodes ({} per tier-1 record x {t1}) of {queued_len} queued [stage-balanced: fates {}/{}, moves {}/{}, spawns {}/{}, end_dur {}/{}, settle {}/{}, combat_sp {}/{}]",
                    cfg.rooted_per_t1,
                    take_cnt[0],
                    avail[0],
                    take_cnt[1],
                    avail[1],
                    take_cnt[2],
                    avail[2],
                    take_cnt[3],
                    avail[3],
                    take_cnt[4],
                    avail[4],
                    take_cnt[5],
                    avail[5],
                );
                selected
            } else {
                eprintln!(
                    "  tier-2 phase: target {want} nodes ({} per tier-1 record x {t1}) of {queued_len} queued",
                    cfg.rooted_per_t1,
                );
                let mut pn_first: Vec<(usize, usize)> = Vec::new();
                let mut rest_q: Vec<(usize, usize)> = Vec::new();
                for (gi, ki, st) in handles {
                    if st == Stage::PickNecro {
                        pn_first.push((gi, ki));
                    } else {
                        rest_q.push((gi, ki));
                    }
                }
                pn_first.extend(rest_q);
                pn_first.truncate(want);
                pn_first
            }
        } else {
            handles.into_iter().map(|(gi, ki, _)| (gi, ki)).collect()
        };
        let total = selected_handles.len();
        let mut sel_by_group: Vec<Vec<usize>> = vec![Vec::new(); raw_groups.len()];
        for (gi, ki) in selected_handles {
            sel_by_group[gi].push(ki);
        }
        let mut surviving: Vec<RootedGroup> = Vec::new();
        for (grp, mut sel) in raw_groups.into_iter().zip(sel_by_group.into_iter()) {
            if sel.is_empty() {
                continue;
            }
            let keys = if sel.len() == grp.keys.len() {
                grp.keys
            } else {
                sel.sort_unstable();
                let mut out = Vec::with_capacity(sel.len());
                let mut cur = 0usize;
                for (ki, k) in grp.keys.into_iter().enumerate() {
                    if cur < sel.len() && sel[cur] == ki {
                        out.push(k);
                        cur += 1;
                    }
                }
                out
            };
            surviving.push(RootedGroup {
                start: grp.start,
                keys,
                stages: Vec::new(),
                trunk: grp.trunk,
                witness: grp.witness,
            });
        }
        // Group searches sharing the same turn start together (in deterministic random start order)
        // so each worker slot runs a turn start's nodes sequentially: reusing `lat.trunk` across all
        // searches of that turn start and keeping `T2Cache` entries hot without concurrent miss races.
        let groups = merge_rooted_groups(surviving, cfg.seed);
        (total, groups)
    };
    let n_groups = groups_vec.len();
    let rooted_pool = RootedPool::new(groups_vec, n);
    let t0 = Instant::now();
    let deadline =
        (cfg.rooted_secs > 0.0).then(|| t0 + Duration::from_secs_f64(cfg.rooted_secs));
    let (ex0, va0, t2_0) = (
        c.expansions.load(Relaxed),
        c.values.load(Relaxed),
        c.t2_records.load(Relaxed),
    );
    // Baselines for the phase summary.
    let (ev0, cpu0) = (c.eval_ns.load(Relaxed), c.cpu_ns.load(Relaxed));
    let prof0: Vec<u64> = crate::lattice::PROF
        .iter()
        .map(|x| x.load(Relaxed))
        .collect();
    let run0: Vec<u64> = crate::lattice_ort::RUN_PROF
        .iter()
        .map(|x| x.load(Relaxed))
        .collect();
    let hist0 = crate::lattice_ort::call_hist_snapshot();
    let cache0 = crate::lattice_ort::t2_cache_snapshot();
    let sat0 = sat_cache_stats();
    let sat_unk0 = SAT_UNKNOWN.load(Relaxed);
    crate::lattice_ort::T2_CACHE_ON.store(true, Relaxed);
    eprintln!(
        "  tier-2 phase: {n} nodes queued ({n_groups} turn-start groups), {} searches per worker, n {} (min {} per kid), {}",
        cfg.rooted_tasks,
        cfg.rooted.n,
        cfg.rooted.min_per_kid,
        if cfg.rooted_secs > 0.0 {
            format!("budget {:.0}s", cfg.rooted_secs)
        } else {
            "no time limit".to_string()
        }
    );
    let res: Vec<Result<()>> = thread::scope(|sc| {
        let hs: Vec<_> = (0..cfg.workers)
            .map(|w| {
                let eval = eval.clone();
                let rooted_pool = &rooted_pool;
                sc.spawn(move || {
                    let _tls_cleanup = WorkerTlsCleanupGuard;
                    // Writer tags after the self-play workers' and openers'.
                    let wid = 1000 + w;
                    let mut wk = make_worker_with(cfg, bid, lview_v2, arb_data, wid, t1_dir, t2_dir, c);
                    wk.rooted_pool = Some(rooted_pool);
                    wk.deadline = deadline;
                    let mut guard = RootedWorkerGuard {
                        wk,
                        pool: rooted_pool,
                        wid,
                        armed: true,
                    };
                    let r = guard.wk.rooted_phase(eval.as_ref());
                    if r.is_ok() {
                        guard.armed = false;
                    }
                    r
                })
            })
            .collect();
        let mut last = Instant::now();
        let mut last_sat_stats = Instant::now();
        loop {
            thread::sleep(Duration::from_millis(500));
            let done = hs.iter().all(|h| h.is_finished());
            if last.elapsed().as_secs_f64() >= 10.0 || done {
                trim_glibc_heap();
                last = Instant::now();
                let el = t0.elapsed().as_secs_f64();
                eprintln!(
                    "  tier-2 phase {el:.0}s: {} searched ({:.1}/s), {} records, {} left, {} unreachable, {} abandoned ({} timeout), {} errors; rank passes {} ({} done); expansions {:.0}/s, values {:.0}/s",
                    c.rooted_done.load(Relaxed),
                    c.rooted_done.load(Relaxed) as f64 / el.max(1e-9),
                    c.t2_records.load(Relaxed) - t2_0,
                    rooted_pool.left(),
                    c.rooted_unreached.load(Relaxed),
                    c.rooted_abandoned.load(Relaxed),
                    c.rooted_timed_out.load(Relaxed),
                    c.rooted_errors.load(Relaxed),
                    c.rank_passes.load(Relaxed),
                    c.rank_records.load(Relaxed),
                    (c.expansions.load(Relaxed) - ex0) as f64 / el.max(1e-9),
                    (c.values.load(Relaxed) - va0) as f64 / el.max(1e-9),
                );
                if last_sat_stats.elapsed().as_secs_f64() >= 60.0 || done {
                    maybe_log_sat_cache_stats();
                    last_sat_stats = Instant::now();
                }
            }
            if done {
                break;
            }
        }
        hs.into_iter()
            .map(|h| join_worker("tier-2 phase worker panicked", h))
            .collect()
    });
    reclaim_phase_handoff_memory();
    for r in res {
        r?;
    }
    {
        let el = t0.elapsed().as_secs_f64().max(1e-9);
        let ev = (c.eval_ns.load(Relaxed) - ev0) as f64;
        let cpu = (c.cpu_ns.load(Relaxed) - cpu0) as f64;
        let tot = (ev + cpu).max(1.0);
        let pr: Vec<f64> = crate::lattice::PROF
            .iter()
            .zip(&prof0)
            .map(|(x, b)| (x.load(Relaxed) - b) as f64)
            .collect();
        let rp: Vec<f64> = crate::lattice_ort::RUN_PROF
            .iter()
            .zip(&run0)
            .map(|(x, b)| (x.load(Relaxed) - b) as f64)
            .collect();
        eprintln!(
            "  tier-2 phase thread time: eval share {:.0}%, prepare {:.0}%, stats {:.0}%, child {:.0}%",
            100.0 * ev / tot,
            100.0 * pr[0] / tot,
            100.0 * pr[1] / tot,
            100.0 * pr[2] / tot,
        );
        eprintln!(
            "  tier-2 phase runner (of wall): run {:.0}% (tier 1 {:.0}%, tier-2 inputs {:.0}%, tier-2 session {:.0}%); {:.0} calls/s, {:.0} rows/call, {:.2} ms/call",
            100.0 * rp[1] / (el * 1e9),
            100.0 * rp[3] / (el * 1e9),
            100.0 * rp[6] / (el * 1e9),
            100.0 * rp[7] / (el * 1e9),
            rp[4] / el,
            rp[5] / rp[4].max(1.0),
            1e-6 * rp[1] / rp[4].max(1.0)
        );
        eprintln!(
            "  tier-2 phase calls: {}{}",
            crate::lattice_ort::call_hist_report(&hist0),
            crate::lattice_ort::cg_report()
        );
        let cr = crate::lattice_ort::t2_cache_report(&cache0);
        if !cr.is_empty() {
            eprintln!("  tier-2 phase {cr}");
        }
        let sat1 = sat_cache_stats();
        let sat_unk1 = SAT_UNKNOWN.load(Relaxed);
        eprintln!(
            "  tier-2 phase sat_fallback: builds={} recycles={} (degraded={}) cap_hits={} fallback_solves={} fallback_ms={:.1} unknown={} (to={} cap={} vmax={} blk={} uav={} | cmp={} p0={} pl={} can={})",
            sat1.solver_builds.saturating_sub(sat0.solver_builds),
            sat1.recycles.saturating_sub(sat0.recycles),
            sat1.degraded_recycles.saturating_sub(sat0.degraded_recycles),
            sat1.cap_hits.saturating_sub(sat0.cap_hits),
            sat1.fallback_solves.saturating_sub(sat0.fallback_solves),
            sat1.fallback_ns.saturating_sub(sat0.fallback_ns) as f64 / 1e6,
            sat_unk1.saturating_sub(sat_unk0),
            sat1.unknown_by_cause[0].saturating_sub(sat0.unknown_by_cause[0]),
            sat1.unknown_by_cause[1].saturating_sub(sat0.unknown_by_cause[1]),
            sat1.unknown_by_cause[2].saturating_sub(sat0.unknown_by_cause[2]),
            sat1.unknown_by_cause[3].saturating_sub(sat0.unknown_by_cause[3]),
            sat1.unknown_by_cause[4].saturating_sub(sat0.unknown_by_cause[4]),
            sat1.unknown_by_caller[0].saturating_sub(sat0.unknown_by_caller[0]),
            sat1.unknown_by_caller[1].saturating_sub(sat0.unknown_by_caller[1]),
            sat1.unknown_by_caller[2].saturating_sub(sat0.unknown_by_caller[2]),
            sat1.unknown_by_caller[3].saturating_sub(sat0.unknown_by_caller[3]),
        );
    }
    let a = *c.rooted_ediag.lock().unwrap();
    if a[5] > 0.0 {
        eprintln!(
            "  tier-2 phase energy weights: {:.1} distinct turns per search ({:.1}% with an energy, sd {:.3}), effective {:.1} (at temp 0.3 {:.1}, 0.1 {:.1}); node value weighted minus per-descent mean {:+.4} (mean |.| {:.4}; at temp 0.1 {:+.4}); energy-value correlation {:.3}",
            a[0] / a[5],
            100.0 * a[1] / a[0].max(1.0),
            a[6] / a[5],
            a[2] / a[5],
            a[7] / a[5],
            a[8] / a[5],
            a[3] / a[5],
            a[4] / a[5],
            a[10] / a[5],
            a[9] / a[5]
        );
    }
    let dropped = rooted_pool.left();
    if dropped > 0 {
        eprintln!("  tier-2 phase: time up, {dropped} nodes dropped");
    }
    let rooted_errs = c.rooted_errors.load(Relaxed);
    eprintln!("  tier-2 phase alarms: rooted_errors={rooted_errs}");
    if rooted_errs > 0 {
        eprintln!("  WARNING: tier-2 phase recorded {rooted_errs} rooted task error(s)");
    }
    Ok(())
}

/// LATTICE_DUMP_T1LOG=file: append each searched turn's value histories
/// (the root's and its children's [`T1Node::log`], each for its own mover)
/// to `file`, up to LATTICE_DUMP_T1LOG_MAX turns (3000). Per turn: u32 node
/// count, then per node u32 kind (0 root, 1 child), u32 visits n, u32 log
/// length, then the log as (u32 visit number, f32 value) pairs.
fn dump_t1_log(t1: &Tier1) {
    use std::io::Write;
    use std::sync::Mutex;
    static OUT: Mutex<Option<(std::fs::File, u64, u64)>> = Mutex::new(None);
    let Ok(path) = std::env::var("LATTICE_DUMP_T1LOG") else {
        return;
    };
    let mut g = OUT.lock().unwrap();
    if g.is_none() {
        let max = std::env::var("LATTICE_DUMP_T1LOG_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3000);
        let f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .expect("LATTICE_DUMP_T1LOG");
        *g = Some((f, 0, max));
    }
    let (f, done, max) = g.as_mut().unwrap();
    if *done >= *max {
        return;
    }
    *done += 1;
    let root = &t1.nodes[0];
    let ids: Vec<u32> = std::iter::once(0)
        .chain(root.children.iter().copied())
        .collect();
    let mut b = Vec::new();
    b.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    for (i, &t) in ids.iter().enumerate() {
        let nd = &t1.nodes[t as usize];
        b.extend_from_slice(&u32::from(i > 0).to_le_bytes());
        b.extend_from_slice(&nd.n.to_le_bytes());
        b.extend_from_slice(&(nd.log.len() as u32).to_le_bytes());
        for &(k, v) in &nd.log {
            b.extend_from_slice(&k.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    f.write_all(&b).expect("LATTICE_DUMP_T1LOG write");
}

/// `LATGEN_FIRST_TURN_ONLY=1` (2026-11-17, repeatability tests): a game ends after its first searched turn, so every
/// search starts from a pool position (matched across runs of different seeds).
fn first_turn_only() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env::var("LATGEN_FIRST_TURN_ONLY").is_ok_and(|v| v == "1"))
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::env::{self, var as env_var};
    use std::fs::{self, create_dir_all, read as fs_read, read_dir, read_to_string, write as fs_write};
    use std::io::Write;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::path::{Path, PathBuf};
    use std::process;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    use anyhow::{anyhow, Result};
    use half::f16;
    use playground_core::Game;
    use serde_json::{from_slice, from_str, json, to_vec, Value};

    use super::{
        atomic_tmp_path, boltzmann_q_tau, build_var_pool, canonical_roster_entry,
        clamp_reset_turn_cap, decided_turn_ok, default_necro_mix, default_roster_mix,
        effective_temp1_dir1, encode_mla2_record, encode_mlae_record, encode_mlrs_entry,
        encode_msta_record, encode_turn_lv, generate, is_decided_turn, latgen_mem_enabled,
        load_carryover, load_mvar, load_pool, make_worker, merge_rooted_groups, outcome_z,
        parse_mp_probs,
        parse_necro_mix, parse_roster_mix, pick_boltzmann_q, pick_root_child, played_turns,
        req_is_t1, rooted_phase, sample_necro_mix, sample_necros_used_subset, save_carryover,
        save_mvar, save_pool, select_stage_balanced, t1_batch_should_send, t1_quota_progress,
        terminal_winner_turn, var_early_mult_at, var_pool_quotas, CarriedGame, CarryoverMeta,
        ChunkWriter, DecidedState, EvenBidScreen, GenConfig, GenCounters, NecroMixRegime, Next,
        Req, RootedGroup, RootedKeysGuard, RootedPhaseGroups, RootedPool, Task,
        VarPoolConfig, VarRec, Worker, WorkerAbortGuard, ARB_BIN_VERSION,
        CARRYOVER_FLAG_ARB_ROSTER, CARRYOVER_MAGIC,
        CARRYOVER_VERSION, DEFAULT_NECRO_MIX, DEFAULT_ROSTER_MIX, E_REC_BYTES, E_REC_BYTES_S16,
        HANDICAP_MEAN, MLA2_MAGIC, MLA2_REC_BYTES, MLAE_MAGIC, MLAE_REC_BYTES, MLRS_MAGIC,
        MLRS_REC_BYTES, MLRS_V1_REC_BYTES, MLRS_VERSION, MSTA_MAGIC, MSTA_PENDING_BYTES,
        MSTA_PENDING_BYTES_S18, MSTA_PENDING_BYTES_S22, MSTA_REC_BYTES, MVAR_MAGIC, OLD_REC_BYTES,
        OLD_REC_BYTES_S16, T2_KID_BYTES, T2_REC_BYTES, T2_REC_BYTES_S16, TRACK2_NECRO_MIX,
        VAR_SRC_CHOSEN, VAR_SRC_T1, VAR_SRC_T2,
    };
    use crate::game::{
        encode_cell, Minions, MinionsState, LEGACY_STATE_BYTES, MAX_TURNS, PHASE_ATTACK,
        STATE_BYTES, STATE_BYTES_V2, STATE_BYTES_V3, STATE_BYTES_V5, STATE_BYTES_V6,
        STATE_BYTES_V7,
    };
    use crate::lattice::tests::HashLatticeEval;
    use crate::lattice::{
        keep_sink_trunks_at, noisy_pick, ExpandOut, ExpandReq, Key, Lattice, LatticeEval, Need,
        Pending, Rooted, RootedParams, Trunk, ValueOut, Walk, WalkParams, INHERIT_STATS, NONE,
        T1_JOINT_DEFAULT_EB_N0,
    };
    use crate::lattice_ort::{
        eval_lview_v2, eval_lview_v2_opt, set_probe_arb_roster, set_probe_lview_v2,
    };
    use crate::lattice_ui::board_hex;
    use crate::lview::{
        arb_node_inputs, arb_turn_inputs, net_slot_for, EXILE_SLOT_ARB, LV_SPAWN_SKIP,
        NET_SLOTS_ARB, N_GLOBAL_SCALARS, N_GLOBAL_SCALARS_S36,
    };
    use crate::map::{
        generate_random_map, idx, DEFAULT_GRAVEYARD_BB, NEIGHBORS, NO_CELL, NUM_CELLS,
        STANDARD_MAPS,
    };
    use crate::selfplay::random_opening;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use crate::steps::{Stage, StepState, MAX_ACTIVE, N_SCALARS};
    use crate::stepsp::{
        lattice_even_bid, outcome_code, with_money_bid, EVEN_BID_MAX, OUTCOME_AT, REC_BYTES,
        REC_BYTES_S16,
    };
    use crate::tier1::{T1Params, Tier1};
    use crate::turn::{TurnSpec, MOVE_EXILE, MOVE_OFF, TARGET_STAY};
    use crate::units::{
        sample_roster, Attack, RosterKind, Unit, UnitDef, UnitTable, ADOPTED_CATALOG,
        ALL_ADV_NECROS_MASK, CAT_CERBERUS, CAT_HAUNT, CAT_HORROR, CAT_SORCERER, CAT_VOID,
        CAT_WIGHT, CLASSIC_AVAIL, FLAG2_BLINK, FLAG2_FLURRY, FLAG_OCCUPIED, FLAG_PERSISTENT,
        FLAG_UNSUMMON, MAX_ROSTER_SLOTS, NECRO_ARCANE, NECRO_BASIC, NECRO_CATALOG, NECRO_DEADLY,
        NECRO_FLURRY, NECRO_MOUNTED, NECRO_RANGED, NECRO_ZOMBIE, NUM_UNITS,
    };

    struct TempDir(PathBuf);

    impl TempDir {
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn tempdir() -> Result<TempDir> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Relaxed);
        let dir = env::temp_dir().join(format!("minions_latgen_test_{}_{}", process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(TempDir(dir))
    }

    struct V2HashEval(bool);

    impl LatticeEval for V2HashEval {
        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            set_probe_lview_v2(self.0);
            HashLatticeEval.both(reqs, states)
        }
    }

    pub(super) fn base_cfg(out: PathBuf) -> GenConfig {
        GenConfig {
            out,
            workers: 1,
            games: 1,
            n1: 6,
            inflight1: 2,
            t1: T1Params::default(),
            walk: WalkParams {
                n2: 4,
                inflight: 2,
                ..WalkParams::default()
            },
            temp1: 1.0,
            temp1_min_frac: 0.0,
            temp1_early: 0.0,
            temp1_early_turns: 0,
            temp1_greedy_turn: 0,
            temp1_decay: 0.0,
            root_q_temp: 0.0,
            root_q_temp_min: 0.0,
            root_q_decay: 8.0,
            traj_eps: 0.0,
            traj_eps_temp: 0.0,
            mask_explore_dq: -1.0,
            pcr_prob: 1.0,
            pcr_n1: 0,
            pcr_fast_value: false,
            decided_n1: 0,
            decided_margin: 0.23,
            decided_spread: 0.02,
            decided_skip_rooted: false,
            decided_rooted_prob: -1.0,
            rooted_prior_floor: -1.0,
            decided_min_turn: 0,
            turn_cap: MAX_TURNS,
            points_to_win: 1,
            mp_probs: Vec::new(),
            decided_min_child_visits: 0,
            decided_skip_quota: false,
            t1_early_n1: 0,
            t1_early_turns: 8,
            keep_tree_protect_top: 0,
            latgen_core_pool_burst: false,
            dir1_alpha: 0.3,
            dir1_frac: 0.0,
            dir1_early_turns: 0,
            from_end_mean: 0.0,
            from_end_median: 0.0,
            start_turn_mean: 0.0,
            start_turn_max: 0,
            open_turns_median: 0.0,
            open_turns_spread: 0.0,
            open_turns_zero_frac: 0.0,
            turns_left_median: 0.0,
            open_money_jitter: 0,
            t1_final: false,
            drain_games: false,
            carryover_in: None,
            carryover_out: None,
            var_out: None,
            var_per_turn: 1.0,
            var_early_mult: 2.5,
            var_t1_prob: 0.5,
            var_t1_temp: 1.0,
            var_t2_temp: 1.0,
            var_dir_alpha: 0.3,
            var_dir_frac: 0.25,
            var_no_chosen: false,
            random_start_parity: false,
            free_root_widen: false,
            deep_workers: 0,
            deep_games: 0,
            deep_n1: 0,
            deep_backup_p: 0.0,
            deep_t2_backfill: 0,
            deep_game: false,
            even_open_tau: 0.0,
            even_open_tol: 0.0,
            secs: 0.0,
            target_t2: 0,
            target_t1: 0,
            seed: 42,
            chunk_records: 4,
            t1_min_visits: 0,
            t2_backfill: 0,
            harvest_min: 0,
            harvest_turn_min: 1,
            t1_turn_min: 0,
            harvest_kids: false,
            harvest_prior: false,
            harvest_t2like: false,
            harvest_t2desc: false,
            harvest_exhausted: false,
            harvest_kid_turns: 0,
            harvest_implicit: false,
            keep_tree: false,
            harvest_t1: false,
            target_shrink: None,
            kid_floor: 0,
            view_min_visits: 0,
            t2_from_t1: false,
            distill_tau: 0.0,
            distill_frac: 0.0,
            sd_frac: 0.0,
            lview: true,
            energy_min_visits: 0,
            teacher_view: false,
            pipeline: 1,
            openings: 0,
            open_workers: 1,
            pool: None,
            refill_to: 0,
            rooted_frac: 0.0,
            stepwise: false,
            anchor: false,
            game_log: false,
            game_log_t2_every: 1,
            from_start: true,
            ramp_secs: 0.0,
            handicap_std: 1.0,
            handicap: Some(3),
            handicap_range: None,
            random_handicap: false,
            open_even_bid_frac: 0.0,
            open_even_bid_turns: 2,
            open_even_bid_zero_frac: 0.0,
            open_even_bid_jitter_frac: 0.0,
            even_bid_screen_max: 0,
            even_bid_screen_tol: 0.0,
            even_bid_screen_tries: 8,
            step_search: false,
            step_n1: 0,
            step_temp: 1.0,
            step_dir_alpha: 0.3,
            step_dir_frac: 0.0,
            step_uniform_frac: 0.0,
            rooted: RootedParams::default(),
            rooted_secs: 0.0,
            rooted_search_max_secs: 0.0,
            rooted_per_t1: 0.0,
            rooted_stage_balance: false,
            rooted_tasks: 1,
            rooted_keep: 0,
            rank_visits: 0,
            rank_orders: false,
            rank_lcb_c: Vec::new(),
            kth_cdf: None,
            kth_own: false,
            random_map_frac: 0.0,
            water_frac: 0.0,
            std_map_frac: 0.0,
            arb_roster: false,
            roster_mix: Vec::new(),
            necro_mix: Vec::new(),
            adv_necro_sel: false,
            necro_pick_start_prob: 0.0,
            necro_used_sample_prob: 0.0,
            spells_wave: 0,
            spells_det_k: 1,
            rooted_det_k: 0,
            t1_card_settle_t2: true,
            t1_joint_telemetry: false,
            t1_cs_ply2_eb: false,
            t1_cs_eb_n0: T1_JOINT_DEFAULT_EB_N0,
            end_dur_mutant: false,
        }
    }

    fn read_records(dir: &Path, ext: &str, magic: &[u8; 4], rec_bytes: usize) -> Vec<Vec<u8>> {
        let mut paths: Vec<PathBuf> = fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().is_some_and(|x| x == ext))
            .collect();
        paths.sort();
        let mut out = Vec::new();
        for p in paths {
            let raw = fs::read(&p).unwrap();
            assert!(raw.len() >= 16);
            assert_eq!(&raw[0..4], magic);
            let count = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
            let rb = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
            assert_eq!(rb, rec_bytes);
            assert_eq!(raw.len(), 16 + count * rec_bytes);
            for chunk in raw[16..].chunks_exact(rec_bytes) {
                out.push(chunk.to_vec());
            }
        }
        out
    }

    fn unpack_feats(feat_slice: &[u8], act_count: usize) -> (Vec<u16>, [f32; N_SCALARS]) {
        let mut act = Vec::with_capacity(act_count);
        for i in 0..act_count.min(MAX_ACTIVE) {
            let off = i * 2;
            act.push(u16::from_le_bytes([feat_slice[off], feat_slice[off + 1]]));
        }
        let scal_off = MAX_ACTIVE * 2;
        let mut sc = [0f32; N_SCALARS];
        for k in 0..N_SCALARS {
            let off = scal_off + k * 4;
            sc[k] = f32::from_le_bytes(feat_slice[off..off + 4].try_into().unwrap());
        }
        (act, sc)
    }

    #[test]
    fn lview_t1_outcomes_shutdown_flush_and_v1_v2_records() {
        assert_eq!(eval_lview_v2_opt(&HashLatticeEval), None);
        assert_eq!(eval_lview_v2_opt(&V2HashEval(false)), Some(false));
        assert_eq!(eval_lview_v2_opt(&V2HashEval(true)), Some(true));
        assert!(!eval_lview_v2(&V2HashEval(false)));
        assert!(eval_lview_v2(&V2HashEval(true)));

        // Part 1: Deterministic Worker test covering:
        // - finished game (turn MAX_TURNS - 2 -> MAX_TURNS - 1 -> MAX_TURNS adjudication)
        // - unfinished game at worker shutdown (flushed with outcome == 0 and prior == 0.0, zero dropped)
        // - counterfactual interior t1 node (t1_min_visits = 1, written with outcome == 0)
        // - V1 bit-zero guarantee on all 8 repurposed channels
        let td1 = tempdir().unwrap();
        let mut cfg1 = base_cfg(td1.path().to_path_buf());
        cfg1.t1_min_visits = 1;
        cfg1.chunk_records = 2;
        let t1_dir = cfg1.out.join("t1");
        let t2_dir = cfg1.out.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        fs::create_dir_all(cfg1.out.join("t1e")).unwrap();
        let c1 = GenCounters::default();
        let mut wk = make_worker(&cfg1, 6, false, 0, &t1_dir, &t2_dir, &c1);

        // Finished 2-turn game (salt = 1001): bid = 6 gives non-draw nw diff or valid outcome at MAX_TURNS.
        let mut real_done = MinionsState::with_bid(6);
        real_done.turn = MAX_TURNS - 2;
        real_done.prime_nw_hist();
        let mut st = StepState::begin(&real_done, 1001);
        let mut root_turns_done = 0usize;
        loop {
            let mut t1 = Tier1::new(st.clone(), cfg1.t1.clone());
            t1.run(&HashLatticeEval, 8).unwrap();
            wk.record_turn(&mut t1).unwrap();
            root_turns_done += 1;
            let ch = &t1.nodes[t1.nodes[0].children[0] as usize];
            if ch.terminal.is_some() || ch.state.is_terminal() {
                let last = ch.state.clone();
                let v = ch.terminal.unwrap_or_else(|| last.terminal_value());
                let (winner, end_turn) = terminal_winner_turn(Some(&st), &last, Some(v));
                assert!(matches!(winner, 1..=3));
                assert_eq!(end_turn, MAX_TURNS);
                wk.finish_lv_t1(1001, winner, end_turn).unwrap();
                break;
            }
            st = ch.state.clone();
        }
        assert_eq!(root_turns_done, 2);

        // Unfinished game (salt = 2002): 2 searched turns buffered, then worker shuts down before game ends.
        let mut real_cut = MinionsState::with_bid(3);
        real_cut.turn = 2;
        real_cut.prime_nw_hist();
        let mut st_cut = StepState::begin(&real_cut, 2002);
        for _ in 0..2 {
            let mut t1 = Tier1::new(st_cut.clone(), cfg1.t1.clone());
            t1.run(&HashLatticeEval, 8).unwrap();
            wk.record_turn(&mut t1).unwrap();
            st_cut = t1.nodes[t1.nodes[0].children[0] as usize].state.clone();
            assert!(!st_cut.is_terminal());
        }
        wk.flush_unfinished_lv_t1().unwrap();
        wk.t1w.flush().unwrap();
        wk.t1e.flush().unwrap();

        let expected_t1 = c1.t1_records.load(Relaxed) as usize;
        let recs1 = read_records(&t1_dir, "bin", b"MSTP", REC_BYTES);
        assert_eq!(
            recs1.len(),
            expected_t1,
            "every buffered and interior t1 record must be flushed without loss"
        );

        let mut finished_recs = Vec::new();
        let mut unknown_recs = 0usize;
        for r in &recs1 {
            let act_n = r[0] as usize;
            let prior = f32::from_le_bytes(r[8..12].try_into().unwrap());
            let turn = u16::from_le_bytes([r[12], r[13]]);
            let code = u16::from_le_bytes([r[OUTCOME_AT], r[OUTCOME_AT + 1]]);
            let (act, sc) = unpack_feats(&r[16..], act_n);
            for idx in act {
                assert_ne!(idx as usize / NUM_CELLS, LV_SPAWN_SKIP);
            }
            for k in [3, 6, 8, 11, 13, 14, 15] {
                assert_eq!(sc[k].to_bits(), 0f32.to_bits());
            }
            if code & 3 != 0 {
                assert!(matches!(code & 3, 1..=3));
                assert_eq!(prior, outcome_z(code));
                finished_recs.push((turn, code, prior));
            } else {
                assert_eq!(code, 0);
                assert_eq!(prior.to_bits(), 0f32.to_bits());
                unknown_recs += 1;
            }
        }
        assert_eq!(finished_recs.len(), 2);
        assert!(
            unknown_recs >= 2,
            "unfinished game's 2 root turns (plus any interior turns) must flush with outcome == 0"
        );
        assert_eq!(finished_recs[0].0 + 1, finished_recs[1].0);
        assert_eq!(finished_recs[0].1 >> 2, 2);
        assert_eq!(finished_recs[1].1 >> 2, 1);
        assert!((finished_recs[0].2 + finished_recs[1].2 - 1.0).abs() < 1e-6);

        // Part 2: End-to-end `generate` with V2HashEval(true) verifying per-model V2 propagation
        // across t1/, t2/, and t1e/ plus real game outcome stamping.
        let td2 = tempdir().unwrap();
        let pool_path = td2.path().join("pool.bin");
        let pool_states: Vec<StepState> = (0u64..4)
            .map(|k| {
                let mut s = MinionsState::with_bid(6);
                s.turn = MAX_TURNS - 2;
                s.prime_nw_hist();
                StepState::begin(&s, 5000 + k)
            })
            .collect();
        save_pool(&pool_path, &pool_states).unwrap();
        let mut cfg2 = base_cfg(td2.path().to_path_buf());
        cfg2.from_start = false;
        cfg2.pool = Some(pool_path);
        cfg2.target_t1 = 4;
        generate(&cfg2, Arc::new(V2HashEval(true))).unwrap();

        let t1_v2 = read_records(&cfg2.out.join("t1"), "bin", b"MSTP", REC_BYTES);
        let t2_v2 = read_records(&cfg2.out.join("t2"), "bin", b"MLT2", T2_REC_BYTES);
        let t1e_v2 = read_records(&cfg2.out.join("t1e"), "bin", b"MLTE", E_REC_BYTES);
        assert!(t1_v2.len() >= 4);
        assert!(!t2_v2.is_empty());
        assert!(!t1e_v2.is_empty());
        assert!(
            t1_v2
                .iter()
                .any(|r| u16::from_le_bytes([r[OUTCOME_AT], r[OUTCOME_AT + 1]]) & 3 != 0),
            "end-to-end generate must stamp finished games with non-zero outcome_code"
        );
        // Verify V2 tactical scalars (sc[6] / sc[8] necro escape or sc[3] nw diff) appear in t1/, t2/, and t1e/.
        assert!(t1_v2.iter().any(|r| {
            let (_, sc) = unpack_feats(&r[16..], r[0] as usize);
            sc[3] != 0.0 || sc[6] != 0.0 || sc[8] != 0.0 || sc[11] != 0.0
        }));
        let half_feat = MAX_ACTIVE * 2 + N_SCALARS * 4;
        assert!(t2_v2.iter().any(|r| {
            let (_, rsc) = unpack_feats(&r[16..16 + half_feat], r[0] as usize);
            let (_, nsc) = unpack_feats(&r[16 + half_feat..], r[1] as usize);
            (nsc[13] == 1.0 || nsc[14] == 1.0 || r[2] == 0)
                && (rsc[3] != 0.0 || rsc[6] != 0.0 || rsc[8] != 0.0)
        }));
        assert!(t1e_v2.iter().any(|r| {
            let (_, sc) = unpack_feats(&r[20..], r[1] as usize);
            sc[3] != 0.0 || sc[6] != 0.0 || sc[8] != 0.0 || sc[11] != 0.0
        }));
    }

    #[test]
    fn rooted_min_per_kid_with_zero_n_and_spawn_buy_eval() {
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.t1.t2_spawn_buy_eval = true;
        cfg.rooted_frac = 1.0;
        cfg.rooted.n = 0;
        cfg.rooted.min_per_kid = 4;
        cfg.rooted.inflight = 2;
        cfg.target_t1 = 2;

        // Direct check on `next_rooted` and `anchor_task` propagation of `spawn_inherit_buy_eval`.
        let t1_dir = cfg.out.join("t1");
        let t2_dir = cfg.out.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        let c = GenCounters::default();
        let start = StepState::begin(&MinionsState::with_bid(3), 77);
        let q = Mutex::new(vec![RootedGroup {
            start: start.clone(),
            keys: vec![(Key::default(), None, None, None, None)],
            stages: vec![start.stage],
            trunk: None,
            witness: None,
        }]);
        let mut wk = make_worker(&cfg, 3, true, 0, &t1_dir, &t2_dir, &c);
        wk.rooted_q = Some(&q);
        match wk.next_rooted().unwrap().expect("queued root") {
            Task::Rooted { lat, .. } => assert!(lat.spawn_inherit_buy_eval),
            _ => panic!("expected Task::Rooted"),
        }
        let mut t1 = Tier1::new(start, cfg.t1.clone());
        t1.run(&HashLatticeEval, 6).unwrap();
        let pick = t1.nodes[0].children[0];
        if let Some(Task::Anchor { lat, .. }) = wk.anchor_task(&mut t1, pick).unwrap() {
            assert!(lat.spawn_inherit_buy_eval);
        }

        // End-to-end `generate` + `rooted_phase` with `--rooted-min 4 --rooted-n 0` (`tau=0` so MLTK `n` is raw returns).
        // Keep `nodes_max` above `budget` (default `ROOTED_NODES_MAX = 16_384` undercuts `budget = 24_000`)
        // and cap game depth (`turn_cap = 8`) so the 500ms coordinator poll never drifts into deep
        // late-game boards that abandon mid-way through `min_per_kid = 4` (emitting partial `kn = 3`).
        let td_e2e = tempdir().unwrap();
        let mut cfg_e2e = cfg;
        cfg_e2e.out = td_e2e.path().to_path_buf();
        cfg_e2e.turn_cap = 8;
        cfg_e2e.rooted.tau = 0.0;
        cfg_e2e.rooted.budget = 64_000;
        cfg_e2e.rooted.nodes_max = 131_072;
        cfg_e2e.rooted_per_t1 = 2.0;
        generate(&cfg_e2e, Arc::new(V2HashEval(true))).unwrap();

        let t2_recs = read_records(&cfg_e2e.out.join("t2"), "bin", b"MLT2", T2_REC_BYTES);
        let kids_recs = read_records(&cfg_e2e.out.join("t2"), "kids", b"MLTK", T2_KID_BYTES);
        assert!(!t2_recs.is_empty(), "rooted phase with n=0, min_per_kid=4 must write t2 records");
        let total_kids: usize = t2_recs
            .iter()
            .map(|r| u16::from_le_bytes([r[4], r[5]]) as usize)
            .sum();
        assert_eq!(kids_recs.len(), total_kids);
        let mut with_target = 0usize;
        for r in &t2_recs {
            let n = f32::from_le_bytes(r[8..12].try_into().unwrap());
            let q = f32::from_le_bytes(r[12..16].try_into().unwrap());
            assert!(n.is_finite() && n >= 4.0);
            assert!(q.is_finite());
        }
        for k in &kids_recs {
            let kn = f32::from_le_bytes(k[4..8].try_into().unwrap());
            let kq = f32::from_le_bytes(k[8..12].try_into().unwrap());
            assert!(kn.is_finite() && kq.is_finite());
            if kq >= 0.0 {
                with_target += 1;
                assert!(
                    kn >= 4.0,
                    "live kid target must come from >=4 equal-budget returns (got kn={kn}, kq={kq})"
                );
            }
        }
        assert!(with_target >= 2);
    }

    #[test]
    fn rooted_grouping_trunk_reuse_and_flags() {
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.workers = 2;
        cfg.rooted_tasks = 4;
        cfg.t1.t2_spawn_buy_eval = true;
        cfg.t1.t2_keep_taken_returns = true;
        cfg.t1.canon_spawns = true;
        cfg.t1.frac_visits = 2;
        cfg.t1.backup_p = 16.0;
        let t1_dir = cfg.out.join("t1");
        let t2_dir = cfg.out.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        let c = GenCounters::default();
        let start = StepState::begin(&MinionsState::with_bid(3), 77);
        let pool = RootedPool::new(
            vec![RootedGroup {
                start: start.clone(),
                keys: vec![(Key::default(), None, None, None, None); 4],
                stages: Vec::new(),
                trunk: None,
                witness: None,
            }],
            4,
        );
        let mut wk = make_worker(&cfg, 3, true, 0, &t1_dir, &t2_dir, &c);
        wk.rooted_pool = Some(&pool);
        assert!(
            wk.t1_params().wants_energy_at(0),
            "latgen self-play must keep root fv=2 energy for t1/t1e targets"
        );
        assert!(
            !cfg.t1.wants_energy_at(0),
            "default match T1Params must skip root fv=2 energy under bp > 0"
        );

        let (mut lat1, mut gk1, gw1) = match wk.next_rooted().unwrap().expect("first rooted task") {
            Task::Rooted {
                lat,
                group_keys,
                group_witness,
                ..
            } => (lat, group_keys, group_witness),
            _ => panic!("expected Task::Rooted"),
        };
        assert!(lat1.spawn_inherit_buy_eval);
        assert!(lat1.keep_taken_returns);
        assert!(lat1.canon_spawns);
        assert_eq!(gk1.len(), 3);
        assert_eq!(pool.left(), 3);
        assert_eq!(pool.q_len(), 0);

        // Sequential same-slot continuation preserves `lat.trunk`.
        let fake_trunk: Arc<[f16]> = Arc::from([f16::from_f32(1.0); 4]);
        lat1.trunk = Some(fake_trunk.clone());
        let task2 = wk
            .next_rooted_after(&mut lat1, &mut gk1, gw1)
            .unwrap()
            .expect("second rooted task in same group");
        assert_eq!(pool.left(), 2);
        let mut tasks = vec![task2];
        if let Task::Rooted {
            lat, group_keys, ..
        } = &tasks[0]
        {
            assert_eq!(group_keys.len(), 2);
            assert!(
                lat.trunk
                    .as_ref()
                    .is_some_and(|t| Arc::ptr_eq(t, &fake_trunk)),
                "next_rooted_after must reuse lat.trunk across keys of the same turn start"
            );
            assert!(lat.canon_spawns && lat.keep_taken_returns);
        } else {
            panic!("expected Task::Rooted");
        }

        // Tail donation splits remaining keys into the shared pool preserving `lat.trunk`
        // so a second worker can steal them with zero duplicate Tier-1 trunk evaluations.
        wk.donate_rooted_tail(&mut tasks);
        assert_eq!(pool.q_len(), 2);
        assert_eq!(pool.left(), 2);
        let mut wk2 = make_worker(&cfg, 3, true, 1, &t1_dir, &t2_dir, &c);
        wk2.rooted_pool = Some(&pool);
        for _ in 0..2 {
            match wk2.next_rooted().unwrap().expect("stolen rooted task") {
                Task::Rooted {
                    lat, group_keys, ..
                } => {
                    assert!(group_keys.is_empty());
                    assert!(
                        lat.trunk
                            .as_ref()
                            .is_some_and(|t| Arc::ptr_eq(t, &fake_trunk)),
                        "stolen tail group must inherit precomputed lat.trunk"
                    );
                }
                _ => panic!("expected Task::Rooted"),
            }
        }
        assert_eq!(pool.q_len(), 0);
        assert_eq!(pool.left(), 0);
    }

    /// Multi-worker `rooted_phase` tail work-stealing: a single turn-start group of 6 keys
    /// queued for 2 workers × 2 tasks drains cleanly across workers while reusing the computed
    /// Tier-1 `Trunk` (at most 1 trunk-less expansion batch for the entire group).
    #[test]
    fn rooted_pool_tail_steal_multiworker() {
        struct TrunkReuseEval {
            trunk: Arc<[f16]>,
            missing_trunk: AtomicUsize,
            reused_trunk: AtomicUsize,
        }
        impl LatticeEval for TrunkReuseEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let (mut outs, vals) = HashLatticeEval.both(reqs, states)?;
                for (r, o) in reqs.iter().zip(outs.iter_mut()) {
                    if let Some(t) = r.trunk.as_ref() {
                        assert!(Arc::ptr_eq(t, &self.trunk));
                        self.reused_trunk.fetch_add(1, Relaxed);
                    } else {
                        self.missing_trunk.fetch_add(1, Relaxed);
                    }
                    o.trunk = Some(self.trunk.clone());
                }
                Ok((outs, vals))
            }
        }

        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.workers = 2;
        cfg.rooted_tasks = 2;
        cfg.rooted.n = 4;
        cfg.rooted.min_per_kid = 1;
        cfg.rooted.inflight = 1;
        let t1_dir = cfg.out.join("t1");
        let t2_dir = cfg.out.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();

        let start = StepState::begin(&MinionsState::with_bid(3), 91);
        let stage = start.stage;
        let q = Mutex::new(vec![RootedGroup {
            start,
            keys: vec![(Key::default(), None, None, None, None); 6],
            stages: vec![stage; 6],
            trunk: None,
            witness: None,
        }]);
        let eval = Arc::new(TrunkReuseEval {
            trunk: Arc::from([f16::from_f32(0.5); 8]),
            missing_trunk: AtomicUsize::new(0),
            reused_trunk: AtomicUsize::new(0),
        });
        let c = GenCounters::default();
        rooted_phase(&cfg, 3, true, eval.clone(), &c, &q, &t1_dir, &t2_dir).unwrap();

        assert_eq!(c.rooted_done.load(Relaxed), 6);
        // Only the very first expansion of key #1 lacks `lat.trunk`; all subsequent expansions
        // on key #1 AND all 5 donated/stolen keys inherit `lat.trunk`.
        assert_eq!(
            eval.missing_trunk.load(Relaxed),
            1,
            "all stolen keys must reuse the single computed Tier-1 trunk (missing={}, reused={})",
            eval.missing_trunk.load(Relaxed),
            eval.reused_trunk.load(Relaxed)
        );
        assert!(eval.reused_trunk.load(Relaxed) > 0);
    }

    #[test]
    fn rooted_pool_worker_error_and_panic_abort_cleanly_without_deadlock() {
        // 1. Unit check: RootedKeysGuard and RootedPhaseGroups decrement `pool.left` accurately
        //    and set `pool.is_aborted()` on panic/early drop while holding `N` undonated keys.
        let start = StepState::begin(&MinionsState::with_bid(3), 101);
        let dummy_keys = vec![(Key::default(), None, None, None, None); 7];
        let pool = RootedPool::new(
            vec![RootedGroup {
                start: start.clone(),
                keys: dummy_keys.clone(),
                stages: Vec::new(),
                trunk: None,
                witness: None,
            }],
            7,
        );
        assert_eq!(pool.left(), 7);
        assert!(!pool.is_aborted());
        let grp = pool.pop().expect("group present");
        assert_eq!(pool.q_len(), 0);
        assert_eq!(pool.left(), 7);
        let panic_res = catch_unwind(AssertUnwindSafe(|| {
            let mut kg = RootedKeysGuard::new(grp.keys, Some(&pool));
            let _ = kg.pop();
            pool.dec_left();
            let rem = kg.into_inner();
            assert_eq!(rem.len(), 6);
            let mut phase = RootedPhaseGroups::new(1, Some(&pool));
            let lat = Lattice::new(start.clone()).unwrap();
            let now = Instant::now();
            phase.groups[0].tasks.push(Task::Rooted {
                lat,
                r: Rooted::new(0),
                tw: None,
                group_keys: rem,
                group_witness: None,
                started_at: now,
                last_progress_at: now,
                last_progress: (0, 0),
                active_ns: 0,
            });
            panic!("simulated rooted worker panic holding 6 undonated keys");
        }));
        assert!(panic_res.is_err(), "simulated panic must unwind");
        assert!(
            pool.is_aborted(),
            "RootedPhaseGroups drop on panic must set pool.aborted"
        );
        assert_eq!(
            pool.left(),
            0,
            "RootedPhaseGroups drop must decrement pool.left for all 6 held undonated keys"
        );

        // 2. Multi-worker integration check: worker 0 pops a multi-key group (leaving q_len == 0
        //    and holding undonated group_keys) then fails with an eval `Err` while worker 1 is
        //    idling on `pool.left() > 0`. `rooted_phase` must exit promptly and surface the `Err`
        //    with zero deadlock!
        struct FailAfterOneEval {
            calls: AtomicUsize,
        }
        impl LatticeEval for FailAfterOneEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let n = self.calls.fetch_add(1, Relaxed);
                if n >= 1 {
                    return Err(anyhow!("injected eval failure after 1 call"));
                }
                HashLatticeEval.both(reqs, states)
            }
        }

        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.workers = 2;
        cfg.rooted_tasks = 2;
        cfg.rooted.n = 4;
        cfg.rooted.min_per_kid = 1;
        cfg.rooted.inflight = 1;
        let t1_dir = cfg.out.join("t1");
        let t2_dir = cfg.out.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();

        let stage = start.stage;
        // Single turn-start group of 8 keys so 1 worker pops the entire group (`q_len == 0`,
        // holding 7 undonated `group_keys`) while the peer worker waits on `pool.left() > 0`.
        let q = Mutex::new(vec![RootedGroup {
            start,
            keys: vec![(Key::default(), None, None, None, None); 8],
            stages: vec![stage; 8],
            trunk: None,
            witness: None,
        }]);
        let eval = Arc::new(FailAfterOneEval {
            calls: AtomicUsize::new(0),
        });
        let c = GenCounters::default();
        let t0 = Instant::now();
        let res = rooted_phase(&cfg, 3, true, eval, &c, &q, &t1_dir, &t2_dir);
        assert!(
            res.is_err(),
            "injected eval error must be surfaced from rooted_phase"
        );
        let msg = format!("{:#}", res.unwrap_err());
        assert!(
            msg.contains("injected eval failure"),
            "unexpected error message: {msg}"
        );
        assert!(
            t0.elapsed() < Duration::from_secs(10),
            "peer worker must wake and exit promptly without deadlocking (elapsed {:?})",
            t0.elapsed()
        );
    }

    #[test]
    fn t1_target_stop_aborts_inflight_without_partial_records_and_hands_off_to_t2() {
        // 1. Direct unit check: once `stop` triggers mid-search (`!want_drain`), `submit_round`
        //    stops immediately with 0 GPU requests and emits 0 partial T1 records.
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.n1 = 20;
        cfg.target_t1 = 2;
        cfg.drain_games = false;
        cfg.t1_final = false;
        let t1_dir = cfg.out.join("t1");
        let t2_dir = cfg.out.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        create_dir_all(cfg.out.join("t1e")).unwrap();

        let c = GenCounters::default();
        let stop = Arc::new(AtomicBool::new(false));
        let mut wk = make_worker(&cfg, 3, true, 0, &t1_dir, &t2_dir, &c);
        wk.stop = Some(stop.clone());
        wk.in_t1_run = true;
        let st = StepState::begin(&MinionsState::with_bid(3), 501);
        let mut tasks = vec![wk.search(st, None)];
        let mut deferred = Vec::new();
        // Run 1 round so the search is genuinely in-flight (started > 0, not finished).
        let f0 = wk
            .submit_round(&mut tasks, &mut deferred, &HashLatticeEval)
            .unwrap();
        wk.feed(&mut tasks, f0).unwrap();
        assert_eq!(c.t1_records.load(Relaxed), 0);

        // Now flip `stop = true`: the next `submit_round` must stop immediately with 0 evals
        // and emit 0 partial records.
        stop.store(true, Relaxed);
        let eval_calls = Arc::new(AtomicUsize::new(0));
        struct CountingEval(Arc<AtomicUsize>);
        impl LatticeEval for CountingEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                self.0.fetch_add(1, Relaxed);
                HashLatticeEval.both(reqs, states)
            }
        }
        let ceval = CountingEval(eval_calls.clone());
        let f1 = wk.submit_round(&mut tasks, &mut deferred, &ceval).unwrap();
        assert_eq!(
            eval_calls.load(Relaxed),
            0,
            "stopped !want_drain worker must not submit new GPU evals"
        );
        assert!(f1.ex_idx.is_empty() && f1.val_idx.is_empty());
        assert_eq!(
            c.t1_records.load(Relaxed),
            0,
            "stopping mid-turn must never emit a partial T1 record"
        );
        wk.in_t1_run = false;

        // 2. End-to-end T1 -> Rooted T2 handoff: `generate()` with `target_t1 = 2`, 2 workers,
        //    `drain_games = false`, `rooted_frac = 1.0`, `rooted_per_t1 = 1`.
        let td2 = tempdir().unwrap();
        let mut cfg2 = base_cfg(td2.path().to_path_buf());
        cfg2.workers = 2;
        cfg2.games = 2;
        cfg2.n1 = 6;
        cfg2.target_t1 = 2;
        cfg2.drain_games = false;
        cfg2.t1_final = false;
        cfg2.rooted_frac = 1.0;
        cfg2.rooted_per_t1 = 1.0;
        cfg2.rooted_tasks = 2;
        cfg2.rooted.n = 4;
        cfg2.rooted.min_per_kid = 1;
        cfg2.rooted.inflight = 1;
        let eval: Arc<dyn LatticeEval> = Arc::new(V2HashEval(true));
        generate(&cfg2, eval).unwrap();
        // Verify every T1 chunk file has exact header + whole-record byte length (0 truncated records).
        let mut total_t1_recs = 0usize;
        for entry in read_dir(td2.path().join("t1")).unwrap() {
            let p = entry.unwrap().path();
            if p.extension().is_some_and(|e| e == "bin") {
                let bytes = fs_read(&p).unwrap();
                assert!(bytes.len() >= 16, "t1 chunk header missing");
                let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
                let rec_bytes = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
                assert_eq!(
                    bytes.len(),
                    16 + count * rec_bytes,
                    "t1 chunk {} must contain exact whole records (no partial writes)",
                    p.display()
                );
                total_t1_recs += count;
            }
        }
        assert!(
            total_t1_recs >= 2,
            "T1 must reach target_t1 with whole records (got {total_t1_recs})"
        );
        // Verify Rooted T2 ran cleanly after early T1 stop and emitted whole t2 records.
        let mut total_t2_recs = 0usize;
        for entry in read_dir(td2.path().join("t2")).unwrap() {
            let p = entry.unwrap().path();
            if p.extension().is_some_and(|e| e == "bin") {
                let bytes = fs_read(&p).unwrap();
                assert!(bytes.len() >= 16, "t2 chunk header missing");
                let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
                let rec_bytes = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
                assert_eq!(
                    bytes.len(),
                    16 + count * rec_bytes,
                    "t2 chunk {} must contain exact whole records",
                    p.display()
                );
                total_t2_recs += count;
            }
        }
        assert!(
            total_t2_recs > 0,
            "Rooted T2 must emit records after early T1 stop"
        );
    }

    #[test]
    fn keep_tree_record_turn_skips_kept_subtree_without_double_recording() {
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.t1_min_visits = 1;
        cfg.keep_tree = true;
        cfg.energy_min_visits = 0;
        let t1_dir = cfg.out.join("t1");
        let t2_dir = cfg.out.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        fs::create_dir_all(cfg.out.join("t1e")).unwrap();

        let st = StepState::begin(&MinionsState::with_bid(3), 777);
        let mut t1 = Tier1::new(st, cfg.t1.clone());
        t1.run(&HashLatticeEval, 24).unwrap();
        assert!(t1.nodes[0].children.len() >= 2);
        let pick = t1.nodes[0].children[0];

        // Count nodes in `pick`'s subtree that would otherwise qualify for interior t1 recording.
        let mut sub_qual = 0usize;
        let mut stack = vec![pick];
        while let Some(u) = stack.pop() {
            let nd = &t1.nodes[u as usize];
            if nd.n >= cfg.t1_min_visits && nd.terminal.is_none() && !nd.state.is_terminal() {
                sub_qual += 1;
            }
            for &c in &nd.children {
                stack.push(c);
            }
        }
        assert!(sub_qual >= 1);

        let c_all = GenCounters::default();
        let mut wk_all = make_worker(&cfg, 7, false, 0, &t1_dir, &t2_dir, &c_all);
        wk_all.record_turn_skip(&mut t1, None).unwrap();

        let c_skip = GenCounters::default();
        let mut wk_skip = make_worker(&cfg, 8, false, 0, &t1_dir, &t2_dir, &c_skip);
        wk_skip.record_turn_skip(&mut t1, Some(pick)).unwrap();

        assert_eq!(
            c_all.t1_records.load(Relaxed) - c_skip.t1_records.load(Relaxed),
            sub_qual as u64,
            "skip_subtree must omit exactly the kept subtree's qualifying interior records"
        );
        // Root record + root energy group must still be written once.
        assert_eq!(c_skip.turns.load(Relaxed), 1);
        assert!(c_skip.t1_records.load(Relaxed) >= 1);
    }

    /// `submit_round` resolves CPU-inherited spawn expansions in an inner loop without
    /// ever issuing an empty `eval.submit(&[], &[])`, strictly reducing GPU round-trips
    /// when `spawn_inherit` is enabled.
    #[test]
    fn submit_round_drains_cpu_spawn_inherit_and_skips_empty_submits() {
        struct CountingEval {
            submits: AtomicUsize,
            empty_submits: AtomicUsize,
        }
        impl LatticeEval for CountingEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                HashLatticeEval.both(reqs, states)
            }
            fn submit(&self, reqs: &[ExpandReq], states: &[&StepState]) -> Result<Pending> {
                self.submits.fetch_add(1, Relaxed);
                if reqs.is_empty() && states.is_empty() {
                    self.empty_submits.fetch_add(1, Relaxed);
                }
                Ok(Pending::ready(self.both(reqs, states)))
            }
        }

        let mut rng = ChaCha8Rng::seed_from_u64(5150);
        let pos = random_opening(10, 1.0884, &mut rng).0;
        for inflight in [1usize, 8] {
            let td = tempdir().unwrap();
            let mut cfg = base_cfg(td.path().to_path_buf());
            cfg.n1 = 64;
            cfg.inflight1 = inflight;
            cfg.t1.quick = true;
            cfg.t1.quick_visited_plain = true;
            cfg.t1.spawn_inherit = Some(true);
            let t1_dir = cfg.out.join("t1");
            let t2_dir = cfg.out.join("t2");
            fs::create_dir_all(&t1_dir).unwrap();
            fs::create_dir_all(&t2_dir).unwrap();
            fs::create_dir_all(cfg.out.join("t1e")).unwrap();
            let c = GenCounters::default();
            let mut wk = make_worker(&cfg, 1, false, 0, &t1_dir, &t2_dir, &c);
            wk.draining = true;
            let eval = CountingEval {
                submits: AtomicUsize::new(0),
                empty_submits: AtomicUsize::new(0),
            };
            let si0 = INHERIT_STATS.load(Relaxed);
            let st = StepState::begin(&pos, 77);
            let mut tasks = vec![wk.search(st, None)];
            let mut deferred = Vec::new();
            while !tasks.is_empty() && c.turns.load(Relaxed) == 0 {
                let f = wk.submit_round(&mut tasks, &mut deferred, &eval).unwrap();
                wk.feed(&mut tasks, f).unwrap();
            }
            let si_hits = INHERIT_STATS.load(Relaxed) - si0;
            let subs = eval.submits.load(Relaxed);
            let empties = eval.empty_submits.load(Relaxed);
            let rounds = c.rounds.load(Relaxed);
            assert!(
                si_hits > 0,
                "expected spawn-inherited CPU expansions at inflight={inflight}"
            );
            assert_eq!(
                empties, 0,
                "must never issue empty eval.submit (inflight={inflight}, si_hits={si_hits})"
            );
            assert_eq!(subs as u64, rounds);
        }
    }

    /// `backfill_t2` must handle lattices whose inner `StepState`s were evicted (rebuilding
    /// only the selected top-K nodes via `ensure_state`).
    #[test]
    fn backfill_t2_handles_evicted_inner_states() {
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.t2_backfill = 8;
        let t1_dir = cfg.out.join("t1");
        let t2_dir = cfg.out.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        fs::create_dir_all(cfg.out.join("t1e")).unwrap();
        fs::create_dir_all(cfg.out.join("t2b")).unwrap();
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 2, false, 0, &t1_dir, &t2_dir, &c);

        let st = StepState::begin(&MinionsState::with_bid(3), 404);
        let mut t1 = Tier1::new(st, cfg.t1.clone());
        t1.run(&HashLatticeEval, 32).unwrap();
        t1.lattice_mut(0).compact_cold();
        wk.backfill_t2(&mut t1).unwrap();
        assert!(c.t2_backfilled.load(Relaxed) > 0);
    }

    #[test]
    fn req_is_t1_respects_trunk_less_expand_flag() {
        let td = tempdir().unwrap();
        let cfg = base_cfg(td.path().to_path_buf());
        let t1_dir = cfg.out.join("t1");
        let t2_dir = cfg.out.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        fs::create_dir_all(cfg.out.join("t1e")).unwrap();
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, false, 0, &t1_dir, &t2_dir, &c);

        let st = StepState::begin(&MinionsState::with_bid(3), 505);
        let mut tasks = vec![wk.search(st, None)];
        // Materialize root lattice with no trunk.
        if let Task::Search { t1, .. } = &mut tasks[0] {
            t1.run(&HashLatticeEval, 2).unwrap();
            t1.lattice_mut(0).trunk = None;
        }
        let ex = Req::Expand { t1: 0, n: 0 };
        assert!(!req_is_t1(&tasks, 0, &ex, true, false));
        assert!(req_is_t1(&tasks, 0, &ex, true, true));
        // Task::Search with t1 == NONE must not defer; Task::Opening must never defer;
        // Task::Rooted without trunk MUST defer when `trunks == true` (and stop once trunk arrives).
        let none_ex = Req::Expand { t1: NONE, n: 0 };
        assert!(!req_is_t1(&tasks, 0, &none_ex, true, true));
        let st_open = StepState::begin(&MinionsState::with_bid(3), 506);
        let lat_open = Lattice::new(st_open.clone()).unwrap();
        let lat_rooted = Lattice::new(st_open).unwrap();
        tasks.push(Task::Opening {
            lat: lat_open,
            at: 0,
            left: 1,
            v: 0.5,
            even_bid: None,
        });
        let now = Instant::now();
        tasks.push(Task::Rooted {
            lat: lat_rooted,
            r: Rooted::new(0),
            tw: None,
            group_keys: Vec::new(),
            group_witness: None,
            started_at: now,
            last_progress_at: now,
            last_progress: (0, 0),
            active_ns: 0,
        });
        assert!(!req_is_t1(&tasks, 1, &none_ex, true, true));
        assert!(!req_is_t1(&tasks, 2, &none_ex, true, false));
        assert!(req_is_t1(&tasks, 2, &none_ex, true, true));
        if let Task::Rooted { lat, .. } = &mut tasks[2] {
            lat.trunk = Some(Arc::from([f16::from_f32(0.0); 4]));
        }
        assert!(!req_is_t1(&tasks, 2, &none_ex, true, true));
        if let Task::Search { t1, .. } = &mut tasks[0] {
            t1.lattice_mut(0).trunk = Some(Arc::from([f16::from_f32(0.0); 4]));
        }
        assert!(!req_is_t1(&tasks, 0, &ex, true, true));
    }

    /// Root `temp1` tail truncation (`pick_root_child` / `--temp1-min-frac`):
    /// - `min_frac == 0.0` is bit-identical to `noisy_pick` (incl. Dirichlet noise).
    /// - `min_frac > 0.0` strictly zeroes selection probability of tail kids `< min_frac * max_v`
    ///   even when `dir1_frac > 0.0`.
    /// - `min_frac >= 1.0` keeps all tied-max kids cleanly without emptying/panicking.
    #[test]
    fn temp1_min_frac_tail_truncation() {
        let visits = [1000.0, 200.0, 50.0, 49.0, 10.0, 1.0];

        // 1. Default-off (0.0) bit-identical to noisy_pick.
        let mut r1 = ChaCha8Rng::seed_from_u64(9001);
        let mut r2 = ChaCha8Rng::seed_from_u64(9001);
        for _ in 0..200 {
            let a = pick_root_child(&visits, 0.5, 0.0, 0.3, 0.25, &mut r1);
            let b = noisy_pick(&visits, 0.5, 0.3, 0.25, &mut r2);
            assert_eq!(a, b);
        }

        // 2. min_frac = 0.05 (threshold = 50.0) with temp1 = 1.0 + dir1_frac = 0.25:
        //    indices 3, 4, 5 (< 50.0) must NEVER be sampled; 0, 1, 2 (>= 50.0) all sampled.
        let mut counts = [0usize; 6];
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        for _ in 0..2000 {
            let i = pick_root_child(&visits, 1.0, 0.05, 0.3, 0.25, &mut rng);
            counts[i] += 1;
        }
        assert_eq!(counts[3], 0, "tail kid 49 < 50 must never be picked");
        assert_eq!(counts[4], 0, "tail kid 10 < 50 must never be picked");
        assert_eq!(counts[5], 0, "tail kid 1 < 50 must never be picked");
        assert!(counts[0] > 0 && counts[1] > 0 && counts[2] > 0);

        // 3. Extreme min_frac >= 1.0 on tied max kids: always keeps tied-max set, never panics.
        let tied = [100.0, 100.0, 99.0, 1.0];
        let mut tcounts = [0usize; 4];
        for mf in [1.0f32, 2.0f32] {
            for _ in 0..200 {
                let i = pick_root_child(&tied, 1.0, mf, 0.3, 0.25, &mut rng);
                tcounts[i] += 1;
            }
        }
        assert_eq!(tcounts[2], 0);
        assert_eq!(tcounts[3], 0);
        assert!(tcounts[0] > 0 && tcounts[1] > 0);
    }

    /// KataGo Playout-Cap Randomization (PCR):
    /// - Deterministic `pcr_draw_full` per `(seed, salt, turn, flipped)` and `pcr_prob = 1.0/0.0`.
    /// - Full turns record `t1` + `t1e` + `rooted_q`, fast turns advance the game without
    ///   recording `t1`/`t1e`/`rooted_q` or incrementing `t1_records`.
    /// - Real game outcomes are patched onto recorded full turns even when the game ends
    ///   on a fast turn!
    /// - `--keep-tree` across Full -> Fast -> Full transitions never double-records nodes
    ///   and never corrupts `t1_min_visits` or full-turn visit counts.
    #[test]
    fn pcr_full_vs_fast_outcomes_and_keep_tree() {
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.n1 = 20;
        cfg.pcr_n1 = 6;
        cfg.pcr_prob = 0.5;
        cfg.keep_tree = true;
        cfg.t1_min_visits = 8;
        cfg.rooted_frac = 1.0;
        cfg.lview = true;
        cfg.chunk_records = 64;
        cfg.t1.pw_c = 4.0;
        let t1_dir = cfg.out.join("t1");
        let t2_dir = cfg.out.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        fs::create_dir_all(cfg.out.join("t1e")).unwrap();

        let rooted_q: Mutex<Vec<RootedGroup>> = Mutex::new(Vec::new());
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 9, false, 0, &t1_dir, &t2_dir, &c);
        wk.rooted_q = Some(&rooted_q);
        wk.draining = true;

        // 1. Determinism check on pcr_draw_full.
        let base_pos = MinionsState::with_bid(6);
        let st_a = StepState::begin(&base_pos, 777);
        assert_eq!(wk.pcr_draw_full(&st_a), wk.pcr_draw_full(&st_a));
        let mut full_cnt = 0usize;
        for s in 0..100u64 {
            let st_i = StepState::begin(&base_pos, s);
            if wk.pcr_draw_full(&st_i) {
                full_cnt += 1;
            }
        }
        assert!(
            (25..=75).contains(&full_cnt),
            "pcr_prob=0.5 should split full/fast roughly evenly (got {full_cnt}/100)"
        );

        // 2. Game ending on a FAST turn after a FULL turn:
        //    Turn MAX_TURNS - 2 is FULL (recorded into lv_t1_pending[salt]),
        //    Turn MAX_TURNS - 1 is FAST (skipped from t1/t1e/rooted_q, but ends game and
        //    MUST stamp the real outcome onto Turn MAX_TURNS - 2!).
        let mut end_pos = MinionsState::with_bid(6);
        end_pos.turn = MAX_TURNS - 2;
        end_pos.prime_nw_hist();
        let st_full = StepState::begin(&end_pos, 3001);
        let mut t1_full = Tier1::new(st_full, cfg.t1.clone());
        t1_full.run(&HashLatticeEval, cfg.n1).unwrap();
        let rq_before = rooted_q.lock().unwrap().len();
        let next = wk.finish_turn(&mut t1_full, true).unwrap();
        let rq_after_full = rooted_q.lock().unwrap().len();
        assert_eq!(c.turns.load(Relaxed), 1);
        assert_eq!(c.pcr_fast_turns.load(Relaxed), 0);
        assert!(
            rq_after_full > rq_before,
            "full turn must queue rooted_q path nodes"
        );
        assert!(
            wk.lv_t1_pending.contains_key(&3001),
            "full turn root must wait in lv_t1_pending for real game outcome"
        );
        let Next::Replace(mut next_tasks) = next else {
            panic!("expected Next::Replace from finish_turn");
        };
        assert_eq!(next_tasks.len(), 1);
        let Task::Search {
            t1: mut t1_fast,
            started,
            ..
        } = next_tasks.pop().unwrap()
        else {
            panic!("expected kept Task::Search");
        };
        let extra = cfg.pcr_n1.saturating_sub(started);
        if extra > 0 {
            t1_fast.run(&HashLatticeEval, extra).unwrap();
        }
        // Without keep_tree interior rescue, a fast turn records 0 t1/t1e/rooted_q;
        // with keep_tree=true, pruned interior nodes (i > 0) with n >= t1_min_visits
        // from the prior full turn are rescued once while fast root (i == 0) is never recorded.
        let t1_recs_before_fast = c.t1_records.load(Relaxed);
        let e_recs_before_fast = c.energy_groups.load(Relaxed);
        let expected_fast_int: u64 = t1_fast
            .nodes
            .iter()
            .skip(1)
            .filter(|nd| {
                nd.n >= cfg.t1_min_visits && nd.terminal.is_none() && !nd.state.is_terminal()
            })
            .count() as u64;
        let _ = wk.finish_turn(&mut t1_fast, false).unwrap();
        assert_eq!(c.pcr_fast_turns.load(Relaxed), 1);
        assert_eq!(
            c.turns.load(Relaxed),
            1,
            "fast turn must not increment full turns"
        );
        assert_eq!(
            c.t1_records.load(Relaxed),
            t1_recs_before_fast + expected_fast_int,
            "fast turn must record ONLY rescued pruned interior nodes (never fast root)"
        );
        assert_eq!(
            c.energy_groups.load(Relaxed),
            e_recs_before_fast,
            "fast turn with energy_min_visits=0 must not record t1e energy groups"
        );
        assert_eq!(
            rooted_q.lock().unwrap().len(),
            rq_after_full,
            "fast turn must not queue rooted_q path nodes"
        );
        assert!(
            !wk.lv_t1_pending.contains_key(&3001),
            "ending on a fast turn must still flush & patch lv_t1_pending for the game"
        );
        assert_eq!(
            c.t1_outcomes_labeled.load(Relaxed),
            1,
            "full turn from game ending on fast turn must receive a real outcome label"
        );

        // 3. Full -> Fast -> Full under --keep-tree + empty-children reroot guard:
        //    - Rescues pruned interior nodes (n >= t1_min_visits) on the Fast turn with 0 duplicates.
        //    - If a kept child abandoned widening (children.is_empty(), widen_done = true) while
        //      holding n >= pcr_n1 + 1 backup visits, reroot resets widen_done = false & started = 0.
        let mut mid_pos = MinionsState::with_bid(6);
        mid_pos.turn = 4;
        mid_pos.prime_nw_hist();
        let st_mid = StepState::begin(&mid_pos, 4002);
        let mut cur_t1 = Tier1::new(st_mid, cfg.t1.clone());
        let mut cur_started = 0u32;
        let mut fast_rescued = 0u64;
        for (step_idx, &is_full) in [true, false, true].iter().enumerate() {
            let budget = if is_full { cfg.n1 } else { cfg.pcr_n1 };
            let need = budget.saturating_sub(cur_started);
            if need > 0 {
                cur_t1.run(&HashLatticeEval, need).unwrap();
            }
            if step_idx == 1 {
                // Ensure a non-picked interior child has n >= t1_min_visits to verify rescue.
                if let Some(&c_int) = cur_t1.nodes[0].children.last() {
                    cur_t1.nodes[c_int as usize].n =
                        cur_t1.nodes[c_int as usize].n.max(cfg.t1_min_visits);
                }
            }
            let r_before = c.t1_records.load(Relaxed);
            let Next::Replace(mut nt) = wk.finish_turn(&mut cur_t1, is_full).unwrap() else {
                panic!("expected Next::Replace at step {step_idx}");
            };
            if step_idx == 1 {
                fast_rescued = c.t1_records.load(Relaxed) - r_before;
            }
            if step_idx < 2 {
                let Task::Search {
                    t1: nxt_t1,
                    started: nxt_started,
                    ..
                } = nt.pop().unwrap()
                else {
                    panic!("expected kept Task::Search at step {step_idx}");
                };
                cur_t1 = nxt_t1;
                cur_started = nxt_started;
            }
        }
        assert!(
            fast_rescued >= 1 || cur_t1.nodes[0].children.len() <= 1,
            "expected --keep-tree fast turn to rescue pruned interior node(s) with n >= t1_min_visits"
        );

        // 3b. Empty-children reroot guard (Carbon #388 P2):
        let mut guard_pos = MinionsState::with_bid(6);
        guard_pos.turn = 8;
        guard_pos.prime_nw_hist();
        let mut guard_t1 = Tier1::new(StepState::begin(&guard_pos, 4003), cfg.t1.clone());
        guard_t1.run(&HashLatticeEval, cfg.n1).unwrap();
        // Force every depth-1 child to have 0 grandchildren, widen_done = true, and n >= pcr_n1 + 2.
        for &ch in &guard_t1.nodes[0].children.clone() {
            let cn = &mut guard_t1.nodes[ch as usize];
            cn.children.clear();
            cn.widen_done = true;
            cn.n = cfg.pcr_n1 + 4;
        }
        let Next::Replace(mut gnt) = wk.finish_turn(&mut guard_t1, false).unwrap() else {
            panic!("expected Next::Replace for empty-children reroot guard");
        };
        let Task::Search {
            t1: g_next,
            started: g_started,
            ..
        } = gnt.pop().unwrap()
        else {
            panic!("expected kept Task::Search for empty-children reroot guard");
        };
        assert_eq!(
            g_started, 0,
            "rerooted empty-children node must reset started=0"
        );
        assert!(
            !g_next.nodes[0].widen_done,
            "rerooted empty-children node must clear widen_done"
        );
        wk.flush_unfinished_lv_t1().unwrap();
        wk.t1w.flush().unwrap();

        let recs = read_records(&t1_dir, "bin", b"MSTP", REC_BYTES);
        assert_eq!(
            recs.len() as u64,
            c.t1_records.load(Relaxed),
            "disk t1 record count must match c.t1_records (full turns + qualifying interior only)"
        );
        // First game's full turn (turn MAX_TURNS - 2) must carry a non-zero outcome code & matching z.
        let mut seen_turns: HashSet<(u16, Vec<u8>)> = HashSet::new();
        let mut found_labeled_root = false;
        for r in &recs {
            let prior = f32::from_le_bytes(r[8..12].try_into().unwrap());
            let turn = u16::from_le_bytes(r[12..14].try_into().unwrap());
            let visits = u32::from_le_bytes(r[16..20].try_into().unwrap());
            let code = u16::from_le_bytes(r[OUTCOME_AT..OUTCOME_AT + 2].try_into().unwrap());
            assert!(
                visits >= cfg.t1_min_visits,
                "every recorded node must respect t1_min_visits ({visits} < {})",
                cfg.t1_min_visits
            );
            if code != 0 {
                assert!(
                    visits >= cfg.n1,
                    "labeled full-turn root must have visits >= n1 ({visits} < {})",
                    cfg.n1
                );
                assert!((prior - outcome_z(code)).abs() < 1e-6);
                found_labeled_root = true;
            }
            // No board+turn state should ever be double-recorded across Full -> Fast -> Full!
            assert!(
                seen_turns.insert((turn, r[20..].to_vec())),
                "duplicate t1 record detected at turn {turn} under PCR + --keep-tree"
            );
        }
        assert!(
            found_labeled_root,
            "expected outcome-patched full-turn record from game ending on fast turn"
        );
    }

    #[test]
    fn drain_games_keep_tree_pcr_100pct_outcomes() {
        let dir = tempdir().unwrap();
        let pool_path = dir.path().join("openings.bin");
        let mut pool_states = Vec::new();
        for i in 0..8u64 {
            let mut ms = MinionsState::with_bid(3 + (i as i16 % 3));
            ms.turn = MAX_TURNS - 4 + (i as u16 % 2);
            ms.prime_nw_hist();
            pool_states.push(StepState::begin(&ms, 8000 + i));
        }
        save_pool(&pool_path, &pool_states).unwrap();

        let mut cfg = base_cfg(dir.path().join("out"));
        cfg.from_start = false;
        cfg.pool = Some(pool_path);
        cfg.games = 4;
        cfg.workers = 1;
        cfg.n1 = 10;
        cfg.inflight1 = 2;
        cfg.t1_min_visits = 4;
        cfg.keep_tree = true;
        cfg.pcr_prob = 0.6;
        cfg.pcr_n1 = 4;
        cfg.drain_games = true;
        cfg.temp1 = 0.0;
        cfg.dir1_frac = 0.0;
        cfg.target_t1 = 2;
        cfg.secs = 0.0;
        cfg.t2_from_t1 = true;

        let t1_dir = cfg.out.join("t1");
        let t2_dir = cfg.out.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        fs::create_dir_all(cfg.out.join("t1e")).unwrap();

        let c = Arc::new(GenCounters::default());
        let loaded = load_pool(cfg.pool.as_ref().unwrap()).unwrap();
        let pool = Mutex::new(loaded.into_iter().rev().collect::<Vec<_>>());
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = stop.clone();
        let games_at_stop = Arc::new(AtomicU64::new(0));

        // Wrap HashLatticeEval to flip `stop` right after `thresh` t1 records.
        struct StopAfterT1 {
            c: Arc<GenCounters>,
            stop: Arc<AtomicBool>,
            games_at_stop: Arc<AtomicU64>,
            thresh: u64,
        }
        impl LatticeEval for StopAfterT1 {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                if self.c.t1_records.load(Relaxed) >= self.thresh
                    && !self.stop.swap(true, Relaxed)
                {
                    self.games_at_stop
                        .store(self.c.games.load(Relaxed), Relaxed);
                }
                HashLatticeEval.both(reqs, states)
            }
        }

        let eval = StopAfterT1 {
            c: c.clone(),
            stop: stop_flag,
            games_at_stop: games_at_stop.clone(),
            thresh: 2,
        };
        let mut wk = make_worker(&cfg, 3, false, 0, &t1_dir, &t2_dir, &c);
        wk.pool = Some(&pool);
        wk.run(&eval, &stop).unwrap();

        // 100% outcome coverage: every full-turn root labeled, 0 cut-off games!
        assert!(stop.load(Relaxed), "stop must have triggered during run");
        let full_turns = c.turns.load(Relaxed);
        assert!(full_turns > 0, "expected full turns under --drain-games");
        assert_eq!(
            c.t1_outcomes_labeled.load(Relaxed),
            full_turns,
            "100% of full-turn roots must receive exact outcome labels under --drain-games"
        );
        assert_eq!(
            c.t1_outcomes_unlabeled.load(Relaxed),
            0,
            "expected 0 unfinished/unlabeled root records under --drain-games"
        );
        assert!(
            wk.lv_t1_pending.is_empty(),
            "lv_t1_pending must be empty after drain"
        );
        assert_eq!(
            c.games.load(Relaxed),
            games_at_stop.load(Relaxed),
            "no new games may start once draining triggers"
        );

        let recs = read_records(&t1_dir, "bin", b"MSTP", REC_BYTES);
        assert_eq!(recs.len() as u64, c.t1_records.load(Relaxed));
        let mut seen: HashSet<(u16, Vec<u8>)> = HashSet::new();
        let mut labeled_roots = 0u64;
        for r in &recs {
            let prior = f32::from_le_bytes(r[8..12].try_into().unwrap());
            let turn = u16::from_le_bytes(r[12..14].try_into().unwrap());
            let visits = u32::from_le_bytes(r[16..20].try_into().unwrap());
            let code = u16::from_le_bytes(r[OUTCOME_AT..OUTCOME_AT + 2].try_into().unwrap());
            if code != 0 {
                assert!(
                    visits >= cfg.n1,
                    "labeled full-turn root must have visits >= n1 ({visits} < {})",
                    cfg.n1
                );
                assert!((prior - outcome_z(code)).abs() < 1e-6);
                labeled_roots += 1;
            }
            assert!(
                seen.insert((turn, r[20..].to_vec())),
                "duplicate t1 record at turn {turn} under --drain-games + --keep-tree + PCR"
            );
        }
        assert_eq!(
            labeled_roots, full_turns,
            "disk labeled root records must equal 100% of full turns (interior nodes remain code=0)"
        );

        // Also verify Task::Opening drops immediately when draining is active.
        let mut wk2 = make_worker(&cfg, 3, false, 1, &t1_dir, &t2_dir, &c);
        wk2.draining = true;
        let mut open_task = wk2
            .start(StepState::begin(&MinionsState::with_bid(3), 9999), 2)
            .unwrap();
        let Next::Replace(repl) = wk2.advance(&mut open_task).unwrap() else {
            panic!("expected Task::Opening to drop immediately while draining");
        };
        assert!(
            repl.is_empty(),
            "draining Task::Opening must not start a new search"
        );
    }

    #[test]
    fn var_harvest_mvar_roundtrip_and_default_off_parity() {
        let dir = tempdir().unwrap();
        let pool_path = dir.path().join("openings.bin");
        let mut pool_states = Vec::new();
        for i in 0..4u64 {
            let mut ms = MinionsState::with_bid(3 + (i as i16 % 2));
            ms.turn = MAX_TURNS - 3;
            ms.prime_nw_hist();
            pool_states.push(StepState::begin(&ms, 9000 + i));
        }
        save_pool(&pool_path, &pool_states).unwrap();

        let make_cfg = |out: PathBuf, var_out: Option<PathBuf>, no_chosen: bool| {
            let mut cfg = base_cfg(out);
            cfg.from_start = false;
            cfg.pool = Some(pool_path.clone());
            cfg.games = 2;
            cfg.workers = 1;
            cfg.n1 = 12;
            cfg.inflight1 = 2;
            cfg.keep_tree = true;
            cfg.drain_games = true;
            cfg.temp1 = 0.0;
            cfg.dir1_frac = 0.0;
            cfg.t2_from_t1 = true;
            cfg.var_out = var_out;
            cfg.var_per_turn = 3.0;
            cfg.var_early_mult = 2.5;
            cfg.var_t1_prob = 0.5;
            cfg.var_no_chosen = no_chosen;
            cfg
        };

        let loaded_once = load_pool(&pool_path).unwrap();
        let run_one = |cfg: &GenConfig| -> (Vec<Vec<u8>>, Vec<VarRec>, u64, u64, u64) {
            let t1_dir = cfg.out.join("t1");
            let t2_dir = cfg.out.join("t2");
            fs::create_dir_all(&t1_dir).unwrap();
            fs::create_dir_all(&t2_dir).unwrap();
            fs::create_dir_all(cfg.out.join("t1e")).unwrap();
            let c = Arc::new(GenCounters::default());
            let pool = Mutex::new(loaded_once.iter().rev().cloned().collect::<Vec<_>>());
            let var_buf = cfg.var_out.as_ref().map(|_| Mutex::new(Vec::new()));
            let stop = Arc::new(AtomicBool::new(false));
            struct StopOnceStarted {
                c: Arc<GenCounters>,
                stop: Arc<AtomicBool>,
            }
            impl LatticeEval for StopOnceStarted {
                fn both(
                    &self,
                    reqs: &[ExpandReq],
                    states: &[&StepState],
                ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                    if self.c.games.load(Relaxed) > 0 {
                        self.stop.store(true, Relaxed);
                    }
                    HashLatticeEval.both(reqs, states)
                }
            }
            let eval = StopOnceStarted {
                c: c.clone(),
                stop: stop.clone(),
            };
            let mut wk = make_worker(cfg, 3, false, 0, &t1_dir, &t2_dir, &c);
            wk.pool = Some(&pool);
            wk.var_buf = var_buf.as_ref();
            wk.run(&eval, &stop).unwrap();
            let t1_recs = read_records(&t1_dir, "bin", b"MSTP", REC_BYTES);
            let vars = if let (Some(p), Some(b)) = (&cfg.var_out, var_buf) {
                let v = b.into_inner().unwrap();
                save_mvar(p, &v).unwrap();
                load_mvar(p).unwrap()
            } else {
                Vec::new()
            };
            (
                t1_recs,
                vars,
                c.var_chosen.load(Relaxed),
                c.var_t1.load(Relaxed),
                c.var_t2.load(Relaxed),
            )
        };

        // 1. Default-off run vs --var-out run: identical t1 records bit-for-bit!
        let cfg_off = make_cfg(dir.path().join("off"), None, false);
        let mvar_path = dir.path().join("vars.mvar");
        let cfg_on = make_cfg(dir.path().join("on"), Some(mvar_path.clone()), false);
        let (t1_off, _, _, _, _) = run_one(&cfg_off);
        let (t1_on, vars, n_ch, n_t1, n_t2) = run_one(&cfg_on);
        assert!(!t1_off.is_empty());
        assert_eq!(
            t1_off, t1_on,
            "enabling --var-out must not perturb self-play RNG or t1 records"
        );

        // Verify raw MVAR header + exact record byte size.
        let raw = fs::read(&mvar_path).unwrap();
        assert_eq!(&raw[..4], MVAR_MAGIC);
        let state_len = u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        assert!(state_len > 0);
        assert_eq!(raw.len(), 8 + vars.len() * (state_len + 8));

        // Verify all three sources (`0=chosen`, `1=t1`, `2=t2`) are represented and valid non-terminal.
        assert!(n_ch > 0, "expected chosen variations (source=0)");
        assert!(n_t1 > 0, "expected T1 variations (source=1)");
        assert!(n_t2 > 0, "expected T2 variations (source=2)");
        assert_eq!(vars.len() as u64, n_ch + n_t1 + n_t2);
        for v in &vars {
            let real = Minions::decode_state(&v.state).unwrap();
            assert_eq!(real.turn, v.turn);
            assert_eq!(real.winner, 0, "harvested variation must be non-terminal");
            assert!(real.turn < MAX_TURNS);
            assert!(!StepState::begin(&real, 1).is_terminal());
            assert!(v.value.is_finite() && (0.0..=1.0).contains(&v.value));
            assert!(v.source <= VAR_SRC_T2);
        }

        // Round-trip MVAR -> var-pool -> MOPN -> load_pool.
        let next_pool_tmp = dir.path().join("next_pool.bin.tmp");
        let vp_cfg = VarPoolConfig {
            inputs: vec![mvar_path.clone()],
            out: next_pool_tmp.clone(),
            count: 16,
            seed: 77,
            start_frac: 0.25,
            peak_turn: 10,
            exp_base: 1.5,
            even_tau: 0.15,
            even_tol: 0.0,
            handicap_mean: HANDICAP_MEAN,
            handicap_std: 3.0,
            random_handicap: true,
            random_map_frac: 0.0,
            water_frac: 0.0,
            turn_cap: MAX_TURNS,
        };
        let summary = build_var_pool(&vp_cfg).unwrap();
        assert_eq!(summary.total, 16);
        let loaded_next = load_pool(&next_pool_tmp).unwrap();
        assert_eq!(loaded_next.len(), 16);
        for st in &loaded_next {
            assert!(!st.is_terminal());
            assert_eq!(st.real_base().winner, 0);
        }

        // Verify --var-no-chosen omits source=0.
        let mvar_nc = dir.path().join("vars_nc.mvar");
        let cfg_nc = make_cfg(dir.path().join("nc"), Some(mvar_nc), true);
        let (_, vars_nc, nc_ch, nc_t1, nc_t2) = run_one(&cfg_nc);
        assert_eq!(nc_ch, 0, "--var-no-chosen must omit source=0");
        assert!(nc_t1 + nc_t2 > 0);
        assert!(vars_nc.iter().all(|v| v.source != VAR_SRC_CHOSEN));
    }

    #[test]
    fn var_pool_depth_stratification_dedup_evenness_and_shortfall() {
        let dir = tempdir().unwrap();
        let mvar_path = dir.path().join("synth.mvar");

        // Build distinct valid states across depths 1..MAX_TURNS (except depth 5 starved to 2 states).
        let mut recs = Vec::new();
        for t in 1..MAX_TURNS {
            let n_states = if t == 5 { 2usize } else { 40usize };
            for i in 0..n_states {
                let mut ms = MinionsState::with_bid(3);
                ms.turn = t;
                ms.money[0] = (10 + i as u16) as u16;
                ms.money[1] = (10 + (t as u16) * 2) as u16;
                ms.prime_nw_hist();
                let bytes = Minions::encode_state(&ms);
                // Half dead-even (v=0.50), half lopsided (v=0.95).
                let v = if i % 2 == 0 { 0.50 } else { 0.95 };
                let src = match i % 3 {
                    0 => VAR_SRC_CHOSEN,
                    1 => VAR_SRC_T1,
                    _ => VAR_SRC_T2,
                };
                recs.push(VarRec {
                    state: bytes.clone(),
                    turn: t,
                    value: v,
                    source: src,
                });
                // Inject duplicates to verify exact deduplication.
                if i < 5 {
                    recs.push(VarRec {
                        state: bytes,
                        turn: t,
                        value: v,
                        source: VAR_SRC_T2,
                    });
                }
            }
        }
        save_mvar(&mvar_path, &recs).unwrap();

        let out_a = dir.path().join("pool_a.bin");
        let out_b = dir.path().join("pool_b.bin");
        let base_vp = VarPoolConfig {
            inputs: vec![mvar_path.clone()],
            out: out_a.clone(),
            count: 300,
            seed: 12345,
            start_frac: 0.10,
            peak_turn: 10,
            exp_base: 1.5,
            even_tau: 0.08,
            even_tol: 0.0,
            handicap_mean: 3.5,
            handicap_std: 3.0,
            random_handicap: true,
            random_map_frac: 0.0,
            water_frac: 0.0,
            turn_cap: MAX_TURNS,
        };
        let sum_a = build_var_pool(&base_vp).unwrap();
        let sum_b = build_var_pool(&VarPoolConfig {
            out: out_b.clone(),
            ..base_vp.clone()
        })
        .unwrap();
        assert_eq!(sum_a.total, 300);
        assert_eq!(sum_a.total, sum_b.total);
        assert_eq!(sum_a.taken, sum_b.taken);
        assert_eq!(sum_a.start_count, 30);
        assert_eq!(fs::read(&out_a).unwrap(), fs::read(&out_b).unwrap());

        // Depth 5 (<= peak 10) was starved to 2 unique states; verify shortfall backfills leftward
        // into depth 4 first (not rightward into depth 6) and total still sums to exact 300.
        assert_eq!(sum_a.dedup_supply[5], 2);
        assert_eq!(sum_a.taken[5], 2);
        assert_eq!(sum_a.taken.iter().sum::<usize>(), 300);
        assert!(
            sum_a.taken[4] > sum_a.quotas[4] && sum_a.taken[6] == sum_a.quotas[6],
            "shortfall at early depth 5 (<= peak) must backfill leftward to depth 4 first"
        );
        // Evenness weighting (even_tau=0.08) must heavily prefer v=0.50 over v=0.95.
        assert!(
            sum_a.mean_abs_evenness < 0.08,
            "expected strong evenness preference, got mean |v-0.5| = {:.4}",
            sum_a.mean_abs_evenness
        );

        let pool = load_pool(&out_a).unwrap();
        assert_eq!(pool.len(), 300);
        let mut uniq_nonzero: HashSet<Vec<u8>> = HashSet::new();
        let mut t0_cnt = 0usize;
        for st in &pool {
            let real = st.real_base();
            if real.turn == 0 {
                t0_cnt += 1;
            } else {
                assert!(
                    uniq_nonzero.insert(Minions::encode_state(&real)),
                    "non-zero openings in output pool must be deduplicated"
                );
            }
        }
        assert_eq!(t0_cnt, 30);

        // Verify hard even_tol=0.10 excludes all v=0.95 records strictly.
        let out_tol = dir.path().join("pool_tol.bin");
        let sum_tol = build_var_pool(&VarPoolConfig {
            out: out_tol,
            even_tol: 0.10,
            ..base_vp
        })
        .unwrap();
        assert!(
            sum_tol.mean_abs_evenness < 1e-6,
            "even_tol=0.10 must strictly retain only v=0.50 records"
        );
    }

    #[test]
    fn var_pool_ten_gen_steady_state_self_stabilization() {
        // Simulate 10 consecutive generations at realistic scale (500 games/gen, count=4096,
        // start_frac=0.08, peak_turn=10, exp_base=1.5, var_per_turn=1.0, var_early_mult=2.5)
        // under argmax duplicate collapse for chosen early turns, verifying early & peak
        // tranches 1..=15 never starve across 10 generations (including the d=10->11 crossover).
        let max_t = usize::from(MAX_TURNS);
        let games_per_gen = 500.0f64;
        let count = 4096usize;
        let quotas = var_pool_quotas(count, 0.08, 10, 1.5);
        assert_eq!(quotas.iter().sum::<usize>(), count);
        assert_eq!(quotas[0], 328); // round(0.08 * 4096)

        // Start gen 1 with the target opening distribution.
        let mut start_dist: Vec<f64> = quotas.iter().map(|&q| q as f64 / count as f64).collect();
        // Per-turn survival probability (~2% early necro kills, increasing slightly late).
        let surv = |t: usize| -> f64 { if t < 10 { 0.98 } else { 0.94 } };

        for gen in 1..=10 {
            // Expected active games playing turn `t` (producing post-turn states at depth `t + 1`).
            let mut active = vec![0.0f64; max_t];
            active[0] = games_per_gen * start_dist[0];
            for t in 1..max_t {
                active[t] = active[t - 1] * surv(t - 1) + games_per_gen * start_dist[t];
            }

            // Conservative post-dedup unique supply at depth `d = t + 1`:
            // - Fresh t=0 chosen paths collapse heavily under argmax (~10% unique for d <= 5),
            // - Random T1/T2 variations (rate = var_per_turn * var_early_mult_at(d, 2.5)) stay ~85% unique.
            let mut supply = vec![0usize; max_t];
            for d in 1..max_t {
                let g_prev = active[d - 1];
                let chosen_uniq_rate = if d <= 5 { 0.15 } else { 0.70 };
                let var_rate = f64::from(1.0 * var_early_mult_at(d as u16, 2.5)) * 0.85;
                supply[d] = (g_prev * (chosen_uniq_rate + var_rate)).floor() as usize;
            }

            // Verify critical early + peak + crossover tranches (1..=15) cover their quotas at
            // scaled-down 500-game generation demand (demand per gen scaled to 500 games = quotas * 500/4096,
            // AND even against a full 1024-slot pool!) and never decay over 10 gens.
            let pool_scale = 1024usize;
            let q_1024 = var_pool_quotas(pool_scale, 0.08, 10, 1.5);
            for d in 1..=15 {
                assert!(
                    supply[d] >= q_1024[d],
                    "gen {gen} depth {d}: supply {} < 1024-pool quota {} (active={:.1})",
                    supply[d],
                    q_1024[d],
                    active[d - 1]
                );
            }
            // Update next gen's opening distribution from `min(supply, q_1024)` + start_frac.
            let mut sum_next = q_1024[0] as f64;
            let mut next_counts = vec![0.0f64; max_t];
            next_counts[0] = q_1024[0] as f64;
            for d in 1..max_t {
                let take = q_1024[d].min(supply[d]) as f64;
                next_counts[d] = take;
                sum_next += take;
            }
            for d in 0..max_t {
                start_dist[d] = next_counts[d] / sum_next;
            }
        }
        // After 10 generations, t=0..=15 share must remain stable (not collapsed).
        assert!((start_dist[0] - 0.08).abs() < 0.01);
        assert!(start_dist[10] > 0.05 && start_dist[11] > 0.05);
    }

    #[test]
    fn t1_batch_draining_bypasses_hold_idle() {
        let wait = Duration::from_secs(60);
        // 1. Pure decision table for `t1_batch_should_send`:
        //    - With `hold_idle = true` and `others == 0`, non-draining holds, draining flushes immediately.
        assert!(!t1_batch_should_send(
            50_000,
            64,
            0,
            1,
            0,
            false,
            Some(Duration::from_millis(1)),
            wait,
            true,
            false,
        ));
        assert!(t1_batch_should_send(
            50_000,
            64,
            0,
            1,
            0,
            false,
            Some(Duration::from_millis(1)),
            wait,
            true,
            true,
        ));
        assert!(t1_batch_should_send(
            50_000, 64, 1, 0, 0, false, None, wait, true, true,
        ));
        //    - When `others > 0`, draining still allows coalescing on that round.
        assert!(!t1_batch_should_send(
            50_000,
            64,
            1,
            1,
            1,
            false,
            Some(Duration::from_millis(1)),
            wait,
            true,
            true,
        ));
        //    - Empty (`fresh == 0 && deferred == 0`) never triggers a send.
        assert!(!t1_batch_should_send(
            50_000, 64, 0, 0, 0, false, None, wait, true, true,
        ));

        // 2. End-to-end `Worker::submit_round` proof with `hold_idle = true` and huge 60s wait/epoch:
        //    non-draining holds sink T1 values idle (`deferred > 0`, `idle = true`, 0 value evals);
        //    setting `wk.draining = true` immediately flushes them on the very next round (`others == 0`).
        struct ValCountingEval {
            value_rows: AtomicUsize,
        }
        impl LatticeEval for ValCountingEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                self.value_rows.fetch_add(states.len(), Relaxed);
                HashLatticeEval.both(reqs, states)
            }
        }

        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.n1 = 8;
        cfg.inflight1 = 1;
        cfg.drain_games = true;
        let t1_dir = td.path().join("t1");
        let t2_dir = td.path().join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        fs::create_dir_all(td.path().join("t1e")).unwrap();

        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, false, 0, &t1_dir, &t2_dir, &c);
        wk.t1_batch_override = Some((64, Duration::from_secs(60), 60_000_000, true));

        let pos = StepState::begin(&MinionsState::with_bid(3), 777);
        let mut tasks = vec![wk.search(pos, None)];
        let mut deferred = Vec::new();
        let eval = ValCountingEval {
            value_rows: AtomicUsize::new(0),
        };

        // Advance rounds while `draining == false` until `submit_round` defers a T1 sink value
        // with `others == 0` (signaled by `f.idle == true` and `!deferred.is_empty()`).
        let mut saw_held_idle = false;
        for _ in 0..256 {
            let f = wk.submit_round(&mut tasks, &mut deferred, &eval).unwrap();
            if f.idle && !deferred.is_empty() {
                saw_held_idle = true;
                assert!(
                    f.reqs.is_empty(),
                    "held-idle round must send 0 requests when draining=false"
                );
                wk.feed(&mut tasks, f).unwrap();
                break;
            }
            wk.feed(&mut tasks, f).unwrap();
        }
        assert!(
            saw_held_idle,
            "expected submit_round to hold a T1 sink value idle when hold_idle=true and draining=false"
        );
        let held_count = deferred.len();
        let val_rows_before = eval.value_rows.load(Relaxed);

        // Flip `draining = true`: the very next `submit_round` (0ms elapsed, << 60s wait/epoch)
        // must immediately flush all deferred T1 requests instead of staying idle.
        wk.draining = true;
        let f = wk.submit_round(&mut tasks, &mut deferred, &eval).unwrap();
        assert!(
            !f.idle,
            "draining=true with others==0 must flush immediately (idle=false)"
        );
        assert!(
            deferred.is_empty(),
            "deferred T1 requests must drain immediately when draining=true"
        );
        wk.feed(&mut tasks, f).unwrap();
        let val_rows_after = eval.value_rows.load(Relaxed);
        assert!(
            val_rows_after >= val_rows_before + held_count,
            "expected at least {held_count} flushed T1 value rows (before={val_rows_before}, after={val_rows_after})"
        );
    }

    #[test]
    fn pcr_fast_value_sentinel_outcomes_and_keep_tree() {
        let dir = tempdir().unwrap();
        let pool_path = dir.path().join("openings.bin");
        let mut pool_states = Vec::new();
        for i in 0..6u64 {
            let mut ms = MinionsState::with_bid(3 + (i as i16 % 3));
            ms.turn = MAX_TURNS - 4 + (i as u16 % 2);
            ms.prime_nw_hist();
            pool_states.push(StepState::begin(&ms, 9500 + i));
        }
        save_pool(&pool_path, &pool_states).unwrap();
        let loaded_once = load_pool(&pool_path).unwrap();

        let run_case = |tag: &str, pcr_fast_value: bool| {
            let out = dir.path().join(tag);
            let mut cfg = base_cfg(out.clone());
            cfg.from_start = false;
            cfg.pool = Some(pool_path.clone());
            cfg.games = 4;
            cfg.workers = 1;
            cfg.n1 = 10;
            cfg.inflight1 = 2;
            cfg.t1_min_visits = 4;
            cfg.keep_tree = true;
            cfg.pcr_prob = 0.4;
            cfg.pcr_n1 = 4;
            cfg.pcr_fast_value = pcr_fast_value;
            cfg.drain_games = true;
            cfg.temp1 = 0.0;
            cfg.dir1_frac = 0.0;
            cfg.t2_from_t1 = true;

            let t1_dir = out.join("t1");
            let t2_dir = out.join("t2");
            fs::create_dir_all(&t1_dir).unwrap();
            fs::create_dir_all(&t2_dir).unwrap();
            fs::create_dir_all(out.join("t1e")).unwrap();

            let c = Arc::new(GenCounters::default());
            let pool = Mutex::new(loaded_once.iter().rev().cloned().collect::<Vec<_>>());
            let stop = Arc::new(AtomicBool::new(false));
            struct StopOnceStarted {
                c: Arc<GenCounters>,
                stop: Arc<AtomicBool>,
            }
            impl LatticeEval for StopOnceStarted {
                fn both(
                    &self,
                    reqs: &[ExpandReq],
                    states: &[&StepState],
                ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                    if self.c.games.load(Relaxed) > 0 {
                        self.stop.store(true, Relaxed);
                    }
                    HashLatticeEval.both(reqs, states)
                }
            }
            let eval = StopOnceStarted {
                c: c.clone(),
                stop: stop.clone(),
            };
            let mut wk = make_worker(&cfg, 3, false, 0, &t1_dir, &t2_dir, &c);
            wk.pool = Some(&pool);
            wk.run(&eval, &stop).unwrap();
            assert!(wk.lv_t1_pending.is_empty());
            let recs = read_records(&t1_dir, "bin", b"MSTP", REC_BYTES);
            (c, recs, cfg)
        };

        let (c_off, recs_off, cfg_off) = run_case("off", false);
        let (c_on, recs_on, cfg_on) = run_case("on", true);

        // Both runs play the exact same games with identical full/fast turn splits and stop counters.
        let full_turns = c_off.turns.load(Relaxed);
        let fast_turns = c_off.pcr_fast_turns.load(Relaxed);
        assert!(full_turns > 0 && fast_turns > 0);
        assert_eq!(c_on.turns.load(Relaxed), full_turns);
        assert_eq!(c_on.pcr_fast_turns.load(Relaxed), fast_turns);
        assert_eq!(
            c_on.t1_records.load(Relaxed),
            c_off.t1_records.load(Relaxed),
            "fast turns must not increment t1_records stop counter"
        );
        assert_eq!(
            c_on.energy_groups.load(Relaxed),
            c_off.energy_groups.load(Relaxed),
            "fast turns must not emit t1e energy groups"
        );
        assert_eq!(
            c_on.t2_records.load(Relaxed),
            c_off.t2_records.load(Relaxed),
            "fast turns must not emit t2 records"
        );

        // Off mode: 0 visits==0 records, exact existing behavior.
        assert_eq!(c_off.pcr_fast_value_records.load(Relaxed), 0);
        assert_eq!(c_off.t1_outcomes_labeled.load(Relaxed), full_turns);
        assert_eq!(c_off.t1_outcomes_unlabeled.load(Relaxed), 0);
        assert_eq!(recs_off.len() as u64, c_off.t1_records.load(Relaxed));
        for r in &recs_off {
            let visits = u32::from(u16::from_le_bytes(r[2..4].try_into().unwrap()));
            assert!(visits >= cfg_off.t1_min_visits);
        }

        // On mode: fast turns write visits==0 sentinel records stamped with exact game-end outcome.
        assert_eq!(c_on.pcr_fast_value_records.load(Relaxed), fast_turns);
        assert_eq!(
            c_on.t1_outcomes_labeled.load(Relaxed),
            full_turns + fast_turns
        );
        assert_eq!(c_on.t1_outcomes_unlabeled.load(Relaxed), 0);
        assert_eq!(
            recs_on.len() as u64,
            c_on.t1_records.load(Relaxed) + fast_turns
        );

        let mut seen: HashSet<(u16, Vec<u8>)> = HashSet::new();
        let mut fast_zero_cnt = 0u64;
        let mut full_root_cnt = 0u64;
        for r in &recs_on {
            let visits = u32::from(u16::from_le_bytes(r[2..4].try_into().unwrap()));
            let target = f32::from_le_bytes(r[4..8].try_into().unwrap());
            let prior = f32::from_le_bytes(r[8..12].try_into().unwrap());
            let turn = u16::from_le_bytes(r[12..14].try_into().unwrap());
            let code = u16::from_le_bytes(r[OUTCOME_AT..OUTCOME_AT + 2].try_into().unwrap());
            assert!(target.is_finite() && (0.0..=1.0).contains(&target));
            if visits == 0 {
                assert_ne!(code, 0, "visits==0 fast-turn record must carry exact outcome_code");
                assert!((prior - outcome_z(code)).abs() < 1e-6);
                fast_zero_cnt += 1;
            } else if code != 0 {
                assert!(visits >= cfg_on.n1, "full-turn labeled root must have visits >= n1");
                assert!((prior - outcome_z(code)).abs() < 1e-6);
                full_root_cnt += 1;
            } else {
                assert!(visits >= cfg_on.t1_min_visits);
            }
            assert!(
                seen.insert((turn, r[16..].to_vec())),
                "duplicate t1 record at turn {turn} under --pcr-fast-value + --keep-tree"
            );
        }
        assert_eq!(fast_zero_cnt, fast_turns);
        assert_eq!(full_root_cnt, full_turns);
    }

    #[test]
    fn carryover_binary_format_validation_and_roundtrip() {
        let dir = tempdir().unwrap();
        let meta = CarryoverMeta {
            lview: true,
            lview_v2: true,
            t1_final: false,
            arb_roster: false,
            spells_v2: false,
        };

        // Missing file -> cold-start empty CarryoverLoad.
        let missing = dir.path().join("does_not_exist.bin");
        let miss = load_carryover(&missing, meta).unwrap();
        assert!(miss.games.is_empty());
        assert_eq!(miss.file_meta, None);
        assert_eq!(miss.dropped_pending_records, 0);

        // Empty 0-game carryover file round-trips cleanly.
        let empty_path = dir.path().join("empty.bin");
        save_carryover(&empty_path, meta, &[]).unwrap();
        assert!(!atomic_tmp_path(&empty_path).exists());
        let empty_ld = load_carryover(&empty_path, meta).unwrap();
        assert!(empty_ld.games.is_empty());
        assert_eq!(empty_ld.file_meta, Some(meta));
        assert_eq!(empty_ld.dropped_pending_records, 0);

        // Multi-game roundtrip preserving state, lv_pending, final_pending, glog_turns, gens_carried.
        let mut s1 = MinionsState::with_bid(3);
        s1.turn = 4;
        s1.prime_nw_hist();
        let mut s2 = MinionsState::with_bid(4);
        s2.turn = 7;
        s2.side = 1;
        s2.prime_nw_hist();
        let mut rec1 = vec![0u8; REC_BYTES];
        rec1[0] = 5;
        rec1[12..14].copy_from_slice(&3u16.to_le_bytes());
        let mut rec2 = vec![0u8; REC_BYTES];
        rec2[0] = 9;
        rec2[12..14].copy_from_slice(&6u16.to_le_bytes());

        let games = vec![
            CarriedGame {
                salt: 0x1111_2222_3333_4444,
                gens_carried: 1,
                board_start_turn: 0,
                state: Minions::encode_state(&s1),
                lv_pending: vec![(rec1.clone(), 0), (rec2.clone(), 1)],
                final_pending: vec![(Minions::encode_state(&s1), 42)],
                glog_turns: vec![json!({"turn": 3, "picked": "a1"})],
            },
            CarriedGame {
                salt: 0x5555_6666_7777_8888,
                gens_carried: 3,
                board_start_turn: 0,
                state: Minions::encode_state(&s2),
                lv_pending: Vec::new(),
                final_pending: Vec::new(),
                glog_turns: Vec::new(),
            },
        ];
        let co_path = dir.path().join("nested/carryover.bin");
        save_carryover(&co_path, meta, &games).unwrap();
        assert!(!atomic_tmp_path(&co_path).exists());

        let ld = load_carryover(&co_path, meta).unwrap();
        assert_eq!(ld.file_meta, Some(meta));
        assert_eq!(ld.dropped_pending_records, 0);
        let loaded = ld.games;
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].salt, games[0].salt);
        assert_eq!(loaded[0].gens_carried, 1);
        assert_eq!(loaded[0].state, games[0].state);
        assert_eq!(loaded[0].lv_pending, games[0].lv_pending);
        assert_eq!(loaded[0].final_pending, games[0].final_pending);
        assert_eq!(loaded[0].glog_turns, games[0].glog_turns);
        assert_eq!(loaded[1].salt, games[1].salt);
        assert_eq!(loaded[1].gens_carried, 3);
        assert_eq!(loaded[1].state, games[1].state);
        assert!(loaded[1].lv_pending.is_empty());
        assert!(loaded[1].glog_turns.is_empty());

        // Resilient mode/feature changes (e.g. V1 <-> V2 net swap or --t1-final toggle):
        // must NOT fail the cycle; resumes game states + glog_turns while dropping incompatible pending records.
        let v1_meta = CarryoverMeta {
            lview: true,
            lview_v2: false,
            t1_final: false,
            arb_roster: false,
            spells_v2: false,
        };
        let v1_ld = load_carryover(&co_path, v1_meta).unwrap();
        assert_eq!(v1_ld.file_meta, Some(meta));
        assert_eq!(v1_ld.games.len(), 2);
        assert_eq!(v1_ld.games[0].state, games[0].state);
        assert_eq!(v1_ld.games[0].glog_turns, games[0].glog_turns);
        assert!(v1_ld.games[0].lv_pending.is_empty(), "V2 lv_pending must be dropped when loading into V1");
        assert_eq!(v1_ld.dropped_pending_records, 2);

        let tf_meta = CarryoverMeta {
            lview: true,
            lview_v2: true,
            t1_final: true,
            arb_roster: false,
            spells_v2: false,
        };
        let tf_ld = load_carryover(&co_path, tf_meta).unwrap();
        assert_eq!(tf_ld.games.len(), 2);
        assert!(tf_ld.games[0].lv_pending.is_empty());
        assert!(tf_ld.games[0].final_pending.is_empty());
        assert_eq!(tf_ld.dropped_pending_records, 3);

        let raw = fs::read(&co_path).unwrap();
        // Bad magic
        let bad_magic = dir.path().join("bad_magic.bin");
        let mut b = raw.clone();
        b[0] = b'X';
        fs::write(&bad_magic, &b).unwrap();
        assert!(load_carryover(&bad_magic, meta).is_err());

        // Bad version
        let bad_ver = dir.path().join("bad_ver.bin");
        let mut b = raw.clone();
        b[4..8].copy_from_slice(&99u32.to_le_bytes());
        fs::write(&bad_ver, &b).unwrap();
        assert!(load_carryover(&bad_ver, meta).is_err());

        // Wrong board cell count
        let bad_board = dir.path().join("bad_board.bin");
        let mut b = raw.clone();
        b[8..10].copy_from_slice(&((NUM_CELLS as u16) ^ 1).to_le_bytes());
        fs::write(&bad_board, &b).unwrap();
        assert!(load_carryover(&bad_board, meta).is_err());

        // Truncated file
        let trunc = dir.path().join("trunc.bin");
        fs::write(&trunc, &raw[..raw.len() - 5]).unwrap();
        assert!(load_carryover(&trunc, meta).is_err());

        // Bogus huge game_count rejected cleanly without OOM
        let huge_cnt = dir.path().join("huge_cnt.bin");
        let mut b = raw.clone();
        b[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        fs::write(&huge_cnt, &b).unwrap();
        assert!(load_carryover(&huge_cnt, meta).is_err());

        // Trailing garbage
        let trailing = dir.path().join("trailing.bin");
        let mut b = raw.clone();
        b.push(0xAA);
        fs::write(&trailing, &b).unwrap();
        assert!(load_carryover(&trailing, meta).is_err());

        // Duplicate salt rejected on save
        let dup_path = dir.path().join("dup.bin");
        assert!(save_carryover(&dup_path, meta, &[games[0].clone(), games[0].clone()]).is_err());

        // Terminal carried state rejected on load
        let mut term = MinionsState::with_bid(3);
        term.winner = 1;
        let term_game = CarriedGame {
            salt: 777,
            gens_carried: 1,
            board_start_turn: 0,
            state: Minions::encode_state(&term),
            lv_pending: Vec::new(),
            final_pending: Vec::new(),
            glog_turns: Vec::new(),
        };
        let term_path = dir.path().join("term.bin");
        save_carryover(&term_path, meta, &[term_game]).unwrap();
        assert!(load_carryover(&term_path, meta).is_err());
    }

    #[test]
    fn carryover_multi_gen_conservation_outcomes_keep_tree_pcr_and_gamelog() {
        let dir = tempdir().unwrap();
        let pool_path = dir.path().join("openings.bin");
        let mut pool_states = Vec::new();
        for i in 0..16u64 {
            let mut ms = MinionsState::with_bid(3 + (i as i16 % 3));
            // Leave 6..7 turns remaining so games span across Gen 1 -> Gen 2 -> Gen 3.
            ms.turn = MAX_TURNS - 7 + (i as u16 % 2);
            ms.prime_nw_hist();
            pool_states.push(StepState::begin(&ms, 40_000 + i));
        }
        save_pool(&pool_path, &pool_states).unwrap();

        // Different deterministic evaluators per gen to simulate swapping in a newly trained net.
        struct GenShiftedEval {
            gen_tag: u64,
        }
        impl LatticeEval for GenShiftedEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let (mut exps, mut vals) = HashLatticeEval.both(reqs, states)?;
                let shift = (self.gen_tag as f32) * 0.01;
                for v in &mut vals {
                    v.v = (v.v + shift).clamp(0.05, 0.95);
                }
                for e in &mut exps {
                    e.value = (e.value + shift).clamp(0.05, 0.95);
                }
                Ok((exps, vals))
            }
        }

        // Helper running one generation through `Worker::run` + `load_carryover`/`save_carryover`
        // with deterministic stop after `stop_turns` new turns (or immediate drain if `drain=true`).
        struct StopAfterTurns {
            c: Arc<GenCounters>,
            stop: Arc<AtomicBool>,
            thresh_turns: u64,
            inner: GenShiftedEval,
        }
        impl LatticeEval for StopAfterTurns {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let total_turns =
                    self.c.turns.load(Relaxed) + self.c.pcr_fast_turns.load(Relaxed);
                if total_turns >= self.thresh_turns {
                    self.stop.store(true, Relaxed);
                }
                self.inner.both(reqs, states)
            }
        }

        let meta = CarryoverMeta {
            lview: true,
            lview_v2: false,
            t1_final: false,
            arb_roster: false,
            spells_v2: false,
        };
        let co1 = dir.path().join("co1.bin");
        let co2 = dir.path().join("co2.bin");

        let run_gen = |gen_idx: u64,
                       co_in: Option<PathBuf>,
                       co_out: Option<PathBuf>,
                       drain: bool,
                       stop_turns: u64| {
            let out = dir.path().join(format!("gen{gen_idx}"));
            let mut cfg = base_cfg(out.clone());
            cfg.from_start = false;
            cfg.pool = Some(pool_path.clone());
            cfg.games = 4;
            cfg.workers = 1;
            cfg.n1 = 10;
            cfg.inflight1 = 2;
            cfg.t1_min_visits = 4;
            cfg.keep_tree = true;
            cfg.pcr_prob = 0.65;
            cfg.pcr_n1 = 4;
            cfg.pcr_fast_value = true;
            cfg.drain_games = drain;
            cfg.carryover_in = co_in.clone();
            cfg.carryover_out = co_out.clone();
            cfg.game_log = true;
            cfg.temp1 = 0.0;
            cfg.dir1_frac = 0.0;
            cfg.seed = 1000 + gen_idx;
            cfg.t2_from_t1 = true;

            let t1_dir = out.join("t1");
            let t2_dir = out.join("t2");
            fs::create_dir_all(&t1_dir).unwrap();
            fs::create_dir_all(&t2_dir).unwrap();
            fs::create_dir_all(out.join("t1e")).unwrap();

            let loaded_pool = load_pool(&pool_path).unwrap();
            let pool = Mutex::new(loaded_pool.into_iter().rev().collect::<Vec<_>>());
            let loaded_co = match &co_in {
                Some(p) => load_carryover(p, meta).unwrap().games,
                None => Vec::new(),
            };
            let co_in_q = co_in
                .as_ref()
                .map(|_| Mutex::new(loaded_co.into_iter().rev().collect::<Vec<_>>()));
            let co_out_q = co_out.as_ref().map(|_| Mutex::new(Vec::<CarriedGame>::new()));

            let c = Arc::new(GenCounters::default());
            let stop = Arc::new(AtomicBool::new(false));
            let eval = StopAfterTurns {
                c: c.clone(),
                stop: stop.clone(),
                thresh_turns: stop_turns,
                inner: GenShiftedEval { gen_tag: gen_idx },
            };

            let mut wk = make_worker(&cfg, 3, false, 0, &t1_dir, &t2_dir, &c);
            wk.pool = Some(&pool);
            wk.carryover_in = co_in_q.as_ref();
            wk.carryover_out = co_out_q.as_ref();
            wk.run(&eval, &stop).unwrap();
            assert!(wk.lv_t1_pending.is_empty());

            let unpopped: Vec<CarriedGame> = co_in_q
                .map(|m| m.into_inner().unwrap().into_iter().rev().collect())
                .unwrap_or_default();
            if let (Some(p), Some(m)) = (&co_out, co_out_q) {
                let mut combined = Vec::new();
                for g in unpopped {
                    c.carryover_out_games.fetch_add(1, Relaxed);
                    c.carryover_out_records
                        .fetch_add(g.pending_records() as u64, Relaxed);
                    combined.push(g);
                }
                combined.extend(m.into_inner().unwrap());
                save_carryover(p, meta, &combined).unwrap();
            } else {
                assert!(unpopped.is_empty(), "drain gen must finish all carried-in games");
            }

            let left: Vec<StepState> = pool.into_inner().unwrap().into_iter().rev().collect();
            save_pool(&pool_path, &left).unwrap();

            let t1_recs = read_records(&t1_dir, "bin", b"MSTP", REC_BYTES);
            let glog_raw = fs::read_to_string(out.join("games/w00.jsonl")).unwrap();
            (c, t1_recs, glog_raw)
        };

        // Gen 1: pause after 6 turns (games have ~6-7 turns left -> active games pause mid-game).
        let (c1, r1, g1) = run_gen(1, None, Some(co1.clone()), false, 6);
        let saved1 = load_carryover(&co1, meta).unwrap().games;
        assert!(!saved1.is_empty(), "Gen 1 must pause active games into carryover");
        assert!(
            saved1.iter().any(|g| !g.lv_pending.is_empty()),
            "Gen 1 paused games must carry pending lv_t1 records"
        );
        assert_eq!(c1.t1_outcomes_unlabeled.load(Relaxed), 0);
        assert_eq!(c1.carryover_in_games.load(Relaxed), 0);
        assert_eq!(c1.carryover_out_games.load(Relaxed), saved1.len() as u64);

        // Gen 2: resume Gen 1's paused games on shifted net, pause again after 8 more turns.
        let (c2, r2, g2) = run_gen(2, Some(co1.clone()), Some(co2.clone()), false, 8);
        let saved2 = load_carryover(&co2, meta).unwrap().games;
        assert_eq!(c2.carryover_in_games.load(Relaxed), saved1.len() as u64);
        assert_eq!(c2.t1_outcomes_unlabeled.load(Relaxed), 0);
        assert!(!saved2.is_empty(), "Gen 2 must pause active games into co2");
        assert!(
            saved2.iter().any(|g| g.gens_carried >= 2),
            "expected at least one game to cross multiple gens (gens_carried >= 2)"
        );

        // Gen 3: resume Gen 2's paused games and drain to terminal so every game completes.
        let (c3, r3, g3) = run_gen(3, Some(co2.clone()), None, true, 1);
        assert_eq!(c3.carryover_in_games.load(Relaxed), saved2.len() as u64);
        assert_eq!(c3.t1_outcomes_unlabeled.load(Relaxed), 0);

        // Exact per-gen flow conservation: in_recs + full_turns + pcr_fv == labeled + out_recs!
        for (idx, c) in [(1, &c1), (2, &c2), (3, &c3)] {
            let lhs = c.carryover_in_records.load(Relaxed)
                + c.turns.load(Relaxed)
                + c.pcr_fast_value_records.load(Relaxed);
            let rhs = c.t1_outcomes_labeled.load(Relaxed) + c.carryover_out_records.load(Relaxed);
            assert_eq!(
                lhs, rhs,
                "Gen {idx} root record conservation mismatch: in+gen ({lhs}) != labeled+out ({rhs})"
            );
            assert_eq!(c.t1_outcomes_unlabeled.load(Relaxed), 0);
        }

        // Exact cross-gen total conservation: total emitted labeled roots == total generated roots!
        let total_generated_roots = c1.turns.load(Relaxed)
            + c2.turns.load(Relaxed)
            + c3.turns.load(Relaxed)
            + c1.pcr_fast_value_records.load(Relaxed)
            + c2.pcr_fast_value_records.load(Relaxed)
            + c3.pcr_fast_value_records.load(Relaxed);
        let total_labeled = c1.t1_outcomes_labeled.load(Relaxed)
            + c2.t1_outcomes_labeled.load(Relaxed)
            + c3.t1_outcomes_labeled.load(Relaxed);
        assert_eq!(total_labeled, total_generated_roots);
        assert!(total_labeled >= 15);

        // Every labeled record on disk has valid outcome_code + matching prior = outcome_z(code),
        // and 0 duplicate labeled root records across all 3 gens.
        let mut disk_labeled = 0u64;
        let mut seen_roots: HashSet<(u16, Vec<u8>)> = HashSet::new();
        for recs in [&r1, &r2, &r3] {
            for r in recs {
                let visits = u32::from(u16::from_le_bytes(r[2..4].try_into().unwrap()));
                let prior = f32::from_le_bytes(r[8..12].try_into().unwrap());
                let turn = u16::from_le_bytes(r[12..14].try_into().unwrap());
                let code = u16::from_le_bytes(r[OUTCOME_AT..OUTCOME_AT + 2].try_into().unwrap());
                if visits == 0 || code != 0 {
                    assert_ne!(code, 0, "visits==0 PCR fast-value record must be outcome-labeled");
                    assert!((prior - outcome_z(code)).abs() < 1e-6);
                    assert!(
                        seen_roots.insert((turn, r[16..].to_vec())),
                        "duplicate labeled root record across carryover gens at turn {turn}"
                    );
                    disk_labeled += 1;
                }
            }
        }
        assert_eq!(disk_labeled, total_labeled);

        // Explorer game logs: 0 unfinished games across all 3 gens, and total finished games == started games!
        let mut finished_glog_games = 0u64;
        let mut glog_turns_total = 0usize;
        for (idx, raw) in [(1, &g1), (2, &g2), (3, &g3)] {
            for line in raw.lines() {
                let v: Value = from_slice(line.as_bytes()).unwrap();
                assert!(
                    v.get("unfinished").is_none(),
                    "Gen {idx} game log must have 0 unfinished games under carryover"
                );
                assert_ne!(v["winner"].as_u64().unwrap(), 0);
                glog_turns_total += v["turns"].as_array().unwrap().len();
                finished_glog_games += 1;
            }
        }
        let total_started_games =
            c1.games.load(Relaxed) + c2.games.load(Relaxed) + c3.games.load(Relaxed);
        assert_eq!(
            finished_glog_games, total_started_games,
            "every started game must complete once in game_log across gens (no double-counting)"
        );
        assert_eq!(
            glog_turns_total as u64,
            c1.turns.load(Relaxed)
                + c2.turns.load(Relaxed)
                + c3.turns.load(Relaxed)
                + c1.pcr_fast_turns.load(Relaxed)
                + c2.pcr_fast_turns.load(Relaxed)
                + c3.pcr_fast_turns.load(Relaxed)
        );
    }

    #[test]
    fn carryover_t1_final_concurrency_shrink_and_validation_guards() {
        let dir = tempdir().unwrap();

        // 1. Validation guards in `generate`:
        let mut bad_drain = base_cfg(dir.path().join("bad_drain"));
        bad_drain.drain_games = true;
        bad_drain.carryover_out = Some(dir.path().join("co.bin"));
        assert!(generate(&bad_drain, Arc::new(HashLatticeEval)).is_err());

        let mut bad_step = base_cfg(dir.path().join("bad_step"));
        bad_step.stepwise = true;
        bad_step.carryover_out = Some(dir.path().join("co.bin"));
        assert!(generate(&bad_step, Arc::new(HashLatticeEval)).is_err());

        let mut bad_anch = base_cfg(dir.path().join("bad_anch"));
        bad_anch.anchor = true;
        bad_anch.carryover_in = Some(dir.path().join("co.bin"));
        assert!(generate(&bad_anch, Arc::new(HashLatticeEval)).is_err());

        // 2. `--t1-final` + carryover + concurrency shrink (4 games -> 1 game -> drain):
        let pool_path = dir.path().join("openings.bin");
        let mut pool_states = Vec::new();
        for i in 0..8u64 {
            let mut ms = MinionsState::with_bid(3);
            ms.turn = MAX_TURNS - 6;
            ms.prime_nw_hist();
            pool_states.push(StepState::begin(&ms, 55_000 + i));
        }
        save_pool(&pool_path, &pool_states).unwrap();
        let meta = CarryoverMeta {
            lview: true,
            lview_v2: false,
            t1_final: true,
            arb_roster: false,
            spells_v2: false,
        };
        let co1 = dir.path().join("tf_co1.bin");
        let co2 = dir.path().join("tf_co2.bin");

        struct StopAfterT1 {
            c: Arc<GenCounters>,
            stop: Arc<AtomicBool>,
            thresh: u64,
        }
        impl LatticeEval for StopAfterT1 {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                if self.c.turns.load(Relaxed) >= self.thresh {
                    self.stop.store(true, Relaxed);
                }
                HashLatticeEval.both(reqs, states)
            }
        }

        let run_tf = |tag: &str,
                      games_n: usize,
                      co_in: Option<PathBuf>,
                      co_out: Option<PathBuf>,
                      thresh: u64| {
            let out = dir.path().join(tag);
            let mut cfg = base_cfg(out.clone());
            cfg.from_start = false;
            cfg.pool = Some(pool_path.clone());
            cfg.games = games_n;
            cfg.workers = 1;
            cfg.n1 = 8;
            cfg.inflight1 = 2;
            cfg.t1_final = true;
            cfg.t1_min_visits = 0;
            cfg.keep_tree = false;
            cfg.carryover_in = co_in.clone();
            cfg.carryover_out = co_out.clone();
            cfg.temp1 = 0.0;
            cfg.dir1_frac = 0.0;
            cfg.t2_from_t1 = true;

            let t1_dir = out.join("t1");
            let t2_dir = out.join("t2");
            fs::create_dir_all(&t1_dir).unwrap();
            fs::create_dir_all(&t2_dir).unwrap();
            fs::create_dir_all(out.join("t1e")).unwrap();

            let loaded_pool = load_pool(&pool_path).unwrap();
            let pool = Mutex::new(loaded_pool.into_iter().rev().collect::<Vec<_>>());
            let loaded_co = match &co_in {
                Some(p) => load_carryover(p, meta).unwrap().games,
                None => Vec::new(),
            };
            let co_in_q = co_in
                .as_ref()
                .map(|_| Mutex::new(loaded_co.into_iter().rev().collect::<Vec<_>>()));
            let co_out_q = co_out.as_ref().map(|_| Mutex::new(Vec::<CarriedGame>::new()));

            let c = Arc::new(GenCounters::default());
            let stop = Arc::new(AtomicBool::new(false));
            let eval = StopAfterT1 {
                c: c.clone(),
                stop: stop.clone(),
                thresh,
            };
            let mut wk = make_worker(&cfg, 3, false, 0, &t1_dir, &t2_dir, &c);
            wk.pool = Some(&pool);
            wk.carryover_in = co_in_q.as_ref();
            wk.carryover_out = co_out_q.as_ref();
            wk.run(&eval, &stop).unwrap();
            assert_eq!(
                c.final_dropped.load(Relaxed),
                0,
                "t1_final with carryover must drop 0 records"
            );
            let unpopped: Vec<CarriedGame> = co_in_q
                .map(|m| m.into_inner().unwrap().into_iter().rev().collect())
                .unwrap_or_default();
            if let (Some(p), Some(m)) = (&co_out, co_out_q) {
                let mut combined = Vec::new();
                for g in unpopped {
                    c.carryover_out_games.fetch_add(1, Relaxed);
                    c.carryover_out_records
                        .fetch_add(g.pending_records() as u64, Relaxed);
                    combined.push(g);
                }
                combined.extend(m.into_inner().unwrap());
                save_carryover(p, meta, &combined).unwrap();
            } else {
                assert!(unpopped.is_empty());
            }
            c
        };

        // Gen 1: 4 concurrent games pause after 4 turns (0 games finished, 4 games carried out).
        let c1 = run_tf("tf1", 4, None, Some(co1.clone()), 4);
        let saved1 = load_carryover(&co1, meta).unwrap().games;
        assert_eq!(saved1.len(), 4);
        assert_eq!(c1.final_records.load(Relaxed), 0);

        // Gen 2: shrink concurrency from 4 -> 1 game, pause after 2 turns -> 3 unpopped games
        // must be preserved verbatim (with unchanged gens_carried == 1) alongside the 1 played
        // and paused game (gens_carried == 2).
        let c2 = run_tf("tf2", 1, Some(co1.clone()), Some(co2.clone()), 2);
        let saved2 = load_carryover(&co2, meta).unwrap().games;
        assert_eq!(saved2.len(), 4, "unpopped carried games must be preserved into co2");
        assert_eq!(
            saved2.iter().filter(|g| g.gens_carried == 1).count(),
            3,
            "unpopped games must not inflate gens_carried"
        );
        assert_eq!(
            saved2.iter().filter(|g| g.gens_carried == 2).count(),
            1,
            "the active played game must increment gens_carried to 2"
        );

        // Gen 3: 1 game slot with `--t1-final` and `co_out = None` drains ALL 4 carried games!
        let c3 = run_tf("tf3", 1, Some(co2.clone()), None, 1);
        let total_turns =
            c1.turns.load(Relaxed) + c2.turns.load(Relaxed) + c3.turns.load(Relaxed);
        let total_final = c1.final_records.load(Relaxed)
            + c2.final_records.load(Relaxed)
            + c3.final_records.load(Relaxed);
        assert_eq!(total_final, total_turns);
        assert_eq!(c3.final_games.load(Relaxed), 4);
    }

    #[test]
    fn carryover_generate_e2e_with_rooted_phase_and_default_off_parity() {
        let dir = tempdir().unwrap();
        let pool_path = dir.path().join("openings.bin");
        let mut pool_states = Vec::new();
        for i in 0..256u64 {
            let mut ms = MinionsState::with_bid(3 + (i as i16 % 2));
            ms.turn = MAX_TURNS - 6 + (i as u16 % 2);
            ms.prime_nw_hist();
            pool_states.push(StepState::begin(&ms, 70_000 + i));
        }
        save_pool(&pool_path, &pool_states).unwrap();

        // 1. End-to-end `generate()` across Gen 1 (--carryover, --rooted-frac 1.0) -> Gen 2 (--carryover-in + --drain-games):
        let co_path = dir.path().join("carryover.bin");
        let g1_out = dir.path().join("gen1");
        let mut cfg1 = base_cfg(g1_out.clone());
        cfg1.from_start = false;
        cfg1.pool = Some(pool_path.clone());
        cfg1.games = 3;
        cfg1.workers = 1;
        cfg1.n1 = 10;
        cfg1.inflight1 = 2;
        cfg1.t1_min_visits = 4;
        cfg1.keep_tree = true;
        cfg1.target_t1 = 4;
        cfg1.secs = 0.0;
        cfg1.rooted_frac = 1.0;
        cfg1.rooted_per_t1 = 1.0;
        cfg1.rooted_secs = 0.0;
        cfg1.rooted_tasks = 2;
        cfg1.rooted.n = 6;
        cfg1.rooted.inflight = 2;
        cfg1.game_log = true;
        cfg1.carryover_in = Some(co_path.clone());
        cfg1.carryover_out = Some(co_path.clone());
        cfg1.temp1 = 0.0;
        cfg1.dir1_frac = 0.0;
        cfg1.seed = 2001;
        generate(&cfg1, Arc::new(HashLatticeEval)).unwrap();

        assert!(co_path.exists(), "generate() must write carryover file on success");
        let meta = CarryoverMeta {
            lview: true,
            lview_v2: false,
            t1_final: false,
            arb_roster: false,
            spells_v2: false,
        };
        let carried = load_carryover(&co_path, meta).unwrap().games;
        assert!(!carried.is_empty(), "Gen 1 must carry paused games across gen boundary");
        let t2_g1 = read_records(&g1_out.join("t2"), "bin", b"MLT2", T2_REC_BYTES);
        assert!(!t2_g1.is_empty(), "Gen 1 rooted_phase must emit t2 records");

        // Gen 2 drains the carried games to completion using `--carryover-in` + `--drain-games`.
        let g2_out = dir.path().join("gen2");
        let mut cfg2 = cfg1.clone();
        cfg2.out = g2_out.clone();
        cfg2.carryover_in = Some(co_path.clone());
        cfg2.carryover_out = None;
        cfg2.drain_games = true;
        cfg2.target_t1 = 1;
        cfg2.seed = 2002;
        generate(&cfg2, Arc::new(HashLatticeEval)).unwrap();

        // Check every root record across Gen 1 + Gen 2 is outcome-labeled (0 unlabeled roots).
        let r1 = read_records(&g1_out.join("t1"), "bin", b"MSTP", REC_BYTES);
        let r2 = read_records(&g2_out.join("t1"), "bin", b"MSTP", REC_BYTES);
        let mut labeled = 0u64;
        for r in r1.iter().chain(r2.iter()) {
            let visits = u32::from(u16::from_le_bytes(r[2..4].try_into().unwrap()));
            let prior = f32::from_le_bytes(r[8..12].try_into().unwrap());
            let code = u16::from_le_bytes(r[OUTCOME_AT..OUTCOME_AT + 2].try_into().unwrap());
            if code != 0 {
                assert!(visits >= cfg1.n1);
                assert!((prior - outcome_z(code)).abs() < 1e-6);
                labeled += 1;
            }
        }
        assert!(labeled >= 4, "expected labeled full-turn roots across Gen 1 + Gen 2");
        let glog1 = fs::read_to_string(g1_out.join("games/w00.jsonl")).unwrap();
        let glog2 = fs::read_to_string(g2_out.join("games/w00.jsonl")).unwrap();
        for line in glog1.lines().chain(glog2.lines()) {
            let v: Value = from_slice(line.as_bytes()).unwrap();
            assert!(v.get("unfinished").is_none());
        }

        // 2. Default-off parity: identical pool + deterministic stop produces bit-for-bit identical
        //    t1 records between carryover=None and carryover_in=Some(empty) (0 RNG perturbation).
        let loaded_once: Vec<StepState> = pool_states[..4].to_vec();
        let run_parity = |tag: &str, with_empty_co_in: bool| {
            let out = dir.path().join(tag);
            let t1_dir = out.join("t1");
            let t2_dir = out.join("t2");
            fs::create_dir_all(&t1_dir).unwrap();
            fs::create_dir_all(&t2_dir).unwrap();
            fs::create_dir_all(out.join("t1e")).unwrap();
            let mut c = base_cfg(out.clone());
            c.from_start = false;
            c.games = 2;
            c.workers = 1;
            c.n1 = 8;
            c.inflight1 = 2;
            c.drain_games = true;
            c.temp1 = 0.0;
            c.dir1_frac = 0.0;
            c.t2_from_t1 = true;
            c.seed = 3003;
            let pool = Mutex::new(loaded_once.iter().rev().cloned().collect::<Vec<_>>());
            let empty_co = with_empty_co_in.then(|| Mutex::new(Vec::<CarriedGame>::new()));
            let ctr = Arc::new(GenCounters::default());
            let stop = Arc::new(AtomicBool::new(false));
            struct StopOnceStarted {
                ctr: Arc<GenCounters>,
                stop: Arc<AtomicBool>,
            }
            impl LatticeEval for StopOnceStarted {
                fn both(
                    &self,
                    reqs: &[ExpandReq],
                    states: &[&StepState],
                ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                    if self.ctr.games.load(Relaxed) > 0 {
                        self.stop.store(true, Relaxed);
                    }
                    HashLatticeEval.both(reqs, states)
                }
            }
            let eval = StopOnceStarted {
                ctr: ctr.clone(),
                stop: stop.clone(),
            };
            let mut wk = make_worker(&c, 3, false, 0, &t1_dir, &t2_dir, &ctr);
            wk.pool = Some(&pool);
            wk.carryover_in = empty_co.as_ref();
            wk.run(&eval, &stop).unwrap();
            read_records(&t1_dir, "bin", b"MSTP", REC_BYTES)
        };
        let ra = run_parity("def_off", false);
        let rb = run_parity("def_empty_co", true);
        assert!(!ra.is_empty());
        assert_eq!(ra, rb);
    }

    #[test]
    fn carryover_keep_tree_zero_cross_gen_duplicates_on_resumed_subtree() {
        let dir = tempdir().unwrap();
        let mut ms = MinionsState::with_bid(3);
        ms.turn = MAX_TURNS - 5;
        ms.prime_nw_hist();
        let start = StepState::begin(&ms, 88_001);

        let make_cfg = |out: PathBuf, drain: bool, co_in: Option<PathBuf>, co_out: Option<PathBuf>| {
            let mut c = base_cfg(out);
            c.from_start = false;
            c.games = 1;
            c.workers = 1;
            c.n1 = 24;
            c.inflight1 = 2;
            c.t1.pw_c = 1.5;
            c.t1.pw_alpha = 0.5;
            c.t1.pw_c_deep = 1.5;
            c.t1_min_visits = 2;
            c.energy_min_visits = 2;
            c.keep_tree = true;
            c.drain_games = drain;
            c.carryover_in = co_in;
            c.carryover_out = co_out;
            c.temp1 = 0.0;
            c.dir1_frac = 0.0;
            c.t2_from_t1 = true;
            c.seed = 4004;
            c
        };

        struct StopAfterTurns {
            c: Arc<GenCounters>,
            stop: Arc<AtomicBool>,
            thresh: u64,
        }
        impl LatticeEval for StopAfterTurns {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                if self.c.turns.load(Relaxed) >= self.thresh {
                    self.stop.store(true, Relaxed);
                }
                HashLatticeEval.both(reqs, states)
            }
        }

        // Pause after Turn 1 finishes (while `reroot(pick)` holds the kept subtree of `S_{t+1}`),
        // then resume `S_{t+1}` fresh in Gen 2 and drain to completion.
        let co_path = dir.path().join("co_kt.bin");
        let meta = CarryoverMeta {
            lview: true,
            lview_v2: false,
            t1_final: false,
            arb_roster: false,
            spells_v2: false,
        };
        let g1_out = dir.path().join("kt_g1");
        let g1_cfg = make_cfg(g1_out.clone(), false, None, Some(co_path.clone()));
        fs::create_dir_all(g1_out.join("t1")).unwrap();
        fs::create_dir_all(g1_out.join("t2")).unwrap();
        fs::create_dir_all(g1_out.join("t1e")).unwrap();
        let c_g1 = Arc::new(GenCounters::default());
        let stop_1 = Arc::new(AtomicBool::new(false));
        let pool_1 = Mutex::new(vec![start.clone()]);
        let co_out_1 = Mutex::new(Vec::<CarriedGame>::new());
        let eval_1 = StopAfterTurns {
            c: c_g1.clone(),
            stop: stop_1.clone(),
            thresh: 1,
        };
        let mut wk_1 = make_worker(
            &g1_cfg,
            3,
            false,
            0,
            &g1_out.join("t1"),
            &g1_out.join("t2"),
            &c_g1,
        );
        wk_1.pool = Some(&pool_1);
        wk_1.carryover_out = Some(&co_out_1);
        wk_1.run(&eval_1, &stop_1).unwrap();
        let paused = co_out_1.into_inner().unwrap();
        assert_eq!(paused.len(), 1);
        save_carryover(&co_path, meta, &paused).unwrap();

        let g2_out = dir.path().join("kt_g2");
        let g2_cfg = make_cfg(g2_out.clone(), true, Some(co_path.clone()), None);
        fs::create_dir_all(g2_out.join("t1")).unwrap();
        fs::create_dir_all(g2_out.join("t2")).unwrap();
        fs::create_dir_all(g2_out.join("t1e")).unwrap();
        let c_g2 = Arc::new(GenCounters::default());
        let stop_2 = Arc::new(AtomicBool::new(false));
        let co_in_2 = Mutex::new(
            load_carryover(&co_path, meta)
                .unwrap()
                .games
                .into_iter()
                .rev()
                .collect::<Vec<_>>(),
        );
        let eval_2 = StopAfterTurns {
            c: c_g2.clone(),
            stop: stop_2.clone(),
            thresh: 1,
        };
        let mut wk_2 = make_worker(
            &g2_cfg,
            3,
            false,
            0,
            &g2_out.join("t1"),
            &g2_out.join("t2"),
            &c_g2,
        );
        wk_2.carryover_in = Some(&co_in_2);
        wk_2.run(&eval_2, &stop_2).unwrap();

        // Across Gen 1 + Gen 2 combined, EVERY emitted `(turn, features)` record (both interior
        // `code=0` AND labeled roots `code!=0`) must be unique — zero cross-gen duplication of
        // `S_{t+2}` children from the aborted partial search!
        let g1_recs = read_records(&g1_out.join("t1"), "bin", b"MSTP", REC_BYTES);
        let g2_recs = read_records(&g2_out.join("t1"), "bin", b"MSTP", REC_BYTES);
        let mut seen_all: HashSet<(u16, Vec<u8>)> = HashSet::new();
        let mut interior_cnt = 0usize;
        let mut labeled_cnt = 0u64;
        for r in g1_recs.iter().chain(g2_recs.iter()) {
            let turn = u16::from_le_bytes(r[12..14].try_into().unwrap());
            let code = u16::from_le_bytes(r[OUTCOME_AT..OUTCOME_AT + 2].try_into().unwrap());
            assert!(
                seen_all.insert((turn, r[16..].to_vec())),
                "duplicate t1 record across pause/resume boundary at turn {turn} (code={code})"
            );
            if code == 0 {
                interior_cnt += 1;
            } else {
                labeled_cnt += 1;
            }
        }
        assert!(interior_cnt > 0, "expected interior records across Gen 1 + Gen 2");
        assert_eq!(c_g1.t1_outcomes_unlabeled.load(Relaxed), 0);
        assert_eq!(c_g2.t1_outcomes_unlabeled.load(Relaxed), 0);
        assert_eq!(
            labeled_cnt,
            c_g1.turns.load(Relaxed) + c_g2.turns.load(Relaxed)
        );
    }

    /// Perspective-consistent constant evaluator: returns `self.0` for side 0 (`!flipped`)
    /// and `1.0 - self.0` for side 1 (`flipped`), so values agree across plies.
    struct SideValueEval(f32);

    impl LatticeEval for SideValueEval {
        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let (outs, mut vals) = HashLatticeEval.both(reqs, states)?;
            for (st, val) in states.iter().zip(&mut vals) {
                val.v = if st.flipped { 1.0 - self.0 } else { self.0 };
            }
            Ok((outs, vals))
        }
    }

    /// Adaptive decided-turn early stop (`--decided-n1`, `--decided-margin`, `--decided-spread`,
    /// `--decided-skip-rooted`):
    /// - `is_decided_turn` checks margin + flat Q spread (handling `n_kids <= 1` and `m == 2`).
    /// - Decided turns stop early at `decided_n1`, pick greedily (ignoring `temp1`/`dir1`),
    ///   increment `decided_stops`, still emit `t1` records, respect `energy_min_visits` and
    ///   `decided_skip_rooted`, and handle `keep_tree` inherited `started >= decided_n1`.
    /// - Competitive turns (`|root_q - 0.5| < margin`) do NOT stop early and still queue `rooted_q`.
    #[test]
    fn decided_turn_stops_early_greedy_pick_skip_rooted_and_competitive_no_stop() {
        let mut rng = ChaCha8Rng::seed_from_u64(7110);
        let pos = random_opening(8, 1.0884, &mut rng).0;

        // 1. Direct unit checks on `is_decided_turn` edge cases.
        let mut t_edge = Tier1::new(StepState::begin(&pos, 11), T1Params::default());
        t_edge.run(&HashLatticeEval, 12).unwrap();
        assert!(t_edge.nodes[0].children.len() >= 4);
        // Helper to set root Q and first `qs.len()` children's root-mover Q values.
        let set_qs = |t: &mut Tier1, root_q: f64, root_qs: &[f64]| {
            t.nodes[0].pm = Some(root_q);
            t.nodes[0].children.truncate(root_qs.len());
            let kids = t.nodes[0].children.clone();
            for (&c, &rq) in kids.iter().zip(root_qs.iter()) {
                let cn = &mut t.nodes[c as usize];
                cn.n = 2;
                cn.pm = Some(1.0 - rq);
            }
        };
        // Competitive root_q: false.
        let mut t1 = Tier1::new(StepState::begin(&pos, 11), T1Params::default());
        t1.run(&HashLatticeEval, 12).unwrap();
        set_qs(&mut t1, 0.50, &[0.50, 0.50, 0.50, 0.50]);
        assert!(!is_decided_turn(&t1, 0.23, 0.02, 0));
        // Decided winning, flat spread: true.
        set_qs(&mut t1, 0.80, &[0.79, 0.80, 0.805, 0.81]);
        assert!(is_decided_turn(&t1, 0.23, 0.02, 0));
        // Decided losing, flat spread: true.
        set_qs(&mut t1, 0.20, &[0.19, 0.20, 0.205, 0.21]);
        assert!(is_decided_turn(&t1, 0.23, 0.02, 0));
        // Decided winning, wide spread (one winning move, rest losing): false.
        set_qs(&mut t1, 0.80, &[0.20, 0.30, 0.40, 0.90]);
        assert!(!is_decided_turn(&t1, 0.23, 0.02, 0));
        // Exactly 2 children with wide spread: must NOT falsely treat p75 == best.
        set_qs(&mut t1, 0.80, &[0.10, 0.90]);
        assert!(!is_decided_turn(&t1, 0.23, 0.02, 0));
        // Exactly 1 visited child on decided root: spread == 0.0 <= 0.02 -> true.
        set_qs(&mut t1, 0.80, &[0.80]);
        assert!(is_decided_turn(&t1, 0.23, 0.02, 0));

        // 2. End-to-end decided turn: stops at `decided_n1`, increments `decided_stops`,
        // emits `t1`, filters `t1e` below `energy_min_visits`, skips `rooted_q`, and
        // handles `keep_tree` inherited `started >= decided_n1` cleanly.
        let td_dec = tempdir().unwrap();
        let mut cfg_dec = base_cfg(td_dec.path().to_path_buf());
        cfg_dec.n1 = 20;
        cfg_dec.inflight1 = 1;
        cfg_dec.decided_n1 = 5;
        cfg_dec.decided_margin = 0.23;
        cfg_dec.decided_spread = 0.02;
        cfg_dec.decided_skip_rooted = true;
        cfg_dec.rooted_frac = 1.0;
        cfg_dec.energy_min_visits = 15;
        cfg_dec.temp1 = 5.0;
        cfg_dec.dir1_frac = 0.5;
        cfg_dec.keep_tree = true;
        fs::create_dir_all(cfg_dec.out.join("t1")).unwrap();
        fs::create_dir_all(cfg_dec.out.join("t2")).unwrap();
        fs::create_dir_all(cfg_dec.out.join("t1e")).unwrap();
        let c_dec = GenCounters::default();
        let rq_dec: Mutex<Vec<RootedGroup>> = Mutex::new(Vec::new());
        let mut wk_dec = make_worker(
            &cfg_dec,
            3,
            false,
            0,
            &cfg_dec.out.join("t1"),
            &cfg_dec.out.join("t2"),
            &c_dec,
        );
        wk_dec.rooted_q = Some(&rq_dec);
        let eval_dec = SideValueEval(0.85); // side 0 wins (0.85), side 1 loses (0.15) -> |root_q - 0.5| = 0.35 >= 0.23
        let mut tasks = vec![wk_dec.search(StepState::begin(&pos, 31), None)];
        let mut deferred = Vec::new();
        for _ in 0..400 {
            if c_dec.turns.load(Relaxed) >= 1 {
                break;
            }
            let inf = wk_dec.submit_round(&mut tasks, &mut deferred, &eval_dec).unwrap();
            wk_dec.feed(&mut tasks, inf).unwrap();
        }
        assert_eq!(c_dec.turns.load(Relaxed), 1);
        assert_eq!(c_dec.decided_stops.load(Relaxed), 1);
        assert_eq!(c_dec.t1_records.load(Relaxed), 1, "decided turn must still emit t1 record");
        assert_eq!(
            c_dec.energy_groups.load(Relaxed),
            0,
            "decided turn below energy_min_visits must skip root t1e"
        );
        assert!(
            rq_dec.lock().unwrap().is_empty(),
            "--decided-skip-rooted must skip queueing rooted_q"
        );
        // Check that the pending `t1` record stopped at `decided_n1 + 1` (6), well below `n1 = 20`.
        let pending_recs = wk_dec.lv_t1_pending.values().next().unwrap();
        let rec_visits = u16::from_le_bytes(pending_recs[0].0[2..4].try_into().unwrap());
        assert_eq!(
            u32::from(rec_visits),
            cfg_dec.decided_n1 + 1,
            "decided turn must stop at decided_n1 + 1 visits"
        );

        // Inherited `started >= decided_n1` edge case under `--keep-tree`:
        // pre-populate a decided tree with `started = 10 >= decided_n1 = 5` and verify
        // a single `advance` immediately triggers decided stop with 0 extra visits.
        let mut t_kept = Tier1::new(StepState::begin(&pos, 32), wk_dec.t1_params());
        t_kept.run(&eval_dec, 10).unwrap();
        let n_before = t_kept.nodes[0].n;
        let mut kept_task = Task::Search {
            t1: t_kept,
            real_state: None,
            started: 10,
            vis: Vec::new(),
            step: 0,
            recorded: NONE,
            cur: 0,
            trail: Vec::new(),
            rank: None,
            full_turn: true,
            decided: DecidedState::Pending,
        };
        let next = wk_dec.advance(&mut kept_task).unwrap();
        assert!(
            matches!(next, Next::Replace(_)),
            "kept tree with started >= decided_n1 on decided position must finish immediately"
        );
        assert_eq!(c_dec.decided_stops.load(Relaxed), 2);
        let kept_pending = wk_dec.lv_t1_pending.get(&32).unwrap();
        let kept_visits = u16::from_le_bytes(kept_pending[0].0[2..4].try_into().unwrap());
        assert_eq!(u32::from(kept_visits), n_before);

        // 3. Greedy pick check: with huge `temp1` and `dir1_frac`, decided stop ALWAYS picks
        // the argmax root child (never blunders to low-visit kids).
        for seed in 0..8u64 {
            let td_g = tempdir().unwrap();
            let mut cfg_g = base_cfg(td_g.path().to_path_buf());
            cfg_g.temp1 = 50.0;
            cfg_g.dir1_frac = 0.9;
            cfg_g.rooted_frac = 1.0;
            cfg_g.decided_skip_rooted = seed % 2 == 0;
            cfg_g.keep_tree = true;
            fs::create_dir_all(cfg_g.out.join("t1")).unwrap();
            fs::create_dir_all(cfg_g.out.join("t2")).unwrap();
            fs::create_dir_all(cfg_g.out.join("t1e")).unwrap();
            let c_g = GenCounters::default();
            let rq_g: Mutex<Vec<RootedGroup>> = Mutex::new(Vec::new());
            cfg_g.seed = 500 + seed;
            let mut wk_g = make_worker(
                &cfg_g,
                3,
                false,
                0,
                &cfg_g.out.join("t1"),
                &cfg_g.out.join("t2"),
                &c_g,
            );
            wk_g.rooted_q = Some(&rq_g);
            let mut tg = Tier1::new(StepState::begin(&pos, 70 + seed), wk_g.t1_params());
            tg.run(&eval_dec, 12).unwrap();
            assert!(tg.nodes[0].children.len() >= 3);
            let best_child = tg.nodes[0].children[1];
            let kids = tg.nodes[0].children.clone();
            for c in kids {
                tg.nodes[c as usize].n = if c == best_child { 50 } else { 1 };
            }
            let expected_post = tg.nodes[best_child as usize].state.clone();
            let Next::Replace(rep) = wk_g.finish_turn_ex(&mut tg, true, true).unwrap() else {
                panic!("expected Next::Replace");
            };
            assert_eq!(c_g.decided_stops.load(Relaxed), 1);
            if cfg_g.decided_skip_rooted {
                assert!(rq_g.lock().unwrap().is_empty());
            } else {
                assert!(!rq_g.lock().unwrap().is_empty());
            }
            if let Some(Task::Search { t1: next_t1, .. }) = rep.first() {
                assert_eq!(
                    next_t1.nodes[0].state.base.state, expected_post.base.state,
                    "decided stop must always pick greedy argmax child"
                );
            }
        }

        // 4. Competitive position (`v = 0.50` -> `|root_q - 0.5| = 0.0 < 0.23`): must NOT stop
        // early, runs full `n1`, increments `decided_stops` by 0, and queues `rooted_q`.
        let td_cmp = tempdir().unwrap();
        let mut cfg_cmp = base_cfg(td_cmp.path().to_path_buf());
        cfg_cmp.n1 = 14;
        cfg_cmp.inflight1 = 1;
        cfg_cmp.decided_n1 = 5;
        cfg_cmp.decided_margin = 0.23;
        cfg_cmp.decided_spread = 0.02;
        cfg_cmp.decided_skip_rooted = true;
        cfg_cmp.rooted_frac = 1.0;
        fs::create_dir_all(cfg_cmp.out.join("t1")).unwrap();
        fs::create_dir_all(cfg_cmp.out.join("t2")).unwrap();
        fs::create_dir_all(cfg_cmp.out.join("t1e")).unwrap();
        let c_cmp = GenCounters::default();
        let rq_cmp: Mutex<Vec<RootedGroup>> = Mutex::new(Vec::new());
        let mut wk_cmp = make_worker(
            &cfg_cmp,
            3,
            false,
            0,
            &cfg_cmp.out.join("t1"),
            &cfg_cmp.out.join("t2"),
            &c_cmp,
        );
        wk_cmp.rooted_q = Some(&rq_cmp);
        let eval_cmp = SideValueEval(0.50);
        let mut tasks_cmp = vec![wk_cmp.search(StepState::begin(&pos, 41), None)];
        let mut def_cmp = Vec::new();
        for _ in 0..400 {
            if c_cmp.turns.load(Relaxed) >= 1 {
                break;
            }
            let inf = wk_cmp
                .submit_round(&mut tasks_cmp, &mut def_cmp, &eval_cmp)
                .unwrap();
            wk_cmp.feed(&mut tasks_cmp, inf).unwrap();
        }
        assert_eq!(c_cmp.turns.load(Relaxed), 1);
        assert_eq!(
            c_cmp.decided_stops.load(Relaxed),
            0,
            "competitive position must not trigger decided stop"
        );
        assert!(
            !rq_cmp.lock().unwrap().is_empty(),
            "competitive position must still queue rooted_q"
        );
        let cmp_recs = wk_cmp.lv_t1_pending.values().next().unwrap();
        let cmp_visits = u16::from_le_bytes(cmp_recs[0].0[2..4].try_into().unwrap());
        assert_eq!(
            u32::from(cmp_visits),
            cfg_cmp.n1 + 1,
            "competitive position must complete full n1 visits"
        );
    }

    /// `--latgen-core-pool-burst` wires `CorePool` Stage-1 energy screening + Stage-2 value bursts
    /// into `latgen` self-play cleanly, while staying 100% legacy-off when `false`.
    #[test]
    fn latgen_core_pool_burst_opt_in_and_stage1_stage2_wiring() {
        let mut rng = ChaCha8Rng::seed_from_u64(7120);
        let pos = random_opening(8, 1.0884, &mut rng).0;

        let run_case = |enable_latgen_burst: bool, screen: u32| -> (u64, u64, u64) {
            let td = tempdir().unwrap();
            let mut cfg = base_cfg(td.path().to_path_buf());
            cfg.n1 = 28;
            cfg.inflight1 = 4;
            cfg.latgen_core_pool_burst = enable_latgen_burst;
            cfg.t1 = T1Params {
                pw_c: 4.0,
                pw_alpha: 0.5,
                core_pool: true,
                core_pool_c: 2.5,
                core_pool_burst: 6,
                core_pool_burst_min_revisits: 1,
                core_pool_burst_screen: screen,
                core_pool_ew: 0.025,
                value_prior_tau: 100.0,
                quick: true,
                quick_visited_plain: true,
                ..T1Params::default()
            };
            fs::create_dir_all(cfg.out.join("t1")).unwrap();
            fs::create_dir_all(cfg.out.join("t2")).unwrap();
            fs::create_dir_all(cfg.out.join("t1e")).unwrap();
            let c = GenCounters::default();
            let mut wk = make_worker(
                &cfg,
                3,
                false,
                0,
                &cfg.out.join("t1"),
                &cfg.out.join("t2"),
                &c,
            );
            let mut tasks = vec![wk.search(StepState::begin(&pos, 51), None)];
            let mut deferred = Vec::new();
            let mut burst_snapshot = (0u64, 0u64, 0u64);
            for _ in 0..800 {
                if let Some(Task::Search { t1, .. }) = tasks.first() {
                    burst_snapshot = (
                        burst_snapshot.0.max(t1.stats.core_pool_burst),
                        burst_snapshot.1.max(t1.stats.core_pool_burst_screened),
                        burst_snapshot.2.max(t1.stats.core_pool_burst_kept),
                    );
                }
                if c.turns.load(Relaxed) >= 1 {
                    break;
                }
                let inf = wk
                    .submit_round(&mut tasks, &mut deferred, &HashLatticeEval)
                    .unwrap();
                wk.feed(&mut tasks, inf).unwrap();
            }
            assert_eq!(c.turns.load(Relaxed), 1, "turn must complete cleanly");
            burst_snapshot
        };

        // Legacy default (`latgen_core_pool_burst = false`): 0 bursts fired in latgen.
        let (off_burst, off_screened, off_kept) = run_case(false, 2);
        assert_eq!(off_burst, 0);
        assert_eq!(off_screened, 0);
        assert_eq!(off_kept, 0);

        // Opt-in with Stage-1 screening (`screen = 2`): bursts fire, screen via `Req::T1Energy`,
        // and promote top-K to Stage-2 `Req::T1Value`.
        let (on_burst, on_screened, on_kept) = run_case(true, 2);
        assert!(on_burst > 0, "opt-in latgen burst must fire");
        assert!(on_screened > 0, "Stage-1 energy screening must run");
        assert!(on_kept > 0, "Stage-1 screening must keep top-K for Stage-2");

        // Opt-in direct Stage-2 (`screen = 0`): bursts fire with 0 Stage-1 screening.
        let (dir_burst, dir_screened, dir_kept) = run_case(true, 0);
        assert!(dir_burst > 0, "direct Stage-2 latgen burst must fire");
        assert_eq!(dir_screened, 0);
        assert_eq!(dir_kept, 0);

        // Regression check: pending/in-flight burst sinks (`busy = true, value = None`) MUST have
        // `busy` cleared before `finish_turn_inner` steals `t1.nodes[0].lattice` for `Task::Walk`,
        // and `budget_left == 0` must not queue new bursts.
        let td_w = tempdir().unwrap();
        let mut cfg_w = base_cfg(td_w.path().to_path_buf());
        cfg_w.latgen_core_pool_burst = true;
        cfg_w.rooted_frac = 0.0; // default walk mode: steals root lattice into `Task::Walk`
        cfg_w.walk.n2 = 2;
        cfg_w.t1 = T1Params {
            pw_c: 4.0,
            pw_alpha: 0.5,
            core_pool: true,
            core_pool_c: 2.5,
            core_pool_burst: 6,
            core_pool_burst_min_revisits: 1,
            core_pool_burst_screen: 2,
            core_pool_ew: 0.025,
            value_prior_tau: 100.0,
            quick: true,
            quick_visited_plain: true,
            ..T1Params::default()
        };
        fs::create_dir_all(cfg_w.out.join("t1")).unwrap();
        fs::create_dir_all(cfg_w.out.join("t2")).unwrap();
        fs::create_dir_all(cfg_w.out.join("t1e")).unwrap();
        let c_w = GenCounters::default();
        let mut wk_w = make_worker(
            &cfg_w,
            3,
            false,
            0,
            &cfg_w.out.join("t1"),
            &cfg_w.out.join("t2"),
            &c_w,
        );
        let mut t_w = Tier1::new(StepState::begin(&pos, 61), wk_w.t1_params());
        // Run enough visits so at least one root Core has revisits >= 1, then clear pool.
        t_w.run(&HashLatticeEval, 20).unwrap();
        t_w.clear_core_pool();
        // With `budget_left == 0`, `poll_core_pool_burst` must NOT queue a brand-new burst.
        t_w.budget_left = 0;
        let (e0, v0) = t_w.poll_core_pool_burst();
        assert!(e0.is_empty() && v0.is_empty(), "budget_left=0 must not queue new bursts");
        // With `budget_left > 0`, `poll_core_pool_burst` leaves uncompleted Stage-1 burst sinks
        // marked `busy = true, value = None` in the root lattice.
        t_w.budget_left = 10;
        let (e1, v1) = t_w.poll_core_pool_burst();
        assert!(!e1.is_empty() || !v1.is_empty(), "expected pending burst sinks");
        assert!(
            t_w.lattice(0).nodes.iter().any(|nd| nd.busy),
            "expected busy burst sink before finish_turn_ex"
        );
        // `finish_turn_ex` must clear all `busy` flags before handing `lattice` to `Task::Walk`.
        let Next::Replace(rep) = wk_w.finish_turn_ex(&mut t_w, true, false).unwrap() else {
            panic!("expected Next::Replace");
        };
        let mut walk_tasks: Vec<Task> = rep
            .into_iter()
            .filter(|t| matches!(t, Task::Walk { .. }))
            .collect();
        assert_eq!(walk_tasks.len(), 1, "expected Task::Walk from stolen root lattice");
        if let Task::Walk { lat, .. } = &walk_tasks[0] {
            assert!(
                lat.nodes.iter().all(|nd| !nd.busy),
                "stolen Task::Walk lattice must have 0 dangling busy burst sinks"
            );
        }
        // Drive `Task::Walk` to completion to confirm zero infinite hang (no empty-req stall).
        let mut def_w = Vec::new();
        for _ in 0..1000 {
            if walk_tasks.is_empty() {
                break;
            }
            let inf = wk_w
                .submit_round(&mut walk_tasks, &mut def_w, &HashLatticeEval)
                .unwrap();
            if !walk_tasks.is_empty() {
                assert!(
                    !inf.ex_idx.is_empty() || !inf.val_idx.is_empty(),
                    "Task::Walk stalled with 0 requests in flight"
                );
            }
            wk_w.feed(&mut walk_tasks, inf).unwrap();
        }
        assert!(walk_tasks.is_empty(), "Task::Walk must finish cleanly without hanging");
    }

    /// `--decided-min-turn` gates BOTH `decided-n1` early stop AND `--decided-skip-rooted`.
    #[test]
    fn decided_min_turn_gates_early_stop_and_skip_rooted() {
        let mut pos_early = Minions::initial_state();
        pos_early.turn = 13;
        let mut pos_at = Minions::initial_state();
        pos_at.turn = 14;
        let eval_dec = SideValueEval(0.85);

        let run_one = |pos: &MinionsState| -> (u64, u32, usize) {
            let td = tempdir().unwrap();
            let mut cfg = base_cfg(td.path().to_path_buf());
            cfg.n1 = 16;
            cfg.inflight1 = 1;
            cfg.decided_n1 = 5;
            cfg.decided_margin = 0.23;
            cfg.decided_spread = 0.02;
            cfg.decided_skip_rooted = true;
            cfg.decided_min_turn = 14;
            cfg.rooted_frac = 1.0;
            fs::create_dir_all(cfg.out.join("t1")).unwrap();
            fs::create_dir_all(cfg.out.join("t2")).unwrap();
            let c = GenCounters::default();
            let rq: Mutex<Vec<RootedGroup>> = Mutex::new(Vec::new());
            let mut wk = make_worker(
                &cfg,
                3,
                false,
                0,
                &cfg.out.join("t1"),
                &cfg.out.join("t2"),
                &c,
            );
            wk.rooted_q = Some(&rq);
            let mut tasks = vec![wk.search(StepState::begin(pos, 71), None)];
            let mut def = Vec::new();
            for _ in 0..400 {
                if c.turns.load(Relaxed) >= 1 {
                    break;
                }
                let inf = wk.submit_round(&mut tasks, &mut def, &eval_dec).unwrap();
                wk.feed(&mut tasks, inf).unwrap();
            }
            assert_eq!(c.turns.load(Relaxed), 1);
            let pending_recs = wk.lv_t1_pending.values().next().unwrap();
            let rec_visits = u32::from(u16::from_le_bytes(pending_recs[0].0[2..4].try_into().unwrap()));
            let queued = rq.lock().unwrap().len();
            (c.decided_stops.load(Relaxed), rec_visits, queued)
        };

        // Turn 13 < decided_min_turn (14): no early stop, full n1 + 1 visits, rooted_q queued.
        let (stops_13, vis_13, rq_13) = run_one(&pos_early);
        assert_eq!(stops_13, 0, "turn < decided_min_turn must not early-stop");
        assert_eq!(vis_13, 17, "turn < decided_min_turn must run full n1 + 1 visits");
        assert!(rq_13 > 0, "turn < decided_min_turn must still queue rooted_q");

        // Turn 14 >= decided_min_turn (14): early stop at decided_n1 + 1, rooted_q skipped.
        let (stops_14, vis_14, rq_14) = run_one(&pos_at);
        assert_eq!(stops_14, 1, "turn >= decided_min_turn must early-stop");
        assert_eq!(vis_14, 6, "turn >= decided_min_turn must stop at decided_n1 + 1");
        assert_eq!(rq_14, 0, "turn >= decided_min_turn must skip rooted_q");

        // Direct `finish_turn_ex(..., decided_stopped = true)` at turn 13 still honors `decided_min_turn`
        // for `decided_skip_rooted`.
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.decided_skip_rooted = true;
        cfg.decided_min_turn = 14;
        cfg.rooted_frac = 1.0;
        fs::create_dir_all(cfg.out.join("t1")).unwrap();
        fs::create_dir_all(cfg.out.join("t2")).unwrap();
        let c = GenCounters::default();
        let rq: Mutex<Vec<RootedGroup>> = Mutex::new(Vec::new());
        let mut wk = make_worker(&cfg, 3, false, 0, &cfg.out.join("t1"), &cfg.out.join("t2"), &c);
        wk.rooted_q = Some(&rq);
        let mut t1 = Tier1::new(StepState::begin(&pos_early, 73), wk.t1_params());
        t1.run(&eval_dec, 6).unwrap();
        let _ = wk.finish_turn_ex(&mut t1, true, true).unwrap();
        assert!(
            !rq.lock().unwrap().is_empty(),
            "decided_skip_rooted must remain gated when turn < decided_min_turn"
        );
    }

    /// `--t1-early-n1` / `--t1-early-turns` per-turn budget calculation, `keep_tree` boundary
    /// transition (`turn 7 -> turn 8`), and `decided_n1` comparison against the per-turn budget.
    #[test]
    fn t1_early_n1_budget_keep_tree_and_decided_interaction() {
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.n1 = 10;
        cfg.pcr_prob = 0.5;
        cfg.pcr_n1 = 4;
        cfg.t1_early_n1 = 0;
        cfg.t1_early_turns = 8;
        fs::create_dir_all(cfg.out.join("t1")).unwrap();
        fs::create_dir_all(cfg.out.join("t2")).unwrap();
        let c = GenCounters::default();
        let wk_off = make_worker(&cfg, 3, false, 0, &cfg.out.join("t1"), &cfg.out.join("t2"), &c);
        for turn in [0u16, 4, 7, 8, 15] {
            assert_eq!(wk_off.turn_budget(true, turn), 10);
            assert_eq!(wk_off.turn_budget(false, turn), 4);
        }

        // Enable early boost: turns 0..7 get 16, turns >= 8 get 10; PCR fast turns stay at 4.
        cfg.t1_early_n1 = 16;
        let wk_on = make_worker(&cfg, 3, false, 0, &cfg.out.join("t1"), &cfg.out.join("t2"), &c);
        for turn in [0u16, 1, 7] {
            assert_eq!(wk_on.turn_budget(true, turn), 16);
            assert_eq!(wk_on.turn_budget(false, turn), 4);
        }
        for turn in [8u16, 9, 20] {
            assert_eq!(wk_on.turn_budget(true, turn), 10);
            assert_eq!(wk_on.turn_budget(false, turn), 4);
        }

        // Deep policy games always ignore `t1_early_n1` and keep their `n1` (`deep_n1`).
        let mut cfg_deep = cfg.clone();
        cfg_deep.deep_game = true;
        let wk_deep = make_worker(
            &cfg_deep,
            3,
            false,
            0,
            &cfg.out.join("t1"),
            &cfg.out.join("t2"),
            &c,
        );
        assert_eq!(wk_deep.turn_budget(true, 0), 10);

        // End-to-end across the `turn 7 -> turn 8` boundary with `keep_tree = true`:
        let td2 = tempdir().unwrap();
        let mut cfg2 = base_cfg(td2.path().to_path_buf());
        cfg2.n1 = 10;
        cfg2.inflight1 = 1;
        cfg2.t1_early_n1 = 16;
        cfg2.t1_early_turns = 8;
        cfg2.keep_tree = true;
        cfg2.temp1 = 0.0;
        fs::create_dir_all(cfg2.out.join("t1")).unwrap();
        fs::create_dir_all(cfg2.out.join("t2")).unwrap();
        let c2 = GenCounters::default();
        let mut wk2 = make_worker(&cfg2, 3, false, 0, &cfg2.out.join("t1"), &cfg2.out.join("t2"), &c2);
        let mut pos7 = Minions::initial_state();
        pos7.turn = 7;
        let mut tasks = vec![wk2.search(StepState::begin(&pos7, 81), None)];
        let mut def = Vec::new();
        for _ in 0..800 {
            if c2.turns.load(Relaxed) >= 2 {
                break;
            }
            let inf = wk2.submit_round(&mut tasks, &mut def, &HashLatticeEval).unwrap();
            wk2.feed(&mut tasks, inf).unwrap();
        }
        assert_eq!(c2.turns.load(Relaxed), 2);
        let recs = wk2.lv_t1_pending.values().next().unwrap();
        assert_eq!(recs.len(), 2);
        let v_t7 = u32::from(u16::from_le_bytes(recs[0].0[2..4].try_into().unwrap()));
        let v_t8 = u32::from(u16::from_le_bytes(recs[1].0[2..4].try_into().unwrap()));
        assert_eq!(v_t7, 17, "turn 7 (<8) must run to t1_early_n1 + 1 = 17");
        assert!(v_t8 >= 11, "turn 8 (>=8) must reach at least n1 + 1 = 11 (got {v_t8})");
        assert!(v_t8 <= 17, "turn 8 must not inherit an early-turn budget beyond n1");

        // `decided_n1 = 12` compared against per-turn `base_budget` (early 18 vs normal 10):
        let eval_dec = SideValueEval(0.85);
        for (turn, expect_stops, expect_vis) in [(5u16, 1u64, 13u32), (8u16, 0u64, 11u32)] {
            let td3 = tempdir().unwrap();
            let mut cfg3 = base_cfg(td3.path().to_path_buf());
            cfg3.n1 = 10;
            cfg3.inflight1 = 1;
            cfg3.t1_early_n1 = 18;
            cfg3.t1_early_turns = 8;
            cfg3.decided_n1 = 12;
            cfg3.decided_margin = 0.23;
            cfg3.decided_spread = 0.02;
            cfg3.decided_min_turn = 0;
            fs::create_dir_all(cfg3.out.join("t1")).unwrap();
            fs::create_dir_all(cfg3.out.join("t2")).unwrap();
            let c3 = GenCounters::default();
            let mut wk3 = make_worker(&cfg3, 3, false, 0, &cfg3.out.join("t1"), &cfg3.out.join("t2"), &c3);
            let mut p = Minions::initial_state();
            p.turn = turn;
            let mut ts = vec![wk3.search(StepState::begin(&p, 91 + u64::from(turn)), None)];
            let mut d3 = Vec::new();
            for _ in 0..400 {
                if c3.turns.load(Relaxed) >= 1 {
                    break;
                }
                let inf = wk3.submit_round(&mut ts, &mut d3, &eval_dec).unwrap();
                wk3.feed(&mut ts, inf).unwrap();
            }
            assert_eq!(c3.decided_stops.load(Relaxed), expect_stops, "turn {turn}");
            let r3 = wk3.lv_t1_pending.values().next().unwrap();
            let v3 = u32::from(u16::from_le_bytes(r3[0].0[2..4].try_into().unwrap()));
            assert_eq!(v3, expect_vis, "turn {turn}");
        }
    }

    /// `--decided-skip-quota` excludes decided-stopped turns from `--target-t1` progress while
    /// keeping `t1_records` and carryover record flow conservation exact.
    #[test]
    fn decided_skip_quota_accounting_and_carryover_safe() {
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        let c = GenCounters::default();
        c.t1_records.store(10, Relaxed);
        c.decided_stops.store(4, Relaxed);
        assert_eq!(t1_quota_progress(&cfg, &c), 10);
        cfg.decided_skip_quota = true;
        assert_eq!(t1_quota_progress(&cfg, &c), 6);
        // Saturates cleanly if decided_stops transiently leads t1_records.
        c.decided_stops.store(12, Relaxed);
        assert_eq!(t1_quota_progress(&cfg, &c), 0);

        // End-to-end: a decided turn emits a pending `lv_t1` record (preserving carryover flow)
        // while contributing 0 to `t1_quota_progress` under `decided_skip_quota = true`.
        cfg.n1 = 16;
        cfg.inflight1 = 1;
        cfg.decided_n1 = 5;
        cfg.decided_margin = 0.23;
        cfg.decided_spread = 0.02;
        fs::create_dir_all(cfg.out.join("t1")).unwrap();
        fs::create_dir_all(cfg.out.join("t2")).unwrap();
        let c_run = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, false, 0, &cfg.out.join("t1"), &cfg.out.join("t2"), &c_run);
        let eval_dec = SideValueEval(0.85);
        let pos = Minions::initial_state();
        let mut tasks = vec![wk.search(StepState::begin(&pos, 101), None)];
        let mut def = Vec::new();
        for _ in 0..400 {
            if c_run.turns.load(Relaxed) >= 1 {
                break;
            }
            let inf = wk.submit_round(&mut tasks, &mut def, &eval_dec).unwrap();
            wk.feed(&mut tasks, inf).unwrap();
        }
        assert_eq!(c_run.turns.load(Relaxed), 1);
        assert_eq!(c_run.decided_stops.load(Relaxed), 1);
        assert_eq!(c_run.t1_records.load(Relaxed), 1);
        assert_eq!(t1_quota_progress(&cfg, &c_run), 0);
        assert_eq!(wk.lv_t1_pending.values().map(Vec::len).sum::<usize>(), 1);
    }

    /// `lattice-gen` greedy (`temp1 == 0, dir1_frac == 0`) and `decided_stopped` root picks use
    /// `Tier1::best_child` LCB when `pick_lcb_c > 0.0` and keep exact `argmax n` when `0.0`.
    #[test]
    fn latgen_greedy_and_decided_pick_respect_lcb() {
        let pos = Minions::initial_state();
        for (lcb_c, decided_stopped, expect_c1) in [
            (0.0f32, false, false),
            (0.0f32, true, false),
            (0.12f32, false, true),
            (0.12f32, true, true),
        ] {
            let td = tempdir().unwrap();
            let mut cfg = base_cfg(td.path().to_path_buf());
            cfg.temp1 = 0.0;
            cfg.dir1_frac = 0.0;
            cfg.t1.backup_p = 16.0;
            cfg.t1.pick_lcb_c = lcb_c;
            cfg.t1.pick_lcb_min_n = 15;
            fs::create_dir_all(cfg.out.join("t1")).unwrap();
            fs::create_dir_all(cfg.out.join("t2")).unwrap();
            let c = GenCounters::default();
            let mut wk = make_worker(&cfg, 3, false, 0, &cfg.out.join("t1"), &cfg.out.join("t2"), &c);
            let mut t1 = Tier1::new(StepState::begin(&pos, 111), wk.t1_params());
            t1.run(&HashLatticeEval, 40).unwrap();
            let kids = t1.nodes[0].children.clone();
            assert!(kids.len() >= 2);
            let c0 = kids[0];
            let c1 = kids[1];
            for &ch in &kids {
                t1.nodes[ch as usize].n = 1;
                t1.nodes[ch as usize].pm = Some(0.95);
            }
            t1.nodes[c0 as usize].n = 68;
            t1.nodes[c0 as usize].pm = Some(1.0 - 0.398);
            t1.nodes[c1 as usize].n = 67;
            t1.nodes[c1 as usize].pm = Some(1.0 - 0.501);
            let expected_post = t1.nodes[if expect_c1 { c1 } else { c0 } as usize].state.clone();
            let Next::Replace(rep) = wk.finish_turn_ex(&mut t1, true, decided_stopped).unwrap() else {
                panic!("expected Next::Replace");
            };
            let next_search = rep
                .iter()
                .find_map(|t| match t {
                    Task::Search { t1, .. } => Some(&t1.nodes[0].state),
                    _ => None,
                })
                .expect("expected next Task::Search");
            assert_eq!(
                next_search.real_base(),
                expected_post.real_base(),
                "lcb_c={lcb_c} decided_stopped={decided_stopped}"
            );
        }
    }

    /// `--handicap-range 2,3` produces only `(0, 2)` and `(0, 3)` turn-0 starts (never `(1, 3)` or
    /// `(0, 4)`), even when `open_money_jitter` is set, and samples both endpoints uniformly.
    #[test]
    fn handicap_range_uniform_and_guards_jitter_money() {
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.from_start = true;
        cfg.handicap = Some(3);
        cfg.handicap_range = Some((2, 3));
        cfg.open_money_jitter = 1;
        fs::create_dir_all(cfg.out.join("t1")).unwrap();
        fs::create_dir_all(cfg.out.join("t2")).unwrap();
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, false, 0, &cfg.out.join("t1"), &cfg.out.join("t2"), &c);
        let mut seen_2 = 0usize;
        let mut seen_3 = 0usize;
        for _ in 0..120 {
            let Task::Search { t1, .. } = wk.new_game().unwrap() else {
                panic!("expected turn-0 Task::Search");
            };
            let real = t1.nodes[0].state.real_base();
            assert_eq!(real.turn, 0);
            assert_eq!(real.money[0], 0, "Yellow must never get +$1 jitter under handicap_range");
            match real.money[1] {
                2 => seen_2 += 1,
                3 => seen_3 += 1,
                other => panic!("unexpected Blue start money {other}; expected 2 or 3"),
            }
        }
        assert!(seen_2 >= 30 && seen_3 >= 30, "expected uniform 2/3 split, got ({seen_2}, {seen_3})");
    }

    /// Synthetic money-sensitive evaluator: mover value increases monotonically with `(own_money - opp_money)`.
    struct MoneySlopeEval {
        bias_yellow: f32,
    }

    impl MoneySlopeEval {
        fn state_val(&self, s: &StepState) -> f32 {
            let real = s.real_base();
            let diff = f32::from(real.money[0]) - f32::from(real.money[1]);
            // Yellow value is 0.5 + bias_yellow + 0.05 * (m0 - m1), clamped to [0.01, 0.99].
            let yv = (0.5 + self.bias_yellow + 0.05 * diff).clamp(0.01, 0.99);
            if real.side == 0 { yv } else { 1.0 - yv }
        }
    }

    impl LatticeEval for MoneySlopeEval {
        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let (outs, _) = HashLatticeEval.both(reqs, &[])?;
            let vals = states
                .iter()
                .map(|s| ValueOut {
                    v: self.state_val(s),
                    trunk: None,
                })
                .collect();
            Ok((outs, vals))
        }
    }

    /// `--open-even-bid-frac` + `--open-even-bid-turns` + `--open-even-bid-jitter-frac`:
    /// - Produces diverse `n`-turn openings balanced by async `Task::EvenBid`, matching
    ///   `stepsp::lattice_even_bid` bit-for-bit when `jitter_frac == 0.0`.
    /// - Applies exact `+-1` dollar jitter when `jitter_frac == 1.0`.
    /// - Works cleanly under `--from-start` mixed with `--handicap-range 2,3` without deadlocking.
    #[test]
    fn open_even_bid_matches_lattice_even_bid_and_applies_jitter() {
        let eval = MoneySlopeEval { bias_yellow: 0.20 };

        // 1. Exact parity with `lattice_even_bid` via `open_phase` (jitter = 0.0).
        let td0 = tempdir().unwrap();
        let mut cfg0 = base_cfg(td0.path().to_path_buf());
        cfg0.from_start = false;
        cfg0.handicap = Some(3);
        cfg0.open_even_bid_frac = 1.0;
        cfg0.open_even_bid_turns = 2;
        cfg0.open_even_bid_jitter_frac = 0.0;
        fs::create_dir_all(cfg0.out.join("t1")).unwrap();
        fs::create_dir_all(cfg0.out.join("t2")).unwrap();
        let c0 = GenCounters::default();
        let mut wk0 = make_worker(&cfg0, 3, false, 0, &cfg0.out.join("t1"), &cfg0.out.join("t2"), &c0);
        let opens = wk0.open_phase(&eval, 12).unwrap();
        assert_eq!(opens.len(), 12);
        for st in &opens {
            let real = st.real_base();
            assert_eq!(real.turn, 2, "even-bid opening must be at turn 2");
            // With zero extra money bid, `lattice_even_bid` on the already-balanced state must be 0.
            let residual_bid = lattice_even_bid(&eval, &real, st.salt).unwrap();
            assert_eq!(
                residual_bid, 0,
                "even-bid opening must already sit at the exact lattice_even_bid equilibrium (m={:?})",
                real.money
            );
        }

        // 2. With `jitter_frac == 1.0`, every opening sits +-1 dollar away from equilibrium.
        let td1 = tempdir().unwrap();
        let mut cfg1 = base_cfg(td1.path().to_path_buf());
        cfg1.from_start = false;
        cfg1.handicap = Some(3);
        cfg1.open_even_bid_frac = 1.0;
        cfg1.open_even_bid_turns = 2;
        cfg1.open_even_bid_jitter_frac = 1.0;
        fs::create_dir_all(cfg1.out.join("t1")).unwrap();
        fs::create_dir_all(cfg1.out.join("t2")).unwrap();
        let c1 = GenCounters::default();
        let mut wk1 = make_worker(&cfg1, 3, false, 0, &cfg1.out.join("t1"), &cfg1.out.join("t2"), &c1);
        let jopens = wk1.open_phase(&eval, 20).unwrap();
        let mut pos_j = 0usize;
        let mut neg_j = 0usize;
        for st in &jopens {
            let real = st.real_base();
            assert_eq!(real.turn, 2);
            // Residual bid to re-balance is -d where d in {-1, +1} (unless clamped at +-EVEN_BID_MAX).
            let res = lattice_even_bid(&eval, &real, st.salt).unwrap();
            assert!(
                res == 1 || res == -1,
                "expected +-1 jitter residual bid, got {res} (m={:?}, max={EVEN_BID_MAX})",
                real.money
            );
            if res == 1 {
                neg_j += 1;
            } else {
                pos_j += 1;
            }
        }
        assert!(pos_j > 0 && neg_j > 0, "expected both +1 and -1 jitters, got ({pos_j}, {neg_j})");

        // 3. End-to-end mixed `--from-start` + `--handicap-range 2,3` + `--open-even-bid-frac 0.80`
        //    runs cleanly via `generate()` and records turns from both turn 0 and turn 2+.
        let td2 = tempdir().unwrap();
        let mut cfg2 = base_cfg(td2.path().to_path_buf());
        cfg2.from_start = true;
        cfg2.handicap_range = Some((2, 3));
        cfg2.open_money_jitter = 1;
        cfg2.open_even_bid_frac = 0.80;
        cfg2.open_even_bid_turns = 2;
        cfg2.open_even_bid_jitter_frac = 0.25;
        cfg2.workers = 2;
        cfg2.games = 4;
        cfg2.n1 = 4;
        cfg2.inflight1 = 2;
        cfg2.target_t1 = 12;
        let ev_arc: Arc<dyn LatticeEval> = Arc::new(MoneySlopeEval { bias_yellow: 0.15 });
        generate(&cfg2, ev_arc).unwrap();
        let t1_recs = read_records(&cfg2.out.join("t1"), "bin", b"MSTP", REC_BYTES);
        assert!(t1_recs.len() >= 12, "expected >= 12 recorded T1 turns, got {}", t1_recs.len());
        let has_t2_plus = t1_recs
            .iter()
            .any(|r| u16::from_le_bytes([r[12], r[13]]) >= 2);
        assert!(has_t2_plus, "expected recorded turns from turn >= 2");
        // Verify direct parity helper `with_money_bid` preserves side.
        let base_s = MinionsState::with_bid(3);
        assert_eq!(with_money_bid(&base_s, 2).side, base_s.side);
    }

    /// Turn-scheduled exploration (`--temp1-early`, `--temp1-early-turns`, `--temp1-greedy-turn`,
    /// `--dir1-early-turns`):
    /// - Backwards-compatible when disabled (all 0).
    /// - Follows early -> mid -> greedy schedule and activates `pick_lcb_c` on `turn >= greedy_turn`.
    #[test]
    fn turn_scheduled_temp1_and_dir1_and_lcb_activation() {
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.temp1 = 0.25;
        cfg.dir1_frac = 0.15;

        // 1. All schedule knobs off -> constant `(temp1, dir1_frac)` across all turns.
        for turn in [0, 3, 4, 9, 10, 20] {
            assert_eq!(effective_temp1_dir1(&cfg, turn), (0.25, 0.15));
        }

        // 2. Enable full schedule: early (T0..3) -> mid (T4..9) -> greedy (T10+).
        cfg.temp1_early = 0.9;
        cfg.temp1_early_turns = 4;
        cfg.temp1_greedy_turn = 10;
        cfg.dir1_early_turns = 4;
        for turn in 0..4 {
            assert_eq!(effective_temp1_dir1(&cfg, turn), (0.9, 0.15));
        }
        for turn in 4..10 {
            assert_eq!(effective_temp1_dir1(&cfg, turn), (0.25, 0.0));
        }
        for turn in [10, 15, 25] {
            assert_eq!(effective_temp1_dir1(&cfg, turn), (0.0, 0.0));
        }

        // 3. End-to-end LCB activation at `turn >= temp1_greedy_turn` even when `cfg.temp1 > 0`
        //    and `cfg.dir1_frac > 0` (gated off by `dir1_early_turns`).
        cfg.t1.backup_p = 16.0;
        cfg.t1.pick_lcb_c = 0.12;
        cfg.t1.pick_lcb_min_n = 15;
        fs::create_dir_all(cfg.out.join("t1")).unwrap();
        fs::create_dir_all(cfg.out.join("t2")).unwrap();
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, false, 0, &cfg.out.join("t1"), &cfg.out.join("t2"), &c);
        let mut pos = Minions::initial_state();
        pos.turn = 10;
        let mut t1 = Tier1::new(StepState::begin(&pos, 333), wk.t1_params());
        t1.run(&HashLatticeEval, 40).unwrap();
        let kids = t1.nodes[0].children.clone();
        assert!(kids.len() >= 2);
        let c0 = kids[0];
        let c1 = kids[1];
        for &ch in &kids {
            t1.nodes[ch as usize].n = 1;
            t1.nodes[ch as usize].pm = Some(0.95);
        }
        // c0 has slightly more visits (68 vs 67), c1 has much better Q -> LCB must pick c1!
        t1.nodes[c0 as usize].n = 68;
        t1.nodes[c0 as usize].pm = Some(1.0 - 0.398);
        t1.nodes[c1 as usize].n = 67;
        t1.nodes[c1 as usize].pm = Some(1.0 - 0.501);
        let expected = t1.nodes[c1 as usize].state.real_base();
        let Next::Replace(rep) = wk.finish_turn_ex(&mut t1, true, false).unwrap() else {
            panic!("expected Next::Replace");
        };
        let next_st = rep
            .iter()
            .find_map(|t| match t {
                Task::Search { t1, .. } => Some(t1.nodes[0].state.real_base()),
                _ => None,
            })
            .expect("expected next Task::Search");
        assert_eq!(next_st, expected, "turn >= temp1_greedy_turn must activate pick_lcb_c");
    }

    /// Stage-balanced rooted T2 sampling (`select_stage_balanced` / `--rooted-stage-balance`):
    /// balances ~33% Fates / ~33% Moves / ~33% Spawns and redistributes deficits cleanly.
    #[test]
    fn rooted_stage_balance_water_filling_and_deficit_redistribution() {
        let mk = |nf: usize, nm: usize, ns: usize| -> Vec<(usize, Stage)> {
            let mut v = Vec::with_capacity(nf + nm + ns);
            for i in 0..nf {
                v.push((i, Stage::Fates));
            }
            for i in 0..nm {
                v.push((10_000 + i, Stage::Moves));
            }
            for i in 0..ns {
                v.push((20_000 + i, Stage::Spawns));
            }
            v
        };

        // 1. All 3 stages have surplus -> exact 33/33/33 split.
        let (sel, take, avail) = select_stage_balanced(mk(500, 600, 1500), 300);
        assert_eq!(sel.len(), 300);
        assert_eq!(take, [100, 100, 100]);
        assert_eq!(avail, [500, 600, 1500]);

        // 2. Single-stage deficit (Fates=40) -> deficit 60 split 30/30 to Moves & Spawns.
        let (sel, take, _) = select_stage_balanced(mk(40, 600, 1500), 300);
        assert_eq!(sel.len(), 300);
        assert_eq!(take, [40, 130, 130]);

        // 3. Two-stage deficit (Fates=40, Moves=90) -> remaining 170 goes to Spawns.
        let (sel, take, _) = select_stage_balanced(mk(40, 90, 1500), 300);
        assert_eq!(sel.len(), 300);
        assert_eq!(take, [40, 90, 170]);

        // 4. Total available < want -> takes all items cleanly without looping.
        let (sel, take, _) = select_stage_balanced(mk(10, 20, 30), 300);
        assert_eq!(sel.len(), 60);
        assert_eq!(take, [10, 20, 30]);

        // 5. Non-divisible want = 10 -> [4, 3, 3] summing exactly to 10.
        let (sel, take, _) = select_stage_balanced(mk(10, 10, 10), 10);
        assert_eq!(sel.len(), 10);
        assert_eq!(take, [4, 3, 3]);

        // 6. Zero want -> empty.
        let (sel, take, _) = select_stage_balanced(mk(10, 10, 10), 0);
        assert!(sel.is_empty());
        assert_eq!(take, [0, 0, 0]);
    }

    /// Verified-children `is_decided_turn` (`--decided-min-child-visits`) AND
    /// unconditional skip of `t1e` emission on `decided_stopped` turns (even when `energy_min_visits == 0`).
    #[test]
    fn is_decided_turn_verified_children_and_t1e_skip_on_decided_stop() {
        let mut rng = ChaCha8Rng::seed_from_u64(8190);
        let pos = random_opening(6, 1.0884, &mut rng).0;
        let mut t1 = Tier1::new(StepState::begin(&pos, 77), T1Params::default());
        t1.run(&HashLatticeEval, 30).unwrap();
        assert!(t1.nodes[0].children.len() >= 6);
        let kids = t1.nodes[0].children.clone();

        // Helper to set root Q and `(n, inflight, root_q)` for each child.
        let configure = |t: &mut Tier1, root_q: f64, specs: &[(u32, u32, f64)]| {
            t.nodes[0].pm = Some(root_q);
            t.nodes[0].children = kids[..specs.len()].to_vec();
            for (&c, &(n, infl, rq)) in kids[..specs.len()].iter().zip(specs.iter()) {
                let cn = &mut t.nodes[c as usize];
                cn.n = n;
                cn.inflight = infl;
                cn.pm = Some(1.0 - rq);
            }
        };

        // 1. Only 1 verified child (`done_n = 10`) + 4 noisy `done_n = 1` children ->
        //    must NOT stop when `min_child_visits = 2` (requires >= 2 verified children).
        configure(
            &mut t1,
            0.85,
            &[
                (10, 0, 0.85),
                (1, 0, 0.85),
                (1, 0, 0.85),
                (1, 0, 0.85),
                (1, 0, 0.85),
            ],
        );
        assert!(is_decided_turn(&t1, 0.23, 0.02, 0));
        assert!(!is_decided_turn(&t1, 0.23, 0.02, 2));

        // 2. Child with `n = 3, inflight = 2` has `done_n = 1 < 2` -> excluded from verified set.
        configure(
            &mut t1,
            0.85,
            &[(10, 0, 0.85), (3, 2, 0.85), (1, 0, 0.85)],
        );
        assert!(!is_decided_turn(&t1, 0.23, 0.02, 2));

        // 3. 3 verified children (`done_n >= 2`) with flat Q `[0.84, 0.85, 0.855]` PLUS
        //    3 noisy `done_n = 1` children with terrible Q `[0.20, 0.25, 0.30]`:
        //    legacy (`min_child_visits = 0`) fails spread check, whereas `min_child_visits = 2` passes!
        configure(
            &mut t1,
            0.85,
            &[
                (20, 0, 0.855),
                (15, 0, 0.85),
                (2, 0, 0.84),
                (1, 0, 0.20),
                (1, 0, 0.25),
                (1, 0, 0.30),
            ],
        );
        assert!(is_decided_turn(&t1, 0.23, 0.02, 2));

        // 4. 2 verified children with wide spread `[0.20, 0.90]` -> must return false.
        configure(&mut t1, 0.85, &[(10, 0, 0.90), (5, 0, 0.20)]);
        assert!(!is_decided_turn(&t1, 0.23, 0.02, 2));

        // 4b. 1-child root: verified sole child (`done_n >= 2`) stays eligible for decided stop,
        //     while unverified sole child (`done_n = 1`) does not stop prematurely.
        configure(&mut t1, 0.85, &[(5, 0, 0.85)]);
        assert!(is_decided_turn(&t1, 0.23, 0.02, 2));
        configure(&mut t1, 0.85, &[(1, 0, 0.85)]);
        assert!(!is_decided_turn(&t1, 0.23, 0.02, 2));

        // 5. `decided_stopped` skips `t1e` emission EVEN when `energy_min_visits == 0`,
        //    while non-decided turns still emit `t1e`.
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.lview = true;
        cfg.energy_min_visits = 0;
        fs::create_dir_all(cfg.out.join("t1")).unwrap();
        fs::create_dir_all(cfg.out.join("t2")).unwrap();
        fs::create_dir_all(cfg.out.join("t1e")).unwrap();

        let c_dec = GenCounters::default();
        let mut wk_dec = make_worker(&cfg, 3, false, 0, &cfg.out.join("t1"), &cfg.out.join("t2"), &c_dec);
        let mut t_dec = Tier1::new(StepState::begin(&pos, 88), wk_dec.t1_params());
        t_dec.run(&HashLatticeEval, 12).unwrap();
        assert!(t_dec.nodes[0].children.len() >= 2);
        wk_dec.finish_turn_ex(&mut t_dec, true, true).unwrap();
        wk_dec.t1e.flush().unwrap();
        assert_eq!(c_dec.t1_records.load(Relaxed), 1, "decided stop still records t1");
        assert_eq!(
            c_dec.energy_groups.load(Relaxed),
            0,
            "decided_stopped must skip t1e even when energy_min_visits == 0"
        );

        let c_norm = GenCounters::default();
        let mut wk_norm = make_worker(&cfg, 3, false, 1, &cfg.out.join("t1"), &cfg.out.join("t2"), &c_norm);
        let mut t_norm = Tier1::new(StepState::begin(&pos, 89), wk_norm.t1_params());
        t_norm.run(&HashLatticeEval, 12).unwrap();
        assert!(t_norm.nodes[0].children.len() >= 2);
        wk_norm.finish_turn_ex(&mut t_norm, true, false).unwrap();
        wk_norm.t1e.flush().unwrap();
        assert_eq!(
            c_norm.energy_groups.load(Relaxed),
            1,
            "non-decided turn with energy_min_visits == 0 must emit root t1e"
        );
    }

    /// `Task::EvenBid` under `t1_batch` (`LATTICE_T1_ALL=1`, `LATTICE_T1_MIN=100000`,
    /// `LATTICE_T1_EPOCH_US=50000`, `LATTICE_T1_HOLD_IDLE=1`):
    /// - `probe_pending` prevents duplicate `Req::EvenBidValue` emissions when a sibling
    ///   `Task::Search` drives intervening Tier-2 rounds while the probe sits in `deferred`.
    /// - `open_phase` bypasses `t1_batch` so pool refill never busy-spins or floods `deferred`.
    /// - Each even-bid opening consumes `<= 8` value evaluations (exact binary search count).
    #[test]
    fn even_bid_t1_batch_no_duplicate_probes_and_open_phase_no_spin() {
        struct CountingMoneyEval {
            inner: MoneySlopeEval,
            eb_salt: u64,
            eb_values: AtomicUsize,
            total_values: AtomicUsize,
        }

        impl LatticeEval for CountingMoneyEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                self.total_values.fetch_add(states.len(), Relaxed);
                for s in states {
                    if s.salt == self.eb_salt {
                        self.eb_values.fetch_add(1, Relaxed);
                    }
                }
                self.inner.both(reqs, states)
            }
        }

        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.from_start = false;
        cfg.handicap = Some(3);
        cfg.open_even_bid_frac = 1.0;
        cfg.open_even_bid_turns = 2;
        cfg.open_even_bid_jitter_frac = 0.0;
        cfg.n1 = 16;
        cfg.inflight1 = 2;
        fs::create_dir_all(cfg.out.join("t1")).unwrap();
        fs::create_dir_all(cfg.out.join("t2")).unwrap();
        fs::create_dir_all(cfg.out.join("t1e")).unwrap();

        // 1. Mixed Group (`Task::EvenBid` + active `Task::Search`) with `t1_batch` holding
        //    `Req::EvenBidValue` across a 50ms epoch (`k=100_000, wait=150ms, ep=50ms, hold_idle=true`).
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, false, 0, &cfg.out.join("t1"), &cfg.out.join("t2"), &c);
        wk.t1_batch_override = Some((100_000, Duration::from_millis(150), 50_000, true));
        wk.t1_all_override = Some(true);

        let eb_salt = 0xEB1D_5A17;
        let eb_start = StepState::begin(&MinionsState::with_bid(3), eb_salt);
        let search_start = StepState::begin(&MinionsState::with_bid(3), 0x5E4C_0001);
        let eval = CountingMoneyEval {
            inner: MoneySlopeEval { bias_yellow: 0.20 },
            eb_salt,
            eb_values: AtomicUsize::new(0),
            total_values: AtomicUsize::new(0),
        };
        let mut tasks = vec![
            Worker::make_even_bid_task(
                &eb_start,
                EvenBidScreen {
                    attempt: 0,
                    baseline: 0,
                    open_turns: 2,
                    best: None,
                },
            ),
            wk.search(search_start, None),
        ];
        let mut deferred = Vec::new();
        let mut max_eb_deferred = 0usize;
        let mut finished_eb: Option<StepState> = None;
        for _ in 0..2000 {
            let f = wk.submit_round(&mut tasks, &mut deferred, &eval).unwrap();
            let eb_def = deferred
                .iter()
                .filter(|(_, r, _)| matches!(r, Req::EvenBidValue))
                .count();
            max_eb_deferred = max_eb_deferred.max(eb_def);
            if f.idle {
                thread::sleep(Duration::from_millis(5));
            } else {
                wk.feed(&mut tasks, f).unwrap();
            }
            if let Some(st) = tasks.iter().find_map(|t| match t {
                Task::Search { t1, .. } if t1.nodes[0].state.salt == eb_salt => {
                    Some(t1.nodes[0].state.clone())
                }
                _ => None,
            }) {
                finished_eb = Some(st);
                break;
            }
        }
        let final_st = finished_eb.expect("EvenBid must finish into Task::Search under t1_batch");
        assert!(
            max_eb_deferred <= 1,
            "at most 1 Req::EvenBidValue may ever be deferred per EvenBid task, saw {max_eb_deferred}"
        );
        let eb_vals = eval.eb_values.load(Relaxed);
        assert!(
            eb_vals <= 8,
            "EvenBid binary search must evaluate <= 8 values (zero duplicates), got {eb_vals}"
        );
        let residual = lattice_even_bid(&eval.inner, &final_st.real_base(), eb_salt).unwrap();
        assert_eq!(residual, 0, "EvenBid result under t1_batch must match lattice_even_bid");

        // 2. `open_phase` with the same `t1_batch_override` must bypass `t1_batch` cleanly
        //    (zero busy-spin and <= 8 value evals per opening).
        let eval_open = CountingMoneyEval {
            inner: MoneySlopeEval { bias_yellow: 0.20 },
            eb_salt: 0,
            eb_values: AtomicUsize::new(0),
            total_values: AtomicUsize::new(0),
        };
        let opens = wk.open_phase(&eval_open, 4).unwrap();
        assert_eq!(opens.len(), 4);
        let tot_vals = eval_open.total_values.load(Relaxed);
        assert!(
            tot_vals <= 4 * 8,
            "open_phase must evaluate <= 8 values per opening under t1_batch_override, got {tot_vals}"
        );
    }

    #[test]
    fn mcar_legacy_upgrade_normalizes_state_final_pending_and_glog_turns() {
        let dir = tempdir().unwrap();
        let legacy_path = dir.path().join("legacy_carryover.bin");
        let upgraded_path = dir.path().join("upgraded_carryover.bin");
        let meta = CarryoverMeta {
            lview: true,
            lview_v2: true,
            t1_final: true,
            arb_roster: false,
            spells_v2: false,
        };

        let mut s_now = MinionsState::with_bid(3);
        s_now.turn = 4;
        s_now.spawn_locked = false;
        s_now.money = [7, 5];
        s_now.prime_nw_hist();
        let v2_now = Minions::encode_state(&s_now);
        let leg_now = &v2_now[..LEGACY_STATE_BYTES];

        let mut s_prev = MinionsState::with_bid(3);
        s_prev.turn = 2;
        s_prev.spawn_locked = false;
        s_prev.money = [4, 4];
        s_prev.prime_nw_hist();
        let v2_prev = Minions::encode_state(&s_prev);
        let leg_prev = &v2_prev[..LEGACY_STATE_BYTES];

        let hex_of = |bytes: &[u8]| -> String {
            let mut s = String::with_capacity(bytes.len() * 2);
            for &b in bytes {
                s.push_str(&format!("{b:02x}"));
            }
            s
        };
        let leg_prev_hex = hex_of(leg_prev);
        let glog_turns = vec![
            json!({"pos": leg_prev_hex, "turn": 2, "picked": "end"}),
            json!({"turn": 3, "picked": "end"}),
        ];
        let glog_bytes = to_vec(&glog_turns).unwrap();

        // Manually construct a valid legacy MCAR v1 file with state_bytes == LEGACY_STATE_BYTES.
        let mut raw = Vec::new();
        raw.extend_from_slice(CARRYOVER_MAGIC);
        raw.extend_from_slice(&CARRYOVER_VERSION.to_le_bytes());
        raw.extend_from_slice(&(NUM_CELLS as u16).to_le_bytes());
        raw.push(meta.to_flags());
        raw.push(0u8);
        raw.extend_from_slice(&(REC_BYTES as u32).to_le_bytes());
        raw.extend_from_slice(&(LEGACY_STATE_BYTES as u32).to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes()); // game_count = 1
        raw.extend_from_slice(&0xDEAD_BEEFu64.to_le_bytes()); // salt
        raw.extend_from_slice(&2u16.to_le_bytes()); // gens_carried
        raw.extend_from_slice(&0u16.to_le_bytes()); // pad
        raw.extend_from_slice(leg_now);
        raw.extend_from_slice(&0u32.to_le_bytes()); // lv_count
        raw.extend_from_slice(&2u32.to_le_bytes()); // final_count = 2
        raw.extend_from_slice(&12u32.to_le_bytes());
        raw.extend_from_slice(leg_prev);
        raw.extend_from_slice(&25u32.to_le_bytes());
        raw.extend_from_slice(leg_now);
        raw.extend_from_slice(&(glog_bytes.len() as u32).to_le_bytes());
        raw.extend_from_slice(&glog_bytes);
        fs::write(&legacy_path, &raw).unwrap();

        // Load legacy carryover: state, final_pending, and glog_turns["pos"] must all be upgraded to v2.
        let loaded = load_carryover(&legacy_path, meta).unwrap();
        assert_eq!(loaded.games.len(), 1);
        let g = &loaded.games[0];
        assert_eq!(g.state.len(), STATE_BYTES);
        assert_eq!(g.state, v2_now);
        assert_eq!(g.final_pending.len(), 2);
        assert_eq!(g.final_pending[0].0.len(), STATE_BYTES);
        assert_eq!(g.final_pending[0].0, v2_prev);
        assert_eq!(g.final_pending[0].1, 12);
        assert_eq!(g.final_pending[1].0.len(), STATE_BYTES);
        assert_eq!(g.final_pending[1].0, v2_now);
        assert_eq!(g.final_pending[1].1, 25);
        assert_eq!(
            g.glog_turns[0]["pos"].as_str().unwrap(),
            board_hex(&s_prev)
        );
        assert_eq!(g.glog_turns[1]["turn"].as_u64(), Some(3));

        // Saving the loaded legacy carryover back MUST succeed (no STATE_BYTES length panic/error) and round-trip!
        save_carryover(&upgraded_path, meta, &loaded.games).unwrap();
        let reloaded = load_carryover(&upgraded_path, meta).unwrap();
        assert_eq!(reloaded.games.len(), 1);
        assert_eq!(reloaded.games[0].state, v2_now);
        assert_eq!(reloaded.games[0].final_pending, g.final_pending);
        assert_eq!(reloaded.games[0].glog_turns, g.glog_turns);
    }

    #[test]
    fn mvar_mixed_legacy_and_v2_dedup_and_random_map_starts() {
        let dir = tempdir().unwrap();
        let legacy_mvar = dir.path().join("legacy.mvar");
        let v2_mvar = dir.path().join("v2.mvar");
        let out_pool = dir.path().join("pool.bin");

        let mut std_pos = MinionsState::with_bid(3);
        std_pos.turn = 3;
        std_pos.spawn_locked = false;
        std_pos.money = [6, 5];
        std_pos.prime_nw_hist();
        let v2_std = Minions::encode_state(&std_pos);
        let leg_std = v2_std[..LEGACY_STATE_BYTES].to_vec();

        let mut rng = ChaCha8Rng::seed_from_u64(5150);
        let mut rgy = DEFAULT_GRAVEYARD_BB;
        while rgy == DEFAULT_GRAVEYARD_BB {
            rgy = generate_random_map(&mut rng, false).0;
        }
        let mut rand_pos = MinionsState::with_map_and_bid(3, rgy, 0);
        rand_pos.turn = 3;
        rand_pos.spawn_locked = false;
        rand_pos.money = [6, 5];
        rand_pos.prime_nw_hist();
        let v2_rand = Minions::encode_state(&rand_pos);

        save_mvar(
            &legacy_mvar,
            &[VarRec {
                state: leg_std,
                turn: 3,
                value: 0.50,
                source: VAR_SRC_CHOSEN,
            }],
        )
        .unwrap();
        save_mvar(
            &v2_mvar,
            &[
                VarRec {
                    state: v2_std.clone(),
                    turn: 3,
                    value: 0.50,
                    source: VAR_SRC_T1,
                },
                VarRec {
                    state: v2_rand.clone(),
                    turn: 3,
                    value: 0.50,
                    source: VAR_SRC_T1,
                },
            ],
        )
        .unwrap();

        let vp = VarPoolConfig {
            inputs: vec![legacy_mvar, v2_mvar],
            out: out_pool.clone(),
            count: 10,
            seed: 99,
            start_frac: 0.5,
            peak_turn: 10,
            exp_base: 1.5,
            even_tau: 0.15,
            even_tol: 0.0,
            handicap_mean: HANDICAP_MEAN,
            handicap_std: 1.0,
            random_handicap: false,
            random_map_frac: 1.0,
            water_frac: 0.0,
            turn_cap: MAX_TURNS,
        };
        let summary = build_var_pool(&vp).unwrap();
        // Legacy and v2 copies of `std_pos` must deduplicate into 1, plus `rand_pos` = 2 unique at depth 3.
        assert_eq!(summary.raw_inputs, 3);
        assert_eq!(summary.dedup_supply[3], 2);

        let pool = load_pool(&out_pool).unwrap();
        assert_eq!(pool.len(), 10);
        let mut t0_non_default = 0usize;
        let mut saw_std = 0usize;
        let mut saw_rand = 0usize;
        for st in &pool {
            let real = st.real_base();
            if real.turn == 0 {
                if real.graveyards != DEFAULT_GRAVEYARD_BB {
                    t0_non_default += 1;
                }
            } else if real.graveyards == DEFAULT_GRAVEYARD_BB {
                saw_std += 1;
            } else if real.graveyards == rgy {
                saw_rand += 1;
            }
        }
        assert_eq!(saw_std, 1, "legacy and v2 standard position must appear once after dedup");
        assert_eq!(saw_rand, 1, "random-map variation must be preserved");
        assert!(t0_non_default >= 6, "random_map_frac=1.0 must generate random turn-0 starts");
    }

    #[test]
    fn worker_start_state_respects_random_map_frac() {
        let dir = tempdir().unwrap();
        let mut cfg = base_cfg(dir.path().to_path_buf());
        cfg.random_map_frac = 1.0;
        let c = GenCounters::default();
        let t1_dir = dir.path().join("t1");
        let t2_dir = dir.path().join("t2");
        let mut wk = make_worker(&cfg, 3, true, 0, &t1_dir, &t2_dir, &c);
        let mut non_default = 0usize;
        for salt in 1..=20u64 {
            let st = wk.start_state(3, salt);
            let gy = st.real_base().graveyards;
            assert_eq!(st.real_base().water, 0);
            if gy != DEFAULT_GRAVEYARD_BB {
                non_default += 1;
            }
        }
        assert!(non_default >= 18, "expected random maps when random_map_frac=1.0, got {non_default}/20");
    }

    #[test]
    fn water_frac_in_var_pool_and_worker_start_state() {
        let dir = tempdir().unwrap();
        let mvar = dir.path().join("w.mvar");
        let pos = MinionsState::with_bid(3);
        save_mvar(
            &mvar,
            &[VarRec {
                state: Minions::encode_state(&pos),
                turn: 1,
                value: 0.5,
                source: VAR_SRC_CHOSEN,
            }],
        )
        .unwrap();

        // water_frac > 0 without random_map_frac > 0 must fail loudly.
        let bad_vp = VarPoolConfig {
            inputs: vec![mvar.clone()],
            out: dir.path().join("bad.bin"),
            count: 4,
            seed: 1,
            start_frac: 1.0,
            peak_turn: 10,
            exp_base: 1.5,
            even_tau: 0.15,
            even_tol: 0.0,
            handicap_mean: HANDICAP_MEAN,
            handicap_std: 1.0,
            random_handicap: false,
            random_map_frac: 0.0,
            water_frac: 0.5,
            turn_cap: MAX_TURNS,
        };
        assert!(build_var_pool(&bad_vp).is_err());

        // random_map_frac = 1.0, water_frac = 1.0 -> every turn-0 pool start has water != 0!
        let out_pool = dir.path().join("water_pool.bin");
        let good_vp = VarPoolConfig {
            out: out_pool.clone(),
            random_map_frac: 1.0,
            water_frac: 1.0,
            ..bad_vp
        };
        build_var_pool(&good_vp).unwrap();
        let loaded = load_pool(&out_pool).unwrap();
        assert_eq!(loaded.len(), 4);
        assert!(loaded.iter().all(|s| s.real_base().water != 0));

        // Worker::start_state with random_map_frac = 1.0, water_frac = 1.0 generates water maps.
        let mut cfg = base_cfg(dir.path().to_path_buf());
        cfg.random_map_frac = 1.0;
        cfg.water_frac = 1.0;
        let c = GenCounters::default();
        let t1_dir = dir.path().join("t1");
        let t2_dir = dir.path().join("t2");
        let mut wk = make_worker(&cfg, 9, true, 0, &t1_dir, &t2_dir, &c);
        for salt in 1..=10u64 {
            let st = wk.start_state(3, salt);
            assert_ne!(st.real_base().water, 0);
        }
    }

    #[test]
    fn worker_start_state_respects_std_map_frac() {
        let dir = tempdir().unwrap();
        let mut cfg = base_cfg(dir.path().to_path_buf());
        cfg.std_map_frac = 1.0;
        let c = GenCounters::default();
        let t1_dir = dir.path().join("t1");
        let t2_dir = dir.path().join("t2");
        let mut wk = make_worker(&cfg, 11, true, 0, &t1_dir, &t2_dir, &c);
        if STANDARD_MAPS.is_empty() {
            // On 7x7, std_map_frac falls through cleanly to default/random.
            let st = wk.start_state(3, 1);
            assert_eq!(st.real_base().graveyards, DEFAULT_GRAVEYARD_BB);
            assert_eq!(st.real_base().water, 0);
        } else {
            let mut seen_ids = HashSet::new();
            for salt in 1..=80u64 {
                let st = wk.start_state(3, salt);
                let real = st.real_base();
                let matched = STANDARD_MAPS
                    .iter()
                    .find(|m| m.graveyards == real.graveyards && m.water == real.water)
                    .expect("std_map_frac=1.0 must only produce standard maps");
                seen_ids.insert(matched.id);
            }
            assert!(
                seen_ids.len() >= 8,
                "expected broad coverage of standard maps, got {}",
                seen_ids.len()
            );
        }
    }

    #[test]
    fn turn_cap_virtual_turn_records_and_outcome_code() {
        // 1. Cap=30: encode_turn_lv writes exact `turn`, matching old bytes bit-for-bit.
        let mut s30 = MinionsState::with_bid(3).with_turn_cap(30);
        s30.turn = 14;
        let st30 = StepState::begin(&s30, 1);
        let mut rec30 = Vec::new();
        encode_turn_lv(&st30, 0.6, 0.5, 0, 10, true, &mut rec30);
        assert_eq!(u16::from_le_bytes([rec30[12], rec30[13]]), 14);

        // 2. Opening-invariant (turn=4, turn_cap=44): turns_left=40 -> eff_turn=0;
        //    later turn=39 (5 left) -> eff_turn=25; adjudication at turn=44 -> eff_end_turn=30.
        let mut s_early = MinionsState::with_bid(3).with_turn_cap(44);
        s_early.turn = 4;
        let st_early = StepState::begin(&s_early, 2);
        let mut rec_early = Vec::new();
        encode_turn_lv(&st_early, 0.6, 0.5, 0, 10, true, &mut rec_early);
        let vt_early = u16::from_le_bytes([rec_early[12], rec_early[13]]);
        assert_eq!(vt_early, 0);

        let mut s_late = MinionsState::with_bid(3).with_turn_cap(44);
        s_late.turn = 39;
        let st_late = StepState::begin(&s_late, 2);
        let mut rec_late = Vec::new();
        encode_turn_lv(&st_late, 0.6, 0.5, 0, 10, true, &mut rec_late);
        let vt_late = u16::from_le_bytes([rec_late[12], rec_late[13]]);
        assert_eq!(vt_late, 25);

        let mut s_adj = MinionsState::with_bid(3).with_turn_cap(44);
        s_adj.turn = 44;
        s_adj.winner = 1;
        let st_adj = StepState::begin(&s_adj, 2);
        let (winner, eff_end) = terminal_winner_turn(None, &st_adj, Some(0.75));
        assert_eq!(winner, 1);
        assert_eq!(eff_end, MAX_TURNS);
        assert!(vt_early <= eff_end && vt_late <= eff_end);

        // Delta stored in outcome_code satisfies vt + delta == eff_end (30 on adj, 25 on 5-left win).
        let code_adj = outcome_code(0, winner, vt_late, eff_end);
        assert_eq!(code_adj & 3, 3);
        assert_eq!(vt_late + (code_adj >> 2), 30);

        let mut s_win5 = MinionsState::with_bid(3).with_turn_cap(44);
        s_win5.turn = 39;
        s_win5.winner = 1;
        let (_, eff_end5) = terminal_winner_turn(None, &StepState::begin(&s_win5, 2), Some(0.79));
        assert_eq!(eff_end5, 25);
        let code_win5 = outcome_code(0, 1, vt_early, eff_end5);
        assert_eq!(vt_early + (code_win5 >> 2), 25);
    }

    #[test]
    fn load_carryover_upgrades_v2_to_v3_and_respects_turn_cap() {
        let dir = tempdir().unwrap();
        let meta = CarryoverMeta {
            lview: true,
            lview_v2: true,
            t1_final: true,
            arb_roster: false,
            spells_v2: false,
        };

        // 1. Construct a valid v2 MCAR file (`state_bytes == STATE_BYTES_V2`).
        let mut ms_now = MinionsState::with_bid(4);
        ms_now.turn = 8;
        let v3_now = Minions::encode_state(&ms_now);
        let v2_now = &v3_now[..STATE_BYTES_V2];

        let mut ms_prev = MinionsState::with_bid(4);
        ms_prev.turn = 7;
        let v3_prev = Minions::encode_state(&ms_prev);
        let v2_prev = &v3_prev[..STATE_BYTES_V2];

        let hex_v2 = |b: &[u8]| -> String {
            let mut s = String::with_capacity(b.len() * 2);
            for &x in b {
                s.push_str(&format!("{x:02x}"));
            }
            s
        };
        let glog_bytes = to_vec(&vec![json!({
            "pos": hex_v2(v2_prev),
            "final": hex_v2(v2_now),
        })])
        .unwrap();

        let mut raw = Vec::new();
        raw.extend_from_slice(CARRYOVER_MAGIC);
        raw.extend_from_slice(&CARRYOVER_VERSION.to_le_bytes());
        raw.extend_from_slice(&(NUM_CELLS as u16).to_le_bytes());
        raw.push(meta.to_flags());
        raw.push(0);
        raw.extend_from_slice(&(REC_BYTES as u32).to_le_bytes());
        raw.extend_from_slice(&(STATE_BYTES_V2 as u32).to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&777u64.to_le_bytes());
        raw.extend_from_slice(&1u16.to_le_bytes());
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.extend_from_slice(v2_now);
        raw.extend_from_slice(&0u32.to_le_bytes()); // lv_count
        raw.extend_from_slice(&1u32.to_le_bytes()); // final_count
        raw.extend_from_slice(&12u32.to_le_bytes());
        raw.extend_from_slice(v2_prev);
        raw.extend_from_slice(&(glog_bytes.len() as u32).to_le_bytes());
        raw.extend_from_slice(&glog_bytes);

        let v2_path = dir.path().join("carryover_v2.bin");
        fs_write(&v2_path, &raw).unwrap();
        let loaded = load_carryover(&v2_path, meta).expect("v2 carryover must load & upgrade");
        assert_eq!(loaded.games.len(), 1);
        let g = &loaded.games[0];
        assert_eq!(g.state.len(), STATE_BYTES);
        assert_eq!(Minions::decode_state(&g.state).unwrap().turn_cap, MAX_TURNS);
        assert_eq!(g.final_pending[0].0.len(), STATE_BYTES);
        assert_eq!(
            g.glog_turns[0]["pos"].as_str().unwrap().len(),
            STATE_BYTES * 2
        );
        assert_eq!(
            g.glog_turns[0]["final"].as_str().unwrap().len(),
            STATE_BYTES * 2
        );

        let roundtrip_path = dir.path().join("carryover_v3.bin");
        save_carryover(&roundtrip_path, meta, &loaded.games).unwrap();
        let reloaded = load_carryover(&roundtrip_path, meta).unwrap();
        assert_eq!(reloaded.games.len(), 1);

        // 2. v3 carryover accepts turn=35 (cap=40) and turn=55 (cap=0), rejects turn=40 (cap=40).
        let mut g_cap40 = MinionsState::with_bid(3).with_turn_cap(40);
        g_cap40.turn = 35;
        let mut g_uncapped = MinionsState::with_bid(3).with_turn_cap(0);
        g_uncapped.turn = 55;
        let games_v3 = vec![
            CarriedGame {
                salt: 101,
                gens_carried: 1,
                board_start_turn: 0,
                state: Minions::encode_state(&g_cap40),
                lv_pending: Vec::new(),
                final_pending: Vec::new(),
                glog_turns: Vec::new(),
            },
            CarriedGame {
                salt: 102,
                gens_carried: 1,
                board_start_turn: 0,
                state: Minions::encode_state(&g_uncapped),
                lv_pending: Vec::new(),
                final_pending: Vec::new(),
                glog_turns: Vec::new(),
            },
        ];
        let v3_live = dir.path().join("carryover_v3_live.bin");
        save_carryover(&v3_live, meta, &games_v3).unwrap();
        let loaded_live = load_carryover(&v3_live, meta).unwrap();
        assert_eq!(loaded_live.games.len(), 2);
        assert_eq!(Minions::decode_state(&loaded_live.games[0].state).unwrap().turn_cap, 40);
        assert_eq!(Minions::decode_state(&loaded_live.games[1].state).unwrap().turn_cap, 0);

        let mut g_at_cap = MinionsState::with_bid(3).with_turn_cap(40);
        g_at_cap.turn = 40;
        let bad_path = dir.path().join("carryover_v3_at_cap.bin");
        save_carryover(
            &bad_path,
            meta,
            &[CarriedGame {
                salt: 103,
                gens_carried: 1,
                board_start_turn: 0,
                state: Minions::encode_state(&g_at_cap),
                lv_pending: Vec::new(),
                final_pending: Vec::new(),
                glog_turns: Vec::new(),
            }],
        )
        .unwrap();
        assert!(load_carryover(&bad_path, meta).is_err());
    }

    #[test]
    fn build_var_pool_upgrades_v2_and_retains_turn_ge_30_at_cap_40() {
        let dir = tempdir().unwrap();
        let mut s_t5 = MinionsState::with_bid(3);
        s_t5.turn = 5;
        s_t5.spawn_locked = false;
        let v3_t5 = Minions::encode_state(&s_t5);
        let v2_t5 = v3_t5[..STATE_BYTES_V2].to_vec();

        let mut s_t32 = MinionsState::with_bid(3).with_turn_cap(40);
        s_t32.turn = 32;
        s_t32.spawn_locked = false;
        let v3_t32 = Minions::encode_state(&s_t32);

        // Save two separate MVAR files: one v2 (`STATE_BYTES_V2`) and one v3 (`STATE_BYTES`).
        let mvar_v2 = dir.path().join("v2.mvar");
        save_mvar(
            &mvar_v2,
            &[VarRec {
                state: v2_t5,
                turn: 5,
                value: 0.5,
                source: VAR_SRC_CHOSEN,
            }],
        )
        .unwrap();
        let mvar_v3 = dir.path().join("v3.mvar");
        save_mvar(
            &mvar_v3,
            &[
                // Duplicate of v2_t5 in v3 format -> must deduplicate to 1!
                VarRec {
                    state: v3_t5,
                    turn: 5,
                    value: 0.5,
                    source: VAR_SRC_T1,
                },
                // Depth 32 >= MAX_TURNS -> retained when turn_cap = 40!
                VarRec {
                    state: v3_t32,
                    turn: 32,
                    value: 0.5,
                    source: VAR_SRC_CHOSEN,
                },
            ],
        )
        .unwrap();

        let out_pool = dir.path().join("pool40.bin");
        let summary = build_var_pool(&VarPoolConfig {
            inputs: vec![mvar_v2, mvar_v3],
            out: out_pool.clone(),
            count: 4,
            seed: 9,
            start_frac: 0.5,
            peak_turn: 10,
            exp_base: 1.2,
            even_tau: 0.15,
            even_tol: 0.0,
            handicap_mean: HANDICAP_MEAN,
            handicap_std: 1.0,
            random_handicap: false,
            random_map_frac: 0.0,
            water_frac: 0.0,
            turn_cap: 40,
        })
        .unwrap();
        assert_eq!(summary.dedup_supply.len(), 40);
        assert_eq!(summary.dedup_supply[5], 1, "v2 and v3 copies of t=5 must dedup to 1");
        assert_eq!(summary.dedup_supply[32], 1, "t=32 must be retained at turn_cap=40");

        let pool = load_pool(&out_pool).unwrap();
        assert_eq!(pool.len(), 4);
        assert!(pool.iter().any(|s| s.real_base().turn == 32 && s.real_base().turn_cap == 40));
        assert!(pool.iter().any(|s| s.real_base().turn == 0 && s.real_base().turn_cap == 40));
    }

    #[test]
    fn decided_turn_ok_played_turns_and_log_end_root_necro_kill() {
        // 1. decided_turn_ok gates on per-board turns played (`turn - board_start_turn >= 14`).
        let check = |turn: u16, board_start: u16, cap: u16| -> bool {
            let mut s = MinionsState::with_bid(0).with_turn_cap(cap);
            s.turn = turn;
            decided_turn_ok(&s, board_start, 14)
        };
        assert!(!check(13, 0, 30));
        assert!(check(14, 0, 30));
        assert!(!check(13, 0, 50));
        assert!(check(14, 0, 50));
        assert!(check(14, 0, 100), "non-deciding MP board 1 must gate on board_turn >= 14");
        assert!(!check(39, 26, 100), "MP board 2 reset at turn 26 must block until turn 40");
        assert!(check(40, 26, 100), "MP board 2 reset at turn 26 must unlock at turn 40");
        assert!(check(80, 0, 0), "uncapped games also gate on board_turn >= 14");

        // 2. played_turns anchors per-turn schedules to opening-invariant played turns.
        let dir = tempdir().unwrap();
        let mut cfg = base_cfg(dir.path().to_path_buf());
        cfg.turn_cap = 40;
        let mut s44 = MinionsState::with_bid(0).with_turn_cap(44);
        s44.turn = 4;
        assert_eq!(played_turns(&cfg, &s44), 0);
        s44.turn = 10;
        assert_eq!(played_turns(&cfg, &s44), 6);

        cfg.turn_cap = 0;
        let mut s0 = MinionsState::with_bid(0).with_turn_cap(0);
        s0.turn = 12;
        assert_eq!(played_turns(&cfg, &s0), 12);

        // 3. log_end logs accurate non-zero winner on root Necro kills (from == None).
        let mut cfg_log = base_cfg(dir.path().to_path_buf());
        cfg_log.game_log = true;
        let c = GenCounters::default();
        let t1_dir = dir.path().join("t1");
        let t2_dir = dir.path().join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        let mut wk = make_worker(&cfg_log, 3, true, 0, &t1_dir, &t2_dir, &c);

        // Place 3 side-0 Serpents adjacent to side-1 Necromancer (3 * 3 = 9 >= 7 HP -> root Necro kill).
        let mut nk = MinionsState::with_bid(0).with_turn_cap(40);
        nk.cells.fill(0);
        nk.turn = 6;
        nk.side = 0;
        let my_necro = idx(0, 0);
        let opp_necro = idx(3, 3);
        nk.cells[my_necro as usize] = 1 + Unit::NECROMANCER.0;
        nk.cells[opp_necro as usize] = 1 + Unit::NECROMANCER.0 + NUM_UNITS as u8;
        let mut placed = 0;
        for &nb in &NEIGHBORS[opp_necro as usize] {
            if nb != NO_CELL && nb != my_necro && placed < 3 {
                nk.cells[nb as usize] = 1 + Unit::SERPENT.0;
                placed += 1;
            }
        }
        assert_eq!(placed, 3);
        let st_nk = StepState::begin(&nk, 555);
        assert_eq!(st_nk.real_base().winner, 0);
        wk.glog
            .as_mut()
            .unwrap()
            .live
            .insert(555, vec![json!({"turn": 6})]);
        wk.log_end(555, None, &st_nk).unwrap();
        wk.glog.as_mut().unwrap().games.flush().unwrap();

        let logged = read_to_string(dir.path().join("games/w00.jsonl")).unwrap();
        let entry: Value = from_str(logged.trim()).unwrap();
        assert_eq!(
            entry["winner"].as_u64(),
            Some(1),
            "root Necro kill must log real winner=1, not 0"
        );
    }

    #[test]
    fn load_carryover_accepts_legacy_s16_and_drops_lv_pending() {
        // Verify all S16 vs S22 record byte deltas are exact (+24B single-feat, +48B dual-feat).
        assert_eq!(REC_BYTES - REC_BYTES_S16, 24);
        assert_eq!(E_REC_BYTES - E_REC_BYTES_S16, 24);
        assert_eq!(T2_REC_BYTES - T2_REC_BYTES_S16, 48);
        assert_eq!(OLD_REC_BYTES - OLD_REC_BYTES_S16, 48);

        let dir = tempdir().unwrap();
        let co_path = dir.path().join("carryover_s16.bin");

        let mut real = MinionsState::with_bid(3).with_turn_cap(40);
        real.turn = 4;
        real.spawn_locked = false;
        let enc_v4 = Minions::encode_state(&real);
        // Legacy v3 payload (first STATE_BYTES_V3 bytes of v4) + legacy REC_BYTES_S16 pending records!
        let enc_v3 = &enc_v4[..STATE_BYTES_V3];

        let meta = CarryoverMeta {
            lview: true,
            lview_v2: true,
            t1_final: false,
            arb_roster: false,
            spells_v2: false,
        };
        let mut raw = Vec::new();
        raw.extend_from_slice(CARRYOVER_MAGIC);
        raw.extend_from_slice(&CARRYOVER_VERSION.to_le_bytes());
        raw.extend_from_slice(&(NUM_CELLS as u16).to_le_bytes());
        raw.push(meta.to_flags());
        raw.push(0u8);
        raw.extend_from_slice(&(REC_BYTES_S16 as u32).to_le_bytes());
        raw.extend_from_slice(&(STATE_BYTES_V3 as u32).to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes()); // 1 game
        // Game 0
        raw.extend_from_slice(&0xCAFE_BEEFu64.to_le_bytes());
        raw.extend_from_slice(&2u16.to_le_bytes());
        raw.extend_from_slice(&0u16.to_le_bytes());
        raw.extend_from_slice(enc_v3);
        // 2 legacy 16-scalar lv_pending records
        raw.extend_from_slice(&2u32.to_le_bytes());
        for mover in [0u8, 1u8] {
            raw.push(mover);
            raw.extend_from_slice(&vec![0x5Au8; REC_BYTES_S16]);
        }
        // 1 final_pending record (must be preserved & upgraded to v4!)
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&123u32.to_le_bytes());
        raw.extend_from_slice(enc_v3);
        // 0 glog_turns bytes
        raw.extend_from_slice(&0u32.to_le_bytes());
        fs_write(&co_path, &raw).unwrap();

        let loaded = load_carryover(&co_path, meta)
            .expect("legacy 16-scalar carryover must load cleanly with drop_lv=true");
        assert_eq!(loaded.games.len(), 1);
        assert_eq!(loaded.dropped_pending_records, 2);
        let g = &loaded.games[0];
        assert_eq!(g.salt, 0xCAFE_BEEF);
        assert_eq!(g.gens_carried, 2);
        assert_eq!(g.state.len(), STATE_BYTES);
        assert!(g.lv_pending.is_empty(), "legacy S16 lv_pending must be dropped");
        assert_eq!(g.final_pending.len(), 1);
        assert_eq!(g.final_pending[0].0.len(), STATE_BYTES);
        assert_eq!(g.final_pending[0].1, 123);
        let dec = Minions::decode_state(&g.state).unwrap();
        assert_eq!(dec.turn, 4);
        assert_eq!(dec.turn_cap, 40);
        assert_eq!(dec.points_to_win, 1);
    }

    #[test]
    fn mp_probs_parsing_and_worker_ptw_turn_cap_scaling() {
        let parsed = parse_mp_probs("1:0.5,2:0.35,3:0.15").unwrap();
        assert_eq!(parsed, vec![(1, 0.5), (2, 0.35), (3, 0.15)]);
        assert!(parse_mp_probs("0:1.0").is_err());
        assert!(parse_mp_probs("1:-0.1,2:1.0").is_err());
        assert!(parse_mp_probs("1:0.0,2:0.0").is_err());
        assert!(parse_mp_probs("not_a_mix").is_err());

        let dir = tempdir().unwrap();
        let t1_dir = dir.path().join("t1");
        let t2_dir = dir.path().join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        let mut cfg = base_cfg(dir.path().to_path_buf());
        cfg.turn_cap = 30;
        cfg.mp_probs = parsed;
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, true, 0, &t1_dir, &t2_dir, &c);
        let mut counts = [0usize; 4];
        for i in 0..300u64 {
            let st = wk.start_state(3, i + 1);
            let ptw = st.base.points_to_win;
            assert!((1..=3).contains(&ptw));
            counts[ptw as usize] += 1;
            let capped = wk.stamp_opening_cap(st);
            let real = capped.real_base();
            assert_eq!(real.turn_cap, real.turn + 30 * u16::from(ptw));
        }
        assert!(counts[1] > 80 && counts[2] > 50 && counts[3] > 15, "counts={counts:?}");
    }

    #[test]
    fn worker_abort_guard_fires_on_panic_and_disarms_on_ok() {
        let abort = AtomicBool::new(false);
        let stop = AtomicBool::new(false);
        {
            let mut g = WorkerAbortGuard {
                abort: &abort,
                stop: &stop,
                armed: true,
            };
            g.armed = false;
        }
        assert!(!abort.load(Relaxed));
        assert!(!stop.load(Relaxed));

        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _g = WorkerAbortGuard {
                abort: &abort,
                stop: &stop,
                armed: true,
            };
            panic!("simulated worker panic");
        }));
        assert!(panicked.is_err());
        assert!(abort.load(Relaxed));
        assert!(stop.load(Relaxed));
    }

    #[test]
    fn energy_group_gates_on_real_children_visits_not_synthetic() {
        let dir = tempdir().unwrap();
        let t1_dir = dir.path().join("t1");
        let t2_dir = dir.path().join("t2");
        let t1e_dir = dir.path().join("t1e");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        create_dir_all(&t1e_dir).unwrap();

        let mut cfg = base_cfg(dir.path().to_path_buf());
        cfg.lview = true;
        cfg.energy_min_visits = 600;
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, true, 0, &t1_dir, &t2_dir, &c);

        // Build a root with 2 real children (sink != NONE) sharing only 90 visits + 1 synthetic
        // child (sink == NONE, e.g. Resign) taking 1110 visits (total root.n = 1201 >= 600).
        let pos = MinionsState::with_bid(3).with_points_to_win(2);
        let st = StepState::begin(&pos, 11);
        let mut t1 = Tier1::new(st, cfg.t1.clone());
        t1.run(&HashLatticeEval, 32).unwrap();
        assert!(t1.nodes[0].children.len() >= 3);
        let real_kids: Vec<usize> = t1.nodes[0]
            .children
            .iter()
            .map(|&cid| cid as usize)
            .filter(|&cid| t1.nodes[cid].sink != NONE)
            .collect();
        assert!(real_kids.len() >= 2, "need >= 2 real children");
        let c0 = real_kids[0];
        let c1 = real_kids[1];
        let all_kids: Vec<usize> = t1.nodes[0].children.iter().map(|&cid| cid as usize).collect();
        // Mark all non-{c0, c1} children as synthetic (sink == NONE) with one taking 1110 visits;
        // keep c0, c1 real with 45 visits each.
        t1.nodes[c0].n = 45;
        t1.nodes[c0].short = 0.0;
        t1.nodes[c1].n = 45;
        t1.nodes[c1].short = 0.0;
        let mut gave_resign = false;
        for cid in all_kids {
            if cid == c0 || cid == c1 {
                continue;
            }
            t1.nodes[cid].sink = NONE;
            t1.nodes[cid].n = if !gave_resign {
                gave_resign = true;
                1110
            } else {
                0
            };
            t1.nodes[cid].short = 0.0;
        }
        assert!(gave_resign, "need >= 1 synthetic child");
        t1.nodes[0].n = 1201;
        t1.nodes[0].short = 0.0;

        // Real children only have 90 visits < 600 -> must NOT emit an energy group.
        wk.energy_group(&t1, 0).unwrap();
        assert_eq!(c.energy_groups.load(Relaxed), 0);

        // Once real children reach 600 visits (300 + 300), energy_group emits 1 group.
        t1.nodes[c0].n = 300;
        t1.nodes[c1].n = 300;
        wk.energy_group(&t1, 0).unwrap();
        assert_eq!(c.energy_groups.load(Relaxed), 1);
    }

    #[test]
    fn boltzmann_q_root_selection_full_support_and_decay() {
        // 1. Verify smooth exponential decay schedule `tau(t)` never zeroes out and has no cliff.
        let tau0 = 0.10;
        let tau_min = 0.01;
        let decay = 8.0;
        let t0 = boltzmann_q_tau(tau0, tau_min, decay, 0);
        let t4 = boltzmann_q_tau(tau0, tau_min, decay, 4);
        let t10 = boltzmann_q_tau(tau0, tau_min, decay, 10);
        let t11 = boltzmann_q_tau(tau0, tau_min, decay, 11);
        let t200 = boltzmann_q_tau(tau0, tau_min, decay, 200);
        assert!((t0 - tau0).abs() < 1e-12);
        assert!(t0 > t4 && t4 > t10 && t10 > t11 && t11 > t200);
        assert!(t200 >= tau_min && (t200 - tau_min).abs() < 1e-9);
        assert!(
            (t10 - t11) < 0.01,
            "decay across turn 10->11 must be smooth with no greedy cliff"
        );
        assert!(
            (boltzmann_q_tau(tau0, tau_min, 0.0, 25) - tau0).abs() < 1e-12,
            "decay <= 0 must keep constant tau0"
        );
        // NaN `root_q_temp_min` must sanitize cleanly to 0.0 (never return NaN).
        let t_nan = boltzmann_q_tau(tau0, f64::NAN, decay, 8);
        assert!(t_nan.is_finite() && t_nan > 0.0, "NaN tau_min must sanitize cleanly, got {t_nan}");
        assert!((t_nan - tau0 * (-1.0f64).exp()).abs() < 1e-12);

        // Multi-point `played_turns` scales `cfg.turn_cap` by `points_to_win` so 2-pt/3-pt
        // games decay normally from turn 0 instead of pinning `played = 0`.
        let dir_mp = tempdir().unwrap();
        let mut cfg_mp = base_cfg(dir_mp.path().to_path_buf());
        cfg_mp.turn_cap = 30;
        for ptw in [1u8, 2, 3] {
            let open = 4u16;
            let mut st = MinionsState::with_bid(0)
                .with_points_to_win(ptw)
                .with_turn_cap(open + 30 * u16::from(ptw));
            st.turn = open;
            assert_eq!(played_turns(&cfg_mp, &st), 0, "ptw={ptw} at opening end");
            st.turn = open + 6;
            assert_eq!(played_turns(&cfg_mp, &st), 6, "ptw={ptw} after 6 played turns");
        }

        // 2. Empirical distribution over 20,000 draws: respects Q ordering and keeps strict full support.
        let qs = [0.55, 0.50, 0.45, 0.35];
        let tau = 0.05;
        let mut rng = ChaCha8Rng::seed_from_u64(2026);
        let mut counts = [0usize; 4];
        let trials = 20_000usize;
        for _ in 0..trials {
            counts[pick_boltzmann_q(&qs, tau, &mut rng)] += 1;
        }
        assert!(
            counts[0] > counts[1] && counts[1] > counts[2] && counts[2] > counts[3],
            "Boltzmann-Q counts must strictly respect Q ordering: {counts:?}"
        );
        assert!(
            counts[3] > 0,
            "lowest-Q child must retain strictly positive probability (got 0)"
        );
        let raw_w: Vec<f64> = qs.iter().map(|&q| ((q - 0.55) / tau).exp()).collect();
        let sum_w: f64 = raw_w.iter().sum();
        for i in 0..4 {
            let emp = counts[i] as f64 / trials as f64;
            let exact = raw_w[i] / sum_w;
            assert!(
                (emp - exact).abs() < 0.015,
                "arm {i} empirical {emp:.4} drifted from theoretical {exact:.4}"
            );
        }

        // 3. End-to-end inside Worker::finish_turn_ex at turn 15 + decided_stopped = true
        // with root_q_temp_min > 0: all visited root children retain strictly positive support.
        let dir = tempdir().unwrap();
        let t1_dir = dir.path().join("t1");
        let t2_dir = dir.path().join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        let mut cfg = base_cfg(dir.path().to_path_buf());
        cfg.root_q_temp = 0.12;
        cfg.root_q_temp_min = 0.05;
        cfg.root_q_decay = 8.0;
        cfg.temp1_greedy_turn = 10; // must be ignored when root_q_temp > 0
        cfg.temp1_min_frac = 0.5; // must be ignored when root_q_temp > 0
        cfg.rooted_frac = 0.0;
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 0, true, 0, &t1_dir, &t2_dir, &c);

        let mut base_pos = MinionsState::with_bid(0);
        base_pos.turn = 15;
        let mut base_t1 = Tier1::new(StepState::begin(&base_pos, 901), cfg.t1.clone());
        base_t1.run(&HashLatticeEval, 24).unwrap();
        assert!(base_t1.nodes[0].children.len() >= 3);
        let kids: Vec<u32> = base_t1.nodes[0].children[..3].to_vec();
        let mut seen = HashSet::new();
        for trial in 0..120u64 {
            let mut t1 = Tier1::new(StepState::begin(&base_pos, 901 + trial), cfg.t1.clone());
            t1.run(&HashLatticeEval, 24).unwrap();
            t1.nodes[0].children.truncate(3);
            let child_ids = t1.nodes[0].children.clone();
            for (i, (&cid, &q_root)) in child_ids.iter().zip([0.82, 0.80, 0.77].iter()).enumerate() {
                let ch = &mut t1.nodes[cid as usize];
                ch.n = if i == 0 { 100 } else { 1 };
                ch.inflight = 0;
                ch.short = 0.0;
                ch.pm = Some(if ch.same_side { q_root } else { 1.0 - q_root });
            }
            let Next::Replace(tasks) = wk.finish_turn_ex(&mut t1, true, true).unwrap() else {
                panic!("expected Next::Replace");
            };
            if let Some(Task::Search { t1: next_t1, .. }) = tasks.into_iter().find(|t| matches!(t, Task::Search { .. })) {
                let picked_key = next_t1.nodes[0].state.real_base().key();
                for (i, &cid) in t1.nodes[0].children.iter().enumerate() {
                    if t1.nodes[cid as usize].state.real_base().key() == picked_key {
                        seen.insert(i);
                        break;
                    }
                }
            }
        }
        assert_eq!(
            seen.len(),
            kids.len(),
            "all 3 visited root children (even n=1 below min_frac, turn 15, decided_stopped) must be sampled: seen={seen:?}"
        );
    }

    #[test]
    fn mask_explore_dq_flushes_prior_outcomes_cleanly() {
        let dir = tempdir().unwrap();
        let t1_dir = dir.path().join("t1");
        let t2_dir = dir.path().join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();

        let mut cfg = base_cfg(dir.path().to_path_buf());
        cfg.lview = true;
        cfg.t1_final = false;
        cfg.temp1 = 0.0;
        cfg.dir1_frac = 0.0;
        cfg.mask_explore_dq = 0.05;
        cfg.rooted_frac = 0.0;
        cfg.chunk_records = 10_000;

        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 0, true, 0, &t1_dir, &t2_dir, &c);

        let salt = 7777u64;
        let mut expected_rvs = Vec::new();
        let base_pos = MinionsState::with_bid(0);

        // Helper to build a searched Tier1 at a given turn with controlled child visits/Qs
        // and non-terminal children so `finish_turn_ex` keeps the game going.
        let make_turn = |turn: u16, c0_n: u32, c0_q: f64, c1_n: u32, c1_q: f64| -> (Tier1, f32) {
            let mut pos = base_pos.clone();
            pos.turn = turn;
            let mut t1 = Tier1::new(StepState::begin(&pos, salt), cfg.t1.clone());
            t1.run(&HashLatticeEval, 20).unwrap();
            let non_term: Vec<u32> = t1.nodes[0]
                .children
                .iter()
                .copied()
                .filter(|&cid| {
                    let ch = &t1.nodes[cid as usize];
                    ch.terminal.is_none() && !ch.state.is_terminal()
                })
                .take(2)
                .collect();
            assert_eq!(non_term.len(), 2, "need 2 non-terminal root children");
            t1.nodes[0].children = non_term.clone();
            for (&cid, &(n, q_root)) in non_term.iter().zip([(c0_n, c0_q), (c1_n, c1_q)].iter()) {
                let ch = &mut t1.nodes[cid as usize];
                ch.n = n;
                ch.inflight = 0;
                ch.short = 0.0;
                ch.pm = Some(if ch.same_side { q_root } else { 1.0 - q_root });
            }
            let rv = t1.root_value() as f32;
            (t1, rv)
        };

        // Turns 0 and 1: clean on-policy picks (c0 has higher visits AND highest Q -> dq == 0.0).
        for turn in 0..2u16 {
            let (mut t1, rv) = make_turn(turn, 50, 0.70, 10, 0.50);
            expected_rvs.push(rv);
            wk.finish_turn_ex(&mut t1, true, false).unwrap();
        }
        assert_eq!(wk.lv_t1_pending.get(&salt).map(Vec::len), Some(2));
        assert_eq!(c.explore_outcome_masks.load(Relaxed), 0);
        assert_eq!(c.t1_outcomes_unlabeled.load(Relaxed), 0);

        // Turn 2 (t*): exploratory deviation where picked c0 has Q=0.40 while c1 has Q=0.80 (dq = 0.40 > 0.05).
        {
            let (mut t1, rv) = make_turn(2, 50, 0.40, 10, 0.80);
            expected_rvs.push(rv);
            wk.finish_turn_ex(&mut t1, true, false).unwrap();
        }
        assert!(
            !wk.lv_t1_pending.contains_key(&salt),
            "exploratory deviation at turn t*=2 must flush turns 0..=2 out of lv_t1_pending"
        );
        assert_eq!(c.explore_outcome_masks.load(Relaxed), 1);
        assert_eq!(c.t1_outcomes_unlabeled.load(Relaxed), 3);
        assert_eq!(c.t1_outcomes_labeled.load(Relaxed), 0);

        // Turns 3 and 4: clean suffix turns (dq == 0.0).
        for turn in 3..5u16 {
            let (mut t1, rv) = make_turn(turn, 50, 0.75, 10, 0.55);
            expected_rvs.push(rv);
            wk.finish_turn_ex(&mut t1, true, false).unwrap();
        }
        assert_eq!(wk.lv_t1_pending.get(&salt).map(Vec::len), Some(2));

        // Game ends at turn 5 with winner = 1 (side 0 wins).
        wk.finish_lv_t1(salt, 1, 5).unwrap();
        assert!(!wk.lv_t1_pending.contains_key(&salt));
        assert_eq!(c.t1_records.load(Relaxed), 5);
        assert_eq!(c.t1_outcomes_unlabeled.load(Relaxed), 3);
        assert_eq!(c.t1_outcomes_labeled.load(Relaxed), 2);
        assert_eq!(
            c.t1_outcomes_labeled.load(Relaxed) + c.t1_outcomes_unlabeled.load(Relaxed),
            c.t1_records.load(Relaxed),
            "exact T1 record count conservation"
        );
        assert_eq!(wk.t1w.buf.len(), 5 * REC_BYTES);

        for (i, &exp_rv) in expected_rvs.iter().enumerate() {
            let rec = &wk.t1w.buf[i * REC_BYTES..(i + 1) * REC_BYTES];
            let rv = f32::from_le_bytes(rec[4..8].try_into().unwrap());
            let z = f32::from_le_bytes(rec[8..12].try_into().unwrap());
            let code = u16::from_le_bytes(rec[OUTCOME_AT..OUTCOME_AT + 2].try_into().unwrap());
            assert_eq!(
                rv.to_bits(),
                exp_rv.to_bits(),
                "record {i} must preserve exact MCTS Bellman root_v"
            );
            if i <= 2 {
                assert_eq!(code, 0, "turns 0..=t* must be flushed unlabeled (has_out=false)");
                assert_eq!(z, 0.0, "turns 0..=t* must have z=0.0");
            } else {
                assert_ne!(code, 0, "clean suffix turns t*+1..end must receive real game outcome");
                assert_eq!(z, outcome_z(code));
            }
        }

        // Sub-case B: `traj_eps = 1.0` marks `was_explore_tail = true` and flushes even when `dq == 0.0`.
        let mut cfg2 = cfg.clone();
        cfg2.traj_eps = 1.0;
        cfg2.mask_explore_dq = 0.50;
        let c2 = GenCounters::default();
        let mut wk2 = make_worker(&cfg2, 0, true, 1, &t1_dir, &t2_dir, &c2);
        let (mut t1_tail, _) = make_turn(0, 50, 0.70, 10, 0.70);
        wk2.finish_turn_ex(&mut t1_tail, true, false).unwrap();
        assert_eq!(c2.explore_tail_picks.load(Relaxed), 1);
        assert_eq!(c2.explore_outcome_masks.load(Relaxed), 1);
        assert_eq!(c2.t1_outcomes_unlabeled.load(Relaxed), 1);
        assert!(!wk2.lv_t1_pending.contains_key(&salt));

        // Sub-case C: a noisy 1-visit outlier (`done_n == 1`) must NOT falsely mask a clean visit-argmax pick.
        let c3 = GenCounters::default();
        let mut wk3 = make_worker(&cfg, 0, true, 2, &t1_dir, &t2_dir, &c3);
        let (mut t1_outlier, _) = make_turn(0, 50, 0.70, 1, 0.99);
        wk3.finish_turn_ex(&mut t1_outlier, true, false).unwrap();
        assert_eq!(
            c3.explore_outcome_masks.load(Relaxed),
            0,
            "1-visit outlier must not falsely trigger outcome masking"
        );
        assert_eq!(wk3.lv_t1_pending.get(&salt).map(Vec::len), Some(1));

        // Sub-case D: `--mask-explore-dq >= 0` + `--t1-final` is rejected cleanly at startup.
        let mut cfg_bad = cfg.clone();
        cfg_bad.t1_final = true;
        assert!(
            generate(&cfg_bad, Arc::new(HashLatticeEval)).is_err(),
            "mask_explore_dq >= 0 + t1_final must bail cleanly"
        );
    }

    #[test]
    fn decided_rooted_prob_samples_positively() {
        let dir = tempdir().unwrap();
        let t1_dir = dir.path().join("t1");
        let t2_dir = dir.path().join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();

        let base_pos = MinionsState::with_bid(0);

        let run_trials = |decided_skip_rooted: bool, decided_rooted_prob: f32, n_trials: usize| -> usize {
            let mut cfg = base_cfg(dir.path().to_path_buf());
            cfg.rooted_frac = 1.0;
            cfg.decided_n1 = 4;
            cfg.decided_min_turn = 0;
            cfg.decided_skip_rooted = decided_skip_rooted;
            cfg.decided_rooted_prob = decided_rooted_prob;
            let c = GenCounters::default();
            let rq = Mutex::new(Vec::new());
            let mut wk = make_worker(&cfg, 0, true, 0, &t1_dir, &t2_dir, &c);
            wk.rooted_q = Some(&rq);

            let mut queued_turns = 0usize;
            for trial in 0..n_trials {
                let mut t1 = Tier1::new(StepState::begin(&base_pos, 5000 + trial as u64), cfg.t1.clone());
                t1.run(&HashLatticeEval, 8).unwrap();
                let before = c.rooted_queued.load(Relaxed);
                wk.finish_turn_ex(&mut t1, true, true).unwrap();
                if c.rooted_queued.load(Relaxed) > before {
                    queued_turns += 1;
                }
            }
            queued_turns
        };

        // Legacy default (`decided_rooted_prob = -1.0`, `decided_skip_rooted = true`): 0% queued.
        assert_eq!(
            run_trials(true, -1.0, 20),
            0,
            "legacy decided_rooted_prob < 0 with decided_skip_rooted=true must queue 0"
        );

        // Probabilistic `decided_rooted_prob = 0.25` (overrides `decided_skip_rooted = true`): ~25% queued.
        let q25 = run_trials(true, 0.25, 200);
        assert!(
            (25..=75).contains(&q25),
            "decided_rooted_prob=0.25 over 200 decided turns expected ~50 queued turns, got {q25}"
        );

        // `decided_rooted_prob = 1.0`: 100% queued.
        assert_eq!(
            run_trials(true, 1.0, 20),
            20,
            "decided_rooted_prob=1.0 must queue every decided turn"
        );
    }

    #[test]
    fn is_decided_turn_mp_even_board_not_decided() {
        let mut rng = ChaCha8Rng::seed_from_u64(9123);
        let base = random_opening(8, 1.0884, &mut rng).0;

        let set_qs = |t: &mut Tier1, root_q: f64, root_qs: &[f64]| {
            t.nodes[0].pm = Some(root_q);
            t.nodes[0].children.truncate(root_qs.len());
            let kids = t.nodes[0].children.clone();
            for (&c, &rq) in kids.iter().zip(root_qs.iter()) {
                let cn = &mut t.nodes[c as usize];
                cn.n = 4;
                cn.inflight = 0;
                cn.short = 0.0;
                cn.pm = Some(if cn.same_side { rq } else { 1.0 - rq });
            }
        };

        // 1. 2-pt (1-0) in mover's canonical POV: even_q = 0.75, eq_slope = 0.50.
        let mut pos_2pt = base.clone().with_points_to_win(2);
        pos_2pt.scores = if pos_2pt.side == 0 { [1, 0] } else { [0, 1] };
        let mut t2 = Tier1::new(StepState::begin(&pos_2pt, 31), T1Params::default());
        assert_eq!(t2.nodes[0].state.base.scores, [1, 0]);
        t2.run(&HashLatticeEval, 16).unwrap();
        assert!(t2.nodes[0].children.len() >= 4);

        // Even board (root_q = 0.75) MUST NOT trigger decided stop even though |0.75 - 0.5| >= 0.23!
        set_qs(&mut t2, 0.75, &[0.749, 0.750, 0.751, 0.752]);
        assert!(
            !is_decided_turn(&t2, 0.23, 0.02, 0),
            "2-pt (1-0) even board at root_q=0.75 must NOT be marked decided"
        );

        // Winning board (V_board = 0.80 -> root_q = 0.90) with flat spread (<= 0.02 * 0.5 = 0.01): decided!
        set_qs(&mut t2, 0.90, &[0.896, 0.898, 0.900, 0.904]);
        assert!(
            is_decided_turn(&t2, 0.23, 0.02, 0),
            "2-pt (1-0) V_board=0.80 (root_q=0.90) with flat spread must be marked decided"
        );

        // Same root_q=0.90 but spread 0.015 (> 0.02 * 0.5 = 0.01, though < 0.02): NOT decided!
        set_qs(&mut t2, 0.90, &[0.880, 0.885, 0.885, 0.900]);
        assert!(
            !is_decided_turn(&t2, 0.23, 0.02, 0),
            "2-pt (1-0) spread 0.015 exceeds scaled spread 0.02 * 0.5 = 0.01"
        );

        // Losing current board while up 1-0 (V_board = 0.20 -> root_q = 0.60): match is still
        // close (|0.60 - 0.50| = 0.10 < 0.23, heading to deciding 1-1 where bankroll carry matters)
        // so dual gate MUST keep it NOT decided!
        set_qs(&mut t2, 0.60, &[0.596, 0.598, 0.600, 0.603]);
        assert!(
            !is_decided_turn(&t2, 0.23, 0.02, 0),
            "2-pt (1-0) V_board=0.20 (root_q=0.60) has |Q-0.5|<margin and must NOT be marked decided"
        );

        // 2. 3-pt (2-0) in mover's canonical POV: even_q = 0.875, eq_slope = 0.25.
        let mut pos_3pt = base.clone().with_points_to_win(3);
        pos_3pt.scores = if pos_3pt.side == 0 { [2, 0] } else { [0, 2] };
        let mut t3 = Tier1::new(StepState::begin(&pos_3pt, 32), T1Params::default());
        assert_eq!(t3.nodes[0].state.base.scores, [2, 0]);
        t3.run(&HashLatticeEval, 16).unwrap();
        assert!(t3.nodes[0].children.len() >= 4);

        set_qs(&mut t3, 0.875, &[0.874, 0.875, 0.875, 0.876]);
        assert!(
            !is_decided_turn(&t3, 0.23, 0.02, 0),
            "3-pt (2-0) even board at root_q=0.875 must NOT be marked decided"
        );
        // V_board = 0.80 -> root_q = 0.95 (|0.95 - 0.875| = 0.075 >= 0.23 * 0.25 = 0.0575), spread 0.002 <= 0.005.
        set_qs(&mut t3, 0.95, &[0.948, 0.949, 0.950, 0.951]);
        assert!(
            is_decided_turn(&t3, 0.23, 0.02, 0),
            "3-pt (2-0) V_board=0.80 (root_q=0.95) with flat spread must be marked decided"
        );

        // 3. `mask_explore_dq` scales by `eq_slope = 0.5` on 2-pt (1-0):
        //    cfg.mask_explore_dq = 0.06 -> effective threshold = 0.03 in match equity.
        let dir = tempdir().unwrap();
        let t1_dir = dir.path().join("t1");
        let t2_dir = dir.path().join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();

        let mut cfg = base_cfg(dir.path().to_path_buf());
        cfg.lview = true;
        cfg.t1_final = false;
        cfg.temp1 = 0.0;
        cfg.dir1_frac = 0.0;
        cfg.mask_explore_dq = 0.06;
        cfg.rooted_frac = 0.0;
        cfg.chunk_records = 10_000;

        let make_2pt_turn = |salt: u64, c0_q: f64, c1_q: f64| -> Tier1 {
            let mut pos = MinionsState::with_bid(0).with_points_to_win(2);
            pos.scores = [1, 0];
            let mut t1 = Tier1::new(StepState::begin(&pos, salt), cfg.t1.clone());
            t1.run(&HashLatticeEval, 20).unwrap();
            let non_term: Vec<u32> = t1.nodes[0]
                .children
                .iter()
                .copied()
                .filter(|&cid| {
                    let ch = &t1.nodes[cid as usize];
                    ch.terminal.is_none() && !ch.state.is_terminal()
                })
                .take(2)
                .collect();
            assert_eq!(non_term.len(), 2, "need 2 non-terminal root children");
            t1.nodes[0].children = non_term.clone();
            for (&cid, &(n, q_root)) in non_term.iter().zip([(50u32, c0_q), (10u32, c1_q)].iter()) {
                let ch = &mut t1.nodes[cid as usize];
                ch.n = n;
                ch.inflight = 0;
                ch.short = 0.0;
                ch.pm = Some(if ch.same_side { q_root } else { 1.0 - q_root });
            }
            t1
        };

        // dq = 0.02 < 0.06 * 0.5 = 0.03 -> NOT masked.
        let c_small = GenCounters::default();
        let mut wk_small = make_worker(&cfg, 0, true, 0, &t1_dir, &t2_dir, &c_small);
        let mut t_small = make_2pt_turn(8801, 0.74, 0.76);
        wk_small.finish_turn_ex(&mut t_small, true, false).unwrap();
        assert_eq!(
            c_small.explore_outcome_masks.load(Relaxed),
            0,
            "2-pt (1-0) dq=0.02 < 0.06*0.5=0.03 must NOT mask"
        );

        // dq = 0.04 > 0.06 * 0.5 = 0.03 (even though 0.04 < 0.06) -> MUST mask!
        let c_big = GenCounters::default();
        let mut wk_big = make_worker(&cfg, 0, true, 1, &t1_dir, &t2_dir, &c_big);
        let mut t_big = make_2pt_turn(8802, 0.72, 0.76);
        wk_big.finish_turn_ex(&mut t_big, true, false).unwrap();
        assert_eq!(
            c_big.explore_outcome_masks.load(Relaxed),
            1,
            "2-pt (1-0) dq=0.04 > 0.06*0.5=0.03 must trigger outcome mask"
        );
    }

    #[test]
    fn clamp_reset_turn_cap_caps_deciding_board_without_feature_discontinuity() {
        // 2-pt match starting at cap 100 (base 50): resetting into 1-1 at turn 28 clamps cap to 78
        // so the deciding board gets at most 50 turns (not 72 turns), while turns_left stays >= 30.
        let mut s = MinionsState::with_bid(0).with_points_to_win(2).with_turn_cap(100);
        s.turn = 28;
        s.scores = [1, 1];
        assert!(clamp_reset_turn_cap(&mut s, 50));
        assert_eq!(s.turn_cap, 78);
        assert_eq!(s.turns_left(), 50);

        // 2-pt match at 1-0 at turn 20: rem_boards = 2 -> max_cap = 120 >= 100 -> unchanged.
        let mut s10 = MinionsState::with_bid(0).with_points_to_win(2).with_turn_cap(100);
        s10.turn = 20;
        s10.scores = [1, 0];
        assert!(!clamp_reset_turn_cap(&mut s10, 50));
        assert_eq!(s10.turn_cap, 100);

        // 3-pt match starting at cap 150 (base 50): resetting into 2-2 at turn 36 clamps cap to 86.
        let mut s3 = MinionsState::with_bid(0).with_points_to_win(3).with_turn_cap(150);
        s3.turn = 36;
        s3.scores = [2, 2];
        assert!(clamp_reset_turn_cap(&mut s3, 50));
        assert_eq!(s3.turn_cap, 86);
        assert_eq!(s3.turns_left(), 50);

        // Uncapped (turn_cap == 0) and 1-pt games are never touched.
        let mut unc = MinionsState::with_bid(0).with_points_to_win(2).with_turn_cap(0);
        unc.turn = 30;
        unc.scores = [1, 1];
        assert!(!clamp_reset_turn_cap(&mut unc, 50));
        assert_eq!(unc.turn_cap, 0);
    }

    #[test]
    fn decided_turn_ok_mp_boards_dual_gate_and_carryover_compat() {
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let base = random_opening(8, 1.0884, &mut rng).0;

        // 1. Per-board turn gating across 1-pt, 2-pt (non-deciding & deciding), and 3-pt boards.
        let mut s1 = MinionsState::with_bid(0).with_turn_cap(50);
        s1.turn = 13;
        assert!(!decided_turn_ok(&s1, 0, 14));
        s1.turn = 14;
        assert!(decided_turn_ok(&s1, 0, 14), "1-pt turn 14 at cap 50 must pass");

        let mut s2_b1 = MinionsState::with_bid(0).with_points_to_win(2).with_turn_cap(100);
        s2_b1.turn = 14;
        assert!(
            decided_turn_ok(&s2_b1, 0, 14),
            "2-pt non-deciding 0-0 board must unlock at board_turn 14"
        );
        let mut s2_b2 = MinionsState::with_bid(0).with_points_to_win(2).with_turn_cap(100);
        s2_b2.scores = [0, 1];
        s2_b2.turn = 39;
        assert!(
            !decided_turn_ok(&s2_b2, 26, 14),
            "2-pt 0-1 reset at turn 26 has board_turn=13 < 14"
        );
        s2_b2.turn = 40;
        assert!(
            decided_turn_ok(&s2_b2, 26, 14),
            "2-pt 0-1 reset at turn 26 unlocks at board_turn=14"
        );

        let mut s3_dec = MinionsState::with_bid(0).with_points_to_win(3).with_turn_cap(150);
        s3_dec.scores = [2, 2];
        s3_dec.turn = 73;
        assert!(!decided_turn_ok(&s3_dec, 60, 14));
        s3_dec.turn = 74;
        assert!(decided_turn_ok(&s3_dec, 60, 14));

        // 2. Dual Q gate: BOTH |Q - even_q| >= margin * eq_slope AND |Q - 0.5| >= margin
        //    AND spread <= decided_spread * eq_slope.
        let set_qs = |t: &mut Tier1, root_q: f64, root_qs: &[f64]| {
            t.nodes[0].pm = Some(root_q);
            t.nodes[0].children.truncate(root_qs.len());
            let kids = t.nodes[0].children.clone();
            for (&c, &rq) in kids.iter().zip(root_qs.iter()) {
                let cn = &mut t.nodes[c as usize];
                cn.n = 4;
                cn.inflight = 0;
                cn.short = 0.0;
                cn.pm = Some(if cn.same_side { rq } else { 1.0 - rq });
            }
        };

        // 2-pt (0-0): even_q = 0.50, eq_slope = 0.50, margin = 0.247, spread = 0.012.
        let mut p2_00 = base.clone().with_points_to_win(2);
        p2_00.scores = [0, 0];
        let mut t2_00 = Tier1::new(StepState::begin(&p2_00, 91), T1Params::default());
        t2_00.run(&HashLatticeEval, 16).unwrap();
        // Q = 0.65 satisfies |Q - 0.5| = 0.15 >= 0.247 * 0.5 = 0.1235,
        // BUT fails |Q - 0.5| >= 0.247 -> MUST NOT be decided!
        set_qs(&mut t2_00, 0.65, &[0.648, 0.649, 0.650, 0.651]);
        assert!(
            !is_decided_turn(&t2_00, 0.247, 0.012, 2),
            "2-pt (0-0) Q=0.65 fails |Q-0.5|>=0.247 and must NOT be marked decided"
        );
        // Q = 0.76 satisfies BOTH gates with flat spread (0.002 <= 0.012 * 0.5 = 0.006) -> decided!
        set_qs(&mut t2_00, 0.76, &[0.758, 0.759, 0.760, 0.761]);
        assert!(
            is_decided_turn(&t2_00, 0.247, 0.012, 2),
            "2-pt (0-0) Q=0.76 with flat spread satisfies both gates"
        );

        // 3-pt (2-2) deciding board: even_q = 0.50, eq_slope = 1.0.
        let mut p3_22 = base.clone().with_points_to_win(3);
        p3_22.scores = [2, 2];
        let mut t3_22 = Tier1::new(StepState::begin(&p3_22, 92), T1Params::default());
        t3_22.run(&HashLatticeEval, 16).unwrap();
        set_qs(&mut t3_22, 0.75, &[0.745, 0.748, 0.750, 0.753]);
        assert!(
            is_decided_turn(&t3_22, 0.247, 0.012, 2),
            "3-pt (2-2) deciding board Q=0.75 with spread 0.005<=0.012 must be decided"
        );

        // 3. Carryover MCAR v1 round-trip AND legacy compatibility (zeroed reserved bytes).
        let dir = tempdir().unwrap();
        let meta = CarryoverMeta {
            lview: true,
            lview_v2: true,
            t1_final: false,
            arb_roster: false,
            spells_v2: false,
        };
        let mut co_b1 = MinionsState::with_bid(0).with_points_to_win(2).with_turn_cap(100);
        co_b1.turn = 18;
        let mut co_b2 = MinionsState::with_bid(0).with_points_to_win(2).with_turn_cap(100);
        co_b2.scores = [1, 0];
        co_b2.turn = 35;

        let games = vec![
            CarriedGame {
                salt: 9001,
                gens_carried: 1,
                board_start_turn: 0,
                state: Minions::encode_state(&co_b1),
                lv_pending: Vec::new(),
                final_pending: Vec::new(),
                glog_turns: Vec::new(),
            },
            CarriedGame {
                salt: 9002,
                gens_carried: 2,
                board_start_turn: 26,
                state: Minions::encode_state(&co_b2),
                lv_pending: Vec::new(),
                final_pending: Vec::new(),
                glog_turns: Vec::new(),
            },
        ];
        let co_path = dir.path().join("carryover_mp.bin");
        save_carryover(&co_path, meta, &games).unwrap();
        let loaded = load_carryover(&co_path, meta).unwrap();
        assert_eq!(loaded.games.len(), 2);
        assert_eq!(loaded.games[0].board_start_turn, 0);
        assert_eq!(
            loaded.games[1].board_start_turn, 26,
            "new MCAR v1 carryover must round-trip board_start_turn bit-exact"
        );

        // Simulate legacy MCAR v1 file where bytes [10..12] of each game record were 0u16 pad.
        let mut legacy_bytes = fs_read(&co_path).unwrap();
        // Header is 24B; game 0 is 12B + STATE_BYTES + 12B (0 lv, 0 final, 0 glog);
        // game 1 starts at 24 + 12 + STATE_BYTES + 12, its pad is at +10..+12.
        let g1_pad = 24 + (12 + STATE_BYTES + 12) + 10;
        assert_eq!(
            u16::from_le_bytes(legacy_bytes[g1_pad..g1_pad + 2].try_into().unwrap()),
            26
        );
        legacy_bytes[g1_pad..g1_pad + 2].copy_from_slice(&0u16.to_le_bytes());
        let legacy_path = dir.path().join("carryover_legacy_pad0.bin");
        fs_write(&legacy_path, &legacy_bytes).unwrap();
        let legacy_loaded = load_carryover(&legacy_path, meta).unwrap();
        assert_eq!(legacy_loaded.games[0].board_start_turn, 0);
        assert_eq!(
            legacy_loaded.games[1].board_start_turn, 35,
            "legacy MCAR v1 pad=0 with scores!=[0,0] must conservatively anchor at real.turn"
        );
        assert!(decided_turn_ok(&co_b1, legacy_loaded.games[0].board_start_turn, 14));
        assert!(
            !decided_turn_ok(&co_b2, legacy_loaded.games[1].board_start_turn, 14),
            "legacy resumed MP board 2 must not trigger decided stop immediately"
        );
    }

    #[test]
    fn arb24_golden_binary_contract_roundtrip() {
        // Exact frozen byte sizes from #1376/#1386 for board10 (NUM_CELLS=100) and 7x7 (NUM_CELLS=49).
        assert_eq!(MLRS_V1_REC_BYTES, 200);
        assert_eq!(MLRS_REC_BYTES, 220);
        if NUM_CELLS == 100 {
            assert_eq!(MSTA_REC_BYTES, 412);
            assert_eq!(MLA2_REC_BYTES, 804);
            assert_eq!(MLAE_REC_BYTES, 412);
        } else {
            assert_eq!(MSTA_REC_BYTES, 312);
            assert_eq!(MLA2_REC_BYTES, 600);
            assert_eq!(MLAE_REC_BYTES, 312);
        }

        // Build a custom roster with high slots (15, 23) + asymmetric canonical avail.
        let mut defs = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        defs[0] = UnitDef::new(4, 2, 2, 2, 2, 1, false, false, false, false);
        defs[15] = UnitDef::new(6, 3, 3, 4, 2, 2, false, false, false, false);
        defs[23] = UnitDef::new(9, 4, 5, 6, 1, 2, false, false, false, false);
        let roster = UnitTable::intern(&defs);
        let avail_p0 = (1u32 << 2) | (1u32 << (2 + 15));
        let avail_p1 = (1u32 << (2 + 15)) | (1u32 << (2 + 23));

        let mut s0 = MinionsState::with_bid(2).with_roster(roster, [avail_p0, avail_p1]);
        s0.turn = 5;
        s0.side = 0;
        s0.reinforcements[0][1 + 15] = 2;
        s0.reinforcements[1][1 + 23] = 3;
        let st0 = StepState::begin(&s0, 101);
        assert!(!st0.flipped);

        let mut s1 = s0.clone();
        s1.turn = 6;
        s1.side = 1;
        let st1 = StepState::begin(&s1, 102);
        assert!(st1.flipped);

        // Canonical MLRS entry must be identical across side=0 and side=1 turns of the same game!
        let (mlrs0, side0) = canonical_roster_entry(&st0);
        let (mlrs1, side1) = canonical_roster_entry(&st1);
        assert_eq!(side0, 0);
        assert_eq!(side1, 1);
        assert_eq!(mlrs0, mlrs1);
        assert_eq!(u32::from_le_bytes(mlrs0[0..4].try_into().unwrap()), avail_p0);
        assert_eq!(u32::from_le_bytes(mlrs0[4..8].try_into().unwrap()), avail_p1);
        // Slot 23 UnitDef sits at byte 8 + 23 * 8 = 192..200:
        // [attack_dmg, defense, speed, range, cost, rebate, flags, flags2].
        assert_eq!(mlrs0[192], 5); // attack_dmg
        assert_eq!(mlrs0[193], 6); // defense
        assert_eq!(mlrs0[194], 1); // speed
        assert_eq!(mlrs0[195], 2); // range
        assert_eq!(mlrs0[196], 9); // cost
        assert_eq!(mlrs0[197], 4); // rebate
        assert_eq!(mlrs0[198], FLAG_OCCUPIED); // flags
        assert_eq!(mlrs0[199], 0); // flags2

        let dir = tempdir().unwrap();
        let d_t1 = dir.path().join("t1");
        let d_t2 = dir.path().join("t2");
        let d_t1e = dir.path().join("t1e");
        create_dir_all(&d_t1).unwrap();
        create_dir_all(&d_t2).unwrap();
        create_dir_all(&d_t1e).unwrap();

        // Write MSTA (2 records: side=0 and side=1 sharing 1 deduplicated MLRS entry).
        let mut w1 =
            ChunkWriter::new(d_t1.clone(), 0, MSTA_MAGIC, ARB_BIN_VERSION, MSTA_REC_BYTES, 64)
                .with_rosters();
        let t0 = arb_turn_inputs(&st0.base);
        let t1 = arb_turn_inputs(&st1.base);
        let ridx0 = w1.intern_roster(mlrs0).unwrap();
        let ridx1 = w1.intern_roster(mlrs1).unwrap();
        assert_eq!(ridx0, 0);
        assert_eq!(ridx1, 0, "same game side=0 and side=1 must dedup to 1 MLRS entry");
        encode_msta_record(ridx0, 0, 0, 128, 5, 7, 0.625, 0.5, &t0, &mut w1.buf);
        w1.added().unwrap();
        encode_msta_record(ridx1, 1, 0, 200, 6, 3, 0.375, 0.4, &t1, &mut w1.buf);
        w1.added().unwrap();
        w1.flush().unwrap();

        let msta_raw = fs_read(d_t1.join("chunk_0_00000.bin")).unwrap();
        let mlrs_raw = fs_read(d_t1.join("chunk_0_00000.rosters")).unwrap();
        assert_eq!(&msta_raw[0..4], MSTA_MAGIC);
        assert_eq!(u32::from_le_bytes(msta_raw[4..8].try_into().unwrap()), ARB_BIN_VERSION);
        assert_eq!(u32::from_le_bytes(msta_raw[8..12].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(msta_raw[12..16].try_into().unwrap()), MSTA_REC_BYTES as u32);
        assert_eq!(msta_raw.len(), 16 + 2 * MSTA_REC_BYTES);
        assert_eq!(&mlrs_raw[0..4], MLRS_MAGIC);
        assert_eq!(u32::from_le_bytes(mlrs_raw[4..8].try_into().unwrap()), MLRS_VERSION);
        assert_eq!(u32::from_le_bytes(mlrs_raw[8..12].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(mlrs_raw[12..16].try_into().unwrap()), 220);
        assert_eq!(&mlrs_raw[16..16 + MLRS_REC_BYTES], &mlrs0);

        // Verify exact MSTA field byte offsets on record 0:
        let r0 = &msta_raw[16..16 + MSTA_REC_BYTES];
        assert_eq!(u16::from_le_bytes(r0[0..2].try_into().unwrap()), 0); // roster_idx
        assert_eq!(r0[2], 0); // side
        assert_eq!(r0[3], 0); // stage
        assert_eq!(u16::from_le_bytes(r0[4..6].try_into().unwrap()), 128); // visits
        assert_eq!(u16::from_le_bytes(r0[6..8].try_into().unwrap()), 5); // turn
        assert_eq!(u16::from_le_bytes(r0[8..10].try_into().unwrap()), 7); // outcome
        assert_eq!(u16::from_le_bytes(r0[10..12].try_into().unwrap()), 0); // pad
        assert_eq!(f32::from_le_bytes(r0[12..16].try_into().unwrap()), 0.625); // target
        assert_eq!(f32::from_le_bytes(r0[16..20].try_into().unwrap()), 0.5); // prior
        let off_rboard = 20 + N_GLOBAL_SCALARS_S36 * 4;
        let off_rterr = off_rboard + NUM_CELLS;
        let off_rreinf = off_rterr + NUM_CELLS;
        assert_eq!(off_rboard, 164);
        assert_eq!(&r0[off_rboard..off_rterr], &t0.rboard);
        assert_eq!(&r0[off_rterr..off_rreinf], &t0.rterr);
        assert_eq!(r0[off_rreinf + 15 * 2], 2);
        assert_eq!(r0[off_rreinf + 23 * 2 + 1], 3);

        // Verify MLA2 + MLTK (.kids with MOVE_EXILE -> 66 and high-slot spawn 25 -> 65).
        let n0 = arb_node_inputs(&st0);
        let mut w2 =
            ChunkWriter::new(d_t2.clone(), 0, MLA2_MAGIC, ARB_BIN_VERSION, MLA2_REC_BYTES, 64)
                .with_rosters();
        w2.side = Some((b"MLTK", Vec::new(), T2_KID_BYTES));
        let ridx2 = w2.intern_roster(mlrs0).unwrap();
        encode_mla2_record(ridx2, 0, 1, 0, 2, 5, 42.0, 0.55, &t0, &n0, &mut w2.buf);
        let kids_buf = &mut w2.side.as_mut().unwrap().1;
        let k_exile = net_slot_for(NET_SLOTS_ARB, Stage::Moves, MOVE_EXILE);
        let k_sp23 = net_slot_for(NET_SLOTS_ARB, Stage::Spawns, 25);
        assert_eq!(k_exile, EXILE_SLOT_ARB as u8);
        assert_eq!(k_sp23, 65);
        for &(cell, slot, kn, kq) in &[(1u8, k_exile, 10.0f32, 0.4f32), (2u8, k_sp23, 32.0f32, 0.6f32)] {
            kids_buf.push(cell);
            kids_buf.push(slot);
            kids_buf.extend_from_slice(&0u16.to_le_bytes());
            kids_buf.extend_from_slice(&kn.to_le_bytes());
            kids_buf.extend_from_slice(&kq.to_le_bytes());
        }
        w2.added().unwrap();
        w2.flush().unwrap();

        let mla2_raw = fs_read(d_t2.join("chunk_0_00000.bin")).unwrap();
        let mltk_raw = fs_read(d_t2.join("chunk_0_00000.kids")).unwrap();
        assert_eq!(&mla2_raw[0..4], MLA2_MAGIC);
        assert_eq!(u32::from_le_bytes(mla2_raw[12..16].try_into().unwrap()), MLA2_REC_BYTES as u32);
        assert_eq!(mla2_raw.len(), 16 + MLA2_REC_BYTES);
        assert_eq!(&mltk_raw[0..4], b"MLTK");
        assert_eq!(u32::from_le_bytes(mltk_raw[8..12].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(mltk_raw[12..16].try_into().unwrap()), 12);
        assert_eq!(mltk_raw[17], 66);
        assert_eq!(mltk_raw[29], 65);
        let m2 = &mla2_raw[16..16 + MLA2_REC_BYTES];
        assert_eq!(u16::from_le_bytes(m2[6..8].try_into().unwrap()), 2); // kids
        assert_eq!(f32::from_le_bytes(m2[12..16].try_into().unwrap()), 42.0); // n
        assert_eq!(f32::from_le_bytes(m2[16..20].try_into().unwrap()), 0.55); // q
        let m2_rboard = 20 + 2 * N_GLOBAL_SCALARS_S36 * 4;
        assert_eq!(m2_rboard, 308);
        assert_eq!(&m2[m2_rboard..m2_rboard + NUM_CELLS], &t0.rboard);

        // Verify MLAE (kind=0 root + kind=1 decl).
        let mut we =
            ChunkWriter::new(d_t1e.clone(), 0, MLAE_MAGIC, ARB_BIN_VERSION, MLAE_REC_BYTES, 64)
                .with_rosters();
        let ridx_e = we.intern_roster(mlrs0).unwrap();
        let stats = [1.0f32, 0.5, 0.25, 0.1];
        encode_mlae_record(0, 0, ridx_e, stats, &t0.rscal, &t0.rboard, &t0.rterr, &t0.rreinf, &mut we.buf);
        encode_mlae_record(1, 0, ridx_e, stats, &n0.nscal, &n0.nfinal, &n0.nflags, &n0.nreinf, &mut we.buf);
        we.added().unwrap();
        we.added().unwrap();
        we.flush().unwrap();

        let mlae_raw = fs_read(d_t1e.join("chunk_0_00000.bin")).unwrap();
        assert_eq!(&mlae_raw[0..4], MLAE_MAGIC);
        assert_eq!(u32::from_le_bytes(mlae_raw[8..12].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(mlae_raw[12..16].try_into().unwrap()), MLAE_REC_BYTES as u32);
        assert_eq!(mlae_raw.len(), 16 + 2 * MLAE_REC_BYTES);
        assert_eq!(mlae_raw[16], 0); // kind=0
        assert_eq!(mlae_raw[16 + MLAE_REC_BYTES], 1); // kind=1
    }

    #[test]
    fn arb24_mcar_v2_mvar_mopn_and_roster_mix() {
        let dir = tempdir().unwrap();

        // 1. parse_roster_mix and DEFAULT_ROSTER_MIX validation.
        let def_mix = parse_roster_mix(DEFAULT_ROSTER_MIX).unwrap();
        assert_eq!(def_mix, default_roster_mix());
        let def_weight = |k: RosterKind| {
            def_mix
                .iter()
                .find(|&&(kk, _)| kk == k)
                .map(|&(_, w)| w)
                .unwrap()
        };
        assert!((def_weight(RosterKind::TechlineVar) - 0.45).abs() < 1e-6);
        assert!((def_weight(RosterKind::Random) - 0.40).abs() < 1e-6);
        assert!((def_weight(RosterKind::Classic) - 0.10).abs() < 1e-6);
        assert!((def_weight(RosterKind::Asym4) - 0.05).abs() < 1e-6);

        let alias_mix = parse_roster_mix("techline:0.5,catalog:0.5").unwrap();
        assert_eq!(alias_mix[0].0, RosterKind::TechlineVar);
        assert_eq!(alias_mix[1].0, RosterKind::Catalog);

        let mix = parse_roster_mix("random:0.70,catalog:0.15,classic:0.10,asym4:0.05").unwrap();
        let weight_of = |k: RosterKind| mix.iter().find(|&&(kk, _)| kk == k).map(|&(_, w)| w).unwrap();
        assert!((weight_of(RosterKind::Random) - 0.70).abs() < 1e-6);
        assert!((weight_of(RosterKind::Catalog) - 0.15).abs() < 1e-6);
        assert!((weight_of(RosterKind::Classic) - 0.10).abs() < 1e-6);
        assert!((weight_of(RosterKind::Asym4) - 0.05).abs() < 1e-6);
        assert!(parse_roster_mix("bogus:1.0").is_err());
        assert!(parse_roster_mix("random:0,classic:0").is_err());

        // 2. Build one canonical-classic state (v4) and one custom-roster state (v5).
        let s_classic = MinionsState::with_bid(2);
        let mut defs = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        defs[18] = UnitDef::new(7, 3, 3, 4, 2, 1, false, false, false, false);
        let custom_roster = UnitTable::intern(&defs);
        let mut s_custom = MinionsState::with_bid(1)
            .with_roster(custom_roster, [1u32 << (2 + 18), 1u32 << (2 + 18)]);
        s_custom.turn = 20;
        let b_classic = Minions::encode_state(&s_classic);
        let b_custom = Minions::encode_state(&s_custom);
        assert_eq!(b_classic.len(), STATE_BYTES);
        assert_eq!(b_custom.len(), STATE_BYTES_V5);

        // 3. MCAR v2 round-trip with mixed v4+v5 states + arb lv_pending (MSTA + MLRS).
        let meta_arb = CarryoverMeta {
            lview: true,
            lview_v2: true,
            t1_final: false,
            arb_roster: true,
            spells_v2: false,
        };
        let pending_rec = vec![0xABu8; MSTA_REC_BYTES + MLRS_REC_BYTES];
        let games = vec![
            CarriedGame {
                salt: 501,
                gens_carried: 1,
                board_start_turn: 0,
                state: b_classic.clone(),
                lv_pending: vec![(pending_rec.clone(), 0)],
                final_pending: Vec::new(),
                glog_turns: Vec::new(),
            },
            CarriedGame {
                salt: 502,
                gens_carried: 2,
                board_start_turn: 12,
                state: b_custom.clone(),
                lv_pending: Vec::new(),
                final_pending: Vec::new(),
                glog_turns: Vec::new(),
            },
        ];
        let co_path = dir.path().join("carryover_v2.bin");
        save_carryover(&co_path, meta_arb, &games).unwrap();
        let co_raw = fs_read(&co_path).unwrap();
        assert_eq!(&co_raw[0..4], CARRYOVER_MAGIC);
        assert_eq!(u32::from_le_bytes(co_raw[4..8].try_into().unwrap()), CARRYOVER_VERSION);
        let flags = co_raw[10];
        assert_ne!(flags & CARRYOVER_FLAG_ARB_ROSTER, 0);
        assert_eq!(
            u32::from_le_bytes(co_raw[12..16].try_into().unwrap()),
            (MSTA_REC_BYTES + MLRS_REC_BYTES) as u32
        );
        assert_eq!(u32::from_le_bytes(co_raw[16..20].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(co_raw[20..24].try_into().unwrap()), 2);

        let loaded = load_carryover(&co_path, meta_arb).unwrap();
        assert_eq!(loaded.games.len(), 2);
        assert_eq!(loaded.games[0].state, b_classic);
        assert_eq!(loaded.games[0].lv_pending, vec![(pending_rec, 0)]);
        assert_eq!(loaded.games[1].state, b_custom);
        assert_eq!(loaded.games[1].board_start_turn, 12);
        assert_eq!(Minions::decode_state(&loaded.games[1].state).unwrap(), s_custom);

        // Cross-mode load drops incompatible lv_pending cleanly instead of panicking.
        let meta_legacy = CarryoverMeta {
            lview: true,
            lview_v2: true,
            t1_final: false,
            arb_roster: false,
            spells_v2: false,
        };
        let loaded_cross = load_carryover(&co_path, meta_legacy).unwrap();
        assert!(loaded_cross.games[0].lv_pending.is_empty());

        // 4. MVAR & MOPN uniform-stride promotion on mixed classic+custom batches.
        let mvar_path = dir.path().join("var.bin");
        let recs = vec![
            VarRec {
                state: b_classic.clone(),
                turn: 4,
                source: VAR_SRC_T1,
                value: 0.5,
            },
            VarRec {
                state: b_custom.clone(),
                turn: 8,
                source: VAR_SRC_T2,
                value: 0.55,
            },
        ];
        save_mvar(&mvar_path, &recs).unwrap();
        let mvar_raw = fs_read(&mvar_path).unwrap();
        assert_eq!(&mvar_raw[0..4], MVAR_MAGIC);
        let loaded_mvar = load_mvar(&mvar_path).unwrap();
        assert_eq!(loaded_mvar.len(), 2);
        assert_eq!(loaded_mvar[0].state.len(), STATE_BYTES_V5);
        assert_eq!(loaded_mvar[1].state.len(), STATE_BYTES_V5);
        assert_eq!(Minions::decode_state(&loaded_mvar[0].state).unwrap(), s_classic);
        assert_eq!(Minions::decode_state(&loaded_mvar[1].state).unwrap(), s_custom);

        let pool_path = dir.path().join("openings.bin");
        save_pool(
            &pool_path,
            &[StepState::begin(&s_classic, 1), StepState::begin(&s_custom, 2)],
        )
        .unwrap();
        let loaded_pool = load_pool(&pool_path).unwrap();
        assert_eq!(loaded_pool.len(), 2);
        assert_eq!(loaded_pool[0].real_base(), s_classic);
        assert_eq!(loaded_pool[1].real_base(), s_custom);

        let built_path = dir.path().join("built_pool.bin");
        let summary = build_var_pool(&VarPoolConfig {
            inputs: vec![mvar_path],
            out: built_path.clone(),
            count: 4,
            seed: 7,
            start_frac: 0.25,
            peak_turn: 8,
            exp_base: 1.05,
            even_tau: 0.0,
            even_tol: 0.5,
            handicap_mean: HANDICAP_MEAN,
            handicap_std: 0.0,
            random_handicap: false,
            random_map_frac: 0.0,
            water_frac: 0.0,
            turn_cap: MAX_TURNS,
        })
        .unwrap();
        assert!(summary.total > 0);
        let built_pool = load_pool(&built_path).unwrap();
        assert!(!built_pool.is_empty());
        assert_eq!(CLASSIC_AVAIL, 0b0011_1110);

        // 5. generate with arb_roster=true stamps ARB24 marker & writes MSTA+MLRS chunks.
        struct ArbHashEval;
        impl LatticeEval for ArbHashEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                set_probe_lview_v2(true);
                set_probe_arb_roster(true);
                let exps = reqs
                    .iter()
                    .map(|r| {
                        let _ = arb_node_inputs(r.node);
                        let n = r.slots.len();
                        ExpandOut {
                            logits: vec![0.0; n],
                            values: vec![0.5; n],
                            value: 0.5,
                            energy: 0.0,
                            trunk: Some(Arc::from([f16::ZERO; 4].as_slice())),
                        }
                    })
                    .collect();
                let vals = states
                    .iter()
                    .map(|s| {
                        let _ = arb_turn_inputs(&s.base);
                        ValueOut {
                            v: 0.5,
                            trunk: Some(Arc::from([f16::ZERO; 4].as_slice())),
                        }
                    })
                    .collect();
                Ok((exps, vals))
            }
            fn lv_slots(&self) -> usize {
                NET_SLOTS_ARB
            }
        }
        let out_dir = dir.path().join("arb_gen_out");
        let mut cfg = base_cfg(out_dir.clone());
        cfg.arb_roster = true;
        cfg.target_t1 = 2;
        generate(&cfg, Arc::new(ArbHashEval)).unwrap();
        assert!(out_dir.join("ARB24").is_file(), "arb_roster run must stamp ARB24 marker");
        let gen_t1 = fs_read(out_dir.join("t1/chunk_0_00000.bin")).unwrap();
        let gen_rs = fs_read(out_dir.join("t1/chunk_0_00000.rosters")).unwrap();
        assert_eq!(&gen_t1[0..4], MSTA_MAGIC);
        assert_eq!(&gen_rs[0..4], MLRS_MAGIC);
    }

    #[test]
    fn latgen_mem_flag_parsing() {
        for off in ["", " ", "0", "false", "FALSE", "no", "NO", "off", "2"] {
            assert!(!latgen_mem_enabled(off), "expected OFF for {off:?}");
        }
        for on in ["1", " 1 ", "true", "TRUE", "True"] {
            assert!(latgen_mem_enabled(on), "expected ON for {on:?}");
        }
    }

    #[test]
    fn track_b_keywords_catalog_random_and_wire_roundtrip() {
        // 1. 22-unit ADOPTED_CATALOG coverage under RosterKind::Catalog sampling.
        assert_eq!(ADOPTED_CATALOG.len(), 22);
        let mut rng = ChaCha8Rng::seed_from_u64(0xB11D_F100_2026_1208);
        let mut seen_cat = [false; 22];
        let mut cat_blink = 0usize;
        let mut cat_flurry = 0usize;
        let mut cat_double_star = 0usize;
        for _ in 0..200 {
            let (roster, avail) = sample_roster(&mut rng, RosterKind::Catalog);
            assert_ne!(avail[0] & !3, 0);
            assert_ne!(avail[1] & !3, 0);
            for def in roster.slots() {
                if !def.is_occupied() {
                    continue;
                }
                assert!(def.is_valid_slot(), "invalid catalog slot {def:?}");
                if def.is_blink() {
                    cat_blink += 1;
                }
                if def.is_flurry() {
                    cat_flurry += 1;
                }
                if def.to_unit_stats().attack == Attack::Unsummon(2) {
                    cat_double_star += 1;
                }
                if let Some(pos) = ADOPTED_CATALOG.iter().position(|e| e.def == *def) {
                    seen_cat[pos] = true;
                }
            }
        }
        assert!(
            seen_cat.iter().all(|&x| x),
            "Catalog sampling must cover all 22 ADOPTED_CATALOG units; missing: {:?}",
            seen_cat
                .iter()
                .enumerate()
                .filter_map(|(i, &ok)| (!ok).then_some(ADOPTED_CATALOG[i].name))
                .collect::<Vec<_>>()
        );
        assert!(cat_blink > 0 && cat_flurry > 0 && cat_double_star > 0);

        // 2. RosterKind::Random generates valid blink, flurry, and ** units cleanly.
        let mut rnd_blink = 0usize;
        let mut rnd_flurry = 0usize;
        let mut rnd_double_star = 0usize;
        for _ in 0..200 {
            let (roster, avail) = sample_roster(&mut rng, RosterKind::Random);
            assert_ne!(avail[0] & !3, 0);
            assert_ne!(avail[1] & !3, 0);
            for def in roster.slots() {
                if !def.is_occupied() {
                    continue;
                }
                assert!(def.is_valid_slot(), "invalid random slot {def:?}");
                if def.is_blink() {
                    rnd_blink += 1;
                }
                if def.is_flurry() {
                    rnd_flurry += 1;
                }
                if def.unsummon_count() >= 2 {
                    rnd_double_star += 1;
                }
            }
        }
        assert!(rnd_blink > 0, "random rosters must include blink units");
        assert!(rnd_flurry > 0, "random rosters must include flurry units");
        assert!(rnd_double_star > 0, "random rosters must include ** units");

        // 3. MLRS / MCAR v2 / MVAR / MOPN bit-exact round-trip with blink / flurry / ** units.
        let mut defs = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        defs[0] = CAT_SORCERER; // **, flurry, blink, pers
        defs[1] = CAT_WIGHT; // flurry, lumb
        defs[2] = CAT_HORROR; // flurry, blink
        defs[3] = CAT_HAUNT; // blink, lumb
        defs[4] = CAT_VOID; // *, blink
        defs[5] = CAT_CERBERUS; // flurry, pers
        let kw_roster = UnitTable::intern(&defs);
        let avail_p0 = (1u32 << 2) | (1u32 << 3) | (1u32 << 4) | (1u32 << 5);
        let avail_p1 = (1u32 << 2) | (1u32 << 6) | (1u32 << 7);
        let mut kw_state = MinionsState::with_bid(2).with_roster(kw_roster, [avail_p0, avail_p1]);
        kw_state.turn = 9;
        kw_state.reinforcements[0][1 + 0] = 1;
        kw_state.reinforcements[1][1 + 4] = 2;
        let kw_step = StepState::begin(&kw_state, 777);

        // MLRS exact 8-byte layout for slot 0 (Sorcerer: attack_dmg=2, flags2=FLURRY|BLINK).
        let (mlrs, side) = canonical_roster_entry(&kw_step);
        assert_eq!(side, 0);
        assert_eq!(mlrs.len(), MLRS_REC_BYTES);
        let sorc_bytes = &mlrs[8..16];
        assert_eq!(sorc_bytes[0], 2); // ** -> attack_dmg == 2
        assert_eq!(sorc_bytes[1], 3); // defense == 3
        assert_eq!(
            sorc_bytes[6],
            FLAG_OCCUPIED | FLAG_PERSISTENT | FLAG_UNSUMMON
        );
        assert_eq!(sorc_bytes[7], FLAG2_FLURRY | FLAG2_BLINK);
        assert_eq!(UnitDef::from_bytes(sorc_bytes.try_into().unwrap()), CAT_SORCERER);
        let void_bytes = &mlrs[8 + 4 * 8..8 + 5 * 8];
        assert_eq!(void_bytes[0], 0); // * -> canonical attack_dmg == 0
        assert_eq!(void_bytes[7], FLAG2_BLINK);
        assert_eq!(UnitDef::from_bytes(void_bytes.try_into().unwrap()), CAT_VOID);

        // MCAR v2, MVAR, and MOPN round-trip preserving flags2 & multi-unsummon bit-exact.
        let dir = tempdir().unwrap();
        let kw_bytes = Minions::encode_state(&kw_state);
        assert_eq!(kw_bytes.len(), STATE_BYTES_V5);
        assert_eq!(Minions::decode_state(&kw_bytes).unwrap(), kw_state);

        let meta_arb = CarryoverMeta {
            lview: true,
            lview_v2: true,
            t1_final: false,
            arb_roster: true,
            spells_v2: false,
        };
        let co_path = dir.path().join("kw_mcar.bin");
        save_carryover(
            &co_path,
            meta_arb,
            &[CarriedGame {
                salt: 888,
                gens_carried: 1,
                board_start_turn: 4,
                state: kw_bytes.clone(),
                lv_pending: Vec::new(),
                final_pending: Vec::new(),
                glog_turns: Vec::new(),
            }],
        )
        .unwrap();
        let co_loaded = load_carryover(&co_path, meta_arb).unwrap();
        assert_eq!(co_loaded.games.len(), 1);
        assert_eq!(Minions::decode_state(&co_loaded.games[0].state).unwrap(), kw_state);

        let mvar_path = dir.path().join("kw_mvar.bin");
        save_mvar(
            &mvar_path,
            &[VarRec {
                state: kw_bytes,
                turn: 9,
                source: VAR_SRC_T1,
                value: 0.52,
            }],
        )
        .unwrap();
        let mvar_loaded = load_mvar(&mvar_path).unwrap();
        assert_eq!(mvar_loaded.len(), 1);
        assert_eq!(Minions::decode_state(&mvar_loaded[0].state).unwrap(), kw_state);

        let pool_path = dir.path().join("kw_mopn.bin");
        save_pool(&pool_path, &[kw_step]).unwrap();
        let pool_loaded = load_pool(&pool_path).unwrap();
        assert_eq!(pool_loaded.len(), 1);
        assert_eq!(pool_loaded[0].real_base(), kw_state);
    }

    /// Salt-keyed money-slope evaluator for deterministic `Task::EvenBid` pre-screen retry/fallback tests:
    /// each distinct game salt gets a configurable `bias_yellow` from `biases[idx]`, yielding a
    /// predictable equilibrium bid (`x ≈ round(bias_yellow / 0.05)`).
    struct SequenceBiasEval {
        biases: Vec<f32>,
        seen: Mutex<Vec<u64>>,
    }

    impl SequenceBiasEval {
        fn new(biases: Vec<f32>) -> Self {
            Self {
                biases,
                seen: Mutex::new(Vec::new()),
            }
        }

        fn bias_for(&self, salt: u64) -> f32 {
            let mut g = self.seen.lock().unwrap();
            let idx = match g.iter().position(|&s| s == salt) {
                Some(i) => i,
                None => {
                    g.push(salt);
                    g.len() - 1
                }
            };
            self.biases[idx.min(self.biases.len() - 1)]
        }
    }

    impl LatticeEval for SequenceBiasEval {
        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let (outs, _) = HashLatticeEval.both(reqs, &[])?;
            let vals = states
                .iter()
                .map(|s| {
                    let real = s.real_base();
                    let diff = f32::from(real.money[0]) - f32::from(real.money[1]);
                    let bias = self.bias_for(s.salt);
                    let yv = (0.5 + bias + 0.05 * diff).clamp(0.01, 0.99);
                    let v = if real.side == 0 { yv } else { 1.0 - yv };
                    ValueOut { v, trunk: None }
                })
                .collect();
            Ok((outs, vals))
        }
    }

    #[test]
    fn open_even_bid_zero_frac_and_screen_retry_fallback() {
        // 1. Turn-0 even_bid (`open_even_bid_zero_frac = 1.0`): starts at h=0 (zero cash inflation)
        //    with screen baseline=3 and produces clean `[0, x]` / `[-x, 0]` Turn-0 states.
        let td0 = tempdir().unwrap();
        let mut cfg0 = base_cfg(td0.path().to_path_buf());
        cfg0.from_start = true;
        cfg0.handicap = Some(3);
        cfg0.open_even_bid_frac = 1.0;
        cfg0.open_even_bid_turns = 2;
        cfg0.open_even_bid_zero_frac = 1.0;
        cfg0.open_even_bid_jitter_frac = 0.0;
        cfg0.even_bid_screen_max = 6;
        cfg0.even_bid_screen_tol = 0.08;
        cfg0.even_bid_screen_tries = 4;
        create_dir_all(cfg0.out.join("t1")).unwrap();
        create_dir_all(cfg0.out.join("t2")).unwrap();
        let c0 = GenCounters::default();
        let mut wk0 = make_worker(&cfg0, 3, false, 0, &cfg0.out.join("t1"), &cfg0.out.join("t2"), &c0);
        // Check initial task directly: Turn-0 EvenBid has base money [0, 0] and baseline = 3.
        let t0 = wk0.new_game().unwrap();
        match &t0 {
            Task::EvenBid { base, screen, .. } => {
                assert_eq!(base.turn, 0);
                assert_eq!(base.money, [0, 0], "Turn-0 even_bid must start with h=0 (no cash inflation)");
                assert_eq!(screen.baseline, 3, "Turn-0 even_bid screen baseline must be 3");
                assert_eq!(screen.open_turns, 0);
            }
            _ => panic!("expected Turn-0 Task::EvenBid when open_even_bid_zero_frac == 1.0"),
        }
        assert_eq!(c0.games.load(Relaxed), 1);

        // Drive Turn-0 EvenBid with bias_yellow = 0.25 -> equilibrium x = +5, |5 - 3| = 2 <= 6 (accepts try 1).
        let eval_ok = MoneySlopeEval { bias_yellow: 0.25 };
        let opens0 = wk0.open_phase(&eval_ok, 4).unwrap();
        assert_eq!(opens0.len(), 4);
        for st in &opens0 {
            let real = st.real_base();
            assert_eq!(real.turn, 0);
            assert_eq!(
                real.money[0].min(real.money[1]),
                0,
                "Turn-0 even_bid must produce clean [0, x] or [-x, 0] with zero cash inflation (got {:?})",
                real.money
            );
            assert_eq!(real.money[1], 5);
        }
        assert_eq!(c0.even_bid_rejects.load(Relaxed), 0);
        assert_eq!(c0.even_bid_fallbacks.load(Relaxed), 0);

        // 2. Retry until accepted (attempt 0: x=15 -> |15-3|=12 > 6 rejected; attempt 1: x=4 -> |4-3|=1 <= 6 accepted).
        //    Verify `c.games` is NOT double-incremented on retries.
        let td1 = tempdir().unwrap();
        let mut cfg1 = base_cfg(td1.path().to_path_buf());
        cfg1.from_start = true;
        cfg1.open_even_bid_frac = 1.0;
        cfg1.open_even_bid_zero_frac = 1.0;
        cfg1.even_bid_screen_max = 6;
        cfg1.even_bid_screen_tol = 0.08;
        cfg1.even_bid_screen_tries = 4;
        create_dir_all(cfg1.out.join("t1")).unwrap();
        create_dir_all(cfg1.out.join("t2")).unwrap();
        let c1 = GenCounters::default();
        let mut wk1 = make_worker(&cfg1, 3, false, 0, &cfg1.out.join("t1"), &cfg1.out.join("t2"), &c1);
        let eval_retry = SequenceBiasEval::new(vec![0.75, 0.20]);
        let mut tasks = vec![wk1.new_game().unwrap()];
        let mut deferred = Vec::new();
        let mut final_search: Option<StepState> = None;
        for _ in 0..200 {
            let f = wk1.submit_round(&mut tasks, &mut deferred, &eval_retry).unwrap();
            if !f.idle {
                wk1.feed(&mut tasks, f).unwrap();
            }
            if let Some(Task::Search { t1, .. }) = tasks.first() {
                final_search = Some(t1.nodes[0].state.clone());
                break;
            }
        }
        let fs1 = final_search.expect("retry must converge into Task::Search");
        assert_eq!(fs1.real_base().money, [0, 4], "accepted retry candidate must have x=4");
        assert_eq!(c1.games.load(Relaxed), 1, "retry must not double-increment c.games");
        assert_eq!(c1.even_bid_rejects.load(Relaxed), 1);
        assert_eq!(c1.even_bid_fallbacks.load(Relaxed), 0);

        // 3. Exhaust all `tries = 3` (x=15, x=11, x=13 against baseline=3, max=6) -> picks closest candidate (x=11).
        let td2 = tempdir().unwrap();
        let mut cfg2 = base_cfg(td2.path().to_path_buf());
        cfg2.from_start = true;
        cfg2.open_even_bid_frac = 1.0;
        cfg2.open_even_bid_zero_frac = 1.0;
        cfg2.even_bid_screen_max = 6;
        cfg2.even_bid_screen_tol = 0.08;
        cfg2.even_bid_screen_tries = 3;
        create_dir_all(cfg2.out.join("t1")).unwrap();
        create_dir_all(cfg2.out.join("t2")).unwrap();
        let c2 = GenCounters::default();
        let mut wk2 = make_worker(&cfg2, 3, false, 0, &cfg2.out.join("t1"), &cfg2.out.join("t2"), &c2);
        // Biases 0.75 -> x=15, 0.55 -> x=11 (closest to baseline 3!), 0.65 -> x=13.
        let eval_fb = SequenceBiasEval::new(vec![0.75, 0.55, 0.65]);
        let mut tasks2 = vec![wk2.new_game().unwrap()];
        let mut deferred2 = Vec::new();
        let mut fb_search: Option<StepState> = None;
        for _ in 0..300 {
            let f = wk2.submit_round(&mut tasks2, &mut deferred2, &eval_fb).unwrap();
            if !f.idle {
                wk2.feed(&mut tasks2, f).unwrap();
            }
            if let Some(Task::Search { t1, .. }) = tasks2.first() {
                fb_search = Some(t1.nodes[0].state.clone());
                break;
            }
        }
        let fs2 = fb_search.expect("fallback must converge into Task::Search");
        assert_eq!(
            fs2.real_base().money,
            [0, 11],
            "fallback must pick the closest candidate (x=11) among (15, 11, 13)"
        );
        assert_eq!(c2.games.load(Relaxed), 1, "fallback retries must not double-increment c.games");
        assert_eq!(c2.even_bid_rejects.load(Relaxed), 3);
        assert_eq!(c2.even_bid_fallbacks.load(Relaxed), 1);
    }

    #[test]
    fn rooted_search_max_secs_abandons_straggler() {
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.rooted_search_max_secs = 0.01;
        create_dir_all(cfg.out.join("t1")).unwrap();
        create_dir_all(cfg.out.join("t2")).unwrap();
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, false, 0, &cfg.out.join("t1"), &cfg.out.join("t2"), &c);
        let st = StepState::begin(&MinionsState::with_bid(3), 0x71E0_0001);
        let lat = Lattice::new(st).unwrap();
        let old = Instant::now() - Duration::from_secs(1);
        let mut task = Task::Rooted {
            lat,
            r: Rooted::new(0),
            tw: None,
            group_keys: Vec::new(),
            group_witness: None,
            started_at: old,
            last_progress_at: old,
            last_progress: (0, 0),
            active_ns: 0,
        };
        let next = wk.advance(&mut task).unwrap();
        assert!(
            matches!(next, Next::Replace(ref v) if v.is_empty()),
            "expired rooted search must cleanly abandon and replace with empty when queue is empty"
        );
        assert_eq!(c.rooted_done.load(Relaxed), 1);
        assert_eq!(c.rooted_abandoned.load(Relaxed), 1);
        assert_eq!(c.rooted_timed_out.load(Relaxed), 1);
        assert_eq!(c.t2_records.load(Relaxed), 0, "0-sink timed-out straggler must not write T2 record");

        // When >= 16 descents already completed before timeout, recover & emit `r.record`.
        let mut lat2 = Lattice::new(StepState::begin(&MinionsState::with_bid(3), 0x71E0_0002)).unwrap();
        let mut r2 = Rooted::new(0);
        let mut rp_big = cfg.rooted.clone();
        rp_big.n = 1000;
        rp_big.budget = 100_000;
        rp_big.inflight = 1;
        let mut needs = Vec::new();
        while r2.sinks().len() < 16 {
            needs.clear();
            if lat2.advance_rooted(&mut r2, &rp_big, &mut needs).unwrap() {
                break;
            }
            for nd in &needs {
                match *nd {
                    Need::Expand(n) => {
                        let (slots, node) = lat2.request(n);
                        let req = ExpandReq {
                            root: &lat2.start,
                            node,
                            slots: &slots,
                            trunk: lat2.trunk.clone(),
                        };
                        let out = HashLatticeEval.expand(&[req]).unwrap();
                        lat2.feed_expand(n, &out[0]);
                    }
                    Need::Value(n) => {
                        let out = HashLatticeEval.value1(lat2.nodes[n as usize].state()).unwrap();
                        lat2.feed_value(n, &out);
                    }
                    _ => unreachable!(),
                }
            }
        }
        assert!(r2.sinks().len() >= 16, "expected >= 16 completed descents before timeout");
        let old2 = Instant::now() - Duration::from_secs(1);
        let r2_prog = (r2.sinks().len(), r2.expansions);
        let mut task2 = Task::Rooted {
            lat: lat2,
            r: r2,
            tw: None,
            group_keys: Vec::new(),
            group_witness: None,
            started_at: old2,
            last_progress_at: old2,
            last_progress: r2_prog,
            active_ns: 0,
        };
        let next2 = wk.advance(&mut task2).unwrap();
        assert!(matches!(next2, Next::Replace(ref v) if v.is_empty()));
        assert_eq!(c.rooted_done.load(Relaxed), 2);
        assert_eq!(c.rooted_abandoned.load(Relaxed), 2);
        assert_eq!(c.rooted_timed_out.load(Relaxed), 2);
        assert_eq!(
            c.t2_records.load(Relaxed),
            1,
            "timed-out rooted search with >= 16 completed descents must recover and emit its T2 record"
        );
    }

    #[test]
    fn rooted_active_ns_isolates_sibling_from_wall_clock_stall() {
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.rooted_search_max_secs = 0.5;
        create_dir_all(cfg.out.join("t1")).unwrap();
        create_dir_all(cfg.out.join("t2")).unwrap();
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, false, 0, &cfg.out.join("t1"), &cfg.out.join("t2"), &c);

        // 1. Innocent sibling task: wall-clock elapsed (800ms) > max_secs (500ms) because another
        //    task stalled the worker or host had transient compile load, but active_ns == 0 and
        //    wall-clock < 4x safety cap (2.0s) -> must NOT time out!
        let st_a = StepState::begin(&MinionsState::with_bid(3), 0x71E0_0101);
        let lat_a = Lattice::new(st_a).unwrap();
        let old_a = Instant::now() - Duration::from_millis(800);
        let mut task_a = Task::Rooted {
            lat: lat_a,
            r: Rooted::new(0),
            tw: None,
            group_keys: Vec::new(),
            group_witness: None,
            started_at: old_a,
            last_progress_at: old_a,
            last_progress: (0, 0),
            active_ns: 0,
        };
        let next_a = wk.advance(&mut task_a).unwrap();
        assert!(
            matches!(next_a, Next::Wait(ref reqs) if !reqs.is_empty()),
            "innocent sibling with low active_ns must wait for eval instead of timing out"
        );
        assert_eq!(c.rooted_timed_out.load(Relaxed), 0);
        if let Task::Rooted { active_ns, .. } = task_a {
            assert!(
                active_ns > 0 && active_ns < 500_000_000,
                "active_ns={active_ns} must record only this task's own advance_rooted CPU time"
            );
        }

        // 2. Genuinely stalling task: active_ns >= max_secs (600ms >= 500ms) -> must time out!
        let st_b = StepState::begin(&MinionsState::with_bid(3), 0x71E0_0102);
        let lat_b = Lattice::new(st_b).unwrap();
        let now_b = Instant::now();
        let mut task_b = Task::Rooted {
            lat: lat_b,
            r: Rooted::new(0),
            tw: None,
            group_keys: Vec::new(),
            group_witness: None,
            started_at: now_b,
            last_progress_at: now_b,
            last_progress: (0, 0),
            active_ns: 600_000_000,
        };
        let next_b = wk.advance(&mut task_b).unwrap();
        assert!(matches!(next_b, Next::Replace(ref v) if v.is_empty()));
        assert_eq!(c.rooted_timed_out.load(Relaxed), 1);

        // 3. Generous 4x wall-clock safety net (2.5s >= 2.0s) still abandons genuine deadlocks.
        let st_c = StepState::begin(&MinionsState::with_bid(3), 0x71E0_0103);
        let lat_c = Lattice::new(st_c).unwrap();
        let old_c = Instant::now() - Duration::from_millis(2500);
        let mut task_c = Task::Rooted {
            lat: lat_c,
            r: Rooted::new(0),
            tw: None,
            group_keys: Vec::new(),
            group_witness: None,
            started_at: old_c,
            last_progress_at: old_c,
            last_progress: (0, 0),
            active_ns: 0,
        };
        let next_c = wk.advance(&mut task_c).unwrap();
        assert!(matches!(next_c, Next::Replace(ref v) if v.is_empty()));
        assert_eq!(c.rooted_timed_out.load(Relaxed), 2);
    }

    #[test]
    fn necro_mlrs_v2_s22_records_carryover_pool_mvar_and_mix() {
        // 1. Exact binary record sizes matching python/minions_lattice_learner.py.
        assert_eq!(MLRS_VERSION, 2);
        assert_eq!(MLRS_V1_REC_BYTES, 200);
        assert_eq!(MLRS_REC_BYTES, 220);
        assert_eq!(N_GLOBAL_SCALARS_S36, 36);
        assert_eq!(N_GLOBAL_SCALARS, 50);
        #[cfg(feature = "board10")]
        {
            assert_eq!(MSTA_REC_BYTES, 412);
            assert_eq!(MLA2_REC_BYTES, 804);
            assert_eq!(MLAE_REC_BYTES, 412);
        }
        #[cfg(not(feature = "board10"))]
        {
            assert_eq!(MSTA_REC_BYTES, 312);
            assert_eq!(MLA2_REC_BYTES, 600);
            assert_eq!(MLAE_REC_BYTES, 312);
        }

        // 2. MLRS v2 canonical entry: side=0 vs side=1 un-flips both avail and necros.
        let mut rng = ChaCha8Rng::seed_from_u64(0x9EC2_0001);
        let (roster, avail) = sample_roster(&mut rng, RosterKind::Asym4);
        let (gy, water) = generate_random_map(&mut rng, true);
        let mut st0 = MinionsState::with_map_and_bid(3, gy, water)
            .with_roster(roster, avail)
            .with_necros([NECRO_DEADLY, NECRO_ZOMBIE]);
        st0.side = 0;
        let ss0 = StepState::begin(&st0, 42);
        let (e0, s0_flag) = canonical_roster_entry(&ss0);
        assert_eq!(s0_flag, 0);
        assert_eq!(e0, encode_mlrs_entry(roster, avail, [NECRO_DEADLY, NECRO_ZOMBIE]));
        assert_eq!(&e0[200..208], &NECRO_DEADLY.def.to_bytes());
        assert_eq!(&e0[208..216], &NECRO_ZOMBIE.def.to_bytes());
        assert_eq!(&e0[216..220], &[2u8, 0, 2, 1]);

        let mut st1 = st0.clone();
        st1.side = 1;
        let ss1 = StepState::begin(&st1, 43);
        assert!(ss1.flipped);
        assert_eq!(ss1.base.necros, [NECRO_ZOMBIE, NECRO_DEADLY]);
        let (e1, s1_flag) = canonical_roster_entry(&ss1);
        assert_eq!(s1_flag, 1);
        assert_eq!(e1, e0, "side=1 canonical entry must un-flip both avail and necros");

        // 3. ChunkWriter flushes MLRS v2 (220B) alongside MSTA / MLA2 / MLAE s22 chunks.
        let td = tempdir().unwrap();
        let dump_dir: Option<PathBuf> = env_var("NECRO_RUST_DUMP_DIR").ok().map(PathBuf::from);
        let root_out = dump_dir.clone().unwrap_or_else(|| td.path().to_path_buf());
        let dir_t1 = root_out.join("t1");
        let dir_t2 = root_out.join("t2");
        let dir_ev = root_out.join("eval");
        create_dir_all(&dir_t1).unwrap();
        create_dir_all(&dir_t2).unwrap();
        create_dir_all(&dir_ev).unwrap();

        let mut w_t1 = ChunkWriter::new(
            dir_t1.clone(),
            0,
            MSTA_MAGIC,
            ARB_BIN_VERSION,
            MSTA_REC_BYTES,
            4,
        )
        .with_rosters();
        let rid0 = w_t1.intern_roster(e0).unwrap();
        assert_eq!(rid0, 0);
        let turn0 = arb_turn_inputs(&st0);
        let node0 = arb_node_inputs(&ss0);
        encode_msta_record(rid0, 0, 0, 128, 1, 1, 0.25, 0.15, &turn0, &mut w_t1.buf);
        assert_eq!(w_t1.buf.len(), MSTA_REC_BYTES);
        w_t1.added().unwrap();
        let turn1 = arb_turn_inputs(&ss1.base);
        let rid1 = w_t1.intern_roster(e1).unwrap();
        assert_eq!(rid1, rid0);
        encode_msta_record(rid1, 1, 0, 96, 2, 0, -0.30, -0.10, &turn1, &mut w_t1.buf);
        w_t1.added().unwrap();
        w_t1.flush().unwrap();

        let mut w_t2 = ChunkWriter::new(
            dir_t2.clone(),
            0,
            MLA2_MAGIC,
            ARB_BIN_VERSION,
            MLA2_REC_BYTES,
            4,
        )
        .with_rosters();
        w_t2.side = Some((b"MLTK", Vec::new(), T2_KID_BYTES));
        let rid_t2 = w_t2.intern_roster(e0).unwrap();
        encode_mla2_record(rid_t2, 0, 0, 0, 1, 1, 64.0, 0.20, &turn0, &node0, &mut w_t2.buf);
        assert_eq!(w_t2.buf.len(), MLA2_REC_BYTES);
        if let Some((_, side, _)) = w_t2.side.as_mut() {
            side.push(0u8);
            side.push(3u8);
            side.extend_from_slice(&0u16.to_le_bytes());
            side.extend_from_slice(&16.0f32.to_le_bytes());
            side.extend_from_slice(&0.2f32.to_le_bytes());
        }
        assert_eq!(w_t2.side.as_ref().unwrap().1.len(), T2_KID_BYTES);
        w_t2.added().unwrap();
        w_t2.flush().unwrap();

        let mut w_ev = ChunkWriter::new(
            dir_ev.clone(),
            0,
            MLAE_MAGIC,
            ARB_BIN_VERSION,
            MLAE_REC_BYTES,
            4,
        )
        .with_rosters();
        let rid_ev = w_ev.intern_roster(e0).unwrap();
        encode_mlae_record(
            0,
            0,
            rid_ev,
            [0.25, 0.10, -0.20, 0.50],
            &turn0.rscal,
            &turn0.rboard,
            &turn0.rterr,
            &turn0.rreinf,
            &mut w_ev.buf,
        );
        assert_eq!(w_ev.buf.len(), MLAE_REC_BYTES);
        w_ev.added().unwrap();
        w_ev.flush().unwrap();

        let mlrs_bytes = fs_read(dir_t1.join("chunk_0_00000.rosters")).unwrap();
        assert_eq!(&mlrs_bytes[0..4], MLRS_MAGIC);
        assert_eq!(u32::from_le_bytes(mlrs_bytes[4..8].try_into().unwrap()), MLRS_VERSION);
        assert_eq!(u32::from_le_bytes(mlrs_bytes[8..12].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(mlrs_bytes[12..16].try_into().unwrap()), MLRS_REC_BYTES as u32);
        assert_eq!(&mlrs_bytes[16..16 + MLRS_REC_BYTES], &e0);

        let msta_bytes = fs_read(dir_t1.join("chunk_0_00000.bin")).unwrap();
        assert_eq!(&msta_bytes[0..4], MSTA_MAGIC);
        assert_eq!(u32::from_le_bytes(msta_bytes[4..8].try_into().unwrap()), ARB_BIN_VERSION);
        assert_eq!(u32::from_le_bytes(msta_bytes[12..16].try_into().unwrap()), MSTA_REC_BYTES as u32);

        // 4. Carryover v2 with STATE_BYTES_V6 + legacy s18 pending drop.
        let mut st_arcane = MinionsState::with_map_and_bid(3, gy, water)
            .with_roster(roster, avail)
            .with_necros([NECRO_ARCANE, NECRO_FLURRY]);
        st_arcane.turn = 4;
        st_arcane.money = [9, 6];
        let raw_v6 = st_arcane.encode_state_v6();
        assert_eq!(raw_v6.len(), STATE_BYTES_V6);

        let car_path = td.path().join("carryover.bin");
        let meta = CarryoverMeta {
            lview: true,
            lview_v2: true,
            t1_final: false,
            arb_roster: true,
            spells_v2: false,
        };
        let pending_len = MSTA_REC_BYTES + MLRS_REC_BYTES;
        let carried = vec![CarriedGame {
            salt: 999,
            gens_carried: 1,
            board_start_turn: 0,
            state: raw_v6.clone(),
            lv_pending: vec![(vec![0xABu8; pending_len], 0)],
            final_pending: Vec::new(),
            glog_turns: Vec::new(),
        }];
        save_carryover(&car_path, meta, &carried).unwrap();
        let loaded = load_carryover(&car_path, meta).unwrap();
        assert_eq!(loaded.games.len(), 1);
        let decoded_car = Minions::decode_state(&loaded.games[0].state).unwrap();
        assert_eq!(decoded_car.necros, [NECRO_ARCANE, NECRO_FLURRY]);
        assert_eq!(loaded.games[0].lv_pending.len(), 1);
        assert_eq!(loaded.games[0].lv_pending[0].0.len(), pending_len);

        // Legacy s18 pending in carryover: state still loads, stale s18 pending dropped cleanly.
        let car_s18_path = td.path().join("carryover_s18.bin");
        let raw_st0 = st0.encode_state_v6();
        let mut legacy_mcar = Vec::new();
        legacy_mcar.extend_from_slice(CARRYOVER_MAGIC);
        legacy_mcar.extend_from_slice(&CARRYOVER_VERSION.to_le_bytes());
        legacy_mcar.extend_from_slice(&(NUM_CELLS as u16).to_le_bytes());
        legacy_mcar.push(meta.to_flags());
        legacy_mcar.push(0u8);
        legacy_mcar.extend_from_slice(&(MSTA_PENDING_BYTES_S18 as u32).to_le_bytes());
        legacy_mcar.extend_from_slice(&0u32.to_le_bytes());
        legacy_mcar.extend_from_slice(&1u32.to_le_bytes());
        legacy_mcar.extend_from_slice(&777u64.to_le_bytes());
        legacy_mcar.extend_from_slice(&1u16.to_le_bytes());
        legacy_mcar.extend_from_slice(&0u16.to_le_bytes());
        legacy_mcar.extend_from_slice(&(raw_st0.len() as u32).to_le_bytes());
        legacy_mcar.extend_from_slice(&raw_st0);
        legacy_mcar.extend_from_slice(&1u32.to_le_bytes());
        legacy_mcar.push(0u8);
        legacy_mcar.extend_from_slice(&vec![0xCDu8; MSTA_PENDING_BYTES_S18]);
        legacy_mcar.extend_from_slice(&0u32.to_le_bytes());
        legacy_mcar.extend_from_slice(&0u32.to_le_bytes());
        fs_write(&car_s18_path, &legacy_mcar).unwrap();
        let loaded_s18 = load_carryover(&car_s18_path, meta).unwrap();
        assert_eq!(loaded_s18.games.len(), 1);
        let decoded_s18 = Minions::decode_state(&loaded_s18.games[0].state).unwrap();
        assert_eq!(decoded_s18.necros, [NECRO_DEADLY, NECRO_ZOMBIE]);
        assert!(
            loaded_s18.games[0].lv_pending.is_empty(),
            "stale s18 pending must be dropped cleanly"
        );
        assert_eq!(loaded_s18.dropped_pending_records, 1);

        // 5. MOPN pool and MVAR var-pool preserve v6 Necros (including mixed v4/v5/v6 promotion).
        let pool_path = td.path().join("pool.bin");
        let ss_arc = StepState::begin(&st_arcane, 55);
        save_pool(&pool_path, &[ss0.clone(), ss_arc.clone()]).unwrap();
        let loaded_pool = load_pool(&pool_path).unwrap();
        assert_eq!(loaded_pool.len(), 2);
        assert_eq!(loaded_pool[0].real_base().necros, [NECRO_DEADLY, NECRO_ZOMBIE]);
        assert_eq!(loaded_pool[1].real_base().necros, [NECRO_ARCANE, NECRO_FLURRY]);

        let mvar_path = td.path().join("var.mvar");
        let vrec_v6 = VarRec {
            state: raw_v6,
            turn: 4,
            value: 0.12,
            source: VAR_SRC_T1,
        };
        let raw_classic = Minions::encode_state(&MinionsState::with_bid(3));
        let vrec_v4 = VarRec {
            state: raw_classic,
            turn: 2,
            value: 0.05,
            source: VAR_SRC_T2,
        };
        save_mvar(&mvar_path, &[vrec_v4, vrec_v6]).unwrap();
        let mvar_loaded = load_mvar(&mvar_path).unwrap();
        assert_eq!(mvar_loaded.len(), 2);
        assert_eq!(mvar_loaded[0].state.len(), STATE_BYTES_V6);
        assert_eq!(mvar_loaded[1].state.len(), STATE_BYTES_V6);
        assert_eq!(
            Minions::decode_state(&mvar_loaded[0].state).unwrap().necros,
            [NECRO_BASIC, NECRO_BASIC]
        );
        assert_eq!(
            Minions::decode_state(&mvar_loaded[1].state).unwrap().necros,
            [NECRO_ARCANE, NECRO_FLURRY]
        );

        // 6. --necro-mix parser, presets, sampler, and Worker::start_state integration.
        assert_eq!(DEFAULT_NECRO_MIX, "basic:1");
        let def_mix = default_necro_mix();
        assert_eq!(def_mix, vec![(NecroMixRegime::Basic, 1.0)]);
        let track2_mix = parse_necro_mix(TRACK2_NECRO_MIX).unwrap();
        assert_eq!(track2_mix.len(), 4);
        assert_eq!(
            parse_necro_mix("deadly_vs_zombie:1").unwrap(),
            vec![(NecroMixRegime::Fixed([NECRO_DEADLY, NECRO_ZOMBIE]), 1.0)]
        );
        assert_eq!(
            parse_necro_mix("flurry:1").unwrap(),
            vec![(NecroMixRegime::Fixed([NECRO_FLURRY, NECRO_FLURRY]), 1.0)]
        );
        assert_eq!(
            parse_necro_mix("sym_any:0.5,asym_any:0.5").unwrap(),
            vec![
                (NecroMixRegime::SymAny, 0.5),
                (NecroMixRegime::AsymAny, 0.5),
            ]
        );
        assert!(parse_necro_mix("bogus:1").is_err());
        assert!(parse_necro_mix("basic:0").is_err());

        let mut seen_asym = false;
        let mut seen_sym_spec = false;
        let mut seen_names = HashSet::new();
        for _ in 0..200 {
            let [n0, n1] = sample_necro_mix(&mut rng, &track2_mix);
            assert!(n0.is_valid() && n1.is_valid());
            seen_names.insert(n0.name());
            seen_names.insert(n1.name());
            if n0 != n1 {
                seen_asym = true;
            } else if n0 != NECRO_BASIC && n0 != NECRO_ARCANE {
                seen_sym_spec = true;
            }
        }
        assert!(seen_asym, "TRACK2_NECRO_MIX must sample asymmetric pairs");
        assert!(seen_sym_spec, "TRACK2_NECRO_MIX must sample symmetric specialists");
        assert_eq!(seen_names.len(), NECRO_CATALOG.len(), "all 7 Necros must be sampled");
        assert_eq!(
            sample_necro_mix(
                &mut rng,
                &[(NecroMixRegime::Fixed([NECRO_MOUNTED, NECRO_RANGED]), 1.0)],
            ),
            [NECRO_MOUNTED, NECRO_RANGED]
        );

        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.from_start = true;
        cfg.necro_mix = parse_necro_mix("deadly_vs_zombie:1").unwrap();
        create_dir_all(cfg.out.join("t1")).unwrap();
        create_dir_all(cfg.out.join("t2")).unwrap();
        let cnt = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, false, 0, &cfg.out.join("t1"), &cfg.out.join("t2"), &cnt);
        let st_wk = wk.start_state(3, 123);
        assert_eq!(st_wk.real_base().necros, [NECRO_DEADLY, NECRO_ZOMBIE]);
    }

    #[test]
    fn sink_trunks_disabled_for_rooted_walk_anchor_tasks() {
        struct TrunkSpyEval {
            recorded: Mutex<Vec<Vec<bool>>>,
            dummy_trunk: Trunk,
        }
        impl LatticeEval for TrunkSpyEval {
            fn both(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
            ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
                let (outs, mut vals) = HashLatticeEval.both(reqs, states)?;
                for v in &mut vals {
                    v.trunk = Some(Arc::clone(&self.dummy_trunk));
                }
                Ok((outs, vals))
            }
            fn submit_with_trunks(
                &self,
                reqs: &[ExpandReq],
                states: &[&StepState],
                state_trunks: &[bool],
            ) -> Result<Pending> {
                if !states.is_empty() {
                    self.recorded.lock().unwrap().push(state_trunks.to_vec());
                }
                let (outs, mut vals) = HashLatticeEval.both(reqs, states)?;
                for (i, v) in vals.iter_mut().enumerate() {
                    if state_trunks.is_empty() || state_trunks.get(i).copied().unwrap_or(false) {
                        v.trunk = Some(Arc::clone(&self.dummy_trunk));
                    } else {
                        // Even when a non-ORT evaluator supplies a trunk anyway, `Lattice::feed_value`
                        // must drop it via `set_sink_trunks_override(Some(SinkTrunks::Off))`.
                        v.trunk = Some(Arc::clone(&self.dummy_trunk));
                    }
                }
                Ok(Pending::ready(Ok((outs, vals))))
            }
        }

        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.rooted.n = 4;
        cfg.rooted.min_per_kid = 1;
        cfg.rooted.inflight = 2;
        cfg.walk.n2 = 4;
        cfg.walk.inflight = 2;
        create_dir_all(cfg.out.join("t1")).unwrap();
        create_dir_all(cfg.out.join("t2")).unwrap();
        let cnt = GenCounters::default();
        let mut wk = make_worker(&cfg, 0, false, 0, &cfg.out.join("t1"), &cfg.out.join("t2"), &cnt);
        let spy = TrunkSpyEval {
            recorded: Mutex::new(Vec::new()),
            dummy_trunk: Arc::from(vec![f16::from_f32(1.0); 8]),
        };

        let st = StepState::begin(&MinionsState::with_bid(3), 0x51A0_0001);

        // 1. `Task::Rooted` (default: no `--kth-cdf`, `rooted_keep == 0`): every `LatValue`
        //    must pass `state_trunks == false` AND store 0 sink trunks even when eval returns Some(trunk).
        assert!(!wk.rooted_needs_sink_trunks());
        let lat_r = wk.make_rooted_lattice(st.clone(), None).unwrap();
        let now_r = Instant::now();
        let mut tasks = vec![Task::Rooted {
            lat: lat_r,
            r: Rooted::new(0),
            tw: None,
            group_keys: Vec::new(),
            group_witness: None,
            started_at: now_r,
            last_progress_at: now_r,
            last_progress: (0, 0),
            active_ns: 0,
        }];
        let mut def = Vec::new();
        let mut saw_valued_sink = false;
        for _ in 0..200 {
            if tasks.is_empty() {
                break;
            }
            let inf = wk.submit_round(&mut tasks, &mut def, &spy).unwrap();
            if !inf.val_idx.is_empty() {
                saw_valued_sink = true;
            }
            wk.feed(&mut tasks, inf).unwrap();
            if let Some(Task::Rooted { lat, .. }) = tasks.first() {
                for (nid, nd) in lat.nodes.iter().enumerate() {
                    if nd.value.is_some() {
                        assert!(
                            lat.sink_trunk(nid as u32).is_none(),
                            "Task::Rooted must never cache sink_trunk"
                        );
                    }
                }
            }
        }
        assert!(saw_valued_sink, "Task::Rooted must evaluate >=1 sink");
        {
            let rec = spy.recorded.lock().unwrap();
            assert!(!rec.is_empty());
            assert!(
                rec.iter().all(|v| v.iter().all(|&b| !b)),
                "Task::Rooted must pass need_tr=false for all LatValue queries: {rec:?}"
            );
        }

        // 2. `Task::Walk`: every `LatValue` must pass `state_trunks == false`.
        spy.recorded.lock().unwrap().clear();
        let mut lat_w = wk.make_rooted_lattice(st.clone(), None).unwrap();
        lat_w.set_root_lattice(true);
        let mut walk_tasks = vec![Task::Walk {
            lat: lat_w,
            walk: Walk::new(&cfg.walk),
        }];
        let mut saw_walk_val = false;
        for _ in 0..200 {
            if walk_tasks.is_empty() {
                break;
            }
            let inf = wk.submit_round(&mut walk_tasks, &mut def, &spy).unwrap();
            if !inf.val_idx.is_empty() {
                saw_walk_val = true;
            }
            wk.feed(&mut walk_tasks, inf).unwrap();
        }
        assert!(saw_walk_val, "Task::Walk must evaluate >=1 sink");
        {
            let rec = spy.recorded.lock().unwrap();
            assert!(
                rec.iter().all(|v| v.iter().all(|&b| !b)),
                "Task::Walk must pass need_tr=false for all LatValue queries: {rec:?}"
            );
        }

        // 3. `Task::Anchor`: every `LatValue` must pass `state_trunks == false`.
        spy.recorded.lock().unwrap().clear();
        let mut lat_a = wk.make_rooted_lattice(st.clone(), None).unwrap();
        lat_a.set_root_lattice(true);
        let mut anchor_tasks = vec![Task::Anchor {
            lat: lat_a,
            r: Rooted::new(0),
            fallback: (st.clone(), None),
        }];
        let mut saw_anchor_val = false;
        for _ in 0..200 {
            if anchor_tasks.is_empty()
                || matches!(anchor_tasks.first(), Some(Task::Search { .. }))
            {
                break;
            }
            let inf = wk.submit_round(&mut anchor_tasks, &mut def, &spy).unwrap();
            if !inf.val_idx.is_empty() {
                let rec = spy.recorded.lock().unwrap();
                let last = rec.last().expect("recorded state_trunks");
                for (j, &k) in inf.val_idx.iter().enumerate() {
                    if matches!(inf.reqs[k].1, Req::LatValue { .. }) {
                        assert!(
                            !last[j],
                            "Task::Anchor must pass need_tr=false for all LatValue queries"
                        );
                        saw_anchor_val = true;
                    }
                }
            }
            wk.feed(&mut anchor_tasks, inf).unwrap();
        }
        assert!(saw_anchor_val, "Task::Anchor must evaluate >=1 sink");

        // 4. `Task::Search`: root sink obeys `keep_sink_trunks_at(true)` and root node is `true`.
        spy.recorded.lock().unwrap().clear();
        let mut search_tasks = vec![wk.search(st, None)];
        let mut saw_search_sink = false;
        for _ in 0..40 {
            let inf = wk.submit_round(&mut search_tasks, &mut def, &spy).unwrap();
            if !inf.val_idx.is_empty() {
                let rec = spy.recorded.lock().unwrap();
                let last = rec.last().expect("recorded state_trunks");
                for (j, &k) in inf.val_idx.iter().enumerate() {
                    if let (_, Req::T1Value { t1, n }) = inf.reqs[k] {
                        let expected = if n == NONE {
                            true
                        } else {
                            keep_sink_trunks_at(t1 == 0)
                        };
                        assert_eq!(last[j], expected);
                        if n != NONE {
                            saw_search_sink = true;
                        }
                    }
                }
            }
            wk.feed(&mut search_tasks, inf).unwrap();
            if saw_search_sink {
                break;
            }
        }
        assert!(saw_search_sink, "Task::Search must evaluate >=1 sink");
    }

    #[test]
    fn select_stage_balanced_retains_pick_necro_first_and_v7_pool_carryover() {
        // 1. S6: `select_stage_balanced` drains `Stage::PickNecro` FIRST with 100% retention
        // (up to `want`), then splits remaining budget across the 3 classic stages.
        let mut items: Vec<(u32, Stage)> = Vec::new();
        for i in 0..4u32 {
            items.push((100 + i, Stage::PickNecro));
        }
        for i in 0..20u32 {
            items.push((i, Stage::Fates));
            items.push((20 + i, Stage::Moves));
            items.push((40 + i, Stage::Spawns));
        }
        let (kept, kept_counts, avail) = select_stage_balanced(items, 10);
        assert_eq!(kept.len(), 10);
        assert_eq!(avail, [20, 20, 20]);
        assert_eq!(kept_counts, [2, 2, 2]);
        for id in 100..104u32 {
            assert!(
                kept.contains(&id),
                "PickNecro item {id} must be retained first; kept={kept:?}"
            );
        }
        // When PickNecro items exceed `want`, ALL `want` slots go to PickNecro.
        let many_pn: Vec<(u32, Stage)> = (0..6u32)
            .map(|i| (i, Stage::PickNecro))
            .chain((10..20u32).map(|i| (i, Stage::Fates)))
            .collect();
        let (kept_pn, kept_classic, _) = select_stage_balanced(many_pn, 4);
        assert_eq!(kept_pn, vec![0, 1, 2, 3]);
        assert_eq!(kept_classic, [0, 0, 0]);

        // 2. `sample_necros_used_subset` always returns a proper subset (< 0x3F).
        let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_CAFE);
        let mut saw_zero = false;
        let mut saw_five = false;
        for _ in 0..500 {
            let m = sample_necros_used_subset(&mut rng);
            assert_eq!(m & !ALL_ADV_NECROS_MASK, 0);
            assert_ne!(m, ALL_ADV_NECROS_MASK, "subset must never be full 0x3F");
            if m == 0 {
                saw_zero = true;
            }
            if m.count_ones() == 5 {
                saw_five = true;
            }
        }
        assert!(saw_zero && saw_five, "expected full range 0..=5 bits");

        // 3. v7 state roundtrip across `save_pool`/`load_pool`, `save_mvar`/`load_mvar`,
        // and `save_carryover`/`load_carryover` (including mixed v4/v7 promotion).
        let dir = tempdir().unwrap();
        let s_classic = MinionsState::with_bid(0);
        let mut s_v7 = MinionsState::with_bid(0)
            .with_points_to_win(2)
            .with_adv_necro_sel(true)
            .with_necro_pick_pending([true, false])
            .with_necros_used([0b00_1010, 0b01_0001]);
        s_v7.necros = [NECRO_BASIC, NECRO_FLURRY];
        s_v7.scores = [1, 0];
        s_v7.prime_nw_hist();
        let v7_bytes = Minions::encode_state(&s_v7);
        assert_eq!(v7_bytes.len(), STATE_BYTES_V7);

        let pool_path = dir.path().join("pool.bin");
        save_pool(
            &pool_path,
            &[StepState::begin(&s_classic, 0), StepState::begin(&s_v7, 0)],
        )
        .unwrap();
        let loaded_pool = load_pool(&pool_path).unwrap();
        assert_eq!(loaded_pool.len(), 2);
        assert!(loaded_pool[0].real_base().has_default_necro_sel());
        let rb = loaded_pool[1].real_base();
        assert!(rb.adv_necro_sel);
        assert_eq!(rb.necro_pick_pending, [true, false]);
        assert_eq!(rb.necros_used, [0b00_1010, 0b01_0001]);
        assert_eq!(rb.necros, [NECRO_BASIC, NECRO_FLURRY]);

        let mvar_path = dir.path().join("mvar.bin");
        let recs = vec![
            VarRec {
                state: Minions::encode_state(&s_classic),
                turn: 2,
                value: 0.1,
                source: VAR_SRC_CHOSEN,
            },
            VarRec {
                state: v7_bytes.clone(),
                turn: 5,
                value: -0.25,
                source: VAR_SRC_T1,
            },
        ];
        save_mvar(&mvar_path, &recs).unwrap();
        let loaded_mvar = load_mvar(&mvar_path).unwrap();
        assert_eq!(loaded_mvar.len(), 2);
        assert_eq!(loaded_mvar[0].state.len(), STATE_BYTES_V7);
        assert_eq!(loaded_mvar[1].state.len(), STATE_BYTES_V7);
        let d_mvar = Minions::decode_state(&loaded_mvar[1].state).unwrap();
        assert!(d_mvar.adv_necro_sel);
        assert_eq!(d_mvar.necros_used, [0b00_1010, 0b01_0001]);
        assert_eq!(d_mvar.necro_pick_pending, [true, false]);

        let co_path = dir.path().join("carryover.bin");
        let meta = CarryoverMeta {
            lview: true,
            lview_v2: true,
            t1_final: true,
            arb_roster: true,
            spells_v2: false,
        };
        let games = vec![CarriedGame {
            salt: 42,
            gens_carried: 1,
            board_start_turn: 3,
            state: v7_bytes.clone(),
            lv_pending: vec![(vec![0u8; MSTA_PENDING_BYTES], 0)],
            final_pending: vec![(v7_bytes.clone(), 5)],
            glog_turns: Vec::new(),
        }];
        save_carryover(&co_path, meta, &games).unwrap();
        let loaded_co = load_carryover(&co_path, meta).unwrap();
        assert_eq!(loaded_co.games.len(), 1);
        assert_eq!(loaded_co.games[0].state.len(), STATE_BYTES_V7);
        assert_eq!(loaded_co.games[0].lv_pending.len(), 1);
        assert_eq!(
            MSTA_PENDING_BYTES - MSTA_PENDING_BYTES_S22,
            (36 - 22) * 4,
            "s36 vs s22 MSTA pending byte delta must be +56B (14 f32 scalars)"
        );
    }

    #[test]
    fn wave22_rooted_group_push_time_and_evicted_sink_ensure_state() {
        let dir = tempdir().unwrap();
        let mut cfg = base_cfg(dir.path().to_path_buf());
        cfg.n1 = 12;
        cfg.inflight1 = 1;
        cfg.rooted_frac = 1.0;
        cfg.rooted_per_t1 = 1.0;
        cfg.rooted_stage_balance = true;
        cfg.rooted.n = 4;
        cfg.rooted.min_per_kid = 1;
        cfg.rooted.inflight = 1;
        cfg.t1.t2_take = true;
        cfg.t1.pw_c = 4.0;
        let t1_dir = cfg.out.join("t1");
        let t2_dir = cfg.out.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();

        let rooted_q: Mutex<Vec<RootedGroup>> = Mutex::new(Vec::new());
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, false, 0, &t1_dir, &t2_dir, &c);
        wk.rooted_q = Some(&rooted_q);
        wk.draining = true;

        let pos = MinionsState::with_bid(3);
        let start = StepState::begin(&pos, 2209);
        let mut t1 = Tier1::new(start, cfg.t1.clone());
        t1.run(&HashLatticeEval, cfg.n1).unwrap();
        let _ = wk.finish_turn(&mut t1, true).unwrap();

        let (n_groups, n_keys) = {
            let gq = rooted_q.lock().unwrap();
            let total_keys: usize = gq.iter().map(|g| g.keys.len()).sum();
            for g in gq.iter() {
                assert_eq!(g.keys.len(), g.stages.len());
                assert!(g.witness.is_some());
            }
            (gq.len(), total_keys)
        };
        assert_eq!(
            n_groups, 1,
            "one turn must push exactly 1 RootedGroup sharing 1 StepState + witness"
        );
        assert!(n_keys >= 1, "expected at least 1 queued path key");
        assert_eq!(c.rooted_queued.load(Relaxed), n_keys as u64);

        // Run rooted_phase directly on the pushed RootedGroup queue to verify
        // stage-balanced selection + grouping + search complete cleanly.
        c.t1_records.store(n_keys as u64, Relaxed);
        rooted_phase(
            &cfg,
            3,
            false,
            Arc::new(HashLatticeEval),
            &c,
            &rooted_q,
            &t1_dir,
            &t2_dir,
        )
        .unwrap();
        assert!(rooted_q.lock().unwrap().is_empty());
        assert_eq!(c.rooted_errors.load(Relaxed), 0);
        assert!(c.t2_records.load(Relaxed) >= 1);
    }

    #[test]
    fn wave25_rooted_group_merge_and_donate_preserves_per_key_witnesses() {
        let td = tempdir().unwrap();
        let mut cfg = base_cfg(td.path().to_path_buf());
        cfg.workers = 2;
        cfg.rooted_tasks = 2;
        let t1_dir = cfg.out.join("t1");
        let t2_dir = cfg.out.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();

        // Construct a clean 4-unit non-spell position (`PHASE_ATTACK`, 3 movable friendlies +
        // 1 far enemy Necro whose fate is forced `TARGET_STAY` -> `start.stage == Stage::Moves`,
        // `n_f == 0`). Build two conflicting 2-bit move keys (`key_a`: vars 0,1 = 0; `key_b`:
        // vars 0,1 = 1) with distinct complete `TurnSpec` witnesses (`wit_a != wit_b`) that ONLY
        // agree with their own key.
        let mut pos = MinionsState::with_bid(3);
        pos.cells = [0; NUM_CELLS];
        pos.pstate = [0; NUM_CELLS];
        pos.water = 0;
        pos.side = 0;
        pos.phase = PHASE_ATTACK;
        pos.turn = 4;
        pos.money = [0, 0];
        let n0 = idx(2, 2);
        let f1 = idx(3, 4);
        let f2 = idx(5, 3);
        let n1 = idx(8, 8);
        pos.cells[n0 as usize] = encode_cell(0, Unit::NECROMANCER);
        pos.cells[f1 as usize] = encode_cell(0, Unit::SKELETON);
        pos.cells[f2 as usize] = encode_cell(0, Unit::ZOMBIE);
        pos.cells[n1 as usize] = encode_cell(1, Unit::NECROMANCER);
        pos.prime_nw_hist();
        let start = StepState::begin(&pos, 25001);
        assert_eq!(start.stage, Stage::Fates);

        let step_off = MOVE_OFF[n0 as usize][idx(3, 2) as usize];
        assert_ne!(step_off, 0);
        assert_eq!(MOVE_OFF[f1 as usize][idx(4, 4) as usize], step_off);
        assert_eq!(MOVE_OFF[f2 as usize][idx(6, 3) as usize], step_off);

        let mut wit_a = TurnSpec::empty();
        wit_a.targets[n1 as usize] = TARGET_STAY;
        wit_a.moves[n0 as usize] = 0;
        wit_a.moves[f1 as usize] = 0;
        wit_a.moves[f2 as usize] = 0;

        let mut wit_b = TurnSpec::empty();
        wit_b.targets[n1 as usize] = TARGET_STAY;
        wit_b.moves[n0 as usize] = step_off;
        wit_b.moves[f1 as usize] = step_off;
        wit_b.moves[f2 as usize] = step_off;

        // `Lattice::new` runs `necro_kill`, which spares far enemy `n1` (`TARGET_STAY`) before
        // building the root node, so `n_f == 0` and vars `0, 1, 2` are the three friendly moves
        // (`n0, f2, f1`). Committing vars `0, 1` leaves var `2` undecided (`Stage::Moves`), and
        // `wit_a` disagrees with `key_b` while `wit_b` disagrees with `key_a`.
        let key_a = Key::default().with(0, 0).with(1, 0);
        let key_b = Key::default().with(0, step_off).with(1, step_off);
        let stage_a = Stage::Moves;
        let stage_b = Stage::Moves;
        assert_ne!(key_a, key_b);
        assert_ne!(wit_a, wit_b);

        let arc_a = Arc::new(wit_a);
        let arc_b = Arc::new(wit_b);
        let fake_trunk: Arc<[f16]> = Arc::from([f16::from_f32(0.75); 4]);

        // Group 1 uses explicit per-key witness `arc_a`; Group 2 uses group-level `witness = Some(arc_b)`
        // with `None` per-key slot (testing normalization before merge); Group 3 has `None` witness
        // for root key (testing sibling fallback after merge).
        let surviving = vec![
            RootedGroup {
                start: start.clone(),
                keys: vec![(key_a, None, None, None, Some(arc_a.clone()))],
                stages: vec![stage_a],
                trunk: Some(fake_trunk.clone()),
                witness: Some(arc_a.clone()),
            },
            RootedGroup {
                start: start.clone(),
                keys: vec![(key_b, None, None, None, None)],
                stages: vec![stage_b],
                trunk: None,
                witness: Some(arc_b.clone()),
            },
            RootedGroup {
                start: start.clone(),
                keys: vec![(Key::default(), None, None, None, None)],
                stages: vec![start.stage],
                trunk: None,
                witness: None,
            },
        ];

        let merged = merge_rooted_groups(surviving, 25001);
        assert_eq!(
            merged.len(),
            1,
            "groups with identical (flipped, salt, base.key()) must merge into 1 RootedGroup"
        );
        let grp = &merged[0];
        assert!(
            grp.trunk.as_ref().is_some_and(|t| Arc::ptr_eq(t, &fake_trunk)),
            "merged RootedGroup must preserve shared trunk"
        );
        assert_eq!(grp.keys.len(), 3);
        let found_a = grp
            .keys
            .iter()
            .find(|k| k.0 == key_a)
            .expect("key_a present after merge");
        let found_b = grp
            .keys
            .iter()
            .find(|k| k.0 == key_b)
            .expect("key_b present after merge");
        let found_root = grp
            .keys
            .iter()
            .find(|k| k.0 == Key::default())
            .expect("root key present after merge");
        assert_eq!(
            found_a.4.as_deref(),
            Some(&wit_a),
            "key_a must preserve its own witness after merge"
        );
        assert_eq!(
            found_b.4.as_deref(),
            Some(&wit_b),
            "key_b must preserve its own witness after merge (never clobbered by key_a's witness)"
        );
        assert!(
            found_root.4.is_none(),
            "key with None witness stays None until sibling fallback"
        );
        assert!(
            grp.witness.is_some(),
            "merged group must keep a sibling fallback witness"
        );

        // Verify per-key witnesses survive `RootedPool` -> `start_rooted_from_group` ->
        // `donate_rooted_tail` (tail work-stealing) -> `next_rooted`, hitting the witness
        // fast-path (`lat.nodes.len() == 2`) for BOTH `key_a` and `key_b`!
        let c = GenCounters::default();
        let pool = RootedPool::new(merged, 3);
        let mut wk1 = make_worker(&cfg, 3, true, 0, &t1_dir, &t2_dir, &c);
        wk1.rooted_pool = Some(&pool);
        let mut wk2 = make_worker(&cfg, 3, true, 1, &t1_dir, &t2_dir, &c);
        wk2.rooted_pool = Some(&pool);

        // Shallowest key (`Key::default()`, 0 bits) pops first on wk1.
        let t_root = wk1.next_rooted().unwrap().expect("root task");
        let mut tasks = vec![t_root];
        // Donate remaining 2 keys (`key_a`, `key_b`) back into `pool` with shared `trunk`.
        wk1.donate_rooted_tail(&mut tasks);
        assert_eq!(pool.q_len(), 2);

        let mut reached_keys = Vec::new();
        for _ in 0..2 {
            match wk2.next_rooted().unwrap().expect("stolen task") {
                Task::Rooted { lat, r, .. } => {
                    let reached_key = lat.nodes[r.at as usize].key;
                    assert_eq!(
                        lat.nodes.len(),
                        2,
                        "donated key {reached_key:?} must hit its own witness fast-path (nodes.len() == 2, got {})",
                        lat.nodes.len()
                    );
                    assert!(
                        lat.trunk.as_ref().is_some_and(|t| Arc::ptr_eq(t, &fake_trunk)),
                        "donated task must preserve shared trunk"
                    );
                    reached_keys.push(reached_key);
                }
                _ => panic!("expected Task::Rooted"),
            }
        }
        assert!(reached_keys.contains(&key_a));
        assert!(reached_keys.contains(&key_b));
        // Negative control: using `wit_a` (the old clobbered group witness) for `key_b` must
        // miss the witness fast-path (`nodes.len() > 2`, falling back to `reach_walk`).
        let mut lat_wrong = Lattice::new(start).unwrap();
        let _ = lat_wrong
            .reach_with_witness(&key_b, Some(&wit_a))
            .unwrap()
            .expect("fallback reach_walk still succeeds");
        assert!(
            lat_wrong.nodes.len() > 2,
            "clobbered wit_a on key_b must miss witness fast-path (got nodes.len() == {})",
            lat_wrong.nodes.len()
        );
        assert_eq!(c.rooted_unreached.load(Relaxed), 0);
    }

    #[test]
    fn w26_merge_rooted_groups_separates_distinct_stage_or_idx() {
        let mut pos = MinionsState::with_bid(3);
        pos.cells = [0; NUM_CELLS];
        pos.pstate = [0; NUM_CELLS];
        pos.water = 0;
        pos.side = 0;
        pos.phase = PHASE_ATTACK;
        pos.turn = 4;
        pos.money = [0, 0];
        pos.cells[idx(2, 2) as usize] = encode_cell(0, Unit::NECROMANCER);
        pos.cells[idx(3, 4) as usize] = encode_cell(0, Unit::SKELETON);
        pos.cells[idx(7, 7) as usize] = encode_cell(1, Unit::NECROMANCER);
        pos.prime_nw_hist();
        let s0 = StepState::begin(&pos, 26001);
        let mut s_stage = s0.clone();
        s_stage.stage = Stage::Moves;
        let mut s_idx = s0.clone();
        s_idx.idx = s0.idx.saturating_add(1);

        let surviving = vec![
            RootedGroup {
                start: s0.clone(),
                keys: vec![(Key::default(), None, None, None, None)],
                stages: vec![s0.stage],
                trunk: None,
                witness: None,
            },
            RootedGroup {
                start: s_stage,
                keys: vec![(Key::default(), None, None, None, None)],
                stages: vec![Stage::Moves],
                trunk: None,
                witness: None,
            },
            RootedGroup {
                start: s_idx,
                keys: vec![(Key::default(), None, None, None, None)],
                stages: vec![s0.stage],
                trunk: None,
                witness: None,
            },
            RootedGroup {
                start: s0.clone(),
                keys: vec![(Key::default(), None, None, None, None)],
                stages: vec![s0.stage],
                trunk: None,
                witness: None,
            },
        ];

        let merged = merge_rooted_groups(surviving, 26001);
        assert_eq!(
            merged.len(),
            3,
            "RootedGroups with distinct start.stage or start.idx must never merge"
        );
        let mut counts: Vec<usize> = merged.iter().map(|g| g.keys.len()).collect();
        counts.sort_unstable();
        assert_eq!(counts, vec![1, 1, 2]);
    }
}

#[cfg(test)]
mod spells_wave1_tests {
    use std::collections::HashSet;
    use std::env::temp_dir;
    use std::fs::{create_dir_all, read as fs_read, remove_dir_all};
    use std::process::id as process_id;
    use std::sync::Arc;

    use playground_core::Game;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::tests::base_cfg;
    use super::{
        encode_mla2_record_v2, encode_mlae_record_v2, encode_msta_record_v2, generate, make_worker,
        parse_necro_mix, sample_necro_mix_for_wave, sample_necros_used_subset_for_wave,
        sample_necros_used_subset_spells, select_stage_balanced_6, stage_code, ChunkWriter,
        GenCounters, Task, Worker, ARB_BIN_VERSION_V2, MLA2_MAGIC, MLA2_REC_BYTES_V2, MLAE_MAGIC,
        MLAE_REC_BYTES_V2, MSTA_MAGIC, MSTA_REC_BYTES_V2,
    };
    use crate::game::{encode_cell, Minions, MinionsMove, MinionsState, PHASE_ATTACK};
    use crate::lattice::tests::HashLatticeEval;
    use crate::lattice::{Key, PcbNodeKey, SpellNodeKey};
    use crate::lview::{arb_node_inputs_with_base, arb_turn_inputs, precompute_arb_base};
    use crate::map::{idx, NUM_CELLS};
    use crate::spells::{
        multiset_total, SpellId, SpellState, FULL_46_SPELL_MASK, NUM_SPELLS, WAVE1_SPELL_MASK,
        WAVE2_SPELL_MASK, WAVE3_SPELL_MASK,
    };
    use crate::steps::{
        Stage, StepState, PCB_DONE_CHOICE, PCB_NECRO_BASE_CHOICE, SETTLE_ALT_CARD_CHOICE,
        SETTLE_SKIP_OR_RANDOM_CHOICE,
    };
    use crate::stepsp::encode_record as stepsp_encode_record;
    use crate::turn::NO_MOVE;
    use crate::units::{
        RosterKind, TerrainKind, Unit, ALL_ADV_NECROS_MASK, ALL_ADV_NECROS_WAVE1_MASK,
        ALL_ADV_NECROS_WAVE3_MASK, NECRO_BASIC, NECRO_CATALOG_WAVE1, NECRO_CATALOG_WAVE3,
        NECRO_MANA, NECRO_TERRAIN, NUM_BUYABLE,
    };

    #[test]
    fn v2_record_sizes_headers_and_w4_ground_truth_isolation() {
        let dir = temp_dir().join(format!("minions_spells_w1_latgen_{}", process_id()));
        let _ = remove_dir_all(&dir);
        create_dir_all(&dir).unwrap();
        let base = MinionsState::with_bid(2).with_spells_wave1(42);
        let root = StepState::begin(&base, 7);
        let ti = arb_turn_inputs(&base);
        let bp = precompute_arb_base(&base);
        let ni = arb_node_inputs_with_base(&root, &bp);

        // 1. MSTA v2, MLA2 v2, MLAE v2 exact record sizes & header version == 2.
        let mut msta = Vec::new();
        encode_msta_record_v2(0, 0, 0, 12, 1, 0, 0.25, 0.5, &ti, &mut msta);
        assert_eq!(msta.len(), MSTA_REC_BYTES_V2);
        let mut mla2 = Vec::new();
        encode_mla2_record_v2(0, 0, 0, 0, 4, 1, 10.0, 0.3, &ti, &ni, &mut mla2);
        assert_eq!(mla2.len(), MLA2_REC_BYTES_V2);
        let mut mlae = Vec::new();
        encode_mlae_record_v2(
            0,
            0,
            0,
            [0.1, 0.2, 0.3, 0.4],
            &ti.rscal,
            &ti.rboard,
            &ti.rterr,
            &ti.rreinf,
            &ti.rspell,
            &ti.rdur,
            &mut mlae,
        );
        assert_eq!(mlae.len(), MLAE_REC_BYTES_V2);

        let t1_dir = dir.join("t1");
        let t2_dir = dir.join("t2");
        let t1e_dir = dir.join("t1e");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        create_dir_all(&t1e_dir).unwrap();

        ChunkWriter::write(
            &t1_dir.join("chunk_000000.bin"),
            MSTA_MAGIC,
            ARB_BIN_VERSION_V2,
            1,
            MSTA_REC_BYTES_V2,
            &msta,
        )
        .unwrap();
        ChunkWriter::write(
            &t2_dir.join("chunk_000000.bin"),
            MLA2_MAGIC,
            ARB_BIN_VERSION_V2,
            1,
            MLA2_REC_BYTES_V2,
            &mla2,
        )
        .unwrap();
        ChunkWriter::write(
            &t1e_dir.join("chunk_000000.bin"),
            MLAE_MAGIC,
            ARB_BIN_VERSION_V2,
            1,
            MLAE_REC_BYTES_V2,
            &mlae,
        )
        .unwrap();

        let b1 = fs_read(t1_dir.join("chunk_000000.bin")).unwrap();
        assert_eq!(&b1[0..4], MSTA_MAGIC);
        assert_eq!(u32::from_le_bytes(b1[4..8].try_into().unwrap()), 2);
        assert_eq!(b1.len(), 16 + MSTA_REC_BYTES_V2);
        let b2 = fs_read(t2_dir.join("chunk_000000.bin")).unwrap();
        assert_eq!(&b2[0..4], MLA2_MAGIC);
        assert_eq!(u32::from_le_bytes(b2[4..8].try_into().unwrap()), 2);
        assert_eq!(b2.len(), 16 + MLA2_REC_BYTES_V2);
        let be = fs_read(t1e_dir.join("chunk_000000.bin")).unwrap();
        assert_eq!(&be[0..4], MLAE_MAGIC);
        assert_eq!(u32::from_le_bytes(be[4..8].try_into().unwrap()), 2);
        assert_eq!(be.len(), 16 + MLAE_REC_BYTES_V2);

        // 2. W4: Worker::search keeps ground-truth real_state isolated from determinized root.
        let mut cfg = base_cfg(dir.clone());
        cfg.arb_roster = true;
        cfg.spells_wave = 1;
        cfg.keep_tree = true;
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, true, 0, &t1_dir, &t2_dir, &c);
        let mut real = MinionsState::with_bid(2).with_spells_wave1(999);
        {
            let sp = real.spells.as_deref_mut().unwrap();
            let cold = sp.cold_mut();
            cold.hands[1] = [0; NUM_SPELLS];
            cold.hands[1][SpellId::FreezeRay as usize] = 4;
        }
        let task = wk.search(StepState::begin(&real, 11), None);
        match task {
            Task::Search { t1, real_state, .. } => {
                let rs = real_state
                    .expect("spells_enabled Task::Search must retain ground-truth real_state");
                assert_eq!(
                    rs.spells.as_deref().unwrap().cold.hands[1][SpellId::FreezeRay as usize],
                    4
                );
                // Determinized root preserves mover's own hand and opp_hand_size, without leaking exact opp cards.
                let det_sp = t1.nodes[0].state.base.state.spells.as_deref().unwrap();
                assert_eq!(
                    det_sp.cold.hands[0],
                    real.spells.as_deref().unwrap().cold.hands[0]
                );
                assert_eq!(
                    det_sp.cold.hands[1].iter().map(|&x| usize::from(x)).sum::<usize>(),
                    4
                );
            }
            _ => panic!("expected Task::Search"),
        }
        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn wave2_stage_codes_balanced_5_and_realize_onto_real_pcb() {
        // 1. M1 stage codes: PostCombatBoard => 6, CombatSpells => 7 in both latgen and stepsp.
        assert_eq!(stage_code(Stage::PostCombatBoard), 6);
        assert_eq!(stage_code(Stage::CombatSpells), 7);
        let dummy_st = StepState::begin(&MinionsState::with_bid(2), 1);
        let mut dummy_view = dummy_st.view();
        dummy_view.stage = Stage::PostCombatBoard;
        let mut sp_buf = Vec::new();
        stepsp_encode_record(&dummy_view, 0.5, 0.5, 1, &mut sp_buf);
        assert_eq!(sp_buf[1], 6);
        dummy_view.stage = Stage::CombatSpells;
        sp_buf.clear();
        stepsp_encode_record(&dummy_view, 0.5, 0.5, 1, &mut sp_buf);
        assert_eq!(sp_buf[1], 7);

        // 2. select_stage_balanced_6 routes PostCombatBoard into bucket 2 (Spawns) cleanly.
        let dummy_key = Key::default();
        let dummy_pk = Some(PcbNodeKey {
            mask: 0,
            necro_move: NO_MOVE,
            pcb_done: 0,
            offer_alive: 0,
            spawns: [0; NUM_CELLS],
        });
        let dummy_sk: Option<SpellNodeKey> = None;
        let items = vec![
            ((dummy_key, dummy_pk.clone(), dummy_sk.clone()), Stage::Fates),
            ((dummy_key, dummy_pk.clone(), dummy_sk.clone()), Stage::Moves),
            (
                (dummy_key, dummy_pk.clone(), dummy_sk.clone()),
                Stage::PostCombatBoard,
            ),
            (
                (dummy_key, dummy_pk.clone(), dummy_sk.clone()),
                Stage::EndDurations,
            ),
            (
                (dummy_key, dummy_pk.clone(), dummy_sk.clone()),
                Stage::CardSettlement,
            ),
        ];
        let (picked, by_stage, picked_by_stage) = select_stage_balanced_6(items, 5);
        assert_eq!(picked.len(), 5);
        assert_eq!(by_stage[2], 1);
        assert_eq!(picked_by_stage[2], 1);
        assert!(picked.iter().all(|x| x.1.is_some()));

        // 3. realize_onto_real works end-to-end on Wave 2 pcb_mode == 1 turns (both side 0 and side 1).
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.money = [2, 2];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(1, 0) as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[idx(4, 4) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut sp = SpellState::empty_hands(WAVE2_SPELL_MASK, false, 909);
        sp.mana = 1;
        sp.cold_mut().hands[0][SpellId::RaiseZombie as usize] = 1;
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));

        let mut st = StepState::begin(&s, 33);
        while st.stage == Stage::Fates {
            let c = st.undecided()[0];
            let w = *st.witness();
            st = st.lattice_child_at(Some(c), 0, w);
        }
        assert_eq!(st.stage, Stage::PostCombatBoard);
        let st_sp = st
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::SKELETON.0, idx(1, 0))
            .spell_child(Unit::ZOMBIE.0, idx(0, 1));
        let st_s0 = st_sp.spell_child(PCB_DONE_CHOICE, 0);
        assert_eq!(st_s0.stage, Stage::CardSettlement);
        let sink_buy = st_s0.spell_child(SETTLE_SKIP_OR_RANDOM_CHOICE, 0);
        let sink_raise = st_s0.spell_child(SETTLE_ALT_CARD_CHOICE, SpellId::RaiseZombie as u8);
        assert_ne!(sink_buy.done().spells.pcb_cards, sink_raise.done().spells.pcb_cards);
        for sink in [&sink_buy, &sink_raise] {
            let next = Worker::realize_onto_real(&s, sink.done(), None);
            assert_eq!(next.canonical().cells, sink.base.cells);
            assert_eq!(next.canonical().money, sink.base.money);
            assert_eq!(next.side, 1);
            // Also verify side-1 rotated board replays cleanly via realize_onto_real!
            let s1 = s.rotated();
            let next1 = Worker::realize_onto_real(&s1, sink.done(), None);
            assert_eq!(next1.cells, sink.base.cells);
            assert_eq!(next1.side, 0);
            assert!(Minions::is_legal(&s1, &MinionsMove::EndPhase) || next1.side == 0);
        }
    }

    #[test]
    fn wave6_latgen_starts_necros_rosters_and_pick_necro_wiring() {
        let dir = temp_dir().join(format!("minions_spells_w6_latgen_{}", process_id()));
        let _ = remove_dir_all(&dir);
        create_dir_all(&dir).unwrap();
        let t1_dir = dir.join("t1");
        let t2_dir = dir.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();

        // 1. generate() rejects invalid spells_wave > 6 cleanly.
        let mut bad_cfg = base_cfg(dir.clone());
        bad_cfg.spells_wave = 7;
        assert!(generate(&bad_cfg, Arc::new(HashLatticeEval)).is_err());

        // 2. sample_necros_used_subset_for_wave enforces exact wave bit widths and proper-subset invariants.
        let mut rng = ChaCha8Rng::seed_from_u64(0x6600_1234);
        let mut saw_w1_bit6 = false;
        let mut saw_w3_bit6 = false;
        let mut saw_w3_bit7 = false;
        for _ in 0..512 {
            let m0 = sample_necros_used_subset_for_wave(&mut rng, 0);
            assert_eq!(m0 & !ALL_ADV_NECROS_MASK, 0);
            assert_ne!(m0, ALL_ADV_NECROS_MASK);

            let m1 = sample_necros_used_subset_spells(&mut rng);
            assert_eq!(m1 & !ALL_ADV_NECROS_WAVE1_MASK, 0);
            assert_ne!(m1, ALL_ADV_NECROS_WAVE1_MASK);
            saw_w1_bit6 |= (m1 & (1 << 6)) != 0;

            let m6 = sample_necros_used_subset_for_wave(&mut rng, 6);
            assert_eq!(m6 & !ALL_ADV_NECROS_WAVE3_MASK, 0);
            assert_ne!(m6, ALL_ADV_NECROS_WAVE3_MASK);
            saw_w3_bit6 |= (m6 & (1 << 6)) != 0;
            saw_w3_bit7 |= (m6 & (1 << 7)) != 0;
        }
        assert!(saw_w1_bit6, "Wave 1/2 necros_used subset must include bit 6 (mana)");
        assert!(saw_w3_bit6 && saw_w3_bit7, "Wave 3..6 necros_used subset must include bits 6 (mana) and 7 (terrain)");

        // 3. sample_necro_mix_for_wave covers Wave-1 (8 necros +mana) and Wave-3+ (9 necros +mana +terrain).
        let asym_mix = parse_necro_mix("sym_any:0.5,asym_any:0.5").unwrap();
        let mut seen_w1 = HashSet::new();
        let mut seen_w6 = HashSet::new();
        for _ in 0..1000 {
            for n in sample_necro_mix_for_wave(&mut rng, &asym_mix, 1) {
                seen_w1.insert(n.name());
            }
            for n in sample_necro_mix_for_wave(&mut rng, &asym_mix, 6) {
                seen_w6.insert(n.name());
            }
        }
        assert_eq!(seen_w1.len(), NECRO_CATALOG_WAVE1.len());
        assert!(seen_w1.contains(NECRO_MANA.name()));
        assert!(!seen_w1.contains(NECRO_TERRAIN.name()));
        assert_eq!(seen_w6.len(), NECRO_CATALOG_WAVE3.len());
        assert!(seen_w6.contains(NECRO_MANA.name()));
        assert!(seen_w6.contains(NECRO_TERRAIN.name()));

        let spec_mix = parse_necro_mix("sym_specialist:1").unwrap();
        let mut seen_spec_w6 = HashSet::new();
        for _ in 0..500 {
            let [n0, n1] = sample_necro_mix_for_wave(&mut rng, &spec_mix, 6);
            assert_eq!(n0, n1);
            seen_spec_w6.insert(n0.name());
        }
        assert!(seen_spec_w6.contains(NECRO_MANA.name()));
        assert!(seen_spec_w6.contains(NECRO_TERRAIN.name()));

        // 4. Worker::start_state and Worker::sample_necro_pick_start under spells_wave = 6:
        //    - Full-46 deck (active_mask == FULL_46_SPELL_MASK, 132 cards)
        //    - Non-Wave-1 cards drawn across starts
        //    - Wave-3+ Classic Ghost upgraded with ward + Flood terrain_spawn
        //    - PickNecro start preserves bits 6 & 7 in necros_used (builder-order fix!)
        let mut cfg = base_cfg(dir.clone());
        cfg.arb_roster = true;
        cfg.adv_necro_sel = true;
        cfg.spells_wave = 6;
        cfg.roster_mix = vec![(RosterKind::Classic, 1.0)];
        cfg.necro_mix = parse_necro_mix("asym_any:1").unwrap();
        cfg.necro_used_sample_prob = 1.0;
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 3, true, 0, &t1_dir, &t2_dir, &c);

        let mut saw_non_wave1 = false;
        let mut saw_pick_bit6 = false;
        let mut saw_pick_bit7 = false;
        for i in 0..64u64 {
            let st = wk.start_state(2, 100 + i);
            let real = st.real_base();
            assert!(real.spells_enabled);
            assert_eq!(real.adv_necro_count(), 8);
            let sp = real.spells.as_deref().unwrap();
            assert_eq!(sp.cold.active_mask, FULL_46_SPELL_MASK);
            assert!(sp.cold.check_conservation());
            let total = multiset_total(&sp.cold.deck_counts)
                + multiset_total(&sp.cold.hands[0])
                + multiset_total(&sp.cold.hands[1])
                + u16::from(sp.cold.offered.is_some()) * 2;
            assert_eq!(total, 132);
            // Classic Ghost slot must have Wave-3+ ward + Flood terrain_spawn.
            let has_flood_ward = real
                .roster
                .stats
                .iter()
                .any(|d| d.is_ward() && d.can_spawn_terrain(TerrainKind::Flood));
            assert!(has_flood_ward, "Wave-6 Classic roster must include ward+Flood Ghost");
            for (idx_sp, &cnt) in sp.cold.hands[0].iter().enumerate() {
                if cnt > 0 && ((1u64 << idx_sp) & WAVE1_SPELL_MASK) == 0 {
                    saw_non_wave1 = true;
                }
            }
            if let Some((oa, ob)) = sp.cold.offered {
                if ((oa.bit() | ob.bit()) & !WAVE1_SPELL_MASK) != 0 {
                    saw_non_wave1 = true;
                }
            }

            let pn = wk.sample_necro_pick_start(200 + i);
            let pn_real = pn.real_base();
            assert!(pn_real.spells_enabled);
            assert_eq!(pn_real.adv_necro_count(), 8);
            assert_eq!(
                pn_real.spells.as_deref().unwrap().cold.active_mask,
                FULL_46_SPELL_MASK
            );
            assert_ne!(pn_real.necros_used[0], ALL_ADV_NECROS_WAVE3_MASK);
            assert_ne!(pn_real.necros_used[1], ALL_ADV_NECROS_WAVE3_MASK);
            saw_pick_bit6 |= ((pn_real.necros_used[0] | pn_real.necros_used[1]) & (1 << 6)) != 0;
            saw_pick_bit7 |= ((pn_real.necros_used[0] | pn_real.necros_used[1]) & (1 << 7)) != 0;
        }
        assert!(saw_non_wave1, "Wave-6 start_state must draw non-Wave-1 spells");
        assert!(
            saw_pick_bit6 && saw_pick_bit7,
            "Wave-6 sample_necro_pick_start must preserve mana(bit6) and terrain(bit7) in necros_used"
        );

        // Also check intermediate wave (wave 3) routes to WAVE3_SPELL_MASK (68 cards).
        cfg.spells_wave = 3;
        let mut wk3 = make_worker(&cfg, 3, true, 1, &t1_dir, &t2_dir, &c);
        let st3 = wk3.start_state(2, 999);
        assert_eq!(
            st3.real_base().spells.as_deref().unwrap().cold.active_mask,
            WAVE3_SPELL_MASK
        );

        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn select_stage_balanced_6_gives_combat_spells_dedicated_bucket() {
        let mut items: Vec<(usize, Stage)> = Vec::new();
        let mut next_id = 0usize;
        let mut push_n = |st: Stage, n: usize| {
            for _ in 0..n {
                items.push((next_id, st));
                next_id += 1;
            }
        };
        push_n(Stage::PickNecro, 2);
        push_n(Stage::Fates, 10);
        push_n(Stage::Moves, 50);
        push_n(Stage::PostCombatBoard, 10);
        push_n(Stage::EndDurations, 10);
        push_n(Stage::CardSettlement, 10);
        push_n(Stage::CombatSpells, 10);

        // want = 38 => 2 PickNecro retained first + 36 split evenly across 6 buckets = 6 each!
        let (sel, take, avail) = select_stage_balanced_6(items, 38);
        assert_eq!(sel.len(), 38);
        assert_eq!(avail, [10, 50, 10, 10, 10, 10]);
        assert_eq!(
            take,
            [6, 6, 6, 6, 6, 6],
            "CombatSpells must occupy its own 6th bucket undiluted by Moves"
        );
    }
}

#[cfg(test)]
mod wave28_latgen_tests {
    use std::env::temp_dir;
    use std::fs::{create_dir_all, remove_dir_all};
    use std::process::id as process_id;

    use std::sync::Arc;
    use super::tests::base_cfg;
    use super::{
        make_worker, merge_rooted_groups, rooted_key_depth, GenCounters, RootedGroup, RootedKey,
        Task,
    };
    use crate::bitboard::bit;
    use crate::game::{encode_cell, MinionsState, PHASE_ATTACK};
    use crate::lattice::{
        set_evict_level_test_override, CarriedPcbNogoods, CsNodeKey, Cursor, ExpandOut, Key, Kind,
        Need, PcbNodeKey, SpellNodeKey, ValueOut, NONE,
    };
    use crate::map::NUM_CELLS;
    use crate::spells::{
        DurCast, EnemyDisp, SpellId, SpellState, TerrainOp, MAX_CS_TERRAIN_OPS, MAX_DUR_CASTS,
        MAX_END_TERRAIN_OPS, MAX_ENEMY_DISPS, MAX_VOLUNTARY_DISCARDS, WAVE6_SPELL_MASK,
    };
    use crate::steps::{
        set_lazy_witness_test_override, Stage, StepState, CS_DONE_CHOICE, PCB_DONE_CHOICE,
        PCB_NECRO_BASE_CHOICE,
    };
    use crate::turn::{NO_MOVE, TARGET_STAY};
    use crate::units::Unit;

    struct EvictGuard {
        prev: Option<u8>,
    }

    impl Drop for EvictGuard {
        fn drop(&mut self) {
            set_evict_level_test_override(self.prev);
        }
    }

    #[test]
    fn w28_make_rooted_lattice_caps_evict_level_at_1() {
        let _guard = EvictGuard {
            prev: set_evict_level_test_override(Some(3)),
        };
        let dir = temp_dir().join(format!("minions_w28_evict1_{}", process_id()));
        let t1_dir = dir.join("t1");
        let t2_dir = dir.join("t2");
        let _ = create_dir_all(&t1_dir);
        let _ = create_dir_all(&t2_dir);

        let cfg = base_cfg(dir.clone());
        let c = GenCounters::default();
        let wk = make_worker(&cfg, 0, true, 0, &t1_dir, &t2_dir, &c);

        let base = MinionsState::with_bid(0);
        let start = StepState::begin(&base, 28_700);
        let mut lat = wk.make_rooted_lattice(start, None).unwrap();
        assert_eq!(
            lat.max_evict_level(),
            1,
            "make_rooted_lattice must cap evict_level at 1 even under global LATTICE_EVICT=3"
        );

        // Expand enough inner nodes (> 16) to trigger `evict_sweep` inside `advance` and verify
        // open expanded inner nodes with unmaterialized kids keep their state (`has_state() == true`).
        let mut curs: Vec<Cursor> = (0..4).map(|_| Cursor::at(0, 0.0)).collect();
        for step in 0..40usize {
            let ci = step % curs.len();
            match lat.advance(&mut curs[ci], 1.5).unwrap() {
                Need::Expand(n) => {
                    let nk = lat.nodes[n as usize].kids.len();
                    lat.feed_expand(
                        n,
                        &ExpandOut {
                            logits: vec![0.0; nk],
                            values: vec![0.4; nk],
                            value: 0.4,
                            energy: 0.0,
                            trunk: None,
                        },
                    );
                }
                Need::Value(n) => {
                    lat.feed_value(
                        n,
                        &ValueOut {
                            v: 0.4,
                            trunk: None,
                        },
                    );
                }
                Need::Done { .. } | Need::Dead => curs[ci] = Cursor::at(0, 0.0),
                Need::Wait | Need::Prepare(_) | Need::Child(_, _) => {}
            }
        }
        let open_expanded: Vec<u32> = (1..lat.nodes.len() as u32)
            .filter(|&id| {
                let nd = &lat.nodes[id as usize];
                nd.expanded
                    && nd.prepared
                    && nd.kids.iter().any(|k| !k.dead && k.node == NONE)
            })
            .collect();
        assert!(
            !open_expanded.is_empty(),
            "expected open expanded inner nodes in rooted lattice"
        );
        for id in open_expanded {
            assert!(
                lat.nodes[id as usize].has_state(),
                "evict_level=1 cap must NOT eagerly evict open active inner node {id} under LATTICE_EVICT=3"
            );
        }
        for cur in &mut curs {
            lat.abandon(cur);
        }
        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn w28_merge_rooted_groups_tie_breaks_joint_depth_shallowest_first() {
        let base = MinionsState::with_bid(0);
        let start = StepState::begin(&base, 28_800);
        let same_key = Key::default().with(0, 1).with(1, 2);

        let cs_shallow = CsNodeKey {
            cs_terrain_ops: [TerrainOp::EMPTY; MAX_CS_TERRAIN_OPS],
            n_cs_terrain: 0,
            disps: [EnemyDisp::EMPTY; MAX_ENEMY_DISPS],
            n_disps: 0,
            cs_done: 0,
            offer_alive: 0,
        };
        let cs_deep = CsNodeKey {
            cs_terrain_ops: [TerrainOp::EMPTY; MAX_CS_TERRAIN_OPS],
            n_cs_terrain: 1,
            disps: [EnemyDisp::EMPTY; MAX_ENEMY_DISPS],
            n_disps: 1,
            cs_done: 0,
            offer_alive: 0,
        };
        let cs_done = CsNodeKey::EMPTY_DONE;

        let pcb_shallow = PcbNodeKey {
            mask: 0,
            necro_move: NO_MOVE,
            pcb_done: 0,
            offer_alive: 0,
            spawns: [0; NUM_CELLS],
        };
        let pcb_deep = PcbNodeKey {
            mask: bit(3) | bit(7),
            necro_move: 2,
            pcb_done: 0,
            offer_alive: 0,
            spawns: [0; NUM_CELLS],
        };
        let pcb_done = PcbNodeKey {
            mask: bit(3) | bit(7),
            necro_move: 2,
            pcb_done: 1,
            offer_alive: 0,
            spawns: [0; NUM_CELLS],
        };

        let spell_ed_shallow = SpellNodeKey {
            durs: [DurCast {
                spell: 0,
                target: 0,
            }; MAX_DUR_CASTS],
            n_durs: 0,
            end_terrain_ops: [TerrainOp::EMPTY; MAX_END_TERRAIN_OPS],
            n_end_terrain: 0,
            durs_done: 0,
            combat_alt: [0; 9],
            cat2a_alt: [0; 5],
            terr_alt: [0; 5],
            pcb_alt_committed: [0; 7],
            pcb_alt_done: 0,
            well_state: 0,
            discards: [0; MAX_VOLUNTARY_DISCARDS],
            n_discards: 0,
            debt_done: 0,
            settle_random: 0,
            offer_pick: 0,
            offer_alive: 0,
            is_sink: 0,
        };
        let mut spell_ed_deep = spell_ed_shallow;
        spell_ed_deep.n_durs = 2;
        let mut spell_settle_shallow = spell_ed_deep;
        spell_settle_shallow.durs_done = 1;
        let mut spell_settle_deep = spell_settle_shallow;
        spell_settle_deep.well_state = 2;
        spell_settle_deep.n_discards = 1;

        let ordered: Vec<RootedKey> = vec![
            (same_key, Some(cs_shallow), None, None, None),
            (same_key, Some(cs_deep), None, None, None),
            (same_key, Some(cs_done), Some(pcb_shallow), None, None),
            (same_key, Some(cs_done), Some(pcb_deep), None, None),
            (same_key, Some(cs_done), Some(pcb_done), Some(spell_ed_shallow), None),
            (same_key, Some(cs_done), Some(pcb_done), Some(spell_ed_deep), None),
            (same_key, Some(cs_done), Some(pcb_done), Some(spell_settle_shallow), None),
            (same_key, Some(cs_done), Some(pcb_done), Some(spell_settle_deep), None),
        ];

        // Feed keys in scrambled order into `merge_rooted_groups`.
        let scrambled: Vec<RootedKey> = vec![
            ordered[7].clone(),
            ordered[2].clone(),
            ordered[5].clone(),
            ordered[0].clone(),
            ordered[6].clone(),
            ordered[3].clone(),
            ordered[1].clone(),
            ordered[4].clone(),
        ];
        let grp = RootedGroup {
            start,
            keys: scrambled,
            stages: Vec::new(),
            trunk: None,
            witness: None,
        };
        let mut merged = merge_rooted_groups(vec![grp], 28_800);
        assert_eq!(merged.len(), 1);

        // `.pop()` must yield shallowest joint-stage key first!
        let mut popped = Vec::new();
        while let Some(k) = merged[0].keys.pop() {
            popped.push(k);
        }
        assert_eq!(popped.len(), ordered.len());
        for (i, (got, want)) in popped.iter().zip(&ordered).enumerate() {
            assert_eq!(
                rooted_key_depth(got),
                rooted_key_depth(want),
                "pop index {i}: expected shallowest-first joint depth ordering"
            );
            assert_eq!(got.1, want.1);
            assert_eq!(got.2, want.2);
            assert_eq!(got.3, want.3);
        }
    }

    #[test]
    fn w34_rooted_det_k_default_inherits_and_override_applies() {
        let dir = temp_dir().join(format!("minions_w34_rooted_det_k_{}", process_id()));
        let t1_dir = dir.join("t1");
        let t2_dir = dir.join("t2");
        let _ = create_dir_all(&t1_dir);
        let _ = create_dir_all(&t2_dir);

        let base = MinionsState::with_bid(2).with_spells_wave(6, 34_001);
        assert!(base.spells_enabled);
        let start = StepState::begin(&base, 34_001);

        // 1. Default `rooted_det_k == 0` inherits `spells_det_k == 4` identically.
        let mut cfg_inherit = base_cfg(dir.clone());
        cfg_inherit.spells_wave = 6;
        cfg_inherit.spells_det_k = 4;
        cfg_inherit.rooted_det_k = 0;
        assert_eq!(cfg_inherit.effective_rooted_det_k(), 4);
        let c = GenCounters::default();
        let wk_inherit = make_worker(&cfg_inherit, 0, true, 0, &t1_dir, &t2_dir, &c);
        assert_eq!(wk_inherit.t1_params().spells_det_k, 4);
        let lat_inherit = wk_inherit.make_rooted_lattice(start.clone(), None).unwrap();
        assert_eq!(
            lat_inherit.spell_worlds.len(),
            4,
            "rooted_det_k == 0 must inherit spells_det_k == 4"
        );
        let expected_seed = cfg_inherit.seed
            ^ start.salt
            ^ u64::from(start.base.turn).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ 0xA1A2_51E1_1D37_0001;
        let expected_worlds = start.base.state.sample_spell_worlds(4, expected_seed);
        assert_eq!(lat_inherit.spell_worlds, expected_worlds);

        // 2. Opt-in `rooted_det_k == 1` keeps self-play T1 at K=4 while rooted T2 uses 1 determinized world cleanly.
        let mut cfg_one = cfg_inherit.clone();
        cfg_one.rooted_det_k = 1;
        assert_eq!(cfg_one.effective_rooted_det_k(), 1);
        let wk_one = make_worker(&cfg_one, 0, true, 0, &t1_dir, &t2_dir, &c);
        assert_eq!(wk_one.t1_params().spells_det_k, 4);
        let mut lat_one = wk_one.make_rooted_lattice(start.clone(), None).unwrap();
        assert!(
            lat_one.spell_worlds.is_empty(),
            "rooted_det_k == 1 must run rooted T2 on a single determinized world (no multi-world vector)"
        );
        let mut cur = Cursor::at(0, 0.0);
        for _ in 0..16 {
            match lat_one.advance(&mut cur, 1.5).unwrap() {
                Need::Expand(n) => {
                    let nk = lat_one.nodes[n as usize].kids.len();
                    lat_one.feed_expand(
                        n,
                        &ExpandOut {
                            logits: vec![0.0; nk],
                            values: vec![0.5; nk],
                            value: 0.5,
                            energy: 0.0,
                            trunk: None,
                        },
                    );
                }
                Need::Value(n) => {
                    lat_one.feed_value(
                        n,
                        &ValueOut {
                            v: 0.5,
                            trunk: None,
                        },
                    );
                }
                Need::Done { .. } | Need::Dead => cur = Cursor::at(0, 0.0),
                Need::Wait | Need::Prepare(_) | Need::Child(_, _) => {}
            }
        }
        lat_one.abandon(&mut cur);

        // 3. Opt-in `rooted_det_k == 2` overrides rooted T2 to K=2 while keeping T1 at K=4.
        let mut cfg_two = cfg_inherit.clone();
        cfg_two.rooted_det_k = 2;
        assert_eq!(cfg_two.effective_rooted_det_k(), 2);
        let wk_two = make_worker(&cfg_two, 0, true, 0, &t1_dir, &t2_dir, &c);
        assert_eq!(wk_two.t1_params().spells_det_k, 4);
        let lat_two = wk_two.make_rooted_lattice(start, None).unwrap();
        assert_eq!(
            lat_two.spell_worlds.len(),
            2,
            "rooted_det_k == 2 must attach exactly 2 paired-CRN worlds"
        );

        // 4. Non-spell legacy boards never attach spell_worlds regardless of rooted_det_k.
        let legacy_base = MinionsState::with_bid(0);
        let legacy_start = StepState::begin(&legacy_base, 34_002);
        let lat_legacy = wk_two.make_rooted_lattice(legacy_start, None).unwrap();
        assert!(lat_legacy.spell_worlds.is_empty());

        let _ = remove_dir_all(&dir);
    }

    /// Wave-35 Track 3 turn-start group `CarriedPcbNogoods` parity test:
    /// Verifies `ctx_id`-keyed proven-`Infeasible` PCB nogoods carry across rooted searches sharing
    /// a turn-start group via `next_rooted_after` -> `start_rooted_from_group`, never carry
    /// `Capped` or `taken` entries, and preserve 100% identical legal options / reachability.
    #[test]
    fn w35_t3_rooted_group_pcb_nogood_carry_parity() {
        struct LazyGuard(Option<bool>);
        impl Drop for LazyGuard {
            fn drop(&mut self) {
                set_lazy_witness_test_override(self.0);
            }
        }
        let _lazy_guard = LazyGuard(set_lazy_witness_test_override(Some(true)));
        let dir = temp_dir().join("w35_t3_group_pcb_ng_carry_test");
        let _ = remove_dir_all(&dir);
        let t1_dir = dir.join("t1");
        let t2_dir = dir.join("t2");
        let mut s = MinionsState::with_map_and_bid(0, 0, 0);
        s.spells_enabled = true;
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.turn = 8;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.money = [4, 4];
        s.cells[45] = encode_cell(0, Unit::NECROMANCER);
        s.cells[46] = encode_cell(0, Unit::ZOMBIE);
        s.cells[55] = encode_cell(0, Unit::SKELETON);
        s.cells[77] = encode_cell(1, Unit::NECROMANCER);
        let mut sp = SpellState::empty_hands(WAVE6_SPELL_MASK, false, 35_500);
        sp.mana = 2;
        {
            let cold = sp.cold_mut();
            cold.hands[0][SpellId::Reposition.index()] = 1;
            cold.hands[0][SpellId::Retreat.index()] = 1;
            cold.hands[0][SpellId::RaiseZombie.index()] = 1;
        }
        s.spells = Some(Box::new(sp));
        s.prime_nw_hist();

        let start = StepState::begin(&s, 35_500);
        let mut cfg = base_cfg(dir.clone());
        cfg.workers = 1;
        cfg.rooted.n = 16;
        cfg.rooted.inflight = 2;
        cfg.rooted_det_k = 1;
        let c = GenCounters::default();
        let mut wk = make_worker(&cfg, 0, true, 0, &t1_dir, &t2_dir, &c);

        // Drive key 1 into `PostCombatBoard` and exercise lazy PCB probes so any proven-infeasible
        // PCB nogood learned on key 1 is exported on `next_rooted_after` and imported into key 2.
        let mut st_pcb = start.clone();
        while !st_pcb.invalid && matches!(st_pcb.stage, Stage::Fates | Stage::Moves) {
            let cell = st_pcb.undecided()[0];
            let (opts, wits) = st_pcb.lattice_options();
            let pick = if st_pcb.stage == Stage::Fates {
                opts.iter().position(|&x| x == TARGET_STAY).unwrap_or(0)
            } else {
                opts.iter()
                    .position(|&x| x == NO_MOVE)
                    .or_else(|| opts.iter().position(|&x| x == 0))
                    .unwrap_or(0)
            };
            st_pcb = st_pcb.lattice_child_at(Some(cell), opts[pick], wits[pick]);
        }
        if st_pcb.stage == Stage::CombatSpells {
            st_pcb = st_pcb.spell_child(CS_DONE_CHOICE, 0);
        }
        assert_eq!(st_pcb.stage, Stage::PostCombatBoard);
        let wit_arc = Arc::new(*st_pcb.witness());

        // Find the `Key` + `CsNodeKey` + `PcbNodeKey` of `st_pcb` on a reference lattice.
        let mut ref_lat = wk.make_rooted_lattice(start.clone(), None).unwrap();
        let mut cur_id = 0u32;
        while ref_lat.nodes[cur_id as usize].stage != Stage::PostCombatBoard {
            assert!(ref_lat.prepare_for_test(cur_id).unwrap());
            let ki = if ref_lat.nodes[cur_id as usize].stage == Stage::Fates {
                ref_lat.nodes[cur_id as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead && k.choice == TARGET_STAY)
                    .unwrap_or(0)
            } else if ref_lat.nodes[cur_id as usize].stage == Stage::Moves {
                ref_lat.nodes[cur_id as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead && k.choice == NO_MOVE)
                    .or_else(|| {
                        ref_lat.nodes[cur_id as usize]
                            .kids
                            .iter()
                            .position(|k| !k.dead && k.choice == 0)
                    })
                    .unwrap_or(0)
            } else {
                ref_lat.nodes[cur_id as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead && k.choice == CS_DONE_CHOICE)
                    .unwrap_or(0)
            };
            cur_id = ref_lat.child(cur_id, ki).unwrap();
        }
        assert!(ref_lat.prepare_for_test(cur_id).unwrap());
        let pcb_key = ref_lat.nodes[cur_id as usize].key;
        let cs_key = ref_lat.node_cs_key(cur_id);
        let pk_root = ref_lat.node_pcb_key(cur_id);

        // Probe depth-1 spawn kids and their depth-2 kids on `ref_lat` to discover proven-infeasible
        // PCB nogoods (e.g. two spawns on opposite sides of Necro's radius-2 reach).
        let nk_root = ref_lat.nodes[cur_id as usize].kids.len();
        let mut live_d1 = Vec::new();
        for ki in 0..nk_root {
            let kid = ref_lat.nodes[cur_id as usize].kids[ki];
            if !kid.dead {
                let cid = ref_lat.child(cur_id, ki).unwrap();
                if ref_lat.nodes[cid as usize].kind != Kind::Dead
                    && ref_lat.nodes[cid as usize].stage == Stage::PostCombatBoard
                    && kid.choice != PCB_DONE_CHOICE
                    && kid.choice < PCB_NECRO_BASE_CHOICE
                {
                    live_d1.push(cid);
                }
            }
        }
        for &cid in live_d1.iter().take(12) {
            if ref_lat.prepare_for_test(cid).unwrap() {
                let nk2 = ref_lat.nodes[cid as usize].kids.len();
                for ki2 in 0..nk2 {
                    if !ref_lat.nodes[cid as usize].kids[ki2].dead {
                        let _ = ref_lat.child(cid, ki2);
                    }
                }
            }
        }
        let mut carried_check = CarriedPcbNogoods::default();
        ref_lat.export_carried_pcb_nogoods(&mut carried_check);
        assert!(
            !carried_check.is_empty(),
            "expected >= 1 proven-infeasible PCB nogood discovered across depth-2 probes"
        );

        // Pass two keys of the same turn-start group through `next_rooted_after`.
        let mut group_keys = vec![
            (pcb_key, cs_key, pk_root, None, Some(Arc::clone(&wit_arc))),
            (pcb_key, cs_key, pk_root, None, Some(Arc::clone(&wit_arc))),
        ];
        let next_task = wk
            .next_rooted_after(&mut ref_lat, &mut group_keys, Some(Arc::clone(&wit_arc)))
            .unwrap()
            .expect("expected next Task::Rooted");
        let Task::Rooted {
            mut lat,
            r,
            group_keys: mut rem_keys,
            ..
        } = next_task
        else {
            panic!("expected Task::Rooted");
        };
        assert!(lat.prepare_for_test(r.at).unwrap());
        let mut imported_check = CarriedPcbNogoods::default();
        lat.export_carried_pcb_nogoods(&mut imported_check);
        assert!(
            imported_check.len() >= carried_check.len(),
            "key-2 lattice must import carried proven-infeasible PCB nogoods ({} < {})",
            imported_check.len(),
            carried_check.len()
        );
        let carried_opts: Vec<(u8, u8)> = lat.nodes[r.at as usize]
            .kids
            .iter()
            .filter(|k| !k.dead)
            .map(|k| (k.choice, k.cell))
            .collect();

        // Compare against a completely fresh lattice with ZERO carried nogoods: every live kid
        // that is actually feasible must still be present in `carried_opts` (0 false prunes!).
        let mut fresh = wk.make_rooted_lattice(start.clone(), None).unwrap();
        let fresh_at = fresh
            .reach_with_witness_full(
                &pcb_key,
                cs_key.as_ref(),
                pk_root.as_ref(),
                None,
                Some(wit_arc.as_ref()),
            )
            .unwrap()
            .expect("fresh reach");
        assert!(fresh.prepare_for_test(fresh_at).unwrap());
        let nk_fresh = fresh.nodes[fresh_at as usize].kids.len();
        for ki in 0..nk_fresh {
            let kid = fresh.nodes[fresh_at as usize].kids[ki];
            if kid.dead {
                continue;
            }
            let cid = fresh.child(fresh_at, ki).unwrap();
            if fresh.nodes[cid as usize].kind != Kind::Dead {
                assert!(
                    carried_opts.contains(&(kid.choice, kid.cell)),
                    "CarriedPcbNogoods false-pruned live feasible kid ({}, {})!",
                    kid.choice,
                    kid.cell
                );
            }
        }
        // When `rem_keys` becomes empty, `next_rooted_after` must evict the group entry cleanly.
        rem_keys.clear();
        let _ = wk.next_rooted_after(&mut lat, &mut rem_keys, None).unwrap();
        assert!(
            wk.rooted_group_pcb_ng.is_empty(),
            "worker must evict carried nogood entry once turn-start group finishes"
        );
        eprintln!(
            "[w35_t3_group_pcb_ng] carried_len={} carried_opts={} fresh_kids={nk_fresh}",
            carried_check.len(),
            carried_opts.len()
        );
        let _ = remove_dir_all(&dir);
    }
}


#[cfg(test)]
mod w46_operational_tests {
    use std::collections::HashSet;
    use std::env::temp_dir;
    use std::fs::{create_dir_all, remove_dir_all};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::path::PathBuf;
    use std::process::id as process_id;
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::Mutex;
    use std::thread::scope as thread_scope;
    use std::time::{Duration, Instant};

    use anyhow::Result;

    use crate::game::{encode_cell, MinionsState, PHASE_ATTACK};
    use crate::lattice::{ExpandOut, ExpandReq, Lattice, LatticeEval, Rooted, ValueOut, NONE};
    use crate::map::{idx, NUM_CELLS};
    use crate::spells::{SpellId, SpellState, FULL_46_SPELL_MASK};
    use crate::steps::{Stage, StepState};
    use crate::tier1::{T1Params, Tier1};
    use crate::units::{Unit, NECRO_BASIC, NUM_BUYABLE};

    use super::tests::base_cfg;
    use super::{
        format_panic_payload, join_worker, make_worker, DecidedState, GenCounters, Next,
        RootedGroup, Task,
    };

    fn w46_tmp_dir(tag: &str) -> PathBuf {
        let dir = temp_dir().join(format!("minions_w46_{tag}_{}", process_id()));
        let _ = remove_dir_all(&dir);
        create_dir_all(dir.join("t1")).unwrap();
        create_dir_all(dir.join("t2")).unwrap();
        dir
    }

    struct UniformEval;

    impl LatticeEval for UniformEval {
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
            Ok((ex, vals))
        }
    }

    #[test]
    fn w46_rooted_stall_timer_and_panic_payload() {
        let dir = w46_tmp_dir("stall");
        let mut cfg = base_cfg(dir.clone());
        cfg.rooted_search_max_secs = 20.0; // 4x stall cap = 80s, CPU cap = 20s
        let c = GenCounters::default();
        let mut wk = make_worker(
            &cfg,
            3,
            false,
            0,
            &cfg.out.join("t1"),
            &cfg.out.join("t2"),
            &c,
        );

        let st = StepState::begin(&MinionsState::with_bid(3), 0x4607_0002);

        // 1. Healthy advancing task: wall clock started 100s ago (> 80s!), active_ns = 2s (< 20s),
        //    and last_progress_at = 1s ago (< 80s) -> MUST SURVIVE and return Next::Wait!
        let now = Instant::now();
        let lat_ok = Lattice::new(st.clone()).unwrap();
        let mut task_ok = Task::Rooted {
            lat: lat_ok,
            r: Rooted::new(0),
            tw: None,
            group_keys: Vec::new(),
            group_witness: None,
            started_at: now - Duration::from_secs(100),
            last_progress_at: now - Duration::from_secs(1),
            last_progress: (0, 0),
            active_ns: 2_000_000_000,
        };
        let next_ok = wk.advance(&mut task_ok).unwrap();
        assert!(
            matches!(next_ok, Next::Wait(ref reqs) if !reqs.is_empty()),
            "healthy task > 80s wall clock with recent progress must survive (not time out!)"
        );
        assert_eq!(c.rooted_timed_out.load(Relaxed), 0);

        // 2. Same advancing task with progress update: even if last_progress_at was 90s ago,
        //    when `r.expansions` advances before `advance`, `last_progress_at` resets and survives!
        let mut r_prog = Rooted::new(0);
        r_prog.expansions = 1;
        let lat_prog = Lattice::new(st.clone()).unwrap();
        let mut task_prog = Task::Rooted {
            lat: lat_prog,
            r: r_prog,
            tw: None,
            group_keys: Vec::new(),
            group_witness: None,
            started_at: now - Duration::from_secs(120),
            last_progress_at: now - Duration::from_secs(90),
            last_progress: (0, 0),
            active_ns: 2_000_000_000,
        };
        let next_prog = wk.advance(&mut task_prog).unwrap();
        assert!(
            matches!(next_prog, Next::Wait(ref reqs) if !reqs.is_empty()),
            "task whose expansions advanced must refresh last_progress_at and survive"
        );
        if let Task::Rooted {
            last_progress,
            last_progress_at,
            ..
        } = task_prog
        {
            assert!(
                last_progress.1 >= 2,
                "advance_rooted should advance expansions and update last_progress (got {last_progress:?})"
            );
            assert!(last_progress_at.elapsed() < Duration::from_secs(5));
        }

        // 3. Advancing task whose active_ns >= 20s STILL trips CPU budget!
        let lat_cpu = Lattice::new(st.clone()).unwrap();
        let mut task_cpu = Task::Rooted {
            lat: lat_cpu,
            r: Rooted::new(0),
            tw: None,
            group_keys: Vec::new(),
            group_witness: None,
            started_at: now,
            last_progress_at: now,
            last_progress: (0, 0),
            active_ns: 20_500_000_000,
        };
        let next_cpu = wk.advance(&mut task_cpu).unwrap();
        assert!(matches!(next_cpu, Next::Replace(ref v) if v.is_empty()));
        assert_eq!(c.rooted_timed_out.load(Relaxed), 1);

        // 4. Truly stalled task with no progress for >= 80s STILL trips stall cap!
        let lat_stall = Lattice::new(st).unwrap();
        let mut task_stall = Task::Rooted {
            lat: lat_stall,
            r: Rooted::new(0),
            tw: None,
            group_keys: Vec::new(),
            group_witness: None,
            started_at: now - Duration::from_secs(100),
            last_progress_at: now - Duration::from_secs(85),
            last_progress: (0, 0),
            active_ns: 0,
        };
        let next_stall = wk.advance(&mut task_stall).unwrap();
        assert!(matches!(next_stall, Next::Replace(ref v) if v.is_empty()));
        assert_eq!(c.rooted_timed_out.load(Relaxed), 2);

        // 5. Panic payload preservation (`format_panic_payload` + `join_worker`).
        assert_eq!(format_panic_payload(&"boom static"), "boom static");
        assert_eq!(
            format_panic_payload(&String::from("boom owned 42")),
            "boom owned 42"
        );
        let caught = catch_unwind(AssertUnwindSafe(|| {
            thread_scope(|s| {
                let h = s.spawn(|| {
                    panic!("real worker panic details #46");
                });
                join_worker("worker panicked", h);
            });
        }))
        .expect_err("join_worker must propagate panic");
        let msg = format_panic_payload(caught.as_ref());
        assert!(
            msg.contains("real worker panic details #46") && !msg.contains("Any {"),
            "join_worker must preserve real panic message, got: {msg}"
        );
        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn w46_top4_card_settlement_rooted_q_harvest() {
        let dir = w46_tmp_dir("harvest");
        let mut cfg = base_cfg(dir.clone());
        cfg.rooted_frac = 1.0;
        cfg.rooted.skip_forced = true;
        cfg.t1_min_visits = 1;
        cfg.n1 = 16;
        cfg.t1 = T1Params {
            c_ch1: 1.5,
            alpha_ch1: 0.5,
            pw_c: 4.0,
            pw_alpha: 0.5,
            t2_take: true,
            quick: false,
            async_eval: false,
            async_child: false,
            cross_world_share: false,
            ..Default::default()
        };

        // Build a Wave-6 board where casting Shield in EndDurations enters S1_WELL + S3_OFFER
        // (multiple distinct CardSettlement nodes across root children!) while skipping EndDurations
        // goes straight to S3_OFFER.
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.turn = 4;
        s.spawn_locked = true;
        s.money = [0, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.cells[idx(1, 1) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(7, 7) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, true, 0x4608_0001);
        sp.mana = 0;
        {
            let c = sp.cold_mut();
            c.hands[0][SpellId::Shield.index()] = 1;
            c.hands[0][SpellId::ManaWell.index()] = 1;
            c.offered = Some((SpellId::Protection, SpellId::Drain));
        }
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));
        s.prime_nw_hist();

        let st = StepState::begin(&s, 0x4608_0002);
        let mut t1 = Tier1::new(st, cfg.t1.clone());
        t1.run(&UniformEval, 16).unwrap();
        assert!(
            t1.nodes[0].children.len() >= 2,
            "need >= 2 root children to exercise top-4 CardSettlement harvest"
        );
        let mut distinct_cs_sinks = Vec::new();
        {
            let l = t1.lattice(0);
            for &c in &t1.nodes[0].children {
                let sk = t1.nodes[c as usize].sink;
                if sk != NONE && l.card_settle_ancestors(sk).1 > 0 {
                    distinct_cs_sinks.push((c, sk));
                }
            }
        }
        assert!(
            distinct_cs_sinks.len() >= 2,
            "expected >= 2 root children with CardSettlement ancestors"
        );

        let rooted_q: Mutex<Vec<RootedGroup>> = Mutex::new(Vec::new());
        let c_cnt = GenCounters::default();
        let mut wk = make_worker(
            &cfg,
            0,
            true,
            0,
            &cfg.out.join("t1"),
            &cfg.out.join("t2"),
            &c_cnt,
        );
        wk.rooted_q = Some(&rooted_q);
        let mut task = Task::Search {
            t1,
            real_state: Some(s.clone()),
            started: cfg.n1, // All visits completed -> triggers pick + rooted_q harvest!
            vis: Vec::new(),
            step: 0,
            recorded: NONE,
            cur: 0,
            trail: Vec::new(),
            rank: None,
            full_turn: true,
            decided: DecidedState::Pending,
        };
        let _ = wk.advance(&mut task).unwrap();
        let groups = rooted_q.into_inner().unwrap();
        // Wave 47: 1-ply opponent-POV rooted T2 MUST NEVER queue `Stage::CardSettlement` nodes
        // (opponent's `v1` is blind to Hero's hidden hand via `observable_spell_view()`); all
        // remaining queued nodes (`EndDurations` / `CombatSpells` / etc.) stay cleanly deduped
        // and 100% reachable with their exact witnesses.
        for grp in &groups {
            let cs_count = grp
                .stages
                .iter()
                .filter(|&&stg| stg == Stage::CardSettlement)
                .count();
            assert_eq!(
                cs_count, 0,
                "Wave 47: 1-ply rooted_q must NEVER queue Stage::CardSettlement nodes (got {cs_count})"
            );
            let mut uniq = HashSet::new();
            for (key, cs_k, pcb_k, sp_k, key_wit) in &grp.keys {
                assert!(
                    uniq.insert((*key, cs_k.clone(), pcb_k.clone(), sp_k.clone())),
                    "harvested rooted_q keys must be cleanly deduped"
                );
                let mut fresh = Lattice::new(grp.start.clone()).unwrap();
                let eff_wit = key_wit.as_deref().or(grp.witness.as_deref());
                let reached = fresh
                    .reach_with_witness_full(
                        key,
                        cs_k.as_ref(),
                        pcb_k.as_ref(),
                        sp_k.as_ref(),
                        eff_wit,
                    )
                    .unwrap();
                assert!(
                    reached.is_some(),
                    "every harvested non-CardSettlement key must be 100% reachable with its witness"
                );
            }
        }
        let _ = remove_dir_all(&dir);
    }
}


#[cfg(test)]
mod w47_card_settlement_t2_tests {
    use std::env::temp_dir;
    use std::fs::{create_dir_all, read as fs_read, read_dir, read_to_string, remove_dir_all};
    use std::io::Write;
    use std::path::PathBuf;
    use std::process::id as process_id;
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::Mutex;

    use serde_json::{from_str, Value};

    use crate::game::{encode_cell, MinionsState, PHASE_ATTACK};
    use crate::lattice::{ExpandOut, Kind, Lattice, NONE};
    use crate::map::{idx, NUM_CELLS};
    use crate::spells::{
        SpellId, SpellState, FULL_46_SPELL_MASK, NUM_SPELLS,
    };
    use crate::steps::{
        Stage, StepState, CS_DONE_CHOICE, END_DUR_DONE_CHOICE, PCB_DONE_CHOICE,
        SETTLE_PICK_OFFER_CHOICE,
    };
    use crate::tier1::{T1Params, Tier1};
    use crate::turn::TARGET_STAY;
    use crate::units::{Unit, NECRO_BASIC, NUM_BUYABLE};

    use super::tests::base_cfg;
    use super::{
        make_worker_with, select_stage_balanced_6, DecidedState, GenCounters, RootedGroup, Task,
    };

    fn w47_tmp_dir(tag: &str) -> PathBuf {
        let dir = temp_dir().join(format!("minions_w47_{tag}_{}", process_id()));
        let _ = remove_dir_all(&dir);
        create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn w47_card_settlement_excluded_from_rooted_t2_and_harvested_from_t1() {
        // 1. Verify `select_stage_balanced_6` degrades cleanly when `Stage::CardSettlement` bucket
        //    is empty (0 panics, 0 division-by-zero, full budget redistributed to active stages).
        let mut items = Vec::new();
        for i in 0..10usize {
            items.push((i, Stage::Fates));
            items.push((100 + i, Stage::Moves));
            items.push((200 + i, Stage::Spawns));
            items.push((300 + i, Stage::EndDurations));
            items.push((400 + i, Stage::CombatSpells));
        }
        let (sel, take6, avail6) = select_stage_balanced_6(items, 25);
        assert_eq!(avail6[4], 0);
        assert_eq!(take6[4], 0);
        assert_eq!(sel.len(), 25);
        assert_eq!(take6.iter().sum::<usize>(), 25);
        let (sel_empty, take_empty, _) = select_stage_balanced_6::<usize>(Vec::new(), 10);
        assert!(sel_empty.is_empty());
        assert_eq!(take_empty, [0; 6]);

        // 2. Build a Wave-6 board reaching `Stage::CardSettlement` (`S3_OFFER`: ManaWell vs Drain)
        //    with two sibling root sinks (`sink_a` = PickOffer(ManaWell), `sink_b` = PickOffer(Drain)).
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.turn = 4;
        s.spawn_locked = true;
        s.money = [0, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.cells[idx(1, 1) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(2, 1) as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[idx(7, 7) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, true, 0x4701_0001);
        sp.mana = 2;
        {
            let c = sp.cold_mut();
            c.hands[0] = [0; NUM_SPELLS];
            c.hands[0][SpellId::Shield.index()] = 1;
            c.offered = Some((SpellId::ManaWell, SpellId::Drain));
        }
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));
        s.prime_nw_hist();

        let start = StepState::begin(&s, 0x4701_0002);
        let mut lat = Lattice::new(start.clone()).unwrap();

        // Walk cleanly to `S3_OFFER` and materialize BOTH sibling sinks (`ManaWell` and `Drain`).
        let mut cur = 0u32;
        let mut u_offer = None;
        for _ in 0..32 {
            if lat.nodes[cur as usize].kind == Kind::Sink {
                break;
            }
            if !lat.nodes[cur as usize].prepared {
                assert!(lat.prepare_for_test(cur).unwrap());
            }
            if !lat.nodes[cur as usize].expanded {
                let nk = lat.nodes[cur as usize].kids.len();
                lat.feed_expand(
                    cur,
                    &ExpandOut {
                        logits: vec![0.0; nk],
                        values: vec![0.5; nk],
                        value: 0.5,
                        energy: 0.0,
                        trunk: None,
                    },
                );
            }
            let stg = lat.nodes[cur as usize].stage;
            if stg == Stage::CardSettlement
                && lat.nodes[cur as usize]
                    .kids
                    .iter()
                    .any(|k| !k.dead && k.choice == SETTLE_PICK_OFFER_CHOICE)
            {
                u_offer = Some(cur);
                break;
            }
            let ki = match stg {
                Stage::Fates => lat.nodes[cur as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead && k.choice == TARGET_STAY)
                    .unwrap(),
                Stage::CombatSpells => lat.nodes[cur as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead && k.choice == CS_DONE_CHOICE)
                    .unwrap(),
                Stage::PostCombatBoard => lat.nodes[cur as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead && k.choice == PCB_DONE_CHOICE)
                    .or_else(|| lat.nodes[cur as usize].kids.iter().position(|k| !k.dead))
                    .unwrap(),
                Stage::EndDurations => lat.nodes[cur as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead && k.choice == END_DUR_DONE_CHOICE)
                    .unwrap(),
                _ => lat.nodes[cur as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead)
                    .unwrap(),
            };
            cur = lat.child(cur, ki).unwrap();
        }
        let u_offer = u_offer.expect("must reach S3_OFFER CardSettlement node");
        let k_a = lat.nodes[u_offer as usize]
            .kids
            .iter()
            .position(|k| {
                !k.dead && k.choice == SETTLE_PICK_OFFER_CHOICE && k.cell == SpellId::ManaWell as u8
            })
            .expect("PickOffer(ManaWell) kid");
        let k_b = lat.nodes[u_offer as usize]
            .kids
            .iter()
            .position(|k| {
                !k.dead && k.choice == SETTLE_PICK_OFFER_CHOICE && k.cell == SpellId::Drain as u8
            })
            .expect("PickOffer(Drain) kid");
        let sink_a = lat.child(u_offer, k_a).unwrap();
        let sink_b = lat.child(u_offer, k_b).unwrap();
        assert_eq!(lat.nodes[sink_a as usize].kind, Kind::Sink);
        assert_eq!(lat.nodes[sink_b as usize].kind, Kind::Sink);
        assert_ne!(sink_a, sink_b);

        // 3. Threshold gating: 1-ply blind kid (`done_n = 1`) or total visits `< 16` -> 0 records!
        assert!(
            lat.t1_card_settlement_records(&[(sink_a, 15, 0.70), (sink_b, 1, 0.30)], 0.02, false)
                .is_empty(),
            "kid with done_n < 2 (1-ply blind v1) must not emit CardSettlement record"
        );
        assert!(
            lat.t1_card_settlement_records(&[(sink_a, 7, 0.70), (sink_b, 8, 0.30)], 0.02, false)
                .is_empty(),
            "total visits < 16 must not emit CardSettlement record"
        );

        // 4. Multi-ply T1 harvest (`Q_A = 0.70, Q_B = 0.30`, total 18 >= 16, both done_n >= 2)
        //    under BOTH `--t2-take` (both sibling sinks taken -> `u_offer.kind == Kind::Dead`
        //    and `k.dead == true`) AND simulated `LATTICE_EVICT=3` state eviction on `u_offer`!
        lat.keep_taken_returns = true;
        lat.take(sink_a).unwrap();
        lat.take(sink_b).unwrap();
        assert_eq!(
            lat.nodes[u_offer as usize].kind,
            Kind::Dead,
            "taking both S3_OFFER sinks must cascade u_offer to Kind::Dead under --t2-take"
        );
        assert!(lat.nodes[u_offer as usize].kids[k_a].dead);
        assert!(lat.nodes[u_offer as usize].kids[k_b].dead);
        let _ = lat.evict_state_for_test(u_offer);
        assert!(!lat.has_state_for_test(u_offer));
        let recs =
            lat.t1_card_settlement_records(&[(sink_a, 10, 0.70), (sink_b, 8, 0.30)], 0.02, false);
        assert_eq!(recs.len(), 1, "expected exactly 1 multi-ply CardSettlement T2Record");
        let r = &recs[0];
        assert_eq!(r.node.stage, Stage::CardSettlement);
        assert_eq!(r.kids.len(), 2);
        assert_eq!(r.n, 18.0);
        assert!((r.q - 0.70).abs() < 1e-5, "node q should be max 0.70, got {}", r.q);
        let ka = r
            .kids
            .iter()
            .find(|k| k.0 == SpellId::ManaWell as u8)
            .expect("ManaWell kid");
        let kb = r
            .kids
            .iter()
            .find(|k| k.0 == SpellId::Drain as u8)
            .expect("Drain kid");
        assert!(
            (ka.3 - kb.3).abs() > 0.39,
            "targets must be strictly separated (got A={}, B={})",
            ka.3,
            kb.3
        );
        assert!((ka.3 - 0.70).abs() < 1e-5);
        assert!((kb.3 - 0.30).abs() < 1e-5);
        assert!(
            ka.2 > kb.2 * 1000.0,
            "softmax policy target must strongly prefer A (wt_a={}, wt_b={})",
            ka.2,
            kb.2
        );
        assert_eq!(ka.4, 10.0);
        assert_eq!(kb.4, 8.0);

        // 5. Full end-to-end `Worker::advance` check:
        //    - Emits valid MLA2 + MLTK + MLRS binary files AND `games/t2_w00.jsonl` with real spell
        //      labels (`"pick mana_well"` / `"pick drain"`) and strictly separated targets (`0.70` vs `0.30`).
        //    - Pushes ZERO `Stage::CardSettlement` nodes into 1-ply `rooted_q`.
        let dir = w47_tmp_dir("cs_t2");
        let mut cfg = base_cfg(dir.clone());
        cfg.rooted_frac = 1.0;
        cfg.rooted.skip_forced = true;
        cfg.rooted.tau = 0.02;
        cfg.arb_roster = true;
        cfg.spells_wave = 6;
        cfg.game_log = true;
        cfg.game_log_t2_every = 1;
        cfg.t1_card_settle_t2 = true;
        cfg.n1 = 18;
        cfg.t1 = T1Params {
            quick: false,
            ..Default::default()
        };

        let mut t1 = Tier1::new(start, cfg.t1.clone());
        lat.ensure_state(sink_a);
        lat.ensure_state(sink_b);
        let st_a = lat.nodes[sink_a as usize].state().clone();
        let st_b = lat.nodes[sink_b as usize].state().clone();
        t1.nodes[0].n = 18;
        t1.nodes[0].w = 9.4;
        t1.nodes[0].lattice = Some(Box::new(lat));

        // Attach sibling root children (`same_side = false`, opponent POV -> `done_q_for_parent = 1 - w/n`).
        let mut c1 = t1.nodes[0].clone_state_as_child(0, 0, 0);
        c1.state = st_a.into();
        c1.sink = sink_a;
        c1.same_side = false;
        c1.n = 10;
        c1.w = 3.0; // opponent Q = 0.30 -> Hero `done_q_for_parent()` = 0.70!
        t1.nodes.push(c1);
        t1.nodes[0].children.push(1);

        let mut c2 = t1.nodes[0].clone_state_as_child(0, 0, 0);
        c2.state = st_b.into();
        c2.sink = sink_b;
        c2.same_side = false;
        c2.n = 8;
        c2.w = 5.6; // opponent Q = 0.70 -> Hero `done_q_for_parent()` = 0.30!
        t1.nodes.push(c2);
        t1.nodes[0].children.push(2);

        let rooted_q: Mutex<Vec<RootedGroup>> = Mutex::new(Vec::new());
        let c_cnt = GenCounters::default();
        let t1_dir = dir.join("t1");
        let t2_dir = dir.join("t2");
        create_dir_all(&t1_dir).unwrap();
        create_dir_all(&t2_dir).unwrap();
        create_dir_all(dir.join("games")).unwrap();
        let mut wk = make_worker_with(&cfg, 0, true, true, 0, &t1_dir, &t2_dir, &c_cnt);
        wk.rooted_q = Some(&rooted_q);
        let mut task = Task::Search {
            t1,
            real_state: Some(s.clone()),
            started: cfg.n1,
            vis: Vec::new(),
            step: 0,
            recorded: NONE,
            cur: 0,
            trail: Vec::new(),
            rank: None,
            full_turn: true,
            decided: DecidedState::Pending,
        };
        let _ = wk.advance(&mut task).unwrap();
        wk.t2w.flush().unwrap();
        if let Some(g) = wk.glog.as_mut() {
            g.t2.flush().unwrap();
        }

        // Verify 0 `Stage::CardSettlement` nodes in 1-ply `rooted_q`!
        let groups = rooted_q.into_inner().unwrap();
        for grp in &groups {
            assert!(
                grp.stages.iter().all(|&stg| stg != Stage::CardSettlement),
                "1-ply rooted_q must NEVER contain Stage::CardSettlement"
            );
        }

        // Verify multi-ply `CardSettlement` T2 record was emitted to binary `t2/` AND JSONL log!
        assert_eq!(c_cnt.t1_cs_t2_records.load(Relaxed), 1);
        assert_eq!(c_cnt.t2_records.load(Relaxed), 1);

        let bin_path = read_dir(&t2_dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .find(|p| p.extension().is_some_and(|e| e == "bin"))
            .expect("t2 chunk .bin must be written");
        let bin_raw = fs_read(&bin_path).unwrap();
        assert_eq!(&bin_raw[0..4], b"MLA2");
        let count = u32::from_le_bytes(bin_raw[8..12].try_into().unwrap());
        assert_eq!(count, 1);
        assert_eq!(bin_raw[16 + 3], 5, "encoded T2Record stage_code must be 5 (CardSettlement)");

        let kids_raw = fs_read(bin_path.with_extension("kids")).unwrap();
        assert_eq!(&kids_raw[0..4], b"MLTK");
        let k_count = u32::from_le_bytes(kids_raw[8..12].try_into().unwrap());
        assert_eq!(k_count, 2);

        let rosters_raw = fs_read(bin_path.with_extension("rosters")).unwrap();
        assert_eq!(&rosters_raw[0..4], b"MLRS");

        let jsonl = read_to_string(dir.join("games").join("t2_w00.jsonl")).unwrap();
        let line = jsonl.lines().next().expect("t2_w00.jsonl must contain 1 record");
        let v: Value = from_str(line).unwrap();
        let kids_json = v["kids"].as_array().unwrap();
        assert_eq!(kids_json.len(), 2);
        let lbl0 = kids_json[0]["label"].as_str().unwrap();
        let lbl1 = kids_json[1]["label"].as_str().unwrap();
        assert!(
            (lbl0 == "pick mana_well" && lbl1 == "pick drain")
                || (lbl0 == "pick drain" && lbl1 == "pick mana_well"),
            "T2 JSONL must print true spell names, got ({lbl0:?}, {lbl1:?})"
        );
        let t0 = kids_json[0]["target"].as_f64().unwrap();
        let t1_v = kids_json[1]["target"].as_f64().unwrap();
        assert!(
            (t0 - t1_v).abs() > 0.39,
            "T2 JSONL targets must be strictly separated (got {t0} vs {t1_v})"
        );

        let _ = remove_dir_all(&dir);
    }
}


#[cfg(test)]
mod w48_spell_interior_t1_tests {
    use std::env::temp_dir;
    use std::fs::{create_dir_all, read as fs_read, read_dir, remove_dir_all};
    use std::hash::{BuildHasher, Hash, Hasher};
    use std::path::PathBuf;
    use std::process::id as process_id;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, Mutex};

    use anyhow::Result;
    use foldhash::quality::FixedState;

    use super::tests::base_cfg;
    use super::{
        make_worker_with, rooted_phase_with, t1_quota_progress, GenCounters, RootedGroup,
        MAX_SPELL_INTERIOR_PER_CHANCE, MSTA_MAGIC, MSTA_REC_BYTES_V2,
    };
    use crate::game::{MinionsState, MAX_TURNS};
    use crate::lattice::{ExpandOut, ExpandReq, Key, LatticeEval, ValueOut, NONE};
    use crate::steps::{Stage, StepState};
    use crate::tier1::{ChanceKind, T1Params, Tier1};
    use crate::units::NECRO_BASIC;

    fn w48_tmp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Relaxed);
        let dir = temp_dir().join(format!("minions_w48_{tag}_{}_{id}", process_id()));
        let _ = remove_dir_all(&dir);
        create_dir_all(dir.join("t1")).unwrap();
        create_dir_all(dir.join("t2")).unwrap();
        create_dir_all(dir.join("t1e")).unwrap();
        dir
    }

    struct SpellHashEval;

    impl SpellHashEval {
        fn mix(mut x: u64) -> u64 {
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            x ^ (x >> 33)
        }

        fn state_hash(s: &StepState) -> u64 {
            let k = s.base.key();
            let mut h = Self::mix((k as u64) ^ ((k >> 64) as u64));
            if let Some(obs) = s.base.observable_spell_view() {
                let mut hasher = FixedState::with_seed(0x5045_4C4C_4841_5348).build_hasher();
                obs.my_hand.hash(&mut hasher);
                obs.offered.hash(&mut hasher);
                obs.mana.hash(&mut hasher);
                obs.opp_hand_size.hash(&mut hasher);
                h = Self::mix(h ^ hasher.finish());
            }
            h
        }
    }

    impl LatticeEval for SpellHashEval {
        fn both(
            &self,
            reqs: &[ExpandReq],
            states: &[&StepState],
        ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
            let e = reqs
                .iter()
                .map(|r| {
                    let mut h = Self::state_hash(r.node);
                    for chunk in r.node.spec.as_bytes().chunks(8) {
                        let mut w = 0u64;
                        for (j, &b) in chunk.iter().enumerate() {
                            w |= u64::from(b) << (j * 8);
                        }
                        h = Self::mix(h ^ w);
                    }
                    let unit = |z: u64| (z % 1_000_000) as f32 / 1e6;
                    let logits: Vec<f32> = r
                        .slots
                        .iter()
                        .enumerate()
                        .map(|(j, &(c, s))| {
                            let sl = (u64::from(c) << 8) | u64::from(s);
                            (unit(Self::mix(h ^ sl ^ (j as u64).wrapping_mul(17))) - 0.5) * 3.0
                        })
                        .collect();
                    let values: Vec<f32> = r
                        .slots
                        .iter()
                        .enumerate()
                        .map(|(j, &(c, s))| {
                            let sl = (u64::from(c) << 8) | u64::from(s);
                            0.15
                                + 0.70
                                    * unit(Self::mix(
                                        h ^ sl ^ (j as u64).wrapping_mul(31) ^ 0x3333,
                                    ))
                        })
                        .collect();
                    ExpandOut {
                        logits,
                        values,
                        value: 0.15 + 0.70 * unit(Self::mix(h ^ 0x5555)),
                        energy: (unit(Self::mix(h ^ 0x1234)) - 0.5) * 6.0,
                        trunk: None,
                    }
                })
                .collect();
            let v = states
                .iter()
                .map(|s| {
                    let h = Self::state_hash(s);
                    let u = (Self::mix(h ^ 0xA5A5) % 1_000_000) as f32 / 1e6;
                    ValueOut {
                        v: 0.15 + 0.70 * u,
                        trunk: None,
                    }
                })
                .collect();
            Ok((e, v))
        }
    }

    fn read_msta_v2_records(t1_dir: &PathBuf) -> Vec<(u16, u16, u16, f32, f32)> {
        let mut out = Vec::new();
        let mut paths: Vec<PathBuf> = read_dir(t1_dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "bin"))
            .collect();
        paths.sort();
        for p in paths {
            let raw = fs_read(&p).unwrap();
            assert_eq!(&raw[0..4], MSTA_MAGIC);
            let count = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
            let rec_bytes = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
            assert_eq!(rec_bytes, MSTA_REC_BYTES_V2);
            assert_eq!(raw.len(), 16 + count * MSTA_REC_BYTES_V2);
            for k in 0..count {
                let b = &raw[16 + k * MSTA_REC_BYTES_V2..16 + (k + 1) * MSTA_REC_BYTES_V2];
                let visits = u16::from_le_bytes(b[4..6].try_into().unwrap());
                let turn = u16::from_le_bytes(b[6..8].try_into().unwrap());
                let outcome = u16::from_le_bytes(b[8..10].try_into().unwrap());
                let target = f32::from_le_bytes(b[12..16].try_into().unwrap());
                let prior = f32::from_le_bytes(b[16..20].try_into().unwrap());
                out.push((visits, turn, outcome, target, prior));
            }
        }
        out
    }

    /// Add an unvisited dummy child to `parent` so `parent.children.is_empty() == false`.
    fn attach_dummy_leaf(t1: &mut Tier1, parent: u32) -> u32 {
        let id = t1.nodes.len() as u32;
        let child_idx = t1.nodes[parent as usize].children.len() as u32;
        let mut leaf = t1.nodes[parent as usize].clone_state_as_child(parent, child_idx, 0);
        leaf.n = 1;
        leaf.w = 0.5;
        leaf.is_chance = false;
        leaf.chance_kind = ChanceKind::None;
        t1.nodes.push(leaf);
        t1.nodes[parent as usize].children.push(id);
        id
    }

    #[test]
    fn w48_spell_interior_buckets_caps_exclusions_and_msta_v2_encoding() {
        assert_eq!(MAX_SPELL_INTERIOR_PER_CHANCE, 1);
        let dir = w48_tmp_dir("buckets");
        let mut cfg = base_cfg(dir.clone());
        cfg.arb_roster = true;
        cfg.spells_wave = 6;
        cfg.lview = true;
        cfg.t1_min_visits = 3;
        cfg.energy_min_visits = 1; // Must stay OFF under spells!
        cfg.t1 = T1Params {
            c_ch1: 3.5,
            alpha_ch1: 0.5,
            c_ch: 1.0,
            alpha_ch: 0.5,
            chance_merge: true,
            backup_p: 16.0,
            ..T1Params::default()
        };

        let mut base = MinionsState::with_map_and_bid(3, 0, 0).with_spells_wave6(0x4800_0001);
        base.turn_cap = MAX_TURNS;
        base.prime_nw_hist();
        let root_st = StepState::begin(&base, 0x4800_0001);
        let mut t1 = Tier1::new(root_st, cfg.t1.clone());
        let root_flipped = t1.nodes[0].state.flipped;

        // 1. Pre-chance Hero node (`!has_chance_ancestor`, `flipped == root_flipped`, expanded) -> EMIT!
        let pre_hero = t1.nodes.len() as u32;
        let mut n_pre_hero = t1.nodes[0].clone_state_as_child(0, 0, 0);
        n_pre_hero.same_side = true;
        n_pre_hero.n = 5;
        n_pre_hero.pm = Some(0.62);
        t1.nodes.push(n_pre_hero);
        t1.nodes[0].children.push(pre_hero);
        attach_dummy_leaf(&mut t1, pre_hero);
        attach_dummy_leaf(&mut t1, pre_hero); // >= 2 children to verify want_e stays OFF!

        // 2. Pre-chance Opponent node (`!has_chance_ancestor`, `flipped != root_flipped`) -> EXCLUDE!
        let pre_opp = t1.nodes.len() as u32;
        let mut n_pre_opp = t1.nodes[0].clone_state_as_child(0, 1, 0);
        n_pre_opp.state.flipped = !root_flipped;
        n_pre_opp.n = 8;
        n_pre_opp.pm = Some(0.55);
        t1.nodes.push(n_pre_opp);
        t1.nodes[0].children.push(pre_opp);
        attach_dummy_leaf(&mut t1, pre_opp);

        // 3. Unexpanded pre-chance Hero leaf (`children.is_empty()`) -> EXCLUDE!
        let pre_leaf = t1.nodes.len() as u32;
        let mut n_pre_leaf = t1.nodes[0].clone_state_as_child(0, 2, 0);
        n_pre_leaf.same_side = true;
        n_pre_leaf.n = 10;
        n_pre_leaf.pm = Some(0.41);
        t1.nodes.push(n_pre_leaf);
        t1.nodes[0].children.push(pre_leaf);

        // 4. RootWorld #1 (`is_chance == true` -> EXCLUDE itself, cap children to 1 by (done_n desc, wi asc, id asc)).
        let rw1 = t1.nodes.len() as u32;
        let mut n_rw1 = t1.nodes[0].clone_state_as_child(0, 3, 0);
        n_rw1.is_chance = true;
        n_rw1.chance_kind = ChanceKind::RootWorld;
        n_rw1.n = 24;
        n_rw1.pm = Some(0.50);
        t1.nodes.push(n_rw1);
        t1.nodes[0].children.push(rw1);

        let rw1_w0 = t1.nodes.len() as u32;
        let mut n_rw1_w0 = t1.nodes[0].clone_state_as_child(rw1, 0, 0);
        n_rw1_w0.state.flipped = !root_flipped;
        n_rw1_w0.n = 4;
        n_rw1_w0.pm = Some(0.31);
        t1.nodes.push(n_rw1_w0);
        t1.nodes[rw1 as usize].children.push(rw1_w0);
        attach_dummy_leaf(&mut t1, rw1_w0);

        // Highest done_n (6) and lowest world_idx (1 < 2) -> WINNER for rw1!
        let rw1_w1 = t1.nodes.len() as u32;
        let mut n_rw1_w1 = t1.nodes[0].clone_state_as_child(rw1, 1, 1);
        n_rw1_w1.state.flipped = !root_flipped;
        n_rw1_w1.n = 6;
        n_rw1_w1.pm = Some(0.44);
        t1.nodes.push(n_rw1_w1);
        t1.nodes[rw1 as usize].children.push(rw1_w1);
        attach_dummy_leaf(&mut t1, rw1_w1);

        // Tied done_n (6) but higher world_idx (2 > 1) -> CAPPED OUT!
        let rw1_w2 = t1.nodes.len() as u32;
        let mut n_rw1_w2 = t1.nodes[0].clone_state_as_child(rw1, 2, 2);
        n_rw1_w2.state.flipped = !root_flipped;
        n_rw1_w2.n = 6;
        n_rw1_w2.pm = Some(0.77);
        t1.nodes.push(n_rw1_w2);
        t1.nodes[rw1 as usize].children.push(rw1_w2);
        attach_dummy_leaf(&mut t1, rw1_w2);

        // High n (8) but inflight = 6 -> done_n = 2 < 3 -> EXCLUDE!
        let rw1_inf = t1.nodes.len() as u32;
        let mut n_rw1_inf = t1.nodes[0].clone_state_as_child(rw1, 3, 0);
        n_rw1_inf.state.flipped = !root_flipped;
        n_rw1_inf.n = 8;
        n_rw1_inf.inflight = 6;
        n_rw1_inf.pm = Some(0.99);
        t1.nodes.push(n_rw1_inf);
        t1.nodes[rw1 as usize].children.push(rw1_inf);
        attach_dummy_leaf(&mut t1, rw1_inf);

        // Unexpanded leaf (`children.is_empty()`) with n = 12 -> EXCLUDE!
        let rw1_leaf = t1.nodes.len() as u32;
        let mut n_rw1_leaf = t1.nodes[0].clone_state_as_child(rw1, 4, 3);
        n_rw1_leaf.state.flipped = !root_flipped;
        n_rw1_leaf.n = 12;
        n_rw1_leaf.pm = Some(0.88);
        t1.nodes.push(n_rw1_leaf);
        t1.nodes[rw1 as usize].children.push(rw1_leaf);

        // Terminal child with n = 12 -> EXCLUDE!
        let rw1_term = t1.nodes.len() as u32;
        let mut n_rw1_term = t1.nodes[0].clone_state_as_child(rw1, 5, 4);
        n_rw1_term.state.flipped = !root_flipped;
        n_rw1_term.n = 12;
        n_rw1_term.terminal = Some(1.0);
        t1.nodes.push(n_rw1_term);
        t1.nodes[rw1 as usize].children.push(rw1_term);
        attach_dummy_leaf(&mut t1, rw1_term);

        // 5. RootWorld #2 with inflight virtual loss (`pm = None, n = 5, inflight = 1, w = 2.6`)
        //    -> `done_n = 4`, `done_q = (2.6 - 1.0) / 4.0 = 0.40` (same_side = false)!
        let rw2 = t1.nodes.len() as u32;
        let mut n_rw2 = t1.nodes[0].clone_state_as_child(0, 4, 0);
        n_rw2.is_chance = true;
        n_rw2.chance_kind = ChanceKind::RootWorld;
        n_rw2.n = 10;
        t1.nodes.push(n_rw2);
        t1.nodes[0].children.push(rw2);

        let rw2_w1 = t1.nodes.len() as u32;
        let mut n_rw2_w1 = t1.nodes[0].clone_state_as_child(rw2, 0, 1);
        n_rw2_w1.state.flipped = !root_flipped;
        n_rw2_w1.same_side = false;
        n_rw2_w1.n = 5;
        n_rw2_w1.inflight = 1;
        n_rw2_w1.w = 2.6;
        n_rw2_w1.pm = None;
        t1.nodes.push(n_rw2_w1);
        t1.nodes[rw2 as usize].children.push(rw2_w1);
        attach_dummy_leaf(&mut t1, rw2_w1);

        // 6. OfferDraw chance node + child + deep descendant -> ALL EXCLUDED!
        let od = t1.nodes.len() as u32;
        let mut n_od = t1.nodes[0].clone_state_as_child(rw1_w1, 1, 0);
        n_od.is_chance = true;
        n_od.chance_kind = ChanceKind::OfferDraw;
        n_od.n = 15;
        t1.nodes.push(n_od);
        t1.nodes[rw1_w1 as usize].children.push(od);

        let od_child = t1.nodes.len() as u32;
        let mut n_od_c = t1.nodes[0].clone_state_as_child(od, 0, 0);
        n_od_c.n = 9;
        n_od_c.pm = Some(0.19);
        t1.nodes.push(n_od_c);
        t1.nodes[od as usize].children.push(od_child);
        attach_dummy_leaf(&mut t1, od_child);

        let od_deep = t1.nodes.len() as u32;
        let mut n_od_d = t1.nodes[0].clone_state_as_child(od_child, 1, 0);
        n_od_d.n = 9;
        n_od_d.pm = Some(0.21);
        t1.nodes.push(n_od_d);
        t1.nodes[od_child as usize].children.push(od_deep);
        attach_dummy_leaf(&mut t1, od_deep);

        // 7. Canonical MergedWorld (`parent = NONE`) + MergeProxy under `rw1_w0`:
        //    MergedWorld & MergeProxy EXCLUDED; decision child capped to 1 by (done_n desc, wi asc, id asc).
        let mw = t1.nodes.len() as u32;
        let mut n_mw = t1.nodes[0].clone_state_as_child(NONE, 0, 0);
        n_mw.is_chance = true;
        n_mw.chance_kind = ChanceKind::MergedWorld;
        n_mw.n = 18;
        t1.nodes.push(n_mw);

        let px = t1.nodes.len() as u32;
        let mut n_px = t1.nodes[0].clone_state_as_child(rw1_w0, 1, 0);
        n_px.is_chance = true;
        n_px.chance_kind = ChanceKind::MergeProxy;
        n_px.canon_chance = mw;
        n_px.n = 18;
        t1.nodes.push(n_px);
        t1.nodes[rw1_w0 as usize].children.push(px);

        // Add world_idx = 2 BEFORE world_idx = 0 (tied done_n = 5) -> world_idx = 0 must win!
        let mw_w2 = t1.nodes.len() as u32;
        let mut n_mw_w2 = t1.nodes[0].clone_state_as_child(mw, 0, 2);
        n_mw_w2.n = 5;
        n_mw_w2.pm = Some(0.71);
        t1.nodes.push(n_mw_w2);
        t1.nodes[mw as usize].children.push(mw_w2);
        attach_dummy_leaf(&mut t1, mw_w2);

        let mw_w0 = t1.nodes.len() as u32;
        let mut n_mw_w0 = t1.nodes[0].clone_state_as_child(mw, 1, 0);
        n_mw_w0.n = 5;
        n_mw_w0.pm = Some(0.83);
        t1.nodes.push(n_mw_w0);
        t1.nodes[mw as usize].children.push(mw_w0);
        attach_dummy_leaf(&mut t1, mw_w0);

        let mw_leaf = t1.nodes.len() as u32;
        let mut n_mw_leaf = t1.nodes[0].clone_state_as_child(mw, 2, 1);
        n_mw_leaf.n = 9;
        n_mw_leaf.pm = Some(0.95);
        t1.nodes.push(n_mw_leaf);
        t1.nodes[mw as usize].children.push(mw_leaf);

        let c = GenCounters::default();
        let t1_dir = dir.join("t1");
        let t2_dir = dir.join("t2");
        let mut wk = make_worker_with(&cfg, 0, true, true, 0, &t1_dir, &t2_dir, &c);
        wk.record_interior_skip_ex(&t1, None, true).unwrap();
        wk.t1w.flush().unwrap();

        assert_eq!(
            c.energy_groups.load(Relaxed),
            0,
            "want_e must stay OFF under spells_enabled"
        );
        assert_eq!(c.t1_records.load(Relaxed), 4);
        assert_eq!(c.t1_interior_records.load(Relaxed), 4);
        assert_eq!(
            t1_quota_progress(&cfg, &c),
            0,
            "interior records must contribute 0 to --target-t1 stopping progress"
        );

        let recs = read_msta_v2_records(&t1_dir);
        assert_eq!(recs.len(), 4);
        let expected: [(u16, f32); 4] = [
            (5, 0.62), // pre_hero
            (6, 0.44), // rw1_w1
            (4, 0.40), // rw2_w1 (done_n = 5 - 1, done_q strips virtual loss)
            (5, 0.83), // mw_w0 (world_idx 0 wins tie over world_idx 2)
        ];
        for (idx, &(ev, et)) in expected.iter().enumerate() {
            let (vis, _turn, outcome, target, prior) = recs[idx];
            assert_eq!(vis, ev, "record {idx} visits mismatch");
            assert_eq!(outcome, 0, "record {idx} outcome must be 0 (unlabeled)");
            assert_eq!(prior, 0.0, "record {idx} prior must be 0.0");
            assert!(
                (target - et).abs() < 1e-5,
                "record {idx} target mismatch: got {target}, expected {et}"
            );
        }

        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn w48_spell_interior_legacy_c_ch1_zero_and_legacy_fixed_k_excluded() {
        let dir = w48_tmp_dir("legacy_guard");
        let mut cfg = base_cfg(dir.clone());
        cfg.arb_roster = true;
        cfg.spells_wave = 6;
        cfg.lview = true;
        cfg.t1_min_visits = 2;

        let mut base = MinionsState::with_map_and_bid(3, 0, 0).with_spells_wave6(0x4800_0002);
        base.turn_cap = MAX_TURNS;
        base.prime_nw_hist();
        let st = StepState::begin(&base, 0x4800_0002);

        // 1. Legacy single-world determinization (`c_ch1 == 0.0`) -> 0 records!
        let mut t1_zero = Tier1::new(
            st.clone(),
            T1Params {
                c_ch1: 0.0,
                ..T1Params::default()
            },
        );
        let ch = t1_zero.nodes.len() as u32;
        let mut n_ch = t1_zero.nodes[0].clone_state_as_child(0, 0, 0);
        n_ch.same_side = true;
        n_ch.n = 10;
        n_ch.pm = Some(0.60);
        t1_zero.nodes.push(n_ch);
        t1_zero.nodes[0].children.push(ch);
        attach_dummy_leaf(&mut t1_zero, ch);

        let c = GenCounters::default();
        let mut wk = make_worker_with(
            &cfg,
            0,
            true,
            true,
            0,
            &dir.join("t1"),
            &dir.join("t2"),
            &c,
        );
        wk.record_interior_skip_ex(&t1_zero, None, true).unwrap();
        assert_eq!(c.t1_records.load(Relaxed), 0);

        // 2. LegacyFixedK parent even when `c_ch1 > 0.0` -> 0 records!
        let mut t1_fk = Tier1::new(
            st,
            T1Params {
                c_ch1: 3.5,
                ..T1Params::default()
            },
        );
        let lfk = t1_fk.nodes.len() as u32;
        let mut n_lfk = t1_fk.nodes[0].clone_state_as_child(0, 0, 0);
        n_lfk.is_chance = true;
        n_lfk.chance_kind = ChanceKind::LegacyFixedK;
        n_lfk.n = 12;
        t1_fk.nodes.push(n_lfk);
        t1_fk.nodes[0].children.push(lfk);

        let fk_w0 = t1_fk.nodes.len() as u32;
        let mut n_fk_w0 = t1_fk.nodes[0].clone_state_as_child(lfk, 0, 0);
        n_fk_w0.n = 8;
        n_fk_w0.pm = Some(0.55);
        t1_fk.nodes.push(n_fk_w0);
        t1_fk.nodes[lfk as usize].children.push(fk_w0);
        attach_dummy_leaf(&mut t1_fk, fk_w0);

        wk.record_interior_skip_ex(&t1_fk, None, true).unwrap();
        assert_eq!(c.t1_records.load(Relaxed), 0);

        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn w48_spell_interior_skip_subtree_and_merge_proxy_dedup() {
        let dir = w48_tmp_dir("skip_merge");
        let mut cfg = base_cfg(dir.clone());
        cfg.arb_roster = true;
        cfg.spells_wave = 6;
        cfg.lview = true;
        cfg.t1_min_visits = 3;
        cfg.t1 = T1Params {
            c_ch1: 3.5,
            alpha_ch1: 0.5,
            c_ch: 1.0,
            alpha_ch: 0.5,
            chance_merge: true,
            backup_p: 16.0,
            ..T1Params::default()
        };

        let mut base = MinionsState::with_map_and_bid(3, 0, 0).with_spells_wave6(0x4800_0003);
        base.turn_cap = MAX_TURNS;
        base.prime_nw_hist();
        let st = StepState::begin(&base, 0x4800_0003);
        let mut t1 = Tier1::new(st, cfg.t1.clone());
        let root_flipped = t1.nodes[0].state.flipped;

        // Branch A (`rw_keep`, to be skipped via `skip_subtree = Some(rw_keep)`).
        let rw_keep = t1.nodes.len() as u32;
        let mut n_rwk = t1.nodes[0].clone_state_as_child(0, 0, 0);
        n_rwk.is_chance = true;
        n_rwk.chance_kind = ChanceKind::RootWorld;
        n_rwk.n = 20;
        t1.nodes.push(n_rwk);
        t1.nodes[0].children.push(rw_keep);

        let rw_keep_w0 = t1.nodes.len() as u32;
        let mut n_rwk_w0 = t1.nodes[0].clone_state_as_child(rw_keep, 0, 0);
        n_rwk_w0.state.flipped = !root_flipped;
        n_rwk_w0.n = 5;
        n_rwk_w0.pm = Some(0.35);
        t1.nodes.push(n_rwk_w0);
        t1.nodes[rw_keep as usize].children.push(rw_keep_w0);
        attach_dummy_leaf(&mut t1, rw_keep_w0);

        // Branch B (`rw_prune`, NOT skipped).
        let rw_prune = t1.nodes.len() as u32;
        let mut n_rwp = t1.nodes[0].clone_state_as_child(0, 1, 0);
        n_rwp.is_chance = true;
        n_rwp.chance_kind = ChanceKind::RootWorld;
        n_rwp.n = 15;
        t1.nodes.push(n_rwp);
        t1.nodes[0].children.push(rw_prune);

        let rw_prune_w0 = t1.nodes.len() as u32;
        let mut n_rwp_w0 = t1.nodes[0].clone_state_as_child(rw_prune, 0, 0);
        n_rwp_w0.state.flipped = !root_flipped;
        n_rwp_w0.n = 4;
        n_rwp_w0.pm = Some(0.45);
        t1.nodes.push(n_rwp_w0);
        t1.nodes[rw_prune as usize].children.push(rw_prune_w0);
        attach_dummy_leaf(&mut t1, rw_prune_w0);

        // Shared `MergedWorld` referenced by BOTH `rw_keep_w0` AND `rw_prune_w0` via `MergeProxy`:
        // must be SKIPPED when `skip_subtree = Some(rw_keep)` so reroot never double-records it!
        let mw_shared = t1.nodes.len() as u32;
        let mut n_mws = t1.nodes[0].clone_state_as_child(NONE, 0, 0);
        n_mws.is_chance = true;
        n_mws.chance_kind = ChanceKind::MergedWorld;
        n_mws.n = 12;
        t1.nodes.push(n_mws);

        let mws_w0 = t1.nodes.len() as u32;
        let mut n_mws_w0 = t1.nodes[0].clone_state_as_child(mw_shared, 0, 0);
        n_mws_w0.n = 6;
        n_mws_w0.pm = Some(0.72);
        t1.nodes.push(n_mws_w0);
        t1.nodes[mw_shared as usize].children.push(mws_w0);
        attach_dummy_leaf(&mut t1, mws_w0);

        let px_keep = t1.nodes.len() as u32;
        let mut n_pxk = t1.nodes[0].clone_state_as_child(rw_keep_w0, 1, 0);
        n_pxk.is_chance = true;
        n_pxk.chance_kind = ChanceKind::MergeProxy;
        n_pxk.canon_chance = mw_shared;
        t1.nodes.push(n_pxk);
        t1.nodes[rw_keep_w0 as usize].children.push(px_keep);

        let px_prune_shared = t1.nodes.len() as u32;
        let mut n_pxps = t1.nodes[0].clone_state_as_child(rw_prune_w0, 1, 0);
        n_pxps.is_chance = true;
        n_pxps.chance_kind = ChanceKind::MergeProxy;
        n_pxps.canon_chance = mw_shared;
        t1.nodes.push(n_pxps);
        t1.nodes[rw_prune_w0 as usize].children.push(px_prune_shared);

        // Pruned-only `MergedWorld` referenced ONLY by `rw_prune_w0`: MUST be harvested!
        let mw_pruned = t1.nodes.len() as u32;
        let mut n_mwp = t1.nodes[0].clone_state_as_child(NONE, 0, 0);
        n_mwp.is_chance = true;
        n_mwp.chance_kind = ChanceKind::MergedWorld;
        n_mwp.n = 9;
        t1.nodes.push(n_mwp);

        let mwp_w0 = t1.nodes.len() as u32;
        let mut n_mwp_w0 = t1.nodes[0].clone_state_as_child(mw_pruned, 0, 0);
        n_mwp_w0.n = 4;
        n_mwp_w0.pm = Some(0.66);
        t1.nodes.push(n_mwp_w0);
        t1.nodes[mw_pruned as usize].children.push(mwp_w0);
        attach_dummy_leaf(&mut t1, mwp_w0);

        let px_prune_only = t1.nodes.len() as u32;
        let mut n_pxpo = t1.nodes[0].clone_state_as_child(rw_prune_w0, 2, 0);
        n_pxpo.is_chance = true;
        n_pxpo.chance_kind = ChanceKind::MergeProxy;
        n_pxpo.canon_chance = mw_pruned;
        t1.nodes.push(n_pxpo);
        t1.nodes[rw_prune_w0 as usize].children.push(px_prune_only);

        // 1. Without skip_subtree: all 4 qualifying nodes emit.
        let t1_all = dir.join("t1_all");
        create_dir_all(&t1_all).unwrap();
        let c_all = GenCounters::default();
        let mut wk_all = make_worker_with(&cfg, 0, true, true, 0, &t1_all, &dir.join("t2"), &c_all);
        wk_all.record_interior_skip_ex(&t1, None, true).unwrap();
        wk_all.t1w.flush().unwrap();
        assert_eq!(c_all.t1_records.load(Relaxed), 4);

        // 2. With `skip_subtree = Some(rw_keep)`: skips `rw_keep_w0` AND `mw_shared` (`mws_w0`),
        //    emitting ONLY `rw_prune_w0` (0.45) and `mwp_w0` (0.66)!
        let t1_skip = dir.join("t1_skip");
        create_dir_all(&t1_skip).unwrap();
        let c_skip = GenCounters::default();
        let mut wk_skip =
            make_worker_with(&cfg, 1, true, true, 0, &t1_skip, &dir.join("t2"), &c_skip);
        wk_skip
            .record_interior_skip_ex(&t1, Some(rw_keep), true)
            .unwrap();
        wk_skip.t1w.flush().unwrap();
        assert_eq!(c_skip.t1_records.load(Relaxed), 2);
        let recs = read_msta_v2_records(&t1_skip);
        assert_eq!(recs.len(), 2);
        assert!((recs[0].3 - 0.45).abs() < 1e-5 && recs[0].0 == 4);
        assert!((recs[1].3 - 0.66).abs() < 1e-5 && recs[1].0 == 4);

        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn w48_target_t1_and_rooted_per_t1_invariant_under_interior_harvest() {
        let dir = w48_tmp_dir("quota");
        let mut cfg = base_cfg(dir.clone());
        cfg.arb_roster = true;
        cfg.spells_wave = 6;
        cfg.lview = true;
        cfg.t1_min_visits = 3;
        cfg.rooted_per_t1 = 1.0;
        cfg.rooted.n = 2;
        cfg.rooted.inflight = 1;
        cfg.rooted_tasks = 1;
        cfg.t1 = T1Params {
            c_ch1: 3.5,
            alpha_ch1: 0.5,
            c_ch: 1.0,
            alpha_ch: 0.5,
            chance_merge: true,
            backup_p: 16.0,
            ..T1Params::default()
        };

        // 1. Direct quota math: 23 total t1_records = 3 real roots + 20 interior -> progress == 3!
        let c = GenCounters::default();
        c.t1_records.store(23, Relaxed);
        c.t1_interior_records.store(20, Relaxed);
        c.decided_stops.store(1, Relaxed);
        assert_eq!(t1_quota_progress(&cfg, &c), 3);
        cfg.decided_skip_quota = true;
        assert_eq!(t1_quota_progress(&cfg, &c), 2);
        cfg.decided_skip_quota = false;

        // 2. End-to-end `record_turn_skip_ex`: 1 root + 2 interior => turns=1, t1_records=3,
        //    t1_interior_records=2, t1_quota_progress=1!
        let mut base = MinionsState::with_map_and_bid(3, 0, 0).with_spells_wave6(0x4800_0004);
        base.turn_cap = MAX_TURNS;
        base.prime_nw_hist();
        let st = StepState::begin(&base, 0x4800_0004);
        let mut t1 = Tier1::new(st.clone(), cfg.t1.clone());
        t1.nodes[0].n = 20;
        t1.nodes[0].pm = Some(0.52);

        for k in 0..2u32 {
            let rw = t1.nodes.len() as u32;
            let mut n_rw = t1.nodes[0].clone_state_as_child(0, k, 0);
            n_rw.is_chance = true;
            n_rw.chance_kind = ChanceKind::RootWorld;
            n_rw.n = 10;
            t1.nodes.push(n_rw);
            t1.nodes[0].children.push(rw);

            let w0 = t1.nodes.len() as u32;
            let mut n_w0 = t1.nodes[0].clone_state_as_child(rw, 0, 0);
            n_w0.state.flipped = !t1.nodes[0].state.flipped;
            n_w0.n = 4;
            n_w0.pm = Some(0.40 + 0.05 * f64::from(k));
            t1.nodes.push(n_w0);
            t1.nodes[rw as usize].children.push(w0);
            attach_dummy_leaf(&mut t1, w0);
        }

        let c_turn = GenCounters::default();
        let mut wk = make_worker_with(
            &cfg,
            0,
            true,
            true,
            0,
            &dir.join("t1"),
            &dir.join("t2"),
            &c_turn,
        );
        wk.record_turn_skip_ex(&mut t1, None, false).unwrap();
        assert_eq!(c_turn.turns.load(Relaxed), 1);
        assert_eq!(c_turn.t1_interior_records.load(Relaxed), 2);
        assert_eq!(c_turn.t1_records.load(Relaxed), 3);
        assert_eq!(t1_quota_progress(&cfg, &c_turn), 1);

        // 3. `rooted_phase_with` scales `want` by root turns (`t1_records - t1_interior_records = 1`),
        //    NOT total `t1_records = 3`! Queue 5 identical rooted items and confirm <= 1 searched.
        let q = Mutex::new(vec![RootedGroup {
            start: st,
            keys: vec![
                (Key::default(), None, None, None, None),
                (Key::default(), None, None, None, None),
                (Key::default(), None, None, None, None),
                (Key::default(), None, None, None, None),
                (Key::default(), None, None, None, None),
            ],
            stages: vec![Stage::Fates; 5],
            trunk: None,
            witness: None,
        }]);
        rooted_phase_with(
            &cfg,
            3,
            true,
            true,
            Arc::new(SpellHashEval),
            &c_turn,
            &q,
            &dir.join("t1"),
            &dir.join("t2"),
        )
        .unwrap();
        assert_eq!(
            c_turn.rooted_done.load(Relaxed),
            1,
            "rooted_per_t1 must scale on real root turns (1), not root + interior (3)"
        );

        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn w48_live_spell_tier1_search_harvests_clean_interior_records() {
        let dir = w48_tmp_dir("live_search");
        let mut cfg = base_cfg(dir.clone());
        cfg.arb_roster = true;
        cfg.spells_wave = 6;
        cfg.lview = true;
        cfg.t1_min_visits = 2;
        cfg.t1 = T1Params {
            c_puct: 1.0,
            c_ch1: 3.5,
            alpha_ch1: 0.5,
            c_ch: 1.0,
            alpha_ch: 0.5,
            chance_merge: true,
            backup_p: 16.0,
            pw_c: 4.0,
            pw_alpha: 0.5,
            pw_c_deep: 2.0,
            early_widen_stop: true,
            ..T1Params::default()
        };

        // 1. Live Wave-6 normal turn search (`N1 = 80` with `pw_c = 4` concentrates visits into RootWorld).
        let mut base = MinionsState::with_map_and_bid(3, 0, 0).with_spells_wave6(0x4800_0005);
        base.turn_cap = MAX_TURNS;
        base.prime_nw_hist();
        let mut t1 = Tier1::new(StepState::begin(&base, 0x4800_0005), cfg.t1.clone());
        t1.run(&SpellHashEval, 80).unwrap();

        let c = GenCounters::default();
        let t1_dir = dir.join("t1");
        let mut wk = make_worker_with(&cfg, 0, true, true, 0, &t1_dir, &dir.join("t2"), &c);
        wk.record_turn_skip_ex(&mut t1, None, false).unwrap();

        // 2. Live Wave-6 `Stage::PickNecro` search -> harvests pre-chance Hero Turn-0 nodes!
        let mut pn = MinionsState::with_map_and_bid(3, 0, 0)
            .with_necros([NECRO_BASIC, NECRO_BASIC])
            .with_spells_wave6(0x4800_0006);
        pn.points_to_win = 2;
        pn.adv_necro_sel = true;
        pn.necro_pick_pending = [true, true];
        pn.spawn_locked = true;
        pn.turn_cap = MAX_TURNS;
        pn.prime_nw_hist();
        let pn_st = StepState::begin(&pn, 0x4800_0006);
        assert_eq!(pn_st.stage, Stage::PickNecro);
        let mut t1_pn = Tier1::new(pn_st, cfg.t1.clone());
        t1_pn.run(&SpellHashEval, 64).unwrap();
        wk.record_turn_skip_ex(&mut t1_pn, None, false).unwrap();

        wk.t1w.flush().unwrap();

        assert_eq!(c.turns.load(Relaxed), 2);
        assert_eq!(t1_quota_progress(&cfg, &c), 2);
        let n_int = c.t1_interior_records.load(Relaxed);
        assert!(
            n_int >= 2,
            "expected live spell searches to harvest >= 2 interior records (got {n_int})"
        );
        assert_eq!(c.t1_records.load(Relaxed), 2 + n_int);

        // Only interior records were written directly to `t1w` (roots remain in `lv_t1_pending`!).
        let recs = read_msta_v2_records(&t1_dir);
        assert_eq!(recs.len() as u64, n_int);
        for (vis, _turn, outcome, target, prior) in recs {
            assert!(vis >= cfg.t1_min_visits as u16);
            assert_eq!(outcome, 0);
            assert_eq!(prior, 0.0);
            assert!(target.is_finite() && (0.0..=1.0).contains(&target));
        }

        let _ = remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod a5_t1_harvest_latgen_tests {
    use std::env::temp_dir;
    use std::fs::{create_dir_all, read as fs_read, read_dir, remove_dir_all};
    use std::path::{Path, PathBuf};
    use std::process::id as process_id;
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::Mutex;

    use crate::game::{encode_cell, match_equity_slope, MinionsState, PHASE_ATTACK};
    use crate::lattice::{
        ExpandOut, Kind, Lattice, NONE, T1_CS_MIN_KID_VISITS, T1_JOINT_DEFAULT_EB_N0,
    };
    use crate::map::{idx, NUM_CELLS};
    use crate::spells::{SpellId, SpellState, FULL_46_SPELL_MASK, NUM_SPELLS};
    use crate::steps::{
        Stage, StepState, CS_DONE_CHOICE, END_DUR_DONE_CHOICE, PCB_DONE_CHOICE,
        SETTLE_PICK_OFFER_CHOICE,
    };
    use crate::tier1::{ChanceKind, SmallLog, T1Params, Tier1};
    use crate::turn::TARGET_STAY;
    use crate::units::{Unit, NECRO_BASIC, NUM_BUYABLE};

    use super::tests::base_cfg;
    use super::{
        extract_t1_root_turns, make_worker_with, DecidedState, GenCounters, RootedGroup, Task,
    };

    fn a5_tmp_dir(tag: &str) -> PathBuf {
        let dir = temp_dir().join(format!("minions_a5_{tag}_{}", process_id()));
        let _ = remove_dir_all(&dir);
        create_dir_all(&dir).unwrap();
        dir
    }

    fn expand_uniform(lat: &mut Lattice, u: u32) {
        if lat.nodes[u as usize].kind != Kind::Inner {
            return;
        }
        if !lat.nodes[u as usize].prepared {
            assert!(lat.prepare_for_test(u).unwrap());
        }
        if !lat.nodes[u as usize].expanded {
            let nk = lat.nodes[u as usize].kids.len();
            lat.feed_expand(
                u,
                &ExpandOut {
                    logits: vec![0.0; nk],
                    values: vec![0.5; nk],
                    value: 0.5,
                    energy: 0.0,
                    trunk: None,
                },
            );
        }
    }

    fn walk_to_s3_offer_sinks(lat: &mut Lattice, start: u32) -> (u32, u32, u32) {
        let mut cur = start;
        let mut u_offer = None;
        for _ in 0..32 {
            if lat.nodes[cur as usize].kind == Kind::Sink {
                break;
            }
            expand_uniform(lat, cur);
            let stg = lat.nodes[cur as usize].stage;
            if stg == Stage::CardSettlement
                && lat.nodes[cur as usize]
                    .kids
                    .iter()
                    .any(|k| !k.dead && k.choice == SETTLE_PICK_OFFER_CHOICE)
            {
                u_offer = Some(cur);
                break;
            }
            let ki = match stg {
                Stage::EndDurations => lat.nodes[cur as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead && k.choice == END_DUR_DONE_CHOICE)
                    .unwrap(),
                _ => lat.nodes[cur as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead)
                    .unwrap(),
            };
            cur = lat.child(cur, ki).unwrap();
        }
        let u_offer = u_offer.expect("must reach S3_OFFER CardSettlement node");
        let k_mw = lat.nodes[u_offer as usize]
            .kids
            .iter()
            .position(|k| {
                !k.dead && k.choice == SETTLE_PICK_OFFER_CHOICE && k.cell == SpellId::ManaWell as u8
            })
            .expect("PickOffer(ManaWell)");
        let k_dr = lat.nodes[u_offer as usize]
            .kids
            .iter()
            .position(|k| {
                !k.dead && k.choice == SETTLE_PICK_OFFER_CHOICE && k.cell == SpellId::Drain as u8
            })
            .expect("PickOffer(Drain)");
        let sink_mw = lat.child(u_offer, k_mw).unwrap();
        let sink_dr = lat.child(u_offer, k_dr).unwrap();
        (u_offer, sink_mw, sink_dr)
    }

    fn build_ed_cs_board() -> (MinionsState, StepState, Lattice, u32, u32, u32, [u32; 4]) {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.turn = 4;
        s.spawn_locked = true;
        s.money = [0, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.cells[idx(1, 1) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(2, 1) as usize] = encode_cell(0, Unit::ZOMBIE);
        s.cells[idx(7, 7) as usize] = encode_cell(1, Unit::NECROMANCER);
        let mut sp = SpellState::empty_hands(FULL_46_SPELL_MASK, true, 0xA502_0001);
        sp.mana = 2;
        {
            let c = sp.cold_mut();
            c.hands[0] = [0; NUM_SPELLS];
            c.hands[0][SpellId::Shield.index()] = 1;
            c.offered = Some((SpellId::ManaWell, SpellId::Drain));
        }
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));
        s.prime_nw_hist();

        let start = StepState::begin(&s, 0xA502_0002);
        let mut lat = Lattice::new(start.clone()).unwrap();
        let mut cur = 0u32;
        let mut u_ed = None;
        for _ in 0..32 {
            expand_uniform(&mut lat, cur);
            let stg = lat.nodes[cur as usize].stage;
            if stg == Stage::EndDurations {
                u_ed = Some(cur);
                break;
            }
            let ki = match stg {
                Stage::Fates => lat.nodes[cur as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead && k.choice == TARGET_STAY)
                    .unwrap(),
                Stage::CombatSpells => lat.nodes[cur as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead && k.choice == CS_DONE_CHOICE)
                    .unwrap(),
                Stage::PostCombatBoard => lat.nodes[cur as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead && k.choice == PCB_DONE_CHOICE)
                    .or_else(|| lat.nodes[cur as usize].kids.iter().position(|k| !k.dead))
                    .unwrap(),
                _ => lat.nodes[cur as usize]
                    .kids
                    .iter()
                    .position(|k| !k.dead)
                    .unwrap(),
            };
            cur = lat.child(cur, ki).unwrap();
        }
        let u_ed = u_ed.expect("must reach Stage::EndDurations");
        let k_shield = lat.nodes[u_ed as usize]
            .kids
            .iter()
            .position(|k| !k.dead && k.choice != END_DUR_DONE_CHOICE)
            .expect("Shield kid");
        let k_done = lat.nodes[u_ed as usize]
            .kids
            .iter()
            .position(|k| !k.dead && k.choice == END_DUR_DONE_CHOICE)
            .expect("Done kid");
        let after_shield = lat.child(u_ed, k_shield).unwrap();
        let after_done = lat.child(u_ed, k_done).unwrap();
        let (u_cs_shield, s_sh_mw, s_sh_dr) = walk_to_s3_offer_sinks(&mut lat, after_shield);
        let (u_cs_done, s_dn_mw, s_dn_dr) = walk_to_s3_offer_sinks(&mut lat, after_done);
        (
            s,
            start,
            lat,
            u_ed,
            u_cs_shield,
            u_cs_done,
            [s_sh_mw, s_sh_dr, s_dn_mw, s_dn_dr],
        )
    }

    fn read_bin_and_kids(dir: &Path) -> (Vec<u8>, Vec<u8>) {
        let bin_path = read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .find(|p| p.extension().is_some_and(|e| e == "bin"))
            .expect("chunk .bin must exist");
        let bin_raw = fs_read(&bin_path).unwrap();
        let kids_raw = fs_read(bin_path.with_extension("kids")).unwrap();
        (bin_raw, kids_raw)
    }

    fn parse_mltk(kids_raw: &[u8]) -> Vec<(u8, u8, f32, f32)> {
        assert_eq!(&kids_raw[0..4], b"MLTK");
        let count = u32::from_le_bytes(kids_raw[8..12].try_into().unwrap()) as usize;
        let rec_bytes = u32::from_le_bytes(kids_raw[12..16].try_into().unwrap()) as usize;
        assert_eq!(rec_bytes, 12);
        assert_eq!(kids_raw.len(), 16 + count * 12);
        let mut out = Vec::with_capacity(count);
        for chunk in kids_raw[16..].chunks_exact(12) {
            let cell = chunk[0];
            let slot = chunk[1];
            let wt = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let q = f32::from_le_bytes(chunk[8..12].try_into().unwrap());
            out.push((cell, slot, wt, q));
        }
        out
    }

    #[test]
    fn a5_extract_t1_root_turns_ply2_excludes_1ply_and_weights_by_done_n_minus_1() {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.turn = 4;
        s.prime_nw_hist();
        let start = StepState::begin(&s, 0xA503_0001);
        let mut t1 = Tier1::new(start, T1Params::default());

        // Child 1 (`RootWorld`, sink=10):
        //   - w1: done_n=1 (1-ply blind outlier Hero Q=0.95) -> MUST BE EXCLUDED
        //   - w2: n=2, inflight=1 -> done_n=1 (1-ply blind!) -> MUST BE EXCLUDED
        //   - w3: done_n=3 (weight 2), opp Q=0.40 -> Hero Q=0.60
        //   - w4: done_n=2 (weight 1), opp Q=0.70 -> Hero Q=0.30
        //   => ply2_n = 2 + 1 = 3, q_ply2 = (2*0.60 + 1*0.30) / 3 = 0.50.
        let mut c1 = t1.nodes[0].clone_state_as_child(0, 0, 0);
        c1.sink = 10;
        c1.same_side = true;
        c1.is_chance = true;
        c1.chance_kind = ChanceKind::RootWorld;
        c1.n = 7;
        c1.w = 5.6; // done_q = 0.80 (inflated by 1-ply worlds)
        let c1_id = t1.nodes.len() as u32;
        t1.nodes.push(c1);
        t1.nodes[0].children.push(c1_id);

        let push_world = |t1: &mut Tier1, parent: u32, n: u32, inflight: u32, opp_q: f64| {
            let mut w = t1.nodes[0].clone_state_as_child(parent, 0, 0);
            w.same_side = false;
            w.n = n;
            w.inflight = inflight;
            // Virtual loss adds +1 per inflight on `same_side = false` nodes.
            let done_n = n.saturating_sub(inflight);
            // Set creation log[0] to a distinct blind 1-ply value (`0.90`) and the remaining
            // `done_n - 1` visits to `opp_q` so stripping `log[0]` recovers exact `opp_q`!
            let own_1ply = 0.90f32;
            w.log = SmallLog::single((1, own_1ply));
            w.w = if done_n <= 1 {
                f64::from(done_n) * opp_q + f64::from(inflight)
            } else {
                f64::from(own_1ply) + f64::from(done_n - 1) * opp_q + f64::from(inflight)
            };
            let wid = t1.nodes.len() as u32;
            t1.nodes.push(w);
            t1.nodes[parent as usize].children.push(wid);
        };
        push_world(&mut t1, c1_id, 1, 0, 0.05); // done_n=1 -> excluded
        push_world(&mut t1, c1_id, 2, 1, 0.05); // done_n=1 -> excluded
        push_world(&mut t1, c1_id, 3, 0, 0.40); // weight 2, Hero Q=0.60
        push_world(&mut t1, c1_id, 2, 0, 0.70); // weight 1, Hero Q=0.30

        // Child 2 (`RootWorld`, sink=11): 6 worlds all with done_n=1 -> ply2_n=0 (excluded in ply2, included in done_n!).
        let mut c2 = t1.nodes[0].clone_state_as_child(0, 0, 0);
        c2.sink = 11;
        c2.same_side = true;
        c2.is_chance = true;
        c2.chance_kind = ChanceKind::RootWorld;
        c2.n = 6;
        c2.w = 3.0;
        let c2_id = t1.nodes.len() as u32;
        t1.nodes.push(c2);
        t1.nodes[0].children.push(c2_id);
        for _ in 0..6 {
            push_world(&mut t1, c2_id, 1, 0, 0.50);
        }

        // Child 3 (`RootWorld`, sink=12): 1 world with done_n=2 (weight 1) + 4 worlds done_n=1 -> ply2_n=1 < 2 (excluded!).
        let mut c3 = t1.nodes[0].clone_state_as_child(0, 0, 0);
        c3.sink = 12;
        c3.same_side = true;
        c3.is_chance = true;
        c3.chance_kind = ChanceKind::RootWorld;
        c3.n = 6;
        c3.w = 3.6;
        let c3_id = t1.nodes.len() as u32;
        t1.nodes.push(c3);
        t1.nodes[0].children.push(c3_id);
        push_world(&mut t1, c3_id, 2, 0, 0.25);
        for _ in 0..4 {
            push_world(&mut t1, c3_id, 1, 0, 0.50);
        }

        // Child 4 (`ChanceKind::None`, sink=13): non-RootWorld fallback -> preserved in BOTH modes!
        let mut c4 = t1.nodes[0].clone_state_as_child(0, 0, 0);
        c4.sink = 13;
        c4.same_side = false;
        c4.chance_kind = ChanceKind::None;
        c4.n = 8;
        c4.w = 2.4; // opp Q=0.30 -> Hero Q=0.70
        let c4_id = t1.nodes.len() as u32;
        t1.nodes.push(c4);
        t1.nodes[0].children.push(c4_id);

        // Child 5 (`ChanceKind::LegacyFixedK`, sink=14): non-RootWorld fallback -> preserved in BOTH modes!
        let mut c5 = t1.nodes[0].clone_state_as_child(0, 0, 0);
        c5.sink = 14;
        c5.same_side = true;
        c5.is_chance = true;
        c5.chance_kind = ChanceKind::LegacyFixedK;
        c5.n = 6;
        c5.w = 3.6; // Hero Q=0.60
        let c5_id = t1.nodes.len() as u32;
        t1.nodes.push(c5);
        t1.nodes[0].children.push(c5_id);

        let ply2 = extract_t1_root_turns(&t1, true, T1_CS_MIN_KID_VISITS);
        assert_eq!(ply2.len(), 3, "expected c1 (ply2=3), c4 (fallback), c5 (fallback); got {ply2:?}");
        assert_eq!(ply2[0].0, 10);
        assert_eq!(ply2[0].1, 3);
        assert!((ply2[0].2 - 0.50).abs() < 1e-6, "expected exact weighted q_ply2=0.50, got {}", ply2[0].2);
        assert_eq!(ply2[1].0, 13);
        assert_eq!(ply2[1].1, 8);
        assert!((ply2[1].2 - 0.70).abs() < 1e-12);
        assert_eq!(ply2[2].0, 14);
        assert_eq!(ply2[2].1, 6);
        assert!((ply2[2].2 - 0.60).abs() < 1e-12);

        let legacy_done = extract_t1_root_turns(&t1, false, T1_CS_MIN_KID_VISITS);
        assert_eq!(legacy_done.len(), 5, "done_n>=2 mode must include all 5 root children");
        assert_eq!(legacy_done[0].1, 7);
        assert!((legacy_done[0].2 - 0.80).abs() < 1e-12);
    }

    #[test]
    fn a5_telemetry_t2j_zero_change_to_live_t2_and_phase1b_live_switch() {
        let run_case = |tag: &str, t1_joint_telemetry: bool, t1_cs_ply2_eb: bool| {
            let (s, start, mut lat, u_ed, u_cs_shield, u_cs_done, sinks) = build_ed_cs_board();
            let [s_sh_mw, s_sh_dr, s_dn_mw, s_dn_dr] = sinks;
            let dir = a5_tmp_dir(tag);
            let mut cfg = base_cfg(dir.clone());
            cfg.rooted_frac = 1.0;
            cfg.rooted.skip_forced = true;
            cfg.rooted.tau = 0.05;
            cfg.arb_roster = true;
            cfg.spells_wave = 6;
            cfg.t1_card_settle_t2 = true;
            cfg.t1_joint_telemetry = t1_joint_telemetry;
            cfg.t1_cs_ply2_eb = t1_cs_ply2_eb;
            cfg.t1_cs_eb_n0 = T1_JOINT_DEFAULT_EB_N0;
            cfg.n1 = 60;
            cfg.t1 = T1Params {
                quick: false,
                ..Default::default()
            };

            let mut t1 = Tier1::new(start, cfg.t1.clone());
            for &sk in &sinks {
                lat.ensure_state(sk);
            }
            let st_sinks: Vec<StepState> = sinks
                .iter()
                .map(|&sk| lat.nodes[sk as usize].state().clone())
                .collect();

            // Evict state on EndDurations & CardSettlement nodes to verify LATTICE_EVICT=3 safety.
            let _ = lat.evict_state_for_test(u_ed);
            let _ = lat.evict_state_for_test(u_cs_shield);
            let _ = lat.evict_state_for_test(u_cs_done);
            assert!(!lat.has_state_for_test(u_ed));
            assert!(!lat.has_state_for_test(u_cs_shield));
            assert!(!lat.has_state_for_test(u_cs_done));

            t1.nodes[0].n = 60;
            t1.nodes[0].w = 30.0;
            t1.nodes[0].lattice = Some(Box::new(lat));

            // Helper to attach a `RootWorld` root child with 1-ply blind worlds + searched Ply-2 worlds.
            let attach_rw = |t1: &mut Tier1,
                             sink: u32,
                             st: StepState,
                             cn_done_q: f64,
                             blind_1ply_n: u32,
                             ply2_worlds: &[(u32, f64)]| {
                let mut cn = t1.nodes[0].clone_state_as_child(0, 0, 0);
                cn.state = st.into();
                cn.sink = sink;
                cn.same_side = true;
                cn.is_chance = true;
                cn.chance_kind = ChanceKind::RootWorld;
                let total_n = blind_1ply_n + ply2_worlds.iter().map(|&(n, _)| n).sum::<u32>();
                cn.n = total_n;
                cn.w = f64::from(total_n) * cn_done_q;
                let cid = t1.nodes.len() as u32;
                t1.nodes.push(cn);
                t1.nodes[0].children.push(cid);
                for _ in 0..blind_1ply_n {
                    let mut w = t1.nodes[0].clone_state_as_child(cid, 0, 0);
                    w.same_side = false;
                    w.n = 1;
                    w.w = 0.05; // 1-ply blind outlier Hero Q=0.95 (excluded under ply2!)
                    let wid = t1.nodes.len() as u32;
                    t1.nodes.push(w);
                    t1.nodes[cid as usize].children.push(wid);
                }
                for &(wn, hero_q) in ply2_worlds {
                    let mut w = t1.nodes[0].clone_state_as_child(cid, 0, 0);
                    w.same_side = false;
                    w.n = wn;
                    let opp_q = 1.0 - hero_q;
                    w.log = SmallLog::single((1, opp_q as f32));
                    w.w = f64::from(wn) * opp_q;
                    let wid = t1.nodes.len() as u32;
                    t1.nodes.push(w);
                    t1.nodes[cid as usize].children.push(wid);
                }
            };

            // Shield branch:
            //   - s_sh_mw: ply2_n = (5-1) + (5-1) = 8, Hero Q_ply2 = 0.75 (legacy done_n=14, done_q=0.82)
            //   - s_sh_dr: ply2_n = (5-1) + (5-1) = 8, Hero Q_ply2 = 0.35 (legacy done_n=14, done_q=0.45)
            // Done branch:
            //   - s_dn_mw: ply2_n = (3-1) = 2, Hero Q_ply2 = 0.80 (low-visit EB test! legacy done_n=8, done_q=0.90)
            //   - s_dn_dr: ply2_n = (11-1)+(11-1) = 20, Hero Q_ply2 = 0.50 (legacy done_n=24, done_q=0.52)
            attach_rw(&mut t1, s_sh_mw, st_sinks[0].clone(), 0.82, 4, &[(5, 0.75), (5, 0.75)]);
            attach_rw(&mut t1, s_sh_dr, st_sinks[1].clone(), 0.45, 4, &[(5, 0.35), (5, 0.35)]);
            attach_rw(&mut t1, s_dn_mw, st_sinks[2].clone(), 0.90, 5, &[(3, 0.80)]);
            attach_rw(&mut t1, s_dn_dr, st_sinks[3].clone(), 0.52, 2, &[(11, 0.50), (11, 0.50)]);

            let rooted_q: Mutex<Vec<RootedGroup>> = Mutex::new(Vec::new());
            let c_cnt = GenCounters::default();
            let t1_dir = dir.join("t1");
            let t2_dir = dir.join("t2");
            create_dir_all(&t1_dir).unwrap();
            create_dir_all(&t2_dir).unwrap();
            if t1_joint_telemetry {
                create_dir_all(dir.join("t2j")).unwrap();
            }
            let mut wk = make_worker_with(&cfg, 0, true, true, 0, &t1_dir, &t2_dir, &c_cnt);
            wk.rooted_q = Some(&rooted_q);
            let mut task = Task::Search {
                t1,
                real_state: Some(s.clone()),
                started: cfg.n1,
                vis: Vec::new(),
                step: 0,
                recorded: NONE,
                cur: 0,
                trail: Vec::new(),
                rank: None,
                full_turn: true,
                decided: DecidedState::Pending,
            };
            let _ = wk.advance(&mut task).unwrap();
            wk.t2w.flush().unwrap();
            if let Some(w) = wk.t2j.as_mut() {
                w.flush().unwrap();
            }
            let (t2_bin, t2_kids) = read_bin_and_kids(&t2_dir);
            let t2j_exists = dir.join("t2j").exists();
            let t2j_data = if t2j_exists {
                Some(read_bin_and_kids(&dir.join("t2j")))
            } else {
                None
            };
            let t2_cnt = c_cnt.t2_records.load(Relaxed);
            let cs_cnt = c_cnt.t1_cs_t2_records.load(Relaxed);
            let (turns_checked, t2j_written, ed_done_recs, ed_ply2_recs, cs_done_recs, cs_ply2_recs) = {
                let telem = c_cnt.t1_joint_telem.lock().unwrap();
                (
                    telem.turns_checked,
                    telem.t2j_written,
                    telem.ed_done.records,
                    telem.ed_ply2.records,
                    telem.cs_done.records,
                    telem.cs_ply2.records,
                )
            };
            let _ = remove_dir_all(&dir);
            (
                t2_bin,
                t2_kids,
                t2j_exists,
                t2j_data,
                t2_cnt,
                cs_cnt,
                turns_checked,
                t2j_written,
                ed_done_recs,
                ed_ply2_recs,
                cs_done_recs,
                cs_ply2_recs,
                match_equity_slope(s.scores, s.points_to_win),
            )
        };

        // Run A: both flags off (default).
        let a = run_case("off", false, false);
        assert!(!a.2, "t2j/ must not exist when --t1-joint-telemetry is off");
        assert_eq!(a.4, 2);
        assert_eq!(a.5, 2);
        assert_eq!(a.6, 0);

        // Run B: Phase 1a `--t1-joint-telemetry` ON, `--t1-cs-ply2-eb` OFF -> ZERO change to live `t2/`!
        let b = run_case("telem", true, false);
        assert_eq!(b.0, a.0, "live t2/ .bin MUST be 100% bit-identical with --t1-joint-telemetry");
        assert_eq!(b.1, a.1, "live t2/ .kids MUST be 100% bit-identical with --t1-joint-telemetry");
        assert_eq!(b.4, a.4);
        assert_eq!(b.5, a.5);
        assert!(b.2, "t2j/ must exist when --t1-joint-telemetry is on");
        assert_eq!(b.6, 1, "turns_checked must be 1");
        assert_eq!(b.8, 1, "ed_done must yield 1 EndDurations record");
        assert_eq!(b.9, 1, "ed_ply2 must yield 1 EndDurations record");
        assert_eq!(b.10, 2, "cs_done must yield 2 CardSettlement records");
        assert_eq!(b.11, 2, "cs_ply2 must yield 2 CardSettlement records");
        assert_eq!(b.7, 3, "t2j_written must be 1 EndDurations + 2 CardSettlement = 3 records");

        let (t2j_bin, t2j_kids) = b.3.expect("t2j binary chunks");
        assert_eq!(&t2j_bin[0..4], b"MLA2");
        let t2j_count = u32::from_le_bytes(t2j_bin[8..12].try_into().unwrap());
        let t2j_rec_bytes = u32::from_le_bytes(t2j_bin[12..16].try_into().unwrap()) as usize;
        assert_eq!(t2j_count, 3);
        let stages: Vec<u8> = (0..3)
            .map(|i| t2j_bin[16 + i * t2j_rec_bytes + 3])
            .collect();
        assert_eq!(stages, vec![4, 5, 5], "t2j/ must contain 1 EndDurations (4) + 2 CardSettlement (5)");
        let parsed_t2j_kids = parse_mltk(&t2j_kids);
        assert_eq!(parsed_t2j_kids.len(), 6);

        // Run C: Phase 1b `--t1-cs-ply2-eb` ON -> live `t2/` switches to ply2_n>=2 + mean=true + EB n0=8!
        let c = run_case("phase1b", false, true);
        assert!(!c.2, "t2j/ must not exist when --t1-joint-telemetry is off");
        assert_eq!(c.4, 2);
        assert_eq!(c.5, 2);
        assert_ne!(c.1, a.1, "live t2/ .kids must reflect ply2_n>=2 + EB n0=8 when --t1-cs-ply2-eb is on");
        let kids_c = parse_mltk(&c.1);
        assert_eq!(kids_c.len(), 4);
        // Find the Done-branch CardSettlement pair (q = 0.80 vs 0.50, ply2_n = 2 vs 20) and verify
        // unshrunk MLTK q AND exact EB n0=8 wt!
        let mw_dn = kids_c
            .iter()
            .find(|&&(cell, _, _, q)| cell == SpellId::ManaWell as u8 && (q - 0.80).abs() < 1e-5)
            .expect("Done-branch ManaWell kid with unshrunk ply2 q=0.80 (not legacy done_q=0.90!)");
        let dr_dn = kids_c
            .iter()
            .find(|&&(cell, _, _, q)| cell == SpellId::Drain as u8 && (q - 0.50).abs() < 1e-5)
            .expect("Done-branch Drain kid with unshrunk ply2 q=0.50 (not legacy done_q=0.52!)");
        let eff_tau = 0.05 * c.12;
        let q_bar = (2.0 * 0.80 + 20.0 * 0.50) / 22.0;
        let hat_mw = q_bar + (2.0 / 10.0) * (0.80 - q_bar);
        let hat_dr = q_bar + (20.0 / 28.0) * (0.50 - q_bar);
        let exp_dr_wt = ((hat_dr - hat_mw) / eff_tau).exp();
        assert!((mw_dn.2 - 1.0).abs() < 1e-6);
        assert!(
            (f64::from(dr_dn.2) - exp_dr_wt).abs() < 1e-5,
            "Phase 1b live t2/ MLTK wt mismatch: got {}, expected {}",
            dr_dn.2,
            exp_dr_wt
        );
    }

    #[test]
    fn a5_ply2_strips_blind_1ply_creation_sample_under_bp16_and_bp0() {
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_BASIC]);
        s.turn = 4;
        s.prime_nw_hist();
        let start = StepState::begin(&s, 0xA504_0001);

        // Test BOTH `backup_p = 16.0` (live production power-mean where blind `own = 0.80`
        // would otherwise dominate `wn.pm`) AND `backup_p = 0.0` (arithmetic mean where
        // `done_n = 2` would otherwise be 50% blind `own`).
        for backup_p in [16.0f64, 0.0f64] {
            let params = T1Params {
                backup_p,
                backup_p_deep: -1.0,
                ..T1Params::default()
            };
            let mut t1 = Tier1::new(start.clone(), params);

            // RootWorld chance node (sink=20) with 2 searched worlds:
            //   - w_a (`done_n = 2`, weight `1`): blind creation value `own = 0.80` (Hero `0.20`),
            //     contaminated `wn.pm = Some(0.766)` (what `power_mean` with `own^16` produces!),
            //     and 1 Ply-2 reply child `rc_a` (`n = 1`, `same_side = false`, Hero `v = 0.70`,
            //     so `rc_a.done_q_for_parent()` in Opponent POV = `0.30`).
            //   - w_b (`done_n = 3`, weight `2`): blind creation value `own = 0.80` (Hero `0.20`),
            //     NO reply children (`wn.children.is_empty()`), `log[0] = (1, 0.80)`,
            //     `w = 0.80 + 2 * 0.30 = 1.40` (fallback strips `own = 0.80` -> Opponent `0.30` -> Hero `0.70`).
            let mut cn = t1.nodes[0].clone_state_as_child(0, 0, 0);
            cn.sink = 20;
            cn.same_side = true;
            cn.is_chance = true;
            cn.chance_kind = ChanceKind::RootWorld;
            cn.n = 5;
            cn.w = 1.8;
            let cn_id = t1.nodes.len() as u32;
            t1.nodes.push(cn);
            t1.nodes[0].children.push(cn_id);

            // World A: with real Ply-2 reply child (`rc_a`), contaminated `pm` and `w` from blind `own=0.80`.
            let mut w_a = t1.nodes[0].clone_state_as_child(cn_id, 0, 0);
            w_a.same_side = false;
            w_a.n = 2;
            w_a.w = 0.80 + 0.30; // naive mean = 0.55 (Hero 0.45)
            w_a.log = SmallLog::single((1, 0.80));
            w_a.log.push((2, 0.30));
            if backup_p > 0.0 {
                // Exact power_mean(own=0.80, child=0.30, p=16) ≈ 0.7662 (Hero 0.2338 — 83% blind leak!).
                let sx = 0.80f64.powi(16) + 0.30f64.powi(16);
                w_a.pm = Some((sx / 2.0).powf(1.0 / 16.0));
            }
            let wa_id = t1.nodes.len() as u32;
            t1.nodes.push(w_a);
            t1.nodes[cn_id as usize].children.push(wa_id);

            let mut rc_a = t1.nodes[0].clone_state_as_child(wa_id, 0, 0);
            rc_a.same_side = false; // Hero mover (opposite of Opponent `w_a`)
            rc_a.n = 1;
            rc_a.w = 0.70; // Hero Q = 0.70 -> Opponent `done_q_for_parent()` = 0.30
            rc_a.log = SmallLog::single((2, 0.70));
            let rca_id = t1.nodes.len() as u32;
            t1.nodes.push(rc_a);
            t1.nodes[wa_id as usize].children.push(rca_id);

            // World B: fallback path (`children` empty, `log[0] = 0.80` stripped from `w_done`).
            let mut w_b = t1.nodes[0].clone_state_as_child(cn_id, 0, 0);
            w_b.same_side = false;
            w_b.n = 3;
            w_b.w = 0.80 + 0.30 + 0.30; // naive mean = 0.4667 (Hero 0.5333)
            w_b.log = SmallLog::single((1, 0.80));
            w_b.log.push((3, 0.30));
            w_b.log.push((4, 0.30));
            let wb_id = t1.nodes.len() as u32;
            t1.nodes.push(w_b);
            t1.nodes[cn_id as usize].children.push(wb_id);

            let turns = extract_t1_root_turns(&t1, true, T1_CS_MIN_KID_VISITS);
            assert_eq!(turns.len(), 1);
            assert_eq!(turns[0].0, 20);
            assert_eq!(turns[0].1, 3, "ply2_n must be (2-1) + (3-1) = 3");
            assert!(
                (turns[0].2 - 0.70).abs() < 1e-6,
                "backup_p={backup_p}: expected exact pure Ply-2 Hero Q=0.70 (0% 1-ply leak), got {}",
                turns[0].2
            );
        }
    }
}
