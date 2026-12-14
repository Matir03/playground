//! The turn-lattice nets under ONNX Runtime (TensorRT), from
//! `python/minions_lattice_learner.py`: `tier1.onnx` maps a turn start to
//! its tier-1 value and trunk image (fp16), `tier2.onnx` maps a trunk image,
//! a lattice node and the node's children (`cell * 37 + slot`) to the
//! children's prior logits and values and the node's value. The trunk runs
//! once per turn start: callers cache its image ([`crate::lattice::Trunk`])
//! and hand it back with every expansion of that turn's lattice; a request
//! without one gets its turn start run through tier 1 first, in the same
//! call.
//!
//! Workers queue their rows; `runners` threads, each with its own pair of
//! sessions, merge everything queued into one tier-1 and one tier-2 call.
//! A call costs ~1 ms of host overhead however small, so a runner can wait
//! for more rows (`LATTICE_MIN_ROWS`, `LATTICE_WAIT_US`).

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::env::{self, temp_dir, var as env_var};
use std::ffi::c_void;
use std::fmt::Debug;
use std::fs::{
    self, copy as copy_file, create_dir_all, read_dir, read_to_string, remove_dir_all,
    rename as rename_file,
};
use std::hash::{BuildHasher, Hash, Hasher};
use std::mem::{align_of, forget, size_of, size_of_val, swap};
use std::path::{Path, PathBuf};
use std::process::id as process_id;
use std::ptr::{copy_nonoverlapping, eq as ptr_eq, null_mut, write_bytes, NonNull};
use std::slice::{from_raw_parts, from_raw_parts_mut};
use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize, Ordering::AcqRel, Ordering::Acquire, Ordering::Relaxed,
    Ordering::Release,
};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::{scope as thread_scope, spawn, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, ensure, Error, Result};
use foldhash::fast::FixedState as FastFixedState;
use foldhash::quality::FixedState as QualityFixedState;
use half::f16;
use libloading::Library;
use ort::api as ort_api;
use ort::inputs as ort_inputs;
use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::session::{IoBinding, Session};
use ort::sys::OrtValue;
use ort::value::{
    DynValue, PrimitiveTensorElementType, Tensor, TensorElementType, TensorRef, ValueType,
};
use ort::{AsPointer, Error as OrtError};
use serde_json::{from_str, Value};

use crate::game::MinionsState;
use crate::latgen::t2_view;
use crate::lattice::{
    flip_applies, flip_arm, ExpandOut, ExpandReq, LatticeEval, Pending, Trunk, ValueOut,
};
#[cfg(test)]
use crate::lview::N_GLOBAL_SCALARS;
use crate::lview::{
    arb_node_inputs_with_base, net_slot_for, node_features_ver, node_features_with_base,
    precompute_arb_base, precompute_base, roster_static_of, roster_static_of_16,
    roster_static_of_20, roster_tbl_of, roster_tbl_of_16, roster_tbl_of_20, ArbBasePrecomp,
    ArbNodeInputs, ArbTurnInputs, BasePrecomp, D_UNIT_PAD_FULL, D_UNIT_SPELLS_FULL, EXILE_SLOT_ARB,
    MOVE_OFF, MOVE_SLOTS, NET_SLOTS, NET_SLOTS_ARB, NET_SLOTS_ARB_K104, NET_SLOTS_ARB_K67,
    NET_SLOTS_ARB_K73, NET_SLOTS_ARB_K98, NET_SLOTS_V46, N_GLOBAL_SCALARS_S18,
    N_GLOBAL_SCALARS_S22, N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50, ROSTER_STATIC_DIM,
    SPAWN_OFF, T0_CTX_DIM, T0_SLOT_DIM,
};
use crate::map::{N as MAPN, NO_CELL, NUM_CELLS as CELLS};
use crate::ort_net::{
    build as build_ort, build_trt_profile_int8_with_opts, build_trt_profile_stream_with_opts,
    trt_timing_cache_dir_for_arch, TrtBuildOpts,
};
use crate::spells::{
    ObservableSpellView, NUM_SPELLS, RDUR_CHANNELS, RSPELL_CHANNELS, WAVE2_SPELL_MASK,
};
use crate::steps::{
    Stage, StepState, View, MAX_ACTIVE, N_SCALARS, N_SCALARS_S16, SPARSE_DIM, SPARSE_PLANES,
};
use crate::turn::MOVE_DEST;
use crate::units::{
    NecroSpec, RosterRef, UnitDef, D_UNIT, D_UNIT_SPELLS, MAX_ROSTER_SLOTS, NECRO_BASIC,
    NUM_BUYABLE,
};

const DEFAULT_SPARSE_PLANES: usize = 25;
/// Legacy `arb24` unit stat vector width (`gen569` checkpoints before Track B).
const D_UNIT_LEGACY: usize = 13;
/// Padded per-slot unit stat vector width (`13|15 -> 16`) for 16-aligned FP16 TRT in `V3b`.
const D_UNIT_PAD: usize = 16;
/// Number of rows in `V3b`'s folded `ufinal48` lookup table (`0=empty, 1=Necro, 2=Zombie, 3..26=slots 0..23`).
const ARB_FINAL_LUT_ROWS: usize = 27;
/// Number of rows in `V3b`'s folded `ureinf48` matrix (`24 slots * 2 sides`).
const ARB_REINF_LUT_ROWS: usize = MAX_ROSTER_SLOTS * 2;
/// `MoveGather` bilinear dot-product scale (`dim^-0.5` for `dim = 16`).
const ARB_MV_SCALE: f32 = 0.25;
/// First `arb24` output slot backed by `SpawnGather` (`slot 42 = roster slot 0`).
const ARB_SPAWN_SLOT_START: usize = SPAWN_OFF + 2;
/// Exclusive upper bound of `SpawnGather` slots (`slot 66 = EXILE_SLOT_ARB`).
const ARB_SPAWN_SLOT_END: usize = ARB_SPAWN_SLOT_START + MAX_ROSTER_SLOTS;
/// Flattened `rspell`/`nspell` length per row (`4 * 46 = 184`).
const RSPELL_LEN: usize = RSPELL_CHANNELS * NUM_SPELLS;
/// Flattened `rdur`/`ndur`/`udur` length per row (`CELLS * 4`).
const RDUR_LEN: usize = CELLS * RDUR_CHANNELS;

#[inline]
const fn is_spells_model(n_scalars: usize) -> bool {
    n_scalars >= N_GLOBAL_SCALARS_S50
}

fn trt_cache_name(
    stem: &str,
    sparse_planes: usize,
    n_scalars: usize,
    lv_slots: usize,
) -> String {
    let p_part = if sparse_planes == DEFAULT_SPARSE_PLANES {
        String::new()
    } else {
        format!("_p{sparse_planes}")
    };
    let s_part = if n_scalars == N_SCALARS_S16 {
        String::new()
    } else {
        format!("_s{n_scalars}")
    };
    let k_part = if lv_slots == NET_SLOTS_V46 {
        String::new()
    } else {
        format!("_k{lv_slots}")
    };
    format!("{stem}{p_part}{s_part}{k_part}.trt_cache")
}

/// Default static TRT `tier2_energy.onnx` bucket row counts (`LATTICE_CG2E`).
const DEFAULT_CG2E_BUCKETS: [usize; 2] = [32, 64];

/// Padded unit stat width for folded T0/T2 export: `16` for legacy `d_unit <= 16`, `24` for Full-46 `d_unit > 16`.
#[inline]
const fn d_unit_pad_for(d_unit: usize) -> usize {
    debug_assert!(d_unit <= D_UNIT_PAD_FULL);
    if d_unit > D_UNIT_PAD {
        D_UNIT_PAD_FULL
    } else {
        D_UNIT_PAD
    }
}

/// Total `f16` elements per `HsCache` slot in coalesced `ut0_pack: f16[U, D]` for `d_unit`
/// (`75 * c_hs + 1200` when `d_unit <= 16`, `75 * c_hs + 1392` when `d_unit > 16`).
#[inline]
const fn ut0_pack_len_for(c_hs: usize, d_unit: usize) -> usize {
    (ARB_FINAL_LUT_ROWS + ARB_REINF_LUT_ROWS) * c_hs
        + MAX_ROSTER_SLOTS * (d_unit_pad_for(d_unit) + T0_SLOT_DIM + 2)
}

/// Legacy `ut0_pack_len` for `d_unit <= 16` (`75 * c_hs + 1200`).
#[inline]
#[cfg_attr(not(test), allow(dead_code))]
const fn ut0_pack_len(c_hs: usize) -> usize {
    ut0_pack_len_for(c_hs, D_UNIT)
}

/// Min-cost surrogate for decoupled `(rows, kids)` Tier-2 CUDA-graph bucket selection.
#[inline]
const fn t2_bucket_cost(rows: usize, kids: usize) -> usize {
    rows * 192 + kids
}

/// Quantization precision mode for `tier1.onnx` TensorRT engine & timing caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum T1Quant {
    Fp16,
    Int8,
    Fp8,
}

impl T1Quant {
    #[inline]
    const fn cache_suffix(self) -> &'static str {
        match self {
            T1Quant::Fp16 => "",
            T1Quant::Int8 => "_i8",
            T1Quant::Fp8 => "_f8",
        }
    }

    #[inline]
    const fn is_int8(self) -> bool {
        matches!(self, T1Quant::Int8)
    }
}

/// Append the precision suffix (`""`, `"_i8"`, or `"_f8"`) to a `tier1` TRT cache stem
/// so FP16, INT8, and FP8 TensorRT engines never collide on `.trt_cache`.
#[inline]
fn trt_t1_cache_stem(base: &str, quant: T1Quant) -> String {
    let suf = quant.cache_suffix();
    if suf.is_empty() {
        base.to_string()
    } else {
        format!("{base}{suf}")
    }
}

/// Compact per-architecture tag used to scope `trt_timing_cache/<arch_sig>/`
/// so TensorRT timing caches stay small (<1.5 MB) and never mix legacy tactics
/// or FP16/INT8/FP8 precision modes.
#[allow(clippy::too_many_arguments)]
fn trt_arch_sig_with_quant(
    sparse_planes: usize,
    n_scalars: usize,
    lv_slots: usize,
    arb_roster: bool,
    arb_folded: bool,
    arb_compact: bool,
    c_hs: usize,
    d_unit: usize,
    t1_quant: T1Quant,
) -> String {
    let d_part = if d_unit == D_UNIT_LEGACY {
        String::new()
    } else {
        format!("_d{d_unit}")
    };
    let q_part = t1_quant.cache_suffix();
    if arb_roster && arb_compact {
        format!("arbc{c_hs}_s{n_scalars}_k{lv_slots}{d_part}{q_part}")
    } else if arb_roster && arb_folded {
        format!("arbf{c_hs}_s{n_scalars}_k{lv_slots}{d_part}{q_part}")
    } else if arb_roster {
        format!("arb_s{n_scalars}_k{lv_slots}{d_part}{q_part}")
    } else {
        let p_part = if sparse_planes == DEFAULT_SPARSE_PLANES {
            String::new()
        } else {
            format!("_p{sparse_planes}")
        };
        let s_part = if n_scalars == N_SCALARS_S16 {
            String::new()
        } else {
            format!("_s{n_scalars}")
        };
        let k_part = if lv_slots == NET_SLOTS_V46 {
            String::new()
        } else {
            format!("_k{lv_slots}")
        };
        format!("classic{p_part}{s_part}{k_part}{q_part}")
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
fn trt_arch_sig_ext(
    sparse_planes: usize,
    n_scalars: usize,
    lv_slots: usize,
    arb_roster: bool,
    arb_folded: bool,
    arb_compact: bool,
    c_hs: usize,
    d_unit: usize,
    t1_int8: bool,
) -> String {
    trt_arch_sig_with_quant(
        sparse_planes,
        n_scalars,
        lv_slots,
        arb_roster,
        arb_folded,
        arb_compact,
        c_hs,
        d_unit,
        if t1_int8 { T1Quant::Int8 } else { T1Quant::Fp16 },
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
fn trt_arch_sig(
    sparse_planes: usize,
    n_scalars: usize,
    lv_slots: usize,
    arb_roster: bool,
    arb_folded: bool,
    c_hs: usize,
    d_unit: usize,
    t1_int8: bool,
) -> String {
    trt_arch_sig_ext(
        sparse_planes,
        n_scalars,
        lv_slots,
        arb_roster,
        arb_folded,
        false,
        c_hs,
        d_unit,
        t1_int8,
    )
}

#[allow(clippy::too_many_arguments)]
fn trt_cache_name_ext(
    stem: &str,
    sparse_planes: usize,
    n_scalars: usize,
    lv_slots: usize,
    arb_roster: bool,
    arb_folded: bool,
    arb_compact: bool,
    c_hs: usize,
    d_unit: usize,
) -> String {
    let d_part = if d_unit == D_UNIT_LEGACY {
        String::new()
    } else {
        format!("_d{d_unit}")
    };
    if arb_roster && arb_compact {
        format!("{stem}_arbc{c_hs}_s{n_scalars}_k{lv_slots}{d_part}.trt_cache")
    } else if arb_roster && arb_folded {
        format!("{stem}_arbf{c_hs}_s{n_scalars}_k{lv_slots}{d_part}.trt_cache")
    } else if arb_roster {
        format!("{stem}_arb_s{n_scalars}_k{lv_slots}{d_part}.trt_cache")
    } else {
        trt_cache_name(stem, sparse_planes, n_scalars, lv_slots)
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
fn trt_cache_name_with_folded(
    stem: &str,
    sparse_planes: usize,
    n_scalars: usize,
    lv_slots: usize,
    arb_roster: bool,
    arb_folded: bool,
    c_hs: usize,
    d_unit: usize,
) -> String {
    trt_cache_name_ext(
        stem,
        sparse_planes,
        n_scalars,
        lv_slots,
        arb_roster,
        arb_folded,
        false,
        c_hs,
        d_unit,
    )
}

#[cfg(test)]
fn trt_cache_name_with(
    stem: &str,
    sparse_planes: usize,
    n_scalars: usize,
    lv_slots: usize,
    arb_roster: bool,
) -> String {
    trt_cache_name_with_folded(
        stem,
        sparse_planes,
        n_scalars,
        lv_slots,
        arb_roster,
        false,
        0,
        D_UNIT_LEGACY,
    )
}

fn tier1_profile_str(b: usize, n_scalars: usize) -> String {
    format!("ridx:{b}x{MAX_ACTIVE},rscal:{b}x{n_scalars}")
}

fn tier1_profile_str_arb(
    b: usize,
    n_scalars: usize,
    d_unit: usize,
    per_side_necro: bool,
) -> String {
    let mut s = format!(
        "rboard:{b}x{CELLS},rterr:{b}x{CELLS},rscal:{b}x{n_scalars},\
         rreinf:{b}x{MAX_ROSTER_SLOTS}x2,rtbl:{b}x{MAX_ROSTER_SLOTS}x{d_unit},\
         rt0_ctx:{b}x{T0_CTX_DIM}"
    );
    if per_side_necro {
        s.push_str(&format!(",rnecro:{b}x2x{d_unit}"));
    }
    if is_spells_model(n_scalars) {
        s.push_str(&format!(
            ",rspell:{b}x{RSPELL_CHANNELS}x{NUM_SPELLS},rdur:{b}x{CELLS}x{RDUR_CHANNELS}"
        ));
    }
    s
}

fn tier2_profile_str(
    b: usize,
    t: usize,
    u: usize,
    c: usize,
    gather: bool,
    n_scalars: usize,
) -> String {
    let h = if gather {
        format!("hs:{u}x{c}x{MAPN}x{MAPN},hidx:{b}")
    } else {
        format!("h:{b}x{c}x{MAPN}x{MAPN}")
    };
    format!("{h},nidx:{b}x{MAX_ACTIVE},nscal:{b}x{n_scalars},kid:{t}")
}

fn tier2_profile_str_arb(
    b: usize,
    t: usize,
    u: usize,
    c: usize,
    n_scalars: usize,
    d_unit: usize,
    per_side_necro: bool,
) -> String {
    let mut s = format!(
        "hs:{u}x{c}x{MAPN}x{MAPN},hidx:{b},\
         uboard:{u}x{CELLS},uterr:{u}x{CELLS},utbl:{u}x{MAX_ROSTER_SLOTS}x{d_unit},\
         ut0_ctx:{u}x{T0_CTX_DIM},ut0_slot:{u}x{MAX_ROSTER_SLOTS}x{T0_SLOT_DIM},\
         nfinal:{b}x{CELLS},nflags:{b}x{CELLS},nreinf:{b}x{MAX_ROSTER_SLOTS}x2,\
         nscal:{b}x{n_scalars},kid:{t}"
    );
    if per_side_necro {
        s.push_str(&format!(",unecro:{u}x2x{d_unit}"));
    }
    if is_spells_model(n_scalars) {
        s.push_str(&format!(
            ",udur:{u}x{CELLS}x{RDUR_CHANNELS},nspell:{b}x{RSPELL_CHANNELS}x{NUM_SPELLS},ndur:{b}x{CELLS}x{RDUR_CHANNELS}"
        ));
    }
    s
}

#[cfg_attr(not(test), allow(dead_code))]
fn tier2_profile_str_arb_folded(
    b: usize,
    t: usize,
    u: usize,
    c_hs: usize,
    n_scalars: usize,
) -> String {
    tier2_profile_str_arb_folded_for(b, t, u, c_hs, n_scalars, D_UNIT)
}

fn tier2_profile_str_arb_folded_for(
    b: usize,
    t: usize,
    u: usize,
    c_hs: usize,
    n_scalars: usize,
    d_unit: usize,
) -> String {
    let d_pad = d_unit_pad_for(d_unit);
    format!(
        "yh_base:{u}x{c_hs}x{MAPN}x{MAPN},\
         ufinal48:{u}x{ARB_FINAL_LUT_ROWS}x{c_hs},\
         ureinf48:{u}x{ARB_REINF_LUT_ROWS}x{c_hs},\
         utbl16:{u}x{MAX_ROSTER_SLOTS}x{d_pad},\
         uslot_fc:{u}x{MAX_ROSTER_SLOTS}x{T0_SLOT_DIM},\
         ustat_b:{u}x{MAX_ROSTER_SLOTS}x2,\
         hidx:{b},nfinal:{b}x{CELLS},nflags:{b}x{CELLS},\
         nreinf:{b}x{MAX_ROSTER_SLOTS}x2,nscal:{b}x{n_scalars},\
         k_slot:{t},k_src:{t},k_dst:{t},k_mv_scale:{t},k_sp_idx:{t},k_sp_mask:{t}"
    )
}

#[cfg_attr(not(test), allow(dead_code))]
fn tier2_profile_str_arb_compact(
    b: usize,
    t: usize,
    u: usize,
    c_hs: usize,
    n_scalars: usize,
) -> String {
    tier2_profile_str_arb_compact_for(b, t, u, c_hs, n_scalars, D_UNIT)
}

fn tier2_profile_str_arb_compact_for(
    b: usize,
    t: usize,
    u: usize,
    c_hs: usize,
    n_scalars: usize,
    d_unit: usize,
) -> String {
    let pack_dim = ut0_pack_len_for(c_hs, d_unit);
    if is_spells_model(n_scalars) {
        format!(
            "yh_base:{u}x{c_hs}x{MAPN}x{MAPN},\
             ut0_pack:{u}x{pack_dim},\
             hidx:{b},nfinal:{b}x{CELLS},nflags:{b}x{CELLS},\
             nreinf:{b}x{MAX_ROSTER_SLOTS}x2,nscal:{b}x{n_scalars},\
             nspell:{b}x{RSPELL_CHANNELS}x{NUM_SPELLS},ndur:{b}x{CELLS}x{RDUR_CHANNELS},\
             k_pack:{t}"
        )
    } else {
        format!(
            "yh_base:{u}x{c_hs}x{MAPN}x{MAPN},\
             ut0_pack:{u}x{pack_dim},\
             hidx:{b},nfinal:{b}x{CELLS},nflags:{b}x{CELLS},\
             nreinf:{b}x{MAX_ROSTER_SLOTS}x2,nscal:{b}x{n_scalars},\
             k_pack:{t}"
        )
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn tier2_energy_profile_str(b: usize, u: usize, c_hs: usize, n_scalars: usize) -> String {
    tier2_energy_profile_str_for(b, u, c_hs, n_scalars, D_UNIT)
}

fn tier2_energy_profile_str_for(
    b: usize,
    u: usize,
    c_hs: usize,
    n_scalars: usize,
    d_unit: usize,
) -> String {
    let pack_dim = ut0_pack_len_for(c_hs, d_unit);
    if is_spells_model(n_scalars) {
        format!(
            "yh_base:{u}x{c_hs}x{MAPN}x{MAPN},\
             ut0_pack:{u}x{pack_dim},\
             hidx:{b},nfinal:{b}x{CELLS},nflags:{b}x{CELLS},\
             nreinf:{b}x{MAX_ROSTER_SLOTS}x2,nscal:{b}x{n_scalars},\
             nspell:{b}x{RSPELL_CHANNELS}x{NUM_SPELLS},ndur:{b}x{CELLS}x{RDUR_CHANNELS}"
        )
    } else {
        format!(
            "yh_base:{u}x{c_hs}x{MAPN}x{MAPN},\
             ut0_pack:{u}x{pack_dim},\
             hidx:{b},nfinal:{b}x{CELLS},nflags:{b}x{CELLS},\
             nreinf:{b}x{MAX_ROSTER_SLOTS}x2,nscal:{b}x{n_scalars}"
        )
    }
}

pub const SLOTS: usize = 37;
/// The TensorRT profiles' limits: rows per call and children per row.
pub const MAX_ROWS: usize = 4096;
pub const MAX_KIDS: usize = 2048;
/// Children over a whole tier-2 call (flattened).
pub const MAX_TOTAL_KIDS: usize = 1 << 19;
/// Default tier-2 kids per CUDA-graph bucket row (`board10` averages ~40 kids/row
/// vs ~20 on 7x7, so 64 avoids overflowing 64/96/128-row buckets into 2x larger ones).
#[cfg(feature = "board10")]
const DEFAULT_CG_KIDS: usize = 64;
#[cfg(not(feature = "board10"))]
const DEFAULT_CG_KIDS: usize = 48;
/// Default tier-2 kids per CUDA-graph bucket row for `arb24` (64 saves 33% kid
/// buffer/H2D/D2H vs 96; rare batches exceeding `b * kpr` chunk cleanly).
const DEFAULT_CG_KIDS_ARB: usize = 64;
/// Maximum cached oriented rosters per `OrtLatticeEval` instance (`T0Cache`).
const T0_CACHE_CAP: usize = 8192;
/// Default number of resident trunk slots in the shared GPU `hs` cache across
/// all runners of an evaluator (4096 x 25.6 KB = 104 MiB total on board10,
/// 4096 x 9.4 KB = 38.5 MiB total on 7x7).
const DEFAULT_HS_SLOTS: usize = 4096;

/// Runner profile (ns, of all runners): merging rows, inside the two
/// `Session::run`s, splitting the outputs; the tier-1 part of the runs;
/// calls; rows; the tier-2 inputs' assembly (kid indices, trunks) and
/// the tier-2 `Session::run` alone.
pub static RUN_PROF: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Runner calls by size: tier-1 rows, tier-2 rows, tier-2 kids (flattened),
/// each in power-of-two buckets (bucket `b` > 0 holds sizes in
/// `[2^(b-1), 2^b)`; bucket 0 is empty calls).
const HIST_B: usize = 21;
pub static CALL_HIST: [[AtomicU64; HIST_B]; 3] =
    [const { [const { AtomicU64::new(0) }; HIST_B] }; 3];

fn hist_add(which: usize, x: usize) {
    let b = (usize::BITS - x.leading_zeros()) as usize;
    CALL_HIST[which][b.min(HIST_B - 1)].fetch_add(1, Relaxed);
}

/// Tier-1 value-only exact-input dedup/cache stats: `[lookups, batch_hits, cache_hits]`.
pub static T1_VAL_DEDUP: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The runner's totals since the process started (2026-11-01, for the cheap player's GPU use): calls/s,
/// rows/call, the runner's busy share of `secs` (wall), its tier-1 session share, and calls by size.
pub fn runner_report(secs: f64) -> String {
    let rp: Vec<f64> = RUN_PROF.iter().map(|x| x.load(Relaxed) as f64).collect();
    if rp[4] == 0.0 {
        return "runner: no calls".into();
    }
    let pf: Vec<u64> = PIPE_FIRES.iter().map(|x| x.load(Relaxed)).collect();
    let pipe = if pipe_on() {
        format!(
            "; pipe fires: gpu-idle {} wave {} cap {} full {}; target {}",
            pf[0],
            pf[1],
            pf[2],
            pf[3],
            match pipe_rows() {
                0 => format!("adaptive (last wave {})", PIPE_WAVE.load(Relaxed)),
                r => r.to_string(),
            }
        )
    } else {
        String::new()
    };
    let vd_look = T1_VAL_DEDUP[0].load(Relaxed);
    let vd_str = if vd_look > 0 {
        let vd_b = T1_VAL_DEDUP[1].load(Relaxed);
        let vd_c = T1_VAL_DEDUP[2].load(Relaxed);
        let pct = 100.0 * (vd_b + vd_c) as f64 / vd_look as f64;
        format!("; t1 val dedup: {vd_b}+{vd_c}/{vd_look} ({pct:.1}%)")
    } else {
        String::new()
    };
    let ms = |i: usize| 1e-3 * rp[i] / 1e6 * 1e3 / rp[4];
    format!(
        "runner: {:.0} calls/s, {:.0} rows/call, {:.2} ms/call, busy {:.0}% of wall (tier 1 {:.0}%); per call ms: collect {:.3}, tier 1 {:.3}, tier-2 prep {:.3}, tier-2 run {:.3}, tier-2 rest {:.3}, unpack+send {:.3}{}; calls {}",
        rp[4] / secs,
        rp[5] / rp[4],
        1e-6 * rp[1] / rp[4],
        100.0 * rp[1] / (secs * 1e9),
        100.0 * rp[3] / (secs * 1e9),
        ms(0),
        ms(3),
        ms(6),
        ms(7),
        ms(1) - ms(3) - ms(6) - ms(7),
        ms(2),
        {
            let g: Vec<f64> = GRAPH_PROF.iter().map(|x| x.load(Relaxed) as f64).collect();
            let c: Vec<f64> = CG_CALLS.iter().map(|x| x.load(Relaxed) as f64).collect();
            if c[0] + c[1] > 0.0 {
                format!(
                    "{}{}; graph ms/replay: tier 1 in {:.3} run {:.3} out {:.3}, tier 2 in {:.3} run {:.3} out {:.3}",
                    cg_report(),
                    hs_cache_report(),
                    g[0] / 1e6 / c[0].max(1.0),
                    g[1] / 1e6 / c[0].max(1.0),
                    g[2] / 1e6 / c[0].max(1.0),
                    g[3] / 1e6 / c[1].max(1.0),
                    g[4] / 1e6 / c[1].max(1.0),
                    g[5] / 1e6 / c[1].max(1.0)
                )
            } else {
                format!("{}{}", cg_report(), hs_cache_report())
            }
        },
        call_hist_report(&[])
    ) + &pipe
        + &vd_str
}

/// [`CALL_HIST`] now, for [`call_hist_report`]'s baseline.
pub fn call_hist_snapshot() -> Vec<u64> {
    CALL_HIST
        .iter()
        .flat_map(|h| h.iter().map(|x| x.load(Relaxed)))
        .collect()
}

/// Calls by size since `since` (a [`call_hist_snapshot`]): per kind, the
/// share of calls in each bucket, as `<upper bound>:<percent>`.
pub fn call_hist_report(since: &[u64]) -> String {
    let now = call_hist_snapshot();
    let names = ["tier-1 rows", "tier-2 rows", "tier-2 kids"];
    let mut out = Vec::new();
    for (k, name) in names.iter().enumerate() {
        let d: Vec<u64> = (0..HIST_B)
            .map(|b| now[k * HIST_B + b] - since.get(k * HIST_B + b).copied().unwrap_or(0))
            .collect();
        let tot: u64 = d.iter().sum();
        if tot == 0 {
            continue;
        }
        let parts: Vec<String> = d
            .iter()
            .enumerate()
            .filter(|(_, &x)| 100 * x >= tot)
            .map(|(b, &x)| {
                let hi = if b == 0 { 0 } else { (1usize << b) - 1 };
                format!("<={hi}:{:.0}%", 100.0 * x as f64 / tot as f64)
            })
            .collect();
        out.push(format!("{name} {}", parts.join(" ")));
    }
    out.join("; ")
}

fn push_view_with(
    v: &View,
    pad: i32,
    n_scalars: usize,
    act: &mut Vec<u16>,
    idx: &mut Vec<i32>,
    scal: &mut Vec<f32>,
) {
    let mut sc = [0f32; N_SCALARS];
    v.features(act, &mut sc);
    push_act(act, &sc[..n_scalars], pad, idx, scal);
}

#[inline]
fn push_act(act: &[u16], sc: &[f32], pad: i32, idx: &mut Vec<i32>, scal: &mut Vec<f32>) {
    let n = act.len().min(MAX_ACTIVE);
    idx.reserve(MAX_ACTIVE);
    // Clamp branchlessly to `pad`: preserves exact `MAX_ACTIVE` row stride while
    // routing plane-25 water indices safely to the spare pad column on 25-plane ONNX models.
    idx.extend(act[..n].iter().map(|&x| i32::from(x).min(pad)));
    idx.resize(idx.len() + (MAX_ACTIVE - n), pad);
    scal.extend_from_slice(sc);
}

/// Tier-1 value rows for `states` (the CPU side of a value batch; the GPU-free throughput bench, 2026-11-03).
pub(crate) fn encode_value_rows(
    states: &[&StepState],
    lview: bool,
    idx: &mut Vec<i32>,
    scal: &mut Vec<f32>,
) {
    let pad = SPARSE_DIM as i32;
    idx.reserve(states.len() * MAX_ACTIVE);
    scal.reserve(states.len() * N_SCALARS);
    let mut act = Vec::with_capacity(MAX_ACTIVE);
    for s in states {
        if lview {
            push_lview_with(s, false, pad, N_SCALARS, &mut act, idx, scal);
        } else {
            push_view_with(&s.view(), pad, N_SCALARS, &mut act, idx, scal);
        }
    }
}

/// A lattice node's (or turn start's) features in the lattice view, reusing `act`.
fn push_lview_with(
    s: &StepState,
    lview_v2: bool,
    pad: i32,
    n_scalars: usize,
    act: &mut Vec<u16>,
    idx: &mut Vec<i32>,
    scal: &mut Vec<f32>,
) {
    let mut sc = [0f32; N_SCALARS];
    node_features_ver(s, lview_v2, act, &mut sc);
    push_act(act, &sc[..n_scalars], pad, idx, scal);
}

/// Pre-folded `f16` lookup tables emitted by `T0ExportFolded` (`arb_folded = true`).
struct T0Folded {
    /// `[27, c_hs]` folded `nfinal` stem embeddings.
    final48: Vec<f16>,
    /// `[48, c_hs]` folded `nreinf` stem weights.
    reinf48: Vec<f16>,
    /// `[24, 16]` padded unit stat table (`13 -> 16` for 16-aligned FP16 TRT).
    tbl16: Vec<f16>,
    /// `[24, 32]` pre-folded `slot_fc(t0_slot) + bias`.
    slot_fc: Vec<f16>,
    /// `[24, 2]` pre-folded `stat_b(tbl)`.
    stat_b: Vec<f16>,
    /// Contiguous `[ut0_pack_len(c_hs)]` concatenation of the 5 tables above for coalesced `ut0_pack` DMA.
    packed: Vec<f16>,
}

/// Cached `RosterT0Net` (`t0.onnx`) outputs for one `(roster, avail_me, avail_opp, necro_me, necro_opp)` perspective.
struct T0Out {
    ctx: [f32; T0_CTX_DIM],
    slot: [[f32; T0_SLOT_DIM]; MAX_ROSTER_SLOTS],
    /// Flattened `roster_tbl_of(roster)` sliced to `model_d_unit` (`[MAX_ROSTER_SLOTS * d_unit]`).
    rtbl_flat: Box<[f32]>,
    /// Flattened `[necro_me, necro_opp]` stat vectors sliced to `model_d_unit` (`[2 * d_unit]`).
    rnecro_flat: Box<[f32]>,
    folded: Option<T0Folded>,
}

/// Pack `roster_static_of` (`[[f32; ROSTER_STATIC_DIM]; 24]`) into `MAX_ROSTER_SLOTS * (d_unit + 2)`
/// floats for `t0.onnx`.
///
/// For legacy `d_unit == 13`, extracts `[row[0..13], row[15], row[16]]` (preserving `can_buy_me/opp`
/// at `D_UNIT..D_UNIT+2`, NOT prefix `row[0..15]`). For `d_unit == 15`, copies the full `row[0..17]`.
fn pack_roster_static_for_d_unit(
    src: &[[f32; ROSTER_STATIC_DIM]; MAX_ROSTER_SLOTS],
    d_unit: usize,
    dst: &mut [f32],
) {
    let width = d_unit + 2;
    debug_assert!(d_unit == D_UNIT_LEGACY || d_unit == D_UNIT);
    debug_assert_eq!(dst.len(), MAX_ROSTER_SLOTS * width);
    for (s, row) in src.iter().enumerate() {
        let off = s * width;
        dst[off..off + d_unit].copy_from_slice(&row[..d_unit]);
        dst[off + d_unit] = row[D_UNIT];
        dst[off + d_unit + 1] = row[D_UNIT + 1];
    }
}

/// Pack `roster_tbl_of` (`[[f32; D_UNIT]; 24]`) into `MAX_ROSTER_SLOTS * d_unit` floats
/// (`&row[..d_unit]` per slot).
fn pack_rtbl_for_d_unit(
    src: &[[f32; D_UNIT]; MAX_ROSTER_SLOTS],
    d_unit: usize,
) -> Box<[f32]> {
    debug_assert!(d_unit == D_UNIT_LEGACY || d_unit == D_UNIT);
    let mut out = vec![0.0f32; MAX_ROSTER_SLOTS * d_unit];
    for (s, row) in src.iter().enumerate() {
        out[s * d_unit..(s + 1) * d_unit].copy_from_slice(&row[..d_unit]);
    }
    out.into_boxed_slice()
}

/// Pack `[necro_me, necro_opp]` stat vectors into `2 * d_unit` floats (`[necro_me[..d_unit], necro_opp[..d_unit]]`).
fn pack_rnecro_for_d_unit(necro_me: UnitDef, necro_opp: UnitDef, d_unit: usize) -> Box<[f32]> {
    debug_assert!(
        d_unit == D_UNIT_LEGACY
            || d_unit == D_UNIT
            || d_unit == D_UNIT_SPELLS
            || d_unit == D_UNIT_SPELLS_FULL
    );
    let mut out = vec![0.0f32; 2 * d_unit];
    if d_unit == D_UNIT_SPELLS_FULL {
        let v0 = necro_me.to_stat_vec_20();
        let v1 = necro_opp.to_stat_vec_20();
        out[..d_unit].copy_from_slice(&v0);
        out[d_unit..].copy_from_slice(&v1);
    } else if d_unit == D_UNIT_SPELLS {
        let v0 = necro_me.to_stat_vec_16();
        let v1 = necro_opp.to_stat_vec_16();
        out[..d_unit].copy_from_slice(&v0);
        out[d_unit..].copy_from_slice(&v1);
    } else {
        let v0 = necro_me.to_stat_vec();
        let v1 = necro_opp.to_stat_vec();
        out[..d_unit].copy_from_slice(&v0[..d_unit]);
        out[d_unit..].copy_from_slice(&v1[..d_unit]);
    }
    out.into_boxed_slice()
}

/// Pack `roster_tbl` into `MAX_ROSTER_SLOTS * d_unit` floats (`d_unit ∈ {13, 15, 16, 20}`).
fn pack_rtbl_for_roster(roster: RosterRef, d_unit: usize) -> Box<[f32]> {
    if d_unit == D_UNIT_SPELLS_FULL {
        let tbl20 = roster_tbl_of_20(roster);
        let mut out = vec![0.0f32; MAX_ROSTER_SLOTS * D_UNIT_SPELLS_FULL];
        for (s, row) in tbl20.iter().enumerate() {
            out[s * D_UNIT_SPELLS_FULL..(s + 1) * D_UNIT_SPELLS_FULL].copy_from_slice(row);
        }
        out.into_boxed_slice()
    } else if d_unit == D_UNIT_SPELLS {
        let tbl16 = roster_tbl_of_16(roster);
        let mut out = vec![0.0f32; MAX_ROSTER_SLOTS * D_UNIT_SPELLS];
        for (s, row) in tbl16.iter().enumerate() {
            out[s * D_UNIT_SPELLS..(s + 1) * D_UNIT_SPELLS].copy_from_slice(row);
        }
        out.into_boxed_slice()
    } else {
        let tbl = roster_tbl_of(roster);
        pack_rtbl_for_d_unit(&tbl, d_unit)
    }
}

/// Pack `roster_static` into `MAX_ROSTER_SLOTS * (d_unit + 2)` floats (`d_unit ∈ {13, 15, 16, 20}`).
fn pack_roster_static_for_roster(
    roster: RosterRef,
    avail_me: u32,
    avail_opp: u32,
    d_unit: usize,
    dst: &mut [f32],
) {
    if d_unit == D_UNIT_SPELLS_FULL {
        let rs20 = roster_static_of_20(roster, avail_me, avail_opp);
        let width = D_UNIT_SPELLS_FULL + 2;
        debug_assert_eq!(dst.len(), MAX_ROSTER_SLOTS * width);
        for (s, row) in rs20.iter().enumerate() {
            dst[s * width..(s + 1) * width].copy_from_slice(row);
        }
    } else if d_unit == D_UNIT_SPELLS {
        let rs16 = roster_static_of_16(roster, avail_me, avail_opp);
        let width = D_UNIT_SPELLS + 2;
        debug_assert_eq!(dst.len(), MAX_ROSTER_SLOTS * width);
        for (s, row) in rs16.iter().enumerate() {
            dst[s * width..(s + 1) * width].copy_from_slice(row);
        }
    } else {
        let rs = roster_static_of(roster, avail_me, avail_opp);
        pack_roster_static_for_d_unit(&rs, d_unit, dst);
    }
}

/// Monotonic per-`T0Cache` ID so worker-local [`T0_TLS_CACHE`] entries are ABA-proof
/// across distinct evaluators (e.g. gate matches or tests).
static T0_CACHE_NEXT_ID: AtomicU64 = AtomicU64::new(1);

const T0_TLS_CAP: usize = 16;

struct T0TlsCache {
    entries: Vec<(u64, T0Key, Arc<T0Out>)>,
    next_evict: usize,
}

impl T0TlsCache {
    #[inline]
    fn get(&self, cache_id: u64, key: &T0Key) -> Option<Arc<T0Out>> {
        for (id, k, v) in &self.entries {
            if *id == cache_id && k == key {
                return Some(Arc::clone(v));
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, cache_id: u64, key: T0Key, val: Arc<T0Out>) {
        for (id, k, v) in &mut self.entries {
            if *id == cache_id && *k == key {
                *v = val;
                return;
            }
        }
        if self.entries.len() < T0_TLS_CAP {
            self.entries.push((cache_id, key, val));
        } else {
            let idx = self.next_evict;
            self.entries[idx] = (cache_id, key, val);
            self.next_evict = (idx + 1) % T0_TLS_CAP;
        }
    }
}

thread_local! {
    /// Per-worker lock-free front-cache in front of [`T0Cache::inner`] (each worker
    /// plays ~6 games, giving >99% hit rate with zero Mutex traffic).
    static T0_TLS_CACHE: RefCell<T0TlsCache> = const {
        RefCell::new(T0TlsCache {
            entries: Vec::new(),
            next_evict: 0,
        })
    };
}

#[derive(Clone, Copy)]
struct T0Key {
    roster: RosterRef,
    avail_me: u32,
    avail_opp: u32,
    necro_me: UnitDef,
    necro_opp: UnitDef,
}

impl PartialEq for T0Key {
    fn eq(&self, other: &Self) -> bool {
        self.avail_me == other.avail_me
            && self.avail_opp == other.avail_opp
            && self.necro_me == other.necro_me
            && self.necro_opp == other.necro_opp
            && (ptr_eq(self.roster, other.roster)
                || (self.roster.hash64 == other.roster.hash64
                    && self.roster.slots() == other.roster.slots()))
    }
}

impl Eq for T0Key {}

impl Hash for T0Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.roster.hash64.hash(state);
        self.avail_me.hash(state);
        self.avail_opp.hash(state);
        self.necro_me.hash(state);
        self.necro_opp.hash(state);
    }
}

struct T0CacheInner {
    map: HashMap<T0Key, Arc<T0Out>, FastFixedState>,
    order: VecDeque<T0Key>,
}

/// Per-[`OrtLatticeEval`] CPU ORT session and cache for `t0.onnx`.
///
/// Configured with `intra_threads(1)` and `inter_threads(1)` so concurrent
/// evaluators never spin up OpenMP thread pools. On cache miss, evaluates both
/// perspectives (`B = 2`) in a single CPU ORT call and caches both.
struct T0Cache {
    id: u64,
    session: Mutex<Session>,
    inner: Mutex<T0CacheInner>,
    cap: usize,
    arb_folded: bool,
    c_hs: usize,
    d_unit: usize,
    has_rnecro_input: bool,
}

impl T0Cache {
    fn load(
        path: &Path,
        arb_folded: bool,
        c_hs: usize,
        d_unit: usize,
        per_side_necro: bool,
    ) -> Result<Self> {
        ensure!(path.is_file(), "missing T0 ONNX model: {}", path.display());
        ensure!(
            d_unit == D_UNIT_LEGACY
                || d_unit == D_UNIT
                || d_unit == D_UNIT_SPELLS
                || d_unit == D_UNIT_SPELLS_FULL,
            "unsupported T0 d_unit {d_unit} (supported: {D_UNIT_LEGACY}, {D_UNIT}, {D_UNIT_SPELLS}, or {D_UNIT_SPELLS_FULL})"
        );
        let session = Session::builder()
            .map_err(|err| anyhow!("{err}"))?
            .with_intra_threads(1)
            .map_err(|err| anyhow!("{err}"))?
            .with_inter_threads(1)
            .map_err(|err| anyhow!("{err}"))?
            .commit_from_file(path)
            .map_err(|err| anyhow!("{err}"))?;
        let rs_in = session
            .inputs()
            .iter()
            .find(|i| i.name() == "roster_static")
            .ok_or_else(|| anyhow!("t0.onnx missing required input 'roster_static'"))?;
        match rs_in.dtype() {
            ValueType::Tensor { shape, .. } if shape.len() == 3 => {
                if shape[1] > 0 {
                    ensure!(
                        shape[1] as usize == MAX_ROSTER_SLOTS,
                        "t0.onnx roster_static slots dim {} != {MAX_ROSTER_SLOTS}",
                        shape[1]
                    );
                }
                if shape[2] > 0 {
                    ensure!(
                        shape[2] as usize == d_unit + 2,
                        "t0.onnx roster_static feature dim {} != expected d_unit+2 ({}) for d_unit={d_unit}",
                        shape[2],
                        d_unit + 2
                    );
                }
            }
            other => {
                return Err(anyhow!(
                    "t0.onnx roster_static has unexpected dtype/shape: {other:?}"
                ));
            }
        }
        let rnecro_in = session.inputs().iter().find(|i| i.name() == "rnecro");
        let has_rnecro_input = if let Some(rn_in) = rnecro_in {
            match rn_in.dtype() {
                ValueType::Tensor { shape, .. } if shape.len() == 3 => {
                    if shape[1] > 0 {
                        ensure!(
                            shape[1] as usize == 2,
                            "t0.onnx rnecro sides dim {} != 2",
                            shape[1]
                        );
                    }
                    if shape[2] > 0 {
                        ensure!(
                            shape[2] as usize == d_unit,
                            "t0.onnx rnecro feature dim {} != model d_unit {d_unit}",
                            shape[2]
                        );
                    }
                }
                other => {
                    return Err(anyhow!(
                        "t0.onnx rnecro has unexpected dtype/shape: {other:?}"
                    ));
                }
            }
            true
        } else {
            false
        };
        let final48_out = session.outputs().iter().find(|o| o.name() == "r_final48");
        let (eff_folded, eff_c_hs) = if let Some(outlet) = final48_out {
            for req in ["r_reinf48", "r_tbl16", "r_slot_fc", "r_stat_b"] {
                ensure!(
                    session.outputs().iter().any(|o| o.name() == req),
                    "t0.onnx has r_final48 but is missing folded output {req}"
                );
            }
            let det_c_hs = match outlet.dtype() {
                ValueType::Tensor { shape, .. } if shape.len() == 3 && shape[2] > 0 => {
                    shape[2] as usize
                }
                other => {
                    return Err(anyhow!(
                        "t0.onnx r_final48 has unexpected dtype/shape: {other:?}"
                    ));
                }
            };
            if arb_folded {
                ensure!(
                    det_c_hs == c_hs,
                    "t0.onnx r_final48 channel dim {det_c_hs} != lattice.json c_hs {c_hs}"
                );
            }
            ensure!(
                has_rnecro_input == per_side_necro,
                "folded t0.onnx has rnecro={has_rnecro_input} but per_side_necro={per_side_necro}"
            );
            (true, det_c_hs)
        } else {
            ensure!(
                !arb_folded,
                "lattice.json specifies arb_folded=true but t0.onnx lacks r_final48"
            );
            ensure!(
                !has_rnecro_input,
                "unfolded t0.onnx must not take rnecro input"
            );
            (false, c_hs)
        };
        Ok(T0Cache {
            id: T0_CACHE_NEXT_ID.fetch_add(1, Relaxed),
            session: Mutex::new(session),
            inner: Mutex::new(T0CacheInner {
                map: HashMap::with_capacity_and_hasher(
                    256,
                    FastFixedState::with_seed(0x7430_6361_6368_6531),
                ),
                order: VecDeque::with_capacity(256),
            }),
            cap: T0_CACHE_CAP,
            arb_folded: eff_folded,
            c_hs: eff_c_hs,
            d_unit,
            has_rnecro_input,
        })
    }

    fn arb_folded(&self) -> bool {
        self.arb_folded
    }

    fn c_hs(&self) -> usize {
        self.c_hs
    }

    fn get_or_eval(
        &self,
        roster: RosterRef,
        avail_me: u32,
        avail_opp: u32,
        necro_me: UnitDef,
        necro_opp: UnitDef,
    ) -> Result<Arc<T0Out>> {
        let key0 = T0Key {
            roster,
            avail_me,
            avail_opp,
            necro_me,
            necro_opp,
        };
        if let Some(hit) = T0_TLS_CACHE.with(|c| c.borrow().get(self.id, &key0)) {
            return Ok(hit);
        }
        {
            let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(hit) = g.map.get(&key0) {
                let cloned = Arc::clone(hit);
                T0_TLS_CACHE.with(|c| c.borrow_mut().insert(self.id, key0, Arc::clone(&cloned)));
                return Ok(cloned);
            }
        }
        let rtbl_flat = pack_rtbl_for_roster(roster, self.d_unit);
        let rnecro0 = pack_rnecro_for_d_unit(necro_me, necro_opp, self.d_unit);
        let rnecro1 = pack_rnecro_for_d_unit(necro_opp, necro_me, self.d_unit);
        let rs_width = self.d_unit + 2;
        let row_stride = MAX_ROSTER_SLOTS * rs_width;
        let mut flat = vec![0.0f32; 2 * row_stride];
        pack_roster_static_for_roster(roster, avail_me, avail_opp, self.d_unit, &mut flat[..row_stride]);
        pack_roster_static_for_roster(roster, avail_opp, avail_me, self.d_unit, &mut flat[row_stride..]);
        let e = |err: OrtError| anyhow!("{err}");
        let (out0, out1) = {
            let mut sess = self.session.lock().unwrap_or_else(|p| p.into_inner());
            let inp = TensorRef::from_array_view((
                [2i64, MAX_ROSTER_SLOTS as i64, rs_width as i64],
                flat.as_slice(),
            ))
            .map_err(e)?;
            let outs = if self.has_rnecro_input {
                let necro_stride = 2 * self.d_unit;
                let mut rnecro_batch = vec![0.0f32; 2 * necro_stride];
                rnecro_batch[..necro_stride].copy_from_slice(&rnecro0);
                rnecro_batch[necro_stride..].copy_from_slice(&rnecro1);
                let rn_inp = TensorRef::from_array_view((
                    [2i64, 2i64, self.d_unit as i64],
                    rnecro_batch.as_slice(),
                ))
                .map_err(e)?;
                sess.run(ort_inputs!["roster_static" => inp, "rnecro" => rn_inp])
                    .map_err(e)?
            } else {
                sess.run(ort_inputs!["roster_static" => inp]).map_err(e)?
            };
            let (_, ctx_v) = outs["t0_ctx"].try_extract_tensor::<f32>().map_err(e)?;
            let (_, slot_v) = outs["t0_slot"].try_extract_tensor::<f32>().map_err(e)?;
            ensure!(
                ctx_v.len() == 2 * T0_CTX_DIM,
                "t0.onnx t0_ctx has {} values, expected {}",
                ctx_v.len(),
                2 * T0_CTX_DIM
            );
            ensure!(
                slot_v.len() == 2 * MAX_ROSTER_SLOTS * T0_SLOT_DIM,
                "t0.onnx t0_slot has {} values, expected {}",
                slot_v.len(),
                2 * MAX_ROSTER_SLOTS * T0_SLOT_DIM
            );
            let folded_slices = if self.arb_folded {
                let n_final = ARB_FINAL_LUT_ROWS * self.c_hs;
                let n_reinf = ARB_REINF_LUT_ROWS * self.c_hs;
                let n_tbl16 = MAX_ROSTER_SLOTS * d_unit_pad_for(self.d_unit);
                let n_slot_fc = MAX_ROSTER_SLOTS * T0_SLOT_DIM;
                let n_stat_b = MAX_ROSTER_SLOTS * 2;
                let (_, f48) = outs["r_final48"].try_extract_tensor::<f16>().map_err(e)?;
                let (_, r48) = outs["r_reinf48"].try_extract_tensor::<f16>().map_err(e)?;
                let (_, t16) = outs["r_tbl16"].try_extract_tensor::<f16>().map_err(e)?;
                let (_, sfc) = outs["r_slot_fc"].try_extract_tensor::<f16>().map_err(e)?;
                let (_, stb) = outs["r_stat_b"].try_extract_tensor::<f16>().map_err(e)?;
                ensure!(
                    f48.len() == 2 * n_final,
                    "t0.onnx r_final48 has {} values, expected {}",
                    f48.len(),
                    2 * n_final
                );
                ensure!(
                    r48.len() == 2 * n_reinf,
                    "t0.onnx r_reinf48 has {} values, expected {}",
                    r48.len(),
                    2 * n_reinf
                );
                ensure!(
                    t16.len() == 2 * n_tbl16,
                    "t0.onnx r_tbl16 has {} values, expected {}",
                    t16.len(),
                    2 * n_tbl16
                );
                ensure!(
                    sfc.len() == 2 * n_slot_fc,
                    "t0.onnx r_slot_fc has {} values, expected {}",
                    sfc.len(),
                    2 * n_slot_fc
                );
                ensure!(
                    stb.len() == 2 * n_stat_b,
                    "t0.onnx r_stat_b has {} values, expected {}",
                    stb.len(),
                    2 * n_stat_b
                );
                Some((
                    (f48, n_final),
                    (r48, n_reinf),
                    (t16, n_tbl16),
                    (sfc, n_slot_fc),
                    (stb, n_stat_b),
                ))
            } else {
                None
            };
            let build_out = |row_idx: usize, rnecro_flat: Box<[f32]>| -> Arc<T0Out> {
                let mut ctx = [0.0f32; T0_CTX_DIM];
                ctx.copy_from_slice(&ctx_v[row_idx * T0_CTX_DIM..(row_idx + 1) * T0_CTX_DIM]);
                let mut slot = [[0.0f32; T0_SLOT_DIM]; MAX_ROSTER_SLOTS];
                let base_s = row_idx * MAX_ROSTER_SLOTS * T0_SLOT_DIM;
                for (s, dst) in slot.iter_mut().enumerate() {
                    let off = base_s + s * T0_SLOT_DIM;
                    dst.copy_from_slice(&slot_v[off..off + T0_SLOT_DIM]);
                }
                let folded = folded_slices.map(
                    |((f48, n_final), (r48, n_reinf), (t16, n_tbl16), (sfc, n_slot_fc), (stb, n_stat_b))| {
                        let final48 = f48[row_idx * n_final..(row_idx + 1) * n_final].to_vec();
                        let reinf48 = r48[row_idx * n_reinf..(row_idx + 1) * n_reinf].to_vec();
                        let tbl16 = t16[row_idx * n_tbl16..(row_idx + 1) * n_tbl16].to_vec();
                        let slot_fc = sfc[row_idx * n_slot_fc..(row_idx + 1) * n_slot_fc].to_vec();
                        let stat_b = stb[row_idx * n_stat_b..(row_idx + 1) * n_stat_b].to_vec();
                        let mut packed = Vec::with_capacity(
                            n_final + n_reinf + n_tbl16 + n_slot_fc + n_stat_b,
                        );
                        packed.extend_from_slice(&final48);
                        packed.extend_from_slice(&reinf48);
                        packed.extend_from_slice(&tbl16);
                        packed.extend_from_slice(&slot_fc);
                        packed.extend_from_slice(&stat_b);
                        T0Folded {
                            final48,
                            reinf48,
                            tbl16,
                            slot_fc,
                            stat_b,
                            packed,
                        }
                    },
                );
                Arc::new(T0Out {
                    ctx,
                    slot,
                    rtbl_flat: rtbl_flat.clone(),
                    rnecro_flat,
                    folded,
                })
            };
            (build_out(0, rnecro0), build_out(1, rnecro1))
        };
        let key1 = T0Key {
            roster,
            avail_me: avail_opp,
            avail_opp: avail_me,
            necro_me: necro_opp,
            necro_opp: necro_me,
        };
        let mut g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let insert_one = |inner: &mut T0CacheInner, cap: usize, k: T0Key, v: Arc<T0Out>| {
            if inner.map.contains_key(&k) {
                return;
            }
            while inner.map.len() >= cap {
                if let Some(old_k) = inner.order.pop_front() {
                    inner.map.remove(&old_k);
                } else {
                    break;
                }
            }
            inner.map.insert(k, v);
            inner.order.push_back(k);
        };
        insert_one(&mut g, self.cap, key0, Arc::clone(&out0));
        if key1 != key0 {
            insert_one(&mut g, self.cap, key1, out1);
        }
        drop(g);
        T0_TLS_CACHE.with(|c| c.borrow_mut().insert(self.id, key0, Arc::clone(&out0)));
        Ok(out0)
    }
}

const _: () = assert!(CELLS <= 128);
const _: () = assert!(NET_SLOTS_ARB <= 128);
const _: () = assert!(MAX_ROSTER_SLOTS <= 32);

/// Worker-precomputed compact `V3b` UltraSparse kid descriptor (4 bytes/kid):
/// `cell:7 | slot:7 | dst:7 | sp_off:5 | is_mv:1 | is_sp:1`.
/// Eliminates `/ 67`, `% 67`, and `MOVE_DEST` lookups on the single-threaded runner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
#[repr(transparent)]
struct PackedKid(u32);

impl PackedKid {
    #[inline]
    fn pack(cell: usize, slot: usize) -> Self {
        debug_assert!(cell < CELLS);
        debug_assert!(slot < 128);
        let (dst, is_mv) = if (MOVE_OFF..MOVE_OFF + MOVE_SLOTS).contains(&slot) {
            let d = MOVE_DEST[cell][slot - MOVE_OFF];
            if d != NO_CELL {
                (usize::from(d), 1u32)
            } else {
                (cell, 0u32)
            }
        } else if slot == EXILE_SLOT_ARB {
            (cell, 1u32)
        } else {
            (cell, 0u32)
        };
        let (sp_off, is_sp) = if (ARB_SPAWN_SLOT_START..ARB_SPAWN_SLOT_END).contains(&slot) {
            (slot - ARB_SPAWN_SLOT_START, 1u32)
        } else {
            (0usize, 0u32)
        };
        PackedKid(
            (cell as u32)
                | ((slot as u32) << 7)
                | ((dst as u32) << 14)
                | ((sp_off as u32) << 21)
                | (is_mv << 26)
                | (is_sp << 27),
        )
    }

    #[inline]
    const fn cell_slot_14(self) -> i32 {
        (self.0 & 0x3FFF) as i32
    }

    #[inline]
    fn from_flat(cs: i32, lv_slots: usize) -> Self {
        let cs = cs as usize;
        Self::pack(cs / lv_slots, cs % lv_slots)
    }

    /// Branchlessly unpack into the 6 `V3b` UltraSparse inputs
    /// `(k_slot, k_src, k_dst, k_mv_scale, k_sp_idx, k_sp_mask)` for `local_r`.
    #[inline]
    fn unpack(self, local_r: usize) -> (i32, i32, i32, f32, i32, f32) {
        let v = self.0;
        let row_cell = (local_r * CELLS) as i32;
        let row_sp = (local_r * MAX_ROSTER_SLOTS) as i32;
        let cell = (v & 0x7F) as i32;
        let slot = ((v >> 7) & 0x7F) as i32;
        let dst = ((v >> 14) & 0x7F) as i32;
        let sp_off = ((v >> 21) & 0x1F) as i32;
        let mv_mask = 0u32.wrapping_sub((v >> 26) & 1);
        let sp_mask = 0u32.wrapping_sub((v >> 27) & 1);
        let k_mv_scale = f32::from_bits(mv_mask & ARB_MV_SCALE.to_bits());
        let k_sp_mask = f32::from_bits(sp_mask & 1.0f32.to_bits());
        (
            slot,
            row_cell + cell,
            row_cell + dst,
            k_mv_scale,
            row_sp + sp_off,
            k_sp_mask,
        )
    }
}

/// Legacy v1 (`arb_folded = false`) unfolded turn-start board/terrain arrays.
struct ArbTurnUnfolded {
    rboard: [i32; CELLS],
    rterr: [i32; CELLS],
    rdur: [[u8; RDUR_CHANNELS]; CELLS],
}

/// Shared turn-start metadata attached to each `arb24` tier-2 row (`Arc`-shared across siblings).
/// In `V3b` (`arb_folded = true`), `unfolded` is `None` (32B instead of ~2.1 KB).
struct ArbTurnMeta {
    unfolded: Option<Box<ArbTurnUnfolded>>,
    t0: Arc<T0Out>,
    roster_hash64: u64,
    avail: [u32; 2],
    necros: [NecroSpec; 2],
}

/// Minimal per-T1-row metadata needed to construct the exact [`HsKey`] matching T2's
/// `ArbTurnMeta` when GPU-direct D2D pre-inserts `yh_base` into [`HsCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct T1KeyMeta {
    roster_hash64: u64,
    avail: [u32; 2],
    necros: [NecroSpec; 2],
}

impl Default for T1KeyMeta {
    fn default() -> Self {
        T1KeyMeta {
            roster_hash64: 0,
            avail: [0, 0],
            necros: [NECRO_BASIC; 2],
        }
    }
}

impl T1KeyMeta {
    #[inline]
    fn from_turn_meta(m: &ArbTurnMeta) -> Self {
        T1KeyMeta {
            roster_hash64: m.roster_hash64,
            avail: m.avail,
            necros: m.necros,
        }
    }
}

/// Arbitrary-roster (`arb24`) compact inputs carried alongside [`Batch`].
/// Stores `u8` arrays (`4x` smaller than `i32`/`f32`) and `Arc<T0Out>` for T1 rows,
/// widening straight into 256B-aligned `pin_in` on the runner.
#[derive(Default)]
struct ArbBatch {
    /// Tier-1 inputs (`n1` rows: `[0..n1_trunks)` then `[n1_trunks..n1)`).
    rboard: Vec<u8>,
    rterr: Vec<u8>,
    rreinf: Vec<u8>,
    /// Wave-1 `s50/k98/d16` Tier-1 spell tensors (`[n1, 4, 46]` & `[n1, CELLS, 4]`, empty when `< s50`).
    rspell: Vec<u8>,
    rdur: Vec<u8>,
    t1_t0: Vec<Arc<T0Out>>,
    /// Per-T1-row `(roster_hash64, avail, necros)` keys for GPU-direct `yh_base` D2D into [`HsCache`].
    t1_hs_meta: Vec<T1KeyMeta>,
    /// Tier-2 inputs (`n2` rows).
    turn_meta: Vec<Arc<ArbTurnMeta>>,
    nfinal: Vec<u8>,
    nflags: Vec<u8>,
    nreinf: Vec<u8>,
    /// Wave-1 `s50/k98/d16` Tier-2 spell tensors (`[n2, 4, 46]` & `[n2, CELLS, 4]`, empty when `< s50`).
    nspell: Vec<u8>,
    ndur: Vec<u8>,
    /// Worker-narrowed `f16` Tier-2 scalars (`[n2, n_scalars]`, populated when `arb_compact = true`)
    /// so runner threads copy raw `f16` bytes with zero `f32 -> f16` conversion.
    nscal_f16: Vec<f16>,
    /// Worker-packed `V3b` UltraSparse kids (populated when `arb_folded = true`).
    packed_kids: Vec<PackedKid>,
}

impl ArbBatch {
    fn clear(&mut self) {
        self.rboard.clear();
        self.rterr.clear();
        self.rreinf.clear();
        self.rspell.clear();
        self.rdur.clear();
        self.t1_t0.clear();
        self.t1_hs_meta.clear();
        self.turn_meta.clear();
        self.nfinal.clear();
        self.nflags.clear();
        self.nreinf.clear();
        self.nspell.clear();
        self.ndur.clear();
        self.nscal_f16.clear();
        self.packed_kids.clear();
    }

    fn reserve_totals(
        &mut self,
        tot_n1: usize,
        tot_n2: usize,
        tot_packed_kids: usize,
        tot_nscal_f16: usize,
        spells: bool,
    ) {
        let reserve_u8 = |v: &mut Vec<u8>, need: usize| {
            if v.capacity() < need {
                v.reserve(need - v.len());
            }
        };
        reserve_u8(&mut self.rboard, tot_n1 * CELLS);
        reserve_u8(&mut self.rterr, tot_n1 * CELLS);
        reserve_u8(&mut self.rreinf, tot_n1 * MAX_ROSTER_SLOTS * 2);
        if spells {
            reserve_u8(&mut self.rspell, tot_n1 * RSPELL_LEN);
            reserve_u8(&mut self.rdur, tot_n1 * RDUR_LEN);
        }
        if self.t1_t0.capacity() < tot_n1 {
            self.t1_t0.reserve(tot_n1 - self.t1_t0.len());
        }
        if self.t1_hs_meta.capacity() < tot_n1 {
            self.t1_hs_meta.reserve(tot_n1 - self.t1_hs_meta.len());
        }
        if self.turn_meta.capacity() < tot_n2 {
            self.turn_meta.reserve(tot_n2 - self.turn_meta.len());
        }
        reserve_u8(&mut self.nfinal, tot_n2 * CELLS);
        reserve_u8(&mut self.nflags, tot_n2 * CELLS);
        reserve_u8(&mut self.nreinf, tot_n2 * MAX_ROSTER_SLOTS * 2);
        if spells {
            reserve_u8(&mut self.nspell, tot_n2 * RSPELL_LEN);
            reserve_u8(&mut self.ndur, tot_n2 * RDUR_LEN);
        }
        if self.nscal_f16.capacity() < tot_nscal_f16 {
            self.nscal_f16
                .reserve(tot_nscal_f16 - self.nscal_f16.len());
        }
        if self.packed_kids.capacity() < tot_packed_kids {
            self.packed_kids
                .reserve(tot_packed_kids - self.packed_kids.len());
        }
    }

    fn push_t1_row(
        &mut self,
        turn: &ArbTurnInputs,
        meta: &ArbTurnMeta,
        rscal: &mut Vec<f32>,
        n_scalars: usize,
    ) {
        self.rboard.extend_from_slice(&turn.rboard);
        self.rterr.extend_from_slice(&turn.rterr);
        for pair in &turn.rreinf {
            self.rreinf.push(pair[0]);
            self.rreinf.push(pair[1]);
        }
        if is_spells_model(n_scalars) {
            for ch in &turn.rspell {
                self.rspell.extend_from_slice(ch);
            }
            for cell in &turn.rdur {
                self.rdur.extend_from_slice(cell);
            }
        }
        self.t1_t0.push(Arc::clone(&meta.t0));
        self.t1_hs_meta.push(T1KeyMeta::from_turn_meta(meta));
        rscal.extend_from_slice(&turn.rscal[..n_scalars]);
    }

    fn push_t2_row(
        &mut self,
        meta: Arc<ArbTurnMeta>,
        node: &ArbNodeInputs,
        nscal: &mut Vec<f32>,
        n_scalars: usize,
        arb_compact: bool,
    ) {
        self.turn_meta.push(meta);
        self.nfinal.extend_from_slice(&node.nfinal);
        self.nflags.extend_from_slice(&node.nflags);
        for pair in &node.nreinf {
            self.nreinf.push(pair[0]);
            self.nreinf.push(pair[1]);
        }
        if is_spells_model(n_scalars) {
            for ch in &node.nspell {
                self.nspell.extend_from_slice(ch);
            }
            for cell in &node.ndur {
                self.ndur.extend_from_slice(cell);
            }
        }
        if arb_compact {
            self.nscal_f16
                .extend(node.nscal[..n_scalars].iter().map(|&x| f16::from_f32(x)));
        } else {
            nscal.extend_from_slice(&node.nscal[..n_scalars]);
        }
    }
}

/// Where a tier-2 row's trunk image comes from.
#[derive(Clone)]
enum TrunkSrc {
    Given(Trunk),
    /// Tier-1 row `i` of the same batch.
    Row(usize),
}

#[derive(Default)]
struct Batch {
    /// Tier-1 rows: `[0..n1_trunks())` need `(v1, h)` (trunk-needed states +
    /// uncached expansion roots), `[n1_trunks()..n1)` are value-only (`v1` only).
    ridx: Vec<i32>,
    rscal: Vec<f32>,
    n1: usize,
    /// Trailing value-only tier-1 row count (defaults to `0` so legacy
    /// `Batch { n1, ..Default::default() }` callers keep trunks for all rows).
    n1_val_only: usize,
    /// Tier-2 rows: trunk, node, flattened kids.
    trunk: Vec<TrunkSrc>,
    nidx: Vec<i32>,
    nscal: Vec<f32>,
    /// Flattened child slots (`cell * slots + slot`) across all tier-2 rows.
    kids_flat: Vec<i32>,
    /// Number of children per tier-2 row (`kids_len.len() == n2`).
    kids_len: Vec<u32>,
    /// Output slots per cell (37 for the steps-view nets, `lview::NET_SLOTS`
    /// for classic lattice-view ones, `lview::NET_SLOTS_ARB` for `arb24`).
    slots: usize,
    /// Scalar width packed per row (`16` legacy, `22` multi-point, `18` `arb24`; `0` defaults to `N_SCALARS`).
    n_scalars: usize,
    /// Populated when evaluating an `arb_roster` (`arb24`) model.
    arb: Option<ArbBatch>,
}

impl Batch {
    #[inline]
    fn stride_scalars(&self) -> usize {
        if self.n_scalars == 0 {
            N_SCALARS
        } else {
            self.n_scalars
        }
    }

    #[inline]
    fn n1_trunks(&self) -> usize {
        self.n1.saturating_sub(self.n1_val_only)
    }

    #[inline]
    fn n2(&self) -> usize {
        self.kids_len.len()
    }

    #[inline]
    fn rows(&self) -> usize {
        self.n1 + self.kids_len.len()
    }

    #[inline]
    fn total_kids(&self) -> usize {
        match &self.arb {
            Some(a) if !a.packed_kids.is_empty() => a.packed_kids.len(),
            _ => self.kids_flat.len(),
        }
    }

    fn clear(&mut self) {
        self.ridx.clear();
        self.rscal.clear();
        self.n1 = 0;
        self.n1_val_only = 0;
        self.trunk.clear();
        self.nidx.clear();
        self.nscal.clear();
        self.kids_flat.clear();
        self.kids_len.clear();
        self.slots = 0;
        self.n_scalars = 0;
        if let Some(a) = &mut self.arb {
            a.clear();
        }
    }

    fn reserve_totals(&mut self, tot_n1: usize, tot_n2: usize, tot_kids: usize, n_scalars: usize) {
        let need_ridx = tot_n1 * MAX_ACTIVE;
        if self.ridx.capacity() < need_ridx {
            self.ridx.reserve(need_ridx - self.ridx.len());
        }
        let need_rscal = tot_n1 * n_scalars;
        if self.rscal.capacity() < need_rscal {
            self.rscal.reserve(need_rscal - self.rscal.len());
        }
        if self.trunk.capacity() < tot_n2 {
            self.trunk.reserve(tot_n2 - self.trunk.len());
        }
        let need_nidx = tot_n2 * MAX_ACTIVE;
        if self.nidx.capacity() < need_nidx {
            self.nidx.reserve(need_nidx - self.nidx.len());
        }
        let need_nscal = tot_n2 * n_scalars;
        if self.nscal.capacity() < need_nscal {
            self.nscal.reserve(need_nscal - self.nscal.len());
        }
        if self.kids_flat.capacity() < tot_kids {
            self.kids_flat.reserve(tot_kids - self.kids_flat.len());
        }
        if self.kids_len.capacity() < tot_n2 {
            self.kids_len.reserve(tot_n2 - self.kids_len.len());
        }
    }
}

#[derive(Default)]
struct BatchBundle {
    batch: Batch,
    out: Outs,
}

thread_local! {
    /// Per-worker reusable `(Batch, Outs)` pool: avoids cross-thread mimalloc
    /// frees when batches and output buffers allocated on workers are merged
    /// and filled on runner threads.
    static BATCH_POOL: RefCell<Vec<BatchBundle>> = const { RefCell::new(Vec::new()) };
}

fn take_bundle() -> BatchBundle {
    BATCH_POOL.with(|p| p.borrow_mut().pop().unwrap_or_default())
}

fn recycle_bundle(mut b: Batch, mut o: Outs) {
    b.clear();
    o.clear();
    if b.ridx.capacity() > 512 * MAX_ACTIVE
        || b.nidx.capacity() > 512 * MAX_ACTIVE
        || b.arb.as_ref().is_some_and(|a| {
            a.rboard.capacity() > 512 * CELLS
                || a.nfinal.capacity() > 512 * CELLS
                || a.nscal_f16.capacity() > 512 * N_GLOBAL_SCALARS_S50
                || a.packed_kids.capacity() > 65_536
        })
        || b.kids_flat.capacity() > 65_536
        || o.logit.capacity() > 65_536
        || o.value.capacity() > 65_536
        || o.kid_lv.capacity() > 131_072
        || o.v1.capacity() > 512
        || o.h.capacity() > 512
        || o.kids_len.capacity() > 512
        || o.v2.capacity() > 512
        || o.energy.capacity() > 512
    {
        return;
    }
    BATCH_POOL.with(|p| {
        let mut v = p.borrow_mut();
        if v.len() < 4 {
            v.push(BatchBundle { batch: b, out: o });
        }
    });
}

/// Runner-owned output buffer shared across all jobs in a merged batch via `Arc`
/// (`split_outputs` hands out slice descriptors with zero float `memcpy`s and
/// off-runner `Trunk` materialization from `h_flat`).
#[derive(Default)]
struct SharedBatchOut {
    v1: Vec<f32>,
    /// Flat row-major `f16` trunk buffer (`n1_trunks * h_stride`) populated off-runner
    /// in a single `memcpy` from `pin_out`; workers materialize `Trunk` (`Arc<[f16]>`) in `unpack`.
    h_flat: Vec<f16>,
    h_stride: usize,
    logit: Vec<f32>,
    value: Vec<f32>,
    /// Raw interleaved `f16` `[logit, value]` kid outputs (`2 * total_kids`, compact mode)
    /// copied straight from `pin_out` so workers unpack `f16 -> f32` off-runner in parallel.
    kid_lv: Vec<f16>,
    kids_len: Vec<u32>,
    v2: Vec<f32>,
    energy: Vec<f32>,
}

impl SharedBatchOut {
    fn clear(&mut self) {
        self.v1.clear();
        self.h_flat.clear();
        self.h_stride = 0;
        self.logit.clear();
        self.value.clear();
        self.kid_lv.clear();
        self.kids_len.clear();
        self.v2.clear();
        self.energy.clear();
    }
}

type SharedOutPool = Arc<Mutex<Vec<SharedBatchOut>>>;

/// RAII lease that returns its [`SharedBatchOut`] to the runner's pool once the
/// last worker drops its [`Arc`].
struct SharedOutLease {
    buf: Option<SharedBatchOut>,
    pool: SharedOutPool,
}

impl SharedOutLease {
    #[inline]
    fn get(&self) -> &SharedBatchOut {
        self.buf.as_ref().expect("SharedOutLease live")
    }
}

impl Drop for SharedOutLease {
    fn drop(&mut self) {
        if let Some(mut buf) = self.buf.take() {
            buf.clear();
            if buf.logit.capacity() <= 131_072
                && buf.value.capacity() <= 131_072
                && buf.kid_lv.capacity() <= 262_144
                && buf.v1.capacity() <= 4096
                && buf.h_flat.capacity() <= 512 * 128 * CELLS
                && buf.v2.capacity() <= 4096
                && buf.energy.capacity() <= 4096
                && buf.kids_len.capacity() <= 4096
            {
                let mut g = self.pool.lock().unwrap_or_else(|p| p.into_inner());
                if g.len() < 8 {
                    g.push(buf);
                }
            }
        }
    }
}

/// Slice window into a runner-produced [`SharedBatchOut`] for one job.
struct SharedOutSlice {
    shared: Arc<SharedOutLease>,
    o1_tr: usize,
    m1_tr: usize,
    o1_vo: usize,
    m1_vo: usize,
    o2: usize,
    m2: usize,
    ok: usize,
    mk: usize,
}

/// Per tier-1 row (value, trunk image); per tier-2 row (flattened logits/values,
/// per-row kid counts, node value, energy), plus an optional empty `Batch`
/// returned to its originating worker thread for buffer reuse.
#[derive(Default)]
struct Outs {
    v1: Vec<f32>,
    h: Vec<Trunk>,
    logit: Vec<f32>,
    value: Vec<f32>,
    /// Raw interleaved `f16` `[logit, value]` kid outputs for direct (non-shared) compact outputs.
    kid_lv: Vec<f16>,
    kids_len: Vec<u32>,
    v2: Vec<f32>,
    /// Per tier-2 row (NaN when the net has no energy output).
    energy: Vec<f32>,
    /// Zero-copy slice into the runner's pooled [`SharedBatchOut`] when populated by `split_outputs`.
    shared: Option<SharedOutSlice>,
    recycle: Option<Batch>,
}

impl Outs {
    fn clear(&mut self) {
        self.v1.clear();
        self.h.clear();
        self.logit.clear();
        self.value.clear();
        self.kid_lv.clear();
        self.kids_len.clear();
        self.v2.clear();
        self.energy.clear();
        self.shared = None;
        self.recycle = None;
    }

    #[inline]
    fn v1_slices(&self, n1_tr: usize) -> (&[f32], &[f32]) {
        match &self.shared {
            Some(sh) => {
                let b = sh.shared.get();
                (
                    &b.v1[sh.o1_tr..sh.o1_tr + sh.m1_tr],
                    &b.v1[sh.o1_vo..sh.o1_vo + sh.m1_vo],
                )
            }
            None => {
                let split = n1_tr.min(self.v1.len());
                (&self.v1[..split], &self.v1[split..])
            }
        }
    }

    #[inline]
    fn logit_slice(&self) -> &[f32] {
        match &self.shared {
            Some(sh) => {
                let b = sh.shared.get();
                if sh.ok + sh.mk <= b.logit.len() {
                    &b.logit[sh.ok..sh.ok + sh.mk]
                } else {
                    &[]
                }
            }
            None => &self.logit,
        }
    }

    #[inline]
    fn value_slice(&self) -> &[f32] {
        match &self.shared {
            Some(sh) => {
                let b = sh.shared.get();
                if sh.ok + sh.mk <= b.value.len() {
                    &b.value[sh.ok..sh.ok + sh.mk]
                } else {
                    &[]
                }
            }
            None => &self.value,
        }
    }

    /// Borrow raw interleaved `f16` `[logit, value]` pairs when compact tier-2 delivered
    /// `kid_lv` directly for off-runner `f16 -> f32` unpacking on worker threads.
    #[inline]
    fn kid_lv_slice(&self) -> Option<&[f16]> {
        match &self.shared {
            Some(sh) => {
                let b = sh.shared.get();
                if b.kid_lv.is_empty() {
                    None
                } else {
                    Some(&b.kid_lv[sh.ok * 2..(sh.ok + sh.mk) * 2])
                }
            }
            None => (!self.kid_lv.is_empty()).then_some(self.kid_lv.as_slice()),
        }
    }

    #[inline]
    fn kids_len_slice(&self) -> &[u32] {
        match &self.shared {
            Some(sh) => &sh.shared.get().kids_len[sh.o2..sh.o2 + sh.m2],
            None => &self.kids_len,
        }
    }

    #[inline]
    fn v2_slice(&self) -> &[f32] {
        match &self.shared {
            Some(sh) => &sh.shared.get().v2[sh.o2..sh.o2 + sh.m2],
            None => &self.v2,
        }
    }

    #[inline]
    fn energy_slice(&self) -> &[f32] {
        match &self.shared {
            Some(sh) => {
                let b = sh.shared.get();
                if sh.o2 + sh.m2 <= b.energy.len() {
                    &b.energy[sh.o2..sh.o2 + sh.m2]
                } else {
                    &[]
                }
            }
            None => &self.energy,
        }
    }

    /// Borrow the raw `f16` trunk slice for trunk-row `idx` (`0..m1_tr`) when trunks
    /// were delivered lazily in [`SharedBatchOut::h_flat`].
    #[inline]
    fn trunk_f16_slice(&self, idx: usize) -> Option<&[f16]> {
        let sh = self.shared.as_ref()?;
        let b = sh.shared.get();
        let stride = b.h_stride;
        if stride == 0 || b.h_flat.is_empty() {
            return None;
        }
        let start = (sh.o1_tr + idx) * stride;
        let end = start + stride;
        (end <= b.h_flat.len()).then(|| &b.h_flat[start..end])
    }
}

#[derive(Default)]
struct ReplyInner {
    val: Option<Result<Outs>>,
    waiting: bool,
    closed: bool,
}

/// One-shot reply slot with a lock-free `is_ready()` probe (`AtomicBool`) and
/// zero-wakeup delivery when the worker is not yet blocked in `recv()`.
struct ReplySlot {
    ready: AtomicBool,
    mu: Mutex<ReplyInner>,
    cv: Condvar,
}

impl ReplySlot {
    fn new() -> (ReplySender, Arc<Self>) {
        let slot = Arc::new(ReplySlot {
            ready: AtomicBool::new(false),
            mu: Mutex::new(ReplyInner::default()),
            cv: Condvar::new(),
        });
        (ReplySender(Some(slot.clone())), slot)
    }

    #[inline]
    fn is_ready(&self) -> bool {
        self.ready.load(Acquire)
    }

    fn send(&self, val: Result<Outs>) {
        let notify = {
            let mut g = self.mu.lock().unwrap_or_else(|p| p.into_inner());
            g.val = Some(val);
            self.ready.store(true, Release);
            g.waiting
        };
        if notify {
            self.cv.notify_one();
        }
    }

    fn close(&self) {
        let notify = {
            let mut g = self.mu.lock().unwrap_or_else(|p| p.into_inner());
            g.closed = true;
            self.ready.store(true, Release);
            g.waiting
        };
        if notify {
            self.cv.notify_one();
        }
    }

    fn recv(&self) -> Result<Outs> {
        let mut g = self.mu.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(res) = g.val.take() {
                return res;
            }
            if g.closed {
                return Err(anyhow!("lattice runner gone"));
            }
            g.waiting = true;
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
            g.waiting = false;
        }
    }
}

struct ReplySender(Option<Arc<ReplySlot>>);

impl ReplySender {
    fn send(mut self, val: Result<Outs>) {
        if let Some(slot) = self.0.take() {
            slot.send(val);
        }
    }
}

impl Drop for ReplySender {
    fn drop(&mut self) {
        if let Some(slot) = self.0.take() {
            slot.close();
        }
    }
}

struct Job {
    batch: Batch,
    out: Outs,
    tx: ReplySender,
    enqueued_at: Instant,
}

struct QueueInner {
    /// Jobs with `batch.n1 > 0` (coalesced up to `LATTICE_T1_COALESCE_TARGET` / `LATTICE_T1_GATHER_US`).
    t1_jobs: VecDeque<Job>,
    /// Pure tier-2 jobs (`batch.n1 == 0`) — never stalled behind tier-1 coalescing.
    t2_jobs: VecDeque<Job>,
    queued_n1: usize,
    /// Tier-2 rows carried inside un-splittable `t1_jobs` (those with `TrunkSrc::Row`).
    queued_t1_n2: usize,
    queued_t2_only: usize,
    queued_rows: usize,
    /// Runners parked waiting for any queue to become non-empty.
    idle_waiters: usize,
    /// Runners currently inside the pure-T2 gather wait loop.
    gather_waiters: usize,
    /// Smallest T2 row threshold any gathering runner is waiting to reach (`usize::MAX` if none).
    gather_target: usize,
    /// Runners parked waiting for `t1_jobs` to reach target or gather window.
    t1_waiters: usize,
    /// Smallest T1 row threshold any T1-waiting runner is waiting to reach (`usize::MAX` if none).
    t1_gather_target: usize,
}

impl QueueInner {
    #[inline]
    fn is_empty(&self) -> bool {
        self.t1_jobs.is_empty() && self.t2_jobs.is_empty()
    }
}

impl Default for QueueInner {
    fn default() -> Self {
        QueueInner {
            t1_jobs: VecDeque::new(),
            t2_jobs: VecDeque::new(),
            queued_n1: 0,
            queued_t1_n2: 0,
            queued_t2_only: 0,
            queued_rows: 0,
            idle_waiters: 0,
            gather_waiters: 0,
            gather_target: usize::MAX,
            t1_waiters: 0,
            t1_gather_target: usize::MAX,
        }
    }
}

#[derive(Default)]
struct Queue {
    q: Mutex<QueueInner>,
    cv: Condvar,
    closed: AtomicBool,
    /// `LATTICE_PIPE`: calls running now (all sessions).
    busy: AtomicUsize,
    /// `LATTICE_PIPE`: EWMA (x16) of the rows enqueued while one call ran -- the steady-state wave.
    wave16: AtomicU64,
    /// Rows ever enqueued.
    enq_rows: AtomicU64,
    /// Runner sessions sharing the queue.
    sessions: AtomicUsize,
    /// Largest tier-1 CUDA-graph bucket rows (`0` = uncapped / `MAX_ROWS`).
    t1_max_b: AtomicUsize,
    /// Sorted tier-1 CUDA-graph bucket row counts for bucket-aligned popping.
    t1_buckets: OnceLock<Vec<usize>>,
    /// Sorted `(rows, kids)` tier-2 CUDA-graph buckets for bucket-aligned popping.
    t2_buckets: OnceLock<Vec<(usize, usize)>>,
}

/// Target T1 rows to coalesce before firing a tier-1 batch (`LATTICE_T1_COALESCE_TARGET`, default `192`).
fn t1_coalesce_target() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        env_var("LATTICE_T1_COALESCE_TARGET")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(192)
    })
}

/// Cap on T1 micro-gather when the GPU is completely idle (`busy == 0`) and no pure-T2
/// jobs are queued: avoids sleeping 15 ms idle when workers only produced a sub-target T1 wave.
const T1_IDLE_GATHER_CAP_US: u64 = 1_500;

/// Cap on T1 micro-gather when `t1_jobs` contains an un-splittable mixed job (`n2 > 0` with
/// `TrunkSrc::Row`): prevents dependent T2 rows from being held hostage behind long T1 windows.
const T1_MIXED_GATHER_CAP_US: u64 = 2_000;

/// Max micro-wait for coalescing `n1 > 0` jobs (`LATTICE_T1_GATHER_US`, default `3000` us
/// when `sessions >= 2`, `2000` us when `sessions <= 1`; `0` = off).
fn t1_gather_us_for(sessions: usize) -> u64 {
    static V: OnceLock<Option<u64>> = OnceLock::new();
    let explicit = *V.get_or_init(|| env_var("LATTICE_T1_GATHER_US").ok().and_then(|v| v.parse().ok()));
    explicit.unwrap_or(if sessions >= 2 { 3_000 } else { 2_000 })
}

/// `LATTICE_T2_IDLE_US` (default `1000` us; `0` = off): when `sessions >= 2`, `LATTICE_PIPE=1`,
/// and `busy == 0`, micro-gather pure-T2 jobs up to this many microseconds (measured from the
/// oldest queued T2 job) until `queued_t2_only >= effective_t2_idle_min` so trickles coalesce
/// into Tier-2 CUDA-graph buckets without stalling the GPU idle for milliseconds.
fn t2_idle_us() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        env_var("LATTICE_T2_IDLE_US")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1000)
    })
}

/// `LATTICE_T2_IDLE_MIN` (default `32` rows, matching the smallest `b32` Tier-2 CUDA-graph bucket;
/// `0` = off): row threshold ceiling that immediately ends `LATTICE_T2_IDLE_US` micro-gather
/// when `busy == 0` and `sessions >= 2`.
fn t2_idle_min_rows() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        env_var("LATTICE_T2_IDLE_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32)
    })
}

/// Adapt `LATTICE_T2_IDLE_MIN` down to the observed per-session wave (`wave / sessions`,
/// floored at `32` to match the smallest `b32` static TRT CUDA-graph bucket) once `wave16 > 0`,
/// so a CPU-limited workload does not sleep out the full `LATTICE_T2_IDLE_US` idle timeout
/// waiting for rows above its wave while Rooted-T2 never fires half-empty `<32`-row `b32` replays.
#[inline]
fn effective_t2_idle_min(q: &Queue, t2_idle_min: usize) -> usize {
    if t2_idle_min == 0 {
        return 0;
    }
    let w = (q.wave16.load(Relaxed) / 16) as usize;
    if w == 0 {
        return t2_idle_min;
    }
    let per = w / q.sessions.load(Relaxed).max(1);
    t2_idle_min.min(per.max(32))
}

/// Bucket-aligned tier-1 popping (`LATTICE_T1_BUCKET_ALIGN`, default `1`): stop popping
/// when already `>= 85%` of a hot T1 CUDA-graph bucket (`>= 128`) and the next job would
/// overflow into a larger bucket.
fn t1_bucket_align_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_var("LATTICE_T1_BUCKET_ALIGN").map_or(true, |v| v != "0"))
}

#[inline]
fn should_stop_t1_bucket_align(cur_n1: usize, next_n1: usize, buckets: &[usize]) -> bool {
    if buckets.is_empty() || cur_n1 == 0 {
        return false;
    }
    let Some(&br) = buckets.iter().find(|&&b| cur_n1 <= b) else {
        return false;
    };
    let min_snap = if buckets.iter().any(|&b| b >= 128) {
        128
    } else {
        buckets.last().copied().unwrap_or(0)
    };
    if br < min_snap {
        return false;
    }
    let near_full = cur_n1 * 100 >= br * 85;
    let would_overflow = cur_n1 + next_n1 > br;
    near_full && would_overflow
}

/// Bucket-aligned tier-2 popping (`LATTICE_T2_BUCKET_ALIGN`, default `1`): stop popping
/// when already `>= 85%` of a hot T2 CUDA-graph bucket (`b192`/`b224`/`b256`/`b384`) and the
/// next job would overflow into a larger bucket.
fn t2_bucket_align_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_var("LATTICE_T2_BUCKET_ALIGN").map_or(true, |v| v != "0"))
}

#[inline]
fn should_stop_t2_bucket_align(
    cur_rows: usize,
    cur_kids: usize,
    next_rows: usize,
    next_kids: usize,
    buckets: &[(usize, usize)],
) -> bool {
    if buckets.is_empty() {
        return false;
    }
    let Some(&(br, bk)) = buckets
        .iter()
        .filter(|&&(r, k)| cur_rows <= r && cur_kids <= k)
        .min_by_key(|&&(r, k)| t2_bucket_cost(r, k))
    else {
        return false;
    };
    let min_snap = if buckets.iter().any(|&(r, _)| r >= 192) {
        192
    } else {
        buckets.last().map_or(0, |&(r, _)| r)
    };
    if br < min_snap {
        return false;
    }
    let near_full = cur_rows * 100 >= br * 85 || cur_kids * 100 >= bk * 85;
    let would_overflow = cur_rows + next_rows > br || cur_kids + next_kids > bk;
    near_full && would_overflow
}

/// `LATTICE_PIPE` (default ON since 2026-11-04 03:25: in-process flip vs the old wait-for-1024 policy, adaptive per-session
/// wave +5.0%, fixed 256 +2.8%, 128 +0.4%, A/A 0.999; `LATTICE_PIPE=0` restores the old policy) (2026-11-04, user: batching should never wait beyond the first batches; pick a size successive
/// waves always fill): a session fires as soon as no other call is running (the GPU would otherwise idle); while
/// one is, it gathers up to the steady-state wave (`LATTICE_PIPE_ROWS`, or adaptively the rows that had queued when
/// the GPU last went idle), with `LATTICE_PIPE_CAP_US` (1500) as a safety cap. Off: wait up to `LATTICE_WAIT_US`
/// for `LATTICE_MIN_ROWS`.
fn pipe_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *V.get_or_init(|| std::env::var("LATTICE_PIPE").map_or(true, |v| v != "0"));
    // `LATTICE_FLIP_WHAT=pipe`: the pipeline in arm 1 only
    on && (!crate::lattice::flip_applies("pipe") || crate::lattice::flip_arm() == 1)
}

fn pipe_rows() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        env::var("LATTICE_PIPE_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// `LATTICE_PIPE_MIN` (default `0`, off): floor on the `LATTICE_PIPE` target
/// when `busy >= 1` (never delays `busy == 0` GPU-idle fires).
fn pipe_min_rows() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        env::var("LATTICE_PIPE_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// `LATTICE_PIPE_BUSY_MIN` (default `0`, off): floor on the `LATTICE_PIPE`
/// target when `busy >= 2` (two or more runners already executing on GPU).
fn pipe_busy_min_rows() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        env::var("LATTICE_PIPE_BUSY_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

fn pipe_target_with(
    q: &Queue,
    busy: usize,
    fixed: usize,
    min_rows: usize,
    busy_min: usize,
) -> usize {
    let mut target = match fixed {
        // the rows arriving during one call are shared by the sessions
        0 => {
            let per = (q.wave16.load(Relaxed) / 16) as usize / q.sessions.load(Relaxed).max(1);
            ((per as f64 * pipe_scale()) as usize).max(16)
        }
        r => r,
    };
    if busy >= 1 && min_rows > 0 {
        target = target.max(min_rows);
    }
    if busy >= 2 && busy_min > 0 {
        target = target.max(busy_min);
    }
    target
}

fn pipe_target(q: &Queue, busy: usize) -> usize {
    pipe_target_with(q, busy, pipe_rows(), pipe_min_rows(), pipe_busy_min_rows())
}

/// `LATTICE_PIPE_SINGLE_US` (default `0`, off): when `sessions <= 1` and
/// `LATTICE_PIPE=1`, allow up to this many microseconds of micro-gather even
/// while `busy == 0` so single-session runners (e.g. `steps-match`, `refill`)
/// can batch instead of firing 100% 1-row `gpu-idle` calls.
fn pipe_single_us() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        env::var("LATTICE_PIPE_SINGLE_US")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

fn pipe_cap() -> Duration {
    static V: OnceLock<(u64, u64)> = OnceLock::new();
    let (a, b) = *V.get_or_init(|| {
        let f = |k: &str, d: u64| env_var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let a = f("LATTICE_PIPE_CAP_US", 3500);
        (a, f("LATTICE_PIPE_CAP2_US", a))
    });
    // `LATTICE_FLIP_WHAT=cap`: arm 1 uses LATTICE_PIPE_CAP2_US
    let flip = flip_applies("cap") && flip_arm() == 1;
    Duration::from_micros(if flip { b } else { a })
}

/// `LATTICE_PIPE_SCALE` (1.0): multiplies the adaptive wave target; `LATTICE_FLIP_WHAT=scale` applies
/// `LATTICE_PIPE_SCALE2` in arm 1.
fn pipe_scale() -> f64 {
    static V: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
    let (a, b) = *V.get_or_init(|| {
        let f = |k: &str, d: f64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let a = f("LATTICE_PIPE_SCALE", 1.0);
        (a, f("LATTICE_PIPE_SCALE2", a))
    });
    if crate::lattice::flip_applies("scale") && crate::lattice::flip_arm() == 1 {
        b
    } else {
        a
    }
}

/// Tier-1 rows by source (2026-11-04): values asked for, trunk rows for expansions without a trunk, expansion
/// requests without a trunk, submits.
pub static T1_SRC: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `LATTICE_PIPE` fires: [GPU idle, wave reached, cap, full].
pub static PIPE_FIRES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The adaptive wave (rows), for the report.
pub static PIPE_WAVE: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static PROBE_LVIEW_V2: Cell<Option<bool>> = const { Cell::new(None) };
    static PROBE_ARB_ROSTER: Cell<Option<bool>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_probe_lview_v2(v: bool) {
    PROBE_LVIEW_V2.with(|c| c.set(Some(v)));
}

#[cfg(test)]
pub(crate) fn set_probe_arb_roster(v: bool) {
    PROBE_ARB_ROSTER.with(|c| c.set(Some(v)));
}

/// Probe whether `eval` uses `lview_v2` features (from `LATTICE_LVIEW_V2=1`/`0`
/// env override, or `OrtLatticeEval`'s per-model `meta.json` / `lattice.json`).
/// Returns `None` if an evaluator wrapper swallowed the zero-row probe.
pub fn eval_lview_v2_opt(eval: &dyn LatticeEval) -> Option<bool> {
    if let Ok(v) = env::var("LATTICE_LVIEW_V2") {
        return Some(v == "1" || v.eq_ignore_ascii_case("true"));
    }
    PROBE_LVIEW_V2.with(|c| c.set(None));
    let _ = eval.submit(&[], &[]);
    PROBE_LVIEW_V2.with(|c| c.take())
}

/// Whether `eval` uses `lview_v2` features (defaults to `false` if unanswered).
pub fn eval_lview_v2(eval: &dyn LatticeEval) -> bool {
    eval_lview_v2_opt(eval).unwrap_or(false)
}

/// Probe whether `eval` is an arbitrary-roster (`arb24`) model.
pub fn eval_arb_roster_opt(eval: &dyn LatticeEval) -> Option<bool> {
    PROBE_ARB_ROSTER.with(|c| c.set(None));
    let _ = eval.submit(&[], &[]);
    PROBE_ARB_ROSTER.with(|c| c.take())
}

/// Whether `eval` is an arbitrary-roster (`arb24`) model (defaults to `false` if unanswered).
pub fn eval_arb_roster(eval: &dyn LatticeEval) -> bool {
    eval_arb_roster_opt(eval).unwrap_or(false)
}

pub struct OrtLatticeEval {
    queue: Arc<Queue>,
    runners: Vec<JoinHandle<()>>,
    /// If positive (lattice.json `value_prior_tau`), the children's prior
    /// logits are their values over this temperature: the prior head is not
    /// used.
    value_prior_tau: f32,
    /// lattice.json `prior_temp` (default 1): the prior logits are divided
    /// by it (> 1 flattens the search's priors).
    prior_temp: f32,
    /// lattice.json `lview`: the net reads [`crate::lview`] features and has
    /// `lv_slots` output slots per cell.
    lview: bool,
    /// `meta.json` / `lattice.json` `lview_v2` (default `false`): per-model
    /// V2 lattice-view encoding so V1 champions and V2 candidates coexist in
    /// the same gate match process.
    lview_v2: bool,
    /// `lattice.json` / `meta.json` `arb_roster` (default `false`): `T0 -> T1 -> T2`
    /// arbitrary 24-slot roster model (`lv_slots = 67`, `n_global_scalars ∈ {18, 22}`).
    arb_roster: bool,
    /// `lattice.json` / `meta.json` `arb_folded` (default `false`): `V3b` pre-folded
    /// `T0 -> T1 -> T2` export with `c_hs` trunk channels and UltraSparse kid heads.
    arb_folded: bool,
    /// `lattice.json` / `meta.json` `arb_compact` (default `false`): Wave-1 compact
    /// `u8`/`f16`/`k_pack`/`kid_lv` T2 contract.
    arb_compact: bool,
    /// `lattice.json` / `meta.json` `per_side_necro` (default `false`): `s22` per-side
    /// Necromancer encoding (`rnecro` on `t0.onnx`/`tier1.onnx`, `unecro` on unfolded `tier2.onnx`).
    per_side_necro: bool,
    /// `lattice.json` / `meta.json` `d_unit` (`13` legacy `arb24`, `15` Track B keywords).
    d_unit: usize,
    /// Per-instance CPU ORT `t0.onnx` session and cache (populated iff `arb_roster`).
    t0_cache: Option<Arc<T0Cache>>,
    /// `lattice.json` / `meta.json` `sparse_planes` (default `25` for Step-1
    /// checkpoints, `26` for Step-2 water checkpoints).
    sparse_planes: usize,
    /// `lattice.json` / `meta.json` `n_scalars` (`16` legacy, `22` multi-point, `18` `arb24`).
    n_scalars: usize,
    /// `lattice.json` / `meta.json` `lv_slots` (`46` legacy, `47` classic+exile, `67` `arb24`).
    lv_slots: usize,
    /// `lattice.json` / `meta.json` `bootstrap_match_equity` (default `false`): keeps the
    /// affine [`crate::game::match_equity`] wrapper active on a step-0 zero-init 22-scalar net
    /// until the 6 MP scalar weights have seen at least one generation of multi-point games.
    bootstrap_match_equity: bool,
    cache: Option<Arc<T2Cache>>,
    t1_val_cache: Option<Arc<T1ValCache>>,
}

impl Drop for OrtLatticeEval {
    fn drop(&mut self) {
        {
            let _g = self.queue.q.lock().unwrap_or_else(|p| p.into_inner());
            self.queue.closed.store(true, Release);
        }
        self.queue.cv.notify_all();
        for h in self.runners.drain(..) {
            let _ = h.join();
        }
    }
}

#[inline]
fn ensure_len<T: Copy>(v: &mut Vec<T>, n: usize, fill: T) {
    if v.len() < n {
        v.resize(n, fill);
    }
}

/// Cross-roster-safe trunk deduplication key for `HsCache`, `plan_t2_chunks`,
/// and `prepare_t2_range_indices`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct HsKey {
    /// `Given(x)` uses `x.as_ptr() as usize` (even), `Row(i)` uses `(i << 1) | 1` (odd).
    ptr_or_row: usize,
    roster_hash64: u64,
    avail: [u32; 2],
    necros: [NecroSpec; 2],
}

#[inline]
fn batch_trunk_key(b: &Batch, pos: usize) -> HsKey {
    let ptr_or_row = match &b.trunk[pos] {
        TrunkSrc::Given(x) => {
            let p = x.as_ptr() as usize;
            debug_assert_eq!(p & 1, 0);
            p
        }
        TrunkSrc::Row(i) => (*i << 1) | 1,
    };
    let (roster_hash64, avail, necros) = match &b.arb {
        Some(a) => {
            let m = &a.turn_meta[pos];
            (m.roster_hash64, m.avail, m.necros)
        }
        None => (0, [0, 0], [NECRO_BASIC; 2]),
    };
    HsKey {
        ptr_or_row,
        roster_hash64,
        avail,
        necros,
    }
}

/// Persistent per-runner buffers reused across every `run_batch` call so large
/// allocations (`h`, `t1_h`, `kid`, output buffers) stay mapped and faulted
/// instead of triggering `mimalloc` `madvise`/`mmap_lock` storms.
struct RunScratch {
    kid: Vec<i32>,
    h: Vec<f16>,
    hidx: Vec<i32>,
    /// Distinct trunk dedup map (includes `(roster_hash64, avail)` under `arb_roster`).
    seen: HashMap<HsKey, i32, FastFixedState>,
    /// First index in `b.trunk` for each distinct trunk (in `hidx` order).
    uniq_pos: Vec<u32>,
    /// Reusable `arb24` gathered unique-turn host staging buffers (`U = uniq_pos.len()`).
    arb_uboard: Vec<i32>,
    arb_uterr: Vec<i32>,
    arb_utbl: Vec<f32>,
    arb_ut0_ctx: Vec<f32>,
    arb_ut0_slot: Vec<f32>,
    arb_unecro: Vec<f32>,
    arb_udur: Vec<u8>,
    /// Reusable `arb_folded` (`V3b`) unique-turn host staging buffers (`U = uniq_pos.len()`).
    arb_ufinal48: Vec<f16>,
    arb_ureinf48: Vec<f16>,
    arb_utbl16: Vec<f16>,
    arb_uslot_fc: Vec<f16>,
    arb_ustat_b: Vec<f16>,
    /// Reusable Wave-1 compact coalesced unique-turn buffer (`U * ut0_pack_len(c_hs)`).
    arb_ut0_pack: Vec<f16>,
    /// Reusable `arb_folded` (`V3b`) UltraSparse kid input buffers (`K` kids).
    k_slot: Vec<i32>,
    k_src: Vec<i32>,
    k_dst: Vec<i32>,
    k_mv_scale: Vec<f32>,
    k_sp_idx: Vec<i32>,
    k_sp_mask: Vec<f32>,
    /// Reusable Wave-1 compact kid input buffer (`K` packed `i32`s) and `f16` scalars.
    k_pack: Vec<i32>,
    nscal_f16: Vec<f16>,
    /// Reusable output buffers written by `run_batch` and sliced by `runner`.
    out_v1: Vec<f32>,
    out_h: Vec<Trunk>,
    /// Flat row-major `f16` tier-1 trunk buffer for off-runner `Trunk` materialization.
    out_h_flat: Vec<f16>,
    out_h_stride: usize,
    out_logit: Vec<f32>,
    out_value: Vec<f32>,
    /// Raw interleaved `f16` `[logit, value]` kid outputs (`2 * total_kids`) for compact tier-2
    /// off-runner unpacking on worker threads.
    out_kid_lv: Vec<f16>,
    out_v2: Vec<f32>,
    out_energy: Vec<f32>,
    /// Pool of reusable [`SharedBatchOut`]s recycled from workers after unpack.
    out_pool: SharedOutPool,
    /// Fallback widening buffers for non-pinned `h2d` / plain ORT sessions (untouched on `pin_in`).
    widen_i32_a: Vec<i32>,
    widen_i32_b: Vec<i32>,
    widen_f32_a: Vec<f32>,
    widen_f32_b: Vec<f32>,
    widen_f32_c: Vec<f32>,
    widen_f32_d: Vec<f32>,
    /// Reusable tier-1 host staging buffer for `Graphs::tier1` (`d2h`).
    t1_h: Vec<f16>,
    /// Reusable `f16` kid-output staging buffer for non-pinned `copy_tier2_outputs`.
    t2_kid_lv: Vec<f16>,
    /// Reusable sub-batch partition scratch when a batch mixes zero-kid (`tier2_energy`)
    /// and non-zero-kid (`tier2`) rows.
    split_energy_rows: Vec<usize>,
    split_expand_rows: Vec<usize>,
    split_sub_v2: Vec<f32>,
    split_sub_energy: Vec<f32>,
}

impl Default for RunScratch {
    fn default() -> Self {
        RunScratch {
            kid: Vec::new(),
            h: Vec::new(),
            hidx: Vec::new(),
            seen: HashMap::with_hasher(FastFixedState::with_seed(0x6869_6478_7365_6564)),
            uniq_pos: Vec::new(),
            arb_uboard: Vec::new(),
            arb_uterr: Vec::new(),
            arb_utbl: Vec::new(),
            arb_ut0_ctx: Vec::new(),
            arb_ut0_slot: Vec::new(),
            arb_unecro: Vec::new(),
            arb_udur: Vec::new(),
            arb_ufinal48: Vec::new(),
            arb_ureinf48: Vec::new(),
            arb_utbl16: Vec::new(),
            arb_uslot_fc: Vec::new(),
            arb_ustat_b: Vec::new(),
            arb_ut0_pack: Vec::new(),
            k_slot: Vec::new(),
            k_src: Vec::new(),
            k_dst: Vec::new(),
            k_mv_scale: Vec::new(),
            k_sp_idx: Vec::new(),
            k_sp_mask: Vec::new(),
            k_pack: Vec::new(),
            nscal_f16: Vec::new(),
            out_v1: Vec::new(),
            out_h: Vec::new(),
            out_h_flat: Vec::new(),
            out_h_stride: 0,
            out_logit: Vec::new(),
            out_value: Vec::new(),
            out_kid_lv: Vec::new(),
            out_v2: Vec::new(),
            out_energy: Vec::new(),
            out_pool: Arc::new(Mutex::new(Vec::with_capacity(8))),
            widen_i32_a: Vec::new(),
            widen_i32_b: Vec::new(),
            widen_f32_a: Vec::new(),
            widen_f32_b: Vec::new(),
            widen_f32_c: Vec::new(),
            widen_f32_d: Vec::new(),
            t1_h: Vec::new(),
            t2_kid_lv: Vec::new(),
            split_energy_rows: Vec::new(),
            split_expand_rows: Vec::new(),
            split_sub_v2: Vec::new(),
            split_sub_energy: Vec::new(),
        }
    }
}

#[inline]
fn f32_to_f16_vec(src: &[f32], dst: &mut Vec<f16>) {
    dst.clear();
    if dst.capacity() < src.len() {
        dst.reserve(src.len() - dst.len());
    }
    dst.extend(src.iter().map(|&x| f16::from_f32(x)));
}

#[inline]
fn widen_u8_to_i32(src: &[u8], dst: &mut Vec<i32>) {
    dst.clear();
    if dst.capacity() < src.len() {
        dst.reserve(src.len() - dst.len());
    }
    dst.extend(src.iter().map(|&x| i32::from(x)));
}

#[inline]
fn widen_u8_to_f32(src: &[u8], dst: &mut Vec<f32>) {
    dst.clear();
    if dst.capacity() < src.len() {
        dst.reserve(src.len() - dst.len());
    }
    dst.extend(src.iter().map(|&x| f32::from(x)));
}

#[inline]
fn flatten_t1_t0(
    t0s: &[Arc<T0Out>],
    d_unit: usize,
    per_side_necro: bool,
    rtbl_dst: &mut Vec<f32>,
    ctx_dst: &mut Vec<f32>,
    rnecro_dst: &mut Vec<f32>,
) {
    let stride = MAX_ROSTER_SLOTS * d_unit;
    let necro_stride = 2 * d_unit;
    let need_tbl = t0s.len() * stride;
    let need_ctx = t0s.len() * T0_CTX_DIM;
    rtbl_dst.clear();
    if rtbl_dst.capacity() < need_tbl {
        rtbl_dst.reserve(need_tbl - rtbl_dst.len());
    }
    ctx_dst.clear();
    if ctx_dst.capacity() < need_ctx {
        ctx_dst.reserve(need_ctx - ctx_dst.len());
    }
    rnecro_dst.clear();
    if per_side_necro {
        let need_necro = t0s.len() * necro_stride;
        if rnecro_dst.capacity() < need_necro {
            rnecro_dst.reserve(need_necro - rnecro_dst.len());
        }
    }
    for t0 in t0s {
        debug_assert_eq!(t0.rtbl_flat.len(), stride);
        rtbl_dst.extend_from_slice(&t0.rtbl_flat);
        ctx_dst.extend_from_slice(&t0.ctx);
        if per_side_necro {
            debug_assert_eq!(t0.rnecro_flat.len(), necro_stride);
            rnecro_dst.extend_from_slice(&t0.rnecro_flat);
        }
    }
}

/// Config for lazily building plain (non-CUDA-graph) fallback `Session`s only
/// when a call cannot be served by [`Graphs`].
#[derive(Clone)]
struct PlainSessionCfg {
    dir: PathBuf,
    ep: String,
    fp16: bool,
    t1_quant: T1Quant,
    c: usize,
    gather: bool,
    arb_roster: bool,
    arb_folded: bool,
    arb_compact: bool,
    has_t2_energy: bool,
    per_side_necro: bool,
    d_unit: usize,
    sparse_planes: usize,
    n_scalars: usize,
    lv_slots: usize,
    /// Serializes lazy TRT engine builds across runners sharing one cache dir.
    build_mu: Arc<Mutex<()>>,
}

fn ensure_tier1_d_unit_matches(
    sess: &Session,
    arb_roster: bool,
    d_unit: usize,
    n_scalars: usize,
    per_side_necro: bool,
) -> Result<()> {
    if !arb_roster {
        return Ok(());
    }
    let rtbl_in = sess
        .inputs()
        .iter()
        .find(|i| i.name() == "rtbl")
        .ok_or_else(|| anyhow!("tier1.onnx missing required arb_roster input 'rtbl'"))?;
    match rtbl_in.dtype() {
        ValueType::Tensor { shape, .. } if shape.len() == 3 => {
            if shape[1] > 0 {
                ensure!(
                    shape[1] as usize == MAX_ROSTER_SLOTS,
                    "tier1.onnx rtbl slots dim {} != {MAX_ROSTER_SLOTS}",
                    shape[1]
                );
            }
            if shape[2] > 0 {
                ensure!(
                    shape[2] as usize == d_unit,
                    "tier1.onnx rtbl feature dim {} != model d_unit {d_unit}",
                    shape[2]
                );
            }
        }
        other => {
            return Err(anyhow!(
                "tier1.onnx rtbl has unexpected dtype/shape: {other:?}"
            ));
        }
    }
    if let Some(rscal_in) = sess.inputs().iter().find(|i| i.name() == "rscal") {
        if let ValueType::Tensor { shape, .. } = rscal_in.dtype() {
            if shape.len() == 2 && shape[1] > 0 {
                ensure!(
                    shape[1] as usize == n_scalars,
                    "tier1.onnx rscal width {} != model n_scalars {n_scalars}",
                    shape[1]
                );
            }
        }
    }
    let rnecro_in = sess.inputs().iter().find(|i| i.name() == "rnecro");
    ensure!(
        rnecro_in.is_some() == per_side_necro,
        "tier1.onnx input mismatch: has rnecro={} but per_side_necro={per_side_necro}",
        rnecro_in.is_some()
    );
    if let Some(rn) = rnecro_in {
        if let ValueType::Tensor { shape, .. } = rn.dtype() {
            if shape.len() == 3 {
                if shape[1] > 0 {
                    ensure!(shape[1] as usize == 2, "tier1.onnx rnecro sides dim {} != 2", shape[1]);
                }
                if shape[2] > 0 {
                    ensure!(
                        shape[2] as usize == d_unit,
                        "tier1.onnx rnecro feature dim {} != model d_unit {d_unit}",
                        shape[2]
                    );
                }
            }
        }
    }
    let spells = is_spells_model(n_scalars);
    let rspell_in = sess.inputs().iter().find(|i| i.name() == "rspell");
    let rdur_in = sess.inputs().iter().find(|i| i.name() == "rdur");
    ensure!(
        rspell_in.is_some() == spells && rdur_in.is_some() == spells,
        "tier1.onnx input mismatch: has rspell={} rdur={} but spells_enabled={spells} (n_scalars={n_scalars})",
        rspell_in.is_some(),
        rdur_in.is_some()
    );
    for (name, inp) in [("rspell", rspell_in), ("rdur", rdur_in)] {
        if let Some(i) = inp {
            if let ValueType::Tensor { ty, .. } = i.dtype() {
                ensure!(
                    *ty == TensorElementType::Uint8,
                    "tier1.onnx {name} dtype {ty:?} != Uint8"
                );
            }
        }
    }
    Ok(())
}

fn ensure_tier2_folded_matches(
    sess: &Session,
    arb_roster: bool,
    arb_folded: bool,
    arb_compact: bool,
    c_hs: usize,
    d_unit: usize,
    n_scalars: usize,
    per_side_necro: bool,
) -> Result<()> {
    if !arb_roster {
        return Ok(());
    }
    let has_yh_base = sess.inputs().iter().any(|i| i.name() == "yh_base");
    ensure!(
        has_yh_base == arb_folded,
        "tier2.onnx input mismatch: has yh_base={has_yh_base} but arb_folded={arb_folded}"
    );
    let has_k_pack = sess.inputs().iter().any(|i| i.name() == "k_pack");
    ensure!(
        has_k_pack == arb_compact,
        "tier2.onnx input mismatch: has k_pack={has_k_pack} but arb_compact={arb_compact}"
    );
    if let Some(nscal_in) = sess.inputs().iter().find(|i| i.name() == "nscal") {
        if let ValueType::Tensor { ty, shape, .. } = nscal_in.dtype() {
            if shape.len() == 2 && shape[1] > 0 {
                ensure!(
                    shape[1] as usize == n_scalars,
                    "tier2.onnx nscal width {} != model n_scalars {n_scalars}",
                    shape[1]
                );
            }
            if arb_compact {
                ensure!(
                    *ty == TensorElementType::Float16,
                    "compact tier2.onnx nscal dtype {ty:?} != Float16"
                );
            }
        }
    }
    let unecro_in = sess.inputs().iter().find(|i| i.name() == "unecro");
    if arb_compact {
        ensure!(
            unecro_in.is_none(),
            "compact tier2.onnx must not take unecro input"
        );
        let ut0 = sess
            .inputs()
            .iter()
            .find(|i| i.name() == "ut0_pack")
            .ok_or_else(|| anyhow!("compact tier2.onnx missing ut0_pack input"))?;
        if let ValueType::Tensor { shape, .. } = ut0.dtype() {
            if shape.len() == 2 && shape[1] > 0 {
                let exp = ut0_pack_len_for(c_hs, d_unit);
                ensure!(
                    shape[1] as usize == exp,
                    "compact tier2.onnx ut0_pack dim {} != expected {exp} for c_hs={c_hs} d_unit={d_unit}",
                    shape[1]
                );
            }
        }
        for name in ["nfinal", "nflags", "nreinf"] {
            let inp = sess
                .inputs()
                .iter()
                .find(|i| i.name() == name)
                .ok_or_else(|| anyhow!("compact tier2.onnx missing {name} input"))?;
            if let ValueType::Tensor { ty, .. } = inp.dtype() {
                ensure!(
                    *ty == TensorElementType::Uint8,
                    "compact tier2.onnx {name} dtype {ty:?} != Uint8"
                );
            }
        }
        let spells = is_spells_model(n_scalars);
        let nspell_in = sess.inputs().iter().find(|i| i.name() == "nspell");
        let ndur_in = sess.inputs().iter().find(|i| i.name() == "ndur");
        ensure!(
            nspell_in.is_some() == spells && ndur_in.is_some() == spells,
            "compact tier2.onnx input mismatch: has nspell={} ndur={} but spells_enabled={spells}",
            nspell_in.is_some(),
            ndur_in.is_some()
        );
        for (name, inp) in [("nspell", nspell_in), ("ndur", ndur_in)] {
            if let Some(i) = inp {
                if let ValueType::Tensor { ty, .. } = i.dtype() {
                    ensure!(
                        *ty == TensorElementType::Uint8,
                        "compact tier2.onnx {name} dtype {ty:?} != Uint8"
                    );
                }
            }
        }
        let klv = sess
            .outputs()
            .iter()
            .find(|o| o.name() == "kid_lv")
            .ok_or_else(|| anyhow!("compact tier2.onnx missing kid_lv output"))?;
        if let ValueType::Tensor { ty, .. } = klv.dtype() {
            ensure!(
                *ty == TensorElementType::Float16,
                "compact tier2.onnx kid_lv dtype {ty:?} != Float16"
            );
        }
    } else if arb_folded {
        ensure!(
            unecro_in.is_none(),
            "folded tier2.onnx must not take unecro input"
        );
        if let Some(utbl16_in) = sess.inputs().iter().find(|i| i.name() == "utbl16") {
            if let ValueType::Tensor { shape, .. } = utbl16_in.dtype() {
                if shape.len() == 3 && shape[2] > 0 {
                    let d_pad = d_unit_pad_for(d_unit);
                    ensure!(
                        shape[2] as usize == d_pad,
                        "tier2.onnx utbl16 feature dim {} != d_unit_pad ({d_pad})",
                        shape[2]
                    );
                }
            }
        }
    } else {
        ensure!(
            unecro_in.is_some() == per_side_necro,
            "unfolded tier2.onnx input mismatch: has unecro={} but per_side_necro={per_side_necro}",
            unecro_in.is_some()
        );
        if let Some(un) = unecro_in {
            if let ValueType::Tensor { shape, .. } = un.dtype() {
                if shape.len() == 3 {
                    if shape[1] > 0 {
                        ensure!(shape[1] as usize == 2, "tier2.onnx unecro sides dim {} != 2", shape[1]);
                    }
                    if shape[2] > 0 {
                        ensure!(
                            shape[2] as usize == d_unit,
                            "tier2.onnx unecro feature dim {} != model d_unit {d_unit}",
                            shape[2]
                        );
                    }
                }
            }
        }
        if let Some(utbl_in) = sess.inputs().iter().find(|i| i.name() == "utbl") {
            if let ValueType::Tensor { shape, .. } = utbl_in.dtype() {
                if shape.len() == 3 && shape[2] > 0 {
                    ensure!(
                        shape[2] as usize == d_unit,
                        "tier2.onnx utbl feature dim {} != model d_unit {d_unit}",
                        shape[2]
                    );
                }
            }
        }
        let spells = is_spells_model(n_scalars);
        let udur_in = sess.inputs().iter().find(|i| i.name() == "udur");
        let nspell_in = sess.inputs().iter().find(|i| i.name() == "nspell");
        let ndur_in = sess.inputs().iter().find(|i| i.name() == "ndur");
        ensure!(
            udur_in.is_some() == spells
                && nspell_in.is_some() == spells
                && ndur_in.is_some() == spells,
            "unfolded tier2.onnx input mismatch: has udur={} nspell={} ndur={} but spells_enabled={spells}",
            udur_in.is_some(),
            nspell_in.is_some(),
            ndur_in.is_some()
        );
        for (name, inp) in [("udur", udur_in), ("nspell", nspell_in), ("ndur", ndur_in)] {
            if let Some(i) = inp {
                if let ValueType::Tensor { ty, .. } = i.dtype() {
                    ensure!(
                        *ty == TensorElementType::Uint8,
                        "unfolded tier2.onnx {name} dtype {ty:?} != Uint8"
                    );
                }
            }
        }
    }
    Ok(())
}

fn ensure_tier2_energy_matches(
    sess: &Session,
    c_hs: usize,
    d_unit: usize,
    n_scalars: usize,
) -> Result<()> {
    for req in ["yh_base", "ut0_pack", "hidx", "nfinal", "nflags", "nreinf", "nscal"] {
        ensure!(
            sess.inputs().iter().any(|i| i.name() == req),
            "tier2_energy.onnx missing required input {req}"
        );
    }
    let spells = is_spells_model(n_scalars);
    let nspell_in = sess.inputs().iter().find(|i| i.name() == "nspell");
    let ndur_in = sess.inputs().iter().find(|i| i.name() == "ndur");
    ensure!(
        nspell_in.is_some() == spells && ndur_in.is_some() == spells,
        "tier2_energy.onnx input mismatch: has nspell={} ndur={} but spells_enabled={spells}",
        nspell_in.is_some(),
        ndur_in.is_some()
    );
    for (name, inp) in [("nspell", nspell_in), ("ndur", ndur_in)] {
        if let Some(i) = inp {
            if let ValueType::Tensor { ty, .. } = i.dtype() {
                ensure!(
                    *ty == TensorElementType::Uint8,
                    "tier2_energy.onnx {name} dtype {ty:?} != Uint8"
                );
            }
        }
    }
    for req in ["v2", "energy"] {
        ensure!(
            sess.outputs().iter().any(|o| o.name() == req),
            "tier2_energy.onnx missing required output {req}"
        );
    }
    if let Some(ut0) = sess.inputs().iter().find(|i| i.name() == "ut0_pack") {
        if let ValueType::Tensor { shape, .. } = ut0.dtype() {
            if shape.len() == 2 && shape[1] > 0 {
                let exp = ut0_pack_len_for(c_hs, d_unit);
                ensure!(
                    shape[1] as usize == exp,
                    "tier2_energy.onnx ut0_pack dim {} != expected {exp}",
                    shape[1]
                );
            }
        }
    }
    if let Some(ns_in) = sess.inputs().iter().find(|i| i.name() == "nscal") {
        if let ValueType::Tensor { ty, shape, .. } = ns_in.dtype() {
            ensure!(
                *ty == TensorElementType::Float16,
                "tier2_energy.onnx nscal dtype {ty:?} != Float16"
            );
            if shape.len() == 2 && shape[1] > 0 {
                ensure!(
                    shape[1] as usize == n_scalars,
                    "tier2_energy.onnx nscal width {} != model n_scalars {n_scalars}",
                    shape[1]
                );
            }
        }
    }
    Ok(())
}

fn build_plain_session(
    cfg: &PlainSessionCfg,
    name: &str,
    lv_slots: usize,
    min: String,
    opt: String,
    max: String,
) -> Result<Session> {
    let p = cfg.dir.join(name);
    ensure!(p.is_file(), "missing ONNX model: {}", p.display());
    let t1_quant = if name == "tier1.onnx" {
        cfg.t1_quant
    } else {
        T1Quant::Fp16
    };
    let use_int8 = t1_quant.is_int8();
    let raw_stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or(name);
    let stem = trt_t1_cache_stem(raw_stem, t1_quant);
    let cache = cfg
        .dir
        .join(trt_cache_name_ext(
            &stem,
            cfg.sparse_planes,
            cfg.n_scalars,
            lv_slots,
            cfg.arb_roster,
            cfg.arb_folded,
            cfg.arb_compact,
            cfg.c,
            cfg.d_unit,
        ))
        .to_string_lossy()
        .into_owned();
    if cfg.ep == "trt" {
        let arch_sig = trt_arch_sig_with_quant(
            cfg.sparse_planes,
            cfg.n_scalars,
            lv_slots,
            cfg.arb_roster,
            cfg.arb_folded,
            cfg.arb_compact,
            cfg.c,
            cfg.d_unit,
            t1_quant,
        );
        // One engine for every shape. The CUDA EP returned wrong
        // values (NaN, or another row's) for some shapes of the
        // one-graph export whose inputs were fine on the CPU EP.
        build_trt_profile_int8_with_opts(
            &p,
            cfg.fp16,
            use_int8,
            &cache,
            &min,
            &opt,
            &max,
            TrtBuildOpts {
                timing_subdir: Some(&arch_sig),
                ..TrtBuildOpts::default()
            },
        )
    } else {
        build_ort(&p, &cfg.ep, cfg.fp16, &cache)
    }
}

fn build_plain_s1(cfg: &PlainSessionCfg) -> Result<Session> {
    let sess = if cfg.arb_roster {
        let d_unit = cfg.d_unit;
        let ns = cfg.n_scalars;
        let psn = cfg.per_side_necro;
        let p1 = |b: usize| tier1_profile_str_arb(b, ns, d_unit, psn);
        build_plain_session(
            cfg,
            "tier1.onnx",
            cfg.lv_slots,
            p1(1),
            p1(128),
            p1(MAX_ROWS),
        )?
    } else {
        let p1 = |b: usize| tier1_profile_str(b, cfg.n_scalars);
        build_plain_session(
            cfg,
            "tier1.onnx",
            NET_SLOTS_V46,
            p1(1),
            p1(128),
            p1(MAX_ROWS),
        )?
    };
    ensure_tier1_d_unit_matches(
        &sess,
        cfg.arb_roster,
        cfg.d_unit,
        cfg.n_scalars,
        cfg.per_side_necro,
    )?;
    Ok(sess)
}

fn build_plain_s2(cfg: &PlainSessionCfg) -> Result<Session> {
    let c = cfg.c;
    let d_unit = cfg.d_unit;
    let ns = cfg.n_scalars;
    let psn = cfg.per_side_necro;
    let sess = if cfg.arb_roster && cfg.arb_compact {
        let p2 = |b: usize, t: usize, u: usize| {
            tier2_profile_str_arb_compact_for(b, t, u, c, ns, d_unit)
        };
        build_plain_session(
            cfg,
            "tier2.onnx",
            cfg.lv_slots,
            p2(1, 1, 1),
            p2(1024, 32 * 1024, 64),
            p2(MAX_ROWS, MAX_TOTAL_KIDS, MAX_ROWS),
        )?
    } else if cfg.arb_roster && cfg.arb_folded {
        let p2 = |b: usize, t: usize, u: usize| {
            tier2_profile_str_arb_folded_for(b, t, u, c, ns, d_unit)
        };
        build_plain_session(
            cfg,
            "tier2.onnx",
            cfg.lv_slots,
            p2(1, 1, 1),
            p2(1024, 32 * 1024, 64),
            p2(MAX_ROWS, MAX_TOTAL_KIDS, MAX_ROWS),
        )?
    } else if cfg.arb_roster {
        let p2 = |b: usize, t: usize, u: usize| tier2_profile_str_arb(b, t, u, c, ns, d_unit, psn);
        build_plain_session(
            cfg,
            "tier2.onnx",
            cfg.lv_slots,
            p2(1, 1, 1),
            p2(1024, 32 * 1024, 64),
            p2(MAX_ROWS, MAX_TOTAL_KIDS, MAX_ROWS),
        )?
    } else {
        let gather = cfg.gather;
        let p2 = |b: usize, t: usize, u: usize| tier2_profile_str(b, t, u, c, gather, ns);
        build_plain_session(
            cfg,
            "tier2.onnx",
            cfg.lv_slots,
            p2(1, 1, 1),
            p2(1024, 32 * 1024, 64),
            p2(MAX_ROWS, MAX_TOTAL_KIDS, MAX_ROWS),
        )?
    };
    ensure_tier2_folded_matches(
        &sess,
        cfg.arb_roster,
        cfg.arb_folded,
        cfg.arb_compact,
        cfg.c,
        cfg.d_unit,
        cfg.n_scalars,
        cfg.per_side_necro,
    )?;
    Ok(sess)
}

fn build_plain_s2e(cfg: &PlainSessionCfg) -> Result<Session> {
    ensure!(
        cfg.has_t2_energy,
        "tier2_energy.onnx requested but model does not have split ehead"
    );
    let c = cfg.c;
    let d_unit = cfg.d_unit;
    let ns = cfg.n_scalars;
    let pe = |b: usize, u: usize| tier2_energy_profile_str_for(b, u, c, ns, d_unit);
    let sess = build_plain_session(
        cfg,
        "tier2_energy.onnx",
        cfg.lv_slots,
        pe(1, 1),
        pe(64, 64),
        pe(MAX_ROWS, MAX_ROWS),
    )?;
    ensure_tier2_energy_matches(&sess, cfg.c, cfg.d_unit, cfg.n_scalars)?;
    Ok(sess)
}

/// Plain (non-CUDA-graph) fallback sessions: eagerly initialized when CUDA
/// graphs are off, or lazily built on first fallback when CUDA graphs are on.
struct PlainSessions {
    s1: Option<Session>,
    s2: Option<Session>,
    s2e: Option<Session>,
    cfg: Option<PlainSessionCfg>,
}

impl PlainSessions {
    fn eager(s1: Session, s2: Session) -> Self {
        PlainSessions {
            s1: Some(s1),
            s2: Some(s2),
            s2e: None,
            cfg: None,
        }
    }

    fn eager_with_energy(s1: Session, s2: Session, s2e: Option<Session>) -> Self {
        PlainSessions {
            s1: Some(s1),
            s2: Some(s2),
            s2e,
            cfg: None,
        }
    }

    fn lazy(cfg: PlainSessionCfg) -> Self {
        PlainSessions {
            s1: None,
            s2: None,
            s2e: None,
            cfg: Some(cfg),
        }
    }

    fn s1(&mut self) -> Result<&mut Session> {
        if self.s1.is_none() {
            let cfg = self
                .cfg
                .as_ref()
                .ok_or_else(|| anyhow!("missing plain tier-1 session config"))?;
            let _g = cfg.build_mu.lock().unwrap_or_else(|p| p.into_inner());
            self.s1 = Some(build_plain_s1(cfg)?);
        }
        Ok(self.s1.as_mut().expect("s1 initialized"))
    }

    fn s2(&mut self) -> Result<&mut Session> {
        if self.s2.is_none() {
            let cfg = self
                .cfg
                .as_ref()
                .ok_or_else(|| anyhow!("missing plain tier-2 session config"))?;
            let _g = cfg.build_mu.lock().unwrap_or_else(|p| p.into_inner());
            self.s2 = Some(build_plain_s2(cfg)?);
        }
        Ok(self.s2.as_mut().expect("s2 initialized"))
    }

    fn s2e(&mut self) -> Result<&mut Session> {
        if self.s2e.is_none() {
            let cfg = self
                .cfg
                .as_ref()
                .ok_or_else(|| anyhow!("missing plain tier-2 energy session config"))?;
            let _g = cfg.build_mu.lock().unwrap_or_else(|p| p.into_inner());
            self.s2e = Some(build_plain_s2e(cfg)?);
        }
        Ok(self.s2e.as_mut().expect("s2e initialized"))
    }
}

/// Pick `(bucket_idx, take_rows)` for `rem` remaining tier-1 rows from sorted
/// ascending `buckets` (returns `None` when `rem == 0` or no positive bucket).
#[inline]
fn pick_tier1_chunk(rem: usize, buckets: &[usize]) -> Option<(usize, usize)> {
    if rem == 0 {
        return None;
    }
    let max_idx = buckets.iter().rposition(|&b| b > 0)?;
    let idx = buckets
        .iter()
        .position(|&b| b >= rem)
        .unwrap_or(max_idx);
    Some((idx, rem.min(buckets[idx])))
}

/// Number of trunk images to copy D2H for a tier-1 chunk covering `[off..off + take)`
/// when only the leading `[0..n1_trunks)` rows need trunks.
#[inline]
fn tier1_chunk_h_take(n1_trunks: usize, off: usize, take: usize) -> usize {
    n1_trunks.saturating_sub(off).min(take)
}

/// Plan CUDA-graph replay chunks `(bucket_idx, row_off, row_len)` for `n1`
/// tier-1 rows given sorted ascending bucket capacities `buckets`.
#[cfg(test)]
fn plan_tier1_chunks(n1: usize, buckets: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut plan = Vec::new();
    let mut off = 0usize;
    while let Some((idx, take)) = pick_tier1_chunk(n1 - off, buckets) {
        plan.push((idx, off, take));
        off += take;
    }
    plan
}

/// Partition `[0..b.n2())` into contiguous row/kid chunks `(r0, r1, k0, k1)`
/// each fitting within `(max_rows, max_kids, max_trunks)` distinct trunks.
/// Returns `None` if any single row exceeds those limits.
fn plan_t2_chunks(
    b: &Batch,
    max_rows: usize,
    max_kids: usize,
    max_trunks: usize,
) -> Option<Vec<(usize, usize, usize, usize)>> {
    let n2 = b.n2();
    if max_rows == 0 || max_kids == 0 || max_trunks == 0 {
        return None;
    }
    let mut chunks = Vec::new();
    let check_trunks = max_trunks < max_rows;
    let mut seen: HashMap<HsKey, (), FastFixedState> =
        HashMap::with_hasher(FastFixedState::with_seed(0x7432_6368_756e_6b31));
    let mut r = 0usize;
    let mut k = 0usize;
    while r < n2 {
        let r0 = r;
        let k0 = k;
        let mut rows = 0usize;
        let mut kids = 0usize;
        if check_trunks {
            seen.clear();
        }
        while r < n2 {
            let rk = b.kids_len[r] as usize;
            if check_trunks {
                let key = batch_trunk_key(b, r);
                let add_trunk = usize::from(!seen.contains_key(&key));
                if rows > 0
                    && (rows + 1 > max_rows
                        || (kids + rk).max(1) > max_kids
                        || seen.len() + add_trunk > max_trunks)
                {
                    break;
                }
                if rows == 0 && (1 > max_rows || rk.max(1) > max_kids || 1 > max_trunks) {
                    return None;
                }
                seen.insert(key, ());
            } else {
                if rows > 0 && (rows + 1 > max_rows || (kids + rk).max(1) > max_kids) {
                    break;
                }
                if rows == 0 && (1 > max_rows || rk.max(1) > max_kids) {
                    return None;
                }
            }
            rows += 1;
            kids += rk;
            k += rk;
            r += 1;
        }
        chunks.push((r0, r, k0, k));
    }
    Some(chunks)
}

/// Build local flattened `scratch.kid` for rows `[r0..r1)` starting at kid
/// offset `k0` in `b.kids_flat`, returning `(t, k1)`.
fn prepare_t2_kid(
    b: &Batch,
    r0: usize,
    r1: usize,
    k0: usize,
    scratch: &mut RunScratch,
) -> (usize, usize) {
    let per_row = (CELLS * if b.slots > 0 { b.slots } else { SLOTS }) as i32;
    let total_kids: usize = b.kids_len[r0..r1].iter().map(|&l| l as usize).sum();
    let k1 = k0 + total_kids;
    if total_kids == 0 {
        scratch.kid.clear();
        scratch.kid.push(0);
        return (1, k1);
    }
    ensure_len(&mut scratch.kid, total_kids, 0);
    scratch.kid.truncate(total_kids);
    let mut src_off = k0;
    let mut dst_off = 0usize;
    let mut base = 0i32;
    for &len in &b.kids_len[r0..r1] {
        let len = len as usize;
        let src = &b.kids_flat[src_off..src_off + len];
        let dst = &mut scratch.kid[dst_off..dst_off + len];
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = base + s;
        }
        src_off += len;
        dst_off += len;
        base += per_row;
    }
    (total_kids, k1)
}

/// Build local flattened `scratch.kid`, `scratch.hidx`, and (when `gather`)
/// `scratch.uniq_pos` (global indices into `b.trunk`) for rows `[r0..r1)`
/// starting at kid offset `k0` in `b.kids_flat`, returning `(nh, t, k1)`.
fn prepare_t2_range_indices(
    b: &Batch,
    r0: usize,
    r1: usize,
    k0: usize,
    gather: bool,
    scratch: &mut RunScratch,
) -> (usize, usize, usize) {
    const _: () = assert!(align_of::<f16>() >= 2);
    let n2 = r1 - r0;
    let (t, k1) = prepare_t2_kid(b, r0, r1, k0, scratch);
    scratch.hidx.clear();
    if scratch.hidx.capacity() < n2 {
        scratch.hidx.reserve(n2 - scratch.hidx.len());
    }
    let nh = if gather {
        scratch.seen.clear();
        scratch.uniq_pos.clear();
        if scratch.seen.capacity() < n2 {
            scratch.seen.reserve(n2 - scratch.seen.len());
        }
        if scratch.uniq_pos.capacity() < n2 {
            scratch.uniq_pos.reserve(n2 - scratch.uniq_pos.len());
        }
        // One image per distinct trunk: a given trunk by its allocation
        // (a lattice hands the same one to all its expansions), a
        // computed one by its tier-1 row.
        for pos in r0..r1 {
            let key = batch_trunk_key(b, pos);
            let next_id = scratch.uniq_pos.len() as i32;
            let u = *scratch.seen.entry(key).or_insert_with(|| {
                scratch.uniq_pos.push(pos as u32);
                next_id
            });
            scratch.hidx.push(u);
        }
        scratch.uniq_pos.len()
    } else {
        n2
    };
    (nh, t, k1)
}

/// Build flattened `scratch.kid`, `scratch.hidx`, and (when `gather`)
/// `scratch.uniq_pos` for `b`, returning `(nh, t)`.
fn prepare_t2_indices(b: &Batch, gather: bool, scratch: &mut RunScratch) -> Result<(usize, usize)> {
    let n2 = b.n2();
    let total_kids = b.kids_flat.len();
    ensure!(
        n2 <= MAX_ROWS && total_kids <= MAX_TOTAL_KIDS,
        "tier-2 batch {n2} rows, {total_kids} kids over the profile"
    );
    let (nh, t, _) = prepare_t2_range_indices(b, 0, n2, 0, gather, scratch);
    Ok((nh, t))
}

/// Gather trunk images into the reusable `scratch.h` buffer (used whenever the
/// call does not take the direct-to-pinned CUDA-graph path).
fn materialize_t2_h(b: &Batch, c: usize, gather: bool, scratch: &mut RunScratch) {
    let hw = c * CELLS;
    let nh = if gather {
        scratch.uniq_pos.len()
    } else {
        b.trunk.len()
    };
    let need = nh * hw;
    scratch.h.clear();
    if scratch.h.capacity() < need {
        scratch.h.reserve(need - scratch.h.len());
    }
    if gather {
        for &pos in &scratch.uniq_pos {
            let img: &[f16] = match &b.trunk[pos as usize] {
                TrunkSrc::Given(x) => x,
                TrunkSrc::Row(i) => &scratch.out_h[*i],
            };
            scratch.h.extend_from_slice(img);
        }
    } else {
        for tr in &b.trunk {
            let img: &[f16] = match tr {
                TrunkSrc::Given(x) => x,
                TrunkSrc::Row(i) => &scratch.out_h[*i],
            };
            scratch.h.extend_from_slice(img);
        }
    }
}

/// Pack one `arb24` kid `(row, cell, slot)` into the 6 `V3b` UltraSparse
/// inputs `(k_slot, k_src, k_dst, k_mv_scale, k_sp_idx, k_sp_mask)`.
#[cfg(test)]
#[inline]
fn pack_arb_folded_kid(row: usize, cell: usize, slot: usize) -> (i32, i32, i32, f32, i32, f32) {
    debug_assert!(cell < CELLS);
    debug_assert!(slot < NET_SLOTS_ARB);
    let k_src = (row * CELLS + cell) as i32;
    let (k_dst, k_mv_scale) = if (MOVE_OFF..MOVE_OFF + MOVE_SLOTS).contains(&slot) {
        let dst = MOVE_DEST[cell][slot - MOVE_OFF];
        if dst != NO_CELL {
            ((row * CELLS + usize::from(dst)) as i32, ARB_MV_SCALE)
        } else {
            (k_src, 0.0)
        }
    } else if slot == EXILE_SLOT_ARB {
        (k_src, ARB_MV_SCALE)
    } else {
        (k_src, 0.0)
    };
    let (k_sp_idx, k_sp_mask) = if (ARB_SPAWN_SLOT_START..ARB_SPAWN_SLOT_END).contains(&slot) {
        (
            (row * MAX_ROSTER_SLOTS + (slot - ARB_SPAWN_SLOT_START)) as i32,
            1.0,
        )
    } else {
        ((row * MAX_ROSTER_SLOTS) as i32, 0.0)
    };
    (slot as i32, k_src, k_dst, k_mv_scale, k_sp_idx, k_sp_mask)
}

fn clear_and_reserve_folded_kids(scratch: &mut RunScratch, need: usize) {
    let prep_i = |v: &mut Vec<i32>| {
        v.clear();
        if v.capacity() < need {
            v.reserve(need - v.len());
        }
    };
    let prep_f = |v: &mut Vec<f32>| {
        v.clear();
        if v.capacity() < need {
            v.reserve(need - v.len());
        }
    };
    prep_i(&mut scratch.k_slot);
    prep_i(&mut scratch.k_src);
    prep_i(&mut scratch.k_dst);
    prep_f(&mut scratch.k_mv_scale);
    prep_i(&mut scratch.k_sp_idx);
    prep_f(&mut scratch.k_sp_mask);
}

fn pad_folded_kids_tail(scratch: &mut RunScratch, out_len: usize) {
    if scratch.k_slot.len() < out_len {
        scratch.k_slot.resize(out_len, 0);
        scratch.k_src.resize(out_len, 0);
        scratch.k_dst.resize(out_len, 0);
        scratch.k_mv_scale.resize(out_len, 0.0);
        scratch.k_sp_idx.resize(out_len, 0);
        scratch.k_sp_mask.resize(out_len, 0.0);
    }
}

/// Source slice of `V3b` UltraSparse kids for either direct-to-`pin_in` packing or
/// scratch fallback packing. Prefers worker-packed [`PackedKid`] when present and
/// falls back seamlessly to `kids_flat` for synthetic/legacy callers.
#[derive(Clone, Copy)]
enum FoldedKidsSrc<'a> {
    Rows {
        kids_len: &'a [u32],
        packed: &'a [PackedKid],
        flat: &'a [i32],
        k0: usize,
        slots: usize,
    },
    SingleRow {
        packed: &'a [PackedKid],
        flat: &'a [i32],
        slots: usize,
    },
}

impl<'a> FoldedKidsSrc<'a> {
    #[inline]
    fn from_batch_rows(b: &'a Batch, r0: usize, r1: usize, k0: usize) -> Self {
        let packed = b
            .arb
            .as_ref()
            .map_or(&[][..], |a| a.packed_kids.as_slice());
        FoldedKidsSrc::Rows {
            kids_len: &b.kids_len[r0..r1],
            packed,
            flat: &b.kids_flat,
            k0,
            slots: b.slots,
        }
    }

    #[inline]
    fn from_batch_single_row(b: &'a Batch, off: usize, end: usize) -> Self {
        match b.arb.as_ref() {
            Some(a) if !a.packed_kids.is_empty() => FoldedKidsSrc::SingleRow {
                packed: &a.packed_kids[off..end],
                flat: &[],
                slots: b.slots,
            },
            _ => FoldedKidsSrc::SingleRow {
                packed: &[],
                flat: &b.kids_flat[off..end],
                slots: b.slots,
            },
        }
    }

    #[inline]
    fn total_kids(&self) -> usize {
        match self {
            FoldedKidsSrc::Rows { kids_len, .. } => kids_len.iter().map(|&l| l as usize).sum(),
            FoldedKidsSrc::SingleRow { packed, flat, .. } => {
                if !packed.is_empty() {
                    packed.len()
                } else {
                    flat.len()
                }
            }
        }
    }
}

fn prepare_t2_folded_kids_from_src(
    src: FoldedKidsSrc<'_>,
    pad_to: usize,
    scratch: &mut RunScratch,
) -> usize {
    let total_kids = src.total_kids();
    let out_len = total_kids.max(1).max(pad_to);
    clear_and_reserve_folded_kids(scratch, out_len);
    match src {
        FoldedKidsSrc::Rows {
            kids_len,
            packed,
            flat,
            k0,
            slots,
        } => {
            let mut src_off = k0;
            if !packed.is_empty() {
                for (local_r, &len_u32) in kids_len.iter().enumerate() {
                    let len = len_u32 as usize;
                    for &pk in &packed[src_off..src_off + len] {
                        let (ks, ksrc, kdst, kmv, kspi, kspm) = pk.unpack(local_r);
                        scratch.k_slot.push(ks);
                        scratch.k_src.push(ksrc);
                        scratch.k_dst.push(kdst);
                        scratch.k_mv_scale.push(kmv);
                        scratch.k_sp_idx.push(kspi);
                        scratch.k_sp_mask.push(kspm);
                    }
                    src_off += len;
                }
            } else {
                for (local_r, &len_u32) in kids_len.iter().enumerate() {
                    let len = len_u32 as usize;
                    for &cs_i32 in &flat[src_off..src_off + len] {
                        let (ks, ksrc, kdst, kmv, kspi, kspm) =
                            PackedKid::from_flat(cs_i32, slots).unpack(local_r);
                        scratch.k_slot.push(ks);
                        scratch.k_src.push(ksrc);
                        scratch.k_dst.push(kdst);
                        scratch.k_mv_scale.push(kmv);
                        scratch.k_sp_idx.push(kspi);
                        scratch.k_sp_mask.push(kspm);
                    }
                    src_off += len;
                }
            }
        }
        FoldedKidsSrc::SingleRow {
            packed,
            flat,
            slots,
        } => {
            if !packed.is_empty() {
                for &pk in packed {
                    let (ks, ksrc, kdst, kmv, kspi, kspm) = pk.unpack(0);
                    scratch.k_slot.push(ks);
                    scratch.k_src.push(ksrc);
                    scratch.k_dst.push(kdst);
                    scratch.k_mv_scale.push(kmv);
                    scratch.k_sp_idx.push(kspi);
                    scratch.k_sp_mask.push(kspm);
                }
            } else {
                for &cs_i32 in flat {
                    let (ks, ksrc, kdst, kmv, kspi, kspm) =
                        PackedKid::from_flat(cs_i32, slots).unpack(0);
                    scratch.k_slot.push(ks);
                    scratch.k_src.push(ksrc);
                    scratch.k_dst.push(kdst);
                    scratch.k_mv_scale.push(kmv);
                    scratch.k_sp_idx.push(kspi);
                    scratch.k_sp_mask.push(kspm);
                }
            }
        }
    }
    pad_folded_kids_tail(scratch, out_len);
    out_len
}

/// Pack `V3b` UltraSparse kid tensors for rows `[r0..r1)` starting at kid offset `k0`,
/// padding dummy kids with zeros up to `pad_to.max(real_kids.max(1))`.
/// Returns `(out_len, k1)`.
fn prepare_t2_folded_kids(
    b: &Batch,
    r0: usize,
    r1: usize,
    k0: usize,
    pad_to: usize,
    scratch: &mut RunScratch,
) -> (usize, usize) {
    let src = FoldedKidsSrc::from_batch_rows(b, r0, r1, k0);
    let total_kids = src.total_kids();
    let out_len = prepare_t2_folded_kids_from_src(src, pad_to, scratch);
    (out_len, k0 + total_kids)
}

/// Pack `V3b` UltraSparse kid tensors for a single-row (`row = 0`) kid slice,
/// padding dummy kids with zeros up to `pad_to.max(kids_slice.len().max(1))`.
#[cfg(test)]
fn prepare_t2_folded_kids_slice(
    kids_slice: &[i32],
    pad_to: usize,
    scratch: &mut RunScratch,
) -> usize {
    prepare_t2_folded_kids_from_src(
        FoldedKidsSrc::SingleRow {
            packed: &[],
            flat: kids_slice,
            slots: NET_SLOTS_ARB,
        },
        pad_to,
        scratch,
    )
}

/// Build only `scratch.hidx` and `scratch.uniq_pos` for an `arb24` range `[r0..r1)`
/// (without populating `scratch.k_*`, since `V3b` graphs pack kids straight into `pin_in`).
/// Returns `(nh, t, k1)`.
fn prepare_t2_range_trunks_only(
    b: &Batch,
    r0: usize,
    r1: usize,
    k0: usize,
    scratch: &mut RunScratch,
) -> (usize, usize, usize) {
    let n2 = r1 - r0;
    let total_kids: usize = b.kids_len[r0..r1].iter().map(|&l| l as usize).sum();
    let k1 = k0 + total_kids;
    scratch.hidx.clear();
    if scratch.hidx.capacity() < n2 {
        scratch.hidx.reserve(n2 - scratch.hidx.len());
    }
    scratch.seen.clear();
    scratch.uniq_pos.clear();
    if scratch.seen.capacity() < n2 {
        scratch.seen.reserve(n2 - scratch.seen.len());
    }
    if scratch.uniq_pos.capacity() < n2 {
        scratch.uniq_pos.reserve(n2 - scratch.uniq_pos.len());
    }
    for pos in r0..r1 {
        let key = batch_trunk_key(b, pos);
        let next_id = scratch.uniq_pos.len() as i32;
        let u = *scratch.seen.entry(key).or_insert_with(|| {
            scratch.uniq_pos.push(pos as u32);
            next_id
        });
        scratch.hidx.push(u);
    }
    (scratch.uniq_pos.len(), total_kids.max(1), k1)
}

/// Build `scratch.hidx`, `scratch.uniq_pos`, and either legacy `scratch.kid` or
/// `V3b` sparse kid tensors for an `arb24` range `[r0..r1)`, returning `(nh, t, k1)`.
fn prepare_t2_range_indices_arb(
    b: &Batch,
    r0: usize,
    r1: usize,
    k0: usize,
    arb_folded: bool,
    scratch: &mut RunScratch,
) -> (usize, usize, usize) {
    if !arb_folded {
        return prepare_t2_range_indices(b, r0, r1, k0, true, scratch);
    }
    let (nh, _, _) = prepare_t2_range_trunks_only(b, r0, r1, k0, scratch);
    let (t, k1) = prepare_t2_folded_kids(b, r0, r1, k0, 0, scratch);
    (nh, t, k1)
}

/// Materialize gathered unique-turn metadata (`uboard`, `uterr`, `utbl`, `ut0_ctx`,
/// `ut0_slot`, plus `unecro` when `per_side_necro`) for `scratch.uniq_pos` when running `arb24` without `HsCache`.
fn materialize_t2_arb_meta(
    arb: &ArbBatch,
    d_unit: usize,
    per_side_necro: bool,
    spells: bool,
    scratch: &mut RunScratch,
) {
    let nh = scratch.uniq_pos.len();
    let tbl_stride = MAX_ROSTER_SLOTS * d_unit;
    let necro_stride = 2 * d_unit;
    scratch.arb_uboard.clear();
    scratch.arb_uterr.clear();
    scratch.arb_utbl.clear();
    scratch.arb_ut0_ctx.clear();
    scratch.arb_ut0_slot.clear();
    scratch.arb_unecro.clear();
    scratch.arb_udur.clear();
    let reserve_i = |v: &mut Vec<i32>, need: usize| {
        if v.capacity() < need {
            v.reserve(need - v.len());
        }
    };
    let reserve_f = |v: &mut Vec<f32>, need: usize| {
        if v.capacity() < need {
            v.reserve(need - v.len());
        }
    };
    reserve_i(&mut scratch.arb_uboard, nh * CELLS);
    reserve_i(&mut scratch.arb_uterr, nh * CELLS);
    reserve_f(&mut scratch.arb_utbl, nh * tbl_stride);
    reserve_f(&mut scratch.arb_ut0_ctx, nh * T0_CTX_DIM);
    reserve_f(&mut scratch.arb_ut0_slot, nh * MAX_ROSTER_SLOTS * T0_SLOT_DIM);
    if per_side_necro {
        reserve_f(&mut scratch.arb_unecro, nh * necro_stride);
    }
    if spells && scratch.arb_udur.capacity() < nh * RDUR_LEN {
        scratch.arb_udur.reserve(nh * RDUR_LEN - scratch.arb_udur.len());
    }
    for &pos in &scratch.uniq_pos {
        let m = &arb.turn_meta[pos as usize];
        let u = m
            .unfolded
            .as_ref()
            .expect("unfolded ArbTurnMeta required for non-folded arb24");
        scratch.arb_uboard.extend_from_slice(&u.rboard);
        scratch.arb_uterr.extend_from_slice(&u.rterr);
        debug_assert_eq!(m.t0.rtbl_flat.len(), tbl_stride);
        scratch.arb_utbl.extend_from_slice(&m.t0.rtbl_flat);
        scratch.arb_ut0_ctx.extend_from_slice(&m.t0.ctx);
        for row in &m.t0.slot {
            scratch.arb_ut0_slot.extend_from_slice(row);
        }
        if per_side_necro {
            debug_assert_eq!(m.t0.rnecro_flat.len(), necro_stride);
            scratch.arb_unecro.extend_from_slice(&m.t0.rnecro_flat);
        }
        if spells {
            for cell in &u.rdur {
                scratch.arb_udur.extend_from_slice(cell);
            }
        }
    }
}

/// Materialize gathered unique-turn `V3b` folded `f16` buffers (`ufinal48`, `ureinf48`,
/// `utbl16`, `uslot_fc`, `ustat_b`) for `scratch.uniq_pos` when running without `HsCache`.
#[cfg_attr(not(test), allow(dead_code))]
fn materialize_t2_arb_folded_meta(
    arb: &ArbBatch,
    c_hs: usize,
    scratch: &mut RunScratch,
) -> Result<()> {
    materialize_t2_arb_folded_meta_for(arb, c_hs, D_UNIT, scratch)
}

fn materialize_t2_arb_folded_meta_for(
    arb: &ArbBatch,
    c_hs: usize,
    d_unit: usize,
    scratch: &mut RunScratch,
) -> Result<()> {
    let nh = scratch.uniq_pos.len();
    let d_pad = d_unit_pad_for(d_unit);
    let prep = |v: &mut Vec<f16>, need: usize| {
        v.clear();
        if v.capacity() < need {
            v.reserve(need - v.len());
        }
    };
    prep(&mut scratch.arb_ufinal48, nh * ARB_FINAL_LUT_ROWS * c_hs);
    prep(&mut scratch.arb_ureinf48, nh * ARB_REINF_LUT_ROWS * c_hs);
    prep(&mut scratch.arb_utbl16, nh * MAX_ROSTER_SLOTS * d_pad);
    prep(&mut scratch.arb_uslot_fc, nh * MAX_ROSTER_SLOTS * T0_SLOT_DIM);
    prep(&mut scratch.arb_ustat_b, nh * MAX_ROSTER_SLOTS * 2);
    for &pos in &scratch.uniq_pos {
        let f = arb.turn_meta[pos as usize]
            .t0
            .folded
            .as_ref()
            .ok_or_else(|| anyhow!("missing T0Folded buffers in arb_folded mode"))?;
        scratch.arb_ufinal48.extend_from_slice(&f.final48);
        scratch.arb_ureinf48.extend_from_slice(&f.reinf48);
        scratch.arb_utbl16.extend_from_slice(&f.tbl16);
        scratch.arb_uslot_fc.extend_from_slice(&f.slot_fc);
        scratch.arb_ustat_b.extend_from_slice(&f.stat_b);
    }
    Ok(())
}

/// Materialize gathered unique-turn Wave-1 compact `ut0_pack` buffer (`U * ut0_pack_len_for(c_hs, d_unit)`)
/// for `scratch.uniq_pos` when running without `HsCache` (or plain/CPU `s2`/`s2e`).
fn materialize_t2_arb_compact_meta_for(
    arb: &ArbBatch,
    c_hs: usize,
    d_unit: usize,
    scratch: &mut RunScratch,
) -> Result<()> {
    let nh = scratch.uniq_pos.len();
    let need = nh * ut0_pack_len_for(c_hs, d_unit);
    scratch.arb_ut0_pack.clear();
    if scratch.arb_ut0_pack.capacity() < need {
        scratch
            .arb_ut0_pack
            .reserve(need - scratch.arb_ut0_pack.len());
    }
    for &pos in &scratch.uniq_pos {
        let f = arb.turn_meta[pos as usize]
            .t0
            .folded
            .as_ref()
            .ok_or_else(|| anyhow!("missing T0Folded buffers in arb_compact mode"))?;
        scratch.arb_ut0_pack.extend_from_slice(&f.packed);
    }
    Ok(())
}

/// Pack Wave-1 compact `k_pack: i32` (`(local_r << 14) | (slot << 7) | cell`) into `scratch.k_pack`.
fn prepare_t2_compact_kids_from_src(src: FoldedKidsSrc<'_>, scratch: &mut RunScratch) -> usize {
    let total_kids = src.total_kids();
    let out_len = total_kids.max(1);
    scratch.k_pack.clear();
    if scratch.k_pack.capacity() < out_len {
        scratch.k_pack.reserve(out_len - scratch.k_pack.len());
    }
    match src {
        FoldedKidsSrc::Rows {
            kids_len,
            packed,
            flat,
            k0,
            slots,
        } => {
            let mut src_off = k0;
            if !packed.is_empty() {
                for (local_r, &len_u32) in kids_len.iter().enumerate() {
                    let len = len_u32 as usize;
                    let row_base = (local_r as i32) << 14;
                    for &pk in &packed[src_off..src_off + len] {
                        scratch.k_pack.push(row_base | pk.cell_slot_14());
                    }
                    src_off += len;
                }
            } else {
                for (local_r, &len_u32) in kids_len.iter().enumerate() {
                    let len = len_u32 as usize;
                    let row_base = (local_r as i32) << 14;
                    for &cs_i32 in &flat[src_off..src_off + len] {
                        let pk = PackedKid::from_flat(cs_i32, slots);
                        scratch.k_pack.push(row_base | pk.cell_slot_14());
                    }
                    src_off += len;
                }
            }
        }
        FoldedKidsSrc::SingleRow {
            packed,
            flat,
            slots,
        } => {
            if !packed.is_empty() {
                for &pk in packed {
                    scratch.k_pack.push(pk.cell_slot_14());
                }
            } else {
                for &cs_i32 in flat {
                    scratch
                        .k_pack
                        .push(PackedKid::from_flat(cs_i32, slots).cell_slot_14());
                }
            }
        }
    }
    if scratch.k_pack.is_empty() {
        scratch.k_pack.push(0);
    }
    scratch.k_pack.len()
}

/// Execute plain `s2` on a single `arb24` slice `[r0..r1)` with kid range `[k0..k1)`
/// (already guaranteed `r1 - r0 <= MAX_ROWS` and `k1 - k0 <= MAX_TOTAL_KIDS`).
#[allow(clippy::too_many_arguments)]
fn run_plain_s2_arb_range(
    s2: &mut Session,
    c: usize,
    arb_folded: bool,
    arb_compact: bool,
    per_side_necro: bool,
    d_unit: usize,
    b: &Batch,
    arb: &ArbBatch,
    r0: usize,
    r1: usize,
    k0: usize,
    k1: usize,
    scratch: &mut RunScratch,
) -> Result<()> {
    let e = |err: OrtError| anyhow!("{err}");
    let cn = r1 - r0;
    let ns = b.stride_scalars();
    let spells = is_spells_model(ns);
    let (nh, t) = if arb_compact {
        let (nh, _, _) = prepare_t2_range_trunks_only(b, r0, r1, k0, scratch);
        let t = prepare_t2_compact_kids_from_src(FoldedKidsSrc::from_batch_rows(b, r0, r1, k0), scratch);
        (nh, t)
    } else {
        let (nh, t, _) = prepare_t2_range_indices_arb(b, r0, r1, k0, arb_folded, scratch);
        (nh, t)
    };
    materialize_t2_h(b, c, true, scratch);
    if arb_compact {
        materialize_t2_arb_compact_meta_for(arb, c, d_unit, scratch)?;
    } else if arb_folded {
        materialize_t2_arb_folded_meta_for(arb, c, d_unit, scratch)?;
    } else {
        materialize_t2_arb_meta(arb, d_unit, per_side_necro, spells, scratch);
    }
    let n = cn as i64;
    let u = nh as i64;
    let hidx = TensorRef::from_array_view(([n], scratch.hidx.as_slice())).map_err(e)?;
    let outs = if arb_compact {
        let nscal_s: &[f16] = if !arb.nscal_f16.is_empty() {
            &arb.nscal_f16[r0 * ns..r1 * ns]
        } else {
            f32_to_f16_vec(&b.nscal[r0 * ns..r1 * ns], &mut scratch.nscal_f16);
            scratch.nscal_f16.as_slice()
        };
        let yh_base = TensorRef::from_array_view((
            [u, c as i64, MAPN as i64, MAPN as i64],
            scratch.h.as_slice(),
        ))
        .map_err(e)?;
        let ut0_pack = TensorRef::from_array_view((
            [u, ut0_pack_len_for(c, d_unit) as i64],
            scratch.arb_ut0_pack.as_slice(),
        ))
        .map_err(e)?;
        let nfinal = TensorRef::from_array_view((
            [n, CELLS as i64],
            &arb.nfinal[r0 * CELLS..r1 * CELLS],
        ))
        .map_err(e)?;
        let nflags = TensorRef::from_array_view((
            [n, CELLS as i64],
            &arb.nflags[r0 * CELLS..r1 * CELLS],
        ))
        .map_err(e)?;
        let nreinf = TensorRef::from_array_view((
            [n, MAX_ROSTER_SLOTS as i64, 2i64],
            &arb.nreinf[r0 * MAX_ROSTER_SLOTS * 2..r1 * MAX_ROSTER_SLOTS * 2],
        ))
        .map_err(e)?;
        let nscal = TensorRef::from_array_view(([n, ns as i64], nscal_s)).map_err(e)?;
        let k_pack =
            TensorRef::from_array_view(([t as i64], scratch.k_pack.as_slice())).map_err(e)?;
        if spells {
            let nspell = TensorRef::from_array_view((
                [n, RSPELL_CHANNELS as i64, NUM_SPELLS as i64],
                &arb.nspell[r0 * RSPELL_LEN..r1 * RSPELL_LEN],
            ))
            .map_err(e)?;
            let ndur = TensorRef::from_array_view((
                [n, CELLS as i64, RDUR_CHANNELS as i64],
                &arb.ndur[r0 * RDUR_LEN..r1 * RDUR_LEN],
            ))
            .map_err(e)?;
            s2.run(ort_inputs![
                "yh_base" => yh_base,
                "ut0_pack" => ut0_pack,
                "hidx" => hidx,
                "nfinal" => nfinal,
                "nflags" => nflags,
                "nreinf" => nreinf,
                "nscal" => nscal,
                "nspell" => nspell,
                "ndur" => ndur,
                "k_pack" => k_pack,
            ])
            .map_err(e)?
        } else {
            s2.run(ort_inputs![
                "yh_base" => yh_base,
                "ut0_pack" => ut0_pack,
                "hidx" => hidx,
                "nfinal" => nfinal,
                "nflags" => nflags,
                "nreinf" => nreinf,
                "nscal" => nscal,
                "k_pack" => k_pack,
            ])
            .map_err(e)?
        }
    } else {
        widen_u8_to_i32(&arb.nfinal[r0 * CELLS..r1 * CELLS], &mut scratch.widen_i32_a);
        widen_u8_to_i32(&arb.nflags[r0 * CELLS..r1 * CELLS], &mut scratch.widen_i32_b);
        widen_u8_to_f32(
            &arb.nreinf[r0 * MAX_ROSTER_SLOTS * 2..r1 * MAX_ROSTER_SLOTS * 2],
            &mut scratch.widen_f32_a,
        );
        let nfinal =
            TensorRef::from_array_view(([n, CELLS as i64], scratch.widen_i32_a.as_slice()))
                .map_err(e)?;
        let nflags =
            TensorRef::from_array_view(([n, CELLS as i64], scratch.widen_i32_b.as_slice()))
                .map_err(e)?;
        let nreinf = TensorRef::from_array_view((
            [n, MAX_ROSTER_SLOTS as i64, 2i64],
            scratch.widen_f32_a.as_slice(),
        ))
        .map_err(e)?;
        let nscal = TensorRef::from_array_view(([n, ns as i64], &b.nscal[r0 * ns..r1 * ns]))
            .map_err(e)?;
        if arb_folded {
            let yh_base = TensorRef::from_array_view((
                [u, c as i64, MAPN as i64, MAPN as i64],
                scratch.h.as_slice(),
            ))
            .map_err(e)?;
            let ufinal48 = TensorRef::from_array_view((
                [u, ARB_FINAL_LUT_ROWS as i64, c as i64],
                scratch.arb_ufinal48.as_slice(),
            ))
            .map_err(e)?;
            let ureinf48 = TensorRef::from_array_view((
                [u, ARB_REINF_LUT_ROWS as i64, c as i64],
                scratch.arb_ureinf48.as_slice(),
            ))
            .map_err(e)?;
            let utbl16 = TensorRef::from_array_view((
                [u, MAX_ROSTER_SLOTS as i64, d_unit_pad_for(d_unit) as i64],
                scratch.arb_utbl16.as_slice(),
            ))
            .map_err(e)?;
            let uslot_fc = TensorRef::from_array_view((
                [u, MAX_ROSTER_SLOTS as i64, T0_SLOT_DIM as i64],
                scratch.arb_uslot_fc.as_slice(),
            ))
            .map_err(e)?;
            let ustat_b = TensorRef::from_array_view((
                [u, MAX_ROSTER_SLOTS as i64, 2i64],
                scratch.arb_ustat_b.as_slice(),
            ))
            .map_err(e)?;
            let k_len = t as i64;
            let k_slot = TensorRef::from_array_view(([k_len], scratch.k_slot.as_slice())).map_err(e)?;
            let k_src = TensorRef::from_array_view(([k_len], scratch.k_src.as_slice())).map_err(e)?;
            let k_dst = TensorRef::from_array_view(([k_len], scratch.k_dst.as_slice())).map_err(e)?;
            let k_mv_scale =
                TensorRef::from_array_view(([k_len], scratch.k_mv_scale.as_slice())).map_err(e)?;
            let k_sp_idx =
                TensorRef::from_array_view(([k_len], scratch.k_sp_idx.as_slice())).map_err(e)?;
            let k_sp_mask =
                TensorRef::from_array_view(([k_len], scratch.k_sp_mask.as_slice())).map_err(e)?;
            s2.run(ort_inputs![
                "yh_base" => yh_base,
                "ufinal48" => ufinal48,
                "ureinf48" => ureinf48,
                "utbl16" => utbl16,
                "uslot_fc" => uslot_fc,
                "ustat_b" => ustat_b,
                "hidx" => hidx,
                "nfinal" => nfinal,
                "nflags" => nflags,
                "nreinf" => nreinf,
                "nscal" => nscal,
                "k_slot" => k_slot,
                "k_src" => k_src,
                "k_dst" => k_dst,
                "k_mv_scale" => k_mv_scale,
                "k_sp_idx" => k_sp_idx,
                "k_sp_mask" => k_sp_mask,
            ])
            .map_err(e)?
        } else {
            let hs = TensorRef::from_array_view((
                [u, c as i64, MAPN as i64, MAPN as i64],
                scratch.h.as_slice(),
            ))
            .map_err(e)?;
            let uboard =
                TensorRef::from_array_view(([u, CELLS as i64], scratch.arb_uboard.as_slice()))
                    .map_err(e)?;
            let uterr =
                TensorRef::from_array_view(([u, CELLS as i64], scratch.arb_uterr.as_slice()))
                    .map_err(e)?;
            let utbl = TensorRef::from_array_view((
                [u, MAX_ROSTER_SLOTS as i64, d_unit as i64],
                scratch.arb_utbl.as_slice(),
            ))
            .map_err(e)?;
            let ut0_ctx =
                TensorRef::from_array_view(([u, T0_CTX_DIM as i64], scratch.arb_ut0_ctx.as_slice()))
                    .map_err(e)?;
            let ut0_slot = TensorRef::from_array_view((
                [u, MAX_ROSTER_SLOTS as i64, T0_SLOT_DIM as i64],
                scratch.arb_ut0_slot.as_slice(),
            ))
            .map_err(e)?;
            let kid = TensorRef::from_array_view(([t as i64], scratch.kid.as_slice())).map_err(e)?;
            if per_side_necro && spells {
                let unecro = TensorRef::from_array_view((
                    [u, 2i64, d_unit as i64],
                    scratch.arb_unecro.as_slice(),
                ))
                .map_err(e)?;
                let udur = TensorRef::from_array_view((
                    [u, CELLS as i64, RDUR_CHANNELS as i64],
                    scratch.arb_udur.as_slice(),
                ))
                .map_err(e)?;
                let nspell = TensorRef::from_array_view((
                    [n, RSPELL_CHANNELS as i64, NUM_SPELLS as i64],
                    &arb.nspell[r0 * RSPELL_LEN..r1 * RSPELL_LEN],
                ))
                .map_err(e)?;
                let ndur = TensorRef::from_array_view((
                    [n, CELLS as i64, RDUR_CHANNELS as i64],
                    &arb.ndur[r0 * RDUR_LEN..r1 * RDUR_LEN],
                ))
                .map_err(e)?;
                s2.run(ort_inputs![
                    "hs" => hs,
                    "hidx" => hidx,
                    "uboard" => uboard,
                    "uterr" => uterr,
                    "utbl" => utbl,
                    "ut0_ctx" => ut0_ctx,
                    "ut0_slot" => ut0_slot,
                    "nfinal" => nfinal,
                    "nflags" => nflags,
                    "nreinf" => nreinf,
                    "nscal" => nscal,
                    "kid" => kid,
                    "unecro" => unecro,
                    "udur" => udur,
                    "nspell" => nspell,
                    "ndur" => ndur,
                ])
                .map_err(e)?
            } else if per_side_necro {
                let unecro = TensorRef::from_array_view((
                    [u, 2i64, d_unit as i64],
                    scratch.arb_unecro.as_slice(),
                ))
                .map_err(e)?;
                s2.run(ort_inputs![
                    "hs" => hs,
                    "hidx" => hidx,
                    "uboard" => uboard,
                    "uterr" => uterr,
                    "utbl" => utbl,
                    "ut0_ctx" => ut0_ctx,
                    "ut0_slot" => ut0_slot,
                    "nfinal" => nfinal,
                    "nflags" => nflags,
                    "nreinf" => nreinf,
                    "nscal" => nscal,
                    "kid" => kid,
                    "unecro" => unecro,
                ])
                .map_err(e)?
            } else {
                s2.run(ort_inputs![
                    "hs" => hs,
                    "hidx" => hidx,
                    "uboard" => uboard,
                    "uterr" => uterr,
                    "utbl" => utbl,
                    "ut0_ctx" => ut0_ctx,
                    "ut0_slot" => ut0_slot,
                    "nfinal" => nfinal,
                    "nflags" => nflags,
                    "nreinf" => nreinf,
                    "nscal" => nscal,
                    "kid" => kid,
                ])
                .map_err(e)?
            }
        }
    };
    let rk = k1 - k0;
    if arb_compact {
        if rk > 0 {
            let (_, klv) = outs["kid_lv"].try_extract_tensor::<f16>().map_err(e)?;
            debug_assert_eq!(scratch.out_kid_lv.len(), k0 * 2);
            scratch.out_kid_lv.extend_from_slice(&klv[..rk * 2]);
        }
    } else {
        let (_, lg) = outs["logit"].try_extract_tensor::<f32>().map_err(e)?;
        let (_, vl) = outs["value"].try_extract_tensor::<f32>().map_err(e)?;
        scratch.out_logit[k0..k1].copy_from_slice(&lg[..rk]);
        scratch.out_value[k0..k1].copy_from_slice(&vl[..rk]);
    }
    let (_, v2) = outs["v2"].try_extract_tensor::<f32>().map_err(e)?;
    scratch.out_v2[r0..r1].copy_from_slice(&v2[..cn]);
    if outs.contains_key("energy") {
        let (_, en) = outs["energy"].try_extract_tensor::<f32>().map_err(e)?;
        scratch.out_energy[r0..r1].copy_from_slice(&en[..cn]);
    } else {
        scratch.out_energy[r0..r1].fill(f32::NAN);
    }
    Ok(())
}

/// Execute plain `tier2_energy.onnx` (`s2e`) on `[r0..r1)` zero-kid `arb24` rows.
#[allow(clippy::too_many_arguments)]
fn run_plain_s2e_arb_range(
    s2e: &mut Session,
    c: usize,
    d_unit: usize,
    b: &Batch,
    arb: &ArbBatch,
    r0: usize,
    r1: usize,
    scratch: &mut RunScratch,
) -> Result<()> {
    let e = |err: OrtError| anyhow!("{err}");
    let cn = r1 - r0;
    let ns = b.stride_scalars();
    let (nh, _, _) = prepare_t2_range_trunks_only(b, r0, r1, 0, scratch);
    materialize_t2_h(b, c, true, scratch);
    materialize_t2_arb_compact_meta_for(arb, c, d_unit, scratch)?;
    let nscal_s: &[f16] = if !arb.nscal_f16.is_empty() {
        &arb.nscal_f16[r0 * ns..r1 * ns]
    } else {
        f32_to_f16_vec(&b.nscal[r0 * ns..r1 * ns], &mut scratch.nscal_f16);
        scratch.nscal_f16.as_slice()
    };
    let n = cn as i64;
    let u = nh as i64;
    let yh_base = TensorRef::from_array_view((
        [u, c as i64, MAPN as i64, MAPN as i64],
        scratch.h.as_slice(),
    ))
    .map_err(e)?;
    let ut0_pack = TensorRef::from_array_view((
        [u, ut0_pack_len_for(c, d_unit) as i64],
        scratch.arb_ut0_pack.as_slice(),
    ))
    .map_err(e)?;
    let hidx = TensorRef::from_array_view(([n], scratch.hidx.as_slice())).map_err(e)?;
    let nfinal =
        TensorRef::from_array_view(([n, CELLS as i64], &arb.nfinal[r0 * CELLS..r1 * CELLS]))
            .map_err(e)?;
    let nflags =
        TensorRef::from_array_view(([n, CELLS as i64], &arb.nflags[r0 * CELLS..r1 * CELLS]))
            .map_err(e)?;
    let nreinf = TensorRef::from_array_view((
        [n, MAX_ROSTER_SLOTS as i64, 2i64],
        &arb.nreinf[r0 * MAX_ROSTER_SLOTS * 2..r1 * MAX_ROSTER_SLOTS * 2],
    ))
    .map_err(e)?;
    let nscal = TensorRef::from_array_view(([n, ns as i64], nscal_s)).map_err(e)?;
    let outs = if is_spells_model(ns) {
        let nspell = TensorRef::from_array_view((
            [n, RSPELL_CHANNELS as i64, NUM_SPELLS as i64],
            &arb.nspell[r0 * RSPELL_LEN..r1 * RSPELL_LEN],
        ))
        .map_err(e)?;
        let ndur = TensorRef::from_array_view((
            [n, CELLS as i64, RDUR_CHANNELS as i64],
            &arb.ndur[r0 * RDUR_LEN..r1 * RDUR_LEN],
        ))
        .map_err(e)?;
        s2e.run(ort_inputs![
            "yh_base" => yh_base,
            "ut0_pack" => ut0_pack,
            "hidx" => hidx,
            "nfinal" => nfinal,
            "nflags" => nflags,
            "nreinf" => nreinf,
            "nscal" => nscal,
            "nspell" => nspell,
            "ndur" => ndur,
        ])
        .map_err(e)?
    } else {
        s2e.run(ort_inputs![
            "yh_base" => yh_base,
            "ut0_pack" => ut0_pack,
            "hidx" => hidx,
            "nfinal" => nfinal,
            "nflags" => nflags,
            "nreinf" => nreinf,
            "nscal" => nscal,
        ])
        .map_err(e)?
    };
    let (_, v2) = outs["v2"].try_extract_tensor::<f32>().map_err(e)?;
    let (_, en) = outs["energy"].try_extract_tensor::<f32>().map_err(e)?;
    scratch.out_v2[r0..r1].copy_from_slice(&v2[..cn]);
    scratch.out_energy[r0..r1].copy_from_slice(&en[..cn]);
    Ok(())
}

/// Run plain `s2` on a single oversized `arb24` row `r` whose kid count exceeds `MAX_TOTAL_KIDS`
/// by splitting its kid slice across multiple `s2.run` calls (zero panic/error).
#[allow(clippy::too_many_arguments)]
fn run_plain_s2_arb_split_row(
    s2: &mut Session,
    c: usize,
    arb_folded: bool,
    arb_compact: bool,
    per_side_necro: bool,
    d_unit: usize,
    b: &Batch,
    arb: &ArbBatch,
    r: usize,
    k0: usize,
    k1: usize,
    scratch: &mut RunScratch,
) -> Result<()> {
    let e = |err: OrtError| anyhow!("{err}");
    let ns = b.stride_scalars();
    let spells = is_spells_model(ns);
    scratch.uniq_pos.clear();
    scratch.uniq_pos.push(r as u32);
    scratch.hidx.clear();
    scratch.hidx.push(0);
    materialize_t2_h(b, c, true, scratch);
    if arb_compact {
        materialize_t2_arb_compact_meta_for(arb, c, d_unit, scratch)?;
    } else if arb_folded {
        materialize_t2_arb_folded_meta_for(arb, c, d_unit, scratch)?;
    } else {
        materialize_t2_arb_meta(arb, d_unit, per_side_necro, spells, scratch);
    }
    let mut off = k0;
    let mut wrote_row = false;
    while off < k1 || !wrote_row {
        let end = (off + MAX_TOTAL_KIDS).min(k1);
        let len = end - off;
        let t = if arb_compact {
            prepare_t2_compact_kids_from_src(
                FoldedKidsSrc::from_batch_single_row(b, off, end),
                scratch,
            )
        } else if arb_folded {
            prepare_t2_folded_kids_from_src(
                FoldedKidsSrc::from_batch_single_row(b, off, end),
                0,
                scratch,
            )
        } else {
            scratch.kid.clear();
            if len == 0 {
                scratch.kid.push(0);
            } else {
                scratch.kid.extend_from_slice(&b.kids_flat[off..end]);
            }
            scratch.kid.len()
        };
        let hidx = TensorRef::from_array_view(([1i64], scratch.hidx.as_slice())).map_err(e)?;
        let outs = if arb_compact {
            let nscal_s: &[f16] = if !arb.nscal_f16.is_empty() {
                &arb.nscal_f16[r * ns..(r + 1) * ns]
            } else {
                f32_to_f16_vec(&b.nscal[r * ns..(r + 1) * ns], &mut scratch.nscal_f16);
                scratch.nscal_f16.as_slice()
            };
            let yh_base = TensorRef::from_array_view((
                [1i64, c as i64, MAPN as i64, MAPN as i64],
                scratch.h.as_slice(),
            ))
            .map_err(e)?;
            let ut0_pack = TensorRef::from_array_view((
                [1i64, ut0_pack_len_for(c, d_unit) as i64],
                scratch.arb_ut0_pack.as_slice(),
            ))
            .map_err(e)?;
            let nfinal = TensorRef::from_array_view((
                [1i64, CELLS as i64],
                &arb.nfinal[r * CELLS..(r + 1) * CELLS],
            ))
            .map_err(e)?;
            let nflags = TensorRef::from_array_view((
                [1i64, CELLS as i64],
                &arb.nflags[r * CELLS..(r + 1) * CELLS],
            ))
            .map_err(e)?;
            let nreinf = TensorRef::from_array_view((
                [1i64, MAX_ROSTER_SLOTS as i64, 2i64],
                &arb.nreinf[r * MAX_ROSTER_SLOTS * 2..(r + 1) * MAX_ROSTER_SLOTS * 2],
            ))
            .map_err(e)?;
            let nscal = TensorRef::from_array_view(([1i64, ns as i64], nscal_s)).map_err(e)?;
            let k_pack =
                TensorRef::from_array_view(([t as i64], scratch.k_pack.as_slice())).map_err(e)?;
            if spells {
                let nspell = TensorRef::from_array_view((
                    [1i64, RSPELL_CHANNELS as i64, NUM_SPELLS as i64],
                    &arb.nspell[r * RSPELL_LEN..(r + 1) * RSPELL_LEN],
                ))
                .map_err(e)?;
                let ndur = TensorRef::from_array_view((
                    [1i64, CELLS as i64, RDUR_CHANNELS as i64],
                    &arb.ndur[r * RDUR_LEN..(r + 1) * RDUR_LEN],
                ))
                .map_err(e)?;
                s2.run(ort_inputs![
                    "yh_base" => yh_base,
                    "ut0_pack" => ut0_pack,
                    "hidx" => hidx,
                    "nfinal" => nfinal,
                    "nflags" => nflags,
                    "nreinf" => nreinf,
                    "nscal" => nscal,
                    "nspell" => nspell,
                    "ndur" => ndur,
                    "k_pack" => k_pack,
                ])
                .map_err(e)?
            } else {
                s2.run(ort_inputs![
                    "yh_base" => yh_base,
                    "ut0_pack" => ut0_pack,
                    "hidx" => hidx,
                    "nfinal" => nfinal,
                    "nflags" => nflags,
                    "nreinf" => nreinf,
                    "nscal" => nscal,
                    "k_pack" => k_pack,
                ])
                .map_err(e)?
            }
        } else {
            widen_u8_to_i32(
                &arb.nfinal[r * CELLS..(r + 1) * CELLS],
                &mut scratch.widen_i32_a,
            );
            widen_u8_to_i32(
                &arb.nflags[r * CELLS..(r + 1) * CELLS],
                &mut scratch.widen_i32_b,
            );
            widen_u8_to_f32(
                &arb.nreinf[r * MAX_ROSTER_SLOTS * 2..(r + 1) * MAX_ROSTER_SLOTS * 2],
                &mut scratch.widen_f32_a,
            );
            let nfinal =
                TensorRef::from_array_view(([1i64, CELLS as i64], scratch.widen_i32_a.as_slice()))
                    .map_err(e)?;
            let nflags =
                TensorRef::from_array_view(([1i64, CELLS as i64], scratch.widen_i32_b.as_slice()))
                    .map_err(e)?;
            let nreinf = TensorRef::from_array_view((
                [1i64, MAX_ROSTER_SLOTS as i64, 2i64],
                scratch.widen_f32_a.as_slice(),
            ))
            .map_err(e)?;
            let nscal =
                TensorRef::from_array_view(([1i64, ns as i64], &b.nscal[r * ns..(r + 1) * ns]))
                    .map_err(e)?;
            if arb_folded {
                let k_len = t as i64;
                let yh_base = TensorRef::from_array_view((
                    [1i64, c as i64, MAPN as i64, MAPN as i64],
                    scratch.h.as_slice(),
                ))
                .map_err(e)?;
                let ufinal48 = TensorRef::from_array_view((
                    [1i64, ARB_FINAL_LUT_ROWS as i64, c as i64],
                    scratch.arb_ufinal48.as_slice(),
                ))
                .map_err(e)?;
                let ureinf48 = TensorRef::from_array_view((
                    [1i64, ARB_REINF_LUT_ROWS as i64, c as i64],
                    scratch.arb_ureinf48.as_slice(),
                ))
                .map_err(e)?;
                let utbl16 = TensorRef::from_array_view((
                    [1i64, MAX_ROSTER_SLOTS as i64, d_unit_pad_for(d_unit) as i64],
                    scratch.arb_utbl16.as_slice(),
                ))
                .map_err(e)?;
                let uslot_fc = TensorRef::from_array_view((
                    [1i64, MAX_ROSTER_SLOTS as i64, T0_SLOT_DIM as i64],
                    scratch.arb_uslot_fc.as_slice(),
                ))
                .map_err(e)?;
                let ustat_b = TensorRef::from_array_view((
                    [1i64, MAX_ROSTER_SLOTS as i64, 2i64],
                    scratch.arb_ustat_b.as_slice(),
                ))
                .map_err(e)?;
                let k_slot =
                    TensorRef::from_array_view(([k_len], scratch.k_slot.as_slice())).map_err(e)?;
                let k_src =
                    TensorRef::from_array_view(([k_len], scratch.k_src.as_slice())).map_err(e)?;
                let k_dst =
                    TensorRef::from_array_view(([k_len], scratch.k_dst.as_slice())).map_err(e)?;
                let k_mv_scale =
                    TensorRef::from_array_view(([k_len], scratch.k_mv_scale.as_slice()))
                        .map_err(e)?;
                let k_sp_idx =
                    TensorRef::from_array_view(([k_len], scratch.k_sp_idx.as_slice()))
                        .map_err(e)?;
                let k_sp_mask =
                    TensorRef::from_array_view(([k_len], scratch.k_sp_mask.as_slice()))
                        .map_err(e)?;
                s2.run(ort_inputs![
                    "yh_base" => yh_base,
                    "ufinal48" => ufinal48,
                    "ureinf48" => ureinf48,
                    "utbl16" => utbl16,
                    "uslot_fc" => uslot_fc,
                    "ustat_b" => ustat_b,
                    "hidx" => hidx,
                    "nfinal" => nfinal,
                    "nflags" => nflags,
                    "nreinf" => nreinf,
                    "nscal" => nscal,
                    "k_slot" => k_slot,
                    "k_src" => k_src,
                    "k_dst" => k_dst,
                    "k_mv_scale" => k_mv_scale,
                    "k_sp_idx" => k_sp_idx,
                    "k_sp_mask" => k_sp_mask,
                ])
                .map_err(e)?
            } else {
                let hs = TensorRef::from_array_view((
                    [1i64, c as i64, MAPN as i64, MAPN as i64],
                    scratch.h.as_slice(),
                ))
                .map_err(e)?;
                let uboard = TensorRef::from_array_view((
                    [1i64, CELLS as i64],
                    scratch.arb_uboard.as_slice(),
                ))
                .map_err(e)?;
                let uterr = TensorRef::from_array_view((
                    [1i64, CELLS as i64],
                    scratch.arb_uterr.as_slice(),
                ))
                .map_err(e)?;
                let utbl = TensorRef::from_array_view((
                    [1i64, MAX_ROSTER_SLOTS as i64, d_unit as i64],
                    scratch.arb_utbl.as_slice(),
                ))
                .map_err(e)?;
                let ut0_ctx = TensorRef::from_array_view((
                    [1i64, T0_CTX_DIM as i64],
                    scratch.arb_ut0_ctx.as_slice(),
                ))
                .map_err(e)?;
                let ut0_slot = TensorRef::from_array_view((
                    [1i64, MAX_ROSTER_SLOTS as i64, T0_SLOT_DIM as i64],
                    scratch.arb_ut0_slot.as_slice(),
                ))
                .map_err(e)?;
                let kid =
                    TensorRef::from_array_view(([t as i64], scratch.kid.as_slice())).map_err(e)?;
                if per_side_necro && spells {
                    let unecro = TensorRef::from_array_view((
                        [1i64, 2i64, d_unit as i64],
                        scratch.arb_unecro.as_slice(),
                    ))
                    .map_err(e)?;
                    let udur = TensorRef::from_array_view((
                        [1i64, CELLS as i64, RDUR_CHANNELS as i64],
                        scratch.arb_udur.as_slice(),
                    ))
                    .map_err(e)?;
                    let nspell = TensorRef::from_array_view((
                        [1i64, RSPELL_CHANNELS as i64, NUM_SPELLS as i64],
                        &arb.nspell[r * RSPELL_LEN..(r + 1) * RSPELL_LEN],
                    ))
                    .map_err(e)?;
                    let ndur = TensorRef::from_array_view((
                        [1i64, CELLS as i64, RDUR_CHANNELS as i64],
                        &arb.ndur[r * RDUR_LEN..(r + 1) * RDUR_LEN],
                    ))
                    .map_err(e)?;
                    s2.run(ort_inputs![
                        "hs" => hs,
                        "hidx" => hidx,
                        "uboard" => uboard,
                        "uterr" => uterr,
                        "utbl" => utbl,
                        "ut0_ctx" => ut0_ctx,
                        "ut0_slot" => ut0_slot,
                        "nfinal" => nfinal,
                        "nflags" => nflags,
                        "nreinf" => nreinf,
                        "nscal" => nscal,
                        "kid" => kid,
                        "unecro" => unecro,
                        "udur" => udur,
                        "nspell" => nspell,
                        "ndur" => ndur,
                    ])
                    .map_err(e)?
                } else if per_side_necro {
                    let unecro = TensorRef::from_array_view((
                        [1i64, 2i64, d_unit as i64],
                        scratch.arb_unecro.as_slice(),
                    ))
                    .map_err(e)?;
                    s2.run(ort_inputs![
                        "hs" => hs,
                        "hidx" => hidx,
                        "uboard" => uboard,
                        "uterr" => uterr,
                        "utbl" => utbl,
                        "ut0_ctx" => ut0_ctx,
                        "ut0_slot" => ut0_slot,
                        "nfinal" => nfinal,
                        "nflags" => nflags,
                        "nreinf" => nreinf,
                        "nscal" => nscal,
                        "kid" => kid,
                        "unecro" => unecro,
                    ])
                    .map_err(e)?
                } else {
                    s2.run(ort_inputs![
                        "hs" => hs,
                        "hidx" => hidx,
                        "uboard" => uboard,
                        "uterr" => uterr,
                        "utbl" => utbl,
                        "ut0_ctx" => ut0_ctx,
                        "ut0_slot" => ut0_slot,
                        "nfinal" => nfinal,
                        "nflags" => nflags,
                        "nreinf" => nreinf,
                        "nscal" => nscal,
                        "kid" => kid,
                    ])
                    .map_err(e)?
                }
            }
        };
        if len > 0 {
            if arb_compact {
                let (_, klv) = outs["kid_lv"].try_extract_tensor::<f16>().map_err(e)?;
                debug_assert_eq!(scratch.out_kid_lv.len(), off * 2);
                scratch.out_kid_lv.extend_from_slice(&klv[..len * 2]);
            } else {
                let (_, lg) = outs["logit"].try_extract_tensor::<f32>().map_err(e)?;
                let (_, vl) = outs["value"].try_extract_tensor::<f32>().map_err(e)?;
                scratch.out_logit[off..end].copy_from_slice(&lg[..len]);
                scratch.out_value[off..end].copy_from_slice(&vl[..len]);
            }
        }
        if !wrote_row {
            let (_, v2) = outs["v2"].try_extract_tensor::<f32>().map_err(e)?;
            scratch.out_v2[r] = v2[0];
            if outs.contains_key("energy") {
                let (_, en) = outs["energy"].try_extract_tensor::<f32>().map_err(e)?;
                scratch.out_energy[r] = en[0];
            } else {
                scratch.out_energy[r] = f32::NAN;
            }
            wrote_row = true;
        }
        off = end;
        if off >= k1 {
            break;
        }
    }
    Ok(())
}

/// Build a compact sub-`Batch` selecting `rows` from `b`/`arb` (used only on the rare
/// ~1-2% mixed batches that contain both `kids_len == 0` energy rows and `kids_len > 0` expand rows).
fn extract_arb_t2_sub_batch(b: &Batch, arb: &ArbBatch, rows: &[usize], include_kids: bool) -> Batch {
    let ns = b.stride_scalars();
    let spells = is_spells_model(ns);
    let n = rows.len();
    let has_nscal_f16 = !arb.nscal_f16.is_empty();
    let mut sub = Batch {
        n_scalars: ns,
        slots: b.slots,
        trunk: Vec::with_capacity(n),
        nscal: Vec::with_capacity(if has_nscal_f16 { 0 } else { n * ns }),
        kids_len: Vec::with_capacity(n),
        ..Batch::default()
    };
    let mut sub_arb = ArbBatch {
        turn_meta: Vec::with_capacity(n),
        nfinal: Vec::with_capacity(n * CELLS),
        nflags: Vec::with_capacity(n * CELLS),
        nreinf: Vec::with_capacity(n * MAX_ROSTER_SLOTS * 2),
        nspell: Vec::with_capacity(if spells { n * RSPELL_LEN } else { 0 }),
        ndur: Vec::with_capacity(if spells { n * RDUR_LEN } else { 0 }),
        nscal_f16: Vec::with_capacity(if has_nscal_f16 { n * ns } else { 0 }),
        ..ArbBatch::default()
    };
    if include_kids {
        // Since excluded rows have `kids_len == 0`, the remaining kids are already contiguous!
        sub_arb.packed_kids.extend_from_slice(&arb.packed_kids);
        sub.kids_flat.extend_from_slice(&b.kids_flat);
    }
    for &r in rows {
        sub.trunk.push(b.trunk[r].clone());
        if has_nscal_f16 {
            sub_arb
                .nscal_f16
                .extend_from_slice(&arb.nscal_f16[r * ns..(r + 1) * ns]);
        } else {
            sub.nscal.extend_from_slice(&b.nscal[r * ns..(r + 1) * ns]);
        }
        sub.kids_len.push(if include_kids { b.kids_len[r] } else { 0 });
        sub_arb.turn_meta.push(Arc::clone(&arb.turn_meta[r]));
        sub_arb
            .nfinal
            .extend_from_slice(&arb.nfinal[r * CELLS..(r + 1) * CELLS]);
        sub_arb
            .nflags
            .extend_from_slice(&arb.nflags[r * CELLS..(r + 1) * CELLS]);
        sub_arb.nreinf.extend_from_slice(
            &arb.nreinf[r * MAX_ROSTER_SLOTS * 2..(r + 1) * MAX_ROSTER_SLOTS * 2],
        );
        if spells {
            sub_arb
                .nspell
                .extend_from_slice(&arb.nspell[r * RSPELL_LEN..(r + 1) * RSPELL_LEN]);
            sub_arb
                .ndur
                .extend_from_slice(&arb.ndur[r * RDUR_LEN..(r + 1) * RDUR_LEN]);
        }
    }
    sub.arb = Some(sub_arb);
    sub
}

/// Run `tier2_energy.onnx` (CUDA graph `g2e` if available, else plain `s2e`) for all rows in `b`.
/// Writes `scratch.out_v2[0..b.n2()]` and `scratch.out_energy[0..b.n2()]`.
#[allow(clippy::too_many_arguments)]
fn run_t2_arb_energy(
    plain: &mut PlainSessions,
    mut g: Option<&mut Graphs>,
    c: usize,
    d_unit: usize,
    b: &Batch,
    arb: &ArbBatch,
    scratch: &mut RunScratch,
) -> Result<()> {
    let n2 = b.n2();
    if n2 == 0 {
        return Ok(());
    }
    let replays = match g.as_mut() {
        Some(gr) => gr.tier2_energy_arb_dispatch(b, arb, scratch)?,
        None => 0,
    };
    if replays > 0 {
        CG_CALLS[1].fetch_add(replays as u64, Relaxed);
        return Ok(());
    }
    if g.is_some() {
        CG_CALLS[3].fetch_add(1, Relaxed);
    }
    ensure_len(&mut scratch.out_v2, n2, 0.0);
    ensure_len(&mut scratch.out_energy, n2, f32::NAN);
    let s2e = plain.s2e()?;
    let mut r0 = 0usize;
    while r0 < n2 {
        let r1 = (r0 + MAX_ROWS).min(n2);
        run_plain_s2e_arb_range(s2e, c, d_unit, b, arb, r0, r1, scratch)?;
        r0 = r1;
    }
    Ok(())
}

/// Run `tier2.onnx` (CUDA graph `g2` if available, else plain `s2`) for all rows in `b`.
#[allow(clippy::too_many_arguments)]
fn run_t2_arb_expand(
    plain: &mut PlainSessions,
    mut g: Option<&mut Graphs>,
    c: usize,
    gather: bool,
    arb_folded: bool,
    arb_compact: bool,
    per_side_necro: bool,
    d_unit: usize,
    b: &Batch,
    arb: &ArbBatch,
    scratch: &mut RunScratch,
) -> Result<()> {
    let n2 = b.n2();
    if n2 == 0 {
        return Ok(());
    }
    let real_kids = b.total_kids();
    let t_prep = Instant::now();
    let use_hs_cache = gather && g.as_ref().is_some_and(|gr| gr.has_hs_cache());
    let (t, single_fits, try_chunked) = if use_hs_cache {
        let t = if arb_folded {
            // O(1): `finish_tier2_arb_{compact,folded}` packs `PackedKid` directly into `pin_in`.
            real_kids.max(1)
        } else {
            let (t, _) = prepare_t2_kid(b, 0, n2, 0, scratch);
            t
        };
        let single = g.as_ref().is_some_and(|gr| gr.fits_single_tier2_cached(n2, t));
        let chunked = !single && g.as_ref().is_some_and(|gr| gr.max_tier2_limits().is_some());
        (t, single, chunked)
    } else if g.is_some() && gather {
        let (nh, t, _) = if arb_folded {
            prepare_t2_range_trunks_only(b, 0, n2, 0, scratch)
        } else {
            prepare_t2_range_indices_arb(b, 0, n2, 0, false, scratch)
        };
        let single = g.as_ref().is_some_and(|gr| gr.fits_single_tier2(n2, t, nh));
        let chunked = !single && g.as_ref().is_some_and(|gr| gr.max_tier2_limits().is_some());
        (t, single, chunked)
    } else {
        (real_kids.max(1), false, false)
    };
    let _ = t;
    RUN_PROF[6].fetch_add(t_prep.elapsed().as_nanos() as u64, Relaxed);
    let t_run = Instant::now();
    let replays = if use_hs_cache && single_fits {
        usize::from(
            g.as_mut()
                .expect("cached arb graph")
                .tier2_cached_arb(b, arb, 0, n2, 0, real_kids, false, scratch)?,
        )
    } else if use_hs_cache && try_chunked {
        g.as_mut()
            .expect("chunked cached arb graph")
            .tier2_chunked_cached_arb(b, arb, scratch)?
    } else if single_fits {
        materialize_t2_h(b, c, true, scratch);
        if arb_compact {
            materialize_t2_arb_compact_meta_for(arb, c, d_unit, scratch)?;
        } else if arb_folded {
            materialize_t2_arb_folded_meta_for(arb, c, d_unit, scratch)?;
        } else {
            materialize_t2_arb_meta(arb, d_unit, per_side_necro, is_spells_model(b.stride_scalars()), scratch);
        }
        usize::from(
            g.as_mut()
                .expect("arb graph")
                .tier2_arb(b, arb, 0, n2, 0, real_kids, false, scratch)?,
        )
    } else if try_chunked {
        g.as_mut()
            .expect("chunked arb graph")
            .tier2_chunked_arb(b, arb, scratch)?
    } else {
        0
    };
    if replays > 0 {
        CG_CALLS[1].fetch_add(replays as u64, Relaxed);
    } else {
        if g.is_some() {
            CG_CALLS[3].fetch_add(1, Relaxed);
        }
        if arb_compact {
            scratch.out_logit.clear();
            scratch.out_value.clear();
            scratch.out_kid_lv.clear();
            let need_lv = real_kids * 2;
            if scratch.out_kid_lv.capacity() < need_lv {
                scratch.out_kid_lv.reserve(need_lv - scratch.out_kid_lv.len());
            }
        } else {
            ensure_len(&mut scratch.out_logit, real_kids, 0.0);
            ensure_len(&mut scratch.out_value, real_kids, 0.0);
        }
        ensure_len(&mut scratch.out_v2, n2, 0.0);
        ensure_len(&mut scratch.out_energy, n2, f32::NAN);
        let s2 = plain.s2()?;
        if let Some(chunks) = plan_t2_chunks(b, MAX_ROWS, MAX_TOTAL_KIDS, MAX_ROWS) {
            for (r0, r1, k0, k1) in chunks {
                run_plain_s2_arb_range(
                    s2,
                    c,
                    arb_folded,
                    arb_compact,
                    per_side_necro,
                    d_unit,
                    b,
                    arb,
                    r0,
                    r1,
                    k0,
                    k1,
                    scratch,
                )?;
            }
        } else {
            // Graceful split when any single row exceeds `MAX_TOTAL_KIDS`.
            let mut k0 = 0usize;
            for r in 0..n2 {
                let k1 = k0 + b.kids_len[r] as usize;
                run_plain_s2_arb_split_row(
                    s2,
                    c,
                    arb_folded,
                    arb_compact,
                    per_side_necro,
                    d_unit,
                    b,
                    arb,
                    r,
                    k0,
                    k1,
                    scratch,
                )?;
                k0 = k1;
            }
        }
    }
    RUN_PROF[7].fetch_add(t_run.elapsed().as_nanos() as u64, Relaxed);
    Ok(())
}

/// `gather`: `tier2.onnx` takes the call's distinct trunk images (`hs`) and
/// each row's index into them (`hidx`) rather than an image per row (`h`;
/// nets exported before 2026-10-05).
#[allow(clippy::too_many_arguments)]
fn run_batch(
    plain: &mut PlainSessions,
    mut g: Option<&mut Graphs>,
    c: usize,
    gather: bool,
    arb_folded: bool,
    arb_compact: bool,
    has_t2_energy: bool,
    per_side_necro: bool,
    d_unit: usize,
    b: &Batch,
    scratch: &mut RunScratch,
) -> Result<()> {
    let e = |e: OrtError| anyhow!("{e}");
    let hw = c * CELLS;
    scratch.out_v1.clear();
    scratch.out_h.clear();
    scratch.out_h_flat.clear();
    scratch.out_kid_lv.clear();
    scratch.out_h_stride = hw;
    let t0 = Instant::now();
    if b.n1 > 0 {
        let n1_tr = b.n1_trunks();
        if let Some(arb) = &b.arb {
            let replays = match g.as_mut() {
                Some(gr) => gr.tier1_arb(b.n1, n1_tr, arb, &b.rscal, scratch)?,
                None => 0,
            };
            if replays > 0 {
                CG_CALLS[0].fetch_add(replays as u64, Relaxed);
            } else {
                if g.is_some() {
                    CG_CALLS[2].fetch_add(1, Relaxed);
                }
                let s1 = plain.s1()?;
                let ns = b.stride_scalars();
                let mut off = 0usize;
                while off < b.n1 {
                    let take = (b.n1 - off).min(MAX_ROWS);
                    let end = off + take;
                    let n1 = take as i64;
                    widen_u8_to_i32(
                        &arb.rboard[off * CELLS..end * CELLS],
                        &mut scratch.widen_i32_a,
                    );
                    widen_u8_to_i32(
                        &arb.rterr[off * CELLS..end * CELLS],
                        &mut scratch.widen_i32_b,
                    );
                    widen_u8_to_f32(
                        &arb.rreinf[off * MAX_ROSTER_SLOTS * 2..end * MAX_ROSTER_SLOTS * 2],
                        &mut scratch.widen_f32_a,
                    );
                    flatten_t1_t0(
                        &arb.t1_t0[off..end],
                        d_unit,
                        per_side_necro,
                        &mut scratch.widen_f32_b,
                        &mut scratch.widen_f32_c,
                        &mut scratch.widen_f32_d,
                    );
                    let rboard = TensorRef::from_array_view((
                        [n1, CELLS as i64],
                        scratch.widen_i32_a.as_slice(),
                    ))
                    .map_err(e)?;
                    let rterr = TensorRef::from_array_view((
                        [n1, CELLS as i64],
                        scratch.widen_i32_b.as_slice(),
                    ))
                    .map_err(e)?;
                    let rscal = TensorRef::from_array_view((
                        [n1, ns as i64],
                        &b.rscal[off * ns..end * ns],
                    ))
                    .map_err(e)?;
                    let rreinf = TensorRef::from_array_view((
                        [n1, MAX_ROSTER_SLOTS as i64, 2i64],
                        scratch.widen_f32_a.as_slice(),
                    ))
                    .map_err(e)?;
                    let rtbl = TensorRef::from_array_view((
                        [n1, MAX_ROSTER_SLOTS as i64, d_unit as i64],
                        scratch.widen_f32_b.as_slice(),
                    ))
                    .map_err(e)?;
                    let rt0_ctx = TensorRef::from_array_view((
                        [n1, T0_CTX_DIM as i64],
                        scratch.widen_f32_c.as_slice(),
                    ))
                    .map_err(e)?;
                    let outs = if per_side_necro && is_spells_model(ns) {
                        let rnecro = TensorRef::from_array_view((
                            [n1, 2i64, d_unit as i64],
                            scratch.widen_f32_d.as_slice(),
                        ))
                        .map_err(e)?;
                        let rspell = TensorRef::from_array_view((
                            [n1, RSPELL_CHANNELS as i64, NUM_SPELLS as i64],
                            &arb.rspell[off * RSPELL_LEN..end * RSPELL_LEN],
                        ))
                        .map_err(e)?;
                        let rdur = TensorRef::from_array_view((
                            [n1, CELLS as i64, RDUR_CHANNELS as i64],
                            &arb.rdur[off * RDUR_LEN..end * RDUR_LEN],
                        ))
                        .map_err(e)?;
                        s1.run(ort_inputs![
                            "rboard" => rboard,
                            "rterr" => rterr,
                            "rscal" => rscal,
                            "rreinf" => rreinf,
                            "rtbl" => rtbl,
                            "rt0_ctx" => rt0_ctx,
                            "rnecro" => rnecro,
                            "rspell" => rspell,
                            "rdur" => rdur,
                        ])
                        .map_err(e)?
                    } else if per_side_necro {
                        let rnecro = TensorRef::from_array_view((
                            [n1, 2i64, d_unit as i64],
                            scratch.widen_f32_d.as_slice(),
                        ))
                        .map_err(e)?;
                        s1.run(ort_inputs![
                            "rboard" => rboard,
                            "rterr" => rterr,
                            "rscal" => rscal,
                            "rreinf" => rreinf,
                            "rtbl" => rtbl,
                            "rt0_ctx" => rt0_ctx,
                            "rnecro" => rnecro,
                        ])
                        .map_err(e)?
                    } else {
                        s1.run(ort_inputs![
                            "rboard" => rboard,
                            "rterr" => rterr,
                            "rscal" => rscal,
                            "rreinf" => rreinf,
                            "rtbl" => rtbl,
                            "rt0_ctx" => rt0_ctx,
                        ])
                        .map_err(e)?
                    };
                    let (_, v1) = outs["v1"].try_extract_tensor::<f32>().map_err(e)?;
                    let (_, h) = outs["h"].try_extract_tensor::<f16>().map_err(e)?;
                    ensure!(
                        h.len() == take * hw,
                        "tier1 arb h has {} values, expected {}",
                        h.len(),
                        take * hw
                    );
                    scratch.out_v1.extend_from_slice(&v1[..take]);
                    let h_take = tier1_chunk_h_take(n1_tr, off, take);
                    if h_take > 0 {
                        scratch.out_h_flat.extend_from_slice(&h[..h_take * hw]);
                    }
                    off = end;
                }
            }
        } else {
            ensure!(b.n1 <= MAX_ROWS, "tier-1 batch {} over the profile", b.n1);
            let replays = match g.as_mut() {
                Some(gr) => gr.tier1(
                    b.n1,
                    n1_tr,
                    &b.ridx,
                    &b.rscal,
                    &mut scratch.out_v1,
                    &mut scratch.out_h_flat,
                    &mut scratch.out_h,
                    &mut scratch.t1_h,
                )?,
                None => 0,
            };
            if replays > 0 {
                CG_CALLS[0].fetch_add(replays as u64, Relaxed);
            } else {
                if g.is_some() {
                    CG_CALLS[2].fetch_add(1, Relaxed);
                }
                let s1 = plain.s1()?;
                let n1 = b.n1 as i64;
                let ns = b.stride_scalars() as i64;
                let ridx = TensorRef::from_array_view(([n1, MAX_ACTIVE as i64], b.ridx.as_slice()))
                    .map_err(e)?;
                let rscal = TensorRef::from_array_view(([n1, ns], b.rscal.as_slice()))
                    .map_err(e)?;
                let outs = s1
                    .run(ort_inputs!["ridx" => ridx, "rscal" => rscal])
                    .map_err(e)?;
                let (_, v1) = outs["v1"].try_extract_tensor::<f32>().map_err(e)?;
                let (_, h) = outs["h"].try_extract_tensor::<f16>().map_err(e)?;
                ensure!(
                    h.len() == b.n1 * hw,
                    "tier1 h has {} values, expected {}",
                    h.len(),
                    b.n1 * hw
                );
                scratch.out_v1.extend_from_slice(v1);
                if n1_tr > 0 {
                    scratch.out_h_flat.extend_from_slice(&h[..n1_tr * hw]);
                }
            }
        }
    }
    RUN_PROF[3].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    let n2 = b.n2();
    if n2 > 0 {
        // Materialize `Trunk` (`Arc<[f16]>`) on runner ONLY when a T2 row in THIS same
        // batch references a freshly computed T1 trunk (`TrunkSrc::Row`) and GPU-direct D2D
        // did not already populate `scratch.out_h`. Pure-T1 sink batches without D2D keep
        // `out_h_flat` raw and materialize `Trunk` off-runner in worker `unpack`.
        if !scratch.out_h_flat.is_empty()
            && scratch.out_h.is_empty()
            && b.trunk.iter().any(|t| matches!(t, TrunkSrc::Row(_)))
        {
            scratch.out_h.clear();
            scratch
                .out_h
                .extend(scratch.out_h_flat.chunks(hw).map(Trunk::from));
        }
        let real_kids = b.total_kids();
        if let Some(arb) = &b.arb {
            if has_t2_energy {
                if real_kids == 0 {
                    // 100% zero-kid energy batch: route exclusively to `tier2_energy.onnx`.
                    ensure_len(&mut scratch.out_logit, 0, 0.0);
                    ensure_len(&mut scratch.out_value, 0, 0.0);
                    let t_run = Instant::now();
                    run_t2_arb_energy(plain, g, c, d_unit, b, arb, scratch)?;
                    RUN_PROF[7].fetch_add(t_run.elapsed().as_nanos() as u64, Relaxed);
                } else if !b.kids_len.contains(&0) {
                    // 100% expand batch: route exclusively to kid-only `tier2.onnx`.
                    run_t2_arb_expand(
                        plain,
                        g,
                        c,
                        gather,
                        arb_folded,
                        arb_compact,
                        per_side_necro,
                        d_unit,
                        b,
                        arb,
                        scratch,
                    )?;
                } else {
                    // Mixed batch: partition zero-kid rows -> `tier2_energy.onnx`, >0-kid rows -> `tier2.onnx`.
                    let mut energy_rows = Vec::new();
                    let mut expand_rows = Vec::new();
                    swap(&mut energy_rows, &mut scratch.split_energy_rows);
                    swap(&mut expand_rows, &mut scratch.split_expand_rows);
                    energy_rows.clear();
                    expand_rows.clear();
                    for (r, &klen) in b.kids_len.iter().enumerate() {
                        if klen == 0 {
                            energy_rows.push(r);
                        } else {
                            expand_rows.push(r);
                        }
                    }
                    let mut full_v2 = Vec::new();
                    let mut full_en = Vec::new();
                    swap(&mut full_v2, &mut scratch.split_sub_v2);
                    swap(&mut full_en, &mut scratch.split_sub_energy);
                    full_v2.clear();
                    full_v2.resize(n2, 0.0);
                    full_en.clear();
                    full_en.resize(n2, f32::NAN);

                    let sub_en = extract_arb_t2_sub_batch(b, arb, &energy_rows, false);
                    let sub_en_arb = sub_en.arb.as_ref().expect("sub energy arb");
                    let t_e = Instant::now();
                    let res_e = run_t2_arb_energy(plain, g.as_deref_mut(), c, d_unit, &sub_en, sub_en_arb, scratch);
                    RUN_PROF[7].fetch_add(t_e.elapsed().as_nanos() as u64, Relaxed);
                    if let Err(err) = res_e {
                        swap(&mut energy_rows, &mut scratch.split_energy_rows);
                        swap(&mut expand_rows, &mut scratch.split_expand_rows);
                        swap(&mut full_v2, &mut scratch.split_sub_v2);
                        swap(&mut full_en, &mut scratch.split_sub_energy);
                        return Err(err);
                    }
                    for (i, &orig_r) in energy_rows.iter().enumerate() {
                        full_v2[orig_r] = scratch.out_v2[i];
                        full_en[orig_r] = scratch.out_energy[i];
                    }

                    let sub_ex = extract_arb_t2_sub_batch(b, arb, &expand_rows, true);
                    let sub_ex_arb = sub_ex.arb.as_ref().expect("sub expand arb");
                    let res_x = run_t2_arb_expand(
                        plain,
                        g,
                        c,
                        gather,
                        arb_folded,
                        arb_compact,
                        per_side_necro,
                        d_unit,
                        &sub_ex,
                        sub_ex_arb,
                        scratch,
                    );
                    if let Err(err) = res_x {
                        swap(&mut energy_rows, &mut scratch.split_energy_rows);
                        swap(&mut expand_rows, &mut scratch.split_expand_rows);
                        swap(&mut full_v2, &mut scratch.split_sub_v2);
                        swap(&mut full_en, &mut scratch.split_sub_energy);
                        return Err(err);
                    }
                    for (i, &orig_r) in expand_rows.iter().enumerate() {
                        full_v2[orig_r] = scratch.out_v2[i];
                        full_en[orig_r] = f32::NAN;
                    }
                    swap(&mut scratch.out_v2, &mut full_v2);
                    swap(&mut scratch.out_energy, &mut full_en);
                    swap(&mut energy_rows, &mut scratch.split_energy_rows);
                    swap(&mut expand_rows, &mut scratch.split_expand_rows);
                    swap(&mut full_v2, &mut scratch.split_sub_v2);
                    swap(&mut full_en, &mut scratch.split_sub_energy);
                }
            } else {
                run_t2_arb_expand(
                    plain,
                    g,
                    c,
                    gather,
                    arb_folded,
                    arb_compact,
                    per_side_necro,
                    d_unit,
                    b,
                    arb,
                    scratch,
                )?;
            }
        } else {
            let t_prep = Instant::now();
            ensure!(
                n2 <= MAX_ROWS && real_kids <= MAX_TOTAL_KIDS,
                "tier-2 batch {n2} rows, {real_kids} kids over the profile"
            );
            let dumping = dump_cfg().is_some();
            let use_hs_cache = gather
                && !dumping
                && g.as_ref().is_some_and(|gr| gr.has_hs_cache());
            let (nh, t, single_fits, try_chunked, use_direct) = if use_hs_cache {
                let (t, _) = prepare_t2_kid(b, 0, n2, 0, scratch);
                let single = g.as_ref().is_some_and(|gr| gr.fits_single_tier2_cached(n2, t));
                let chunked = !single && g.as_ref().is_some_and(|gr| gr.max_tier2_limits().is_some());
                (0usize, t, single, chunked, false)
            } else {
                let (nh, t) = prepare_t2_indices(b, gather, scratch)?;
                let single = gather
                    && g.as_ref()
                        .is_some_and(|gr| gr.fits_single_tier2(n2, t, nh));
                let chunked = gather
                    && !dumping
                    && !single
                    && g.as_ref()
                        .is_some_and(|gr| gr.max_tier2_limits().is_some());
                let direct = single
                    && !dumping
                    && t2_direct_on()
                    && g.as_ref()
                        .is_some_and(|gr| gr.can_tier2_direct(n2, t, nh, hw));
                if !direct && !chunked {
                    materialize_t2_h(b, c, gather, scratch);
                    if gather && dumping {
                        dump_t2(
                            nh,
                            c,
                            &scratch.h,
                            &scratch.hidx,
                            &b.nidx,
                            &b.nscal,
                            &scratch.kid,
                        );
                    }
                }
                (nh, t, single, chunked, direct)
            };
            RUN_PROF[6].fetch_add(t_prep.elapsed().as_nanos() as u64, Relaxed);
            let t_run = Instant::now();
            let replays = if use_hs_cache && single_fits {
                usize::from(
                    g.as_mut()
                        .expect("cached graph")
                        .tier2_cached(b, 0, n2, 0, real_kids, scratch)?,
                )
            } else if use_hs_cache && try_chunked {
                g.as_mut()
                    .expect("chunked cached graph")
                    .tier2_chunked_cached(b, scratch)?
            } else if use_direct {
                usize::from(g.as_mut().expect("direct graph").tier2_direct(
                    n2,
                    real_kids,
                    &b.trunk,
                    &scratch.out_h,
                    &scratch.uniq_pos,
                    &scratch.hidx,
                    &b.nidx,
                    &b.nscal,
                    &scratch.kid,
                    &mut scratch.out_logit,
                    &mut scratch.out_value,
                    &mut scratch.out_v2,
                    &mut scratch.out_energy,
                )?)
            } else if try_chunked {
                g.as_mut().expect("chunked graph").tier2_chunked(b, scratch)?
            } else {
                match g.as_mut() {
                    Some(gr) if gather => usize::from(gr.tier2(
                        n2,
                        real_kids,
                        &scratch.h,
                        &scratch.hidx,
                        &b.nidx,
                        &b.nscal,
                        &scratch.kid,
                        &mut scratch.out_logit,
                        &mut scratch.out_value,
                        &mut scratch.out_v2,
                        &mut scratch.out_energy,
                    )?),
                    _ => 0,
                }
            };
            if replays > 0 {
                CG_CALLS[1].fetch_add(replays as u64, Relaxed);
            } else {
                if g.is_some() {
                    CG_CALLS[3].fetch_add(1, Relaxed);
                }
                let (nh, t) = if use_hs_cache {
                    let (nh_p, t_p) = prepare_t2_indices(b, gather, scratch)?;
                    materialize_t2_h(b, c, gather, scratch);
                    (nh_p, t_p)
                } else {
                    if use_direct || try_chunked {
                        materialize_t2_h(b, c, gather, scratch);
                    }
                    (nh, t)
                };
                let s2 = plain.s2()?;
                let (n, a, sc) = (n2 as i64, MAX_ACTIVE as i64, b.stride_scalars() as i64);
                let nidx = TensorRef::from_array_view(([n, a], b.nidx.as_slice())).map_err(e)?;
                let nscal = TensorRef::from_array_view(([n, sc], b.nscal.as_slice())).map_err(e)?;
                let kid =
                    TensorRef::from_array_view(([t as i64], scratch.kid.as_slice())).map_err(e)?;
                let outs = if gather {
                    let hs = TensorRef::from_array_view((
                        [nh as i64, c as i64, MAPN as i64, MAPN as i64],
                        scratch.h.as_slice(),
                    ))
                    .map_err(e)?;
                    let hidx =
                        TensorRef::from_array_view(([n], scratch.hidx.as_slice())).map_err(e)?;
                    s2.run(ort_inputs![
                        "hs" => hs,
                        "hidx" => hidx,
                        "nidx" => nidx,
                        "nscal" => nscal,
                        "kid" => kid,
                    ])
                } else {
                    let h = TensorRef::from_array_view((
                        [n, c as i64, MAPN as i64, MAPN as i64],
                        scratch.h.as_slice(),
                    ))
                    .map_err(e)?;
                    s2.run(ort_inputs![
                        "h" => h,
                        "nidx" => nidx,
                        "nscal" => nscal,
                        "kid" => kid,
                    ])
                }
                .map_err(e)?;
                let copy_out = |name: &str, dst: &mut Vec<f32>| -> Result<usize> {
                    let (_, v) = outs[name].try_extract_tensor::<f32>().map_err(e)?;
                    ensure_len(dst, v.len(), 0.0);
                    dst[..v.len()].copy_from_slice(v);
                    Ok(v.len())
                };
                copy_out("logit", &mut scratch.out_logit)?;
                copy_out("value", &mut scratch.out_value)?;
                let nv2 = copy_out("v2", &mut scratch.out_v2)?;
                if outs.contains_key("energy") {
                    copy_out("energy", &mut scratch.out_energy)?;
                } else {
                    ensure_len(&mut scratch.out_energy, nv2, f32::NAN);
                    scratch.out_energy[..nv2].fill(f32::NAN);
                }
            }
            RUN_PROF[7].fetch_add(t_run.elapsed().as_nanos() as u64, Relaxed);
        }
    }
    RUN_PROF[1].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    Ok(())
}

static DUMPED: AtomicU64 = AtomicU64::new(0);

struct DumpCfg {
    dir: String,
    every: u64,
    max: u64,
}

fn dump_cfg() -> Option<&'static DumpCfg> {
    static CFG: OnceLock<Option<DumpCfg>> = OnceLock::new();
    CFG.get_or_init(|| {
        let dir = env::var("LATTICE_DUMP_T2").ok()?;
        let parse = |k: &str, d: u64| {
            env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        Some(DumpCfg {
            dir,
            every: parse("LATTICE_DUMP_EVERY", 50).max(1),
            max: parse("LATTICE_DUMP_MAX", 300),
        })
    })
    .as_ref()
}

/// `LATTICE_DUMP_T2=dir`: every `LATTICE_DUMP_EVERY`th (default 50) tier-2
/// call's inputs, up to `LATTICE_DUMP_MAX` (default 300) calls, as
/// `dir/call<i>.bin`: u64 [U, C, rows, kids], then hs (f16), hidx (i32),
/// nidx (i32), nscal (f32) and kid (i32), little-endian. For checking a
/// net's numerics (an INT8 engine against fp16) on real calls.
fn dump_t2(u: usize, c: usize, hs: &[f16], hidx: &[i32], nidx: &[i32], nscal: &[f32], kid: &[i32]) {
    let Some(cfg) = dump_cfg() else {
        return;
    };
    let i = DUMPED.fetch_add(1, Relaxed);
    if i % cfg.every != 0 || i / cfg.every >= cfg.max {
        return;
    }
    let mut buf: Vec<u8> = Vec::new();
    for x in [u, c, hidx.len(), kid.len()] {
        buf.extend_from_slice(&(x as u64).to_le_bytes());
    }
    buf.extend(hs.iter().flat_map(|x| x.to_bits().to_le_bytes()));
    buf.extend(hidx.iter().flat_map(|x| x.to_le_bytes()));
    buf.extend(nidx.iter().flat_map(|x| x.to_le_bytes()));
    buf.extend(nscal.iter().flat_map(|x| x.to_le_bytes()));
    buf.extend(kid.iter().flat_map(|x| x.to_le_bytes()));
    let _ = fs::create_dir_all(&cfg.dir);
    let _ = fs::write(
        Path::new(&cfg.dir).join(format!("call{}.bin", i / cfg.every)),
        buf,
    );
}

/// CUDA device scheduling flags (`driver_types.h`) for `cudaSetDeviceFlags`.
const CUDA_DEVICE_SCHEDULE_YIELD: u32 = 0x02;
const CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC: u32 = 0x04;
/// `cudaErrorSetOnActiveProcess` in CUDA 10.1–13.x runtime API.
const CUDA_ERROR_SET_ON_ACTIVE_PROCESS: i32 = 708;

/// Parse `LATTICE_CUDA_SYNC=blocking|yield|spin` (default `spin` -> `None`,
/// leaving CUDA's default spin behavior untouched until explicitly overridden).
fn parse_cuda_sync_flags(env_val: Option<&str>) -> Option<u32> {
    let raw = env_val?.trim();
    if raw.eq_ignore_ascii_case("blocking") {
        Some(CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC)
    } else if raw.eq_ignore_ascii_case("yield") {
        Some(CUDA_DEVICE_SCHEDULE_YIELD)
    } else {
        None
    }
}

fn cuda_sync_flags_from_env() -> Option<u32> {
    let val = env_var("LATTICE_CUDA_SYNC").ok();
    parse_cuda_sync_flags(val.as_deref())
}

/// Apply `LATTICE_CUDA_SYNC` via `cudaSetDeviceFlags` at most once per process,
/// before CUDA primary context creation. Ignores `cudaErrorSetOnActiveProcess`
/// cleanly if a context is already active.
unsafe fn apply_cuda_sync_flags_once(lib: &Library) {
    static APPLIED: OnceLock<()> = OnceLock::new();
    let Some(flags) = cuda_sync_flags_from_env() else {
        return;
    };
    APPLIED.get_or_init(|| {
        let Ok(set_flags) = lib.get::<unsafe extern "C" fn(u32) -> i32>(b"cudaSetDeviceFlags\0")
        else {
            return;
        };
        let rc = set_flags(flags);
        if rc != 0 {
            if let Ok(get_last) = lib.get::<unsafe extern "C" fn() -> i32>(b"cudaGetLastError\0") {
                let _ = get_last();
            }
            if rc != CUDA_ERROR_SET_ON_ACTIVE_PROCESS {
                eprintln!("warning: cudaSetDeviceFlags(0x{flags:x}) returned {rc}");
            }
        }
    });
}

/// Best-effort early `cudaSetDeviceFlags` call before ORT creates a CUDA context.
fn maybe_apply_cuda_sync_flags_early() {
    if cuda_sync_flags_from_env().is_none() {
        return;
    }
    // SAFETY: loading `libcudart` and resolving documented symbols.
    unsafe {
        if let Ok(lib) = Library::new("libcudart.so.12").or_else(|_| Library::new("libcudart.so.13"))
        {
            apply_cuda_sync_flags_once(&lib);
        }
    }
}

/// The CUDA runtime entry points the graph path needs, from the `libcudart`
/// ORT already loaded.
struct Cuda {
    _lib: Library,
    memcpy_async: unsafe extern "C" fn(*mut u8, *const u8, usize, i32, *mut u8) -> i32,
    stream_sync: unsafe extern "C" fn(*mut u8) -> i32,
    /// This runner's non-blocking stream: copies must not serialize against
    /// ORT's streams or the other runners'.
    stream: *mut u8,
    /// Pinned staging (2026-11-01; `LATTICE_PINNED=0` turns it off): copies from pageable `Vec`s are staged by the
    /// driver and ran ~8x slower than t1sweep's under load (tier-1 copy-out 0.52 ms for ~60 rows). Inputs are
    /// memcpy'd into `pin_in` and DMA'd from there; outputs DMA'd into `pin_out` and memcpy'd out at `sync`.
    pin_in: *mut u8,
    pin_out: *mut u8,
    pin_cap: usize,
    in_off: Cell<usize>,
    out_off: Cell<usize>,
    /// Outputs staged in `pin_out` awaiting `sync`: (destination, offset, bytes).
    pend: RefCell<Vec<(usize, usize, usize)>>,
}

// SAFETY: the stream handle is usable from any thread; one runner owns it.
unsafe impl Send for Cuda {}

impl Cuda {
    fn load() -> Result<Self> {
        type StreamCreate = unsafe extern "C" fn(*mut *mut u8, u32) -> i32;
        // SAFETY: loading the CUDA runtime and resolving documented symbols
        // with their documented signatures.
        unsafe {
            let lib = Library::new("libcudart.so.12")
                .or_else(|_| Library::new("libcudart.so.13"))?;
            apply_cuda_sync_flags_once(&lib);
            let memcpy_async =
                *lib.get::<unsafe extern "C" fn(*mut u8, *const u8, usize, i32, *mut u8) -> i32>(
                    b"cudaMemcpyAsync\0",
                )?;
            let stream_sync =
                *lib.get::<unsafe extern "C" fn(*mut u8) -> i32>(b"cudaStreamSynchronize\0")?;
            let create = *lib.get::<StreamCreate>(b"cudaStreamCreateWithFlags\0")?;
            let mut stream: *mut u8 = null_mut();
            // cudaStreamNonBlocking = 1
            let rc = create(&mut stream, 1);
            ensure!(rc == 0, "cudaStreamCreateWithFlags failed: {rc}");
            let pinned = env::var("LATTICE_PINNED").map_or(true, |v| v != "0");
            let (mut pin_in, mut pin_out, mut pin_cap) = (null_mut(), null_mut(), 0usize);
            if pinned {
                let host_alloc = *lib
                    .get::<unsafe extern "C" fn(*mut *mut u8, usize, u32) -> i32>(
                        b"cudaHostAlloc\0",
                    )?;
                let cap = 32usize << 20;
                // cudaHostAllocDefault = 0
                if host_alloc(&mut pin_in, cap, 0) == 0
                    && host_alloc(&mut pin_out, cap, 0) == 0
                {
                    pin_cap = cap;
                }
            }
            Ok(Cuda {
                _lib: lib,
                memcpy_async,
                stream_sync,
                stream,
                pin_in,
                pin_out,
                pin_cap,
                in_off: Cell::new(0),
                out_off: Cell::new(0),
                pend: RefCell::new(Vec::new()),
            })
        }
    }

    /// Queue a host -> device copy of `src` to device address `dst`.
    fn h2d<T>(&self, dst: usize, src: &[T]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let n = size_of_val(src);
        let off = self.in_off.get();
        let rc = if self.pin_cap > 0 && off + n <= self.pin_cap {
            // SAFETY: `pin_in` holds `pin_cap` bytes; [off, off + n) is unused until `sync` resets the offsets.
            unsafe {
                copy_nonoverlapping(src.as_ptr() as *const u8, self.pin_in.add(off), n);
                self.in_off.set((off + n + 255) & !255);
                (self.memcpy_async)(dst as *mut u8, self.pin_in.add(off), n, 1, self.stream)
            }
        } else {
            // SAFETY: `dst` is a bound buffer at least this long (the caller
            // checked the bucket), `src` lives until `sync`.
            unsafe {
                (self.memcpy_async)(dst as *mut u8, src.as_ptr() as *const u8, n, 1, self.stream)
            }
        };
        ensure!(rc == 0, "cudaMemcpyAsync (to device) failed: {rc}");
        Ok(())
    }

    /// Queue a host -> device copy of `n_trunks` trunk slices (each `hw` `f16`s)
    /// gathered directly into `pin_in`, avoiding an intermediate contiguous
    /// `Vec<f16>`. Returns `Ok(true)` when staged in `pin_in`, or `Ok(false)` if
    /// pinned staging is off or lacks room (caller falls back to `h2d`).
    fn h2d_gather_f16<'a, I>(&self, dst: usize, n_trunks: usize, hw: usize, imgs: I) -> Result<bool>
    where
        I: Iterator<Item = &'a [f16]>,
    {
        let total = n_trunks * hw;
        if total == 0 {
            return Ok(true);
        }
        let n = total * size_of::<f16>();
        let off = self.in_off.get();
        if self.pin_cap == 0 || off + n > self.pin_cap {
            return Ok(false);
        }
        let chunk_bytes = hw * size_of::<f16>();
        // SAFETY: `pin_in` holds `pin_cap` bytes; `[off, off + n)` is unused
        // until `sync` resets `in_off`, and every `img` has length `hw`.
        let rc = unsafe {
            let mut cur = self.pin_in.add(off);
            let mut written = 0usize;
            for img in imgs {
                debug_assert_eq!(img.len(), hw);
                copy_nonoverlapping(img.as_ptr() as *const u8, cur, chunk_bytes);
                cur = cur.add(chunk_bytes);
                written += chunk_bytes;
            }
            debug_assert_eq!(written, n);
            self.in_off.set((off + n + 255) & !255);
            (self.memcpy_async)(dst as *mut u8, self.pin_in.add(off), n, 1, self.stream)
        };
        ensure!(rc == 0, "cudaMemcpyAsync (to device gather) failed: {rc}");
        Ok(true)
    }

    /// Queue a device -> host copy of `n_elems` `f16`s directly into `pin_out`
    /// without queuing an intermediate copy in `pend`. Returns `Ok(Some(off))`
    /// so the caller can construct [`Trunk`]s straight from `pin_out` right
    /// after [`Self::sync`], or `Ok(None)` if pinned staging is off/full.
    fn d2h_pin_f16(&self, src: usize, n_elems: usize) -> Result<Option<usize>> {
        if n_elems == 0 {
            return Ok(Some(0));
        }
        let n = n_elems * size_of::<f16>();
        let off = self.out_off.get();
        if self.pin_cap == 0 || off + n > self.pin_cap {
            return Ok(None);
        }
        self.out_off.set((off + n + 255) & !255);
        // SAFETY: `pin_out` holds `pin_cap` bytes, aligned to 256 bytes (>= align_of::<f16>()),
        // and `[off, off + n)` is untouched until the next `d2h` after `sync`.
        let rc = unsafe {
            (self.memcpy_async)(self.pin_out.add(off), src as *const u8, n, 2, self.stream)
        };
        ensure!(rc == 0, "cudaMemcpyAsync (to pinned host) failed: {rc}");
        Ok(Some(off))
    }

    /// Append `n_elems` raw `f16` values from `pin_out` at `pin_off + byte_off`
    /// directly into `dst` in one flat `memcpy` (zero zero-fill, zero per-trunk `Arc` allocs).
    fn append_f16_from_pin(
        &self,
        pin_off: usize,
        byte_off: usize,
        n_elems: usize,
        dst: &mut Vec<f16>,
    ) {
        if n_elems == 0 {
            return;
        }
        let n_bytes = n_elems * size_of::<f16>();
        let start = pin_off + byte_off;
        debug_assert!(start + n_bytes <= self.pin_cap);
        debug_assert_eq!(start % align_of::<f16>(), 0);
        let old_len = dst.len();
        dst.reserve(n_elems);
        // SAFETY: `sync()` completed the D2H DMA into `pin_out[start..start + n_bytes]`,
        // `dst` has spare capacity >= `n_elems`, and all `n_elems` are written before `set_len`.
        unsafe {
            copy_nonoverlapping(
                self.pin_out.add(start),
                dst.as_mut_ptr().add(old_len) as *mut u8,
                n_bytes,
            );
            dst.set_len(old_len + n_elems);
        }
    }

    /// Deinterleave `out_logit.len()` pairs of `f16` `[logit, value]` directly out of
    /// `pin_out` at `pin_off + byte_off` after [`Self::sync`].
    #[allow(dead_code)]
    fn read_kid_lv_f16_from_pin(
        &self,
        pin_off: usize,
        byte_off: usize,
        out_logit: &mut [f32],
        out_value: &mut [f32],
    ) {
        let n = out_logit.len();
        debug_assert_eq!(n, out_value.len());
        if n == 0 {
            return;
        }
        let start = pin_off + byte_off;
        let n_bytes = n * 2 * size_of::<f16>();
        debug_assert!(start + n_bytes <= self.pin_cap);
        debug_assert_eq!(start % align_of::<f16>(), 0);
        // SAFETY: `sync()` completed the D2H DMA into `pin_out`, `start` is aligned for `f16`.
        let src = unsafe { from_raw_parts(self.pin_out.add(start) as *const f16, n * 2) };
        for (i, pair) in src.chunks_exact(2).enumerate() {
            out_logit[i] = pair[0].to_f32();
            out_value[i] = pair[1].to_f32();
        }
    }

    /// Materialize `n_trunks` [`Trunk`]s of length `hw` straight out of `pin_out`
    /// at byte offset `off`, immediately after [`Self::sync`] and before any
    /// subsequent `d2h`.
    fn read_trunks_from_pin(&self, off: usize, n_trunks: usize, hw: usize, out_h: &mut Vec<Trunk>) {
        let total = n_trunks * hw;
        if total == 0 {
            return;
        }
        debug_assert!(off + total * size_of::<f16>() <= self.pin_cap);
        debug_assert_eq!(off % align_of::<f16>(), 0);
        // SAFETY: `sync()` completed the D2H DMA into `pin_out[off..off + total*2]`,
        // `off` is 256-byte aligned, and no new `d2h` has been queued yet.
        let slice = unsafe { from_raw_parts(self.pin_out.add(off) as *const f16, total) };
        out_h.extend(slice.chunks(hw).map(Trunk::from));
    }

    /// Reserve a 256-byte-aligned region of `bytes` bytes inside `pin_in` and
    /// return `(pin_off, ptr)` for packing multiple input tensors into a single
    /// slab transfer, committed with [`Self::h2d_commit_pin`]. Returns `None`
    /// if pinned staging is disabled or lacks room (caller falls back to
    /// per-tensor `h2d`).
    fn pin_in_reserve(&self, bytes: usize) -> Option<(usize, *mut u8)> {
        if bytes == 0 {
            return Some((self.in_off.get(), null_mut()));
        }
        let off = self.in_off.get();
        if self.pin_cap == 0 || off + bytes > self.pin_cap {
            return None;
        }
        // SAFETY: `pin_in` holds `pin_cap` bytes; `[off, off + bytes)` is
        // disjoint from earlier staged transfers until `sync` resets `in_off`.
        let ptr = unsafe { self.pin_in.add(off) };
        Some((off, ptr))
    }

    /// Remaining writable bytes in `pin_in` before the next [`Self::sync`].
    #[inline]
    fn pin_in_avail(&self) -> usize {
        self.pin_cap.saturating_sub(self.in_off.get())
    }

    /// Queue a device -> device `cudaMemcpyAsync` of `bytes` bytes on this runner's stream.
    fn d2d(&self, dst: usize, src: usize, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `src` and `dst` are disjoint live CUDA device allocations of at least
        // `bytes` bytes on the active device; `cudaMemcpyDeviceToDevice = 3`.
        let rc = unsafe {
            (self.memcpy_async)(dst as *mut u8, src as *const u8, bytes, 3, self.stream)
        };
        ensure!(rc == 0, "cudaMemcpyAsync (device to device) failed: {rc}");
        Ok(())
    }

    /// Pack `src` (`i32`) padded to `cap_elems` with `pad` directly into `pin_in` and queue
    /// `h2d_commit_pin` to `dst` (used for `hidx` so dummy bucket rows always point at a
    /// pinned `HsCache` slot).
    fn h2d_pin_i32_padded(&self, dst: usize, src: &[i32], cap_elems: usize, pad: i32) -> Result<bool> {
        let bytes = cap_elems * size_of::<i32>();
        let Some((pin_off, base)) = self.pin_in_reserve(bytes) else {
            return Ok(false);
        };
        // SAFETY: `base` points to `bytes` 256B-aligned writable bytes in `pin_in`.
        unsafe { pack_slab_i32_tail(base, 0, src, cap_elems, pad) };
        self.h2d_commit_pin(dst, pin_off, bytes)?;
        Ok(true)
    }

    /// Widen active `src` (`u8`) to `i32` directly into `pin_in` (zero tail) and queue H2D to `dst`.
    fn h2d_pin_u8_to_i32(&self, dst: usize, src: &[u8]) -> Result<bool> {
        let bytes = src.len() * size_of::<i32>();
        let Some((pin_off, base)) = self.pin_in_reserve(bytes) else {
            return Ok(false);
        };
        // SAFETY: `base` points to `bytes` 256B-aligned writable bytes in `pin_in`.
        unsafe { pack_slab_u8_to_i32_tail(base, 0, src, src.len()) };
        self.h2d_commit_pin(dst, pin_off, bytes)?;
        Ok(true)
    }

    /// Widen active `src` (`u8`) to `f32` directly into `pin_in` (zero tail) and queue H2D to `dst`.
    fn h2d_pin_u8_to_f32(&self, dst: usize, src: &[u8]) -> Result<bool> {
        let bytes = src.len() * size_of::<f32>();
        let Some((pin_off, base)) = self.pin_in_reserve(bytes) else {
            return Ok(false);
        };
        // SAFETY: `base` points to `bytes` 256B-aligned writable bytes in `pin_in`.
        unsafe { pack_slab_u8_to_f32_tail(base, 0, src, src.len()) };
        self.h2d_commit_pin(dst, pin_off, bytes)?;
        Ok(true)
    }

    /// Narrow active `src` (`f32`) to `f16` directly into `pin_in` (zero tail) and queue H2D to `dst`.
    fn h2d_pin_f32_to_f16(&self, dst: usize, src: &[f32]) -> Result<bool> {
        let bytes = src.len() * size_of::<f16>();
        let Some((pin_off, base)) = self.pin_in_reserve(bytes) else {
            return Ok(false);
        };
        // SAFETY: `base` points to `bytes` 256B-aligned writable bytes in `pin_in`.
        unsafe { pack_slab_f32_to_f16_tail(base, 0, src, src.len()) };
        self.h2d_commit_pin(dst, pin_off, bytes)?;
        Ok(true)
    }

    /// Pack active `t0s[..].rtbl_flat` directly into `pin_in` (zero tail) and queue H2D to `dst`.
    fn h2d_pin_t1_rtbl(&self, dst: usize, t0s: &[Arc<T0Out>], d_unit: usize) -> Result<bool> {
        let bytes = t0s.len() * MAX_ROSTER_SLOTS * d_unit * size_of::<f32>();
        let Some((pin_off, base)) = self.pin_in_reserve(bytes) else {
            return Ok(false);
        };
        // SAFETY: `base` points to `bytes` 256B-aligned writable bytes in `pin_in`.
        unsafe { pack_slab_t1_rtbl_tail(base, 0, t0s, t0s.len(), d_unit) };
        self.h2d_commit_pin(dst, pin_off, bytes)?;
        Ok(true)
    }

    /// Pack active `t0s[..].ctx` directly into `pin_in` (zero tail) and queue H2D to `dst`.
    fn h2d_pin_t1_ctx(&self, dst: usize, t0s: &[Arc<T0Out>]) -> Result<bool> {
        let bytes = t0s.len() * T0_CTX_DIM * size_of::<f32>();
        let Some((pin_off, base)) = self.pin_in_reserve(bytes) else {
            return Ok(false);
        };
        // SAFETY: `base` points to `bytes` 256B-aligned writable bytes in `pin_in`.
        unsafe { pack_slab_t1_ctx_tail(base, 0, t0s, t0s.len()) };
        self.h2d_commit_pin(dst, pin_off, bytes)?;
        Ok(true)
    }

    /// Pack active `t0s[..].rnecro_flat` directly into `pin_in` (zero tail) and queue H2D to `dst`.
    fn h2d_pin_t1_rnecro(&self, dst: usize, t0s: &[Arc<T0Out>], d_unit: usize) -> Result<bool> {
        let bytes = t0s.len() * 2 * d_unit * size_of::<f32>();
        let Some((pin_off, base)) = self.pin_in_reserve(bytes) else {
            return Ok(false);
        };
        // SAFETY: `base` points to `bytes` 256B-aligned writable bytes in `pin_in`.
        unsafe { pack_slab_t1_rnecro_tail(base, 0, t0s, t0s.len(), d_unit) };
        self.h2d_commit_pin(dst, pin_off, bytes)?;
        Ok(true)
    }

    /// Pack active compact `k_pack` (`n_kids` `i32`s) directly into `pin_in` and queue H2D to `dst`.
    fn h2d_pin_compact_kids(
        &self,
        dst: usize,
        n_kids: usize,
        cap_t: usize,
        src: FoldedKidsSrc<'_>,
    ) -> Result<bool> {
        let bytes = n_kids * size_of::<i32>();
        let Some((pin_off, base)) = self.pin_in_reserve(bytes) else {
            return Ok(false);
        };
        // SAFETY: `base` points to `bytes` 256B-aligned writable bytes in `pin_in`.
        let written = unsafe { pack_compact_kids_to_slab(base, 0, cap_t, src) };
        debug_assert_eq!(written, n_kids);
        self.h2d_commit_pin(dst, pin_off, bytes)?;
        Ok(true)
    }

    /// Queue ONE host -> device `cudaMemcpyAsync` of `bytes` bytes packed into
    /// `pin_in` at `pin_off` (from [`Self::pin_in_reserve`]) into device slab
    /// address `dst`.
    fn h2d_commit_pin(&self, dst: usize, pin_off: usize, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        debug_assert_eq!(pin_off, self.in_off.get());
        debug_assert!(pin_off + bytes <= self.pin_cap);
        self.in_off.set(align_up(pin_off + bytes, SLAB_ALIGN));
        // SAFETY: `[pin_off, pin_off + bytes)` in `pin_in` is initialized by
        // the caller and stays valid until `sync`; `dst` is a live device slab
        // of at least `bytes` bytes.
        let rc = unsafe {
            (self.memcpy_async)(
                dst as *mut u8,
                self.pin_in.add(pin_off),
                bytes,
                1,
                self.stream,
            )
        };
        ensure!(rc == 0, "cudaMemcpyAsync (slab to device) failed: {rc}");
        Ok(())
    }

    /// Queue ONE device -> host `cudaMemcpyAsync` of `bytes` bytes from device
    /// slab `src` directly into `pin_out`, returning `Ok(Some(pin_off))` so the
    /// caller can read all outputs from `pin_out` right after [`Self::sync`],
    /// or `Ok(None)` if pinned staging is disabled or full.
    fn d2h_pin_bytes(&self, src: usize, bytes: usize) -> Result<Option<usize>> {
        if bytes == 0 {
            return Ok(Some(0));
        }
        let off = self.out_off.get();
        if self.pin_cap == 0 || off + bytes > self.pin_cap {
            return Ok(None);
        }
        self.out_off.set(align_up(off + bytes, SLAB_ALIGN));
        // SAFETY: `pin_out` holds `pin_cap` bytes, `off` is 256B-aligned, and
        // `[off, off + bytes)` is untouched until the next `d2h` after `sync`.
        let rc = unsafe {
            (self.memcpy_async)(
                self.pin_out.add(off),
                src as *const u8,
                bytes,
                2,
                self.stream,
            )
        };
        ensure!(rc == 0, "cudaMemcpyAsync (slab to pinned host) failed: {rc}");
        Ok(Some(off))
    }

    /// Copy `dst.len()` elements of `T` out of `pin_out` at `pin_off + byte_off`
    /// immediately after [`Self::sync`] and before any subsequent `d2h`.
    fn read_from_pin<T: Copy>(&self, pin_off: usize, byte_off: usize, dst: &mut [T]) {
        if dst.is_empty() {
            return;
        }
        let n_bytes = size_of_val(dst);
        let start = pin_off + byte_off;
        debug_assert!(start + n_bytes <= self.pin_cap);
        debug_assert_eq!(start % align_of::<T>(), 0);
        // SAFETY: `sync()` completed the D2H DMA into `pin_out`, `start` is
        // aligned for `T`, and `dst` is disjoint from `pin_out`.
        unsafe {
            copy_nonoverlapping(self.pin_out.add(start), dst.as_mut_ptr() as *mut u8, n_bytes);
        }
    }

    /// Queue a device -> host copy into `dst` from device address `src`.
    fn d2h<T>(&self, dst: &mut [T], src: usize) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let n = size_of_val(dst);
        let off = self.out_off.get();
        let rc = if self.pin_cap > 0 && off + n <= self.pin_cap {
            self.out_off.set((off + n + 255) & !255);
            self.pend
                .borrow_mut()
                .push((dst.as_mut_ptr() as usize, off, n));
            // SAFETY: as `h2d`; `dst` is written at `sync`, before the caller reads it.
            unsafe {
                (self.memcpy_async)(self.pin_out.add(off), src as *const u8, n, 2, self.stream)
            }
        } else {
            // SAFETY: as `h2d`.
            unsafe {
                (self.memcpy_async)(
                    dst.as_mut_ptr() as *mut u8,
                    src as *const u8,
                    n,
                    2,
                    self.stream,
                )
            }
        };
        ensure!(rc == 0, "cudaMemcpyAsync (to host) failed: {rc}");
        Ok(())
    }

    /// Wait for this runner's queued copies.
    fn sync(&self) -> Result<()> {
        // SAFETY: our own stream.
        let rc = unsafe { (self.stream_sync)(self.stream) };
        ensure!(rc == 0, "cudaStreamSynchronize failed: {rc}");
        for (dst, off, n) in self.pend.borrow_mut().drain(..) {
            // SAFETY: the copy into `pin_out` completed (synchronized above); `dst` is the caller's live buffer
            // passed to `d2h` in this same phase.
            unsafe { copy_nonoverlapping(self.pin_out.add(off), dst as *mut u8, n) };
        }
        self.in_off.set(0);
        self.out_off.set(0);
        Ok(())
    }
}

/// Runtime control for active-slice-only `pin_in` H2D staging (`LATTICE_ACTIVE_SLICE_H2D`):
/// - `Auto` (default / `1`): use active-slice H2D when padded tail >= [`ACTIVE_SLICE_TAIL_BYTES`].
/// - `Off` (`0` / `false`): always use full-bucket single-slab H2D (A/B parity kill-switch).
/// - `Force` (`force` / `always`): always use active-slice H2D whenever `active_rows < cap_rows`.
///
/// Safety invariant (stale bucket tails `[active_rows..cap_rows)`):
/// Every op in `tier1.onnx`, `tier2.onnx`, and `tier2_energy.onnx` is strictly row-independent
/// across batch dimension `B`, and every Tier-2 kid head gathers from row `k_pack >> 14` with
/// zero cross-kid or per-row reductions over `K`. Bucket device slabs are zero-initialized
/// before CUDA-graph capture and only ever overwritten by valid active rows, while `hidx`
/// ALWAYS pads `[active_rows..cap_rows)` with `hidx_pad` (a slot pinned by the current replay)
/// so dummy rows never read an unpinned `HsCache` slot under `LATTICE_SESSIONS >= 2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveSliceMode {
    Auto,
    Off,
    Force,
}

fn parse_active_slice_mode(val: Option<&str>) -> ActiveSliceMode {
    match val.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") => ActiveSliceMode::Off,
        Some(v) if v.eq_ignore_ascii_case("force") || v.eq_ignore_ascii_case("always") => {
            ActiveSliceMode::Force
        }
        _ => ActiveSliceMode::Auto,
    }
}

fn active_slice_mode() -> ActiveSliceMode {
    static V: OnceLock<ActiveSliceMode> = OnceLock::new();
    *V.get_or_init(|| {
        parse_active_slice_mode(env_var("LATTICE_ACTIVE_SLICE_H2D").ok().as_deref())
    })
}

/// Minimum padded-tail byte savings before switching from single-slab `h2d_commit_pin`
/// to per-tensor active-slice `pin_in` H2D copies (balances extra `cudaMemcpyAsync`
/// launches against CPU zero-fill + PCIe DMA of unused bucket tail rows).
const ACTIVE_SLICE_TAIL_BYTES: usize = 32 * 1024;

#[inline]
const fn should_use_active_slice_h2d_with_mode(
    active_rows: usize,
    cap_rows: usize,
    row_bytes: usize,
    mode: ActiveSliceMode,
) -> bool {
    if active_rows >= cap_rows {
        return false;
    }
    match mode {
        ActiveSliceMode::Off => false,
        ActiveSliceMode::Force => true,
        ActiveSliceMode::Auto => {
            (cap_rows - active_rows).saturating_mul(row_bytes) >= ACTIVE_SLICE_TAIL_BYTES
        }
    }
}

#[inline]
fn should_use_active_slice_h2d(
    active_rows: usize,
    cap_rows: usize,
    row_bytes: usize,
) -> bool {
    should_use_active_slice_h2d_with_mode(active_rows, cap_rows, row_bytes, active_slice_mode())
}

/// Active per-row H2D bytes for `arb24` Tier-1 dynamic inputs.
#[inline]
const fn t1_arb_row_bytes(
    n_scalars: usize,
    d_unit: usize,
    per_side_necro: bool,
    spells: bool,
) -> usize {
    let mut b = CELLS * size_of::<i32>() * 2
        + n_scalars * size_of::<f32>()
        + MAX_ROSTER_SLOTS * 2 * size_of::<f32>()
        + MAX_ROSTER_SLOTS * d_unit * size_of::<f32>()
        + T0_CTX_DIM * size_of::<f32>();
    if per_side_necro {
        b += 2 * d_unit * size_of::<f32>();
    }
    if spells {
        b += RSPELL_LEN + RDUR_LEN;
    }
    b
}

/// Active per-row H2D bytes for compact Tier-2 / Tier-2-energy dynamic row inputs (excluding `hidx` and `k_pack`).
#[inline]
const fn t2_compact_row_bytes(n_scalars: usize, spells: bool) -> usize {
    let mut b = CELLS * 2 + MAX_ROSTER_SLOTS * 2 + n_scalars * size_of::<f16>();
    if spells {
        b += RSPELL_LEN + RDUR_LEN;
    }
    b
}

/// Required byte alignment for sub-tensors packed inside a CUDA device slab
/// (matches CUDA `cudaMalloc` / TensorRT alignment and `pin_in`/`pin_out` alignment).
const SLAB_ALIGN: usize = 256;

#[inline]
const fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

/// Plans 256-byte-aligned sub-tensor offsets inside a contiguous CUDA device slab.
#[derive(Default)]
struct SlabPlan {
    bytes: usize,
}

impl SlabPlan {
    fn reserve<T>(&mut self, elems: usize) -> usize {
        let off = align_up(self.bytes, SLAB_ALIGN);
        let byte_len = elems
            .checked_mul(size_of::<T>())
            .expect("slab tensor byte size overflow");
        self.bytes = off
            .checked_add(byte_len)
            .expect("slab total byte size overflow");
        off
    }

    fn total_bytes(&self) -> usize {
        align_up(self.bytes, SLAB_ALIGN)
    }
}

/// Device slab backing allocation (`Tensor<u8>`) with a guaranteed
/// `SLAB_ALIGN`-aligned base pointer.
struct DeviceSlab {
    tensor: Tensor<u8>,
    base_ptr: usize,
    bytes: usize,
}

impl DeviceSlab {
    fn new(alloc: &Allocator, bytes: usize) -> Result<Self> {
        let e = |e: OrtError| anyhow!("{e}");
        let total = align_up(bytes.max(1), SLAB_ALIGN);
        let mut tensor = Tensor::<u8>::new(alloc, [total + SLAB_ALIGN]).map_err(e)?;
        let raw_ptr = tensor.data_ptr_mut() as usize;
        let base_ptr = align_up(raw_ptr, SLAB_ALIGN);
        debug_assert!(base_ptr + total <= raw_ptr + total + SLAB_ALIGN);
        Ok(DeviceSlab {
            tensor,
            base_ptr,
            bytes: total,
        })
    }

    fn desc(&self) -> SlabDesc {
        SlabDesc {
            dev_ptr: self.base_ptr,
            bytes: self.bytes,
        }
    }
}

/// Device address and usable byte length of a [`Graph`]'s input or output slab.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct SlabDesc {
    dev_ptr: usize,
    bytes: usize,
}

/// 256-byte-aligned byte offsets of each dynamic sub-tensor inside a [`Graph`]'s
/// `in_slab` and `out_slab`.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct GraphSlabOffs {
    // Tier-1 inputs (inside `in_slab`)
    ridx: usize,
    rscal: usize,
    rboard: usize,
    rterr: usize,
    rreinf: usize,
    rtbl: usize,
    rt0_ctx: usize,
    rnecro: usize,
    rspell: usize,
    rdur: usize,
    // Tier-1 outputs (inside `out_slab`)
    v1: usize,
    h: usize,
    // Tier-2 dynamic inputs (inside `in_slab`)
    hidx: usize,
    nidx: usize,
    nfinal: usize,
    nflags: usize,
    nreinf: usize,
    nscal: usize,
    nspell: usize,
    ndur: usize,
    kid: usize,
    k_slot: usize,
    k_src: usize,
    k_dst: usize,
    k_mv_scale: usize,
    k_sp_idx: usize,
    k_sp_mask: usize,
    /// Wave-1 compact single packed kid descriptor `k_pack: i32[T]` (placed LAST in `in_slab`).
    k_pack: usize,
    // Tier-2 outputs (inside `out_slab`)
    v2: usize,
    energy: Option<usize>,
    logit: usize,
    value: usize,
    /// Wave-1 compact interleaved `kid_lv: f16[T, 2]` (`[logit, val]`, killing dead-tail `logit` DMA).
    kid_lv: Option<usize>,
}

fn t1_slab_layout(
    b: usize,
    c: usize,
    n_scalars: usize,
    arb_roster: bool,
    d_unit: usize,
    per_side_necro: bool,
) -> (GraphSlabOffs, usize, usize) {
    let mut in_plan = SlabPlan::default();
    let mut out_plan = SlabPlan::default();
    let mut offs = GraphSlabOffs::default();
    if arb_roster {
        offs.rboard = in_plan.reserve::<i32>(b * CELLS);
        offs.rterr = in_plan.reserve::<i32>(b * CELLS);
        offs.rscal = in_plan.reserve::<f32>(b * n_scalars);
        offs.rreinf = in_plan.reserve::<f32>(b * MAX_ROSTER_SLOTS * 2);
        offs.rtbl = in_plan.reserve::<f32>(b * MAX_ROSTER_SLOTS * d_unit);
        offs.rt0_ctx = in_plan.reserve::<f32>(b * T0_CTX_DIM);
        if per_side_necro {
            offs.rnecro = in_plan.reserve::<f32>(b * 2 * d_unit);
        }
        if is_spells_model(n_scalars) {
            offs.rspell = in_plan.reserve::<u8>(b * RSPELL_LEN);
            offs.rdur = in_plan.reserve::<u8>(b * RDUR_LEN);
        }
    } else {
        offs.ridx = in_plan.reserve::<i32>(b * MAX_ACTIVE);
        offs.rscal = in_plan.reserve::<f32>(b * n_scalars);
    }
    offs.v1 = out_plan.reserve::<f32>(b);
    offs.h = out_plan.reserve::<f16>(b * c * CELLS);
    (offs, in_plan.total_bytes(), out_plan.total_bytes())
}

fn t2_slab_layout_ext(
    b: usize,
    t: usize,
    n_scalars: usize,
    arb_roster: bool,
    arb_folded: bool,
    arb_compact: bool,
    has_energy: bool,
) -> (GraphSlabOffs, usize, usize) {
    let mut in_plan = SlabPlan::default();
    let mut out_plan = SlabPlan::default();
    let mut offs = GraphSlabOffs::default();
    offs.hidx = in_plan.reserve::<i32>(b);
    if arb_roster && arb_compact {
        offs.nfinal = in_plan.reserve::<u8>(b * CELLS);
        offs.nflags = in_plan.reserve::<u8>(b * CELLS);
        offs.nreinf = in_plan.reserve::<u8>(b * MAX_ROSTER_SLOTS * 2);
        offs.nscal = in_plan.reserve::<f16>(b * n_scalars);
        if is_spells_model(n_scalars) {
            offs.nspell = in_plan.reserve::<u8>(b * RSPELL_LEN);
            offs.ndur = in_plan.reserve::<u8>(b * RDUR_LEN);
        }
        // `k_pack` LAST so partial-kid calls DMA only `offs.k_pack + n_kids * 4`!
        offs.k_pack = in_plan.reserve::<i32>(t);
        offs.v2 = out_plan.reserve::<f32>(b);
        offs.energy = has_energy.then(|| out_plan.reserve::<f32>(b));
        offs.kid_lv = Some(out_plan.reserve::<f16>(t * 2));
        return (offs, in_plan.total_bytes(), out_plan.total_bytes());
    }
    if arb_roster {
        offs.nfinal = in_plan.reserve::<i32>(b * CELLS);
        offs.nflags = in_plan.reserve::<i32>(b * CELLS);
        offs.nreinf = in_plan.reserve::<f32>(b * MAX_ROSTER_SLOTS * 2);
        offs.nscal = in_plan.reserve::<f32>(b * n_scalars);
    } else {
        offs.nidx = in_plan.reserve::<i32>(b * MAX_ACTIVE);
        offs.nscal = in_plan.reserve::<f32>(b * n_scalars);
    }
    if arb_roster && arb_folded {
        offs.k_slot = in_plan.reserve::<i32>(t);
        offs.k_src = in_plan.reserve::<i32>(t);
        offs.k_dst = in_plan.reserve::<i32>(t);
        offs.k_mv_scale = in_plan.reserve::<f32>(t);
        offs.k_sp_idx = in_plan.reserve::<i32>(t);
        offs.k_sp_mask = in_plan.reserve::<f32>(t);
    } else {
        offs.kid = in_plan.reserve::<i32>(t);
    }
    // Order `v2` (+ optional `energy`) before `logit`/`value` so zero-kid calls
    // skip kid D2H and partial-kid calls avoid copying the unused tail of `value`.
    offs.v2 = out_plan.reserve::<f32>(b);
    offs.energy = has_energy.then(|| out_plan.reserve::<f32>(b));
    offs.logit = out_plan.reserve::<f32>(t);
    offs.value = out_plan.reserve::<f32>(t);
    (offs, in_plan.total_bytes(), out_plan.total_bytes())
}

#[cfg_attr(not(test), allow(dead_code))]
fn t2_slab_layout(
    b: usize,
    t: usize,
    n_scalars: usize,
    arb_roster: bool,
    arb_folded: bool,
    has_energy: bool,
) -> (GraphSlabOffs, usize, usize) {
    t2_slab_layout_ext(b, t, n_scalars, arb_roster, arb_folded, false, has_energy)
}

fn t2e_slab_layout(b: usize, n_scalars: usize) -> (GraphSlabOffs, usize, usize) {
    let mut in_plan = SlabPlan::default();
    let mut out_plan = SlabPlan::default();
    let mut offs = GraphSlabOffs::default();
    offs.hidx = in_plan.reserve::<i32>(b);
    offs.nfinal = in_plan.reserve::<u8>(b * CELLS);
    offs.nflags = in_plan.reserve::<u8>(b * CELLS);
    offs.nreinf = in_plan.reserve::<u8>(b * MAX_ROSTER_SLOTS * 2);
    offs.nscal = in_plan.reserve::<f16>(b * n_scalars);
    if is_spells_model(n_scalars) {
        offs.nspell = in_plan.reserve::<u8>(b * RSPELL_LEN);
        offs.ndur = in_plan.reserve::<u8>(b * RDUR_LEN);
    }
    offs.v2 = out_plan.reserve::<f32>(b);
    offs.energy = Some(out_plan.reserve::<f32>(b));
    (offs, in_plan.total_bytes(), out_plan.total_bytes())
}

/// Create a non-owning CUDA [`DynValue`] viewing `slab.dev_ptr + off` via
/// `CreateTensorWithDataAsOrtValue` + [`DynValue::from_ptr`].
///
/// NOTE: Do NOT use `TensorRefMut::from_raw`: in `ort 2.0.0-rc.13`, it calls
/// `MemoryInfo::to_owned()` which hardcodes `AllocationDevice::CPU`, causing
/// `IoBinding::bind_input` to silently copy the initial zeroed slab once and
/// bind CUDA graphs to stale zeros.
///
/// # Safety
/// - The backing `Tensor<u8>` for `slab` must outlive the returned `DynValue`
///   (guaranteed by `Graph` field drop order: `bind` drops before `_keep`).
/// - `[off .. off + shape.iter().product() * size_of::<T>())` must lie within
///   `slab.bytes` and be aligned for `T`.
unsafe fn slab_view_value<T: PrimitiveTensorElementType>(
    kind: &str,
    name: &str,
    slab: SlabDesc,
    off: usize,
    shape: &[usize],
) -> Result<(usize, DynValue)> {
    let e = |e: OrtError| anyhow!("{e}");
    let elems: usize = shape.iter().copied().product();
    let byte_len = elems * size_of::<T>();
    ensure!(
        off + byte_len <= slab.bytes,
        "slab {kind} {name} [{off}..{}) exceeds slab ({})",
        off + byte_len,
        slab.bytes
    );
    let dev_ptr = slab.dev_ptr + off;
    debug_assert_eq!(dev_ptr % align_of::<T>(), 0);
    let cuda_mem = MemoryInfo::new(
        AllocationDevice::CUDA,
        0,
        AllocatorType::Device,
        MemoryType::Default,
    )
    .map_err(e)?;
    let dims: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
    let mut val_ptr: *mut OrtValue = null_mut();
    let api = ort_api();
    let status = (api.CreateTensorWithDataAsOrtValue)(
        cuda_mem.ptr(),
        dev_ptr as *mut c_void,
        byte_len,
        dims.as_ptr(),
        dims.len(),
        T::into_tensor_element_type().into(),
        &mut val_ptr,
    );
    OrtError::result_from_status(status).map_err(e)?;
    let nn = NonNull::new(val_ptr)
        .ok_or_else(|| anyhow!("CreateTensorWithDataAsOrtValue returned null for {name}"))?;
    let val = DynValue::from_ptr(nn, None);
    let dev = val.memory_info().allocation_device();
    ensure!(
        dev == AllocationDevice::CUDA,
        "slab {kind} {name} bound on {:?} instead of CUDA",
        dev
    );
    Ok((dev_ptr, val))
}

/// Bind a sub-tensor at `slab.dev_ptr + off` as a CUDA input on `bind`.
///
/// # Safety
/// - The backing `Tensor<u8>` for `slab` must outlive `bind` (guaranteed by
///   `Graph` field drop order: `bind` drops before `_keep`).
/// - `[off .. off + shape.iter().product() * size_of::<T>())` must lie within
///   `slab.bytes` and be aligned for `T`.
unsafe fn bind_slab_input<T: PrimitiveTensorElementType>(
    bind: &mut IoBinding,
    name: &str,
    slab: SlabDesc,
    off: usize,
    shape: &[usize],
) -> Result<usize> {
    let e = |e: OrtError| anyhow!("{e}");
    let (dev_ptr, val) = slab_view_value::<T>("input", name, slab, off, shape)?;
    bind.bind_input(name, &val).map_err(e)?;
    Ok(dev_ptr)
}

/// Bind a sub-tensor at `slab.dev_ptr + off` as a CUDA output on `bind`.
///
/// Wraps a non-owning CUDA `OrtValue` created via
/// `CreateTensorWithDataAsOrtValue` in [`DynValue::from_ptr`] so `bind` owns
/// and releases only the `OrtValue` header while `Graph._keep` owns the backing
/// CUDA slab allocation.
///
/// # Safety
/// - The backing `Tensor<u8>` for `slab` must outlive `bind` (guaranteed by
///   `Graph` field drop order: `bind` drops before `_keep`).
/// - `[off .. off + shape.iter().product() * size_of::<T>())` must lie within
///   `slab.bytes` and be aligned for `T`.
unsafe fn bind_slab_output<T: PrimitiveTensorElementType>(
    bind: &mut IoBinding,
    name: &str,
    slab: SlabDesc,
    off: usize,
    shape: &[usize],
) -> Result<usize> {
    let e = |e: OrtError| anyhow!("{e}");
    let (dev_ptr, val) = slab_view_value::<T>("output", name, slab, off, shape)?;
    bind.bind_output(name, val).map_err(e)?;
    Ok(dev_ptr)
}

/// Copy `src` into `base + byte_off` and zero-fill the tail `[src.len()..cap_elems)`.
///
/// # Safety
/// `base` must point to at least `byte_off + cap_elems * size_of::<T>()`
/// writable bytes disjoint from `src`, and `base + byte_off` must be aligned
/// for `T`.
unsafe fn pack_slab_zero_tail<T: Copy>(
    base: *mut u8,
    byte_off: usize,
    src: &[T],
    cap_elems: usize,
) {
    debug_assert!(
        src.len() <= cap_elems,
        "slab pack overflow: {} > {cap_elems}",
        src.len()
    );
    let dst = base.add(byte_off);
    debug_assert_eq!((dst as usize) % align_of::<T>(), 0);
    let copy_bytes = size_of_val(src);
    if copy_bytes > 0 {
        copy_nonoverlapping(src.as_ptr() as *const u8, dst, copy_bytes);
    }
    let tail_bytes = (cap_elems - src.len()) * size_of::<T>();
    if tail_bytes > 0 {
        write_bytes(dst.add(copy_bytes), 0, tail_bytes);
    }
}

/// Copy `src` (`i32`) into `base + byte_off` and fill the tail
/// `[src.len()..cap_elems)` with `pad`.
///
/// # Safety
/// `base` must point to at least `byte_off + cap_elems * size_of::<i32>()`
/// writable bytes disjoint from `src`, and `base + byte_off` must be aligned
/// for `i32`.
unsafe fn pack_slab_i32_tail(
    base: *mut u8,
    byte_off: usize,
    src: &[i32],
    cap_elems: usize,
    pad: i32,
) {
    debug_assert!(
        src.len() <= cap_elems,
        "slab pack overflow: {} > {cap_elems}",
        src.len()
    );
    let dst = base.add(byte_off) as *mut i32;
    debug_assert_eq!((dst as usize) % align_of::<i32>(), 0);
    if !src.is_empty() {
        copy_nonoverlapping(src.as_ptr(), dst, src.len());
    }
    let tail = cap_elems - src.len();
    if tail > 0 {
        from_raw_parts_mut(dst.add(src.len()), tail).fill(pad);
    }
}

/// Widen `src` (`u8`) to `i32` directly into `base + byte_off` and zero-fill `[src.len()..cap_elems)`.
///
/// # Safety
/// `base` must point to at least `byte_off + cap_elems * size_of::<i32>()` writable
/// bytes disjoint from `src`, and `base + byte_off` must be aligned for `i32`.
unsafe fn pack_slab_u8_to_i32_tail(
    base: *mut u8,
    byte_off: usize,
    src: &[u8],
    cap_elems: usize,
) {
    debug_assert!(
        src.len() <= cap_elems,
        "slab pack overflow: {} > {cap_elems}",
        src.len()
    );
    let dst = base.add(byte_off) as *mut i32;
    debug_assert_eq!((dst as usize) % align_of::<i32>(), 0);
    if !src.is_empty() {
        let out = from_raw_parts_mut(dst, src.len());
        for (d, &s) in out.iter_mut().zip(src.iter()) {
            *d = i32::from(s);
        }
    }
    let tail = cap_elems - src.len();
    if tail > 0 {
        write_bytes(dst.add(src.len()) as *mut u8, 0, tail * size_of::<i32>());
    }
}

/// Widen `src` (`u8`) to `f32` directly into `base + byte_off` and zero-fill `[src.len()..cap_elems)`.
///
/// # Safety
/// `base` must point to at least `byte_off + cap_elems * size_of::<f32>()` writable
/// bytes disjoint from `src`, and `base + byte_off` must be aligned for `f32`.
unsafe fn pack_slab_u8_to_f32_tail(
    base: *mut u8,
    byte_off: usize,
    src: &[u8],
    cap_elems: usize,
) {
    debug_assert!(
        src.len() <= cap_elems,
        "slab pack overflow: {} > {cap_elems}",
        src.len()
    );
    let dst = base.add(byte_off) as *mut f32;
    debug_assert_eq!((dst as usize) % align_of::<f32>(), 0);
    if !src.is_empty() {
        let out = from_raw_parts_mut(dst, src.len());
        for (d, &s) in out.iter_mut().zip(src.iter()) {
            *d = f32::from(s);
        }
    }
    let tail = cap_elems - src.len();
    if tail > 0 {
        write_bytes(dst.add(src.len()) as *mut u8, 0, tail * size_of::<f32>());
    }
}

/// Pack `t0s[..].rtbl_flat` directly into `base + byte_off` and zero-fill trailing rows up to `cap_rows`.
///
/// # Safety
/// `base` must point to at least `byte_off + cap_rows * MAX_ROSTER_SLOTS * d_unit * size_of::<f32>()`
/// writable bytes aligned for `f32`.
unsafe fn pack_slab_t1_rtbl_tail(
    base: *mut u8,
    byte_off: usize,
    t0s: &[Arc<T0Out>],
    cap_rows: usize,
    d_unit: usize,
) {
    let stride = MAX_ROSTER_SLOTS * d_unit;
    debug_assert!(t0s.len() <= cap_rows);
    let dst = base.add(byte_off) as *mut f32;
    debug_assert_eq!((dst as usize) % align_of::<f32>(), 0);
    for (i, t0) in t0s.iter().enumerate() {
        debug_assert_eq!(t0.rtbl_flat.len(), stride);
        copy_nonoverlapping(t0.rtbl_flat.as_ptr(), dst.add(i * stride), stride);
    }
    let tail = (cap_rows - t0s.len()) * stride;
    if tail > 0 {
        write_bytes(
            dst.add(t0s.len() * stride) as *mut u8,
            0,
            tail * size_of::<f32>(),
        );
    }
}

/// Pack `t0s[..].ctx` directly into `base + byte_off` and zero-fill trailing rows up to `cap_rows`.
///
/// # Safety
/// `base` must point to at least `byte_off + cap_rows * T0_CTX_DIM * size_of::<f32>()`
/// writable bytes aligned for `f32`.
unsafe fn pack_slab_t1_ctx_tail(
    base: *mut u8,
    byte_off: usize,
    t0s: &[Arc<T0Out>],
    cap_rows: usize,
) {
    debug_assert!(t0s.len() <= cap_rows);
    let dst = base.add(byte_off) as *mut f32;
    debug_assert_eq!((dst as usize) % align_of::<f32>(), 0);
    for (i, t0) in t0s.iter().enumerate() {
        copy_nonoverlapping(t0.ctx.as_ptr(), dst.add(i * T0_CTX_DIM), T0_CTX_DIM);
    }
    let tail = (cap_rows - t0s.len()) * T0_CTX_DIM;
    if tail > 0 {
        write_bytes(
            dst.add(t0s.len() * T0_CTX_DIM) as *mut u8,
            0,
            tail * size_of::<f32>(),
        );
    }
}

/// Pack `t0s[..].rnecro_flat` directly into `base + byte_off` and zero-fill trailing rows up to `cap_rows`.
///
/// # Safety
/// `base` must point to at least `byte_off + cap_rows * 2 * d_unit * size_of::<f32>()`
/// writable bytes aligned for `f32`.
unsafe fn pack_slab_t1_rnecro_tail(
    base: *mut u8,
    byte_off: usize,
    t0s: &[Arc<T0Out>],
    cap_rows: usize,
    d_unit: usize,
) {
    let stride = 2 * d_unit;
    debug_assert!(t0s.len() <= cap_rows);
    let dst = base.add(byte_off) as *mut f32;
    debug_assert_eq!((dst as usize) % align_of::<f32>(), 0);
    for (i, t0) in t0s.iter().enumerate() {
        debug_assert_eq!(t0.rnecro_flat.len(), stride);
        copy_nonoverlapping(t0.rnecro_flat.as_ptr(), dst.add(i * stride), stride);
    }
    let tail = (cap_rows - t0s.len()) * stride;
    if tail > 0 {
        write_bytes(
            dst.add(t0s.len() * stride) as *mut u8,
            0,
            tail * size_of::<f32>(),
        );
    }
}

/// Narrow `src` (`f32`) to `f16` directly into `base + byte_off` and zero-fill `[src.len()..cap_elems)`.
///
/// # Safety
/// `base` must point to at least `byte_off + cap_elems * size_of::<f16>()` writable bytes
/// disjoint from `src`, and `base + byte_off` must be aligned for `f16`.
unsafe fn pack_slab_f32_to_f16_tail(
    base: *mut u8,
    byte_off: usize,
    src: &[f32],
    cap_elems: usize,
) {
    debug_assert!(
        src.len() <= cap_elems,
        "slab f16 pack overflow: {} > {cap_elems}",
        src.len()
    );
    let dst = base.add(byte_off) as *mut f16;
    debug_assert_eq!((dst as usize) % align_of::<f16>(), 0);
    if !src.is_empty() {
        let out = from_raw_parts_mut(dst, src.len());
        for (d, &s) in out.iter_mut().zip(src.iter()) {
            *d = f16::from_f32(s);
        }
    }
    let tail = cap_elems - src.len();
    if tail > 0 {
        write_bytes(dst.add(src.len()) as *mut u8, 0, tail * size_of::<f16>());
    }
}

/// Pack Wave-1 compact `k_pack: i32` (`(local_r << 14) | (slot << 7) | cell`) directly into
/// `base + k_pack_off`. Skips zero-filling `[n_kids..cap_t)` because the device slab only ever
/// holds valid in-bounds `k_pack` entries from init/prior calls and callers DMA only up to `n_kids`.
/// Returns `n_kids` written.
///
/// # Safety
/// `base` must point to a writable slab laid out by `t2_slab_layout_ext(..., arb_compact=true, ...)`
/// with capacity for at least `cap_t` `i32`s at `k_pack_off`.
unsafe fn pack_compact_kids_to_slab(
    base: *mut u8,
    k_pack_off: usize,
    cap_t: usize,
    src: FoldedKidsSrc<'_>,
) -> usize {
    let p_kp = base.add(k_pack_off) as *mut i32;
    debug_assert_eq!((p_kp as usize) % align_of::<i32>(), 0);
    let mut out_i = 0usize;
    match src {
        FoldedKidsSrc::Rows {
            kids_len,
            packed,
            flat,
            k0,
            slots,
        } => {
            let mut src_off = k0;
            if !packed.is_empty() {
                for (local_r, &len_u32) in kids_len.iter().enumerate() {
                    let len = len_u32 as usize;
                    let row_base = (local_r as i32) << 14;
                    for &pk in &packed[src_off..src_off + len] {
                        *p_kp.add(out_i) = row_base | pk.cell_slot_14();
                        out_i += 1;
                    }
                    src_off += len;
                }
            } else {
                for (local_r, &len_u32) in kids_len.iter().enumerate() {
                    let len = len_u32 as usize;
                    let row_base = (local_r as i32) << 14;
                    for &cs_i32 in &flat[src_off..src_off + len] {
                        *p_kp.add(out_i) =
                            row_base | PackedKid::from_flat(cs_i32, slots).cell_slot_14();
                        out_i += 1;
                    }
                    src_off += len;
                }
            }
        }
        FoldedKidsSrc::SingleRow {
            packed,
            flat,
            slots,
        } => {
            if !packed.is_empty() {
                for &pk in packed {
                    *p_kp.add(out_i) = pk.cell_slot_14();
                    out_i += 1;
                }
            } else {
                for &cs_i32 in flat {
                    *p_kp.add(out_i) = PackedKid::from_flat(cs_i32, slots).cell_slot_14();
                    out_i += 1;
                }
            }
        }
    }
    debug_assert!(out_i <= cap_t, "compact slab pack overflow: {out_i} > {cap_t}");
    out_i
}

/// Unpack `V3b` UltraSparse kids directly into the 6 256B-aligned `pin_in` slab buffers
/// (`k_slot`, `k_src`, `k_dst`, `k_mv_scale`, `k_sp_idx`, `k_sp_mask`) and zero-fill `[n..cap_t)`,
/// eliminating the 393 KB intermediate `scratch.k_*` round-trip.
///
/// # Safety
/// `base` must point to a writable slab laid out by `t2_slab_layout(..., arb_folded=true, ...)`
/// with capacity for at least `cap_t` kids in each of the 6 buffers.
unsafe fn pack_folded_kids_to_slab(
    base: *mut u8,
    offs: &GraphSlabOffs,
    cap_t: usize,
    src: FoldedKidsSrc<'_>,
) {
    let p_slot = base.add(offs.k_slot) as *mut i32;
    let p_src = base.add(offs.k_src) as *mut i32;
    let p_dst = base.add(offs.k_dst) as *mut i32;
    let p_mv = base.add(offs.k_mv_scale) as *mut f32;
    let p_spi = base.add(offs.k_sp_idx) as *mut i32;
    let p_spm = base.add(offs.k_sp_mask) as *mut f32;
    debug_assert_eq!((p_slot as usize) % align_of::<i32>(), 0);
    debug_assert_eq!((p_src as usize) % align_of::<i32>(), 0);
    debug_assert_eq!((p_dst as usize) % align_of::<i32>(), 0);
    debug_assert_eq!((p_mv as usize) % align_of::<f32>(), 0);
    debug_assert_eq!((p_spi as usize) % align_of::<i32>(), 0);
    debug_assert_eq!((p_spm as usize) % align_of::<f32>(), 0);

    let mut out_i = 0usize;
    match src {
        FoldedKidsSrc::Rows {
            kids_len,
            packed,
            flat,
            k0,
            slots,
        } => {
            let mut src_off = k0;
            if !packed.is_empty() {
                for (local_r, &len_u32) in kids_len.iter().enumerate() {
                    let len = len_u32 as usize;
                    for &pk in &packed[src_off..src_off + len] {
                        let (ks, ksrc, kdst, kmv, kspi, kspm) = pk.unpack(local_r);
                        *p_slot.add(out_i) = ks;
                        *p_src.add(out_i) = ksrc;
                        *p_dst.add(out_i) = kdst;
                        *p_mv.add(out_i) = kmv;
                        *p_spi.add(out_i) = kspi;
                        *p_spm.add(out_i) = kspm;
                        out_i += 1;
                    }
                    src_off += len;
                }
            } else {
                for (local_r, &len_u32) in kids_len.iter().enumerate() {
                    let len = len_u32 as usize;
                    for &cs_i32 in &flat[src_off..src_off + len] {
                        let (ks, ksrc, kdst, kmv, kspi, kspm) =
                            PackedKid::from_flat(cs_i32, slots).unpack(local_r);
                        *p_slot.add(out_i) = ks;
                        *p_src.add(out_i) = ksrc;
                        *p_dst.add(out_i) = kdst;
                        *p_mv.add(out_i) = kmv;
                        *p_spi.add(out_i) = kspi;
                        *p_spm.add(out_i) = kspm;
                        out_i += 1;
                    }
                    src_off += len;
                }
            }
        }
        FoldedKidsSrc::SingleRow {
            packed,
            flat,
            slots,
        } => {
            if !packed.is_empty() {
                for &pk in packed {
                    let (ks, ksrc, kdst, kmv, kspi, kspm) = pk.unpack(0);
                    *p_slot.add(out_i) = ks;
                    *p_src.add(out_i) = ksrc;
                    *p_dst.add(out_i) = kdst;
                    *p_mv.add(out_i) = kmv;
                    *p_spi.add(out_i) = kspi;
                    *p_spm.add(out_i) = kspm;
                    out_i += 1;
                }
            } else {
                for &cs_i32 in flat {
                    let (ks, ksrc, kdst, kmv, kspi, kspm) =
                        PackedKid::from_flat(cs_i32, slots).unpack(0);
                    *p_slot.add(out_i) = ks;
                    *p_src.add(out_i) = ksrc;
                    *p_dst.add(out_i) = kdst;
                    *p_mv.add(out_i) = kmv;
                    *p_spi.add(out_i) = kspi;
                    *p_spm.add(out_i) = kspm;
                    out_i += 1;
                }
            }
        }
    }
    debug_assert!(out_i <= cap_t, "folded slab pack overflow: {out_i} > {cap_t}");
    let tail = cap_t - out_i;
    if tail > 0 {
        write_bytes(p_slot.add(out_i) as *mut u8, 0, tail * size_of::<i32>());
        write_bytes(p_src.add(out_i) as *mut u8, 0, tail * size_of::<i32>());
        write_bytes(p_dst.add(out_i) as *mut u8, 0, tail * size_of::<i32>());
        write_bytes(p_mv.add(out_i) as *mut u8, 0, tail * size_of::<f32>());
        write_bytes(p_spi.add(out_i) as *mut u8, 0, tail * size_of::<i32>());
        write_bytes(p_spm.add(out_i) as *mut u8, 0, tail * size_of::<f32>());
    }
}

/// Fixed device addresses of a captured graph's bound tensors (avoids per-call
/// string hash lookups).
#[derive(Default)]
struct GraphDev {
    ridx: usize,
    rscal: usize,
    rboard: usize,
    rterr: usize,
    rreinf: usize,
    rtbl: usize,
    rt0_ctx: usize,
    rnecro: usize,
    rspell: usize,
    rdur: usize,
    v1: usize,
    h: usize,
    hs: usize,
    hidx: usize,
    uboard: usize,
    uterr: usize,
    utbl: usize,
    ut0_ctx: usize,
    ut0_slot: usize,
    unecro: usize,
    ufinal48: usize,
    ureinf48: usize,
    utbl16: usize,
    uslot_fc: usize,
    ustat_b: usize,
    ut0_pack: usize,
    nidx: usize,
    nfinal: usize,
    nflags: usize,
    nreinf: usize,
    nscal: usize,
    nspell: usize,
    ndur: usize,
    kid: usize,
    k_slot: usize,
    k_src: usize,
    k_dst: usize,
    k_mv_scale: usize,
    k_sp_idx: usize,
    k_sp_mask: usize,
    k_pack: usize,
    logit: usize,
    value: usize,
    kid_lv: Option<usize>,
    v2: usize,
    energy: Option<usize>,
}

/// One captured CUDA graph: a session (TensorRT keeps one graph per
/// session) replaying a fixed shape, its inputs and outputs bound at fixed
/// device addresses (`dev`) inside single input/output slabs (`in_slab`,
/// `out_slab`).
struct Graph {
    /// Tier 1: rows. Tier 2: rows, kids (flattened), distinct trunks.
    rows: usize,
    kids: usize,
    trunks: usize,
    sess: Session,
    /// Bound input/output `OrtValue` views referencing `_keep`'s backing slabs.
    /// MUST be declared BEFORE `_keep` so `IoBinding` releases all views before
    /// `_keep` frees the backing CUDA allocations.
    bind: IoBinding,
    dev: GraphDev,
    in_slab: SlabDesc,
    out_slab: SlabDesc,
    offs: GraphSlabOffs,
    /// Backing CUDA tensors (input/output slabs and any per-bucket `hs` buffers).
    _keep: Vec<DynValue>,
}

impl Graph {
    fn run(&mut self, sync_outputs: bool) -> Result<()> {
        let e = |e: OrtError| anyhow!("{e}");
        drop(self.sess.run_binding(&self.bind).map_err(e)?);
        if sync_outputs {
            self.bind.synchronize_outputs().map_err(e)?;
        }
        Ok(())
    }
}

/// `LATTICE_ONE_STREAM=1` (2026-11-04): the graph sessions run on the runner's copy stream, so a call's input
/// copies, graph replay, and output copies are ordered on one stream with a single host sync at the end.
fn one_stream() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env::var("LATTICE_ONE_STREAM").is_ok_and(|v| v == "1"))
}

/// `LATTICE_T2_DIRECT=0`: disable direct-to-pinned trunk gathering in
/// [`Graphs::tier2_direct`], falling back to `materialize_t2_h` + `Graphs::tier2`
/// (default ON; lets a fixed-seed GPU run diff direct vs materialized outputs).
fn t2_direct_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env::var("LATTICE_T2_DIRECT").map_or(true, |v| v != "0"))
}

/// `LATTICE_HS_CACHE=0`: disable the shared per-runner GPU `hs` trunk cache
/// (default ON: binds one `[U, C, N, N]` device tensor across all tier-2 graph
/// buckets and uploads only cache misses).
fn hs_cache_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env::var("LATTICE_HS_CACHE").map_or(true, |v| v != "0"))
}

/// `LATTICE_HS_SLOTS`: resident trunk slot capacity of the shared GPU `hs`
/// cache (default `DEFAULT_HS_SLOTS` = 4096; always clamped to `>= n_runners * max(g2.rows) + 1`).
fn hs_cache_slots() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        env::var("LATTICE_HS_SLOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_HS_SLOTS)
    })
}

/// `LATTICE_HS_D2D=0`: disable GPU-direct `cudaMemcpyAsync` D2D pre-insertion of fresh
/// Tier-1 `yh_base` (`h`) trunks into [`HsCache`] (default ON when `hs_cache_on()`).
fn hs_d2d_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_var("LATTICE_HS_D2D").map_or(true, |v| v != "0"))
}

/// GPU `hs` trunk cache counters across all runners: `[row_lookups, row_hits, unique_uploads]`.
pub static HS_CACHE_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// GPU-direct D2D `yh_base -> HsCache` counters across all runners: `[d2d_staged, d2d_hits]`.
pub static HS_D2D_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Formatted GPU `hs` cache hit summary for `runner_report` (empty if unused).
pub fn hs_cache_report() -> String {
    let lookups = HS_CACHE_STATS[0].load(Relaxed);
    if lookups == 0 {
        return String::new();
    }
    let hits = HS_CACHE_STATS[1].load(Relaxed);
    let uploads = HS_CACHE_STATS[2].load(Relaxed);
    let d2d_staged = HS_D2D_STATS[0].load(Relaxed);
    let d2d_hits = HS_D2D_STATS[1].load(Relaxed);
    if d2d_staged > 0 {
        format!(
            "; hs cache {:.1}% hits ({uploads} uploads/{lookups} rows, d2d {d2d_hits}/{d2d_staged})",
            100.0 * hits as f64 / lookups as f64
        )
    } else {
        format!(
            "; hs cache {:.1}% hits ({uploads} uploads/{lookups} rows)",
            100.0 * hits as f64 / lookups as f64
        )
    }
}

/// Shared GPU-resident trunk image slot cache backing one shared `hs` device
/// tensor (`[cap, C, N, N]`) bound by every tier-2 CUDA-graph bucket across
/// all runners of an [`OrtLatticeEval`].
///
/// Concurrency & memory-safety invariants:
/// - Holding an `Option<Trunk>` (`Arc<[f16]>`) per resident slot guarantees the
///   underlying `f16` slice stays immutable and its pointer cannot be reused
///   (ABA-proof) while resident.
/// - Every active replay increments `in_use[slot]` before launching and only
///   decrements it after `cudaStreamSynchronize`, so no runner can evict a slot
///   another runner's async CUDA graph is still reading.
/// - Newly uploaded miss slots are published into `map` only *after* the
///   uploading runner's `cudaStreamSynchronize` completes, so every hit in `map`
///   is globally visible on all CUDA streams without cross-stream events.
/// - GPU-direct D2D slots staged from Tier 1 in `arb` mode live in `hs_only_map`
///   (synced on GPU, awaiting `ut0_pack`/turn-meta H2D on first Tier-2 use) and
///   are atomically removed from `hs_only_map` on claim so at most one runner
///   uploads their turn-meta before promoting them to `map`.
struct HsCache {
    cap: usize,
    slots: Vec<Option<(Trunk, HsKey)>>,
    map: HashMap<HsKey, u32, FastFixedState>,
    hs_only_map: HashMap<HsKey, u32, FastFixedState>,
    in_use: Vec<u16>,
    pinned_slots: usize,
    d2d_reserve: usize,
    ref_bit: Vec<bool>,
    hand: usize,
}

/// Per-runner scratch state for one [`HsCache::acquire`] / [`HsCache::release`]
/// cycle (owned exclusively by one runner thread; zero allocations in steady state).
struct HsBatch {
    pinned: Vec<u32>,
    publish: Vec<(u32, HsKey)>,
    /// Sorted `(slot, pos)` misses needing `yh_base`/`hs` H2D upload.
    uploads: Vec<(u32, u32)>,
    /// Sorted `(slot, pos)` slots needing `arb` turn-meta (`ut0_pack`/folded/legacy) H2D upload
    /// (union of cold misses in `uploads` and GPU-direct D2D hits from `hs_only_map`).
    arb_uploads: Vec<(u32, u32)>,
    /// Number of distinct trunks in this acquire that hit `hs_only_map` (skipping `yh_base` H2D).
    d2d_hits: usize,
    /// Temporary victim slot list pinned during a Tier-1 GPU-direct D2D transfer.
    d2d_slots: Vec<u32>,
    miss_map: HashMap<HsKey, u32, FastFixedState>,
}

impl Default for HsBatch {
    fn default() -> Self {
        HsBatch {
            pinned: Vec::with_capacity(256),
            publish: Vec::with_capacity(64),
            uploads: Vec::with_capacity(64),
            arb_uploads: Vec::with_capacity(64),
            d2d_hits: 0,
            d2d_slots: Vec::with_capacity(64),
            miss_map: HashMap::with_hasher(FastFixedState::with_seed(0x6873_6d69_7373_3131)),
        }
    }
}

/// Additional `arb24` turn-start tensors resident in [`SharedHsBuf`] (`[cap, ...]`),
/// uploaded ONLY on `HsCache` misses (`< 5%` of rows -> near-zero H2D!).
enum SharedHsArb {
    Legacy {
        uboard_ptr: usize,
        uterr_ptr: usize,
        utbl_ptr: usize,
        ut0_ctx_ptr: usize,
        ut0_slot_ptr: usize,
        unecro_ptr: Option<usize>,
        uboard: Tensor<i32>,
        uterr: Tensor<i32>,
        utbl: Tensor<f32>,
        ut0_ctx: Tensor<f32>,
        ut0_slot: Tensor<f32>,
        unecro: Option<Tensor<f32>>,
    },
    Folded {
        ufinal48_ptr: usize,
        ureinf48_ptr: usize,
        utbl16_ptr: usize,
        uslot_fc_ptr: usize,
        ustat_b_ptr: usize,
        ufinal48: Tensor<f16>,
        ureinf48: Tensor<f16>,
        utbl16: Tensor<f16>,
        uslot_fc: Tensor<f16>,
        ustat_b: Tensor<f16>,
    },
    FoldedCompact {
        ut0_pack_ptr: usize,
        ut0_pack: Tensor<f16>,
    },
}

/// Shared CUDA `hs` device tensor (`[cap, c, MAPN, MAPN]`) bound as input by
/// every runner's tier-2 CUDA-graph buckets (plus optional `arb24` turn tensors).
struct SharedHsBuf {
    dev_ptr: usize,
    cap: usize,
    tensor: Tensor<f16>,
    arb: Option<SharedHsArb>,
    _alloc: Allocator,
}

// SAFETY: `tensor` is a fixed CUDA device buffer whose slots are synchronized
// by `HsCache`'s `in_use` refcounts and post-`sync()` publication before any
// other runner stream reads them.
unsafe impl Send for SharedHsBuf {}
unsafe impl Sync for SharedHsBuf {}

impl HsCache {
    #[cfg_attr(not(test), allow(dead_code))]
    fn new(cap: usize) -> Self {
        Self::with_d2d_reserve(cap, 0)
    }

    fn with_d2d_reserve(cap: usize, d2d_reserve: usize) -> Self {
        HsCache {
            cap,
            slots: vec![None; cap],
            map: HashMap::with_capacity_and_hasher(
                cap,
                FastFixedState::with_seed(0x6873_6361_6368_6531),
            ),
            hs_only_map: HashMap::with_capacity_and_hasher(
                cap / 4,
                FastFixedState::with_seed(0x6873_6432_646d_6170),
            ),
            in_use: vec![0u16; cap],
            pinned_slots: 0,
            d2d_reserve,
            ref_bit: vec![false; cap],
            hand: 0,
        }
    }

    fn clear(&mut self) {
        self.map.clear();
        self.hs_only_map.clear();
        for s in &mut self.slots {
            *s = None;
        }
        self.in_use.fill(0);
        self.pinned_slots = 0;
        self.ref_bit.fill(false);
        self.hand = 0;
    }

    /// Try to pick an unpinned (`in_use == 0`) victim slot via CLOCK without panicking.
    fn try_pick_victim(&mut self) -> Option<usize> {
        let mut steps = 0usize;
        let max_steps = 2 * self.cap;
        while steps < max_steps {
            steps += 1;
            let s = self.hand;
            self.hand = if s + 1 == self.cap { 0 } else { s + 1 };
            if self.in_use[s] > 0 {
                continue;
            }
            if self.slots[s].is_none() {
                return Some(s);
            }
            if self.ref_bit[s] {
                self.ref_bit[s] = false;
            } else {
                return Some(s);
            }
        }
        None
    }

    /// Pick an unpinned (`in_use == 0`) victim slot via CLOCK. Guaranteed to
    /// terminate in at most `2 * cap` steps when `cap > sum(active distinct slots)`.
    fn pick_victim(&mut self) -> usize {
        self.try_pick_victim().unwrap_or_else(|| {
            panic!(
                "HsCache capacity ({}) exhausted by concurrent pinned replays",
                self.cap
            )
        })
    }

    #[inline]
    fn evict_slot_key(&mut self, slot: usize, old_key: HsKey) {
        let s_u32 = slot as u32;
        if self.map.get(&old_key) == Some(&s_u32) {
            self.map.remove(&old_key);
        }
        if self.hs_only_map.get(&old_key) == Some(&s_u32) {
            self.hs_only_map.remove(&old_key);
        }
    }

    /// Reserve up to `count` unpinned victim slots for Tier-1 GPU-direct D2D `yh_base`
    /// insertion while always keeping at least `d2d_reserve` unpinned slots free for
    /// concurrent sibling runners (`LATTICE_SESSIONS >= 2`).
    fn acquire_d2d(&mut self, count: usize, out_slots: &mut Vec<u32>) {
        out_slots.clear();
        for _ in 0..count {
            if self.cap.saturating_sub(self.pinned_slots) <= self.d2d_reserve {
                break;
            }
            let Some(victim) = self.try_pick_victim() else {
                break;
            };
            if let Some((_, old_key)) = self.slots[victim].take() {
                self.evict_slot_key(victim, old_key);
            }
            debug_assert_eq!(self.in_use[victim], 0);
            self.in_use[victim] = 1;
            self.pinned_slots += 1;
            self.ref_bit[victim] = false;
            out_slots.push(victim as u32);
        }
    }

    /// Release slots pinned by [`Self::acquire_d2d`]; when `publish_ok` (D2D and
    /// `cudaStreamSynchronize` succeeded), publish them with `ref_bit = false` into
    /// `map` (non-arb, immediately ready) or `hs_only_map` (arb, awaiting `ut0_pack`).
    fn release_d2d(
        &mut self,
        d2d_slots: &[u32],
        trunks: &[Trunk],
        metas: Option<&[T1KeyMeta]>,
        publish_to_full_map: bool,
        publish_ok: bool,
    ) {
        for (i, &slot) in d2d_slots.iter().enumerate() {
            let s = slot as usize;
            if publish_ok {
                let tr = &trunks[i];
                let m = metas.map_or_else(T1KeyMeta::default, |ms| ms[i]);
                let key = HsKey {
                    ptr_or_row: tr.as_ptr() as usize,
                    roster_hash64: m.roster_hash64,
                    avail: m.avail,
                    necros: m.necros,
                };
                self.slots[s] = Some((tr.clone(), key));
                self.ref_bit[s] = false;
                if publish_to_full_map {
                    self.map.insert(key, slot);
                } else {
                    self.hs_only_map.insert(key, slot);
                }
            } else {
                self.slots[s] = None;
                self.ref_bit[s] = false;
            }
            debug_assert_eq!(self.in_use[s], 1);
            self.in_use[s] = 0;
            debug_assert!(self.pinned_slots > 0);
            self.pinned_slots -= 1;
        }
    }

    /// Resolve GPU `hs` slot indices for `trunks[r0..r1]` into `hidx`, pin all
    /// used slots (`in_use += 1`), and record any cache-miss `(slot, pos)` pairs
    /// in `hb.uploads` (and `hb.arb_uploads` for `arb` turn-meta, sorted by slot so
    /// contiguous misses coalesce into one H2D DMA). Misses are held in `hb.publish`
    /// and inserted into `self.map` only in [`Self::release`] after `cudaStreamSynchronize`.
    fn acquire(
        &mut self,
        trunks: &[TrunkSrc],
        arb_meta: Option<&[Arc<ArbTurnMeta>]>,
        t1_h: &[Trunk],
        r0: usize,
        r1: usize,
        hidx: &mut Vec<i32>,
        hb: &mut HsBatch,
    ) -> (usize, usize) {
        let n = r1 - r0;
        debug_assert!(self.cap > 0);
        hidx.clear();
        if hidx.capacity() < n {
            hidx.reserve(n - hidx.len());
        }
        hb.pinned.clear();
        hb.publish.clear();
        hb.uploads.clear();
        hb.arb_uploads.clear();
        hb.d2d_hits = 0;
        hb.miss_map.clear();

        let make_key = |pos: usize, tr: &Trunk| -> HsKey {
            let (roster_hash64, avail, necros) = match arb_meta {
                Some(ms) => (ms[pos].roster_hash64, ms[pos].avail, ms[pos].necros),
                None => (0, [0, 0], [NECRO_BASIC; 2]),
            };
            HsKey {
                ptr_or_row: tr.as_ptr() as usize,
                roster_hash64,
                avail,
                necros,
            }
        };

        // Pass 1: resolve and pin every hit so Pass 2 can never evict a trunk
        // needed by a later row in this same replay (or any concurrent replay).
        let mut hits = 0usize;
        for pos in r0..r1 {
            let tr: &Trunk = match &trunks[pos] {
                TrunkSrc::Given(x) => x,
                TrunkSrc::Row(i) => &t1_h[*i],
            };
            let key = make_key(pos, tr);
            if let Some(&slot) = self.map.get(&key) {
                let s = slot as usize;
                if self.in_use[s] == 0 {
                    self.pinned_slots += 1;
                }
                self.in_use[s] += 1;
                self.ref_bit[s] = true;
                hb.pinned.push(slot);
                hidx.push(slot as i32);
                hits += 1;
            } else {
                hidx.push(-1);
            }
        }

        // Pass 2: claim GPU-direct D2D slots from `hs_only_map` (skipping `yh_base` H2D)
        // or allocate unpinned victim slots for cold misses (deduping via `hb.miss_map`).
        if hits < n {
            for (local_r, pos) in (r0..r1).enumerate() {
                if hidx[local_r] >= 0 {
                    continue;
                }
                let tr: &Trunk = match &trunks[pos] {
                    TrunkSrc::Given(x) => x,
                    TrunkSrc::Row(i) => &t1_h[*i],
                };
                let key = make_key(pos, tr);
                if let Some(&slot) = hb.miss_map.get(&key) {
                    hidx[local_r] = slot as i32;
                    continue;
                }
                if arb_meta.is_some() {
                    if let Some(&slot) = self.hs_only_map.get(&key) {
                        let s = slot as usize;
                        if self.in_use[s] == 0 {
                            debug_assert!(self.slots[s].as_ref().is_some_and(|(_, k)| *k == key));
                            self.hs_only_map.remove(&key);
                            self.in_use[s] = 1;
                            self.pinned_slots += 1;
                            self.ref_bit[s] = true;
                            hb.pinned.push(slot);
                            hb.miss_map.insert(key, slot);
                            hb.publish.push((slot, key));
                            hb.arb_uploads.push((slot, pos as u32));
                            hb.d2d_hits += 1;
                            hidx[local_r] = slot as i32;
                            continue;
                        }
                    }
                }
                let victim = self.pick_victim();
                if let Some((_, old_key)) = self.slots[victim].replace((tr.clone(), key)) {
                    self.evict_slot_key(victim, old_key);
                }
                debug_assert_eq!(self.in_use[victim], 0);
                self.in_use[victim] = 1;
                self.pinned_slots += 1;
                self.ref_bit[victim] = true;
                let slot = victim as u32;
                hb.pinned.push(slot);
                hb.miss_map.insert(key, slot);
                hb.publish.push((slot, key));
                hb.uploads.push((slot, pos as u32));
                if arb_meta.is_some() {
                    hb.arb_uploads.push((slot, pos as u32));
                }
                hidx[local_r] = slot as i32;
            }
            if hb.uploads.len() > 1 {
                hb.uploads.sort_unstable_by_key(|&(slot, _)| slot);
            }
            if hb.arb_uploads.len() > 1 {
                hb.arb_uploads.sort_unstable_by_key(|&(slot, _)| slot);
            }
        }
        (hits, hb.uploads.len())
    }

    /// Release all slots pinned by [`Self::acquire`]; if `publish_ok` (replay
    /// and `cudaStreamSynchronize` succeeded), publish uploaded miss slots into
    /// `self.map` for all runners to reuse.
    fn release(&mut self, hb: &mut HsBatch, publish_ok: bool) {
        if publish_ok {
            for &(slot, key) in &hb.publish {
                self.map.entry(key).or_insert(slot);
                if self.map.get(&key) != Some(&slot) {
                    // Another runner published this same trunk first; free our duplicate slot.
                    self.slots[slot as usize] = None;
                    self.ref_bit[slot as usize] = false;
                }
            }
        } else {
            for &(slot, _) in &hb.publish {
                self.slots[slot as usize] = None;
                self.ref_bit[slot as usize] = false;
            }
        }
        for &slot in &hb.pinned {
            let s = slot as usize;
            debug_assert!(self.in_use[s] > 0);
            self.in_use[s] -= 1;
            if self.in_use[s] == 0 {
                debug_assert!(self.pinned_slots > 0);
                self.pinned_slots -= 1;
            }
        }
        hb.pinned.clear();
        hb.publish.clear();
        hb.uploads.clear();
        hb.arb_uploads.clear();
        hb.d2d_hits = 0;
    }
}

/// CUDA-graph replays for the lattice nets (`LATTICE_CUDA_GRAPH=1`;
/// TensorRT, trunk-gather nets): one graph per row-count bucket and tier.
/// A call goes to the smallest bucket it fits, its real rows copied over
/// the bucket's buffers; the rows past them keep an earlier call's (valid)
/// inputs, and their outputs are not read. Calls no bucket fits use the
/// plain sessions. Replays skip the per-kernel launch cost that dominates
/// small calls (2026-10-14: 16 rows 3.05 -> 1.08 ms, 128 rows 4.42 -> 2.44
/// ms, copies included).
struct Graphs {
    cuda: Cuda,
    g1: Vec<Graph>,
    g1_rows: Vec<usize>,
    g2: Vec<Graph>,
    g2e: Vec<Graph>,
    g2e_rows: Vec<usize>,
    hs_cache: Option<Arc<Mutex<HsCache>>>,
    hs_batch: HsBatch,
    c: usize,
    n_scalars: usize,
    pad: i32,
    arb_folded: bool,
    arb_compact: bool,
    per_side_necro: bool,
    d_unit: usize,
    /// Shared `hs` device tensor bound by all `g2` & `g2e` buckets across runners when
    /// `hs_cache` is enabled (kept alive after `g2`/`g2e` and before `_alloc` in drop order).
    shared_hs: Option<Arc<SharedHsBuf>>,
    _alloc: Allocator,
}

/// Whether static fixed-shape TRT engines (`min = opt = max = b_bucket`) are active.
/// Default ON for `arb_folded` (`V3b`) models, default OFF for legacy / v1 `arb24`,
/// overridable via `LATTICE_STATIC_TRT=0/1`.
fn static_trt_on_with_env(arb_folded: bool, env_val: Option<&str>) -> bool {
    if let Some(raw) = env_val {
        let v = raw.trim();
        if v == "0" || v.eq_ignore_ascii_case("false") {
            return false;
        }
        if v == "1" || v.eq_ignore_ascii_case("true") {
            return true;
        }
    }
    arb_folded
}

fn static_trt_on(arb_folded: bool) -> bool {
    let val = env_var("LATTICE_STATIC_TRT").ok();
    static_trt_on_with_env(arb_folded, val.as_deref())
}

fn parse_bucket_list(raw: &str, dedup_sorted: bool) -> Vec<usize> {
    let mut out: Vec<usize> = raw
        .split(',')
        .filter_map(|x| x.trim().parse::<usize>().ok())
        .filter(|&x| x > 0)
        .collect();
    if dedup_sorted {
        out.sort_unstable();
        out.dedup();
    }
    out
}

fn default_cg_buckets(var: &str, static_trt: bool) -> Vec<usize> {
    if static_trt {
        if var == "LATTICE_CG2" {
            vec![32, 64, 128, 192, 224, 256, 384]
        } else {
            vec![64, 128, 192, 256]
        }
    } else if var == "LATTICE_CG2" {
        vec![16, 32, 64, 96, 128, 256, 512]
    } else {
        vec![16, 32, 64, 128, 256]
    }
}

/// Recommended Pareto 10-bucket decoupled `(B, K)` ladder for static TRT Tier-2 CUDA graphs
/// (adds `(32, 2048)` for small spawn-inherit / match / drain waves plus `b224` and decoupled
/// `8192/12288/16384` kid caps to eliminate oversized bucket padding).
fn default_t2_buckets(static_trt: bool, kpr: usize) -> Vec<(usize, usize)> {
    if static_trt {
        if kpr == DEFAULT_CG_KIDS_ARB {
            vec![
                (32, 2048),
                (64, 4096),
                (128, 8192),
                (192, 8192),
                (224, 8192),
                (224, 12288),
                (256, 12288),
                (256, 16384),
                (384, 16384),
                (384, 24576),
            ]
        } else {
            vec![
                (32, 32 * kpr),
                (64, 64 * kpr),
                (128, 128 * kpr),
                (192, 128 * kpr),
                (224, 128 * kpr),
                (224, 192 * kpr),
                (256, 192 * kpr),
                (256, 256 * kpr),
                (384, 256 * kpr),
                (384, 384 * kpr),
            ]
        }
    } else {
        vec![16, 32, 64, 96, 128, 256, 512]
            .into_iter()
            .map(|b| (b, b * kpr))
            .collect()
    }
}

/// Parse `LATTICE_CG2`: accepts either decoupled `B:K` / `BxK` pairs
/// (e.g. `64:4096,192:8192,224:8192`) or legacy row-only counts (`64,128,192,256,384` -> `(b, b * kpr)`).
fn parse_t2_bucket_list(raw: &str, kpr: usize, dedup_sorted: bool) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = raw
        .split(',')
        .filter_map(|tok| {
            let s = tok.trim();
            if s.is_empty() {
                return None;
            }
            if let Some((a, b)) = s.split_once(':').or_else(|| s.split_once('x')) {
                let r = a.trim().parse::<usize>().ok()?;
                let k = b.trim().parse::<usize>().ok()?;
                (r > 0 && k > 0).then_some((r, k))
            } else {
                let r = s.parse::<usize>().ok()?;
                (r > 0).then_some((r, r * kpr))
            }
        })
        .collect();
    if dedup_sorted {
        out.sort_unstable();
        out.dedup();
    }
    out
}

fn cg2_buckets_for(static_trt: bool, arb_roster: bool) -> Vec<(usize, usize)> {
    let kpr = cg_kids_per_row(arb_roster);
    env_var("LATTICE_CG2")
        .ok()
        .map(|v| parse_t2_bucket_list(&v, kpr, static_trt))
        .unwrap_or_else(|| default_t2_buckets(static_trt, kpr))
}

fn cg2e_buckets_for(static_trt: bool) -> Vec<usize> {
    env_var("LATTICE_CG2E")
        .ok()
        .map(|v| parse_bucket_list(&v, static_trt))
        .unwrap_or_else(|| DEFAULT_CG2E_BUCKETS.to_vec())
}

/// `LATTICE_CG1` / `LATTICE_CG2`: the buckets' row counts (comma-separated;
/// in dynamic mode: tier 1 16..256, tier 2 16..512 with a 96-row bucket;
/// in `LATTICE_STATIC_TRT` mode: compact hot ladders `[32, 64, 128, 256]` and
/// `[64, 128, 192, 256, 384]` avoiding the 8 GiB VRAM cliff with `SESSIONS=2`).
fn cg_buckets_for(var: &str, static_trt: bool) -> Vec<usize> {
    env_var(var)
        .ok()
        .map(|v| parse_bucket_list(&v, static_trt))
        .unwrap_or_else(|| default_cg_buckets(var, static_trt))
}

#[cfg(test)]
fn cg_buckets(var: &str) -> Vec<usize> {
    cg_buckets_for(var, false)
}

fn cg_kids_per_row(arb_roster: bool) -> usize {
    env_var("LATTICE_CG_KIDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if arb_roster {
            DEFAULT_CG_KIDS_ARB
        } else {
            DEFAULT_CG_KIDS
        })
}

fn trt_cache_has_engine(cache_dir: &Path) -> bool {
    read_dir(cache_dir).ok().is_some_and(|rd| {
        rd.flatten()
            .any(|entry| entry.path().extension().is_some_and(|ext| ext == "engine"))
    })
}

pub fn cuda_graph_on() -> bool {
    env::var("LATTICE_CUDA_GRAPH").is_ok_and(|v| v == "1")
}

/// Bounded 16-shard, 2-generation exact-input cache for `arb24` Tier-1 value-only (`v1`)
/// queries, keyed strictly by [`arb_root_fp`] (128-bit hash of every tensor fed to
/// `tier1.onnx`: `roster_hash64`, `avail`, `necros`, `rboard`, `rterr`, `rreinf`, `rscal`,
/// `rspell` including side-to-move `my_hand`, and `rdur`). Never merges worlds with different
/// observable views/hands. Scoped to one immutable `OrtLatticeEval` checkpoint (~6 MiB max).
const T1_VAL_CACHE_SHARDS: usize = 16;
const T1_VAL_CACHE_GEN_CAP: usize = 8192;

struct T1ValShard {
    cur: HashMap<u128, f32, FastFixedState>,
    old: HashMap<u128, f32, FastFixedState>,
}

struct T1ValCache {
    shards: Vec<Mutex<T1ValShard>>,
    gen_cap: usize,
}

impl T1ValCache {
    fn new(gen_cap: usize) -> Arc<Self> {
        let cap = gen_cap.max(1);
        let mut shards = Vec::with_capacity(T1_VAL_CACHE_SHARDS);
        for i in 0..T1_VAL_CACHE_SHARDS {
            let seed = 0x7431_7663_6163_6865u64.wrapping_add(i as u64);
            shards.push(Mutex::new(T1ValShard {
                cur: HashMap::with_hasher(FastFixedState::with_seed(seed)),
                old: HashMap::with_hasher(FastFixedState::with_seed(seed ^ 0x5555_AAAA_3333_CCCC)),
            }));
        }
        Arc::new(T1ValCache {
            shards,
            gen_cap: cap,
        })
    }

    fn from_env() -> Option<Arc<Self>> {
        if env_var("LATTICE_T1_VAL_CACHE").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
        {
            return None;
        }
        Some(Self::new(T1_VAL_CACHE_GEN_CAP))
    }

    #[inline]
    fn shard_idx(fp: u128) -> usize {
        ((fp as usize) ^ ((fp >> 64) as usize)) & (T1_VAL_CACHE_SHARDS - 1)
    }

    #[inline]
    fn get(&self, fp: u128) -> Option<f32> {
        let g = self.shards[Self::shard_idx(fp)]
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        g.cur.get(&fp).or_else(|| g.old.get(&fp)).copied()
    }

    #[inline]
    fn put(&self, fp: u128, v: f32) {
        if !v.is_finite() {
            return;
        }
        let mut g = self.shards[Self::shard_idx(fp)]
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if g.cur.len() >= self.gen_cap {
            g.old.clear();
            let T1ValShard { cur, old } = &mut *g;
            swap(cur, old);
        }
        g.cur.insert(fp, v);
    }
}

/// Tier-2 expansions by what the net reads: the turn start's features (its
/// trunk image), the node's features and the children's output slots. The
/// tier-2 phase searches each turn start more than once, each time in a
/// fresh lattice, so the same nodes come up again; a hit skips the net and
/// returns the same outputs. Two generations per shard, each an arena of
/// floats reused in place (no allocation per entry): lookups read both; when
/// the new one fills, it replaces the old. With priors from the values
/// (`value_prior_tau` > 0) only the values are kept. `LATTICE_T2_CACHE_MB`
/// (lattice-gen `--t2-cache-mb`; 0 or unset: off).
struct T2Cache {
    shards: Vec<Mutex<CacheShard>>,
    /// `u16` arena elements per shard per generation (`f16` kids + exact `f32` value/energy).
    cap: usize,
}

#[derive(Default)]
struct CacheShard {
    new: CacheGen,
    old: CacheGen,
}

/// Entries at `(offset, kids)` in `arena`: exact `f32` `value` (2 `u16`s),
/// exact `f32` `energy` (2 `u16`s), `kids` IEEE-754 `f16` values (`u16` bits),
/// then `kids` `f16` logits unless derived from the values (`tau > 0.0`).
struct CacheGen {
    map: HashMap<u128, (u32, u32), FastFixedState>,
    arena: Vec<u16>,
}

#[inline]
fn push_f32_as_u16s(arena: &mut Vec<u16>, x: f32) {
    let bits = x.to_bits();
    arena.push(bits as u16);
    arena.push((bits >> 16) as u16);
}

#[inline]
fn read_f32_from_u16s(a: &[u16], at: usize) -> f32 {
    f32::from_bits(u32::from(a[at]) | (u32::from(a[at + 1]) << 16))
}

impl Default for CacheGen {
    fn default() -> Self {
        CacheGen {
            map: HashMap::with_hasher(FastFixedState::with_seed(0x7432_6361_6368_6532)),
            arena: Vec::new(),
        }
    }
}

/// Whether the cache is in use: lattice-gen turns it on for the tier-2
/// phase only (self-play's lattices never expand a node twice).
pub static T2_CACHE_ON: AtomicBool = AtomicBool::new(false);

/// Cache lookups, hits, inserts, generation turnovers (every [`T2Cache`]).
pub static T2_CACHE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

const CACHE_SHARDS: usize = 64;

impl T2Cache {
    fn with_mb(mb: usize) -> Arc<Self> {
        // ~80% of the budget is `u16` arenas (2 bytes/elem, 2 gens per shard);
        // the rest covers `HashMap` slots (~28 B/entry).
        Arc::new(T2Cache {
            shards: (0..CACHE_SHARDS).map(|_| Mutex::default()).collect(),
            cap: ((mb << 20) * 4 / 5 / size_of::<u16>() / 2 / CACHE_SHARDS)
                .min(u32::MAX as usize),
        })
    }

    fn from_env() -> Option<Arc<Self>> {
        let mb: usize = env_var("LATTICE_T2_CACHE_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        (mb > 0).then(|| Self::with_mb(mb))
    }

    fn shard(&self, k: u128) -> MutexGuard<'_, CacheShard> {
        self.shards[(k as usize) & (CACHE_SHARDS - 1)]
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// `tau`: the evaluator's `value_prior_tau` (logits are values / tau).
    fn get(&self, k: u128, tau: f32) -> Option<ExpandOut> {
        T2_CACHE[0].fetch_add(1, Relaxed);
        let (value, energy, values, logits_opt) = {
            let g = self.shard(k);
            let (gen, &(at, n)) = [&g.new, &g.old]
                .into_iter()
                .find_map(|x| x.map.get(&k).map(|e| (x, e)))?;
            let (at, n) = (at as usize, n as usize);
            let a = &gen.arena;
            let value = read_f32_from_u16s(a, at);
            let energy = read_f32_from_u16s(a, at + 2);
            let values: Vec<f32> = a[at + 4..at + 4 + n]
                .iter()
                .map(|&bits| f16::from_bits(bits).to_f32())
                .collect();
            let logits_opt = if tau > 0.0 {
                None
            } else {
                Some(
                    a[at + 4 + n..at + 4 + 2 * n]
                        .iter()
                        .map(|&bits| f16::from_bits(bits).to_f32())
                        .collect(),
                )
            };
            (value, energy, values, logits_opt)
        };
        let logits = match logits_opt {
            Some(l) => l,
            None => values.iter().map(|v| v / tau).collect(),
        };
        T2_CACHE[1].fetch_add(1, Relaxed);
        Some(ExpandOut {
            logits,
            values,
            value,
            energy,
            trunk: None,
        })
    }

    fn put(&self, k: u128, o: &ExpandOut, tau: f32) {
        let n = o.values.len();
        let len = 4 + if tau > 0.0 { n } else { 2 * n };
        if len > self.cap {
            return;
        }
        let mut g = self.shard(k);
        if g.new.map.contains_key(&k) {
            return;
        }
        if g.new.arena.len() + len > self.cap {
            let g = &mut *g;
            swap(&mut g.old, &mut g.new);
            g.new.map.clear();
            g.new.arena.clear();
            T2_CACHE[3].fetch_add(1, Relaxed);
        }
        let new = &mut g.new;
        if new.arena.capacity() == 0 {
            new.arena.reserve_exact(self.cap);
        }
        let at = new.arena.len() as u32;
        push_f32_as_u16s(&mut new.arena, o.value);
        push_f32_as_u16s(&mut new.arena, o.energy);
        new.arena
            .extend(o.values.iter().map(|&v| f16::from_f32(v).to_bits()));
        if tau <= 0.0 {
            new.arena
                .extend(o.logits.iter().map(|&l| f16::from_f32(l).to_bits()));
        }
        new.map.insert(k, (at, n as u32));
        T2_CACHE[2].fetch_add(1, Relaxed);
    }

    fn clear(&self) {
        for s in &self.shards {
            let mut g = s.lock().unwrap_or_else(|p| p.into_inner());
            *g = CacheShard::default();
        }
    }
}

/// A cache key: the turn start's (`fp`, from [`root_fp_with`]), the node's
/// features and the children's net slots.
fn t2_key(fp: u128, act: &[u16], sc: &[f32], kids: &[i32]) -> u128 {
    let mut lo = QualityFixedState::with_seed(0x7432_6361_6368_65).build_hasher();
    let mut hi = QualityFixedState::with_seed(0x6c61_7474_6963_65).build_hasher();
    for h in [&mut lo, &mut hi] {
        fp.hash(h);
        act.hash(h);
        for x in sc {
            x.to_bits().hash(h);
        }
        kids.hash(h);
    }
    (u128::from(hi.finish()) << 64) | u128::from(lo.finish())
}

/// A turn start's key part: a hash of the features its trunk reads, reusing `act`.
/// For non-canonical rosters, mixes `(roster.hash64, avail)` to prevent cross-roster collisions.
fn root_fp_with(
    s: &StepState,
    lview: bool,
    lview_v2: bool,
    n_scalars: usize,
    pre: Option<&BasePrecomp>,
    act: &mut Vec<u16>,
) -> u128 {
    let mut sc = [0f32; N_SCALARS];
    node_feats_into(s, lview, lview_v2, true, pre, act, &mut sc);
    let seed = if s.base.is_canonical_classic() {
        0u128
    } else {
        let mut lo = QualityFixedState::with_seed(0x726f_7374_6572_3131).build_hasher();
        let mut hi = QualityFixedState::with_seed(0x6176_6169_6c5f_3232).build_hasher();
        for h in [&mut lo, &mut hi] {
            s.base.roster.hash64.hash(h);
            s.base.avail.hash(h);
            s.base.necros.hash(h);
        }
        (u128::from(hi.finish()) << 64) | u128::from(lo.finish())
    };
    t2_key(seed, act, &sc[..n_scalars], &[])
}

/// Turn-start fingerprint for `arb24` `T2Cache` keys: mixes `(roster.hash64, avail, necros)`
/// plus all turn-start board, terrain, reinforcement, and scalar arrays.
fn arb_root_fp(
    roster_hash64: u64,
    avail: [u32; 2],
    necros: [NecroSpec; 2],
    turn: &ArbTurnInputs,
    n_scalars: usize,
) -> u128 {
    let mut lo = QualityFixedState::with_seed(0x6172_625f_726f_6f74).build_hasher();
    let mut hi = QualityFixedState::with_seed(0x726f_7374_6572_6670).build_hasher();
    let spells = is_spells_model(n_scalars);
    for h in [&mut lo, &mut hi] {
        roster_hash64.hash(h);
        avail.hash(h);
        necros.hash(h);
        turn.rboard.hash(h);
        turn.rterr.hash(h);
        turn.rreinf.hash(h);
        for x in &turn.rscal[..n_scalars] {
            x.to_bits().hash(h);
        }
        if spells {
            turn.rspell.hash(h);
            turn.rdur.hash(h);
        }
    }
    (u128::from(hi.finish()) << 64) | u128::from(lo.finish())
}

/// Tier-2 cache key for `arb24`: combines [`arb_root_fp`] with node decisions,
/// projected reinforcements, global scalars, and child slot list.
fn arb_t2_key<K: Hash>(
    fp: u128,
    node: &ArbNodeInputs,
    n_scalars: usize,
    kids: &[K],
) -> u128 {
    let mut lo = QualityFixedState::with_seed(0x6172_625f_7432_6b31).build_hasher();
    let mut hi = QualityFixedState::with_seed(0x6172_625f_7432_6b32).build_hasher();
    let spells = is_spells_model(n_scalars);
    for h in [&mut lo, &mut hi] {
        fp.hash(h);
        node.nfinal.hash(h);
        node.nflags.hash(h);
        node.nreinf.hash(h);
        for x in &node.nscal[..n_scalars] {
            x.to_bits().hash(h);
        }
        if spells {
            node.nspell.hash(h);
            node.ndur.hash(h);
        }
        kids.hash(h);
    }
    (u128::from(hi.finish()) << 64) | u128::from(lo.finish())
}

/// A node's features as the net reads them (`root`: as a tier-1 row), writing
/// into caller-provided `act` and `sc`.
fn node_feats_into(
    s: &StepState,
    lview: bool,
    lview_v2: bool,
    root: bool,
    pre: Option<&BasePrecomp>,
    act: &mut Vec<u16>,
    sc: &mut [f32; N_SCALARS],
) {
    if lview {
        match pre {
            Some(p) => node_features_with_base(s, p, lview_v2, act, sc),
            None => node_features_ver(s, lview_v2, act, sc),
        }
    } else if root {
        s.view().features(act, sc);
    } else {
        t2_view(s).features(act, sc);
    }
}

/// The cache's counters since `base` (a [`T2_CACHE`] snapshot), or "" if no
/// lookups.
pub fn t2_cache_report(base: &[u64; 4]) -> String {
    let d: Vec<u64> = T2_CACHE
        .iter()
        .zip(base)
        .map(|(x, b)| x.load(Relaxed) - b)
        .collect();
    if d[0] == 0 {
        return String::new();
    }
    format!(
        "tier-2 cache: {} lookups, {:.1}% hits, {} stored, {} turnovers",
        d[0],
        100.0 * d[1] as f64 / d[0] as f64,
        d[2],
        d[3]
    )
}

pub fn t2_cache_snapshot() -> [u64; 4] {
    std::array::from_fn(|i| T2_CACHE[i].load(Relaxed))
}

/// Max parallel threads for deserializing cached TensorRT bucket sessions
/// (`LATTICE_TRT_LOAD_THREADS`, default `4`, bounded to keep peak host/GPU RAM safe on 0-swap hosts).
fn trt_load_threads() -> usize {
    env::var("LATTICE_TRT_LOAD_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4)
        .max(1)
}

/// Parallel cold static TRT engine build threads (`LATTICE_TRT_BUILD_THREADS`, default `2`; `1` = serial).
fn trt_build_threads() -> usize {
    env_var("LATTICE_TRT_BUILD_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2)
        .max(1)
}

const COLD_PARALLEL_MAX_WORKSPACE_BYTES: usize = 256 << 20;

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = remove_dir_all(&self.0);
    }
}

fn dir_has_timing_file(dir: &Path) -> bool {
    read_dir(dir).ok().is_some_and(|rd| {
        rd.flatten().any(|entry| {
            let p = entry.path();
            p.extension().is_some_and(|ext| ext == "timing")
                && entry.metadata().is_ok_and(|m| m.len() > 0)
        })
    })
}

fn copy_timing_files(src_dir: &Path, dst_dir: &Path) {
    let Ok(rd) = read_dir(src_dir) else {
        return;
    };
    let _ = create_dir_all(dst_dir);
    for entry in rd.flatten() {
        let p = entry.path();
        if p.extension().is_some_and(|ext| ext == "timing") {
            if let Some(name) = p.file_name() {
                let _ = copy_file(&p, dst_dir.join(name));
            }
        }
    }
}

fn merge_timing_files_back(worker_dirs: &[TempDirGuard], shared_dir: &Path) {
    if create_dir_all(shared_dir).is_err() {
        return;
    }
    let mut best: HashMap<String, (u64, PathBuf), FastFixedState> =
        HashMap::with_hasher(FastFixedState::with_seed(0x7472_745f_7463_6d31));
    for wd in worker_dirs {
        let Ok(rd) = read_dir(&wd.0) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().is_some_and(|ext| ext == "timing") {
                let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let sz = entry.metadata().map_or(0, |m| m.len());
                if sz == 0 {
                    continue;
                }
                let replace = best.get(name).is_none_or(|&(prev, _)| sz > prev);
                if replace {
                    best.insert(name.to_string(), (sz, p));
                }
            }
        }
    }
    let pid = process_id();
    for (name, (sz, src)) in best {
        let dst = shared_dir.join(&name);
        let cur_sz = dst.metadata().map_or(0, |m| m.len());
        if sz <= cur_sz {
            continue;
        }
        let tmp = shared_dir.join(format!(".{name}.tmp.{pid}"));
        if copy_file(&src, &tmp).is_ok() {
            let _ = rename_file(&tmp, &dst);
        }
    }
}

/// Build `n1` tier-1 sessions and `n2` tier-2 sessions across up to `max_threads`
/// workers, giving each worker thread a private copy of `shared_timing_dir` to
/// eliminate concurrent timing-cache writes and merging the largest `.timing`
/// file back when done.
fn build_cold_static_parallel<T, F1, F2>(
    n1: usize,
    mk1: &F1,
    n2: usize,
    mk2: &F2,
    max_threads: usize,
    shared_timing_dir: Option<&Path>,
) -> Result<(Vec<T>, Vec<T>)>
where
    T: Send,
    F1: Fn(usize, Option<&Path>) -> Result<T> + Sync,
    F2: Fn(usize, Option<&Path>) -> Result<T> + Sync,
{
    let total = n1 + n2;
    if total == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let n_threads = total.min(max_threads.max(1));
    if n_threads == 1 {
        let mut s1 = Vec::with_capacity(n1);
        for i in 0..n1 {
            s1.push(mk1(i, None)?);
        }
        let mut s2 = Vec::with_capacity(n2);
        for j in 0..n2 {
            s2.push(mk2(j, None)?);
        }
        return Ok((s1, s2));
    }
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let pid = process_id();
    let mut worker_dirs: Vec<TempDirGuard> = Vec::with_capacity(n_threads);
    for tid in 0..n_threads {
        let d = temp_dir().join(format!("minions_trt_tc_{pid}_{stamp}_{tid}"));
        let _ = create_dir_all(&d);
        if let Some(shared) = shared_timing_dir {
            copy_timing_files(shared, &d);
        }
        worker_dirs.push(TempDirGuard(d));
    }
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let out1: Mutex<Vec<Option<T>>> = Mutex::new((0..n1).map(|_| None).collect());
    let out2: Mutex<Vec<Option<T>>> = Mutex::new((0..n2).map(|_| None).collect());
    let first_err: Mutex<Option<Error>> = Mutex::new(None);
    let next_ref = &next;
    let failed_ref = &failed;
    let out1_ref = &out1;
    let out2_ref = &out2;
    let first_err_ref = &first_err;
    thread_scope(|sc| {
        for wd in &worker_dirs {
            let td_opt = shared_timing_dir.map(|_| wd.0.as_path());
            sc.spawn(move || loop {
                if failed_ref.load(Acquire) {
                    return;
                }
                let idx = next_ref.fetch_add(1, Relaxed);
                if idx >= total {
                    return;
                }
                if idx < n1 {
                    match mk1(idx, td_opt) {
                        Ok(s) => out1_ref.lock().unwrap()[idx] = Some(s),
                        Err(err) => {
                            failed_ref.store(true, Release);
                            let mut g = first_err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(err);
                            }
                            return;
                        }
                    }
                } else {
                    let j = idx - n1;
                    match mk2(j, td_opt) {
                        Ok(s) => out2_ref.lock().unwrap()[j] = Some(s),
                        Err(err) => {
                            failed_ref.store(true, Release);
                            let mut g = first_err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(err);
                            }
                            return;
                        }
                    }
                }
            });
        }
    });
    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }
    if let Some(shared) = shared_timing_dir {
        merge_timing_files_back(&worker_dirs, shared);
    }
    let s1 = out1
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|s| s.expect("tier1 session"))
        .collect();
    let s2 = out2
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|s| s.expect("tier2 session"))
        .collect();
    Ok((s1, s2))
}

/// Deserialize `n1` indexed tier-1 sessions and `n2` indexed tier-2 sessions in parallel
/// via `thread_scope`, bounded to `max_threads` concurrent workers.
fn deserialize_indexed_parallel<T, F1, F2>(
    n1: usize,
    mk1: &F1,
    n2: usize,
    mk2: &F2,
    max_threads: usize,
) -> Result<(Vec<T>, Vec<T>)>
where
    T: Send,
    F1: Fn(usize) -> Result<T> + Sync,
    F2: Fn(usize) -> Result<T> + Sync,
{
    let total = n1 + n2;
    if total == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let n_threads = total.min(max_threads.max(1));
    if n_threads == 1 {
        let mut s1 = Vec::with_capacity(n1);
        for i in 0..n1 {
            s1.push(mk1(i)?);
        }
        let mut s2 = Vec::with_capacity(n2);
        for i in 0..n2 {
            s2.push(mk2(i)?);
        }
        return Ok((s1, s2));
    }
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let out1: Mutex<Vec<Option<T>>> = Mutex::new((0..n1).map(|_| None).collect());
    let out2: Mutex<Vec<Option<T>>> = Mutex::new((0..n2).map(|_| None).collect());
    let first_err: Mutex<Option<Error>> = Mutex::new(None);
    thread_scope(|sc| {
        for _ in 0..n_threads {
            sc.spawn(|| loop {
                if failed.load(Acquire) {
                    return;
                }
                let idx = next.fetch_add(1, Relaxed);
                if idx >= total {
                    return;
                }
                if idx < n1 {
                    match mk1(idx) {
                        Ok(s) => out1.lock().unwrap()[idx] = Some(s),
                        Err(err) => {
                            failed.store(true, Release);
                            let mut g = first_err.lock().unwrap();
                            if g.is_none() {
                                *g = Some(err);
                            }
                            return;
                        }
                    }
                } else {
                    let j = idx - n1;
                    match mk2(j) {
                        Ok(s) => out2.lock().unwrap()[j] = Some(s),
                        Err(err) => {
                            failed.store(true, Release);
                            let mut g = first_err.lock().unwrap();
                            if g.is_none() {
                                *g = Some(err);
                            }
                            return;
                        }
                    }
                }
            });
        }
    });
    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }
    let s1 = out1
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|x| x.expect("tier-1 session initialized"))
        .collect();
    let s2 = out2
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|x| x.expect("tier-2 session initialized"))
        .collect();
    Ok((s1, s2))
}

impl Graphs {
    /// Build a standalone runner's CUDA graphs (1-runner convenience wrapper).
    #[cfg(test)]
    fn build(dir: &Path, fp16: bool, c: usize) -> Result<Self> {
        let (gr, _) = Self::build_shared(
            dir,
            fp16,
            T1Quant::Fp16,
            c,
            SPARSE_PLANES,
            N_SCALARS,
            NET_SLOTS_V46,
            false,
            false,
            false,
            false,
            false,
            D_UNIT_LEGACY,
            false,
            1,
            false,
            None,
        )?;
        Ok(gr)
    }

    /// Build every bucket's session on either one dynamic engine per tier or
    /// per-bucket static fixed-shape TRT engines (`static_trt`), bind its
    /// buffers, fill them with valid inputs and capture its graph. When
    /// `hs_cache_on()`, the first runner allocates a shared `hs` device tensor
    /// and [`HsCache`] returned in `Option<(Arc<SharedHsBuf>, Arc<Mutex<HsCache>>)>`
    /// for all sibling runners to bind and share.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn build_shared(
        dir: &Path,
        fp16: bool,
        t1_quant: T1Quant,
        c: usize,
        sparse_planes: usize,
        n_scalars: usize,
        lv_slots: usize,
        arb_roster: bool,
        arb_folded: bool,
        arb_compact: bool,
        has_t2_energy: bool,
        per_side_necro: bool,
        d_unit: usize,
        static_trt: bool,
        n_runners: usize,
        caches_warm: bool,
        existing_hs: Option<(Arc<SharedHsBuf>, Arc<Mutex<HsCache>>)>,
    ) -> Result<(Self, Option<(Arc<SharedHsBuf>, Arc<Mutex<HsCache>>)>)> {
        let pad = (sparse_planes * CELLS) as i32;
        let e = |e: OrtError| anyhow!("{e}");
        let b1 = cg_buckets_for("LATTICE_CG1", static_trt);
        let b2 = cg2_buckets_for(static_trt, arb_roster);
        let b2e = if has_t2_energy && !b2.is_empty() {
            cg2e_buckets_for(static_trt)
        } else {
            Vec::new()
        };
        ensure!(
            !b1.is_empty() || !b2.is_empty(),
            "LATTICE_CG1 and LATTICE_CG2 are both empty"
        );
        let kpr = cg_kids_per_row(arb_roster);
        let m1 = *b1.iter().max().unwrap_or(&16);
        let m2 = b2
            .iter()
            .map(|&(r, _)| r)
            .chain(b2e.iter().copied())
            .max()
            .unwrap_or(16);
        let max_k2 = b2.iter().map(|&(_, k)| k).max().unwrap_or(m2 * kpr);
        let use_hs_cache = hs_cache_on() && (!b2.is_empty() || !b2e.is_empty());
        // Ensure capacity strictly exceeds `n_runners * m2` so concurrent replays
        // across all runners can never exhaust unpinned victim slots.
        let min_slots = n_runners.max(1) * m2 + 1;
        let hs_slots = if let Some((ref sh, _)) = existing_hs {
            sh.cap
        } else if use_hs_cache {
            hs_cache_slots().max(min_slots)
        } else {
            0
        };
        let p1 = |b: usize| {
            if arb_roster {
                tier1_profile_str_arb(b, n_scalars, d_unit, per_side_necro)
            } else {
                tier1_profile_str(b, n_scalars)
            }
        };
        let p2 = |b: usize, t: usize, u: usize| {
            if arb_roster && arb_compact {
                tier2_profile_str_arb_compact_for(b, t, u, c, n_scalars, d_unit)
            } else if arb_roster && arb_folded {
                tier2_profile_str_arb_folded_for(b, t, u, c, n_scalars, d_unit)
            } else if arb_roster {
                tier2_profile_str_arb(b, t, u, c, n_scalars, d_unit, per_side_necro)
            } else {
                tier2_profile_str(b, t, u, c, true, n_scalars)
            }
        };
        let p2e = |b: usize, u: usize| tier2_energy_profile_str_for(b, u, c, n_scalars, d_unit);
        let cuda = Cuda::load()?;
        let one = one_stream();
        let st = one.then_some(cuda.stream as usize);
        let t1_int8 = t1_quant.is_int8();
        let t1_lv = if arb_roster { lv_slots } else { NET_SLOTS_V46 };
        let t1_cache_path = |b: usize| -> PathBuf {
            let base = if static_trt {
                format!("tier1_st_b{b}")
            } else {
                "tier1_cg".to_string()
            };
            let stem = trt_t1_cache_stem(&base, t1_quant);
            dir.join(trt_cache_name_ext(
                &stem,
                sparse_planes,
                n_scalars,
                t1_lv,
                arb_roster,
                arb_folded,
                arb_compact,
                c,
                d_unit,
            ))
        };
        let t2_cache_path = |b: usize, t: usize| -> PathBuf {
            let stem = if static_trt {
                if !arb_compact && t == b * kpr {
                    if hs_slots > 0 {
                        format!("tier2_st_u{hs_slots}_b{b}_k{kpr}")
                    } else {
                        format!("tier2_st_b{b}_k{kpr}")
                    }
                } else if hs_slots > 0 {
                    format!("tier2_st_u{hs_slots}_b{b}_t{t}")
                } else {
                    format!("tier2_st_b{b}_t{t}")
                }
            } else if hs_slots > 0 {
                format!("tier2_cg_u{hs_slots}")
            } else {
                "tier2_cg".to_string()
            };
            dir.join(trt_cache_name_ext(
                &stem,
                sparse_planes,
                n_scalars,
                lv_slots,
                arb_roster,
                arb_folded,
                arb_compact,
                c,
                d_unit,
            ))
        };
        let t2e_cache_path = |b: usize| -> PathBuf {
            let stem = if static_trt {
                if hs_slots > 0 {
                    format!("tier2e_st_u{hs_slots}_b{b}")
                } else {
                    format!("tier2e_st_b{b}")
                }
            } else if hs_slots > 0 {
                format!("tier2e_cg_u{hs_slots}")
            } else {
                "tier2e_cg".to_string()
            };
            dir.join(trt_cache_name_ext(
                &stem,
                sparse_planes,
                n_scalars,
                lv_slots,
                arb_roster,
                arb_folded,
                arb_compact,
                c,
                d_unit,
            ))
        };
        let arch_sig_t1 = trt_arch_sig_with_quant(
            sparse_planes,
            n_scalars,
            t1_lv,
            arb_roster,
            arb_folded,
            arb_compact,
            c,
            d_unit,
            t1_quant,
        );
        let arch_sig_t2 = trt_arch_sig_with_quant(
            sparse_planes,
            n_scalars,
            lv_slots,
            arb_roster,
            arb_folded,
            arb_compact,
            c,
            d_unit,
            T1Quant::Fp16,
        );
        let mk1_idx_opts = |idx: usize, timing_override: Option<&Path>, max_ws: Option<usize>| -> Result<Session> {
            let b = b1[idx];
            let p = dir.join("tier1.onnx");
            let cache = t1_cache_path(b).to_string_lossy().into_owned();
            let opts = TrtBuildOpts {
                timing_subdir: Some(&arch_sig_t1),
                timing_dir_override: timing_override,
                max_workspace_bytes: max_ws,
            };
            let sess = if static_trt {
                let s = p1(b);
                build_trt_profile_stream_with_opts(
                    &p, fp16, t1_int8, &cache, &s, &s, &s, true, st, opts,
                )?
            } else {
                build_trt_profile_stream_with_opts(
                    &p,
                    fp16,
                    t1_int8,
                    &cache,
                    &p1(1),
                    &p1(m1.min(128)),
                    &p1(m1),
                    true,
                    st,
                    opts,
                )?
            };
            ensure_tier1_d_unit_matches(&sess, arb_roster, d_unit, n_scalars, per_side_necro)?;
            Ok(sess)
        };
        let mk2_idx_opts = |idx: usize, timing_override: Option<&Path>, max_ws: Option<usize>| -> Result<Session> {
            let (b, t) = b2[idx];
            let p = dir.join("tier2.onnx");
            let cache = t2_cache_path(b, t).to_string_lossy().into_owned();
            let opts = TrtBuildOpts {
                timing_subdir: Some(&arch_sig_t2),
                timing_dir_override: timing_override,
                max_workspace_bytes: max_ws,
            };
            let sess = if static_trt {
                let u = if hs_slots > 0 { hs_slots } else { b };
                let s = p2(b, t, u);
                build_trt_profile_stream_with_opts(
                    &p, fp16, false, &cache, &s, &s, &s, true, st, opts,
                )?
            } else {
                let opt_b = m2.min(256);
                let opt_t = (opt_b * kpr).min(max_k2);
                let (u_min, u_opt, u_max) = if hs_slots > 0 {
                    (hs_slots, hs_slots, hs_slots)
                } else {
                    (1, opt_b, m2)
                };
                build_trt_profile_stream_with_opts(
                    &p,
                    fp16,
                    false,
                    &cache,
                    &p2(1, 1, u_min),
                    &p2(opt_b, opt_t, u_opt),
                    &p2(m2, max_k2, u_max),
                    true,
                    st,
                    opts,
                )?
            };
            ensure_tier2_folded_matches(
                &sess,
                arb_roster,
                arb_folded,
                arb_compact,
                c,
                d_unit,
                n_scalars,
                per_side_necro,
            )?;
            Ok(sess)
        };
        let mk2e_idx_opts = |idx: usize, timing_override: Option<&Path>, max_ws: Option<usize>| -> Result<Session> {
            let b = b2e[idx];
            let p = dir.join("tier2_energy.onnx");
            let cache = t2e_cache_path(b).to_string_lossy().into_owned();
            let opts = TrtBuildOpts {
                timing_subdir: Some(&arch_sig_t2),
                timing_dir_override: timing_override,
                max_workspace_bytes: max_ws,
            };
            let sess = if static_trt {
                let u = if hs_slots > 0 { hs_slots } else { b };
                let s = p2e(b, u);
                build_trt_profile_stream_with_opts(
                    &p, fp16, false, &cache, &s, &s, &s, true, st, opts,
                )?
            } else {
                let m2e = *b2e.iter().max().unwrap_or(&64);
                let (u_min, u_opt, u_max) = if hs_slots > 0 {
                    (hs_slots, hs_slots, hs_slots)
                } else {
                    (1, m2e, m2e)
                };
                build_trt_profile_stream_with_opts(
                    &p,
                    fp16,
                    false,
                    &cache,
                    &p2e(1, u_min),
                    &p2e(m2e, u_opt),
                    &p2e(m2e, u_max),
                    true,
                    st,
                    opts,
                )?
            };
            ensure_tier2_energy_matches(&sess, c, d_unit, n_scalars)?;
            Ok(sess)
        };
        let mk1_idx = |idx: usize| -> Result<Session> { mk1_idx_opts(idx, None, None) };
        let mk2_idx = |idx: usize| -> Result<Session> { mk2_idx_opts(idx, None, None) };
        let mk2e_idx = |idx: usize| -> Result<Session> { mk2e_idx_opts(idx, None, None) };
        let static_cold = static_trt
            && !caches_warm
            && !(b1.iter().all(|&b| trt_cache_has_engine(&t1_cache_path(b)))
                && b2
                    .iter()
                    .all(|&(b, t)| trt_cache_has_engine(&t2_cache_path(b, t)))
                && b2e.iter().all(|&b| trt_cache_has_engine(&t2e_cache_path(b))));
        let (s1_list, s2_list, s2e_list) = if static_cold {
            let build_threads = trt_build_threads();
            let shared_tc = trt_timing_cache_dir_for_arch(
                &dir.join(if !b1.is_empty() {
                    "tier1.onnx"
                } else {
                    "tier2.onnx"
                }),
                Some(if !b1.is_empty() {
                    &arch_sig_t1
                } else {
                    &arch_sig_t2
                }),
            );
            // When the arch timing cache has not been populated yet, build serially once
            // so all static buckets write into a single complete `.timing` file; on every
            // subsequent generation (`tc_warm == true`), build `b1[0]` serially and fan out
            // the remaining buckets across `LATTICE_TRT_BUILD_THREADS`.
            let tc_warm = shared_tc.as_deref().is_some_and(dir_has_timing_file);
            if build_threads <= 1 || !tc_warm {
                let mut s1 = Vec::with_capacity(b1.len());
                for i in 0..b1.len() {
                    s1.push(mk1_idx(i)?);
                }
                let mut s2 = Vec::with_capacity(b2.len());
                for i in 0..b2.len() {
                    s2.push(mk2_idx(i)?);
                }
                let mut s2e = Vec::with_capacity(b2e.len());
                for i in 0..b2e.len() {
                    s2e.push(mk2e_idx(i)?);
                }
                (s1, s2, s2e)
            } else if !b1.is_empty() {
                let first1 = mk1_idx(0)?;
                let rem1 = b1.len().saturating_sub(1);
                let ws_cap = Some(COLD_PARALLEL_MAX_WORKSPACE_BYTES);
                let (rest1, mut s2_all) = build_cold_static_parallel(
                    rem1,
                    &|i, td| mk1_idx_opts(i + 1, td, ws_cap),
                    b2.len() + b2e.len(),
                    &|j, td| {
                        if j < b2.len() {
                            mk2_idx_opts(j, td, ws_cap)
                        } else {
                            mk2e_idx_opts(j - b2.len(), td, ws_cap)
                        }
                    },
                    build_threads,
                    shared_tc.as_deref(),
                )?;
                let s2e = s2_all.split_off(b2.len());
                let s1: Vec<Session> = Some(first1).into_iter().chain(rest1).collect();
                (s1, s2_all, s2e)
            } else {
                let first2 = mk2_idx(0)?;
                let rem2 = b2.len().saturating_sub(1);
                let ws_cap = Some(COLD_PARALLEL_MAX_WORKSPACE_BYTES);
                let (_, mut rest_all) = build_cold_static_parallel(
                    0,
                    &|_, _| unreachable!(),
                    rem2 + b2e.len(),
                    &|j, td| {
                        if j < rem2 {
                            mk2_idx_opts(j + 1, td, ws_cap)
                        } else {
                            mk2e_idx_opts(j - rem2, td, ws_cap)
                        }
                    },
                    build_threads,
                    shared_tc.as_deref(),
                )?;
                let s2e = rest_all.split_off(rem2);
                let s2: Vec<Session> = Some(first2).into_iter().chain(rest_all).collect();
                (Vec::new(), s2, s2e)
            }
        } else {
            // Deserialize/build the first session of each tier serially before parallel workers run:
            // - In dynamic mode, this warms `tier*_cg*.trt_cache` once without racing.
            // - In warm static mode (and on any fresh process), this guarantees ORT registers its
            //   global `"trt.plugins"` domain once on a single thread before parallel workers run.
            let first1 = (!b1.is_empty()).then(|| mk1_idx(0)).transpose()?;
            let first2 = (!b2.is_empty()).then(|| mk2_idx(0)).transpose()?;
            let first2e = (!b2e.is_empty()).then(|| mk2e_idx(0)).transpose()?;
            let rem1 = b1.len().saturating_sub(1);
            let rem2 = b2.len().saturating_sub(1);
            let rem2e = b2e.len().saturating_sub(1);
            let (rest1, mut rest2_all) = deserialize_indexed_parallel(
                rem1,
                &|i| mk1_idx(i + 1),
                rem2 + rem2e,
                &|i| {
                    if i < rem2 {
                        mk2_idx(i + 1)
                    } else {
                        mk2e_idx(i - rem2 + 1)
                    }
                },
                trt_load_threads(),
            )?;
            let rest2e = rest2_all.split_off(rem2);
            let s1: Vec<Session> = first1.into_iter().chain(rest1).collect();
            let s2: Vec<Session> = first2.into_iter().chain(rest2_all).collect();
            let s2e: Vec<Session> = first2e.into_iter().chain(rest2e).collect();
            (s1, s2, s2e)
        };
        let alloc_sess = s1_list
            .first()
            .or_else(|| s2_list.first())
            .expect("at least one graph session");
        let mem = MemoryInfo::new(
            AllocationDevice::CUDA,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .map_err(e)?;
        let alloc = Allocator::new(alloc_sess, mem).map_err(e)?;
        let hw = c * CELLS;
        let shared_pair = if let Some(pair) = existing_hs {
            Some(pair)
        } else if hs_slots > 0 {
            let sh_mem = MemoryInfo::new(
                AllocationDevice::CUDA,
                0,
                AllocatorType::Device,
                MemoryType::Default,
            )
            .map_err(e)?;
            let sh_alloc = Allocator::new(alloc_sess, sh_mem).map_err(e)?;
            let mut hs = Tensor::<f16>::new(&sh_alloc, [hs_slots, c, MAPN, MAPN]).map_err(e)?;
            let hs_ptr = hs.data_ptr_mut() as usize;
            // Zero-init in chunks so we never allocate a full `hs_slots * hw` host Vec.
            let chunk_slots = hs_slots.min(128);
            let zeros = vec![f16::ZERO; chunk_slots * hw];
            let mut off = 0usize;
            while off < hs_slots {
                let take = (hs_slots - off).min(chunk_slots);
                cuda.h2d(hs_ptr + off * hw * size_of::<f16>(), &zeros[..take * hw])?;
                cuda.sync()?;
                off += take;
            }
            let arb_shared = if arb_roster && arb_compact {
                let pack_dim = ut0_pack_len_for(c, d_unit);
                let mut ut0_pack =
                    Tensor::<f16>::new(&sh_alloc, [hs_slots, pack_dim]).map_err(e)?;
                let ut0_pack_ptr = ut0_pack.data_ptr_mut() as usize;
                let z_f16 = vec![f16::ZERO; chunk_slots * pack_dim];
                let mut off = 0usize;
                while off < hs_slots {
                    let take = (hs_slots - off).min(chunk_slots);
                    cuda.h2d(
                        ut0_pack_ptr + off * pack_dim * size_of::<f16>(),
                        &z_f16[..take * pack_dim],
                    )?;
                    cuda.sync()?;
                    off += take;
                }
                Some(SharedHsArb::FoldedCompact {
                    ut0_pack_ptr,
                    ut0_pack,
                })
            } else if arb_roster && arb_folded {
                let n_final = ARB_FINAL_LUT_ROWS * c;
                let n_reinf = ARB_REINF_LUT_ROWS * c;
                let d_pad = d_unit_pad_for(d_unit);
                let n_tbl16 = MAX_ROSTER_SLOTS * d_pad;
                let n_slot_fc = MAX_ROSTER_SLOTS * T0_SLOT_DIM;
                let n_stat_b = MAX_ROSTER_SLOTS * 2;
                let mut ufinal48 =
                    Tensor::<f16>::new(&sh_alloc, [hs_slots, ARB_FINAL_LUT_ROWS, c]).map_err(e)?;
                let mut ureinf48 =
                    Tensor::<f16>::new(&sh_alloc, [hs_slots, ARB_REINF_LUT_ROWS, c]).map_err(e)?;
                let mut utbl16 =
                    Tensor::<f16>::new(&sh_alloc, [hs_slots, MAX_ROSTER_SLOTS, d_pad])
                        .map_err(e)?;
                let mut uslot_fc =
                    Tensor::<f16>::new(&sh_alloc, [hs_slots, MAX_ROSTER_SLOTS, T0_SLOT_DIM])
                        .map_err(e)?;
                let mut ustat_b =
                    Tensor::<f16>::new(&sh_alloc, [hs_slots, MAX_ROSTER_SLOTS, 2]).map_err(e)?;
                let ufinal48_ptr = ufinal48.data_ptr_mut() as usize;
                let ureinf48_ptr = ureinf48.data_ptr_mut() as usize;
                let utbl16_ptr = utbl16.data_ptr_mut() as usize;
                let uslot_fc_ptr = uslot_fc.data_ptr_mut() as usize;
                let ustat_b_ptr = ustat_b.data_ptr_mut() as usize;
                let max_chunk_elems = chunk_slots
                    * n_final
                        .max(n_reinf)
                        .max(n_tbl16)
                        .max(n_slot_fc)
                        .max(n_stat_b);
                let z_f16 = vec![f16::ZERO; max_chunk_elems];
                let mut off = 0usize;
                while off < hs_slots {
                    let take = (hs_slots - off).min(chunk_slots);
                    cuda.h2d(
                        ufinal48_ptr + off * n_final * size_of::<f16>(),
                        &z_f16[..take * n_final],
                    )?;
                    cuda.h2d(
                        ureinf48_ptr + off * n_reinf * size_of::<f16>(),
                        &z_f16[..take * n_reinf],
                    )?;
                    cuda.h2d(
                        utbl16_ptr + off * n_tbl16 * size_of::<f16>(),
                        &z_f16[..take * n_tbl16],
                    )?;
                    cuda.h2d(
                        uslot_fc_ptr + off * n_slot_fc * size_of::<f16>(),
                        &z_f16[..take * n_slot_fc],
                    )?;
                    cuda.h2d(
                        ustat_b_ptr + off * n_stat_b * size_of::<f16>(),
                        &z_f16[..take * n_stat_b],
                    )?;
                    cuda.sync()?;
                    off += take;
                }
                Some(SharedHsArb::Folded {
                    ufinal48_ptr,
                    ureinf48_ptr,
                    utbl16_ptr,
                    uslot_fc_ptr,
                    ustat_b_ptr,
                    ufinal48,
                    ureinf48,
                    utbl16,
                    uslot_fc,
                    ustat_b,
                })
            } else if arb_roster {
                let mut uboard = Tensor::<i32>::new(&sh_alloc, [hs_slots, CELLS]).map_err(e)?;
                let mut uterr = Tensor::<i32>::new(&sh_alloc, [hs_slots, CELLS]).map_err(e)?;
                let mut utbl =
                    Tensor::<f32>::new(&sh_alloc, [hs_slots, MAX_ROSTER_SLOTS, d_unit])
                        .map_err(e)?;
                let mut ut0_ctx =
                    Tensor::<f32>::new(&sh_alloc, [hs_slots, T0_CTX_DIM]).map_err(e)?;
                let mut ut0_slot =
                    Tensor::<f32>::new(&sh_alloc, [hs_slots, MAX_ROSTER_SLOTS, T0_SLOT_DIM])
                        .map_err(e)?;
                let mut unecro = if per_side_necro {
                    Some(Tensor::<f32>::new(&sh_alloc, [hs_slots, 2, d_unit]).map_err(e)?)
                } else {
                    None
                };
                let uboard_ptr = uboard.data_ptr_mut() as usize;
                let uterr_ptr = uterr.data_ptr_mut() as usize;
                let utbl_ptr = utbl.data_ptr_mut() as usize;
                let ut0_ctx_ptr = ut0_ctx.data_ptr_mut() as usize;
                let ut0_slot_ptr = ut0_slot.data_ptr_mut() as usize;
                let unecro_ptr = unecro.as_mut().map(|t| t.data_ptr_mut() as usize);
                let z_i32 = vec![0i32; chunk_slots * CELLS];
                let z_tbl = vec![0.0f32; chunk_slots * MAX_ROSTER_SLOTS * d_unit];
                let z_ctx = vec![0.0f32; chunk_slots * T0_CTX_DIM];
                let z_slot = vec![0.0f32; chunk_slots * MAX_ROSTER_SLOTS * T0_SLOT_DIM];
                let z_necro = vec![0.0f32; chunk_slots * 2 * d_unit];
                let mut off = 0usize;
                while off < hs_slots {
                    let take = (hs_slots - off).min(chunk_slots);
                    cuda.h2d(
                        uboard_ptr + off * CELLS * size_of::<i32>(),
                        &z_i32[..take * CELLS],
                    )?;
                    cuda.h2d(
                        uterr_ptr + off * CELLS * size_of::<i32>(),
                        &z_i32[..take * CELLS],
                    )?;
                    cuda.h2d(
                        utbl_ptr + off * MAX_ROSTER_SLOTS * d_unit * size_of::<f32>(),
                        &z_tbl[..take * MAX_ROSTER_SLOTS * d_unit],
                    )?;
                    cuda.h2d(
                        ut0_ctx_ptr + off * T0_CTX_DIM * size_of::<f32>(),
                        &z_ctx[..take * T0_CTX_DIM],
                    )?;
                    cuda.h2d(
                        ut0_slot_ptr + off * MAX_ROSTER_SLOTS * T0_SLOT_DIM * size_of::<f32>(),
                        &z_slot[..take * MAX_ROSTER_SLOTS * T0_SLOT_DIM],
                    )?;
                    if let Some(np) = unecro_ptr {
                        cuda.h2d(
                            np + off * 2 * d_unit * size_of::<f32>(),
                            &z_necro[..take * 2 * d_unit],
                        )?;
                    }
                    cuda.sync()?;
                    off += take;
                }
                Some(SharedHsArb::Legacy {
                    uboard_ptr,
                    uterr_ptr,
                    utbl_ptr,
                    ut0_ctx_ptr,
                    ut0_slot_ptr,
                    unecro_ptr,
                    uboard,
                    uterr,
                    utbl,
                    ut0_ctx,
                    ut0_slot,
                    unecro,
                })
            } else {
                None
            };
            let buf = Arc::new(SharedHsBuf {
                dev_ptr: hs_ptr,
                cap: hs_slots,
                tensor: hs,
                arb: arb_shared,
                _alloc: sh_alloc,
            });
            let d2d_reserve = n_runners.saturating_sub(1) * m2 + 1;
            let cache = Arc::new(Mutex::new(HsCache::with_d2d_reserve(
                hs_slots,
                d2d_reserve,
            )));
            Some((buf, cache))
        } else {
            None
        };
        let mut s1_iter = s1_list.into_iter();
        let mut s2_iter = s2_list.into_iter();
        let mut s2e_iter = s2e_list.into_iter();
        let mut g1 = Vec::new();
        for &b in &b1 {
            let sess = s1_iter.next().expect("tier-1 bucket session");
            let (offs, in_bytes, out_bytes) =
                t1_slab_layout(b, c, n_scalars, arb_roster, d_unit, per_side_necro);
            let in_slab_alloc = DeviceSlab::new(&alloc, in_bytes)?;
            let out_slab_alloc = DeviceSlab::new(&alloc, out_bytes)?;
            let in_slab = in_slab_alloc.desc();
            let out_slab = out_slab_alloc.desc();
            // Declare `keep` BEFORE `bind` so early `?` returns drop `bind`
            // (all sub-tensor `OrtValue` views) before freeing the backing slabs.
            let keep = vec![
                in_slab_alloc.tensor.into_dyn(),
                out_slab_alloc.tensor.into_dyn(),
            ];
            let mut bind = sess.create_binding().map_err(e)?;
            let mut dev = GraphDev::default();
            // SAFETY: `keep` owns `in_slab_alloc` and `out_slab_alloc`, and
            // outlives `bind` both on early error return and in `Graph` field drop order.
            unsafe {
                if arb_roster {
                    let init = vec![0u8; in_slab.bytes];
                    cuda.h2d(in_slab.dev_ptr, &init)?;
                    cuda.sync()?;
                    dev.rboard =
                        bind_slab_input::<i32>(&mut bind, "rboard", in_slab, offs.rboard, &[b, CELLS])?;
                    dev.rterr =
                        bind_slab_input::<i32>(&mut bind, "rterr", in_slab, offs.rterr, &[b, CELLS])?;
                    dev.rscal = bind_slab_input::<f32>(
                        &mut bind,
                        "rscal",
                        in_slab,
                        offs.rscal,
                        &[b, n_scalars],
                    )?;
                    dev.rreinf = bind_slab_input::<f32>(
                        &mut bind,
                        "rreinf",
                        in_slab,
                        offs.rreinf,
                        &[b, MAX_ROSTER_SLOTS, 2],
                    )?;
                    dev.rtbl = bind_slab_input::<f32>(
                        &mut bind,
                        "rtbl",
                        in_slab,
                        offs.rtbl,
                        &[b, MAX_ROSTER_SLOTS, d_unit],
                    )?;
                    dev.rt0_ctx = bind_slab_input::<f32>(
                        &mut bind,
                        "rt0_ctx",
                        in_slab,
                        offs.rt0_ctx,
                        &[b, T0_CTX_DIM],
                    )?;
                    if per_side_necro {
                        dev.rnecro = bind_slab_input::<f32>(
                            &mut bind,
                            "rnecro",
                            in_slab,
                            offs.rnecro,
                            &[b, 2, d_unit],
                        )?;
                    }
                    if is_spells_model(n_scalars) {
                        dev.rspell = bind_slab_input::<u8>(
                            &mut bind,
                            "rspell",
                            in_slab,
                            offs.rspell,
                            &[b, RSPELL_CHANNELS, NUM_SPELLS],
                        )?;
                        dev.rdur = bind_slab_input::<u8>(
                            &mut bind,
                            "rdur",
                            in_slab,
                            offs.rdur,
                            &[b, CELLS, RDUR_CHANNELS],
                        )?;
                    }
                } else {
                    let mut init = vec![0i32; in_slab.bytes / size_of::<i32>()];
                    let ridx_start = offs.ridx / size_of::<i32>();
                    init[ridx_start..ridx_start + b * MAX_ACTIVE].fill(pad);
                    cuda.h2d(in_slab.dev_ptr, &init)?;
                    cuda.sync()?;
                    dev.ridx = bind_slab_input::<i32>(
                        &mut bind,
                        "ridx",
                        in_slab,
                        offs.ridx,
                        &[b, MAX_ACTIVE],
                    )?;
                    dev.rscal = bind_slab_input::<f32>(
                        &mut bind,
                        "rscal",
                        in_slab,
                        offs.rscal,
                        &[b, n_scalars],
                    )?;
                }
                dev.v1 = bind_slab_output::<f32>(&mut bind, "v1", out_slab, offs.v1, &[b])?;
                dev.h = bind_slab_output::<f16>(
                    &mut bind,
                    "h",
                    out_slab,
                    offs.h,
                    &[b, c, MAPN, MAPN],
                )?;
            }
            let mut g = Graph {
                rows: b,
                kids: 0,
                trunks: 0,
                sess,
                bind,
                dev,
                in_slab,
                out_slab,
                offs,
                _keep: keep,
            };
            // The first runs are regular; capture happens on a later one.
            for _ in 0..3 {
                g.run(true)?;
            }
            g1.push(g);
        }
        let mut g2 = Vec::new();
        for &(b, t) in &b2 {
            let sess = s2_iter.next().expect("tier-2 bucket session");
            let has_energy = sess.outputs().iter().any(|o| o.name() == "energy");
            let (offs, in_bytes, out_bytes) = t2_slab_layout_ext(
                b,
                t,
                n_scalars,
                arb_roster,
                arb_folded,
                arb_compact,
                has_energy,
            );
            let in_slab_alloc = DeviceSlab::new(&alloc, in_bytes)?;
            let out_slab_alloc = DeviceSlab::new(&alloc, out_bytes)?;
            let in_slab = in_slab_alloc.desc();
            let out_slab = out_slab_alloc.desc();
            // Declare `keep` BEFORE `bind` so early `?` returns drop `bind`
            // before freeing the backing slabs and any per-bucket `hs` tensors.
            let mut keep = Vec::with_capacity(8);
            keep.push(in_slab_alloc.tensor.into_dyn());
            keep.push(out_slab_alloc.tensor.into_dyn());
            let mut bind = sess.create_binding().map_err(e)?;
            let mut dev = GraphDev::default();
            let hs_input_name = if arb_roster && arb_folded {
                "yh_base"
            } else {
                "hs"
            };
            let trunks_cap = if let Some((ref sh_buf, _)) = shared_pair {
                bind.bind_input(hs_input_name, &sh_buf.tensor).map_err(e)?;
                dev.hs = sh_buf.dev_ptr;
                match sh_buf.arb.as_ref() {
                    Some(SharedHsArb::FoldedCompact {
                        ut0_pack_ptr,
                        ut0_pack,
                    }) => {
                        bind.bind_input("ut0_pack", ut0_pack).map_err(e)?;
                        dev.ut0_pack = *ut0_pack_ptr;
                    }
                    Some(SharedHsArb::Folded {
                        ufinal48_ptr,
                        ureinf48_ptr,
                        utbl16_ptr,
                        uslot_fc_ptr,
                        ustat_b_ptr,
                        ufinal48,
                        ureinf48,
                        utbl16,
                        uslot_fc,
                        ustat_b,
                    }) => {
                        bind.bind_input("ufinal48", ufinal48).map_err(e)?;
                        bind.bind_input("ureinf48", ureinf48).map_err(e)?;
                        bind.bind_input("utbl16", utbl16).map_err(e)?;
                        bind.bind_input("uslot_fc", uslot_fc).map_err(e)?;
                        bind.bind_input("ustat_b", ustat_b).map_err(e)?;
                        dev.ufinal48 = *ufinal48_ptr;
                        dev.ureinf48 = *ureinf48_ptr;
                        dev.utbl16 = *utbl16_ptr;
                        dev.uslot_fc = *uslot_fc_ptr;
                        dev.ustat_b = *ustat_b_ptr;
                    }
                    Some(SharedHsArb::Legacy {
                        uboard_ptr,
                        uterr_ptr,
                        utbl_ptr,
                        ut0_ctx_ptr,
                        ut0_slot_ptr,
                        unecro_ptr,
                        uboard,
                        uterr,
                        utbl,
                        ut0_ctx,
                        ut0_slot,
                        unecro,
                    }) => {
                        bind.bind_input("uboard", uboard).map_err(e)?;
                        bind.bind_input("uterr", uterr).map_err(e)?;
                        bind.bind_input("utbl", utbl).map_err(e)?;
                        bind.bind_input("ut0_ctx", ut0_ctx).map_err(e)?;
                        bind.bind_input("ut0_slot", ut0_slot).map_err(e)?;
                        dev.uboard = *uboard_ptr;
                        dev.uterr = *uterr_ptr;
                        dev.utbl = *utbl_ptr;
                        dev.ut0_ctx = *ut0_ctx_ptr;
                        dev.ut0_slot = *ut0_slot_ptr;
                        if let (Some(np), Some(nt)) = (unecro_ptr, unecro) {
                            bind.bind_input("unecro", nt).map_err(e)?;
                            dev.unecro = *np;
                        }
                    }
                    None => {}
                }
                sh_buf.cap
            } else {
                let mut hs = Tensor::<f16>::new(&alloc, [b, c, MAPN, MAPN]).map_err(e)?;
                let hs_ptr = hs.data_ptr_mut() as usize;
                cuda.h2d(hs_ptr, &vec![f16::ZERO; b * hw])?;
                bind.bind_input(hs_input_name, &hs).map_err(e)?;
                keep.push(hs.into_dyn());
                dev.hs = hs_ptr;
                if arb_roster && arb_compact {
                    let pack_dim = ut0_pack_len_for(c, d_unit);
                    let mut ut0_pack = Tensor::<f16>::new(&alloc, [b, pack_dim]).map_err(e)?;
                    dev.ut0_pack = ut0_pack.data_ptr_mut() as usize;
                    cuda.h2d(dev.ut0_pack, &vec![f16::ZERO; b * pack_dim])?;
                    bind.bind_input("ut0_pack", &ut0_pack).map_err(e)?;
                    keep.push(ut0_pack.into_dyn());
                } else if arb_roster && arb_folded {
                    let d_pad = d_unit_pad_for(d_unit);
                    let mut ufinal48 =
                        Tensor::<f16>::new(&alloc, [b, ARB_FINAL_LUT_ROWS, c]).map_err(e)?;
                    let mut ureinf48 =
                        Tensor::<f16>::new(&alloc, [b, ARB_REINF_LUT_ROWS, c]).map_err(e)?;
                    let mut utbl16 =
                        Tensor::<f16>::new(&alloc, [b, MAX_ROSTER_SLOTS, d_pad]).map_err(e)?;
                    let mut uslot_fc =
                        Tensor::<f16>::new(&alloc, [b, MAX_ROSTER_SLOTS, T0_SLOT_DIM])
                            .map_err(e)?;
                    let mut ustat_b =
                        Tensor::<f16>::new(&alloc, [b, MAX_ROSTER_SLOTS, 2]).map_err(e)?;
                    dev.ufinal48 = ufinal48.data_ptr_mut() as usize;
                    dev.ureinf48 = ureinf48.data_ptr_mut() as usize;
                    dev.utbl16 = utbl16.data_ptr_mut() as usize;
                    dev.uslot_fc = uslot_fc.data_ptr_mut() as usize;
                    dev.ustat_b = ustat_b.data_ptr_mut() as usize;
                    cuda.h2d(dev.ufinal48, &vec![f16::ZERO; b * ARB_FINAL_LUT_ROWS * c])?;
                    cuda.h2d(dev.ureinf48, &vec![f16::ZERO; b * ARB_REINF_LUT_ROWS * c])?;
                    cuda.h2d(dev.utbl16, &vec![f16::ZERO; b * MAX_ROSTER_SLOTS * d_pad])?;
                    cuda.h2d(
                        dev.uslot_fc,
                        &vec![f16::ZERO; b * MAX_ROSTER_SLOTS * T0_SLOT_DIM],
                    )?;
                    cuda.h2d(dev.ustat_b, &vec![f16::ZERO; b * MAX_ROSTER_SLOTS * 2])?;
                    bind.bind_input("ufinal48", &ufinal48).map_err(e)?;
                    bind.bind_input("ureinf48", &ureinf48).map_err(e)?;
                    bind.bind_input("utbl16", &utbl16).map_err(e)?;
                    bind.bind_input("uslot_fc", &uslot_fc).map_err(e)?;
                    bind.bind_input("ustat_b", &ustat_b).map_err(e)?;
                    keep.push(ufinal48.into_dyn());
                    keep.push(ureinf48.into_dyn());
                    keep.push(utbl16.into_dyn());
                    keep.push(uslot_fc.into_dyn());
                    keep.push(ustat_b.into_dyn());
                } else if arb_roster {
                    let mut uboard = Tensor::<i32>::new(&alloc, [b, CELLS]).map_err(e)?;
                    let mut uterr = Tensor::<i32>::new(&alloc, [b, CELLS]).map_err(e)?;
                    let mut utbl =
                        Tensor::<f32>::new(&alloc, [b, MAX_ROSTER_SLOTS, d_unit]).map_err(e)?;
                    let mut ut0_ctx = Tensor::<f32>::new(&alloc, [b, T0_CTX_DIM]).map_err(e)?;
                    let mut ut0_slot =
                        Tensor::<f32>::new(&alloc, [b, MAX_ROSTER_SLOTS, T0_SLOT_DIM])
                            .map_err(e)?;
                    dev.uboard = uboard.data_ptr_mut() as usize;
                    dev.uterr = uterr.data_ptr_mut() as usize;
                    dev.utbl = utbl.data_ptr_mut() as usize;
                    dev.ut0_ctx = ut0_ctx.data_ptr_mut() as usize;
                    dev.ut0_slot = ut0_slot.data_ptr_mut() as usize;
                    cuda.h2d(dev.uboard, &vec![0i32; b * CELLS])?;
                    cuda.h2d(dev.uterr, &vec![0i32; b * CELLS])?;
                    cuda.h2d(dev.utbl, &vec![0f32; b * MAX_ROSTER_SLOTS * d_unit])?;
                    cuda.h2d(dev.ut0_ctx, &vec![0f32; b * T0_CTX_DIM])?;
                    cuda.h2d(dev.ut0_slot, &vec![0f32; b * MAX_ROSTER_SLOTS * T0_SLOT_DIM])?;
                    bind.bind_input("uboard", &uboard).map_err(e)?;
                    bind.bind_input("uterr", &uterr).map_err(e)?;
                    bind.bind_input("utbl", &utbl).map_err(e)?;
                    bind.bind_input("ut0_ctx", &ut0_ctx).map_err(e)?;
                    bind.bind_input("ut0_slot", &ut0_slot).map_err(e)?;
                    keep.push(uboard.into_dyn());
                    keep.push(uterr.into_dyn());
                    keep.push(utbl.into_dyn());
                    keep.push(ut0_ctx.into_dyn());
                    keep.push(ut0_slot.into_dyn());
                    if per_side_necro {
                        let mut unecro = Tensor::<f32>::new(&alloc, [b, 2, d_unit]).map_err(e)?;
                        dev.unecro = unecro.data_ptr_mut() as usize;
                        cuda.h2d(dev.unecro, &vec![0f32; b * 2 * d_unit])?;
                        bind.bind_input("unecro", &unecro).map_err(e)?;
                        keep.push(unecro.into_dyn());
                    }
                }
                b
            };
            // Initialize the entire dynamic input slab once on device.
            if arb_roster {
                let init = vec![0u8; in_slab.bytes];
                cuda.h2d(in_slab.dev_ptr, &init)?;
            } else {
                let mut init = vec![0i32; in_slab.bytes / size_of::<i32>()];
                let nidx_start = offs.nidx / size_of::<i32>();
                init[nidx_start..nidx_start + b * MAX_ACTIVE].fill(pad);
                cuda.h2d(in_slab.dev_ptr, &init)?;
            }
            cuda.sync()?;
            // SAFETY: `keep` owns `in_slab_alloc` and `out_slab_alloc`, and
            // outlives `bind` both on early error return and in `Graph` field drop order.
            unsafe {
                dev.hidx = bind_slab_input::<i32>(&mut bind, "hidx", in_slab, offs.hidx, &[b])?;
                if arb_roster && arb_compact {
                    dev.nfinal = bind_slab_input::<u8>(
                        &mut bind,
                        "nfinal",
                        in_slab,
                        offs.nfinal,
                        &[b, CELLS],
                    )?;
                    dev.nflags = bind_slab_input::<u8>(
                        &mut bind,
                        "nflags",
                        in_slab,
                        offs.nflags,
                        &[b, CELLS],
                    )?;
                    dev.nreinf = bind_slab_input::<u8>(
                        &mut bind,
                        "nreinf",
                        in_slab,
                        offs.nreinf,
                        &[b, MAX_ROSTER_SLOTS, 2],
                    )?;
                    dev.nscal = bind_slab_input::<f16>(
                        &mut bind,
                        "nscal",
                        in_slab,
                        offs.nscal,
                        &[b, n_scalars],
                    )?;
                    if is_spells_model(n_scalars) {
                        dev.nspell = bind_slab_input::<u8>(
                            &mut bind,
                            "nspell",
                            in_slab,
                            offs.nspell,
                            &[b, RSPELL_CHANNELS, NUM_SPELLS],
                        )?;
                        dev.ndur = bind_slab_input::<u8>(
                            &mut bind,
                            "ndur",
                            in_slab,
                            offs.ndur,
                            &[b, CELLS, RDUR_CHANNELS],
                        )?;
                    }
                    dev.k_pack =
                        bind_slab_input::<i32>(&mut bind, "k_pack", in_slab, offs.k_pack, &[t])?;
                } else {
                    if arb_roster {
                        dev.nfinal = bind_slab_input::<i32>(
                            &mut bind,
                            "nfinal",
                            in_slab,
                            offs.nfinal,
                            &[b, CELLS],
                        )?;
                        dev.nflags = bind_slab_input::<i32>(
                            &mut bind,
                            "nflags",
                            in_slab,
                            offs.nflags,
                            &[b, CELLS],
                        )?;
                        dev.nreinf = bind_slab_input::<f32>(
                            &mut bind,
                            "nreinf",
                            in_slab,
                            offs.nreinf,
                            &[b, MAX_ROSTER_SLOTS, 2],
                        )?;
                        dev.nscal = bind_slab_input::<f32>(
                            &mut bind,
                            "nscal",
                            in_slab,
                            offs.nscal,
                            &[b, n_scalars],
                        )?;
                    } else {
                        dev.nidx = bind_slab_input::<i32>(
                            &mut bind,
                            "nidx",
                            in_slab,
                            offs.nidx,
                            &[b, MAX_ACTIVE],
                        )?;
                        dev.nscal = bind_slab_input::<f32>(
                            &mut bind,
                            "nscal",
                            in_slab,
                            offs.nscal,
                            &[b, n_scalars],
                        )?;
                    }
                    if arb_roster && arb_folded {
                        dev.k_slot =
                            bind_slab_input::<i32>(&mut bind, "k_slot", in_slab, offs.k_slot, &[t])?;
                        dev.k_src =
                            bind_slab_input::<i32>(&mut bind, "k_src", in_slab, offs.k_src, &[t])?;
                        dev.k_dst =
                            bind_slab_input::<i32>(&mut bind, "k_dst", in_slab, offs.k_dst, &[t])?;
                        dev.k_mv_scale = bind_slab_input::<f32>(
                            &mut bind,
                            "k_mv_scale",
                            in_slab,
                            offs.k_mv_scale,
                            &[t],
                        )?;
                        dev.k_sp_idx = bind_slab_input::<i32>(
                            &mut bind,
                            "k_sp_idx",
                            in_slab,
                            offs.k_sp_idx,
                            &[t],
                        )?;
                        dev.k_sp_mask = bind_slab_input::<f32>(
                            &mut bind,
                            "k_sp_mask",
                            in_slab,
                            offs.k_sp_mask,
                            &[t],
                        )?;
                    } else {
                        dev.kid = bind_slab_input::<i32>(&mut bind, "kid", in_slab, offs.kid, &[t])?;
                    }
                }
                dev.v2 = bind_slab_output::<f32>(&mut bind, "v2", out_slab, offs.v2, &[b])?;
                dev.energy = match offs.energy {
                    Some(en_off) => Some(bind_slab_output::<f32>(
                        &mut bind,
                        "energy",
                        out_slab,
                        en_off,
                        &[b],
                    )?),
                    None => None,
                };
                if let Some(lv_off) = offs.kid_lv {
                    dev.kid_lv = Some(bind_slab_output::<f16>(
                        &mut bind,
                        "kid_lv",
                        out_slab,
                        lv_off,
                        &[t, 2],
                    )?);
                } else {
                    dev.logit =
                        bind_slab_output::<f32>(&mut bind, "logit", out_slab, offs.logit, &[t])?;
                    dev.value =
                        bind_slab_output::<f32>(&mut bind, "value", out_slab, offs.value, &[t])?;
                }
            }
            let mut g = Graph {
                rows: b,
                kids: t,
                trunks: trunks_cap,
                sess,
                bind,
                dev,
                in_slab,
                out_slab,
                offs,
                _keep: keep,
            };
            for _ in 0..3 {
                g.run(true)?;
            }
            g2.push(g);
        }
        let mut g2e = Vec::new();
        for &b in &b2e {
            let sess = s2e_iter.next().expect("tier-2 energy bucket session");
            let (offs, in_bytes, out_bytes) = t2e_slab_layout(b, n_scalars);
            let in_slab_alloc = DeviceSlab::new(&alloc, in_bytes)?;
            let out_slab_alloc = DeviceSlab::new(&alloc, out_bytes)?;
            let in_slab = in_slab_alloc.desc();
            let out_slab = out_slab_alloc.desc();
            let mut keep = Vec::with_capacity(4);
            keep.push(in_slab_alloc.tensor.into_dyn());
            keep.push(out_slab_alloc.tensor.into_dyn());
            let mut bind = sess.create_binding().map_err(e)?;
            let mut dev = GraphDev::default();
            let trunks_cap = if let Some((ref sh_buf, _)) = shared_pair {
                bind.bind_input("yh_base", &sh_buf.tensor).map_err(e)?;
                dev.hs = sh_buf.dev_ptr;
                if let Some(SharedHsArb::FoldedCompact {
                    ut0_pack_ptr,
                    ut0_pack,
                }) = sh_buf.arb.as_ref()
                {
                    bind.bind_input("ut0_pack", ut0_pack).map_err(e)?;
                    dev.ut0_pack = *ut0_pack_ptr;
                } else {
                    return Err(anyhow!(
                        "tier2_energy.onnx requires FoldedCompact SharedHsArb"
                    ));
                }
                sh_buf.cap
            } else {
                let pack_dim = ut0_pack_len_for(c, d_unit);
                let mut hs = Tensor::<f16>::new(&alloc, [b, c, MAPN, MAPN]).map_err(e)?;
                let mut ut0_pack = Tensor::<f16>::new(&alloc, [b, pack_dim]).map_err(e)?;
                dev.hs = hs.data_ptr_mut() as usize;
                dev.ut0_pack = ut0_pack.data_ptr_mut() as usize;
                cuda.h2d(dev.hs, &vec![f16::ZERO; b * hw])?;
                cuda.h2d(dev.ut0_pack, &vec![f16::ZERO; b * pack_dim])?;
                bind.bind_input("yh_base", &hs).map_err(e)?;
                bind.bind_input("ut0_pack", &ut0_pack).map_err(e)?;
                keep.push(hs.into_dyn());
                keep.push(ut0_pack.into_dyn());
                b
            };
            let init = vec![0u8; in_slab.bytes];
            cuda.h2d(in_slab.dev_ptr, &init)?;
            cuda.sync()?;
            // SAFETY: `keep` owns `in_slab_alloc` and `out_slab_alloc` and outlives `bind`.
            unsafe {
                dev.hidx = bind_slab_input::<i32>(&mut bind, "hidx", in_slab, offs.hidx, &[b])?;
                dev.nfinal =
                    bind_slab_input::<u8>(&mut bind, "nfinal", in_slab, offs.nfinal, &[b, CELLS])?;
                dev.nflags =
                    bind_slab_input::<u8>(&mut bind, "nflags", in_slab, offs.nflags, &[b, CELLS])?;
                dev.nreinf = bind_slab_input::<u8>(
                    &mut bind,
                    "nreinf",
                    in_slab,
                    offs.nreinf,
                    &[b, MAX_ROSTER_SLOTS, 2],
                )?;
                dev.nscal = bind_slab_input::<f16>(
                    &mut bind,
                    "nscal",
                    in_slab,
                    offs.nscal,
                    &[b, n_scalars],
                )?;
                if is_spells_model(n_scalars) {
                    dev.nspell = bind_slab_input::<u8>(
                        &mut bind,
                        "nspell",
                        in_slab,
                        offs.nspell,
                        &[b, RSPELL_CHANNELS, NUM_SPELLS],
                    )?;
                    dev.ndur = bind_slab_input::<u8>(
                        &mut bind,
                        "ndur",
                        in_slab,
                        offs.ndur,
                        &[b, CELLS, RDUR_CHANNELS],
                    )?;
                }
                dev.v2 = bind_slab_output::<f32>(&mut bind, "v2", out_slab, offs.v2, &[b])?;
                dev.energy = Some(bind_slab_output::<f32>(
                    &mut bind,
                    "energy",
                    out_slab,
                    offs.energy.expect("t2e energy offset"),
                    &[b],
                )?);
            }
            let mut g = Graph {
                rows: b,
                kids: 0,
                trunks: trunks_cap,
                sess,
                bind,
                dev,
                in_slab,
                out_slab,
                offs,
                _keep: keep,
            };
            for _ in 0..3 {
                g.run(true)?;
            }
            g2e.push(g);
        }
        g1.sort_by_key(|g| g.rows);
        g2.sort_by_key(|g| (g.rows, g.kids));
        g2e.sort_by_key(|g| g.rows);
        let g1_rows = g1.iter().map(|g| g.rows).collect();
        let g2e_rows = g2e.iter().map(|g| g.rows).collect();
        let (shared_hs, hs_cache) = match &shared_pair {
            Some((buf, cache)) => (Some(buf.clone()), Some(cache.clone())),
            None => (None, None),
        };
        Ok((
            Graphs {
                cuda,
                g1,
                g1_rows,
                g2,
                g2e,
                g2e_rows,
                hs_cache,
                hs_batch: HsBatch::default(),
                c,
                n_scalars,
                pad,
                arb_folded,
                arb_compact,
                per_side_necro,
                d_unit,
                shared_hs,
                _alloc: alloc,
            },
            shared_pair,
        ))
    }

    /// Release any host `Trunk` Arcs held by the shared GPU `hs` cache when
    /// the last runner tears down (safe against concurrent sibling teardown).
    fn clear_hs_cache(&mut self) {
        if let Some(hc) = self.hs_cache.take() {
            if let Ok(mu) = Arc::try_unwrap(hc) {
                mu.into_inner().unwrap_or_else(|p| p.into_inner()).clear();
            }
        }
    }

    #[inline]
    fn has_hs_cache(&self) -> bool {
        self.hs_cache.is_some()
    }

    /// Queue coalesced device-to-device copies of `d2d_slots.len()` contiguous Tier-1
    /// `h` rows from `src_h_base` into `dst_hs_base` at the assigned `HsCache` slot indices.
    fn d2d_h_runs(
        cu: &Cuda,
        d2d_slots: &[u32],
        dst_hs_base: usize,
        src_h_base: usize,
        hw: usize,
    ) -> Result<()> {
        let row_bytes = hw * size_of::<f16>();
        let mut i = 0usize;
        while i < d2d_slots.len() {
            let s0 = d2d_slots[i] as usize;
            let mut j = i + 1;
            while j < d2d_slots.len() && d2d_slots[j] as usize == s0 + (j - i) {
                j += 1;
            }
            cu.d2d(
                dst_hs_base + s0 * row_bytes,
                src_h_base + i * row_bytes,
                (j - i) * row_bytes,
            )?;
            i = j;
        }
        Ok(())
    }

    /// Copy `v1[0..take]` and `h[0..h_take]` from `g`'s output slab while queueing
    /// GPU-direct D2D copies of `h[0..d2d_slots.len()]` into `shared_hs_ptr` on the same
    /// CUDA stream before ONE `sync()`, then materialize `Trunk`s directly from `pin_out`
    /// into `out_h` (skipping the intermediate `out_h_flat` copy).
    #[allow(clippy::too_many_arguments)]
    fn copy_tier1_outputs_with_d2d(
        cu: &Cuda,
        g: &Graph,
        take: usize,
        h_take: usize,
        hw: usize,
        shared_hs_ptr: usize,
        d2d_slots: &[u32],
        out_v1: &mut [f32],
        out_h: &mut Vec<Trunk>,
        t1_h: &mut Vec<f16>,
    ) -> Result<()> {
        debug_assert_eq!(out_v1.len(), take);
        debug_assert!(d2d_slots.len() <= h_take);
        if !d2d_slots.is_empty() {
            Self::d2d_h_runs(cu, d2d_slots, shared_hs_ptr, g.dev.h, hw)?;
        }
        let d2h_bytes = if h_take > 0 {
            g.offs.h + h_take * hw * size_of::<f16>()
        } else {
            g.offs.v1 + take * size_of::<f32>()
        };
        if let Some(pin_off) = cu.d2h_pin_bytes(g.out_slab.dev_ptr, d2h_bytes)? {
            cu.sync()?;
            cu.read_from_pin(pin_off, g.offs.v1, out_v1);
            if h_take > 0 {
                cu.read_trunks_from_pin(pin_off + g.offs.h, h_take, hw, out_h);
            }
            return Ok(());
        }
        cu.d2h(out_v1, g.dev.v1)?;
        let h_pin_off = if h_take > 0 {
            let p = cu.d2h_pin_f16(g.dev.h, h_take * hw)?;
            if p.is_none() {
                ensure_len(t1_h, h_take * hw, f16::ZERO);
                cu.d2h(&mut t1_h[..h_take * hw], g.dev.h)?;
            }
            p
        } else {
            None
        };
        cu.sync()?;
        if h_take > 0 {
            if let Some(pin_off) = h_pin_off {
                cu.read_trunks_from_pin(pin_off, h_take, hw, out_h);
            } else {
                out_h.extend(t1_h[..h_take * hw].chunks(hw).map(Trunk::from));
            }
        }
        Ok(())
    }

    /// Copy `v1[0..take]` and (when `h_take > 0`) `h[0..h_take]` from `g`'s
    /// output slab in ONE `cudaMemcpyAsync` + `sync` into flat `out_h_flat`
    /// (zero per-trunk `Arc` heap allocations on the GPU runner thread; workers
    /// materialize `Trunk`s in parallel during `unpack`).
    #[allow(clippy::too_many_arguments)]
    fn copy_tier1_outputs(
        cu: &Cuda,
        g: &Graph,
        take: usize,
        h_take: usize,
        hw: usize,
        out_v1: &mut [f32],
        out_h_flat: &mut Vec<f16>,
        t1_h: &mut Vec<f16>,
    ) -> Result<()> {
        debug_assert_eq!(out_v1.len(), take);
        let d2h_bytes = if h_take > 0 {
            g.offs.h + h_take * hw * size_of::<f16>()
        } else {
            g.offs.v1 + take * size_of::<f32>()
        };
        if let Some(pin_off) = cu.d2h_pin_bytes(g.out_slab.dev_ptr, d2h_bytes)? {
            cu.sync()?;
            cu.read_from_pin(pin_off, g.offs.v1, out_v1);
            if h_take > 0 {
                cu.append_f16_from_pin(pin_off, g.offs.h, h_take * hw, out_h_flat);
            }
            return Ok(());
        }
        cu.d2h(out_v1, g.dev.v1)?;
        let h_pin_off = if h_take > 0 {
            let p = cu.d2h_pin_f16(g.dev.h, h_take * hw)?;
            if p.is_none() {
                ensure_len(t1_h, h_take * hw, f16::ZERO);
                cu.d2h(&mut t1_h[..h_take * hw], g.dev.h)?;
            }
            p
        } else {
            None
        };
        cu.sync()?;
        if h_take > 0 {
            if let Some(pin_off) = h_pin_off {
                cu.append_f16_from_pin(pin_off, 0, h_take * hw, out_h_flat);
            } else {
                out_h_flat.extend_from_slice(&t1_h[..h_take * hw]);
            }
        }
        Ok(())
    }

    /// Copy `out_v2`, optional `out_energy`, and legacy `f32` `logit`/`value` outputs from
    /// `g`'s output slab in ONE `cudaMemcpyAsync` + `sync`.
    fn copy_tier2_outputs(
        cu: &Cuda,
        g: &Graph,
        out_logit: &mut [f32],
        out_value: &mut [f32],
        out_v2: &mut [f32],
        out_energy: &mut [f32],
    ) -> Result<()> {
        debug_assert_eq!(out_logit.len(), out_value.len());
        debug_assert_eq!(out_v2.len(), out_energy.len());
        debug_assert!(g.offs.kid_lv.is_none());
        let n_kids = out_value.len();
        let d2h_bytes = if n_kids > 0 {
            g.offs.value + size_of_val(out_value)
        } else if let Some(en_off) = g.offs.energy {
            en_off + size_of_val(out_energy)
        } else {
            g.offs.v2 + size_of_val(out_v2)
        };
        if let Some(pin_off) = cu.d2h_pin_bytes(g.out_slab.dev_ptr, d2h_bytes)? {
            cu.sync()?;
            cu.read_from_pin(pin_off, g.offs.v2, out_v2);
            match g.offs.energy {
                Some(en_off) => cu.read_from_pin(pin_off, en_off, out_energy),
                None => out_energy.fill(f32::NAN),
            }
            cu.read_from_pin(pin_off, g.offs.logit, out_logit);
            cu.read_from_pin(pin_off, g.offs.value, out_value);
            return Ok(());
        }
        cu.d2h(out_logit, g.dev.logit)?;
        cu.d2h(out_value, g.dev.value)?;
        cu.d2h(out_v2, g.dev.v2)?;
        match g.dev.energy {
            Some(p) => {
                cu.d2h(out_energy, p)?;
            }
            None => {
                out_energy.fill(f32::NAN);
            }
        }
        cu.sync()
    }

    /// Copy compact `out_v2`, optional `out_energy`, and raw `f16` `[n_kids, 2]` `kid_lv`
    /// directly from `g`'s output slab in ONE `cudaMemcpyAsync` + `sync`, appending raw `f16`
    /// pairs into `out_kid_lv` (zero zero-fill, zero `f16 -> f32` conversion on the runner;
    /// workers unpack `f16 -> f32` in parallel during `unpack_from_outs`).
    fn copy_tier2_outputs_compact(
        cu: &Cuda,
        g: &Graph,
        n_kids: usize,
        out_v2: &mut [f32],
        out_energy: &mut [f32],
        out_kid_lv: &mut Vec<f16>,
        t2_kid_lv: &mut Vec<f16>,
    ) -> Result<()> {
        debug_assert_eq!(out_v2.len(), out_energy.len());
        let lv_off = g
            .offs
            .kid_lv
            .expect("compact tier2 graph missing kid_lv offset");
        let d2h_bytes = if n_kids > 0 {
            lv_off + n_kids * 2 * size_of::<f16>()
        } else if let Some(en_off) = g.offs.energy {
            en_off + size_of_val(out_energy)
        } else {
            g.offs.v2 + size_of_val(out_v2)
        };
        if let Some(pin_off) = cu.d2h_pin_bytes(g.out_slab.dev_ptr, d2h_bytes)? {
            cu.sync()?;
            cu.read_from_pin(pin_off, g.offs.v2, out_v2);
            match g.offs.energy {
                Some(en_off) => cu.read_from_pin(pin_off, en_off, out_energy),
                None => out_energy.fill(f32::NAN),
            }
            if n_kids > 0 {
                cu.append_f16_from_pin(pin_off, lv_off, n_kids * 2, out_kid_lv);
            }
            return Ok(());
        }
        let lv_dev = g
            .dev
            .kid_lv
            .expect("compact tier2 graph missing kid_lv dev ptr");
        if n_kids > 0 {
            ensure_len(t2_kid_lv, n_kids * 2, f16::ZERO);
            cu.d2h(&mut t2_kid_lv[..n_kids * 2], lv_dev)?;
        }
        cu.d2h(out_v2, g.dev.v2)?;
        match g.dev.energy {
            Some(p) => {
                cu.d2h(out_energy, p)?;
            }
            None => {
                out_energy.fill(f32::NAN);
            }
        }
        cu.sync()?;
        if n_kids > 0 {
            out_kid_lv.extend_from_slice(&t2_kid_lv[..n_kids * 2]);
        }
        Ok(())
    }

    /// Copy `v2` and `energy` from a `tier2_energy.onnx` graph output slab in ONE `cudaMemcpyAsync` + `sync`.
    fn copy_tier2_energy_outputs(
        cu: &Cuda,
        g: &Graph,
        out_v2: &mut [f32],
        out_energy: &mut [f32],
    ) -> Result<()> {
        debug_assert_eq!(out_v2.len(), out_energy.len());
        let en_off = g.offs.energy.expect("t2e energy offset");
        let d2h_bytes = en_off + size_of_val(out_energy);
        if let Some(pin_off) = cu.d2h_pin_bytes(g.out_slab.dev_ptr, d2h_bytes)? {
            cu.sync()?;
            cu.read_from_pin(pin_off, g.offs.v2, out_v2);
            cu.read_from_pin(pin_off, en_off, out_energy);
            return Ok(());
        }
        cu.d2h(out_v2, g.dev.v2)?;
        cu.d2h(out_energy, g.dev.energy.expect("t2e energy dev ptr"))?;
        cu.sync()
    }

    /// Tier 1 over CUDA graphs: replays the smallest fitting bucket, or chunks
    /// across buckets when `n1` exceeds the largest bucket (zero plain `s1`
    /// fallbacks, bit-exact because tier 1 is strictly row-independent). Only
    /// copies `h` D2H for the leading `[0..n1_trunks)` rows (skipping D2H of
    /// `h` completely for value-only rows) and constructs [`Trunk`]s straight
    /// from `pin_out` when pinned staging is active. Returns the number of graph
    /// replays executed (`0` if `g1` is empty).
    #[allow(clippy::too_many_arguments)]
    fn tier1(
        &mut self,
        n1: usize,
        n1_trunks: usize,
        ridx: &[i32],
        rscal: &[f32],
        out_v1: &mut Vec<f32>,
        out_h_flat: &mut Vec<f16>,
        out_h: &mut Vec<Trunk>,
        t1_h: &mut Vec<f16>,
    ) -> Result<usize> {
        if pick_tier1_chunk(n1, &self.g1_rows).is_none() {
            return Ok(0);
        }
        let hw = self.c * CELLS;
        let n1_tr = n1_trunks.min(n1);
        out_v1.resize(n1, 0.0);
        let use_d2d =
            hs_d2d_on() && self.hs_cache.is_some() && self.shared_hs.is_some() && n1_tr > 0;
        if use_d2d {
            out_h.clear();
            if out_h.capacity() < n1_tr {
                out_h.reserve(n1_tr - out_h.len());
            }
        } else {
            let need_flat = n1_tr * hw;
            if need_flat > 0 && out_h_flat.capacity() < need_flat {
                out_h_flat.reserve(need_flat - out_h_flat.len());
            }
        }
        let one = one_stream();
        let mut off = 0usize;
        let mut replays = 0usize;
        while let Some((idx, take)) = pick_tier1_chunk(n1 - off, &self.g1_rows) {
            let g = &mut self.g1[idx];
            let ta = Instant::now();
            let b = g.rows;
            let ns = self.n_scalars;
            let ridx_s = &ridx[off * MAX_ACTIVE..(off + take) * MAX_ACTIVE];
            let rscal_s = &rscal[off * ns..(off + take) * ns];
            if let Some((pin_off, base)) = self.cuda.pin_in_reserve(g.in_slab.bytes) {
                // SAFETY: `base` points to `g.in_slab.bytes` writable 256B-aligned bytes in `pin_in`.
                unsafe {
                    pack_slab_i32_tail(base, g.offs.ridx, ridx_s, b * MAX_ACTIVE, self.pad);
                    pack_slab_zero_tail(base, g.offs.rscal, rscal_s, b * ns);
                }
                self.cuda
                    .h2d_commit_pin(g.in_slab.dev_ptr, pin_off, g.in_slab.bytes)?;
            } else {
                self.cuda.h2d(g.dev.ridx, ridx_s)?;
                self.cuda.h2d(g.dev.rscal, rscal_s)?;
            }
            if !one {
                self.cuda.sync()?;
            }
            let tb = Instant::now();
            g.run(!one)?;
            let tc = Instant::now();
            let h_take = tier1_chunk_h_take(n1_tr, off, take);
            if use_d2d && h_take > 0 {
                let hc_arc = self.hs_cache.as_ref().expect("hs_cache enabled");
                let sh_ptr = self.shared_hs.as_ref().expect("shared_hs enabled").dev_ptr;
                let d2d_slots = &mut self.hs_batch.d2d_slots;
                {
                    let mut hc = hc_arc.lock().unwrap_or_else(|p| p.into_inner());
                    hc.acquire_d2d(h_take, d2d_slots);
                }
                let h_start = out_h.len();
                let res = Self::copy_tier1_outputs_with_d2d(
                    &self.cuda,
                    g,
                    take,
                    h_take,
                    hw,
                    sh_ptr,
                    d2d_slots,
                    &mut out_v1[off..off + take],
                    out_h,
                    t1_h,
                );
                let ok = res.is_ok();
                let d2d_n = d2d_slots.len();
                {
                    let mut hc = hc_arc.lock().unwrap_or_else(|p| p.into_inner());
                    hc.release_d2d(d2d_slots, &out_h[h_start..], None, true, ok);
                }
                d2d_slots.clear();
                if ok && d2d_n > 0 {
                    HS_D2D_STATS[0].fetch_add(d2d_n as u64, Relaxed);
                }
                res?;
            } else {
                Self::copy_tier1_outputs(
                    &self.cuda,
                    g,
                    take,
                    h_take,
                    hw,
                    &mut out_v1[off..off + take],
                    out_h_flat,
                    t1_h,
                )?;
            }
            GRAPH_PROF[0].fetch_add((tb - ta).as_nanos() as u64, Relaxed);
            GRAPH_PROF[1].fetch_add((tc - tb).as_nanos() as u64, Relaxed);
            GRAPH_PROF[2].fetch_add(tc.elapsed().as_nanos() as u64, Relaxed);
            off += take;
            replays += 1;
        }
        Ok(replays)
    }

    /// Whether a single tier-2 graph bucket fits `(n2, t)` when using the shared
    /// `hs` cache (where `g.trunks == hs_cache.cap >= g.rows >= n2 >= nh`).
    fn fits_single_tier2_cached(&self, n2: usize, t: usize) -> bool {
        self.g2.iter().any(|g| g.rows >= n2 && g.kids >= t)
    }

    /// End index of the maximal contiguous-slot run in sorted `ups` starting at `start`.
    #[inline]
    fn slot_run_end(ups: &[(u32, u32)], start: usize) -> usize {
        let s0 = ups[start].0 as usize;
        let mut j = start + 1;
        while j < ups.len() && ups[j].0 as usize == s0 + (j - start) {
            j += 1;
        }
        j
    }

    /// Upload `f16` slices for sorted `(slot, pos)` cache misses into `dev_base`,
    /// coalescing contiguous GPU slots into single `h2d_gather_f16` transfers
    /// (zero DMA when `ups` is empty, falling back to per-slot `h2d` if `pin_in`
    /// is disabled or full).
    fn upload_f16_runs<'a, F>(
        cu: &Cuda,
        ups: &[(u32, u32)],
        dev_base: usize,
        elems: usize,
        get: F,
    ) -> Result<()>
    where
        F: Fn(usize) -> &'a [f16],
    {
        let slot_bytes = elems * size_of::<f16>();
        let mut i = 0usize;
        while i < ups.len() {
            let s0 = ups[i].0 as usize;
            let j = Self::slot_run_end(ups, i);
            let run_len = j - i;
            let dst = dev_base + s0 * slot_bytes;
            let slices = ups[i..j].iter().map(|&(_, pos)| get(pos as usize));
            if !cu.h2d_gather_f16(dst, run_len, elems, slices)? {
                for &(slot, pos) in &ups[i..j] {
                    cu.h2d(dev_base + (slot as usize) * slot_bytes, get(pos as usize))?;
                }
            }
            i = j;
        }
        Ok(())
    }

    /// Upload only the cache-miss trunk slices recorded in `ups` into `dev_hs`,
    /// coalescing contiguous GPU slots into single `h2d_gather_f16` transfers
    /// (zero DMA when all trunks hit). Runs completely outside the `HsCache` lock.
    fn upload_hs_misses(
        cu: &Cuda,
        ups: &[(u32, u32)],
        dev_hs: usize,
        hw: usize,
        b: &Batch,
        t1_h: &[Trunk],
    ) -> Result<()> {
        Self::upload_f16_runs(cu, ups, dev_hs, hw, |pos| match &b.trunk[pos] {
            TrunkSrc::Given(x) => x,
            TrunkSrc::Row(r) => &t1_h[*r],
        })
    }

    /// Tier 2 on the smallest fitting bucket using the shared GPU `hs` cache,
    /// uploading only cache-miss trunks. Caller must have populated `scratch.kid`
    /// for `[r0..r1)`.
    fn tier2_cached(
        &mut self,
        b: &Batch,
        r0: usize,
        r1: usize,
        k0: usize,
        k1: usize,
        scratch: &mut RunScratch,
    ) -> Result<bool> {
        let cn = r1 - r0;
        let t = scratch.kid.len();
        let Some(g) = self
            .g2
            .iter_mut()
            .filter(|g| g.rows >= cn && g.kids >= t)
            .min_by_key(|g| t2_bucket_cost(g.rows, g.kids))
        else {
            return Ok(false);
        };
        let hc_arc = self.hs_cache.as_ref().expect("hs_cache enabled");
        let hb = &mut self.hs_batch;
        let cu = &self.cuda;
        let hw = self.c * CELLS;
        let ta = Instant::now();
        let (hits, n_up) = {
            let mut hc = hc_arc.lock().unwrap_or_else(|p| p.into_inner());
            hc.acquire(&b.trunk, None, &scratch.out_h, r0, r1, &mut scratch.hidx, hb)
        };
        HS_CACHE_STATS[0].fetch_add(cn as u64, Relaxed);
        HS_CACHE_STATS[1].fetch_add(hits as u64, Relaxed);
        HS_CACHE_STATS[2].fetch_add(n_up as u64, Relaxed);
        let n2 = b.n2();
        let real_kids = b.kids_flat.len();
        ensure_len(&mut scratch.out_logit, real_kids, 0.0);
        ensure_len(&mut scratch.out_value, real_kids, 0.0);
        ensure_len(&mut scratch.out_v2, n2, 0.0);
        ensure_len(&mut scratch.out_energy, n2, 0.0);
        let res = (|| -> Result<()> {
            if n_up > 0 {
                Self::upload_hs_misses(cu, &hb.uploads, g.dev.hs, hw, b, &scratch.out_h)?;
            }
            let ns = self.n_scalars;
            let pad = self.pad;
            Self::finish_tier2(
                cu,
                g,
                ta,
                ns,
                pad,
                &scratch.hidx,
                &b.nidx[r0 * MAX_ACTIVE..r1 * MAX_ACTIVE],
                &b.nscal[r0 * ns..r1 * ns],
                &scratch.kid,
                &mut scratch.out_logit[k0..k1],
                &mut scratch.out_value[k0..k1],
                &mut scratch.out_v2[r0..r1],
                &mut scratch.out_energy[r0..r1],
            )
        })();
        hc_arc
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .release(hb, res.is_ok());
        res?;
        Ok(true)
    }

    /// Chunk an oversized tier-2 batch across CUDA-graph buckets using the shared
    /// GPU `hs` cache (zero plain `s2` fallbacks).
    fn tier2_chunked_cached(&mut self, b: &Batch, scratch: &mut RunScratch) -> Result<usize> {
        let Some((max_rows, max_kids, max_trunks)) = self.max_tier2_limits() else {
            return Ok(0);
        };
        let Some(chunks) = plan_t2_chunks(b, max_rows, max_kids, max_trunks) else {
            return Ok(0);
        };
        if chunks.is_empty() {
            return Ok(0);
        }
        let mut replays = 0usize;
        for (r0, r1, k0, k1) in chunks {
            let _ = prepare_t2_kid(b, r0, r1, k0, scratch);
            let ok = self.tier2_cached(b, r0, r1, k0, k1, scratch)?;
            debug_assert!(ok, "chunk must fit max g2 bucket");
            replays += usize::from(ok);
        }
        Ok(replays)
    }

    /// Whether a single tier-2 graph bucket fits `(n2, t, nh)`.
    fn fits_single_tier2(&self, n2: usize, t: usize, nh: usize) -> bool {
        self.g2
            .iter()
            .any(|g| g.rows >= n2 && g.kids >= t && g.trunks >= nh)
    }

    /// Largest tier-2 graph bucket's `(rows, kids, trunks)` limits, if any.
    fn max_tier2_limits(&self) -> Option<(usize, usize, usize)> {
        self.g2
            .last()
            .filter(|g| g.rows > 0 && g.kids > 0 && g.trunks > 0)
            .map(|g| (g.rows, g.kids, g.trunks))
    }

    /// Whether a tier-2 call can gather distinct trunks directly into `pin_in`.
    fn can_tier2_direct(&self, n2: usize, t: usize, nh: usize, hw: usize) -> bool {
        let bytes = nh * hw * size_of::<f16>();
        self.cuda.pin_cap > 0
            && self.cuda.in_off.get() + bytes <= self.cuda.pin_cap
            && self.fits_single_tier2(n2, t, nh)
    }

    /// Tier 2 on the smallest bucket with room, gathering distinct trunks
    /// directly into `pin_in` (zero intermediate `h` copy).
    #[allow(clippy::too_many_arguments)]
    fn tier2_direct(
        &mut self,
        n2: usize,
        real_kids: usize,
        trunks: &[TrunkSrc],
        t1_h: &[Trunk],
        uniq_pos: &[u32],
        hidx: &[i32],
        nidx: &[i32],
        nscal: &[f32],
        kid: &[i32],
        out_logit: &mut Vec<f32>,
        out_value: &mut Vec<f32>,
        out_v2: &mut Vec<f32>,
        out_energy: &mut Vec<f32>,
    ) -> Result<bool> {
        let hw = self.c * CELLS;
        let nh = uniq_pos.len();
        let t = kid.len();
        let Some(g) = self
            .g2
            .iter_mut()
            .filter(|g| g.rows >= n2 && g.kids >= t && g.trunks >= nh)
            .min_by_key(|g| t2_bucket_cost(g.rows, g.kids))
        else {
            return Ok(false);
        };
        let cu = &self.cuda;
        let ta = Instant::now();
        let imgs = uniq_pos.iter().map(|&pos| -> &[f16] {
            match &trunks[pos as usize] {
                TrunkSrc::Given(x) => x,
                TrunkSrc::Row(i) => &t1_h[*i],
            }
        });
        if !cu.h2d_gather_f16(g.dev.hs, nh, hw, imgs)? {
            return Ok(false);
        }
        ensure_len(out_logit, real_kids, 0.0);
        ensure_len(out_value, real_kids, 0.0);
        ensure_len(out_v2, n2, 0.0);
        ensure_len(out_energy, n2, 0.0);
        Self::finish_tier2(
            cu,
            g,
            ta,
            self.n_scalars,
            self.pad,
            hidx,
            nidx,
            nscal,
            kid,
            &mut out_logit[..real_kids],
            &mut out_value[..real_kids],
            &mut out_v2[..n2],
            &mut out_energy[..n2],
        )?;
        Ok(true)
    }

    /// Tier 2 on the smallest bucket with room, if any, writing outputs into
    /// reusable scratch buffers.
    #[allow(clippy::too_many_arguments)]
    fn tier2(
        &mut self,
        n2: usize,
        real_kids: usize,
        hs: &[f16],
        hidx: &[i32],
        nidx: &[i32],
        nscal: &[f32],
        kid: &[i32],
        out_logit: &mut Vec<f32>,
        out_value: &mut Vec<f32>,
        out_v2: &mut Vec<f32>,
        out_energy: &mut Vec<f32>,
    ) -> Result<bool> {
        let hw = self.c * CELLS;
        let nh = hs.len() / hw;
        let t = kid.len();
        let Some(g) = self
            .g2
            .iter_mut()
            .filter(|g| g.rows >= n2 && g.kids >= t && g.trunks >= nh)
            .min_by_key(|g| t2_bucket_cost(g.rows, g.kids))
        else {
            return Ok(false);
        };
        let cu = &self.cuda;
        let ta = Instant::now();
        cu.h2d(g.dev.hs, hs)?;
        ensure_len(out_logit, real_kids, 0.0);
        ensure_len(out_value, real_kids, 0.0);
        ensure_len(out_v2, n2, 0.0);
        ensure_len(out_energy, n2, 0.0);
        Self::finish_tier2(
            cu,
            g,
            ta,
            self.n_scalars,
            self.pad,
            hidx,
            nidx,
            nscal,
            kid,
            &mut out_logit[..real_kids],
            &mut out_value[..real_kids],
            &mut out_v2[..n2],
            &mut out_energy[..n2],
        )?;
        Ok(true)
    }

    /// Chunk an oversized tier-2 batch across CUDA-graph buckets so calls
    /// exceeding the largest bucket still stay on non-blocking CUDA graphs
    /// without triggering lazy plain `s2` compilation. Returns the number of
    /// graph replays executed (`0` without mutating `scratch` if any single row
    /// exceeds the largest bucket).
    fn tier2_chunked(&mut self, b: &Batch, scratch: &mut RunScratch) -> Result<usize> {
        let Some((max_rows, max_kids, max_trunks)) = self.max_tier2_limits() else {
            return Ok(0);
        };
        let Some(chunks) = plan_t2_chunks(b, max_rows, max_kids, max_trunks) else {
            return Ok(0);
        };
        if chunks.is_empty() {
            return Ok(0);
        }
        let n2 = b.n2();
        let real_kids = b.kids_flat.len();
        let hw = self.c * CELLS;
        let direct = t2_direct_on();
        ensure_len(&mut scratch.out_logit, real_kids, 0.0);
        ensure_len(&mut scratch.out_value, real_kids, 0.0);
        ensure_len(&mut scratch.out_v2, n2, 0.0);
        ensure_len(&mut scratch.out_energy, n2, 0.0);

        let mut replays = 0usize;
        for (r0, r1, k0, k1) in chunks {
            let cn = r1 - r0;
            let (c_nh, c_t, _) = prepare_t2_range_indices(b, r0, r1, k0, true, scratch);
            let g = self
                .g2
                .iter_mut()
                .filter(|g| g.rows >= cn && g.kids >= c_t && g.trunks >= c_nh)
                .min_by_key(|g| t2_bucket_cost(g.rows, g.kids))
                .expect("chunk fits max g2 bucket");
            let cu = &self.cuda;
            let ta = Instant::now();
            let staged = if direct {
                let imgs = scratch.uniq_pos.iter().map(|&pos| -> &[f16] {
                    match &b.trunk[pos as usize] {
                        TrunkSrc::Given(x) => x,
                        TrunkSrc::Row(i) => &scratch.out_h[*i],
                    }
                });
                cu.h2d_gather_f16(g.dev.hs, c_nh, hw, imgs)?
            } else {
                false
            };
            if !staged {
                materialize_t2_h(b, self.c, true, scratch);
                cu.h2d(g.dev.hs, &scratch.h)?;
            }
            let ns = self.n_scalars;
            let pad = self.pad;
            Self::finish_tier2(
                cu,
                g,
                ta,
                ns,
                pad,
                &scratch.hidx,
                &b.nidx[r0 * MAX_ACTIVE..r1 * MAX_ACTIVE],
                &b.nscal[r0 * ns..r1 * ns],
                &scratch.kid,
                &mut scratch.out_logit[k0..k1],
                &mut scratch.out_value[k0..k1],
                &mut scratch.out_v2[r0..r1],
                &mut scratch.out_energy[r0..r1],
            )?;
            replays += 1;
        }
        Ok(replays)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_tier2(
        cu: &Cuda,
        g: &mut Graph,
        ta: Instant,
        n_scalars: usize,
        pad: i32,
        hidx: &[i32],
        nidx: &[i32],
        nscal: &[f32],
        kid: &[i32],
        out_logit: &mut [f32],
        out_value: &mut [f32],
        out_v2: &mut [f32],
        out_energy: &mut [f32],
    ) -> Result<()> {
        let (b, t) = (g.rows, g.kids);
        if let Some((pin_off, base)) = cu.pin_in_reserve(g.in_slab.bytes) {
            let hidx_pad = hidx.first().copied().unwrap_or(0);
            // SAFETY: `base` points to `g.in_slab.bytes` writable 256B-aligned bytes in `pin_in`.
            unsafe {
                pack_slab_i32_tail(base, g.offs.hidx, hidx, b, hidx_pad);
                pack_slab_i32_tail(base, g.offs.nidx, nidx, b * MAX_ACTIVE, pad);
                pack_slab_zero_tail(base, g.offs.nscal, nscal, b * n_scalars);
                pack_slab_zero_tail(base, g.offs.kid, kid, t);
            }
            cu.h2d_commit_pin(g.in_slab.dev_ptr, pin_off, g.in_slab.bytes)?;
        } else {
            cu.h2d(g.dev.hidx, hidx)?;
            cu.h2d(g.dev.nidx, nidx)?;
            cu.h2d(g.dev.nscal, nscal)?;
            cu.h2d(g.dev.kid, kid)?;
        }
        let one = one_stream();
        if !one {
            cu.sync()?;
        }
        let tb = Instant::now();
        g.run(!one)?;
        let tc = Instant::now();
        Self::copy_tier2_outputs(cu, g, out_logit, out_value, out_v2, out_energy)?;
        GRAPH_PROF[3].fetch_add((tb - ta).as_nanos() as u64, Relaxed);
        GRAPH_PROF[4].fetch_add((tc - tb).as_nanos() as u64, Relaxed);
        GRAPH_PROF[5].fetch_add(tc.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }

    /// Tier 1 CUDA-graph replay for `arb24` batches.
    #[allow(clippy::too_many_arguments)]
    fn tier1_arb(
        &mut self,
        n1: usize,
        n1_trunks: usize,
        arb: &ArbBatch,
        rscal: &[f32],
        scratch: &mut RunScratch,
    ) -> Result<usize> {
        if pick_tier1_chunk(n1, &self.g1_rows).is_none() {
            return Ok(0);
        }
        let hw = self.c * CELLS;
        let n1_tr = n1_trunks.min(n1);
        scratch.out_v1.resize(n1, 0.0);
        let use_d2d = hs_d2d_on()
            && self.hs_cache.is_some()
            && self.shared_hs.is_some()
            && n1_tr > 0
            && arb.t1_hs_meta.len() >= n1_tr;
        if use_d2d {
            scratch.out_h.clear();
            if scratch.out_h.capacity() < n1_tr {
                scratch.out_h.reserve(n1_tr - scratch.out_h.len());
            }
        } else {
            let need_flat = n1_tr * hw;
            if need_flat > 0 && scratch.out_h_flat.capacity() < need_flat {
                scratch
                    .out_h_flat
                    .reserve(need_flat - scratch.out_h_flat.len());
            }
        }
        let one = one_stream();
        let mut off = 0usize;
        let mut replays = 0usize;
        while let Some((idx, take)) = pick_tier1_chunk(n1 - off, &self.g1_rows) {
            let g = &mut self.g1[idx];
            let ta = Instant::now();
            let b = g.rows;
            let ns = self.n_scalars;
            let end = off + take;
            let rboard_s = &arb.rboard[off * CELLS..end * CELLS];
            let rterr_s = &arb.rterr[off * CELLS..end * CELLS];
            let rscal_s = &rscal[off * ns..end * ns];
            let rreinf_s = &arb.rreinf[off * MAX_ROSTER_SLOTS * 2..end * MAX_ROSTER_SLOTS * 2];
            let t0_s = &arb.t1_t0[off..end];
            let spells = is_spells_model(ns);
            let row_bytes = t1_arb_row_bytes(ns, self.d_unit, self.per_side_necro, spells);
            let active_need = take * row_bytes + 10 * SLAB_ALIGN;
            if should_use_active_slice_h2d(take, b, row_bytes)
                && self.cuda.pin_in_avail() >= active_need
            {
                let mut ok = self.cuda.h2d_pin_u8_to_i32(g.dev.rboard, rboard_s)?;
                ok = ok && self.cuda.h2d_pin_u8_to_i32(g.dev.rterr, rterr_s)?;
                self.cuda.h2d(g.dev.rscal, rscal_s)?;
                ok = ok && self.cuda.h2d_pin_u8_to_f32(g.dev.rreinf, rreinf_s)?;
                ok = ok && self.cuda.h2d_pin_t1_rtbl(g.dev.rtbl, t0_s, self.d_unit)?;
                ok = ok && self.cuda.h2d_pin_t1_ctx(g.dev.rt0_ctx, t0_s)?;
                if self.per_side_necro {
                    ok = ok && self.cuda.h2d_pin_t1_rnecro(g.dev.rnecro, t0_s, self.d_unit)?;
                }
                if spells {
                    let rspell_s = &arb.rspell[off * RSPELL_LEN..end * RSPELL_LEN];
                    let rdur_s = &arb.rdur[off * RDUR_LEN..end * RDUR_LEN];
                    self.cuda.h2d(g.dev.rspell, rspell_s)?;
                    self.cuda.h2d(g.dev.rdur, rdur_s)?;
                }
                debug_assert!(ok, "pin_in_avail pre-check guarantees active-slice T1 staging");
            } else if let Some((pin_off, base)) = self.cuda.pin_in_reserve(g.in_slab.bytes) {
                // SAFETY: `base` points to `g.in_slab.bytes` writable 256B-aligned bytes in `pin_in`.
                unsafe {
                    pack_slab_u8_to_i32_tail(base, g.offs.rboard, rboard_s, b * CELLS);
                    pack_slab_u8_to_i32_tail(base, g.offs.rterr, rterr_s, b * CELLS);
                    pack_slab_zero_tail(base, g.offs.rscal, rscal_s, b * ns);
                    pack_slab_u8_to_f32_tail(base, g.offs.rreinf, rreinf_s, b * MAX_ROSTER_SLOTS * 2);
                    pack_slab_t1_rtbl_tail(base, g.offs.rtbl, t0_s, b, self.d_unit);
                    pack_slab_t1_ctx_tail(base, g.offs.rt0_ctx, t0_s, b);
                    if self.per_side_necro {
                        pack_slab_t1_rnecro_tail(base, g.offs.rnecro, t0_s, b, self.d_unit);
                    }
                    if spells {
                        let rspell_s = &arb.rspell[off * RSPELL_LEN..end * RSPELL_LEN];
                        let rdur_s = &arb.rdur[off * RDUR_LEN..end * RDUR_LEN];
                        pack_slab_zero_tail(base, g.offs.rspell, rspell_s, b * RSPELL_LEN);
                        pack_slab_zero_tail(base, g.offs.rdur, rdur_s, b * RDUR_LEN);
                    }
                }
                self.cuda
                    .h2d_commit_pin(g.in_slab.dev_ptr, pin_off, g.in_slab.bytes)?;
            } else {
                widen_u8_to_i32(rboard_s, &mut scratch.widen_i32_a);
                widen_u8_to_i32(rterr_s, &mut scratch.widen_i32_b);
                widen_u8_to_f32(rreinf_s, &mut scratch.widen_f32_a);
                flatten_t1_t0(
                    t0_s,
                    self.d_unit,
                    self.per_side_necro,
                    &mut scratch.widen_f32_b,
                    &mut scratch.widen_f32_c,
                    &mut scratch.widen_f32_d,
                );
                self.cuda.h2d(g.dev.rboard, &scratch.widen_i32_a)?;
                self.cuda.h2d(g.dev.rterr, &scratch.widen_i32_b)?;
                self.cuda.h2d(g.dev.rscal, rscal_s)?;
                self.cuda.h2d(g.dev.rreinf, &scratch.widen_f32_a)?;
                self.cuda.h2d(g.dev.rtbl, &scratch.widen_f32_b)?;
                self.cuda.h2d(g.dev.rt0_ctx, &scratch.widen_f32_c)?;
                if self.per_side_necro {
                    self.cuda.h2d(g.dev.rnecro, &scratch.widen_f32_d)?;
                }
                if spells {
                    self.cuda
                        .h2d(g.dev.rspell, &arb.rspell[off * RSPELL_LEN..end * RSPELL_LEN])?;
                    self.cuda
                        .h2d(g.dev.rdur, &arb.rdur[off * RDUR_LEN..end * RDUR_LEN])?;
                }
            }
            if !one {
                self.cuda.sync()?;
            }
            let tb = Instant::now();
            g.run(!one)?;
            let tc = Instant::now();
            let h_take = tier1_chunk_h_take(n1_tr, off, take);
            if use_d2d && h_take > 0 {
                let hc_arc = self.hs_cache.as_ref().expect("hs_cache enabled");
                let sh_ptr = self.shared_hs.as_ref().expect("shared_hs enabled").dev_ptr;
                let d2d_slots = &mut self.hs_batch.d2d_slots;
                {
                    let mut hc = hc_arc.lock().unwrap_or_else(|p| p.into_inner());
                    hc.acquire_d2d(h_take, d2d_slots);
                }
                let h_start = scratch.out_h.len();
                let res = Self::copy_tier1_outputs_with_d2d(
                    &self.cuda,
                    g,
                    take,
                    h_take,
                    hw,
                    sh_ptr,
                    d2d_slots,
                    &mut scratch.out_v1[off..end],
                    &mut scratch.out_h,
                    &mut scratch.t1_h,
                );
                let ok = res.is_ok();
                let d2d_n = d2d_slots.len();
                {
                    let mut hc = hc_arc.lock().unwrap_or_else(|p| p.into_inner());
                    hc.release_d2d(
                        d2d_slots,
                        &scratch.out_h[h_start..],
                        Some(&arb.t1_hs_meta[off..off + h_take]),
                        false,
                        ok,
                    );
                }
                d2d_slots.clear();
                if ok && d2d_n > 0 {
                    HS_D2D_STATS[0].fetch_add(d2d_n as u64, Relaxed);
                }
                res?;
            } else {
                Self::copy_tier1_outputs(
                    &self.cuda,
                    g,
                    take,
                    h_take,
                    hw,
                    &mut scratch.out_v1[off..end],
                    &mut scratch.out_h_flat,
                    &mut scratch.t1_h,
                )?;
            }
            GRAPH_PROF[0].fetch_add((tb - ta).as_nanos() as u64, Relaxed);
            GRAPH_PROF[1].fetch_add((tc - tb).as_nanos() as u64, Relaxed);
            GRAPH_PROF[2].fetch_add(tc.elapsed().as_nanos() as u64, Relaxed);
            off = end;
            replays += 1;
        }
        Ok(replays)
    }

    /// Upload `arb24` miss turn tensors (`uboard`, `uterr`, `utbl`, `ut0_ctx`, `ut0_slot`)
    /// into [`SharedHsBuf`] alongside `hs` ONLY for `HsCache` miss slots (`hs_ups` for
    /// `hs` and `arb_ups` for turn metadata, skipping `hs` H2D on GPU-direct D2D hits).
    #[allow(clippy::too_many_arguments)]
    fn upload_hs_misses_arb(
        cu: &Cuda,
        hs_ups: &[(u32, u32)],
        arb_ups: &[(u32, u32)],
        dev: &GraphDev,
        hw: usize,
        d_unit: usize,
        per_side_necro: bool,
        b: &Batch,
        arb: &ArbBatch,
        t1_h: &[Trunk],
    ) -> Result<()> {
        if !hs_ups.is_empty() {
            Self::upload_hs_misses(cu, hs_ups, dev.hs, hw, b, t1_h)?;
        }
        let cell_bytes = CELLS * size_of::<i32>();
        let tbl_stride = MAX_ROSTER_SLOTS * d_unit;
        let tbl_bytes = tbl_stride * size_of::<f32>();
        let ctx_bytes = T0_CTX_DIM * size_of::<f32>();
        let slot_bytes = MAX_ROSTER_SLOTS * T0_SLOT_DIM * size_of::<f32>();
        let necro_stride = 2 * d_unit;
        let necro_bytes = necro_stride * size_of::<f32>();
        let mut slot_flat = [0.0f32; MAX_ROSTER_SLOTS * T0_SLOT_DIM];
        for &(slot, pos) in arb_ups {
            let s = slot as usize;
            let m = &arb.turn_meta[pos as usize];
            let u = m
                .unfolded
                .as_ref()
                .ok_or_else(|| anyhow!("missing unfolded ArbTurnMeta in non-folded arb24 mode"))?;
            debug_assert_eq!(m.t0.rtbl_flat.len(), tbl_stride);
            cu.h2d(dev.uboard + s * cell_bytes, &u.rboard)?;
            cu.h2d(dev.uterr + s * cell_bytes, &u.rterr)?;
            cu.h2d(dev.utbl + s * tbl_bytes, &m.t0.rtbl_flat)?;
            cu.h2d(dev.ut0_ctx + s * ctx_bytes, &m.t0.ctx)?;
            for (i, row) in m.t0.slot.iter().enumerate() {
                slot_flat[i * T0_SLOT_DIM..(i + 1) * T0_SLOT_DIM].copy_from_slice(row);
            }
            cu.h2d(dev.ut0_slot + s * slot_bytes, &slot_flat)?;
            if per_side_necro {
                debug_assert_eq!(m.t0.rnecro_flat.len(), necro_stride);
                cu.h2d(dev.unecro + s * necro_bytes, &m.t0.rnecro_flat)?;
            }
        }
        Ok(())
    }

    /// Upload `arb_folded` (`V3b`) miss turn tensors (`yh_base`, `ufinal48`, `ureinf48`,
    /// `utbl16`, `uslot_fc`, `ustat_b`) into [`SharedHsBuf`] ONLY for `HsCache` miss slots,
    /// coalescing contiguous GPU slot runs into single `h2d_gather_f16` transfers per tensor
    /// and skipping `yh_base` H2D for GPU-direct D2D hits.
    #[allow(clippy::too_many_arguments)]
    fn upload_hs_misses_arb_folded(
        cu: &Cuda,
        hs_ups: &[(u32, u32)],
        arb_ups: &[(u32, u32)],
        dev: &GraphDev,
        hw: usize,
        c_hs: usize,
        d_unit: usize,
        b: &Batch,
        arb: &ArbBatch,
        t1_h: &[Trunk],
    ) -> Result<()> {
        for &(_, pos) in arb_ups {
            ensure!(
                arb.turn_meta[pos as usize].t0.folded.is_some(),
                "missing T0Folded buffers in arb_folded mode"
            );
        }
        if !hs_ups.is_empty() {
            Self::upload_hs_misses(cu, hs_ups, dev.hs, hw, b, t1_h)?;
        }
        let folded_of = |pos: usize| -> &T0Folded {
            arb.turn_meta[pos]
                .t0
                .folded
                .as_ref()
                .expect("validated T0Folded buffers")
        };
        Self::upload_f16_runs(cu, arb_ups, dev.ufinal48, ARB_FINAL_LUT_ROWS * c_hs, |pos| {
            folded_of(pos).final48.as_slice()
        })?;
        Self::upload_f16_runs(cu, arb_ups, dev.ureinf48, ARB_REINF_LUT_ROWS * c_hs, |pos| {
            folded_of(pos).reinf48.as_slice()
        })?;
        Self::upload_f16_runs(
            cu,
            arb_ups,
            dev.utbl16,
            MAX_ROSTER_SLOTS * d_unit_pad_for(d_unit),
            |pos| folded_of(pos).tbl16.as_slice(),
        )?;
        Self::upload_f16_runs(
            cu,
            arb_ups,
            dev.uslot_fc,
            MAX_ROSTER_SLOTS * T0_SLOT_DIM,
            |pos| folded_of(pos).slot_fc.as_slice(),
        )?;
        Self::upload_f16_runs(cu, arb_ups, dev.ustat_b, MAX_ROSTER_SLOTS * 2, |pos| {
            folded_of(pos).stat_b.as_slice()
        })?;
        Ok(())
    }

    /// Upload Wave-1 compact miss turn tensors (`yh_base` for cold misses + single coalesced
    /// `ut0_pack` for cold misses and GPU-direct D2D hits) into [`SharedHsBuf`].
    #[allow(clippy::too_many_arguments)]
    fn upload_hs_misses_arb_compact(
        cu: &Cuda,
        hs_ups: &[(u32, u32)],
        arb_ups: &[(u32, u32)],
        dev: &GraphDev,
        hw: usize,
        c_hs: usize,
        d_unit: usize,
        b: &Batch,
        arb: &ArbBatch,
        t1_h: &[Trunk],
    ) -> Result<()> {
        for &(_, pos) in arb_ups {
            ensure!(
                arb.turn_meta[pos as usize].t0.folded.is_some(),
                "missing T0Folded buffers in arb_compact mode"
            );
        }
        if !hs_ups.is_empty() {
            Self::upload_hs_misses(cu, hs_ups, dev.hs, hw, b, t1_h)?;
        }
        let pack_dim = ut0_pack_len_for(c_hs, d_unit);
        Self::upload_f16_runs(cu, arb_ups, dev.ut0_pack, pack_dim, |pos| {
            arb.turn_meta[pos]
                .t0
                .folded
                .as_ref()
                .expect("validated T0Folded buffers")
                .packed
                .as_slice()
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_tier2_arb(
        cu: &Cuda,
        g: &mut Graph,
        ta: Instant,
        nfinal: &[u8],
        nflags: &[u8],
        nreinf: &[u8],
        nscal: &[f32],
        n_scalars: usize,
        r0: usize,
        r1: usize,
        k0: usize,
        k1: usize,
        scratch: &mut RunScratch,
    ) -> Result<()> {
        let (b, t) = (g.rows, g.kids);
        if let Some((pin_off, base)) = cu.pin_in_reserve(g.in_slab.bytes) {
            let hidx_pad = scratch.hidx.first().copied().unwrap_or(0);
            // SAFETY: `base` points to `g.in_slab.bytes` writable 256B-aligned bytes in `pin_in`.
            unsafe {
                pack_slab_i32_tail(base, g.offs.hidx, &scratch.hidx, b, hidx_pad);
                pack_slab_u8_to_i32_tail(base, g.offs.nfinal, nfinal, b * CELLS);
                pack_slab_u8_to_i32_tail(base, g.offs.nflags, nflags, b * CELLS);
                pack_slab_u8_to_f32_tail(base, g.offs.nreinf, nreinf, b * MAX_ROSTER_SLOTS * 2);
                pack_slab_zero_tail(base, g.offs.nscal, nscal, b * n_scalars);
                pack_slab_zero_tail(base, g.offs.kid, &scratch.kid, t);
            }
            cu.h2d_commit_pin(g.in_slab.dev_ptr, pin_off, g.in_slab.bytes)?;
        } else {
            widen_u8_to_i32(nfinal, &mut scratch.widen_i32_a);
            widen_u8_to_i32(nflags, &mut scratch.widen_i32_b);
            widen_u8_to_f32(nreinf, &mut scratch.widen_f32_a);
            cu.h2d(g.dev.hidx, &scratch.hidx)?;
            cu.h2d(g.dev.nfinal, &scratch.widen_i32_a)?;
            cu.h2d(g.dev.nflags, &scratch.widen_i32_b)?;
            cu.h2d(g.dev.nreinf, &scratch.widen_f32_a)?;
            cu.h2d(g.dev.nscal, nscal)?;
            cu.h2d(g.dev.kid, &scratch.kid)?;
        }
        let one = one_stream();
        if !one {
            cu.sync()?;
        }
        let tb = Instant::now();
        g.run(!one)?;
        let tc = Instant::now();
        Self::copy_tier2_outputs(
            cu,
            g,
            &mut scratch.out_logit[k0..k1],
            &mut scratch.out_value[k0..k1],
            &mut scratch.out_v2[r0..r1],
            &mut scratch.out_energy[r0..r1],
        )?;
        GRAPH_PROF[3].fetch_add((tb - ta).as_nanos() as u64, Relaxed);
        GRAPH_PROF[4].fetch_add((tc - tb).as_nanos() as u64, Relaxed);
        GRAPH_PROF[5].fetch_add(tc.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }

    /// Wave-1 compact Tier-2 graph execution:
    /// - `u8` `nfinal/nflags/nreinf` (`memcpy`, 4x smaller), `f16` `nscal` (2x smaller),
    ///   single `k_pack: i32[K]` placed LAST in `in_slab` (6x smaller, tail-truncated DMA!)
    /// - Interleaved `kid_lv: f16[K, 2]` D2H appended raw for off-runner worker unpacking.
    #[allow(clippy::too_many_arguments)]
    fn finish_tier2_arb_compact(
        cu: &Cuda,
        g: &mut Graph,
        ta: Instant,
        nfinal: &[u8],
        nflags: &[u8],
        nreinf: &[u8],
        nscal_f16: &[f16],
        nscal: &[f32],
        nspell: &[u8],
        ndur: &[u8],
        n_scalars: usize,
        kids_src: FoldedKidsSrc<'_>,
        r0: usize,
        r1: usize,
        k0: usize,
        k1: usize,
        scratch: &mut RunScratch,
    ) -> Result<()> {
        let (b, t) = (g.rows, g.kids);
        let cn = r1 - r0;
        let n_kids = k1 - k0;
        let spells = is_spells_model(n_scalars);
        let row_bytes = t2_compact_row_bytes(n_scalars, spells);
        let active_need =
            b * size_of::<i32>() + cn * row_bytes + n_kids * size_of::<i32>() + 10 * SLAB_ALIGN;
        let h2d_bytes = (g.offs.k_pack + n_kids * size_of::<i32>()).min(g.in_slab.bytes);
        if should_use_active_slice_h2d(cn, b, row_bytes) && cu.pin_in_avail() >= active_need {
            let hidx_pad = scratch.hidx.first().copied().unwrap_or(0);
            let mut ok = cu.h2d_pin_i32_padded(g.dev.hidx, &scratch.hidx, b, hidx_pad)?;
            cu.h2d(g.dev.nfinal, nfinal)?;
            cu.h2d(g.dev.nflags, nflags)?;
            cu.h2d(g.dev.nreinf, nreinf)?;
            if !nscal_f16.is_empty() {
                cu.h2d(g.dev.nscal, nscal_f16)?;
            } else {
                ok = ok && cu.h2d_pin_f32_to_f16(g.dev.nscal, nscal)?;
            }
            if spells {
                cu.h2d(g.dev.nspell, nspell)?;
                cu.h2d(g.dev.ndur, ndur)?;
            }
            if n_kids > 0 {
                ok = ok && cu.h2d_pin_compact_kids(g.dev.k_pack, n_kids, t, kids_src)?;
            }
            debug_assert!(ok, "pin_in_avail pre-check guarantees active-slice T2 staging");
        } else if let Some((pin_off, base)) = cu.pin_in_reserve(h2d_bytes) {
            let hidx_pad = scratch.hidx.first().copied().unwrap_or(0);
            // SAFETY: `base` points to `h2d_bytes` writable 256B-aligned bytes in `pin_in`.
            unsafe {
                pack_slab_i32_tail(base, g.offs.hidx, &scratch.hidx, b, hidx_pad);
                pack_slab_zero_tail(base, g.offs.nfinal, nfinal, b * CELLS);
                pack_slab_zero_tail(base, g.offs.nflags, nflags, b * CELLS);
                pack_slab_zero_tail(base, g.offs.nreinf, nreinf, b * MAX_ROSTER_SLOTS * 2);
                if !nscal_f16.is_empty() {
                    pack_slab_zero_tail(base, g.offs.nscal, nscal_f16, b * n_scalars);
                } else {
                    pack_slab_f32_to_f16_tail(base, g.offs.nscal, nscal, b * n_scalars);
                }
                if spells {
                    pack_slab_zero_tail(base, g.offs.nspell, nspell, b * RSPELL_LEN);
                    pack_slab_zero_tail(base, g.offs.ndur, ndur, b * RDUR_LEN);
                }
                if n_kids > 0 {
                    let written = pack_compact_kids_to_slab(base, g.offs.k_pack, t, kids_src);
                    debug_assert_eq!(written, n_kids);
                }
            }
            cu.h2d_commit_pin(g.in_slab.dev_ptr, pin_off, h2d_bytes)?;
        } else {
            let _ = prepare_t2_compact_kids_from_src(kids_src, scratch);
            let nscal_s: &[f16] = if !nscal_f16.is_empty() {
                nscal_f16
            } else {
                f32_to_f16_vec(nscal, &mut scratch.nscal_f16);
                scratch.nscal_f16.as_slice()
            };
            cu.h2d(g.dev.hidx, &scratch.hidx)?;
            cu.h2d(g.dev.nfinal, nfinal)?;
            cu.h2d(g.dev.nflags, nflags)?;
            cu.h2d(g.dev.nreinf, nreinf)?;
            cu.h2d(g.dev.nscal, nscal_s)?;
            if spells {
                cu.h2d(g.dev.nspell, nspell)?;
                cu.h2d(g.dev.ndur, ndur)?;
            }
            if n_kids > 0 {
                cu.h2d(g.dev.k_pack, &scratch.k_pack[..n_kids])?;
            }
        }
        let one = one_stream();
        if !one {
            cu.sync()?;
        }
        let tb = Instant::now();
        g.run(!one)?;
        let tc = Instant::now();
        debug_assert_eq!(scratch.out_kid_lv.len(), k0 * 2);
        Self::copy_tier2_outputs_compact(
            cu,
            g,
            n_kids,
            &mut scratch.out_v2[r0..r1],
            &mut scratch.out_energy[r0..r1],
            &mut scratch.out_kid_lv,
            &mut scratch.t2_kid_lv,
        )?;
        GRAPH_PROF[3].fetch_add((tb - ta).as_nanos() as u64, Relaxed);
        GRAPH_PROF[4].fetch_add((tc - tb).as_nanos() as u64, Relaxed);
        GRAPH_PROF[5].fetch_add(tc.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_tier2_energy_arb(
        cu: &Cuda,
        g: &mut Graph,
        ta: Instant,
        nfinal: &[u8],
        nflags: &[u8],
        nreinf: &[u8],
        nscal_f16: &[f16],
        nscal: &[f32],
        nspell: &[u8],
        ndur: &[u8],
        n_scalars: usize,
        r0: usize,
        r1: usize,
        scratch: &mut RunScratch,
    ) -> Result<()> {
        let b = g.rows;
        let cn = r1 - r0;
        let spells = is_spells_model(n_scalars);
        let row_bytes = t2_compact_row_bytes(n_scalars, spells);
        let active_need = b * size_of::<i32>() + cn * row_bytes + 8 * SLAB_ALIGN;
        if should_use_active_slice_h2d(cn, b, row_bytes) && cu.pin_in_avail() >= active_need {
            let hidx_pad = scratch.hidx.first().copied().unwrap_or(0);
            let mut ok = cu.h2d_pin_i32_padded(g.dev.hidx, &scratch.hidx, b, hidx_pad)?;
            cu.h2d(g.dev.nfinal, nfinal)?;
            cu.h2d(g.dev.nflags, nflags)?;
            cu.h2d(g.dev.nreinf, nreinf)?;
            if !nscal_f16.is_empty() {
                cu.h2d(g.dev.nscal, nscal_f16)?;
            } else {
                ok = ok && cu.h2d_pin_f32_to_f16(g.dev.nscal, nscal)?;
            }
            if spells {
                cu.h2d(g.dev.nspell, nspell)?;
                cu.h2d(g.dev.ndur, ndur)?;
            }
            debug_assert!(ok, "pin_in_avail pre-check guarantees active-slice T2E staging");
        } else if let Some((pin_off, base)) = cu.pin_in_reserve(g.in_slab.bytes) {
            let hidx_pad = scratch.hidx.first().copied().unwrap_or(0);
            // SAFETY: `base` points to `g.in_slab.bytes` writable 256B-aligned bytes in `pin_in`.
            unsafe {
                pack_slab_i32_tail(base, g.offs.hidx, &scratch.hidx, b, hidx_pad);
                pack_slab_zero_tail(base, g.offs.nfinal, nfinal, b * CELLS);
                pack_slab_zero_tail(base, g.offs.nflags, nflags, b * CELLS);
                pack_slab_zero_tail(base, g.offs.nreinf, nreinf, b * MAX_ROSTER_SLOTS * 2);
                if !nscal_f16.is_empty() {
                    pack_slab_zero_tail(base, g.offs.nscal, nscal_f16, b * n_scalars);
                } else {
                    pack_slab_f32_to_f16_tail(base, g.offs.nscal, nscal, b * n_scalars);
                }
                if spells {
                    pack_slab_zero_tail(base, g.offs.nspell, nspell, b * RSPELL_LEN);
                    pack_slab_zero_tail(base, g.offs.ndur, ndur, b * RDUR_LEN);
                }
            }
            cu.h2d_commit_pin(g.in_slab.dev_ptr, pin_off, g.in_slab.bytes)?;
        } else {
            let nscal_s: &[f16] = if !nscal_f16.is_empty() {
                nscal_f16
            } else {
                f32_to_f16_vec(nscal, &mut scratch.nscal_f16);
                scratch.nscal_f16.as_slice()
            };
            cu.h2d(g.dev.hidx, &scratch.hidx)?;
            cu.h2d(g.dev.nfinal, nfinal)?;
            cu.h2d(g.dev.nflags, nflags)?;
            cu.h2d(g.dev.nreinf, nreinf)?;
            cu.h2d(g.dev.nscal, nscal_s)?;
            if spells {
                cu.h2d(g.dev.nspell, nspell)?;
                cu.h2d(g.dev.ndur, ndur)?;
            }
        }
        let one = one_stream();
        if !one {
            cu.sync()?;
        }
        let tb = Instant::now();
        g.run(!one)?;
        let tc = Instant::now();
        Self::copy_tier2_energy_outputs(
            cu,
            g,
            &mut scratch.out_v2[r0..r1],
            &mut scratch.out_energy[r0..r1],
        )?;
        GRAPH_PROF[3].fetch_add((tb - ta).as_nanos() as u64, Relaxed);
        GRAPH_PROF[4].fetch_add((tc - tb).as_nanos() as u64, Relaxed);
        GRAPH_PROF[5].fetch_add(tc.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }

    /// Replay split `tier2_energy.onnx` CUDA-graph buckets (`g2e`, e.g. `b32/b64`) chunked over
    /// all zero-kid rows in `b`, sharing `HsCache` & `SharedHsBuf` with `tier2.onnx`.
    fn tier2_energy_arb_dispatch(
        &mut self,
        b: &Batch,
        arb: &ArbBatch,
        scratch: &mut RunScratch,
    ) -> Result<usize> {
        let n2 = b.n2();
        if pick_tier1_chunk(n2, &self.g2e_rows).is_none() {
            return Ok(0);
        }
        ensure_len(&mut scratch.out_v2, n2, 0.0);
        ensure_len(&mut scratch.out_energy, n2, f32::NAN);
        let c_hs = self.c;
        let hw = c_hs * CELLS;
        let ns = self.n_scalars;
        let mut r0 = 0usize;
        let mut replays = 0usize;
        while let Some((idx, take)) = pick_tier1_chunk(n2 - r0, &self.g2e_rows) {
            let r1 = r0 + take;
            let ta = Instant::now();
            if let Some(hc_arc) = self.hs_cache.as_ref() {
                let g = &mut self.g2e[idx];
                let hb = &mut self.hs_batch;
                let cu = &self.cuda;
                let (hits, n_up) = {
                    let mut hc = hc_arc.lock().unwrap_or_else(|p| p.into_inner());
                    hc.acquire(
                        &b.trunk,
                        Some(&arb.turn_meta),
                        &scratch.out_h,
                        r0,
                        r1,
                        &mut scratch.hidx,
                        hb,
                    )
                };
                HS_CACHE_STATS[0].fetch_add(take as u64, Relaxed);
                HS_CACHE_STATS[1].fetch_add(hits as u64, Relaxed);
                HS_CACHE_STATS[2].fetch_add(n_up as u64, Relaxed);
                if hb.d2d_hits > 0 {
                    HS_D2D_STATS[1].fetch_add(hb.d2d_hits as u64, Relaxed);
                }
                let res = (|| -> Result<()> {
                    if !hb.uploads.is_empty() || !hb.arb_uploads.is_empty() {
                        Self::upload_hs_misses_arb_compact(
                            cu,
                            &hb.uploads,
                            &hb.arb_uploads,
                            &g.dev,
                            hw,
                            c_hs,
                            self.d_unit,
                            b,
                            arb,
                            &scratch.out_h,
                        )?;
                    }
                    let (nspell_s, ndur_s): (&[u8], &[u8]) = if is_spells_model(ns) {
                        (
                            &arb.nspell[r0 * RSPELL_LEN..r1 * RSPELL_LEN],
                            &arb.ndur[r0 * RDUR_LEN..r1 * RDUR_LEN],
                        )
                    } else {
                        (&[], &[])
                    };
                    let (nscal_f16_s, nscal_f32_s): (&[f16], &[f32]) = if !arb.nscal_f16.is_empty() {
                        (&arb.nscal_f16[r0 * ns..r1 * ns], &[])
                    } else {
                        (&[], &b.nscal[r0 * ns..r1 * ns])
                    };
                    Self::finish_tier2_energy_arb(
                        cu,
                        g,
                        ta,
                        &arb.nfinal[r0 * CELLS..r1 * CELLS],
                        &arb.nflags[r0 * CELLS..r1 * CELLS],
                        &arb.nreinf[r0 * MAX_ROSTER_SLOTS * 2..r1 * MAX_ROSTER_SLOTS * 2],
                        nscal_f16_s,
                        nscal_f32_s,
                        nspell_s,
                        ndur_s,
                        ns,
                        r0,
                        r1,
                        scratch,
                    )
                })();
                hc_arc
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .release(hb, res.is_ok());
                res?;
            } else {
                let _ = prepare_t2_range_trunks_only(b, r0, r1, 0, scratch);
                materialize_t2_h(b, c_hs, true, scratch);
                materialize_t2_arb_compact_meta_for(arb, c_hs, self.d_unit, scratch)?;
                let g = &mut self.g2e[idx];
                let cu = &self.cuda;
                cu.h2d(g.dev.hs, &scratch.h)?;
                cu.h2d(g.dev.ut0_pack, &scratch.arb_ut0_pack)?;
                let (nspell_s, ndur_s): (&[u8], &[u8]) = if is_spells_model(ns) {
                    (
                        &arb.nspell[r0 * RSPELL_LEN..r1 * RSPELL_LEN],
                        &arb.ndur[r0 * RDUR_LEN..r1 * RDUR_LEN],
                    )
                } else {
                    (&[], &[])
                };
                let (nscal_f16_s, nscal_f32_s): (&[f16], &[f32]) = if !arb.nscal_f16.is_empty() {
                    (&arb.nscal_f16[r0 * ns..r1 * ns], &[])
                } else {
                    (&[], &b.nscal[r0 * ns..r1 * ns])
                };
                Self::finish_tier2_energy_arb(
                    cu,
                    g,
                    ta,
                    &arb.nfinal[r0 * CELLS..r1 * CELLS],
                    &arb.nflags[r0 * CELLS..r1 * CELLS],
                    &arb.nreinf[r0 * MAX_ROSTER_SLOTS * 2..r1 * MAX_ROSTER_SLOTS * 2],
                    nscal_f16_s,
                    nscal_f32_s,
                    nspell_s,
                    ndur_s,
                    ns,
                    r0,
                    r1,
                    scratch,
                )?;
            }
            r0 = r1;
            replays += 1;
        }
        Ok(replays)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_tier2_arb_folded(
        cu: &Cuda,
        g: &mut Graph,
        ta: Instant,
        nfinal: &[u8],
        nflags: &[u8],
        nreinf: &[u8],
        nscal: &[f32],
        n_scalars: usize,
        kids_src: FoldedKidsSrc<'_>,
        r0: usize,
        r1: usize,
        k0: usize,
        k1: usize,
        scratch: &mut RunScratch,
    ) -> Result<()> {
        let (b, t) = (g.rows, g.kids);
        if let Some((pin_off, base)) = cu.pin_in_reserve(g.in_slab.bytes) {
            let hidx_pad = scratch.hidx.first().copied().unwrap_or(0);
            // SAFETY: `base` points to `g.in_slab.bytes` writable 256B-aligned bytes in `pin_in`.
            unsafe {
                pack_slab_i32_tail(base, g.offs.hidx, &scratch.hidx, b, hidx_pad);
                pack_slab_u8_to_i32_tail(base, g.offs.nfinal, nfinal, b * CELLS);
                pack_slab_u8_to_i32_tail(base, g.offs.nflags, nflags, b * CELLS);
                pack_slab_u8_to_f32_tail(base, g.offs.nreinf, nreinf, b * MAX_ROSTER_SLOTS * 2);
                pack_slab_zero_tail(base, g.offs.nscal, nscal, b * n_scalars);
                pack_folded_kids_to_slab(base, &g.offs, t, kids_src);
            }
            cu.h2d_commit_pin(g.in_slab.dev_ptr, pin_off, g.in_slab.bytes)?;
        } else {
            widen_u8_to_i32(nfinal, &mut scratch.widen_i32_a);
            widen_u8_to_i32(nflags, &mut scratch.widen_i32_b);
            widen_u8_to_f32(nreinf, &mut scratch.widen_f32_a);
            let _ = prepare_t2_folded_kids_from_src(kids_src, 0, scratch);
            cu.h2d(g.dev.hidx, &scratch.hidx)?;
            cu.h2d(g.dev.nfinal, &scratch.widen_i32_a)?;
            cu.h2d(g.dev.nflags, &scratch.widen_i32_b)?;
            cu.h2d(g.dev.nreinf, &scratch.widen_f32_a)?;
            cu.h2d(g.dev.nscal, nscal)?;
            cu.h2d(g.dev.k_slot, &scratch.k_slot)?;
            cu.h2d(g.dev.k_src, &scratch.k_src)?;
            cu.h2d(g.dev.k_dst, &scratch.k_dst)?;
            cu.h2d(g.dev.k_mv_scale, &scratch.k_mv_scale)?;
            cu.h2d(g.dev.k_sp_idx, &scratch.k_sp_idx)?;
            cu.h2d(g.dev.k_sp_mask, &scratch.k_sp_mask)?;
        }
        let one = one_stream();
        if !one {
            cu.sync()?;
        }
        let tb = Instant::now();
        g.run(!one)?;
        let tc = Instant::now();
        Self::copy_tier2_outputs(
            cu,
            g,
            &mut scratch.out_logit[k0..k1],
            &mut scratch.out_value[k0..k1],
            &mut scratch.out_v2[r0..r1],
            &mut scratch.out_energy[r0..r1],
        )?;
        GRAPH_PROF[3].fetch_add((tb - ta).as_nanos() as u64, Relaxed);
        GRAPH_PROF[4].fetch_add((tc - tb).as_nanos() as u64, Relaxed);
        GRAPH_PROF[5].fetch_add(tc.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn tier2_cached_arb(
        &mut self,
        b: &Batch,
        arb: &ArbBatch,
        r0: usize,
        r1: usize,
        k0: usize,
        k1: usize,
        single_row_split: bool,
        scratch: &mut RunScratch,
    ) -> Result<bool> {
        let cn = r1 - r0;
        let t = if self.arb_folded {
            (k1 - k0).max(1)
        } else {
            scratch.kid.len()
        };
        let Some(g) = self
            .g2
            .iter_mut()
            .filter(|g| g.rows >= cn && g.kids >= t)
            .min_by_key(|g| t2_bucket_cost(g.rows, g.kids))
        else {
            return Ok(false);
        };
        let hc_arc = self.hs_cache.as_ref().expect("hs_cache enabled");
        let hb = &mut self.hs_batch;
        let cu = &self.cuda;
        let c_hs = self.c;
        let hw = c_hs * CELLS;
        let folded = self.arb_folded;
        let compact = self.arb_compact;
        let per_side_necro = self.per_side_necro;
        let d_unit = self.d_unit;
        let ns = self.n_scalars;
        let ta = Instant::now();
        let (hits, n_up) = {
            let mut hc = hc_arc.lock().unwrap_or_else(|p| p.into_inner());
            hc.acquire(
                &b.trunk,
                Some(&arb.turn_meta),
                &scratch.out_h,
                r0,
                r1,
                &mut scratch.hidx,
                hb,
            )
        };
        HS_CACHE_STATS[0].fetch_add(cn as u64, Relaxed);
        HS_CACHE_STATS[1].fetch_add(hits as u64, Relaxed);
        HS_CACHE_STATS[2].fetch_add(n_up as u64, Relaxed);
        if hb.d2d_hits > 0 {
            HS_D2D_STATS[1].fetch_add(hb.d2d_hits as u64, Relaxed);
        }
        let n2 = b.n2();
        let real_kids = b.total_kids();
        if compact {
            if k0 == 0 {
                scratch.out_logit.clear();
                scratch.out_value.clear();
                scratch.out_kid_lv.clear();
            }
            let need_lv = real_kids * 2;
            if scratch.out_kid_lv.capacity() < need_lv {
                scratch.out_kid_lv.reserve(need_lv - scratch.out_kid_lv.len());
            }
        } else {
            ensure_len(&mut scratch.out_logit, real_kids, 0.0);
            ensure_len(&mut scratch.out_value, real_kids, 0.0);
        }
        ensure_len(&mut scratch.out_v2, n2, 0.0);
        ensure_len(&mut scratch.out_energy, n2, 0.0);
        let res = (|| -> Result<()> {
            if !hb.uploads.is_empty() || !hb.arb_uploads.is_empty() {
                if compact {
                    Self::upload_hs_misses_arb_compact(
                        cu,
                        &hb.uploads,
                        &hb.arb_uploads,
                        &g.dev,
                        hw,
                        c_hs,
                        d_unit,
                        b,
                        arb,
                        &scratch.out_h,
                    )?;
                } else if folded {
                    Self::upload_hs_misses_arb_folded(
                        cu,
                        &hb.uploads,
                        &hb.arb_uploads,
                        &g.dev,
                        hw,
                        c_hs,
                        d_unit,
                        b,
                        arb,
                        &scratch.out_h,
                    )?;
                } else {
                    Self::upload_hs_misses_arb(
                        cu,
                        &hb.uploads,
                        &hb.arb_uploads,
                        &g.dev,
                        hw,
                        d_unit,
                        per_side_necro,
                        b,
                        arb,
                        &scratch.out_h,
                    )?;
                }
            }
            if compact {
                let kids_src = if single_row_split {
                    FoldedKidsSrc::from_batch_single_row(b, k0, k1)
                } else {
                    FoldedKidsSrc::from_batch_rows(b, r0, r1, k0)
                };
                let (nspell_s, ndur_s): (&[u8], &[u8]) = if is_spells_model(ns) {
                    (
                        &arb.nspell[r0 * RSPELL_LEN..r1 * RSPELL_LEN],
                        &arb.ndur[r0 * RDUR_LEN..r1 * RDUR_LEN],
                    )
                } else {
                    (&[], &[])
                };
                let (nscal_f16_s, nscal_f32_s): (&[f16], &[f32]) = if !arb.nscal_f16.is_empty() {
                    (&arb.nscal_f16[r0 * ns..r1 * ns], &[])
                } else {
                    (&[], &b.nscal[r0 * ns..r1 * ns])
                };
                Self::finish_tier2_arb_compact(
                    cu,
                    g,
                    ta,
                    &arb.nfinal[r0 * CELLS..r1 * CELLS],
                    &arb.nflags[r0 * CELLS..r1 * CELLS],
                    &arb.nreinf[r0 * MAX_ROSTER_SLOTS * 2..r1 * MAX_ROSTER_SLOTS * 2],
                    nscal_f16_s,
                    nscal_f32_s,
                    nspell_s,
                    ndur_s,
                    ns,
                    kids_src,
                    r0,
                    r1,
                    k0,
                    k1,
                    scratch,
                )
            } else if folded {
                let kids_src = if single_row_split {
                    FoldedKidsSrc::from_batch_single_row(b, k0, k1)
                } else {
                    FoldedKidsSrc::from_batch_rows(b, r0, r1, k0)
                };
                Self::finish_tier2_arb_folded(
                    cu,
                    g,
                    ta,
                    &arb.nfinal[r0 * CELLS..r1 * CELLS],
                    &arb.nflags[r0 * CELLS..r1 * CELLS],
                    &arb.nreinf[r0 * MAX_ROSTER_SLOTS * 2..r1 * MAX_ROSTER_SLOTS * 2],
                    &b.nscal[r0 * ns..r1 * ns],
                    ns,
                    kids_src,
                    r0,
                    r1,
                    k0,
                    k1,
                    scratch,
                )
            } else {
                Self::finish_tier2_arb(
                    cu,
                    g,
                    ta,
                    &arb.nfinal[r0 * CELLS..r1 * CELLS],
                    &arb.nflags[r0 * CELLS..r1 * CELLS],
                    &arb.nreinf[r0 * MAX_ROSTER_SLOTS * 2..r1 * MAX_ROSTER_SLOTS * 2],
                    &b.nscal[r0 * ns..r1 * ns],
                    ns,
                    r0,
                    r1,
                    k0,
                    k1,
                    scratch,
                )
            }
        })();
        hc_arc
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .release(hb, res.is_ok());
        res?;
        Ok(true)
    }

    fn tier2_chunked_cached_arb(
        &mut self,
        b: &Batch,
        arb: &ArbBatch,
        scratch: &mut RunScratch,
    ) -> Result<usize> {
        let Some((max_rows, max_kids, max_trunks)) = self.max_tier2_limits() else {
            return Ok(0);
        };
        let mut replays = 0usize;
        if let Some(chunks) = plan_t2_chunks(b, max_rows, max_kids, max_trunks) {
            if chunks.is_empty() {
                return Ok(0);
            }
            for (r0, r1, k0, k1) in chunks {
                if !self.arb_folded {
                    let _ = prepare_t2_kid(b, r0, r1, k0, scratch);
                }
                let ok = self.tier2_cached_arb(b, arb, r0, r1, k0, k1, false, scratch)?;
                debug_assert!(ok, "arb chunk must fit max g2 bucket");
                replays += usize::from(ok);
            }
            return Ok(replays);
        }
        // Single-row oversized-kids split: keeps even extreme batches on static/CG buckets
        // without ever lazily compiling a dynamic fallback TRT engine in VRAM.
        let mut k0 = 0usize;
        for r in 0..b.n2() {
            let k1 = k0 + b.kids_len[r] as usize;
            let mut off = k0;
            let mut ran_row = false;
            while off < k1 || !ran_row {
                let end = (off + max_kids).min(k1);
                if !self.arb_folded {
                    scratch.kid.clear();
                    if off == end {
                        scratch.kid.push(0);
                    } else {
                        scratch.kid.extend_from_slice(&b.kids_flat[off..end]);
                    }
                }
                let ok = self.tier2_cached_arb(b, arb, r, r + 1, off, end, true, scratch)?;
                debug_assert!(ok, "single-row split chunk must fit max g2 bucket");
                replays += usize::from(ok);
                ran_row = true;
                off = end;
                if off >= k1 {
                    break;
                }
            }
            k0 = k1;
        }
        Ok(replays)
    }

    #[allow(clippy::too_many_arguments)]
    fn tier2_arb(
        &mut self,
        b: &Batch,
        arb: &ArbBatch,
        r0: usize,
        r1: usize,
        k0: usize,
        k1: usize,
        single_row_split: bool,
        scratch: &mut RunScratch,
    ) -> Result<bool> {
        let cn = r1 - r0;
        let hw = self.c * CELLS;
        let nh = scratch.h.len() / hw;
        let folded = self.arb_folded;
        let compact = self.arb_compact;
        let per_side_necro = self.per_side_necro;
        let ns = self.n_scalars;
        let t = if folded {
            (k1 - k0).max(1)
        } else {
            scratch.kid.len()
        };
        let Some(g) = self
            .g2
            .iter_mut()
            .filter(|g| g.rows >= cn && g.kids >= t && g.trunks >= nh)
            .min_by_key(|g| t2_bucket_cost(g.rows, g.kids))
        else {
            return Ok(false);
        };
        let cu = &self.cuda;
        let ta = Instant::now();
        cu.h2d(g.dev.hs, &scratch.h)?;
        if compact {
            cu.h2d(g.dev.ut0_pack, &scratch.arb_ut0_pack)?;
        } else if folded {
            cu.h2d(g.dev.ufinal48, &scratch.arb_ufinal48)?;
            cu.h2d(g.dev.ureinf48, &scratch.arb_ureinf48)?;
            cu.h2d(g.dev.utbl16, &scratch.arb_utbl16)?;
            cu.h2d(g.dev.uslot_fc, &scratch.arb_uslot_fc)?;
            cu.h2d(g.dev.ustat_b, &scratch.arb_ustat_b)?;
        } else {
            cu.h2d(g.dev.uboard, &scratch.arb_uboard)?;
            cu.h2d(g.dev.uterr, &scratch.arb_uterr)?;
            cu.h2d(g.dev.utbl, &scratch.arb_utbl)?;
            cu.h2d(g.dev.ut0_ctx, &scratch.arb_ut0_ctx)?;
            cu.h2d(g.dev.ut0_slot, &scratch.arb_ut0_slot)?;
            if per_side_necro {
                cu.h2d(g.dev.unecro, &scratch.arb_unecro)?;
            }
        }
        let n2 = b.n2();
        let real_kids = b.total_kids();
        if compact {
            if k0 == 0 {
                scratch.out_logit.clear();
                scratch.out_value.clear();
                scratch.out_kid_lv.clear();
            }
            let need_lv = real_kids * 2;
            if scratch.out_kid_lv.capacity() < need_lv {
                scratch.out_kid_lv.reserve(need_lv - scratch.out_kid_lv.len());
            }
        } else {
            ensure_len(&mut scratch.out_logit, real_kids, 0.0);
            ensure_len(&mut scratch.out_value, real_kids, 0.0);
        }
        ensure_len(&mut scratch.out_v2, n2, 0.0);
        ensure_len(&mut scratch.out_energy, n2, 0.0);
        if compact {
            let kids_src = if single_row_split {
                FoldedKidsSrc::from_batch_single_row(b, k0, k1)
            } else {
                FoldedKidsSrc::from_batch_rows(b, r0, r1, k0)
            };
            let (nspell_s, ndur_s): (&[u8], &[u8]) = if is_spells_model(ns) {
                (
                    &arb.nspell[r0 * RSPELL_LEN..r1 * RSPELL_LEN],
                    &arb.ndur[r0 * RDUR_LEN..r1 * RDUR_LEN],
                )
            } else {
                (&[], &[])
            };
            let (nscal_f16_s, nscal_f32_s): (&[f16], &[f32]) = if !arb.nscal_f16.is_empty() {
                (&arb.nscal_f16[r0 * ns..r1 * ns], &[])
            } else {
                (&[], &b.nscal[r0 * ns..r1 * ns])
            };
            Self::finish_tier2_arb_compact(
                cu,
                g,
                ta,
                &arb.nfinal[r0 * CELLS..r1 * CELLS],
                &arb.nflags[r0 * CELLS..r1 * CELLS],
                &arb.nreinf[r0 * MAX_ROSTER_SLOTS * 2..r1 * MAX_ROSTER_SLOTS * 2],
                nscal_f16_s,
                nscal_f32_s,
                nspell_s,
                ndur_s,
                ns,
                kids_src,
                r0,
                r1,
                k0,
                k1,
                scratch,
            )?;
        } else if folded {
            let kids_src = if single_row_split {
                FoldedKidsSrc::from_batch_single_row(b, k0, k1)
            } else {
                FoldedKidsSrc::from_batch_rows(b, r0, r1, k0)
            };
            Self::finish_tier2_arb_folded(
                cu,
                g,
                ta,
                &arb.nfinal[r0 * CELLS..r1 * CELLS],
                &arb.nflags[r0 * CELLS..r1 * CELLS],
                &arb.nreinf[r0 * MAX_ROSTER_SLOTS * 2..r1 * MAX_ROSTER_SLOTS * 2],
                &b.nscal[r0 * ns..r1 * ns],
                ns,
                kids_src,
                r0,
                r1,
                k0,
                k1,
                scratch,
            )?;
        } else {
            Self::finish_tier2_arb(
                cu,
                g,
                ta,
                &arb.nfinal[r0 * CELLS..r1 * CELLS],
                &arb.nflags[r0 * CELLS..r1 * CELLS],
                &arb.nreinf[r0 * MAX_ROSTER_SLOTS * 2..r1 * MAX_ROSTER_SLOTS * 2],
                &b.nscal[r0 * ns..r1 * ns],
                ns,
                r0,
                r1,
                k0,
                k1,
                scratch,
            )?;
        }
        Ok(true)
    }

    fn tier2_chunked_arb(
        &mut self,
        b: &Batch,
        arb: &ArbBatch,
        scratch: &mut RunScratch,
    ) -> Result<usize> {
        let Some((max_rows, max_kids, max_trunks)) = self.max_tier2_limits() else {
            return Ok(0);
        };
        let mut replays = 0usize;
        if let Some(chunks) = plan_t2_chunks(b, max_rows, max_kids, max_trunks) {
            if chunks.is_empty() {
                return Ok(0);
            }
            for (r0, r1, k0, k1) in chunks {
                if self.arb_folded {
                    let _ = prepare_t2_range_trunks_only(b, r0, r1, k0, scratch);
                } else {
                    let _ = prepare_t2_range_indices_arb(b, r0, r1, k0, false, scratch);
                }
                materialize_t2_h(b, self.c, true, scratch);
                if self.arb_compact {
                    materialize_t2_arb_compact_meta_for(arb, self.c, self.d_unit, scratch)?;
                } else if self.arb_folded {
                    materialize_t2_arb_folded_meta_for(arb, self.c, self.d_unit, scratch)?;
                } else {
                    materialize_t2_arb_meta(
                        arb,
                        self.d_unit,
                        self.per_side_necro,
                        is_spells_model(self.n_scalars),
                        scratch,
                    );
                }
                let ok = self.tier2_arb(b, arb, r0, r1, k0, k1, false, scratch)?;
                debug_assert!(ok, "arb chunk must fit max g2 bucket");
                replays += usize::from(ok);
            }
            return Ok(replays);
        }
        let mut k0 = 0usize;
        for r in 0..b.n2() {
            let k1 = k0 + b.kids_len[r] as usize;
            scratch.uniq_pos.clear();
            scratch.uniq_pos.push(r as u32);
            scratch.hidx.clear();
            scratch.hidx.push(0);
            materialize_t2_h(b, self.c, true, scratch);
            if self.arb_compact {
                materialize_t2_arb_compact_meta_for(arb, self.c, self.d_unit, scratch)?;
            } else if self.arb_folded {
                materialize_t2_arb_folded_meta_for(arb, self.c, self.d_unit, scratch)?;
            } else {
                materialize_t2_arb_meta(
                    arb,
                    self.d_unit,
                    self.per_side_necro,
                    is_spells_model(self.n_scalars),
                    scratch,
                );
            }
            let mut off = k0;
            let mut ran_row = false;
            while off < k1 || !ran_row {
                let end = (off + max_kids).min(k1);
                if !self.arb_folded {
                    scratch.kid.clear();
                    if off == end {
                        scratch.kid.push(0);
                    } else {
                        scratch.kid.extend_from_slice(&b.kids_flat[off..end]);
                    }
                }
                let ok = self.tier2_arb(b, arb, r, r + 1, off, end, true, scratch)?;
                debug_assert!(ok, "single-row split chunk must fit max g2 bucket");
                replays += usize::from(ok);
                ran_row = true;
                off = end;
                if off >= k1 {
                    break;
                }
            }
            k0 = k1;
        }
        Ok(replays)
    }
}

/// Graph replay phases (ns): tier 1 copy-in+sync, replay (run+sync), copy-out+sync; tier 2 the same.
pub static GRAPH_PROF: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Graph replays served (tier 1, tier 2) and calls that fell back to the
/// plain sessions (tier 1, tier 2).
pub static CG_CALLS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`CG_CALLS`] so far, for status lines (empty with graphs off).
pub fn cg_report() -> String {
    let c: Vec<u64> = CG_CALLS.iter().map(|x| x.load(Relaxed)).collect();
    if c.iter().all(|&x| x == 0) {
        return String::new();
    }
    format!(
        "; CUDA graphs: tier 1 {} replays + {} plain, tier 2 {} + {}",
        c[0], c[2], c[1], c[3]
    )
}

/// Rows a call waits for (`LATTICE_MIN_ROWS`, default 1024) and the
/// longest it waits (`LATTICE_WAIT_US`, default 1500).
fn min_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LATTICE_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024)
    })
}

fn batch_wait() -> std::time::Duration {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_micros(*V.get_or_init(|| {
        std::env::var("LATTICE_WAIT_US")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1500)
    }))
}

/// Merge popped `jobs` into the runner's persistent `all` batch, partitioning
/// tier-1 rows into `[0..all.n1_trunks())` (trunk-needed) followed by
/// `[all.n1_trunks()..all.n1)` (value-only). Records each job's
/// `(m1_tr, m1_vo, m2, mk)` counts, reply sender, and cleared `(Batch, Outs)`.
fn merge_jobs(
    jobs: &mut Vec<Job>,
    sizes: &mut Vec<(usize, usize, usize, usize)>,
    txs: &mut Vec<ReplySender>,
    recycled: &mut Vec<(Batch, Outs)>,
    all: &mut Batch,
) {
    sizes.clear();
    txs.clear();
    recycled.clear();
    let (
        mut tot_n1_tr,
        mut tot_n1_vo,
        mut tot_n2,
        mut tot_kids,
        mut tot_packed,
        mut tot_nscal_f16,
        mut tot_nscal_f32,
    ) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    for j in jobs.iter() {
        let m1_tr = j.batch.n1_trunks();
        let m1_vo = j.batch.n1 - m1_tr;
        let (m2, mk) = (j.batch.n2(), j.batch.total_kids());
        sizes.push((m1_tr, m1_vo, m2, mk));
        tot_n1_tr += m1_tr;
        tot_n1_vo += m1_vo;
        tot_n2 += m2;
        tot_kids += j.batch.kids_flat.len();
        tot_nscal_f32 += j.batch.nscal.len();
        if let Some(a) = &j.batch.arb {
            tot_packed += a.packed_kids.len();
            tot_nscal_f16 += a.nscal_f16.len();
        }
    }
    let ns = jobs.first().map_or(N_SCALARS, |j| j.batch.stride_scalars());
    let is_arb = jobs.first().is_some_and(|j| j.batch.arb.is_some());
    let spells = is_arb && is_spells_model(ns);
    all.clear();
    all.n_scalars = ns;
    if is_arb {
        let mut arb = all.arb.take().unwrap_or_default();
        arb.clear();
        arb.reserve_totals(
            tot_n1_tr + tot_n1_vo,
            tot_n2,
            tot_packed,
            tot_nscal_f16,
            spells,
        );
        all.arb = Some(arb);
        let need_rscal = (tot_n1_tr + tot_n1_vo) * ns;
        if all.rscal.capacity() < need_rscal {
            all.rscal.reserve(need_rscal - all.rscal.len());
        }
        if all.trunk.capacity() < tot_n2 {
            all.trunk.reserve(tot_n2 - all.trunk.len());
        }
        if all.nscal.capacity() < tot_nscal_f32 {
            all.nscal.reserve(tot_nscal_f32 - all.nscal.len());
        }
        if all.kids_flat.capacity() < tot_kids {
            all.kids_flat.reserve(tot_kids - all.kids_flat.len());
        }
        if all.kids_len.capacity() < tot_n2 {
            all.kids_len.reserve(tot_n2 - all.kids_len.len());
        }
    } else {
        all.arb = None;
        all.reserve_totals(tot_n1_tr + tot_n1_vo, tot_n2, tot_kids, ns);
    }
    all.n1 = tot_n1_tr + tot_n1_vo;
    all.n1_val_only = tot_n1_vo;
    let mut tr_off = 0usize;
    for j in jobs.iter_mut() {
        let m1_tr = j.batch.n1_trunks();
        if is_arb {
            let dst_a = all.arb.as_mut().expect("arb batch");
            let src_a = j.batch.arb.as_mut().expect("arb job batch");
            if m1_tr > 0 {
                dst_a
                    .rboard
                    .extend_from_slice(&src_a.rboard[..m1_tr * CELLS]);
                dst_a.rterr.extend_from_slice(&src_a.rterr[..m1_tr * CELLS]);
                dst_a
                    .rreinf
                    .extend_from_slice(&src_a.rreinf[..m1_tr * MAX_ROSTER_SLOTS * 2]);
                if spells && !src_a.rspell.is_empty() {
                    dst_a
                        .rspell
                        .extend_from_slice(&src_a.rspell[..m1_tr * RSPELL_LEN]);
                    dst_a
                        .rdur
                        .extend_from_slice(&src_a.rdur[..m1_tr * RDUR_LEN]);
                }
                dst_a.t1_t0.extend(src_a.t1_t0[..m1_tr].iter().cloned());
                if src_a.t1_hs_meta.len() >= m1_tr {
                    dst_a
                        .t1_hs_meta
                        .extend_from_slice(&src_a.t1_hs_meta[..m1_tr]);
                }
                all.rscal.extend_from_slice(&j.batch.rscal[..m1_tr * ns]);
            }
            dst_a.turn_meta.extend(src_a.turn_meta.drain(..));
            dst_a.nfinal.extend_from_slice(&src_a.nfinal);
            dst_a.nflags.extend_from_slice(&src_a.nflags);
            dst_a.nreinf.extend_from_slice(&src_a.nreinf);
            if spells {
                dst_a.nspell.extend_from_slice(&src_a.nspell);
                dst_a.ndur.extend_from_slice(&src_a.ndur);
            }
            if !src_a.nscal_f16.is_empty() {
                dst_a.nscal_f16.extend_from_slice(&src_a.nscal_f16);
            }
            if !src_a.packed_kids.is_empty() {
                dst_a.packed_kids.extend_from_slice(&src_a.packed_kids);
            }
        } else {
            if m1_tr > 0 {
                all.ridx
                    .extend_from_slice(&j.batch.ridx[..m1_tr * MAX_ACTIVE]);
                all.rscal.extend_from_slice(&j.batch.rscal[..m1_tr * ns]);
            }
            all.nidx.extend_from_slice(&j.batch.nidx);
        }
        all.trunk.extend(j.batch.trunk.drain(..).map(|t| match t {
            TrunkSrc::Row(i) => {
                debug_assert!(
                    i < m1_tr,
                    "TrunkSrc::Row({i}) must lie within trunk-needed prefix ({m1_tr})"
                );
                TrunkSrc::Row(i + tr_off)
            }
            g => g,
        }));
        if !j.batch.nscal.is_empty() {
            all.nscal.extend_from_slice(&j.batch.nscal);
        }
        if !j.batch.kids_flat.is_empty() {
            all.kids_flat.extend_from_slice(&j.batch.kids_flat);
        }
        all.kids_len.extend_from_slice(&j.batch.kids_len);
        if all.slots == 0 {
            all.slots = j.batch.slots;
        }
        tr_off += m1_tr;
    }
    for mut j in jobs.drain(..) {
        let m1_tr = j.batch.n1_trunks();
        if m1_tr < j.batch.n1 {
            if is_arb {
                let dst_a = all.arb.as_mut().expect("arb batch");
                let src_a = j.batch.arb.as_mut().expect("arb job batch");
                dst_a
                    .rboard
                    .extend_from_slice(&src_a.rboard[m1_tr * CELLS..]);
                dst_a
                    .rterr
                    .extend_from_slice(&src_a.rterr[m1_tr * CELLS..]);
                dst_a
                    .rreinf
                    .extend_from_slice(&src_a.rreinf[m1_tr * MAX_ROSTER_SLOTS * 2..]);
                if spells && !src_a.rspell.is_empty() {
                    dst_a
                        .rspell
                        .extend_from_slice(&src_a.rspell[m1_tr * RSPELL_LEN..]);
                    dst_a
                        .rdur
                        .extend_from_slice(&src_a.rdur[m1_tr * RDUR_LEN..]);
                }
                dst_a.t1_t0.extend(src_a.t1_t0.drain(m1_tr..));
                if src_a.t1_hs_meta.len() > m1_tr {
                    dst_a
                        .t1_hs_meta
                        .extend_from_slice(&src_a.t1_hs_meta[m1_tr..]);
                }
            } else {
                all.ridx
                    .extend_from_slice(&j.batch.ridx[m1_tr * MAX_ACTIVE..]);
            }
            all.rscal.extend_from_slice(&j.batch.rscal[m1_tr * ns..]);
        }
        txs.push(j.tx);
        j.batch.clear();
        j.out.clear();
        recycled.push((j.batch, j.out));
    }
}

/// Swap runner's `scratch.out_*` into a pooled `Arc<SharedOutLease>` and deliver
/// lightweight [`SharedOutSlice`] descriptors to each job (**zero** float `memcpy`s on runner).
fn split_outputs(
    all: &Batch,
    scratch: &mut RunScratch,
    sizes: &[(usize, usize, usize, usize)],
    txs: &mut Vec<ReplySender>,
    recycled: &mut Vec<(Batch, Outs)>,
) {
    let mut next = {
        let mut g = scratch.out_pool.lock().unwrap_or_else(|p| p.into_inner());
        g.pop().unwrap_or_default()
    };
    next.clear();
    swap(&mut scratch.out_v1, &mut next.v1);
    swap(&mut scratch.out_h_flat, &mut next.h_flat);
    next.h_stride = scratch.out_h_stride;
    swap(&mut scratch.out_logit, &mut next.logit);
    swap(&mut scratch.out_value, &mut next.value);
    swap(&mut scratch.out_kid_lv, &mut next.kid_lv);
    swap(&mut scratch.out_v2, &mut next.v2);
    swap(&mut scratch.out_energy, &mut next.energy);
    next.kids_len.extend_from_slice(&all.kids_len);
    let shared = Arc::new(SharedOutLease {
        buf: Some(next),
        pool: Arc::clone(&scratch.out_pool),
    });

    let mut o1_tr = 0usize;
    let mut o1_vo = all.n1_trunks();
    let mut o2 = 0usize;
    let mut ok = 0usize;
    let have_prebuilt_h = !scratch.out_h.is_empty();
    let mut h_iter = scratch.out_h.drain(..);
    for ((tx, (b, mut part)), &(m1_tr, m1_vo, m2, mk)) in
        txs.drain(..).zip(recycled.drain(..)).zip(sizes.iter())
    {
        part.clear();
        if have_prebuilt_h {
            part.h.extend(h_iter.by_ref().take(m1_tr));
        }
        part.shared = Some(SharedOutSlice {
            shared: Arc::clone(&shared),
            o1_tr,
            m1_tr,
            o1_vo,
            m1_vo,
            o2,
            m2,
            ok,
            mk,
        });
        part.recycle = Some(b);
        o1_tr += m1_tr;
        o1_vo += m1_vo;
        o2 += m2;
        ok += mk;
        tx.send(Ok(part));
    }
}

/// Zero-copy single-job output handoff: avoids `merge_jobs` input copies AND
/// `split_outputs` float copies while returning the worker's own `Batch` buffer.
fn split_outputs_single(mut j: Job, scratch: &mut RunScratch) {
    let m1_tr = j.batch.n1_trunks();
    let m1_vo = j.batch.n1 - m1_tr;
    let m2 = j.batch.n2();
    let mk = j.batch.total_kids();
    let mut next = {
        let mut g = scratch.out_pool.lock().unwrap_or_else(|p| p.into_inner());
        g.pop().unwrap_or_default()
    };
    next.clear();
    swap(&mut scratch.out_v1, &mut next.v1);
    swap(&mut scratch.out_h_flat, &mut next.h_flat);
    next.h_stride = scratch.out_h_stride;
    swap(&mut scratch.out_logit, &mut next.logit);
    swap(&mut scratch.out_value, &mut next.value);
    swap(&mut scratch.out_kid_lv, &mut next.kid_lv);
    swap(&mut scratch.out_v2, &mut next.v2);
    swap(&mut scratch.out_energy, &mut next.energy);
    next.kids_len.extend_from_slice(&j.batch.kids_len);
    let shared = Arc::new(SharedOutLease {
        buf: Some(next),
        pool: Arc::clone(&scratch.out_pool),
    });

    j.batch.clear();
    j.out.clear();
    if !scratch.out_h.is_empty() {
        j.out.h.extend(scratch.out_h.drain(..));
    }
    j.out.shared = Some(SharedOutSlice {
        shared,
        o1_tr: 0,
        m1_tr,
        o1_vo: m1_tr,
        m1_vo,
        o2: 0,
        m2,
        ok: 0,
        mk,
    });
    j.out.recycle = Some(j.batch);
    j.tx.send(Ok(j.out));
}

/// Wait for and pop a non-empty batch of jobs from `q`, incrementing `q.busy`.
/// Returns `false` when the queue is closed and drained.
fn pop_batch_from_queue(q: &Queue, jobs: &mut Vec<Job>) -> bool {
    let sessions = q.sessions.load(Relaxed);
    pop_batch_from_queue_cfg(
        q,
        jobs,
        pipe_single_us(),
        t1_coalesce_target(),
        t1_gather_us_for(sessions),
        t2_bucket_align_on(),
        t2_idle_us(),
        t2_idle_min_rows(),
    )
}

#[cfg(test)]
fn pop_batch_from_queue_with(q: &Queue, jobs: &mut Vec<Job>, single_us: u64) -> bool {
    let sessions = q.sessions.load(Relaxed);
    pop_batch_from_queue_cfg(
        q,
        jobs,
        single_us,
        t1_coalesce_target(),
        t1_gather_us_for(sessions),
        t2_bucket_align_on(),
        0,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn pop_batch_from_queue_cfg(
    q: &Queue,
    jobs: &mut Vec<Job>,
    single_us: u64,
    t1_target: usize,
    t1_gather_us: u64,
    bucket_align: bool,
    t2_idle_us: u64,
    t2_idle_min: usize,
) -> bool {
    jobs.clear();
    let t1_cap = {
        let mb = q.t1_max_b.load(Relaxed);
        if mb > 0 { mb.min(MAX_ROWS) } else { MAX_ROWS }
    };
    let eff_t1_target = t1_target.max(1).min(t1_cap);
    let t1_gather = Duration::from_micros(t1_gather_us);
    let t1_buckets = q.t1_buckets.get().map(Vec::as_slice).unwrap_or(&[]);
    let t1_align = bucket_align && t1_bucket_align_on();
    let t2_buckets = q.t2_buckets.get().map(Vec::as_slice).unwrap_or(&[]);
    let mut g = q.q.lock().unwrap_or_else(|p| p.into_inner());
    loop {
        while g.is_empty() {
            if q.closed.load(Acquire) {
                return false;
            }
            g.idle_waiters += 1;
            g = q.cv.wait(g).unwrap_or_else(|p| p.into_inner());
            g.idle_waiters -= 1;
        }
        let now = Instant::now();
        let eff_t1_gather_for = |g: &QueueInner, busy: usize| -> Duration {
            let mut d = t1_gather;
            if g.queued_t1_n2 > 0 {
                d = d.min(Duration::from_micros(T1_MIXED_GATHER_CAP_US));
            }
            if busy == 0 && g.t2_jobs.is_empty() {
                d = d.min(Duration::from_micros(T1_IDLE_GATHER_CAP_US));
            }
            d
        };
        let t1_is_ready = |g: &QueueInner, now: Instant| -> bool {
            let Some(front) = g.t1_jobs.front() else {
                return false;
            };
            if t1_gather_us == 0 || q.closed.load(Acquire) || g.queued_n1 >= eff_t1_target {
                return true;
            }
            let busy = q.busy.load(Acquire);
            now.saturating_duration_since(front.enqueued_at) >= eff_t1_gather_for(g, busy)
        };
        if t1_is_ready(&g, now) {
            let (mut t1, mut t2) = (0usize, 0usize);
            while let Some(j) = g.t1_jobs.front() {
                if !jobs.is_empty()
                    && (t1 + j.batch.n1 > t1_cap
                        || t2 + j.batch.n2() > MAX_ROWS
                        || (t1_align && should_stop_t1_bucket_align(t1, j.batch.n1, t1_buckets)))
                {
                    break;
                }
                let popped = g.t1_jobs.pop_front().expect("t1 front");
                let j_n2 = popped.batch.n2();
                t1 += popped.batch.n1;
                t2 += j_n2;
                g.queued_n1 -= popped.batch.n1;
                g.queued_t1_n2 -= j_n2;
                g.queued_rows -= popped.batch.rows();
                jobs.push(popped);
            }
            if jobs.is_empty() {
                continue;
            }
            q.busy.fetch_add(1, AcqRel);
            let wake_more = !g.is_empty()
                && (g.idle_waiters > 0 || g.gather_waiters > 0 || g.t1_waiters > 0);
            drop(g);
            if wake_more {
                q.cv.notify_one();
            }
            return true;
        }
        if !g.t2_jobs.is_empty() {
            let pipe = pipe_on();
            let sessions = q.sessions.load(Relaxed);
            let single_gather = pipe && single_us > 0 && sessions <= 1;
            let idle_gather = pipe && t2_idle_us > 0 && t2_idle_min > 0 && sessions >= 2;
            let t2_idle_dur = Duration::from_micros(t2_idle_us);
            let wait_cap = if single_gather {
                pipe_cap().min(Duration::from_micros(single_us))
            } else if pipe {
                pipe_cap()
            } else {
                batch_wait()
            };
            let deadline = now + wait_cap;
            loop {
                let now = Instant::now();
                if g.t2_jobs.is_empty() || t1_is_ready(&g, now) {
                    break;
                }
                let queued = g.queued_t2_only;
                let front_enq = g.t2_jobs.front().expect("t2 front").enqueued_at;
                let (wait_target, extra_cap) = if pipe {
                    let busy = q.busy.load(Acquire);
                    let target = pipe_target(q, if single_gather { busy.max(1) } else { busy });
                    if q.closed.load(Acquire) {
                        PIPE_FIRES[0].fetch_add(1, Relaxed);
                        break;
                    }
                    if busy == 0 && !single_gather {
                        let eff_idle_min = effective_t2_idle_min(q, t2_idle_min);
                        let elapsed = now.saturating_duration_since(front_enq);
                        if !idle_gather || queued >= eff_idle_min || elapsed >= t2_idle_dur {
                            let busy_target = pipe_target(q, 1);
                            let why = if queued >= MAX_ROWS {
                                3
                            } else if !idle_gather {
                                0
                            } else if queued >= eff_idle_min {
                                if queued >= busy_target { 1 } else { 0 }
                            } else {
                                2
                            };
                            PIPE_FIRES[why].fetch_add(1, Relaxed);
                            break;
                        }
                        let rem = t2_idle_dur.saturating_sub(elapsed);
                        (eff_idle_min, Some(rem))
                    } else {
                        let why = if queued >= MAX_ROWS {
                            Some(3)
                        } else if queued >= target {
                            Some(1)
                        } else if now >= deadline {
                            Some(2)
                        } else {
                            None
                        };
                        if let Some(i) = why {
                            PIPE_FIRES[i].fetch_add(1, Relaxed);
                            break;
                        }
                        (target, None)
                    }
                } else {
                    let target = min_rows();
                    if queued >= target || now >= deadline || q.closed.load(Acquire) {
                        break;
                    }
                    (target, None)
                };
                let mut wait_dur = match extra_cap {
                    Some(rem) => rem,
                    None => deadline.saturating_duration_since(now),
                };
                if let Some(front) = g.t1_jobs.front() {
                    let busy = q.busy.load(Acquire);
                    let t1_rem = eff_t1_gather_for(&g, busy)
                        .saturating_sub(now.saturating_duration_since(front.enqueued_at));
                    wait_dur = wait_dur.min(t1_rem);
                }
                if wait_dur.is_zero() {
                    break;
                }
                g.gather_waiters += 1;
                g.gather_target = g.gather_target.min(wait_target);
                g = q
                    .cv
                    .wait_timeout(g, wait_dur)
                    .unwrap_or_else(|p| p.into_inner())
                    .0;
                g.gather_waiters -= 1;
                if g.gather_waiters == 0 {
                    g.gather_target = usize::MAX;
                }
            }
            if t1_is_ready(&g, Instant::now()) {
                continue;
            }
            let (mut t2, mut t2_kids) = (0usize, 0usize);
            while let Some(j) = g.t2_jobs.front() {
                let j_rows = j.batch.n2();
                let j_kids = j.batch.total_kids();
                if !jobs.is_empty() {
                    if t2 + j_rows > MAX_ROWS {
                        break;
                    }
                    if bucket_align
                        && should_stop_t2_bucket_align(t2, t2_kids, j_rows, j_kids, t2_buckets)
                    {
                        break;
                    }
                }
                let popped = g.t2_jobs.pop_front().expect("t2 front");
                t2 += j_rows;
                t2_kids += j_kids;
                g.queued_t2_only -= j_rows;
                g.queued_rows -= popped.batch.rows();
                jobs.push(popped);
            }
            if jobs.is_empty() {
                continue;
            }
            q.busy.fetch_add(1, AcqRel);
            let wake_more = !g.is_empty()
                && (g.idle_waiters > 0 || g.gather_waiters > 0 || g.t1_waiters > 0);
            drop(g);
            if wake_more {
                q.cv.notify_one();
            }
            return true;
        }
        // Only `t1_jobs` is non-empty and not yet ready: micro-wait up to `eff_t1_gather_for`
        // for additional `n1 > 0` jobs, waking immediately on target hit, pure-T2 arrival,
        // GPU-idle transition, mixed-job arrival, or queue close.
        let Some(front) = g.t1_jobs.front() else {
            continue;
        };
        let busy = q.busy.load(Acquire);
        let rem = eff_t1_gather_for(&g, busy)
            .saturating_sub(now.saturating_duration_since(front.enqueued_at));
        if rem.is_zero() {
            continue;
        }
        g.t1_waiters += 1;
        g.t1_gather_target = g.t1_gather_target.min(eff_t1_target);
        g = q
            .cv
            .wait_timeout(g, rem)
            .unwrap_or_else(|p| p.into_inner())
            .0;
        g.t1_waiters -= 1;
        if g.t1_waiters == 0 {
            g.t1_gather_target = usize::MAX;
        }
    }
}

/// Update the adaptive wave estimate, release `q.busy`, and wake a gathering
/// runner only if the lower busy count or wave allows it to fire now.
fn finish_batch_on_queue(q: &Queue, enq0: u64) {
    let wave = q.enq_rows.load(Relaxed).saturating_sub(enq0);
    let w = q.wave16.load(Relaxed);
    let nw = if w == 0 {
        16 * wave
    } else {
        (15 * w + 16 * wave) / 16
    };
    q.wave16.store(nw, Relaxed);
    PIPE_WAVE.store(nw / 16, Relaxed);
    let prev_busy = q.busy.fetch_sub(1, AcqRel);
    if pipe_on() {
        let idle_active =
            t2_idle_us() > 0 && t2_idle_min_rows() > 0 && q.sessions.load(Relaxed) >= 2;
        let wake = {
            let mut g = q.q.lock().unwrap_or_else(|p| p.into_inner());
            let busy = q.busy.load(Acquire);
            if g.gather_waiters > 0 {
                let target = pipe_target(q, busy);
                let eff_target = if busy == 0 && idle_active {
                    target.min(effective_t2_idle_min(q, t2_idle_min_rows()))
                } else {
                    target
                };
                g.gather_target = g.gather_target.min(eff_target);
                busy == 0 || g.queued_t2_only >= target
            } else if busy == 0 && g.t1_waiters > 0 && g.t2_jobs.is_empty() {
                true
            } else {
                prev_busy == 1 && !g.is_empty() && g.idle_waiters > 0
            }
        };
        if wake {
            q.cv.notify_all();
        }
    } else if prev_busy == 1 {
        let wake = {
            let g = q.q.lock().unwrap_or_else(|p| p.into_inner());
            g.t1_waiters > 0 && g.t2_jobs.is_empty()
        };
        if wake {
            q.cv.notify_all();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn runner(
    mut plain: PlainSessions,
    mut graphs: Option<Graphs>,
    c: usize,
    gather: bool,
    arb_folded: bool,
    arb_compact: bool,
    has_t2_energy: bool,
    per_side_necro: bool,
    d_unit: usize,
    q: &Queue,
) {
    let mut jobs: Vec<Job> = Vec::new();
    let mut sizes: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut txs: Vec<ReplySender> = Vec::new();
    let mut recycled: Vec<(Batch, Outs)> = Vec::new();
    let mut all = Batch::default();
    let mut scratch = RunScratch::default();
    loop {
        if !pop_batch_from_queue(q, &mut jobs) {
            // TensorRT sessions can abort the process at teardown
            // (see `ort_net::OrtNet`'s drop): drop cached host trunk Arcs first,
            // then leak the graphs' TRT sessions.
            if let Some(mut gr) = graphs.take() {
                gr.clear_hs_cache();
                forget(gr);
            }
            return;
        }
        let enq0 = q.enq_rows.load(Relaxed);
        let t0 = Instant::now();
        if jobs.len() == 1 {
            let mut j = jobs.pop().expect("single job");
            let rows = j.batch.rows();
            hist_add(0, j.batch.n1);
            hist_add(1, j.batch.n2());
            hist_add(2, j.batch.total_kids());
            RUN_PROF[0].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
            let res = run_batch(
                &mut plain,
                graphs.as_mut(),
                c,
                gather,
                arb_folded,
                arb_compact,
                has_t2_energy,
                per_side_necro,
                d_unit,
                &j.batch,
                &mut scratch,
            );
            j.batch.trunk.clear();
            if let Some(a) = &mut j.batch.arb {
                a.turn_meta.clear();
                a.t1_t0.clear();
            }
            finish_batch_on_queue(q, enq0);
            match res {
                Ok(()) => {
                    let t2 = Instant::now();
                    RUN_PROF[4].fetch_add(1, Relaxed);
                    RUN_PROF[5].fetch_add(rows as u64, Relaxed);
                    split_outputs_single(j, &mut scratch);
                    RUN_PROF[2].fetch_add(t2.elapsed().as_nanos() as u64, Relaxed);
                }
                Err(err) => {
                    scratch.out_h.clear();
                    scratch.out_h_flat.clear();
                    scratch.out_kid_lv.clear();
                    j.tx.send(Err(anyhow!("{err}")));
                }
            }
            continue;
        }
        merge_jobs(&mut jobs, &mut sizes, &mut txs, &mut recycled, &mut all);
        let rows = all.rows();
        hist_add(0, all.n1);
        hist_add(1, all.n2());
        hist_add(2, all.total_kids());
        RUN_PROF[0].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        let res = run_batch(
            &mut plain,
            graphs.as_mut(),
            c,
            gather,
            arb_folded,
            arb_compact,
            has_t2_energy,
            per_side_necro,
            d_unit,
            &all,
            &mut scratch,
        );
        // Release `Trunk` / `ArbTurnMeta` / `T0Out` Arcs immediately so runner never pins them while idle.
        all.trunk.clear();
        if let Some(a) = &mut all.arb {
            a.turn_meta.clear();
            a.t1_t0.clear();
        }
        // GPU work is done: release `q.busy` and wake any waiting runner BEFORE
        // `split_outputs` (`all`/`scratch` are runner-local).
        finish_batch_on_queue(q, enq0);
        match res {
            Ok(()) => {
                let t2 = Instant::now();
                RUN_PROF[4].fetch_add(1, Relaxed);
                RUN_PROF[5].fetch_add(rows as u64, Relaxed);
                split_outputs(&all, &mut scratch, &sizes, &mut txs, &mut recycled);
                RUN_PROF[2].fetch_add(t2.elapsed().as_nanos() as u64, Relaxed);
            }
            Err(err) => {
                scratch.out_h.clear();
                scratch.out_h_flat.clear();
                scratch.out_kid_lv.clear();
                recycled.clear();
                for tx in txs.drain(..) {
                    tx.send(Err(anyhow!("{err}")));
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ModelMeta {
    c_trunk: usize,
    c_hs: usize,
    gather: bool,
    value_prior_tau: f32,
    prior_temp: f32,
    lview: bool,
    lview_v2: bool,
    arb_roster: bool,
    arb_folded: bool,
    arb_compact: bool,
    has_t2_energy: bool,
    per_side_necro: bool,
    d_unit: usize,
    t1_int8: bool,
    t1_fp8: bool,
    sparse_planes: usize,
    n_scalars: usize,
    lv_slots: usize,
    bootstrap_match_equity: bool,
}

impl ModelMeta {
    #[inline]
    fn t1_quant(&self) -> T1Quant {
        if self.t1_fp8 {
            T1Quant::Fp8
        } else if self.t1_int8 {
            T1Quant::Int8
        } else {
            T1Quant::Fp16
        }
    }
}

/// Apply the `LATTICE_T1_INT8=0` runtime kill-switch to `meta_t1_int8`.
fn t1_int8_enabled_with_env(meta_t1_int8: bool, env_val: Option<&str>) -> bool {
    if !meta_t1_int8 {
        return false;
    }
    if let Some(raw) = env_val {
        let v = raw.trim();
        if v == "0" || v.eq_ignore_ascii_case("false") {
            return false;
        }
    }
    true
}

/// Apply the `LATTICE_T1_FP8=0` runtime kill-switch to `meta_t1_fp8`.
fn t1_fp8_enabled_with_env(meta_t1_fp8: bool, env_val: Option<&str>) -> bool {
    t1_int8_enabled_with_env(meta_t1_fp8, env_val)
}

fn parse_model_meta(dir: &Path) -> Result<ModelMeta> {
    let meta: Value = from_str(&read_to_string(dir.join("lattice.json"))?)?;
    let c_trunk = meta["c_trunk"]
        .as_u64()
        .ok_or_else(|| anyhow!("lattice.json has no c_trunk"))? as usize;
    let gather = meta["trunk_gather"].as_bool().unwrap_or(false);
    let value_prior_tau = meta["value_prior_tau"].as_f64().unwrap_or(0.0) as f32;
    let prior_temp = meta["prior_temp"].as_f64().unwrap_or(1.0) as f32;
    let full_meta: Option<Value> = read_to_string(dir.join("meta.json"))
        .ok()
        .and_then(|s| from_str(&s).ok());
    let arb_roster = meta["arb_roster"]
        .as_bool()
        .or_else(|| full_meta.as_ref().and_then(|m| m["arb_roster"].as_bool()))
        .unwrap_or(false);
    let arb_folded = meta["arb_folded"]
        .as_bool()
        .or_else(|| full_meta.as_ref().and_then(|m| m["arb_folded"].as_bool()))
        .unwrap_or(false);
    let arb_compact = meta["arb_compact"]
        .as_bool()
        .or_else(|| full_meta.as_ref().and_then(|m| m["arb_compact"].as_bool()))
        .unwrap_or(false);
    let has_t2_energy = arb_compact && dir.join("tier2_energy.onnx").is_file();
    ensure!(
        !arb_folded || arb_roster,
        "arb_folded=true requires arb_roster=true in {}",
        dir.display()
    );
    ensure!(
        !arb_compact || arb_folded,
        "arb_compact=true requires arb_folded=true in {}",
        dir.display()
    );
    let c_hs = meta["c_hs"]
        .as_u64()
        .or_else(|| full_meta.as_ref().and_then(|m| m["c_hs"].as_u64()))
        .map(|v| v as usize)
        .unwrap_or(c_trunk);
    ensure!(
        c_hs > 0,
        "unsupported c_hs {c_hs} in {} (must be > 0)",
        dir.display()
    );
    let d_unit = meta["d_unit"]
        .as_u64()
        .or_else(|| full_meta.as_ref().and_then(|m| m["d_unit"].as_u64()))
        .map(|v| v as usize)
        .unwrap_or(D_UNIT_LEGACY);
    ensure!(
        d_unit == D_UNIT_LEGACY
            || d_unit == D_UNIT
            || d_unit == D_UNIT_SPELLS
            || d_unit == D_UNIT_SPELLS_FULL,
        "unsupported d_unit {d_unit} in {} (supported: {D_UNIT_LEGACY}, {D_UNIT}, {D_UNIT_SPELLS}, or {D_UNIT_SPELLS_FULL})",
        dir.display()
    );
    let lview_v2 = arb_roster
        || full_meta
            .as_ref()
            .and_then(|m| m["lview_v2"].as_bool())
            .or_else(|| meta["lview_v2"].as_bool())
            .unwrap_or(false);
    let lview = arb_roster
        || meta["lview"].as_bool().unwrap_or(false)
        || full_meta
            .as_ref()
            .and_then(|m| m["lview"].as_bool())
            .unwrap_or(false)
        || lview_v2;
    let sparse_planes = meta["sparse_planes"]
        .as_u64()
        .or_else(|| full_meta.as_ref().and_then(|m| m["sparse_planes"].as_u64()))
        .map(|v| v as usize)
        .unwrap_or(DEFAULT_SPARSE_PLANES);
    ensure!(
        sparse_planes > 0 && sparse_planes <= SPARSE_PLANES,
        "unsupported sparse_planes {sparse_planes} in {} (supported: 1..={SPARSE_PLANES})",
        dir.display()
    );
    let (n_scalars, lv_slots, per_side_necro) = if arb_roster {
        let ns = meta["n_global_scalars"]
            .as_u64()
            .or_else(|| meta["n_scalars"].as_u64())
            .or_else(|| {
                full_meta
                    .as_ref()
                    .and_then(|m| m["n_global_scalars"].as_u64())
            })
            .map(|v| v as usize)
            .unwrap_or(N_GLOBAL_SCALARS_S18);
        ensure!(
            matches!(
                ns,
                N_GLOBAL_SCALARS_S18
                    | N_GLOBAL_SCALARS_S22
                    | N_GLOBAL_SCALARS_S36
                    | N_GLOBAL_SCALARS_S50
            ),
            "unsupported arb_roster n_global_scalars {ns} in {} (supported: {N_GLOBAL_SCALARS_S18}, {N_GLOBAL_SCALARS_S22}, {N_GLOBAL_SCALARS_S36}, or {N_GLOBAL_SCALARS_S50})",
            dir.display()
        );
        let psn = meta["per_side_necro"]
            .as_bool()
            .or_else(|| full_meta.as_ref().and_then(|m| m["per_side_necro"].as_bool()))
            .unwrap_or(false);
        ensure!(
            psn == (ns >= N_GLOBAL_SCALARS_S22),
            "arb_roster per_side_necro ({psn}) must equal (n_global_scalars >= {N_GLOBAL_SCALARS_S22}) for n_global_scalars={ns} in {}",
            dir.display()
        );
        let default_ls = if ns == N_GLOBAL_SCALARS_S50 {
            if d_unit >= D_UNIT_SPELLS_FULL {
                NET_SLOTS_ARB_K104
            } else {
                NET_SLOTS_ARB_K98
            }
        } else if ns == N_GLOBAL_SCALARS_S36 {
            NET_SLOTS_ARB_K73
        } else {
            NET_SLOTS_ARB_K67
        };
        let ls = meta["lv_slots"]
            .as_u64()
            .or_else(|| full_meta.as_ref().and_then(|m| m["lv_slots"].as_u64()))
            .map(|v| v as usize)
            .unwrap_or(default_ls);
        ensure!(
            matches!(
                (ns, ls),
                (N_GLOBAL_SCALARS_S18, NET_SLOTS_ARB_K67)
                    | (N_GLOBAL_SCALARS_S22, NET_SLOTS_ARB_K67)
                    | (N_GLOBAL_SCALARS_S36, NET_SLOTS_ARB_K73)
                    | (N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K98)
                    | (N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K104)
            ),
            "unsupported arb_roster (n_global_scalars={ns}, lv_slots={ls}) in {} (supported: (18, 67), (22, 67), (36, 73), (50, 98), (50, 104))",
            dir.display()
        );
        if ns == N_GLOBAL_SCALARS_S50 {
            let valid_pair = (ls == NET_SLOTS_ARB_K98 && d_unit == D_UNIT_SPELLS)
                || (ls == NET_SLOTS_ARB_K104 && d_unit == D_UNIT_SPELLS_FULL);
            ensure!(
                valid_pair,
                "s50 spells model requires (lv_slots, d_unit) in {{({NET_SLOTS_ARB_K98}, {D_UNIT_SPELLS}), ({NET_SLOTS_ARB_K104}, {D_UNIT_SPELLS_FULL})}} in {} (got ({ls}, {d_unit}))",
                dir.display()
            );
            ensure!(
                arb_compact,
                "s50 spells model requires arb_compact=true in {}",
                dir.display()
            );
        } else {
            ensure!(
                d_unit != D_UNIT_SPELLS && d_unit != D_UNIT_SPELLS_FULL,
                "d_unit={d_unit} requires n_global_scalars={N_GLOBAL_SCALARS_S50} in {} (got {ns})",
                dir.display()
            );
        }
        (ns, ls, psn)
    } else {
        let ns = meta["n_scalars"]
            .as_u64()
            .or_else(|| full_meta.as_ref().and_then(|m| m["n_scalars"].as_u64()))
            .map(|v| v as usize)
            .unwrap_or(N_SCALARS_S16);
        ensure!(
            ns == N_SCALARS_S16 || ns == N_SCALARS,
            "unsupported n_scalars {ns} in {} (supported: {N_SCALARS_S16} or {N_SCALARS})",
            dir.display()
        );
        let ls = meta["lv_slots"]
            .as_u64()
            .or_else(|| full_meta.as_ref().and_then(|m| m["lv_slots"].as_u64()))
            .map(|v| v as usize)
            .unwrap_or(NET_SLOTS_V46);
        ensure!(
            ls == NET_SLOTS_V46 || ls == NET_SLOTS,
            "unsupported lv_slots {ls} in {} (supported: {NET_SLOTS_V46} or {NET_SLOTS})",
            dir.display()
        );
        (ns, ls, false)
    };
    let bootstrap_match_equity = meta["bootstrap_match_equity"]
        .as_bool()
        .or_else(|| {
            full_meta
                .as_ref()
                .and_then(|m| m["bootstrap_match_equity"].as_bool())
        })
        .unwrap_or(false);
    let quant_str = meta["t1_quant"]
        .as_str()
        .or_else(|| full_meta.as_ref().and_then(|m| m["t1_quant"].as_str()));
    let meta_t1_int8 = meta["t1_int8"]
        .as_bool()
        .or_else(|| full_meta.as_ref().and_then(|m| m["t1_int8"].as_bool()))
        .unwrap_or(false)
        || quant_str.is_some_and(|s| s.eq_ignore_ascii_case("int8"));
    let meta_t1_fp8 = meta["t1_fp8"]
        .as_bool()
        .or_else(|| full_meta.as_ref().and_then(|m| m["t1_fp8"].as_bool()))
        .unwrap_or(false)
        || quant_str.is_some_and(|s| s.eq_ignore_ascii_case("fp8"));
    ensure!(
        !(meta_t1_int8 && meta_t1_fp8),
        "model metadata in {} cannot enable both t1_int8 and t1_fp8",
        dir.display()
    );
    let t1_int8_env = env_var("LATTICE_T1_INT8").ok();
    let t1_int8 = t1_int8_enabled_with_env(meta_t1_int8, t1_int8_env.as_deref());
    let t1_fp8_env = env_var("LATTICE_T1_FP8").ok();
    let t1_fp8 = t1_fp8_enabled_with_env(meta_t1_fp8, t1_fp8_env.as_deref());
    Ok(ModelMeta {
        c_trunk,
        c_hs,
        gather,
        value_prior_tau,
        prior_temp,
        lview,
        lview_v2,
        arb_roster,
        arb_folded,
        arb_compact,
        has_t2_energy,
        per_side_necro,
        d_unit,
        t1_int8,
        t1_fp8,
        sparse_planes,
        n_scalars,
        lv_slots,
        bootstrap_match_equity,
    })
}

/// Source of a value-only Tier-1 query result in [`PreparedBatch`].
#[derive(Clone, Copy, Debug, PartialEq)]
enum ValOnlySrc {
    Cached(f32),
    TrunkRow(usize),
    ValRow(usize),
}

struct PreparedBatch {
    batch: Batch,
    out: Outs,
    live_trunk: Vec<usize>,
    val_only_plan: Vec<(usize, ValOnlySrc)>,
    val_only_store: Vec<(u128, ValOnlySrc)>,
    hits: Vec<Option<ExpandOut>>,
    keys: Vec<Option<u128>>,
    computed: Vec<Option<usize>>,
}

struct PrepareScratch {
    act: Vec<u16>,
    root_act: Vec<u16>,
    root_row: HashMap<usize, usize, FastFixedState>,
    root_key: HashMap<usize, u128, FastFixedState>,
    base_cache: HashMap<usize, BasePrecomp, FastFixedState>,
}

impl Default for PrepareScratch {
    fn default() -> Self {
        PrepareScratch {
            act: Vec::with_capacity(MAX_ACTIVE),
            root_act: Vec::with_capacity(MAX_ACTIVE),
            root_row: HashMap::with_hasher(FastFixedState::with_seed(0x726f_6f74_726f_7731)),
            root_key: HashMap::with_hasher(FastFixedState::with_seed(0x726f_6f74_6b65_7931)),
            base_cache: HashMap::with_hasher(FastFixedState::with_seed(0x6261_7365_7072_6531)),
        }
    }
}

thread_local! {
    /// Per-worker reusable scratch maps/vecs for [`prepare_batch`] (zero
    /// per-submit `HashMap` or `Vec<u16>` heap allocations).
    static PREP_SCRATCH: RefCell<PrepareScratch> = RefCell::new(PrepareScratch::default());
}

#[cfg(test)]
fn prepare_batch(
    reqs: &[ExpandReq],
    states: &[&StepState],
    state_trunks: &[bool],
    lv: bool,
    lv2: bool,
    value_prior_tau: f32,
    cache: Option<&T2Cache>,
) -> PreparedBatch {
    prepare_batch_with_planes(
        reqs,
        states,
        state_trunks,
        lv,
        lv2,
        SPARSE_PLANES,
        N_SCALARS,
        NET_SLOTS,
        value_prior_tau,
        cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn prepare_batch_with_planes(
    reqs: &[ExpandReq],
    states: &[&StepState],
    state_trunks: &[bool],
    lv: bool,
    lv2: bool,
    sparse_planes: usize,
    n_scalars: usize,
    lv_slots: usize,
    value_prior_tau: f32,
    cache: Option<&T2Cache>,
) -> PreparedBatch {
    let pad = (sparse_planes * CELLS) as i32;
    let BatchBundle {
        batch: mut b,
        out,
    } = take_bundle();
    b.clear();
    b.arb = None;
    b.slots = if lv { lv_slots } else { SLOTS };
    b.n_scalars = n_scalars;
    // Partition tier-1 rows: trunk-needed states + uncached expansion roots
    // in `[0..n1_trunks())`, then value-only states in `[n1_trunks()..n1)`.
    let mut live_trunk = Vec::new();
    let mut live_val_only = Vec::new();
    for (i, s) in states.iter().enumerate() {
        if !s.is_terminal() {
            if state_trunks.get(i).copied().unwrap_or(true) {
                live_trunk.push(i);
            } else {
                live_val_only.push(i);
            }
        }
    }
    let tot_slots: usize = reqs.iter().map(|r| r.slots.len()).sum();
    b.reserve_totals(
        live_trunk.len() + live_val_only.len(),
        reqs.len(),
        tot_slots,
        n_scalars,
    );
    let mut sc = [0f32; N_SCALARS];
    // Per request a cache hit, or None: its row is in the batch (`keys`
    // parallel to the rows: what to store it under).
    let mut hits: Vec<Option<ExpandOut>> = Vec::with_capacity(reqs.len());
    let mut keys: Vec<Option<u128>> = Vec::with_capacity(reqs.len());
    let mut computed = Vec::with_capacity(reqs.len());

    PREP_SCRATCH.with(|cell| {
        let mut ps = cell.borrow_mut();
        let ps = &mut *ps;
        ps.root_row.clear();
        ps.root_key.clear();
        ps.base_cache.clear();

        for &i in &live_trunk {
            if lv {
                push_lview_with(
                    states[i],
                    lv2,
                    pad,
                    n_scalars,
                    &mut ps.act,
                    &mut b.ridx,
                    &mut b.rscal,
                );
            } else {
                push_view_with(
                    &states[i].view(),
                    pad,
                    n_scalars,
                    &mut ps.act,
                    &mut b.ridx,
                    &mut b.rscal,
                );
            }
            b.n1 += 1;
        }
        T1_SRC[0].fetch_add((live_trunk.len() + live_val_only.len()) as u64, Relaxed);
        T1_SRC[3].fetch_add(1, Relaxed);

        // Share turn-start base planes and tactical board summary across
        // siblings (same `Arc<TurnBase>`) in multi-request batches.
        let use_base_cache = lv && reqs.len() >= 2;
        for r in reqs {
            if use_base_cache {
                let ptr = Arc::as_ptr(&r.node.base) as usize;
                let pre = ps
                    .base_cache
                    .entry(ptr)
                    .or_insert_with(|| precompute_base(&r.node.base, lv2));
                node_features_with_base(r.node, pre, lv2, &mut ps.act, &mut sc);
            } else {
                node_feats_into(r.node, lv, lv2, false, None, &mut ps.act, &mut sc);
            }
            let kid_start = b.kids_flat.len();
            if lv {
                let st = r.node.stage;
                let ns = lv_slots as i32;
                b.kids_flat.extend(r.slots.iter().map(|&(c, s)| {
                    let sl = net_slot_for(lv_slots, st, s) as usize;
                    assert!(
                        sl < lv_slots,
                        "net_slot_for({lv_slots}, {st:?}, {s}) = {sl} >= lv_slots ({lv_slots})"
                    );
                    c as i32 * ns + sl as i32
                }));
            } else {
                b.kids_flat.extend(
                    r.slots
                        .iter()
                        .map(|&(c, s)| c as i32 * SLOTS as i32 + i32::from(s)),
                );
            }
            // Only requests with a trunk: the others want it back.
            let key = match (cache, &r.trunk) {
                (Some(c), Some(_)) => {
                    let fp = *ps
                        .root_key
                        .entry(r.root as *const StepState as usize)
                        .or_insert_with(|| {
                            let pre = if use_base_cache {
                                Some(
                                    ps.base_cache
                                        .entry(Arc::as_ptr(&r.root.base) as usize)
                                        .or_insert_with(|| precompute_base(&r.root.base, lv2))
                                        as &BasePrecomp,
                                )
                            } else {
                                None
                            };
                            root_fp_with(r.root, lv, lv2, n_scalars, pre, &mut ps.root_act)
                        });
                    let k = t2_key(fp, &ps.act, &sc[..n_scalars], &b.kids_flat[kid_start..]);
                    if let Some(h) = c.get(k, value_prior_tau) {
                        b.kids_flat.truncate(kid_start);
                        hits.push(Some(h));
                        continue;
                    }
                    Some(k)
                }
                _ => None,
            };
            hits.push(None);
            keys.push(key);
            let src = match &r.trunk {
                Some(t) => {
                    computed.push(None);
                    TrunkSrc::Given(t.clone())
                }
                None => {
                    T1_SRC[2].fetch_add(1, Relaxed);
                    let row = *ps
                        .root_row
                        .entry(r.root as *const StepState as usize)
                        .or_insert_with(|| {
                            T1_SRC[1].fetch_add(1, Relaxed);
                            if lv {
                                if use_base_cache {
                                    let pre = ps
                                        .base_cache
                                        .entry(Arc::as_ptr(&r.root.base) as usize)
                                        .or_insert_with(|| precompute_base(&r.root.base, lv2));
                                    let mut rsc = [0f32; N_SCALARS];
                                    node_features_with_base(
                                        r.root,
                                        pre,
                                        lv2,
                                        &mut ps.root_act,
                                        &mut rsc,
                                    );
                                    push_act(
                                        &ps.root_act,
                                        &rsc[..n_scalars],
                                        pad,
                                        &mut b.ridx,
                                        &mut b.rscal,
                                    );
                                } else {
                                    push_lview_with(
                                        r.root,
                                        lv2,
                                        pad,
                                        n_scalars,
                                        &mut ps.root_act,
                                        &mut b.ridx,
                                        &mut b.rscal,
                                    );
                                }
                            } else {
                                push_view_with(
                                    &r.root.view(),
                                    pad,
                                    n_scalars,
                                    &mut ps.root_act,
                                    &mut b.ridx,
                                    &mut b.rscal,
                                );
                            }
                            b.n1 += 1;
                            b.n1 - 1
                        });
                    computed.push(Some(row));
                    TrunkSrc::Row(row)
                }
            };
            b.trunk.push(src);
            push_act(&ps.act, &sc[..n_scalars], pad, &mut b.nidx, &mut b.nscal);
            b.kids_len.push((b.kids_flat.len() - kid_start) as u32);
        }
        for &i in &live_val_only {
            if lv {
                push_lview_with(
                    states[i],
                    lv2,
                    pad,
                    n_scalars,
                    &mut ps.act,
                    &mut b.ridx,
                    &mut b.rscal,
                );
            } else {
                push_view_with(
                    &states[i].view(),
                    pad,
                    n_scalars,
                    &mut ps.act,
                    &mut b.ridx,
                    &mut b.rscal,
                );
            }
            b.n1 += 1;
        }
        b.n1_val_only = live_val_only.len();
        ps.root_row.clear();
        ps.root_key.clear();
        ps.base_cache.clear();
    });

    let val_only_plan: Vec<(usize, ValOnlySrc)> = live_val_only
        .iter()
        .enumerate()
        .map(|(j, &i)| (i, ValOnlySrc::ValRow(j)))
        .collect();
    PreparedBatch {
        batch: b,
        out,
        live_trunk,
        val_only_plan,
        val_only_store: Vec::new(),
        hits,
        keys,
        computed,
    }
}

type ArbTurnKey = (usize, u64, [u32; 2], [NecroSpec; 2]);

const ARB_LRU_SETS: usize = 16;
const ARB_LRU_WAYS: usize = 4;
const ARB_LRU_CAP: usize = ARB_LRU_SETS * ARB_LRU_WAYS;

#[derive(Clone, PartialEq, Eq)]
struct ArbBaseSpellId {
    obs: ObservableSpellView,
    dmg_hi: [u16; CELLS],
}

/// Full turn-start identity for cross-round `ArbBasePrecomp` + `Arc<ArbTurnMeta>` TLS LRU
/// (zero hash-collision risk: fast `u64` tag checked by exact field equality).
#[derive(Clone, PartialEq, Eq)]
struct ArbBaseId {
    cells: [u8; CELLS],
    pstate: [u8; CELLS],
    money: [u16; 2],
    reinforcements: [[u8; NUM_BUYABLE]; 2],
    side: u8,
    phase: u8,
    turn: u16,
    turn_cap: u16,
    graveyards: u128,
    water: u128,
    scores: [u8; 2],
    points_to_win: u8,
    spawn_locked: bool,
    roster_hash64: u64,
    avail: [u32; 2],
    necros: [NecroSpec; 2],
    adv_necro_sel: bool,
    necros_used: [u8; 2],
    necro_pick_pending: [bool; 2],
    spells_enabled: bool,
    spell_obs: Option<Box<ArbBaseSpellId>>,
}

impl ArbBaseId {
    #[inline]
    fn from_state(base: &MinionsState) -> Self {
        let spell_obs = if base.spells_enabled {
            match (base.observable_spell_view(), base.spells.as_deref()) {
                (Some(obs), Some(sp)) => Some(Box::new(ArbBaseSpellId {
                    obs,
                    dmg_hi: sp.dmg_hi,
                })),
                _ => None,
            }
        } else {
            None
        };
        ArbBaseId {
            cells: base.cells,
            pstate: base.pstate,
            money: base.money,
            reinforcements: base.reinforcements,
            side: base.side,
            phase: base.phase,
            turn: base.turn,
            turn_cap: base.turn_cap,
            graveyards: base.graveyards,
            water: base.water,
            scores: base.scores,
            points_to_win: base.points_to_win,
            spawn_locked: base.spawn_locked,
            roster_hash64: base.roster.hash64,
            avail: base.avail,
            necros: base.necros,
            adv_necro_sel: base.adv_necro_sel,
            necros_used: base.necros_used,
            necro_pick_pending: base.necro_pick_pending,
            spells_enabled: base.spells_enabled,
            spell_obs,
        }
    }

    #[inline]
    fn matches(&self, base: &MinionsState) -> bool {
        if !(self.roster_hash64 == base.roster.hash64
            && self.avail == base.avail
            && self.necros == base.necros
            && self.adv_necro_sel == base.adv_necro_sel
            && self.necros_used == base.necros_used
            && self.necro_pick_pending == base.necro_pick_pending
            && self.spells_enabled == base.spells_enabled
            && self.turn == base.turn
            && self.turn_cap == base.turn_cap
            && self.side == base.side
            && self.phase == base.phase
            && self.money == base.money
            && self.scores == base.scores
            && self.points_to_win == base.points_to_win
            && self.spawn_locked == base.spawn_locked
            && self.graveyards == base.graveyards
            && self.water == base.water
            && self.reinforcements == base.reinforcements
            && self.cells == base.cells
            && self.pstate == base.pstate)
        {
            return false;
        }
        match (&self.spell_obs, &base.spells) {
            (None, None) => true,
            (None, Some(_)) if !base.spells_enabled => true,
            (Some(s_id), Some(sp)) => {
                s_id.dmg_hi == sp.dmg_hi
                    && base
                        .observable_spell_view()
                        .is_some_and(|obs| s_id.obs == obs)
            }
            _ => false,
        }
    }
}

#[inline]
fn arb_base_hash(base: &MinionsState) -> u64 {
    let mut h = FastFixedState::with_seed(0x6172_625f_6c72_7531).build_hasher();
    base.roster.hash64.hash(&mut h);
    base.avail.hash(&mut h);
    base.necros.hash(&mut h);
    base.adv_necro_sel.hash(&mut h);
    base.necros_used.hash(&mut h);
    base.necro_pick_pending.hash(&mut h);
    base.spells_enabled.hash(&mut h);
    base.turn.hash(&mut h);
    base.turn_cap.hash(&mut h);
    base.side.hash(&mut h);
    base.phase.hash(&mut h);
    base.money.hash(&mut h);
    base.scores.hash(&mut h);
    base.points_to_win.hash(&mut h);
    base.spawn_locked.hash(&mut h);
    base.graveyards.hash(&mut h);
    base.water.hash(&mut h);
    base.reinforcements.hash(&mut h);
    base.cells.hash(&mut h);
    base.pstate.hash(&mut h);
    if base.spells_enabled {
        if let (Some(obs), Some(sp)) = (base.observable_spell_view(), base.spells.as_deref()) {
            let (mut a, mut b) = (0x517C_C1B7_2722_0A95u64, 0x9E37_79B9_7F4A_7C15u64);
            obs.mix_into_hash(&mut a, &mut b);
            a.hash(&mut h);
            b.hash(&mut h);
            sp.dmg_hi.hash(&mut h);
        }
    }
    h.finish()
}

struct ArbBaseLruSlot {
    tag: u64,
    stamp: u64,
    id: ArbBaseId,
    pre: ArbBasePrecomp,
    fp_ns: usize,
    root_fp: u128,
    meta_key: Option<(u64, bool)>,
    meta: Option<Arc<ArbTurnMeta>>,
}

/// 64-entry (16-set × 4-way) thread-local LRU persisting `ArbBasePrecomp`, `root_fp`,
/// and `Arc<ArbTurnMeta>` across `prepare_batch_arb` rounds to avoid redundant
/// bitboard precomputations and `T0Cache` mutex locks.
struct ArbBaseLru {
    slots: Vec<Option<ArbBaseLruSlot>>,
    clock: u64,
}

impl Default for ArbBaseLru {
    fn default() -> Self {
        let mut slots = Vec::with_capacity(ARB_LRU_CAP);
        for _ in 0..ARB_LRU_CAP {
            slots.push(None);
        }
        ArbBaseLru { slots, clock: 0 }
    }
}

impl ArbBaseLru {
    fn get_or_insert(&mut self, base: &MinionsState) -> (usize, bool) {
        let tag = arb_base_hash(base);
        let set_base = (tag as usize & (ARB_LRU_SETS - 1)) * ARB_LRU_WAYS;
        self.clock = self.clock.wrapping_add(1);
        let clk = self.clock;
        let mut victim = set_base;
        let mut min_stamp = u64::MAX;
        for w in 0..ARB_LRU_WAYS {
            let idx = set_base + w;
            match &mut self.slots[idx] {
                Some(slot) if slot.tag == tag && slot.id.matches(base) => {
                    slot.stamp = clk;
                    return (idx, true);
                }
                Some(slot) => {
                    if slot.stamp < min_stamp {
                        min_stamp = slot.stamp;
                        victim = idx;
                    }
                }
                None => {
                    victim = idx;
                    break;
                }
            }
        }
        self.slots[victim] = Some(ArbBaseLruSlot {
            tag,
            stamp: clk,
            id: ArbBaseId::from_state(base),
            pre: precompute_arb_base(base),
            fp_ns: 0,
            root_fp: 0,
            meta_key: None,
            meta: None,
        });
        (victim, false)
    }

    #[inline]
    fn slot(&self, idx: usize) -> &ArbBaseLruSlot {
        self.slots[idx].as_ref().expect("occupied lru slot")
    }

    #[inline]
    fn slot_mut(&mut self, idx: usize) -> &mut ArbBaseLruSlot {
        self.slots[idx].as_mut().expect("occupied lru slot")
    }

    fn root_fp_at(&mut self, idx: usize, base: &MinionsState, n_scalars: usize) -> u128 {
        let slot = self.slot_mut(idx);
        if slot.fp_ns == n_scalars {
            return slot.root_fp;
        }
        let fp = arb_root_fp(
            base.roster.hash64,
            base.avail,
            base.necros,
            &slot.pre.turn,
            n_scalars,
        );
        slot.fp_ns = n_scalars;
        slot.root_fp = fp;
        fp
    }

    fn meta_at(
        &mut self,
        idx: usize,
        base: &MinionsState,
        arb_folded: bool,
        t0_cache: &T0Cache,
    ) -> Result<Arc<ArbTurnMeta>> {
        let want = (t0_cache.id, arb_folded);
        {
            let slot = self.slot(idx);
            if slot.meta_key == Some(want) {
                if let Some(ref m) = slot.meta {
                    return Ok(Arc::clone(m));
                }
            }
        }
        let t0 = t0_cache.get_or_eval(
            base.roster,
            base.avail[0],
            base.avail[1],
            base.necros[0].def,
            base.necros[1].def,
        )?;
        let slot = self.slot_mut(idx);
        let unfolded = if arb_folded {
            None
        } else {
            Some(Box::new(ArbTurnUnfolded {
                rboard: slot.pre.turn.rboard.map(i32::from),
                rterr: slot.pre.turn.rterr.map(i32::from),
                rdur: slot.pre.turn.rdur,
            }))
        };
        let m = Arc::new(ArbTurnMeta {
            unfolded,
            t0,
            roster_hash64: base.roster.hash64,
            avail: base.avail,
            necros: base.necros,
        });
        slot.meta_key = Some(want);
        slot.meta = Some(Arc::clone(&m));
        Ok(m)
    }
}

struct ArbPrepScratch {
    lru: ArbBaseLru,
    root_row_map: HashMap<ArbTurnKey, usize, FastFixedState>,
    val_row_map: HashMap<u128, ValOnlySrc, FastFixedState>,
}

impl Default for ArbPrepScratch {
    fn default() -> Self {
        ArbPrepScratch {
            lru: ArbBaseLru::default(),
            root_row_map: HashMap::with_hasher(FastFixedState::with_seed(0x6172_625f_726f_7734)),
            val_row_map: HashMap::with_hasher(FastFixedState::with_seed(0x6172_625f_7661_6c35)),
        }
    }
}

/// Resolve one `arb24` value-only state against `t1_val_cache` and the current batch's
/// exact-input `val_row_map` (keyed by [`arb_root_fp`], which hashes every `tier1.onnx` input
/// tensor including side-to-move `rspell`/`my_hand`). Returns `Ok(None)` if satisfied by cache
/// or within-batch dedup, or `Ok(Some((lru_idx, fp, vo_row)))` if a fresh `val_only` T1 row
/// must be appended.
fn resolve_arb_val_only(
    lru: &mut ArbBaseLru,
    val_row_map: &mut HashMap<u128, ValOnlySrc, FastFixedState>,
    t1_val_cache: Option<&T1ValCache>,
    state: &StepState,
    state_idx: usize,
    n_scalars: usize,
    n1_vo_pushed: &mut usize,
    val_only_plan: &mut Vec<(usize, ValOnlySrc)>,
    val_only_store: &mut Vec<(u128, ValOnlySrc)>,
) -> Option<(usize, u128)> {
    let (idx, _) = lru.get_or_insert(&state.base);
    let fp = lru.root_fp_at(idx, &state.base, n_scalars);
    T1_VAL_DEDUP[0].fetch_add(1, Relaxed);
    if let Some(v) = t1_val_cache.and_then(|c| c.get(fp)) {
        T1_VAL_DEDUP[2].fetch_add(1, Relaxed);
        val_only_plan.push((state_idx, ValOnlySrc::Cached(v)));
        return None;
    }
    if let Some(&src) = val_row_map.get(&fp) {
        T1_VAL_DEDUP[1].fetch_add(1, Relaxed);
        val_only_plan.push((state_idx, src));
        return None;
    }
    let vo_row = *n1_vo_pushed;
    *n1_vo_pushed += 1;
    let src = ValOnlySrc::ValRow(vo_row);
    val_row_map.insert(fp, src);
    val_only_plan.push((state_idx, src));
    val_only_store.push((fp, src));
    Some((idx, fp))
}

thread_local! {
    /// Per-worker reusable scratch + 64-entry persistent turn-start LRU for [`prepare_batch_arb`].
    static ARB_PREP_SCRATCH: RefCell<ArbPrepScratch> = RefCell::new(ArbPrepScratch::default());
}

/// Prepare a `T0 -> T1 -> T2` batch for an `arb24` evaluator (`arb_roster = true`).
#[allow(clippy::too_many_arguments)]
fn prepare_batch_arb(
    reqs: &[ExpandReq],
    states: &[&StepState],
    state_trunks: &[bool],
    n_scalars: usize,
    lv_slots: usize,
    arb_folded: bool,
    arb_compact: bool,
    value_prior_tau: f32,
    t0_cache: &T0Cache,
    cache: Option<&T2Cache>,
    t1_val_cache: Option<&T1ValCache>,
) -> Result<PreparedBatch> {
    let BatchBundle {
        batch: mut b,
        out,
    } = take_bundle();
    b.clear();
    b.slots = lv_slots;
    b.n_scalars = n_scalars;
    let mut arb = b.arb.take().unwrap_or_default();
    arb.clear();

    let mut live_trunk = Vec::new();
    let mut live_val_only = Vec::new();
    for (i, s) in states.iter().enumerate() {
        if !s.is_terminal() {
            if state_trunks.get(i).copied().unwrap_or(true) {
                live_trunk.push(i);
            } else {
                live_val_only.push(i);
            }
        }
    }
    let tot_slots: usize = reqs.iter().map(|r| r.slots.len()).sum();
    let n1_est = live_trunk.len() + live_val_only.len();
    arb.reserve_totals(
        n1_est,
        reqs.len(),
        if arb_folded { tot_slots } else { 0 },
        if arb_compact { reqs.len() * n_scalars } else { 0 },
        is_spells_model(n_scalars),
    );
    if b.rscal.capacity() < n1_est * n_scalars {
        b.rscal.reserve(n1_est * n_scalars - b.rscal.len());
    }
    if b.trunk.capacity() < reqs.len() {
        b.trunk.reserve(reqs.len() - b.trunk.len());
    }
    if !arb_compact && b.nscal.capacity() < reqs.len() * n_scalars {
        b.nscal.reserve(reqs.len() * n_scalars - b.nscal.len());
    }
    if !arb_folded && b.kids_flat.capacity() < tot_slots {
        b.kids_flat.reserve(tot_slots - b.kids_flat.len());
    }
    if b.kids_len.capacity() < reqs.len() {
        b.kids_len.reserve(reqs.len() - b.kids_len.len());
    }

    let mut hits: Vec<Option<ExpandOut>> = Vec::with_capacity(reqs.len());
    let mut keys: Vec<Option<u128>> = Vec::with_capacity(reqs.len());
    let mut computed = Vec::with_capacity(reqs.len());
    let mut val_only_plan: Vec<(usize, ValOnlySrc)> = Vec::with_capacity(live_val_only.len());
    let mut val_only_store: Vec<(u128, ValOnlySrc)> =
        Vec::with_capacity(live_trunk.len() + live_val_only.len());
    let mut n1_vo_pushed = 0usize;

    let turn_key_of = |s: &StepState| -> ArbTurnKey {
        (
            Arc::as_ptr(&s.base) as usize,
            s.base.roster.hash64,
            s.base.avail,
            s.base.necros,
        )
    };

    T1_SRC[3].fetch_add(1, Relaxed);

    ARB_PREP_SCRATCH.with(|cell| -> Result<()> {
        let mut ps = cell.borrow_mut();
        let ps = &mut *ps;
        ps.root_row_map.clear();
        ps.val_row_map.clear();

        let res = (|| -> Result<()> {
            for (j, &i) in live_trunk.iter().enumerate() {
                let s = states[i];
                let (idx, _) = ps.lru.get_or_insert(&s.base);
                let fp = ps.lru.root_fp_at(idx, &s.base, n_scalars);
                let meta = ps.lru.meta_at(idx, &s.base, arb_folded, t0_cache)?;
                arb.push_t1_row(
                    &ps.lru.slot(idx).pre.turn,
                    &meta,
                    &mut b.rscal,
                    n_scalars,
                );
                b.n1 += 1;
                let src = ValOnlySrc::TrunkRow(j);
                if ps.val_row_map.insert(fp, src).is_none() && t1_val_cache.is_some() {
                    val_only_store.push((fp, src));
                }
            }
            for r in reqs {
                let rk = turn_key_of(r.root);
                let nk = turn_key_of(r.node);
                let (node_idx, _) = ps.lru.get_or_insert(&r.node.base);
                let node_in = arb_node_inputs_with_base(r.node, &ps.lru.slot(node_idx).pre);
                let root_idx = if rk == nk {
                    node_idx
                } else {
                    ps.lru.get_or_insert(&r.root.base).0
                };
                let st = r.node.stage;
                let kid_count = if arb_folded {
                    let kid_start = arb.packed_kids.len();
                    arb.packed_kids.extend(r.slots.iter().map(|&(c, s)| {
                        let sl = net_slot_for(lv_slots, st, s) as usize;
                        assert!(
                            sl < lv_slots,
                            "net_slot_for({lv_slots}, {st:?}, {s}) = {sl} >= lv_slots ({lv_slots})"
                        );
                        PackedKid::pack(c as usize, sl)
                    }));
                    let key = match (cache, &r.trunk) {
                        (Some(c), Some(_)) => {
                            let fp = ps.lru.root_fp_at(root_idx, &r.root.base, n_scalars);
                            let k = arb_t2_key(
                                fp,
                                &node_in,
                                n_scalars,
                                &arb.packed_kids[kid_start..],
                            );
                            if let Some(h) = c.get(k, value_prior_tau) {
                                arb.packed_kids.truncate(kid_start);
                                hits.push(Some(h));
                                continue;
                            }
                            Some(k)
                        }
                        _ => None,
                    };
                    hits.push(None);
                    keys.push(key);
                    arb.packed_kids.len() - kid_start
                } else {
                    let kid_start = b.kids_flat.len();
                    let ns = lv_slots as i32;
                    b.kids_flat.extend(r.slots.iter().map(|&(c, s)| {
                        let sl = net_slot_for(lv_slots, st, s) as usize;
                        assert!(
                            sl < lv_slots,
                            "net_slot_for({lv_slots}, {st:?}, {s}) = {sl} >= lv_slots ({lv_slots})"
                        );
                        c as i32 * ns + sl as i32
                    }));
                    let key = match (cache, &r.trunk) {
                        (Some(c), Some(_)) => {
                            let fp = ps.lru.root_fp_at(root_idx, &r.root.base, n_scalars);
                            let k = arb_t2_key(fp, &node_in, n_scalars, &b.kids_flat[kid_start..]);
                            if let Some(h) = c.get(k, value_prior_tau) {
                                b.kids_flat.truncate(kid_start);
                                hits.push(Some(h));
                                continue;
                            }
                            Some(k)
                        }
                        _ => None,
                    };
                    hits.push(None);
                    keys.push(key);
                    b.kids_flat.len() - kid_start
                };
                let meta = ps.lru.meta_at(root_idx, &r.root.base, arb_folded, t0_cache)?;
                let src = match &r.trunk {
                    Some(t) => {
                        computed.push(None);
                        TrunkSrc::Given(t.clone())
                    }
                    None => {
                        T1_SRC[2].fetch_add(1, Relaxed);
                        let row = if let Some(&row) = ps.root_row_map.get(&rk) {
                            row
                        } else {
                            T1_SRC[1].fetch_add(1, Relaxed);
                            let fp = ps.lru.root_fp_at(root_idx, &r.root.base, n_scalars);
                            arb.push_t1_row(
                                &ps.lru.slot(root_idx).pre.turn,
                                &meta,
                                &mut b.rscal,
                                n_scalars,
                            );
                            let row = b.n1;
                            b.n1 += 1;
                            ps.root_row_map.insert(rk, row);
                            let vsrc = ValOnlySrc::TrunkRow(row);
                            if ps.val_row_map.insert(fp, vsrc).is_none() && t1_val_cache.is_some() {
                                val_only_store.push((fp, vsrc));
                            }
                            row
                        };
                        computed.push(Some(row));
                        TrunkSrc::Row(row)
                    }
                };
                b.trunk.push(src);
                arb.push_t2_row(meta, &node_in, &mut b.nscal, n_scalars, arb_compact);
                b.kids_len.push(kid_count as u32);
            }
            for &i in &live_val_only {
                let s = states[i];
                if let Some((idx, _fp)) = resolve_arb_val_only(
                    &mut ps.lru,
                    &mut ps.val_row_map,
                    t1_val_cache,
                    s,
                    i,
                    n_scalars,
                    &mut n1_vo_pushed,
                    &mut val_only_plan,
                    &mut val_only_store,
                ) {
                    let meta = ps.lru.meta_at(idx, &s.base, arb_folded, t0_cache)?;
                    arb.push_t1_row(
                        &ps.lru.slot(idx).pre.turn,
                        &meta,
                        &mut b.rscal,
                        n_scalars,
                    );
                    b.n1 += 1;
                }
            }
            Ok(())
        })();

        ps.root_row_map.clear();
        ps.val_row_map.clear();
        res
    })?;

    T1_SRC[0].fetch_add((live_trunk.len() + n1_vo_pushed) as u64, Relaxed);
    b.n1_val_only = n1_vo_pushed;
    b.arb = Some(arb);

    Ok(PreparedBatch {
        batch: b,
        out,
        live_trunk,
        val_only_plan,
        val_only_store,
        hits,
        keys,
        computed,
    })
}

/// Queue `(batch, out)` on `q`, waking a runner only when one is idle (and no
/// runner is already gathering) or a gathering runner's fire threshold is met.
fn enqueue_on(q: &Queue, batch: Batch, out: Outs) -> Arc<ReplySlot> {
    enqueue_on_with(q, batch, out, pipe_single_us())
}

fn enqueue_on_with(q: &Queue, batch: Batch, out: Outs, single_us: u64) -> Arc<ReplySlot> {
    let (tx, slot) = ReplySlot::new();
    let rows = batch.rows();
    let n1 = batch.n1;
    let n2 = batch.n2();
    let sessions = q.sessions.load(Relaxed);
    let single_gather = single_us > 0 && sessions <= 1;
    let idle_gather = t2_idle_us() > 0 && t2_idle_min_rows() > 0 && sessions >= 2;
    let t1_gather = t1_gather_us_for(sessions);
    let now = Instant::now();
    let t1_cap = {
        let mb = q.t1_max_b.load(Relaxed);
        if mb > 0 { mb.min(MAX_ROWS) } else { MAX_ROWS }
    };
    let eff_t1_target = t1_coalesce_target().max(1).min(t1_cap);
    let wake = {
        let mut g = q.q.lock().unwrap_or_else(|p| p.into_inner());
        q.enq_rows.fetch_add(rows as u64, Relaxed);
        g.queued_rows += rows;
        if n1 > 0 {
            g.queued_n1 += n1;
            let prev_t1_n2 = g.queued_t1_n2;
            g.queued_t1_n2 += n2;
            g.t1_jobs.push_back(Job {
                batch,
                out,
                tx,
                enqueued_at: now,
            });
            if g.t1_waiters > 0 {
                g.queued_n1 >= g.t1_gather_target
                    || t1_gather == 0
                    || (n2 > 0 && prev_t1_n2 == 0)
            } else if g.gather_waiters > 0 {
                t1_gather == 0
                    || g.queued_n1 >= eff_t1_target
                    || g.idle_waiters > 0
                    || (n2 > 0 && prev_t1_n2 == 0)
            } else {
                g.idle_waiters > 0
            }
        } else {
            g.queued_t2_only += n2;
            g.t2_jobs.push_back(Job {
                batch,
                out,
                tx,
                enqueued_at: now,
            });
            if g.t1_waiters > 0 {
                // Pure-T2 never stalls behind a runner waiting on T1 coalescing.
                true
            } else if g.gather_waiters > 0 {
                let busy = q.busy.load(Acquire);
                (pipe_on() && busy == 0 && !single_gather && !idle_gather)
                    || g.queued_t2_only >= g.gather_target
                    || g.queued_t2_only >= MAX_ROWS
            } else {
                g.idle_waiters > 0
            }
        }
    };
    if wake {
        q.cv.notify_one();
    }
    slot
}

impl OrtLatticeEval {
    /// Whether this loaded model uses `lview_v2` feature encoding.
    pub fn lview_v2(&self) -> bool {
        self.lview_v2
    }

    /// Whether this loaded model uses the `arb24` (`T0 -> T1 -> T2`) variable-roster architecture.
    pub fn arb_roster(&self) -> bool {
        self.arb_roster
    }

    /// Whether this loaded model uses the `V3b` pre-folded + UltraSparse `arb24` runtime.
    pub fn arb_folded(&self) -> bool {
        self.arb_folded
    }

    /// Whether this loaded model supports per-side Necromancer variants (`s22` + `rnecro`).
    pub fn per_side_necro(&self) -> bool {
        self.per_side_necro
    }

    /// Number of sparse input planes expected by this loaded model (`25` legacy Step-1, `26` Step-2 water).
    pub fn sparse_planes(&self) -> usize {
        self.sparse_planes
    }

    /// Number of scalar inputs expected by this loaded model (`16` legacy, `22` multi-point, `18` `arb24`).
    pub fn n_scalars(&self) -> usize {
        self.n_scalars
    }

    /// Number of per-cell policy/value slots expected by this loaded model (`46` legacy, `47` exile, `67` `arb24`).
    pub fn lv_slots(&self) -> usize {
        self.lv_slots
    }

    /// Override lattice.json's tier-2 prior settings: `temp` divides the
    /// prior head's logits (infinite: uniform priors within each variable),
    /// `value_tau` > 0 takes the kids' values over it instead.
    pub fn set_t2_prior(&mut self, temp: Option<f32>, value_tau: Option<f32>) {
        if let Some(t) = temp {
            self.prior_temp = t;
        }
        if let Some(v) = value_tau {
            self.value_prior_tau = v;
        }
        // Cached logits are after the old settings.
        if let Some(c) = &self.cache {
            c.clear();
        }
    }

    /// `dir` holds `tier1.onnx`, `tier2.onnx` and `lattice.json` (plus `t0.onnx` when `arb_roster`,
    /// and optional `meta.json`).
    pub fn load(dir: &Path, ep: &str, fp16: bool, runners: usize) -> Result<Self> {
        if ep == "trt" || ep == "cuda" {
            maybe_apply_cuda_sync_flags_early();
        }
        let meta = parse_model_meta(dir)?;
        let t1_quant = meta.t1_quant();
        let ModelMeta {
            c_trunk: _c_trunk,
            mut c_hs,
            gather,
            value_prior_tau,
            prior_temp,
            lview,
            lview_v2,
            arb_roster,
            mut arb_folded,
            arb_compact,
            has_t2_energy,
            per_side_necro,
            d_unit,
            t1_int8: _t1_int8,
            t1_fp8: _t1_fp8,
            sparse_planes,
            n_scalars,
            lv_slots,
            bootstrap_match_equity,
        } = meta;
        let t0_cache = if arb_roster {
            let t0 = T0Cache::load(
                &dir.join("t0.onnx"),
                arb_folded,
                c_hs,
                d_unit,
                per_side_necro,
            )?;
            arb_folded = t0.arb_folded();
            c_hs = t0.c_hs();
            Some(Arc::new(t0))
        } else {
            None
        };
        let c = c_hs;
        let static_trt = static_trt_on(arb_folded);
        let plain_cfg = PlainSessionCfg {
            dir: dir.to_path_buf(),
            ep: ep.to_string(),
            fp16,
            t1_quant,
            c,
            gather,
            arb_roster,
            arb_folded,
            arb_compact,
            has_t2_energy,
            per_side_necro,
            d_unit,
            sparse_planes,
            n_scalars,
            lv_slots,
            build_mu: Arc::new(Mutex::new(())),
        };
        let has_cg_buckets = !cg_buckets_for("LATTICE_CG1", static_trt).is_empty()
            || !cg2_buckets_for(static_trt, arb_roster).is_empty();
        let use_graphs = ep == "trt" && gather && cuda_graph_on() && has_cg_buckets;
        let n_runners = runners.max(1);
        let queue = Arc::new(Queue::default());
        let mut hs = Vec::new();
        queue.sessions.store(n_runners, Relaxed);
        let mut shared_hs: Option<(Arc<SharedHsBuf>, Arc<Mutex<HsCache>>)> = None;
        for runner_idx in 0..n_runners {
            let (plain, graphs) = if use_graphs {
                // CUDA graphs serve all tier-1 calls (chunked) and tier-2 calls;
                // build plain TRT fallback sessions lazily only if ever needed.
                let (gr, sh) = Graphs::build_shared(
                    dir,
                    fp16,
                    t1_quant,
                    c,
                    sparse_planes,
                    n_scalars,
                    lv_slots,
                    arb_roster,
                    arb_folded,
                    arb_compact,
                    has_t2_energy,
                    per_side_necro,
                    d_unit,
                    static_trt,
                    n_runners,
                    runner_idx > 0,
                    shared_hs.clone(),
                )?;
                if shared_hs.is_none() {
                    shared_hs = sh;
                }
                if runner_idx == 0 {
                    if let Some(&max_b1) = gr.g1_rows.last() {
                        queue.t1_max_b.store(max_b1, Relaxed);
                    }
                    let _ = queue.t1_buckets.set(gr.g1_rows.clone());
                    let buckets: Vec<(usize, usize)> =
                        gr.g2.iter().map(|g| (g.rows, g.kids)).collect();
                    let _ = queue.t2_buckets.set(buckets);
                }
                (PlainSessions::lazy(plain_cfg.clone()), Some(gr))
            } else {
                let s1 = build_plain_s1(&plain_cfg)?;
                let s2 = build_plain_s2(&plain_cfg)?;
                let s2e = if has_t2_energy {
                    Some(build_plain_s2e(&plain_cfg)?)
                } else {
                    None
                };
                (PlainSessions::eager_with_energy(s1, s2, s2e), None)
            };
            let q = queue.clone();
            hs.push(spawn(move || {
                runner(
                    plain,
                    graphs,
                    c,
                    gather,
                    arb_folded,
                    arb_compact,
                    has_t2_energy,
                    per_side_necro,
                    d_unit,
                    &q,
                )
            }));
        }
        Ok(OrtLatticeEval {
            queue,
            runners: hs,
            value_prior_tau,
            prior_temp,
            lview,
            lview_v2,
            arb_roster,
            arb_folded,
            arb_compact,
            per_side_necro,
            d_unit,
            t0_cache,
            sparse_planes,
            n_scalars,
            lv_slots,
            bootstrap_match_equity,
            cache: T2Cache::from_env(),
            t1_val_cache: if arb_roster {
                T1ValCache::from_env()
            } else {
                None
            },
        })
    }

    /// Model `d_unit` feature width (`13` for legacy `arb24`, `15` for Track B keywords).
    pub fn d_unit(&self) -> usize {
        self.d_unit
    }

    /// Queue `(batch, out)` for a runner; its results arrive on the reply slot.
    fn enqueue(&self, batch: Batch, out: Outs) -> Arc<ReplySlot> {
        enqueue_on(&self.queue, batch, out)
    }
}

/// Fail-fast guard (`W7` / Wave-1): any `< s50` model (`s18`/`s22`/`s36`/classic)
/// Fail-fast guard:
/// - `< s50` models cannot evaluate `spells_enabled`, joint spell stages, or `NECRO_MANA`.
/// - `s50/k98/d16` (`dur10`/`flags6`) models cannot evaluate Wave 3+ state (`Stage::CombatSpells`,
///   active terrains/blockades, Wave-5 banner/doom `unit_durs`, `NECRO_TERRAIN`, or Wave-3+ `active_mask`).
pub(crate) fn check_arb_spells_compat(
    n_scalars: usize,
    lv_slots: usize,
    d_unit: usize,
    base: &MinionsState,
    stage: Stage,
) -> Result<()> {
    if n_scalars < N_GLOBAL_SCALARS_S50 {
        ensure!(
            !base.spells_enabled
                && !stage.is_joint_stage()
                && !base.necros[0].def.is_inf_mana()
                && !base.necros[1].def.is_inf_mana(),
            "model s{n_scalars} cannot evaluate spells_enabled / spell-stage / inf_mana state \
             (spells_enabled={}, stage={:?}, necros=({}, {})); requires s50/k98|k104",
            base.spells_enabled,
            stage,
            base.necros[0].name(),
            base.necros[1].name(),
        );
    } else if lv_slots < NET_SLOTS_ARB_K104 || d_unit < D_UNIT_SPELLS_FULL {
        let has_w3_necro = base.necros[0].def.terrain_spawn_mask() != 0
            || base.necros[1].def.terrain_spawn_mask() != 0;
        let (has_w3_mask, has_tb, has_w5_dur) = base.spells.as_deref().map_or(
            (false, false, false),
            |sp| {
                let w3_mask = (sp.cold.active_mask & !WAVE2_SPELL_MASK) != 0;
                let tb = sp.terrains.iter().any(|&c| c != NO_CELL)
                    || (sp.blockades[0] | sp.blockades[1]) != 0;
                let w5_dur = sp
                    .unit_durs
                    .iter()
                    .any(|u| u.banners != 0 || u.doom_count() > 0);
                (w3_mask, tb, w5_dur)
            },
        );
        ensure!(
            stage != Stage::CombatSpells && !has_w3_necro && !has_w3_mask && !has_tb && !has_w5_dur,
            "legacy s50/k{lv_slots}/d{d_unit} (dur10/flags6) model cannot evaluate Wave-3+ state \
             (stage={stage:?}, w3_necro={has_w3_necro}, w3_mask={has_w3_mask}, terrain_or_blockade={has_tb}, w5_dur={has_w5_dur}); requires Full-46 s50/k104/d20",
        );
    }
    Ok(())
}

/// Fail-fast guard (`S7`): an `s18` or `s22` (`< s36`) `arb_roster` model cannot evaluate
/// states with `adv_necro_sel == true`, pending Necromancer picks, `Stage::PickNecro`, or
/// historical `necros_used` bits beyond each side's currently active advanced Necromancer.
pub(crate) fn check_arb_necro_sel_compat(
    n_scalars: usize,
    base: &MinionsState,
    stage: Stage,
) -> Result<()> {
    if n_scalars < N_GLOBAL_SCALARS_S36 {
        let active = base.active_necro_bits();
        let extra_used =
            (base.necros_used[0] & !active[0]) != 0 || (base.necros_used[1] & !active[1]) != 0;
        ensure!(
            !base.adv_necro_sel
                && base.necro_pick_pending == [false, false]
                && stage != Stage::PickNecro
                && !extra_used,
            "arb_roster s{n_scalars} model cannot evaluate adv_necro_sel / PickNecro / used-history state \
             (adv_necro_sel={}, pending={:?}, used={:?}, active={:?}, stage={:?}); requires s36/k73",
            base.adv_necro_sel,
            base.necro_pick_pending,
            base.necros_used,
            active,
            stage,
        );
    }
    Ok(())
}

impl LatticeEval for OrtLatticeEval {
    fn use_match_equity_wrapper(&self) -> bool {
        if self.arb_roster {
            self.bootstrap_match_equity
        } else {
            self.n_scalars < N_SCALARS || self.bootstrap_match_equity
        }
    }

    fn lv_slots(&self) -> usize {
        if self.lview {
            self.lv_slots
        } else {
            NET_SLOTS_V46
        }
    }

    fn both(
        &self,
        reqs: &[ExpandReq],
        states: &[&StepState],
    ) -> Result<(Vec<ExpandOut>, Vec<ValueOut>)> {
        self.submit(reqs, states)?.wait()
    }

    fn submit(&self, reqs: &[ExpandReq], states: &[&StepState]) -> Result<Pending> {
        self.submit_with_trunks(reqs, states, &[])
    }

    fn submit_with_trunks(
        &self,
        reqs: &[ExpandReq],
        states: &[&StepState],
        state_trunks: &[bool],
    ) -> Result<Pending> {
        PROBE_LVIEW_V2.with(|c| c.set(Some(self.lview_v2)));
        PROBE_ARB_ROSTER.with(|c| c.set(Some(self.arb_roster)));
        if reqs.is_empty() && states.is_empty() {
            return Ok(Pending::ready(Ok((Vec::new(), Vec::new()))));
        }
        if !self.arb_roster {
            for s in states {
                check_arb_spells_compat(
                    self.n_scalars,
                    self.lv_slots,
                    self.d_unit,
                    &s.base,
                    s.stage,
                )?;
                ensure!(
                    s.base.is_canonical_classic(),
                    "legacy non-arb ONNX model cannot evaluate non-canonical-classic state \
                     (roster.hash64=0x{:016x}, avail={:?})",
                    s.base.roster.hash64,
                    s.base.avail
                );
            }
            for r in reqs {
                check_arb_spells_compat(
                    self.n_scalars,
                    self.lv_slots,
                    self.d_unit,
                    &r.root.base,
                    r.root.stage,
                )?;
                check_arb_spells_compat(
                    self.n_scalars,
                    self.lv_slots,
                    self.d_unit,
                    &r.node.base,
                    r.node.stage,
                )?;
                ensure!(
                    r.root.base.is_canonical_classic() && r.node.base.is_canonical_classic(),
                    "legacy non-arb ONNX model cannot evaluate non-canonical-classic expand request \
                     (roster.hash64=0x{:016x}, avail={:?})",
                    r.root.base.roster.hash64,
                    r.root.base.avail
                );
            }
        } else {
            if self.n_scalars < N_GLOBAL_SCALARS_S50
                || self.lv_slots < NET_SLOTS_ARB_K104
                || self.d_unit < D_UNIT_SPELLS_FULL
            {
                for s in states {
                    check_arb_spells_compat(
                        self.n_scalars,
                        self.lv_slots,
                        self.d_unit,
                        &s.base,
                        s.stage,
                    )?;
                }
                for r in reqs {
                    check_arb_spells_compat(
                        self.n_scalars,
                        self.lv_slots,
                        self.d_unit,
                        &r.root.base,
                        r.root.stage,
                    )?;
                    check_arb_spells_compat(
                        self.n_scalars,
                        self.lv_slots,
                        self.d_unit,
                        &r.node.base,
                        r.node.stage,
                    )?;
                }
            }
            if !self.per_side_necro {
                for s in states {
                    ensure!(
                        s.base.has_basic_necros(),
                        "legacy s18 arb_roster model cannot evaluate non-basic Necromancers \
                         (me={}, opp={})",
                        s.base.necros[0].name(),
                        s.base.necros[1].name(),
                    );
                }
                for r in reqs {
                    ensure!(
                        r.root.base.has_basic_necros() && r.node.base.has_basic_necros(),
                        "legacy s18 arb_roster model cannot evaluate non-basic Necromancers \
                         (root=({}, {}), node=({}, {}))",
                        r.root.base.necros[0].name(),
                        r.root.base.necros[1].name(),
                        r.node.base.necros[0].name(),
                        r.node.base.necros[1].name(),
                    );
                }
            }
            if self.n_scalars < N_GLOBAL_SCALARS_S36 {
                for s in states {
                    check_arb_necro_sel_compat(self.n_scalars, &s.base, s.stage)?;
                }
                for r in reqs {
                    check_arb_necro_sel_compat(self.n_scalars, &r.root.base, r.root.stage)?;
                    check_arb_necro_sel_compat(self.n_scalars, &r.node.base, r.node.stage)?;
                }
            }
        }
        let cache = self.cache.clone().filter(|_| T2_CACHE_ON.load(Relaxed));
        let t1_val_cache = self.t1_val_cache.clone();
        let PreparedBatch {
            batch: mut b,
            out,
            live_trunk,
            val_only_plan,
            val_only_store,
            hits,
            keys,
            computed,
        } = if self.arb_roster {
            let t0 = self
                .t0_cache
                .as_ref()
                .ok_or_else(|| anyhow!("arb_roster model missing initialized T0Cache"))?;
            prepare_batch_arb(
                reqs,
                states,
                state_trunks,
                self.n_scalars,
                self.lv_slots,
                self.arb_folded,
                self.arb_compact,
                self.value_prior_tau,
                t0,
                cache.as_deref(),
                t1_val_cache.as_deref(),
            )?
        } else {
            prepare_batch_with_planes(
                reqs,
                states,
                state_trunks,
                self.lview,
                self.lview_v2,
                self.sparse_planes,
                self.n_scalars,
                self.lv_slots,
                self.value_prior_tau,
                cache.as_deref(),
            )
        };
        let n1_tr = b.n1_trunks();
        let sessions = self.queue.sessions.load(Relaxed);
        let allow_split = sessions >= 2 || t1_gather_us_for(sessions) > 0;
        let slots = if b.rows() == 0 {
            recycle_bundle(b, out);
            SubmitSlots::None
        } else if allow_split {
            if let Some((b_t2, out_t2)) = split_independent_mixed_batch(&mut b) {
                debug_assert!(
                    computed.iter().all(Option::is_none),
                    "split mixed batch must not depend on computed tier-1 trunks"
                );
                let t2 = self.enqueue(b_t2, out_t2);
                let t1 = self.enqueue(b, out);
                SubmitSlots::Split { t1, t2 }
            } else {
                SubmitSlots::Single(self.enqueue(b, out))
            }
        } else {
            SubmitSlots::Single(self.enqueue(b, out))
        };
        let n_reqs = keys.len();
        let tau = self.value_prior_tau;
        let temp = self.prior_temp;
        let terminal: Vec<f32> = states.iter().map(|s| s.terminal_value()).collect();
        let probe_slots = slots.clone();
        let probe = move || probe_slots.is_ready();
        Ok(Pending::with_probe(
            move || {
                let (outs, vals) = match slots {
                    SubmitSlots::None => unpack_with_val_plan(
                        Outs::default(),
                        n_reqs,
                        n1_tr,
                        &computed,
                        &terminal,
                        &live_trunk,
                        &val_only_plan,
                        &val_only_store,
                        t1_val_cache.as_deref(),
                        tau,
                        temp,
                    ),
                    SubmitSlots::Single(s) => {
                        let o = s.recv()?;
                        unpack_with_val_plan(
                            o,
                            n_reqs,
                            n1_tr,
                            &computed,
                            &terminal,
                            &live_trunk,
                            &val_only_plan,
                            &val_only_store,
                            t1_val_cache.as_deref(),
                            tau,
                            temp,
                        )
                    }
                    SubmitSlots::Split { t1, t2 } => {
                        let o2 = t2.recv()?;
                        let o1 = t1.recv()?;
                        unpack_split_with_val_plan(
                            o1,
                            o2,
                            n_reqs,
                            n1_tr,
                            &computed,
                            &terminal,
                            &live_trunk,
                            &val_only_plan,
                            &val_only_store,
                            t1_val_cache.as_deref(),
                            tau,
                            temp,
                        )
                    }
                };
                if let Some(c) = &cache {
                    for (k, o) in keys.iter().zip(&outs) {
                        if let Some(k) = k {
                            c.put(*k, o, tau);
                        }
                    }
                }
                let mut outs = outs.into_iter();
                let all = hits
                    .into_iter()
                    .map(|h| h.unwrap_or_else(|| outs.next().expect("row")))
                    .collect();
                Ok((all, vals))
            },
            probe,
        ))
    }
}

#[derive(Clone)]
enum SubmitSlots {
    None,
    Single(Arc<ReplySlot>),
    Split {
        t1: Arc<ReplySlot>,
        t2: Arc<ReplySlot>,
    },
}

impl SubmitSlots {
    #[inline]
    fn is_ready(&self) -> bool {
        match self {
            SubmitSlots::None => true,
            SubmitSlots::Single(s) => s.is_ready(),
            SubmitSlots::Split { t1, t2 } => t1.is_ready() && t2.is_ready(),
        }
    }
}

/// Split a mixed `(n1 > 0, n2 > 0)` batch whose tier-2 rows all already carry
/// `TrunkSrc::Given` (zero dependency on this batch's tier-1 outputs) into an
/// independent pure-T1 batch (left in `b`) and a pure-T2 batch (returned).
/// Moves each tier's `Vec`s in O(1) with zero element copies so pure-T2 rows
/// never stall behind `LATTICE_T1_GATHER_US` coalescing.
fn split_independent_mixed_batch(b: &mut Batch) -> Option<(Batch, Outs)> {
    if b.n1 == 0 || b.n2() == 0 {
        return None;
    }
    if b.trunk.iter().any(|t| matches!(t, TrunkSrc::Row(_))) {
        return None;
    }
    let BatchBundle {
        batch: mut t2,
        out: t2_out,
    } = take_bundle();
    t2.clear();
    t2.slots = b.slots;
    t2.n_scalars = b.n_scalars;
    swap(&mut t2.trunk, &mut b.trunk);
    swap(&mut t2.nidx, &mut b.nidx);
    swap(&mut t2.nscal, &mut b.nscal);
    swap(&mut t2.kids_flat, &mut b.kids_flat);
    swap(&mut t2.kids_len, &mut b.kids_len);
    if let Some(src_arb) = &mut b.arb {
        let mut dst_arb = t2.arb.take().unwrap_or_default();
        dst_arb.clear();
        swap(&mut dst_arb.turn_meta, &mut src_arb.turn_meta);
        swap(&mut dst_arb.nfinal, &mut src_arb.nfinal);
        swap(&mut dst_arb.nflags, &mut src_arb.nflags);
        swap(&mut dst_arb.nreinf, &mut src_arb.nreinf);
        swap(&mut dst_arb.nspell, &mut src_arb.nspell);
        swap(&mut dst_arb.ndur, &mut src_arb.ndur);
        swap(&mut dst_arb.nscal_f16, &mut src_arb.nscal_f16);
        swap(&mut dst_arb.packed_kids, &mut src_arb.packed_kids);
        t2.arb = Some(dst_arb);
    } else {
        t2.arb = None;
    }
    Some((t2, t2_out))
}

#[inline]
fn recycle_outs(mut o: Outs) {
    let rb = o.recycle.take();
    if let Some(b) = rb {
        recycle_bundle(b, o);
    } else {
        o.clear();
    }
}

/// A call's outputs as per-request results.
/// Materializes [`Trunk`] (`Arc<[f16]>`) off-runner from [`SharedBatchOut::h_flat`]
/// when not already built on the runner, deduplicating repeated `computed` root indices.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn unpack(
    o: Outs,
    n_reqs: usize,
    n1_tr: usize,
    computed: &[Option<usize>],
    terminal: &[f32],
    live_trunk: &[usize],
    live_val_only: &[usize],
    value_prior_tau: f32,
    prior_temp: f32,
) -> (Vec<ExpandOut>, Vec<ValueOut>) {
    let plan: Vec<(usize, ValOnlySrc)> = live_val_only
        .iter()
        .enumerate()
        .map(|(j, &i)| (i, ValOnlySrc::ValRow(j)))
        .collect();
    unpack_with_val_plan(
        o,
        n_reqs,
        n1_tr,
        computed,
        terminal,
        live_trunk,
        &plan,
        &[],
        None,
        value_prior_tau,
        prior_temp,
    )
}

/// Unpack interleaved raw `f16` `[logit, value]` pairs off-runner on worker threads,
/// bit-identical to runner-side `to_f32()` followed by `value_prior_tau` / `prior_temp` scaling.
#[inline]
fn unpack_kid_lv_f16(
    pairs: &[f16],
    value_prior_tau: f32,
    prior_temp: f32,
) -> (Vec<f32>, Vec<f32>) {
    let k = pairs.len() / 2;
    let mut logits = Vec::with_capacity(k);
    let mut values = Vec::with_capacity(k);
    if value_prior_tau > 0.0 {
        for pair in pairs.chunks_exact(2) {
            let v = pair[1].to_f32();
            values.push(v);
            logits.push(v / value_prior_tau);
        }
    } else if prior_temp != 1.0 {
        for pair in pairs.chunks_exact(2) {
            logits.push(pair[0].to_f32() / prior_temp);
            values.push(pair[1].to_f32());
        }
    } else {
        for pair in pairs.chunks_exact(2) {
            logits.push(pair[0].to_f32());
            values.push(pair[1].to_f32());
        }
    }
    (logits, values)
}

#[allow(clippy::too_many_arguments)]
fn unpack_from_outs(
    o_t1: &Outs,
    o_t2: &Outs,
    n_reqs: usize,
    n1_tr: usize,
    computed: &[Option<usize>],
    terminal: &[f32],
    live_trunk: &[usize],
    val_only_plan: &[(usize, ValOnlySrc)],
    val_only_store: &[(u128, ValOnlySrc)],
    t1_val_cache: Option<&T1ValCache>,
    value_prior_tau: f32,
    prior_temp: f32,
) -> (Vec<ExpandOut>, Vec<ValueOut>) {
    let prebuilt_h = !o_t1.h.is_empty();
    if prebuilt_h {
        debug_assert_eq!(o_t1.h.len(), n1_tr);
    }
    let mut lazy_h: Vec<Option<Trunk>> = if !prebuilt_h && n1_tr > 0 {
        vec![None; n1_tr]
    } else {
        Vec::new()
    };
    let mut get_trunk = |r: usize| -> Trunk {
        if prebuilt_h {
            o_t1.h[r].clone()
        } else {
            lazy_h[r]
                .get_or_insert_with(|| {
                    let sl = o_t1
                        .trunk_f16_slice(r)
                        .expect("missing raw trunk slice in SharedBatchOut::h_flat");
                    Trunk::from(sl)
                })
                .clone()
        }
    };
    let mut at = 0usize;
    let mut out = Vec::with_capacity(n_reqs);
    let (v1_tr, v1_vo) = o_t1.v1_slices(n1_tr);
    let o_kids_len = o_t2.kids_len_slice();
    let o_kid_lv = o_t2.kid_lv_slice();
    let o_value = o_t2.value_slice();
    let o_logit = o_t2.logit_slice();
    let o_v2 = o_t2.v2_slice();
    let o_energy = o_t2.energy_slice();
    for i in 0..n_reqs {
        let k = o_kids_len[i] as usize;
        let (logits, values) = if let Some(klv) = o_kid_lv {
            unpack_kid_lv_f16(&klv[at * 2..(at + k) * 2], value_prior_tau, prior_temp)
        } else {
            let val_slice = &o_value[at..at + k];
            let values = val_slice.to_vec();
            let logits = if value_prior_tau > 0.0 {
                val_slice.iter().map(|v| v / value_prior_tau).collect()
            } else if prior_temp != 1.0 {
                o_logit[at..at + k].iter().map(|l| l / prior_temp).collect()
            } else {
                o_logit[at..at + k].to_vec()
            };
            (logits, values)
        };
        at += k;
        out.push(ExpandOut {
            logits,
            values,
            value: o_v2[i],
            energy: o_energy.get(i).copied().unwrap_or(f32::NAN),
            trunk: computed[i].map(&mut get_trunk),
        });
    }
    let mut vals: Vec<ValueOut> = terminal
        .iter()
        .map(|&v| ValueOut { v, trunk: None })
        .collect();
    for (j, &i) in live_trunk.iter().enumerate() {
        vals[i] = ValueOut {
            v: v1_tr[j],
            trunk: Some(get_trunk(j)),
        };
    }
    for &(i, src) in val_only_plan {
        let v = match src {
            ValOnlySrc::Cached(v) => v,
            ValOnlySrc::TrunkRow(r) => v1_tr[r],
            ValOnlySrc::ValRow(r) => v1_vo[r],
        };
        vals[i] = ValueOut { v, trunk: None };
    }
    if let Some(vc) = t1_val_cache {
        for &(fp, src) in val_only_store {
            let v = match src {
                ValOnlySrc::Cached(v) => v,
                ValOnlySrc::TrunkRow(r) => v1_tr[r],
                ValOnlySrc::ValRow(r) => v1_vo[r],
            };
            vc.put(fp, v);
        }
    }
    (out, vals)
}

#[allow(clippy::too_many_arguments)]
fn unpack_with_val_plan(
    o: Outs,
    n_reqs: usize,
    n1_tr: usize,
    computed: &[Option<usize>],
    terminal: &[f32],
    live_trunk: &[usize],
    val_only_plan: &[(usize, ValOnlySrc)],
    val_only_store: &[(u128, ValOnlySrc)],
    t1_val_cache: Option<&T1ValCache>,
    value_prior_tau: f32,
    prior_temp: f32,
) -> (Vec<ExpandOut>, Vec<ValueOut>) {
    let res = unpack_from_outs(
        &o,
        &o,
        n_reqs,
        n1_tr,
        computed,
        terminal,
        live_trunk,
        val_only_plan,
        val_only_store,
        t1_val_cache,
        value_prior_tau,
        prior_temp,
    );
    recycle_outs(o);
    res
}

#[allow(clippy::too_many_arguments)]
fn unpack_split_with_val_plan(
    o_t1: Outs,
    o_t2: Outs,
    n_reqs: usize,
    n1_tr: usize,
    computed: &[Option<usize>],
    terminal: &[f32],
    live_trunk: &[usize],
    val_only_plan: &[(usize, ValOnlySrc)],
    val_only_store: &[(u128, ValOnlySrc)],
    t1_val_cache: Option<&T1ValCache>,
    value_prior_tau: f32,
    prior_temp: f32,
) -> (Vec<ExpandOut>, Vec<ValueOut>) {
    let res = unpack_from_outs(
        &o_t1,
        &o_t2,
        n_reqs,
        n1_tr,
        computed,
        terminal,
        live_trunk,
        val_only_plan,
        val_only_store,
        t1_val_cache,
        value_prior_tau,
        prior_temp,
    );
    recycle_outs(o_t1);
    recycle_outs(o_t2);
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env::{temp_dir, var as env_var};
    use std::fs::{create_dir_all, remove_dir_all, write as write_file};
    use std::hash::{DefaultHasher, Hash, Hasher};
    use std::hint::black_box;
    use std::iter::repeat_n;
    use std::mem::take;
    use std::process::{self, id as process_id};
    use std::sync::atomic::Ordering::SeqCst;
    use std::sync::mpsc::{sync_channel, Receiver, TryRecvError};
    use std::sync::Barrier;
    use std::thread::sleep;
    use std::time::{SystemTime, UNIX_EPOCH};

    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    use crate::game::{encode_cell, MinionsState, PHASE_ATTACK};
    use crate::lview::{
        arb_node_inputs, arb_turn_inputs, net_slot, EXILE_SLOT_ARB, LV_SPAWN_SKIP,
        N_GLOBAL_SCALARS_S18,
    };
    use crate::map::{generate_random_map, idx, N};
    use crate::spells::{SpellId, SpellState, WAVE6_SPELL_MASK};
    use crate::steps::Stage;
    use crate::turn::{move_dest_opt, MOVE_EXILE, N_OFFSETS, OFFSETS, TARGET_STAY};
    use crate::units::{
        sample_roster, RosterKind, Unit, UnitDef, UnitTable, ADOPTED_CATALOG, CAT_HORROR,
        CAT_SORCERER, CAT_WIGHT, CLASSIC_AVAIL, CLASSIC_UNIT_TABLE, NECRO_ARCANE, NECRO_BASIC,
        NECRO_DEADLY, NECRO_FLURRY, NECRO_MOUNTED, NECRO_RANGED, NECRO_ZOMBIE, NUM_BUYABLE,
    };

    fn run_batch_owned(
        plain: &mut PlainSessions,
        g: Option<&mut Graphs>,
        c: usize,
        gather: bool,
        b: &Batch,
        scratch: &mut RunScratch,
    ) -> Result<Outs> {
        run_batch(
            plain,
            g,
            c,
            gather,
            false,
            false,
            false,
            false,
            D_UNIT_LEGACY,
            b,
            scratch,
        )?;
        let n1 = b.n1;
        let n2 = b.n2();
        let nk = b.kids_flat.len();
        let hw = c * CELLS;
        let h = if !scratch.out_h.is_empty() {
            scratch.out_h.drain(..).collect()
        } else if !scratch.out_h_flat.is_empty() && hw > 0 {
            scratch.out_h_flat.chunks(hw).map(Trunk::from).collect()
        } else {
            Vec::new()
        };
        Ok(Outs {
            v1: scratch.out_v1[..n1].to_vec(),
            h,
            logit: scratch.out_logit[..nk].to_vec(),
            value: scratch.out_value[..nk].to_vec(),
            kid_lv: scratch.out_kid_lv.clone(),
            kids_len: b.kids_len.clone(),
            v2: scratch.out_v2[..n2].to_vec(),
            energy: scratch.out_energy[..n2].to_vec(),
            shared: None,
            recycle: None,
        })
    }

    /// Tier-2 net cost by rows and by kids per row (plain TRT sessions, median of 30): where the tier-2 GPU time goes
    /// (2026-11-04). `LATTICE_DIR` names the nets.
    #[test]
    #[ignore]
    fn t2_cost_curve() {
        let Ok(dir) = std::env::var("LATTICE_DIR") else {
            eprintln!("set LATTICE_DIR");
            return;
        };
        let dir = Path::new(&dir);
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("lattice.json")).unwrap())
                .unwrap();
        let c = meta["c_trunk"].as_u64().unwrap() as usize;
        let gather = meta["trunk_gather"].as_bool().unwrap_or(false);
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new("ort=warn"))
            .try_init();
        let p1 = |b: usize| format!("ridx:{b}x{MAX_ACTIVE},rscal:{b}x{N_SCALARS}");
        let p2 = |b: usize, t: usize, u: usize| {
            let h = if gather {
                format!("hs:{u}x{c}x{MAPN}x{MAPN},hidx:{b}")
            } else {
                format!("h:{b}x{c}x{MAPN}x{MAPN}")
            };
            format!("{h},nidx:{b}x{MAX_ACTIVE},nscal:{b}x{N_SCALARS},kid:{t}")
        };
        let build = |name: &str, min: String, opt: String, max: String| {
            let p = dir.join(name);
            let cache = p.with_extension("trt_cache").to_string_lossy().into_owned();
            crate::ort_net::build_trt_profile(&p, true, &cache, &min, &opt, &max).unwrap()
        };
        let s1 = build("tier1.onnx", p1(1), p1(128), p1(MAX_ROWS));
        let s2 = build(
            "tier2.onnx",
            p2(1, 1, 1),
            p2(1024, 32 * 1024, 64),
            p2(MAX_ROWS, MAX_TOTAL_KIDS, MAX_ROWS),
        );
        let mut plain = PlainSessions::eager(s1, s2);
        // trunks shared by 8 rows each, as self-play's in-flight widenings share their tier-1 node's trunk
        let trunks: Vec<Trunk> = (0..128)
            .map(|i| vec![half::f16::from_f32(0.01 * i as f32); c * CELLS].into())
            .collect();
        let batch = |n2: usize, k: usize| Batch {
            ridx: Vec::new(),
            rscal: Vec::new(),
            n1: 0,
            n1_val_only: 0,
            trunk: (0..n2)
                .map(|i| TrunkSrc::Given(trunks[(i / 8) % trunks.len()].clone()))
                .collect(),
            nidx: vec![SPARSE_DIM as i32; n2 * MAX_ACTIVE],
            nscal: vec![0.0; n2 * N_SCALARS],
            kids_flat: (0..n2).flat_map(|_| 0..k as i32).collect(),
            kids_len: vec![k as u32; n2],
            slots: SLOTS,
            n_scalars: N_SCALARS,
            arb: None,
        };
        let mut scratch = RunScratch::default();
        // tier 1 alone (turn starts: trunk + value), by rows
        for n1 in [8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            let mut t = Vec::new();
            for round in 0..32 {
                let b = Batch {
                    ridx: vec![SPARSE_DIM as i32; n1 * MAX_ACTIVE],
                    rscal: vec![0.0; n1 * N_SCALARS],
                    n1,
                    n1_val_only: 0,
                    trunk: Vec::new(),
                    nidx: Vec::new(),
                    nscal: Vec::new(),
                    kids_flat: Vec::new(),
                    kids_len: Vec::new(),
                    slots: SLOTS,
                    n_scalars: N_SCALARS,
                    arb: None,
                };
                let t0 = Instant::now();
                run_batch(
                    &mut plain,
                    None,
                    c,
                    gather,
                    false,
                    false,
                    false,
                    false,
                    D_UNIT_LEGACY,
                    &b,
                    &mut scratch,
                )
                .unwrap();
                if round >= 2 {
                    t.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            t.sort_by(|a, b| a.total_cmp(b));
            let ms = t[t.len() / 2];
            eprintln!(
                "tier1 rows {n1:5}: {ms:7.3} ms = {:6.2} us/row",
                1e3 * ms / n1 as f64
            );
        }
        let mut shapes: Vec<(usize, usize)> = Vec::new();
        for n in [16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 3072, 4096] {
            shapes.push((n, 25));
        }
        for k in [1, 4, 8, 16, 48, 64] {
            shapes.push((256, k));
        }
        for &(n2, k) in &shapes {
            let mut t = Vec::new();
            for round in 0..32 {
                let b = batch(n2, k);
                let t0 = Instant::now();
                run_batch(
                    &mut plain,
                    None,
                    c,
                    gather,
                    false,
                    false,
                    false,
                    false,
                    D_UNIT_LEGACY,
                    &b,
                    &mut scratch,
                )
                .unwrap();
                if round >= 2 {
                    t.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            t.sort_by(|a, b| a.total_cmp(b));
            let ms = t[t.len() / 2];
            eprintln!(
                "tier2 rows {n2:5} kids/row {k:3}: {ms:7.3} ms = {:6.2} us/row, {:6.3} us/kid",
                1e3 * ms / n2 as f64,
                1e3 * ms / (n2 * k) as f64
            );
        }
    }

    /// `LATTICE_DIR`'s tier-1 value matches `STEPS_ONNX` (the dense steps
    /// net its trunk came from) on turn starts; expansions are finite and
    /// the same with a cached trunk as with one computed in the call, alone
    /// or batched.
    /// Runner call cost by shape, interleaved as in self-play (synthetic
    /// inputs, trunks given). `LATTICE_DIR` names the nets.
    ///
    /// Measured 2026-10-04 on gen-6 nets (res:64x6 trunk), with the cycle
    /// running beside it: ~1.3-1.9 ms per graph call whatever the size up to
    /// ~256 rows; the same shapes back to back, or each on its own session,
    /// 0.8-1.2 ms -- a shape change costs ~0.6 ms. Padding to x2 size
    /// buckets, one session each, lost that back on mid-size calls (250
    /// tier-1 rows padded to 512: 2.5 ms vs 1.8 ms), so it was dropped.
    /// The GPU clock does not matter here: holding P0 (1.3-1.9 GHz) instead
    /// of P8 (315 MHz) left calls at ~5 ms in lattice-gen.
    #[test]
    #[ignore]
    fn runner_call_cost() {
        let Ok(dir) = std::env::var("LATTICE_DIR") else {
            eprintln!("set LATTICE_DIR");
            return;
        };
        let dir = Path::new(&dir);
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("lattice.json")).unwrap())
                .unwrap();
        let c = meta["c_trunk"].as_u64().unwrap() as usize;
        let gather = meta["trunk_gather"].as_bool().unwrap_or(false);
        // Provider registration failures are tracing warnings: without a
        // subscriber a CPU fallback would pass silently (2026-09-18).
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new("ort=warn"))
            .try_init();
        let p1 = |b: usize| format!("ridx:{b}x{MAX_ACTIVE},rscal:{b}x{N_SCALARS}");
        let p2 = |b: usize, t: usize, u: usize| {
            let h = if gather {
                format!("hs:{u}x{c}x{MAPN}x{MAPN},hidx:{b}")
            } else {
                format!("h:{b}x{c}x{MAPN}x{MAPN}")
            };
            format!("{h},nidx:{b}x{MAX_ACTIVE},nscal:{b}x{N_SCALARS},kid:{t}")
        };
        let build = |name: &str, min: String, opt: String, max: String| {
            let p = dir.join(name);
            let cache = p.with_extension("trt_cache").to_string_lossy().into_owned();
            crate::ort_net::build_trt_profile(&p, true, &cache, &min, &opt, &max).unwrap()
        };
        let s1 = build("tier1.onnx", p1(1), p1(128), p1(MAX_ROWS));
        let s2 = build(
            "tier2.onnx",
            p2(1, 1, 1),
            p2(1024, 32 * 1024, 64),
            p2(MAX_ROWS, MAX_TOTAL_KIDS, MAX_ROWS),
        );
        let mut plain = PlainSessions::eager(s1, s2);
        let trunk: Trunk = vec![half::f16::from_f32(0.1); c * CELLS].into();
        let batch = |n1: usize, n2: usize, k: usize| Batch {
            ridx: vec![SPARSE_DIM as i32; n1 * MAX_ACTIVE],
            rscal: vec![0.0; n1 * N_SCALARS],
            n1,
            n1_val_only: 0,
            trunk: (0..n2).map(|_| TrunkSrc::Given(trunk.clone())).collect(),
            nidx: vec![SPARSE_DIM as i32; n2 * MAX_ACTIVE],
            nscal: vec![0.0; n2 * N_SCALARS],
            kids_flat: (0..n2).flat_map(|_| 0..k as i32).collect(),
            kids_len: vec![k as u32; n2],
            slots: SLOTS,
            n_scalars: N_SCALARS,
            arb: None,
        };
        let shapes: Vec<(usize, usize, usize)> = vec![
            (0, 60, 27),
            (0, 250, 27),
            (0, 1000, 27),
            (6, 0, 0),
            (60, 0, 0),
            (250, 0, 0),
            (40, 300, 27),
        ];
        let mut scratch = RunScratch::default();
        let mut times: Vec<Vec<f64>> = vec![Vec::new(); shapes.len()];
        for round in 0..32 {
            for (i, &(n1, n2, k)) in shapes.iter().enumerate() {
                let b = batch(n1, n2, k);
                let t0 = Instant::now();
                run_batch(
                    &mut plain,
                    None,
                    c,
                    gather,
                    false,
                    false,
                    false,
                    false,
                    D_UNIT_LEGACY,
                    &b,
                    &mut scratch,
                )
                .unwrap();
                if round >= 2 {
                    times[i].push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        for (&(n1, n2, k), t) in shapes.iter().zip(&mut times) {
            t.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "tier1 rows {n1:4} tier2 rows {n2:4} kids/row {k:3}: {:6.2} ms",
                t[t.len() / 2]
            );
        }
    }

    /// The runner's CUDA-graph path against the plain sessions on random
    /// batches shaped like self-play's (tier-1 rows, tier-2 rows on given
    /// trunks shared between rows and on the batch's own tier-1 rows,
    /// 1..64 kids per row), timing both. `LATTICE_DIR` names the nets;
    /// `LATTICE_CG1` / `LATTICE_CG2` / `LATTICE_CG_KIDS` the buckets.
    #[test]
    #[ignore]
    fn cuda_graph_runner_parity() {
        let Ok(dir) = std::env::var("LATTICE_DIR") else {
            eprintln!("set LATTICE_DIR");
            return;
        };
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new("ort=warn"))
            .try_init();
        let dir = Path::new(&dir);
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("lattice.json")).unwrap())
                .unwrap();
        let c = meta["c_trunk"].as_u64().unwrap() as usize;
        assert!(meta["trunk_gather"].as_bool().unwrap_or(false));
        let slots = if meta["lview"].as_bool().unwrap_or(false) {
            crate::lview::NET_SLOTS
        } else {
            SLOTS
        };
        let p1 = |b: usize| format!("ridx:{b}x{MAX_ACTIVE},rscal:{b}x{N_SCALARS}");
        let p2 = |b: usize, t: usize, u: usize| {
            format!("hs:{u}x{c}x{MAPN}x{MAPN},hidx:{b},nidx:{b}x{MAX_ACTIVE},nscal:{b}x{N_SCALARS},kid:{t}")
        };
        let build = |name: &str, min: String, opt: String, max: String| {
            let p = dir.join(name);
            let cache = p.with_extension("trt_cache").to_string_lossy().into_owned();
            crate::ort_net::build_trt_profile(&p, true, &cache, &min, &opt, &max).unwrap()
        };
        let s1 = build("tier1.onnx", p1(1), p1(128), p1(MAX_ROWS));
        let s2 = build(
            "tier2.onnx",
            p2(1, 1, 1),
            p2(1024, 32 * 1024, 64),
            p2(MAX_ROWS, MAX_TOTAL_KIDS, MAX_ROWS),
        );
        let mut plain = PlainSessions::eager(s1, s2);
        let t0 = std::time::Instant::now();
        let mut graphs = Graphs::build(dir, true, c).unwrap();
        eprintln!(
            "graphs built in {:.1}s: tier 1 {:?}, tier 2 {:?}",
            t0.elapsed().as_secs_f64(),
            graphs.g1.iter().map(|g| g.rows).collect::<Vec<_>>(),
            graphs
                .g2
                .iter()
                .map(|g| (g.rows, g.kids))
                .collect::<Vec<_>>()
        );
        let mut rng = 4242u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let trunks: Vec<Trunk> = (0..8)
            .map(|_| {
                (0..c * CELLS)
                    .map(|_| f16::from_f32((next() % 2000) as f32 / 1000.0 - 1.0))
                    .collect::<Vec<_>>()
                    .into()
            })
            .collect();
        // (tier-1 rows, tier-1 value-only rows, tier-2 rows), incl. 96-row CG2
        // bucket, chunked tier-1/tier-2 past max buckets, and mixed/pure val-only T1.
        let shapes = [
            (5, 0, 0),
            (0, 0, 7),
            (12, 0, 30),
            (0, 0, 80),
            (40, 0, 100),
            (60, 45, 50),
            (100, 100, 0),
            (0, 0, 200),
            (130, 0, 250),
            (300, 280, 20),
            (0, 0, 600),
            (3, 0, 3),
        ];
        let mut worst = 0f32;
        let (mut tp, mut tg) = (
            vec![Vec::new(); shapes.len()],
            vec![Vec::new(); shapes.len()],
        );
        for round in 0..12 {
            for (si, &(n1, n1_vo, n2)) in shapes.iter().enumerate() {
                let n1_tr = n1 - n1_vo;
                // One batch's contents, built twice (Batch is not Clone).
                let seed = next();
                let mk = |seed: u64| {
                    let mut r = seed | 1;
                    let mut nx = move || {
                        r ^= r << 13;
                        r ^= r >> 7;
                        r ^= r << 17;
                        r
                    };
                    let mut b = Batch {
                        slots,
                        n1,
                        n1_val_only: n1_vo,
                        ..Default::default()
                    };
                    for _ in 0..n1 {
                        for i in 0..MAX_ACTIVE {
                            b.ridx.push(if i < 14 {
                                (nx() % SPARSE_DIM as u64) as i32
                            } else {
                                SPARSE_DIM as i32
                            });
                        }
                        for _ in 0..N_SCALARS {
                            b.rscal.push((nx() % 1000) as f32 / 1000.0);
                        }
                    }
                    for _ in 0..n2 {
                        b.trunk.push(if n1_tr > 0 && nx() % 3 == 0 {
                            TrunkSrc::Row((nx() % n1_tr as u64) as usize)
                        } else {
                            TrunkSrc::Given(trunks[(nx() % 8) as usize].clone())
                        });
                        for i in 0..MAX_ACTIVE {
                            b.nidx.push(if i < 14 {
                                (nx() % SPARSE_DIM as u64) as i32
                            } else {
                                SPARSE_DIM as i32
                            });
                        }
                        for _ in 0..N_SCALARS {
                            b.nscal.push((nx() % 1000) as f32 / 1000.0);
                        }
                        let k = 1 + (nx() % 64) as usize;
                        b.kids_flat
                            .extend((0..k).map(|_| (nx() % (CELLS * slots) as u64) as i32));
                        b.kids_len.push(k as u32);
                    }
                    b
                };
                let b_plain = mk(seed);
                let b_graph = mk(seed);
                let mut sc_plain = RunScratch::default();
                let mut sc_graph = RunScratch::default();
                let t0 = Instant::now();
                let want =
                    run_batch_owned(&mut plain, None, c, true, &b_plain, &mut sc_plain).unwrap();
                let t1 = Instant::now();
                let got = run_batch_owned(
                    &mut plain,
                    Some(&mut graphs),
                    c,
                    true,
                    &b_graph,
                    &mut sc_graph,
                )
                .unwrap();
                let t2 = Instant::now();
                assert_eq!(want.h.len(), n1_tr);
                assert_eq!(got.h.len(), n1_tr);
                if round >= 2 {
                    tp[si].push((t1 - t0).as_secs_f64() * 1e3);
                    tg[si].push((t2 - t1).as_secs_f64() * 1e3);
                }
                let diff = |a: &[f32], b: &[f32]| {
                    assert_eq!(a.len(), b.len());
                    a.iter()
                        .zip(b)
                        .map(|(x, y)| {
                            if x.is_nan() && y.is_nan() {
                                0.0
                            } else {
                                (x - y).abs() / (1.0 + y.abs())
                            }
                        })
                        .fold(0f32, f32::max)
                };
                let hflat = |v: &[Trunk]| -> Vec<f32> {
                    v.iter()
                        .flat_map(|t| t.iter().map(|x| x.to_f32()))
                        .collect()
                };
                let d = [
                    diff(&got.v1, &want.v1),
                    diff(&hflat(&got.h), &hflat(&want.h)),
                    diff(&got.logit, &want.logit),
                    diff(&got.value, &want.value),
                    diff(&got.v2, &want.v2),
                    diff(&got.energy, &want.energy),
                ];
                let m = d.iter().copied().fold(0f32, f32::max);
                if m > 2e-2 {
                    eprintln!(
                        "round {round} shape ({n1}, vo={n1_vo}, {n2}): diffs v1/h/logit/value/v2/energy {d:?}"
                    );
                }
                worst = worst.max(m);
            }
        }
        let med = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        for (i, &(n1, n1_vo, n2)) in shapes.iter().enumerate() {
            eprintln!(
                "tier-1 rows {n1:4} (vo {n1_vo:3}), tier-2 rows {n2:4}: plain {:6.2} ms, graph {:6.2} ms",
                med(&mut tp[i]),
                med(&mut tg[i])
            );
        }
        let cg: Vec<u64> = CG_CALLS.iter().map(|x| x.load(Relaxed)).collect();
        eprintln!(
            "graph calls tier 1 {} / tier 2 {}, fallbacks {} / {}; worst relative diff {worst:.2e}",
            cg[0], cg[1], cg[2], cg[3]
        );
        assert!(cg[0] > 0 && cg[1] > 0, "no graph replays");
        assert!(worst < 5e-2, "graph path disagrees with the plain sessions");
        std::mem::forget(graphs);
    }

    /// CUDA-graph feasibility on the tier-1 net (2026-10-14, after the driver
    /// update to 617.42 / CUDA 13.4 let ONNX Runtime >= 1.27 load). A fixed
    /// batch of `CG_ROWS` (default 128) rows; inputs and outputs live in
    /// device tensors bound once, so the captured graph sees fixed addresses.
    /// Per round: fresh host inputs copied in, a replay, outputs copied out,
    /// checked against a plain session on the same inputs, and both timed.
    /// `LATTICE_DIR` names the nets.
    #[test]
    #[ignore]
    fn cuda_graph_tier1() {
        use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
        use ort::value::Tensor;
        let Ok(dir) = std::env::var("LATTICE_DIR") else {
            eprintln!("set LATTICE_DIR");
            return;
        };
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new("ort=warn"))
            .try_init();
        let dir = Path::new(&dir);
        let b: usize = std::env::var("CG_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let p = dir.join("tier1.onnx");
        let shape = format!("ridx:{b}x{MAX_ACTIVE},rscal:{b}x{N_SCALARS}");
        let cache = |tag: &str| {
            dir.join(format!("tier1_{tag}.trt_cache"))
                .to_string_lossy()
                .into_owned()
        };
        let mut plain = crate::ort_net::build_trt_profile_graph(
            &p,
            true,
            &cache("plain"),
            &shape,
            &shape,
            &shape,
            false,
        )
        .unwrap();
        let mut graph = crate::ort_net::build_trt_profile_graph(
            &p,
            true,
            &cache(if std::env::var("CG_GRAPH").map_or(true, |v| v != "0") {
                "graph"
            } else {
                "bound"
            }),
            &shape,
            &shape,
            &shape,
            std::env::var("CG_GRAPH").map_or(true, |v| v != "0"),
        )
        .unwrap();
        let mem = MemoryInfo::new(
            AllocationDevice::CUDA,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .unwrap();
        let alloc = Allocator::new(&graph, mem).unwrap();
        let mut ridx_d = Tensor::<i32>::new(&alloc, [b, MAX_ACTIVE]).unwrap();
        let mut rscal_d = Tensor::<f32>::new(&alloc, [b, N_SCALARS]).unwrap();
        let v1_d = Tensor::<f32>::new(&alloc, [b]).unwrap();
        let c = {
            let meta: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(dir.join("lattice.json")).unwrap())
                    .unwrap();
            meta["c_trunk"].as_u64().unwrap() as usize
        };
        let h_d = Tensor::<f16>::new(&alloc, [b, c, crate::map::N, crate::map::N]).unwrap();
        // Raw device addresses of the bound buffers, for the cudaMemcpy path.
        let (ridx_p, rscal_p) = (
            ridx_d.data_ptr_mut() as usize,
            rscal_d.data_ptr_mut() as usize,
        );
        let v1_p = v1_d.data_ptr() as usize;
        let lib = unsafe {
            libloading::Library::new("libcudart.so.13")
                .or_else(|_| libloading::Library::new("libcudart.so.12"))
        }
        .expect("the CUDA runtime ORT loaded");
        type Memcpy =
            unsafe extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_void, usize, i32) -> i32;
        let memcpy: libloading::Symbol<Memcpy> = unsafe { lib.get(b"cudaMemcpy") }.unwrap();
        let mut binding = graph.create_binding().unwrap();
        binding.bind_input("ridx", &ridx_d).unwrap();
        binding.bind_input("rscal", &rscal_d).unwrap();
        binding.bind_output("v1", v1_d).unwrap();
        binding.bind_output("h", h_d).unwrap();
        let mut rng = 12345u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let (mut t_plain, mut t_in, mut t_run, mut t_out) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut worst = 0f32;
        let (mut r_in, mut r_run, mut r_out) = (Vec::new(), Vec::new(), Vec::new());
        let mut worst_raw = 0f32;
        for round in 0..40 {
            // Different rows every round: a replay that ignored new inputs
            // (or a stale binding) would repeat the previous round's values.
            let ridx: Vec<i32> = (0..b * MAX_ACTIVE)
                .map(|i| {
                    if i % MAX_ACTIVE < 12 {
                        (next() % SPARSE_DIM as u64) as i32
                    } else {
                        SPARSE_DIM as i32
                    }
                })
                .collect();
            let rscal: Vec<f32> = (0..b * N_SCALARS)
                .map(|_| (next() % 1000) as f32 / 1000.0)
                .collect();
            let t0 = std::time::Instant::now();
            let want = {
                let o = plain
                    .run(ort::inputs![
                        "ridx" => Tensor::from_array((vec![b as i64, MAX_ACTIVE as i64], ridx.clone())).unwrap(),
                        "rscal" => Tensor::from_array((vec![b as i64, N_SCALARS as i64], rscal.clone())).unwrap(),
                    ])
                    .unwrap();
                let (_, v) = o["v1"].try_extract_tensor::<f32>().unwrap();
                v.to_vec()
            };
            let tp = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = std::time::Instant::now();
            Tensor::from_array((vec![b as i64, MAX_ACTIVE as i64], ridx.clone()))
                .unwrap()
                .copy_into(&mut ridx_d)
                .unwrap();
            Tensor::from_array((vec![b as i64, N_SCALARS as i64], rscal.clone()))
                .unwrap()
                .copy_into(&mut rscal_d)
                .unwrap();
            let t2 = std::time::Instant::now();
            let out = graph.run_binding(&binding).unwrap();
            binding.synchronize_outputs().unwrap();
            let t3 = std::time::Instant::now();
            let v1 = out["v1"]
                .downcast_ref::<ort::value::DynTensorValueType>()
                .unwrap();
            let host = v1.to(AllocationDevice::CPU, 0).unwrap();
            let (_, got) = host.try_extract_tensor::<f32>().unwrap();
            let got = got.to_vec();
            let t4 = std::time::Instant::now();
            // The same replay with plain cudaMemcpy in and out (synchronous,
            // so ordered against the session's stream by the host).
            drop(out);
            let u1 = std::time::Instant::now();
            unsafe {
                assert_eq!(
                    memcpy(
                        ridx_p as *mut _,
                        ridx.as_ptr() as *const _,
                        ridx.len() * 4,
                        1
                    ),
                    0
                );
                assert_eq!(
                    memcpy(
                        rscal_p as *mut _,
                        rscal.as_ptr() as *const _,
                        rscal.len() * 4,
                        1
                    ),
                    0
                );
            }
            let u2 = std::time::Instant::now();
            graph.run_binding(&binding).unwrap();
            binding.synchronize_outputs().unwrap();
            let u3 = std::time::Instant::now();
            let mut raw = vec![0f32; b];
            unsafe {
                assert_eq!(
                    memcpy(raw.as_mut_ptr() as *mut _, v1_p as *const _, b * 4, 2),
                    0
                );
            }
            let u4 = std::time::Instant::now();
            let err_raw = raw
                .iter()
                .zip(&want)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            if round >= 4 {
                worst_raw = worst_raw.max(err_raw);
                r_in.push((u2 - u1).as_secs_f64() * 1e3);
                r_run.push((u3 - u2).as_secs_f64() * 1e3);
                r_out.push((u4 - u3).as_secs_f64() * 1e3);
            }
            let err = got
                .iter()
                .zip(&want)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            if round < 3 || err > 1e-2 {
                eprintln!(
                    "round {round}: max |graph - plain| {err:.2e} (v1[0] {} vs {})",
                    got[0], want[0]
                );
            }
            if round >= 4 {
                worst = worst.max(err);
                t_plain.push(tp);
                t_in.push((t2 - t1).as_secs_f64() * 1e3);
                t_run.push((t3 - t2).as_secs_f64() * 1e3);
                t_out.push((t4 - t3).as_secs_f64() * 1e3);
            }
        }
        let med = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        eprintln!(
            "{b} rows: plain {:.3} ms | graph: copy in {:.3} + replay {:.3} + copy out {:.3} ms; worst |diff| {worst:.2e}",
            med(&mut t_plain),
            med(&mut t_in),
            med(&mut t_run),
            med(&mut t_out)
        );
        eprintln!(
            "{b} rows, cudaMemcpy: copy in {:.3} + replay {:.3} + copy out {:.3} ms; worst |diff| {worst_raw:.2e}",
            med(&mut r_in),
            med(&mut r_run),
            med(&mut r_out)
        );
        assert!(
            worst_raw < 1e-2,
            "cudaMemcpy replay disagrees with the plain session"
        );
        assert!(
            worst < 1e-2,
            "graph replay disagrees with the plain session"
        );
    }

    /// Several CUDA graphs in one session: the production tier-1 engine
    /// (dynamic profile 1..MAX_ROWS, as `load` builds it), one captured graph
    /// per batch size selected by the `gpu_graph_id` run option, each with its
    /// own device buffers. Sizes interleave round-robin; every result is
    /// checked against a plain session on the same inputs (replaying the
    /// wrong graph would give another size's values). `LATTICE_DIR`.
    #[test]
    #[ignore]
    fn cuda_graph_ids_tier1() {
        use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
        use ort::session::RunOptions;
        use ort::value::Tensor;
        let Ok(dir) = std::env::var("LATTICE_DIR") else {
            eprintln!("set LATTICE_DIR");
            return;
        };
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new("ort=warn"))
            .try_init();
        let dir = Path::new(&dir);
        let c = {
            let meta: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(dir.join("lattice.json")).unwrap())
                    .unwrap();
            meta["c_trunk"].as_u64().unwrap() as usize
        };
        let p = dir.join("tier1.onnx");
        let p1 = |b: usize| format!("ridx:{b}x{MAX_ACTIVE},rscal:{b}x{N_SCALARS}");
        let cache = p.with_extension("trt_cache").to_string_lossy().into_owned();
        let mut plain = crate::ort_net::build_trt_profile_graph(
            &p,
            true,
            &cache,
            &p1(1),
            &p1(128),
            &p1(MAX_ROWS),
            false,
        )
        .unwrap();
        // TensorRT keeps one captured graph per session (it ignores
        // `gpu_graph_id`: measured 2026-10-14 on ORT 1.26 and 1.31), so
        // CG_PER_SIZE=1 gives each size its own session on the same engine.
        let per_size = std::env::var("CG_PER_SIZE").is_ok_and(|v| v == "1");
        let mk = || {
            crate::ort_net::build_trt_profile_graph(
                &p,
                true,
                &cache,
                &p1(1),
                &p1(128),
                &p1(MAX_ROWS),
                true,
            )
            .unwrap()
        };
        let mut sessions: Vec<Session> = vec![mk()];
        let mem = MemoryInfo::new(
            AllocationDevice::CUDA,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )
        .unwrap();
        let alloc = Allocator::new(&sessions[0], mem).unwrap();
        let lib = unsafe {
            libloading::Library::new("libcudart.so.13")
                .or_else(|_| libloading::Library::new("libcudart.so.12"))
        }
        .unwrap();
        type Memcpy =
            unsafe extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_void, usize, i32) -> i32;
        let memcpy: libloading::Symbol<Memcpy> = unsafe { lib.get(b"cudaMemcpy") }.unwrap();
        let sizes: Vec<usize> = std::env::var("CG_SIZES")
            .ok()
            .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
            .unwrap_or(vec![16, 64, 128, 256]);
        // Per size: (ridx, rscal, v1) device addresses, the binding, run options.
        let mut slots = Vec::new();
        for (i, &b) in sizes.iter().enumerate() {
            let mut ridx_d = Tensor::<i32>::new(&alloc, [b, MAX_ACTIVE]).unwrap();
            let mut rscal_d = Tensor::<f32>::new(&alloc, [b, N_SCALARS]).unwrap();
            let v1_d = Tensor::<f32>::new(&alloc, [b]).unwrap();
            let h_d = Tensor::<f16>::new(&alloc, [b, c, crate::map::N, crate::map::N]).unwrap();
            let ptrs = (
                ridx_d.data_ptr_mut() as usize,
                rscal_d.data_ptr_mut() as usize,
                v1_d.data_ptr() as usize,
            );
            if per_size && i > 0 {
                sessions.push(mk());
            }
            let si = if per_size { i } else { 0 };
            let mut binding = sessions[si].create_binding().unwrap();
            binding.bind_input("ridx", &ridx_d).unwrap();
            binding.bind_input("rscal", &rscal_d).unwrap();
            binding.bind_output("v1", v1_d).unwrap();
            binding.bind_output("h", h_d).unwrap();
            let mut opts = RunOptions::new().unwrap();
            opts.set("gpu_graph_id", (i + 1).to_string()).unwrap();
            slots.push((b, ptrs, binding, opts, ridx_d, rscal_d, si));
        }
        {
            type MemInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;
            let info: libloading::Symbol<MemInfo> = unsafe { lib.get(b"cudaMemGetInfo") }.unwrap();
            let (mut free, mut total) = (0usize, 0usize);
            unsafe { info(&mut free, &mut total) };
            eprintln!(
                "{} sessions: device memory in use {:.0} MiB of {:.0} (all processes)",
                sessions.len(),
                (total - free) as f64 / 1048576.0,
                total as f64 / 1048576.0
            );
        }
        let mut rng = 777u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut times: Vec<(Vec<f64>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); sizes.len()];
        let mut worst = 0f32;
        for round in 0..24 {
            for (k, (b, (rp, sp, vp), binding, opts, _, _, si)) in slots.iter().enumerate() {
                let b = *b;
                let ridx: Vec<i32> = (0..b * MAX_ACTIVE)
                    .map(|i| {
                        if i % MAX_ACTIVE < 12 {
                            (next() % SPARSE_DIM as u64) as i32
                        } else {
                            SPARSE_DIM as i32
                        }
                    })
                    .collect();
                let rscal: Vec<f32> = (0..b * N_SCALARS)
                    .map(|_| (next() % 1000) as f32 / 1000.0)
                    .collect();
                let t0 = std::time::Instant::now();
                let want = {
                    let o = plain
                        .run(ort::inputs![
                            "ridx" => Tensor::from_array((vec![b as i64, MAX_ACTIVE as i64], ridx.clone())).unwrap(),
                            "rscal" => Tensor::from_array((vec![b as i64, N_SCALARS as i64], rscal.clone())).unwrap(),
                        ])
                        .unwrap();
                    let (_, v) = o["v1"].try_extract_tensor::<f32>().unwrap();
                    v.to_vec()
                };
                let tp = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = std::time::Instant::now();
                let mut got = vec![0f32; b];
                unsafe {
                    assert_eq!(
                        memcpy(*rp as *mut _, ridx.as_ptr() as *const _, ridx.len() * 4, 1),
                        0
                    );
                    assert_eq!(
                        memcpy(
                            *sp as *mut _,
                            rscal.as_ptr() as *const _,
                            rscal.len() * 4,
                            1
                        ),
                        0
                    );
                }
                sessions[*si]
                    .run_binding_with_options(binding, opts)
                    .unwrap();
                binding.synchronize_outputs().unwrap();
                unsafe {
                    assert_eq!(
                        memcpy(got.as_mut_ptr() as *mut _, *vp as *const _, b * 4, 2),
                        0
                    );
                }
                let tg = t1.elapsed().as_secs_f64() * 1e3;
                let err = got
                    .iter()
                    .zip(&want)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                if err > 1e-2 {
                    eprintln!("round {round}, {b} rows: max |graph - plain| {err:.2e}");
                }
                if round >= 3 {
                    worst = worst.max(err);
                    times[k].0.push(tp);
                    times[k].1.push(tg);
                }
            }
        }
        for (&b, (tp, tg)) in sizes.iter().zip(&mut times) {
            tp.sort_by(|a, b| a.total_cmp(b));
            tg.sort_by(|a, b| a.total_cmp(b));
            eprintln!(
                "{b:4} rows: plain {:.3} ms, graph (copies included) {:.3} ms",
                tp[tp.len() / 2],
                tg[tg.len() / 2]
            );
        }
        eprintln!("worst |graph - plain| {worst:.2e}");
        assert!(
            worst < 1e-2,
            "a graph replay disagrees with the plain session"
        );
    }

    /// Tier-1 search on random openings next to the greedy steps turn:
    /// root children's visits, search values and static values (all for the
    /// root's mover), and the greedy turn's static value.
    #[test]
    #[ignore]
    fn lattice_search_diag() {
        let (Ok(lat), Ok(steps)) = (std::env::var("LATTICE_DIR"), std::env::var("STEPS_ONNX"))
        else {
            eprintln!("set LATTICE_DIR and STEPS_ONNX");
            return;
        };
        use crate::bfs::Evaluator;
        use rand::SeedableRng;
        let le = OrtLatticeEval::load(Path::new(&lat), "trt", true, 1).unwrap();
        let se = crate::bfs::OnnxEval::load(Path::new(&steps), "trt", true, "/tmp/steps_trt", 1)
            .unwrap();
        let sv = |s: &StepState| -> f32 {
            if s.is_terminal() {
                s.terminal_value()
            } else {
                se.eval(&[s.view()]).unwrap()[0]
            }
        };
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        for g in 0..4 {
            let real = crate::selfplay::random_opening(22, 1.0884, &mut rng).0;
            let start = StepState::begin(&real, g);
            if start.is_terminal() || crate::lattice::necro_kill(&start).is_ok() {
                continue;
            }
            let v0 = sv(&start);
            let mut t = crate::tier1::Tier1::new(start.clone(), Default::default());
            t.run_inflight(&le, 400, 16).unwrap();
            let gr = crate::stepsp::greedy_turn(&real, &se, g).unwrap();
            let gs = StepState::begin(&gr, g);
            let gv = 1.0 - sv(&gs);
            eprintln!(
                "position {g}: static {v0:.3}, search {:.3}, {} root children, {} nodes; greedy turn static {gv:.3}",
                t.root_value(),
                t.nodes[0].children.len(),
                t.nodes.len()
            );
            let mut kids = t.nodes[0].children.clone();
            kids.sort_by_key(|&c| std::cmp::Reverse(t.nodes[c as usize].n));
            for c in kids.iter().take(12) {
                let nd = &t.nodes[*c as usize];
                eprintln!(
                    "  n {:4} q {:.3} static {:.3} kids {}",
                    nd.n,
                    1.0 - nd.q(),
                    1.0 - sv(&nd.state),
                    nd.children.len()
                );
            }
            let best = kids
                .iter()
                .map(|&c| 1.0 - sv(&t.nodes[c as usize].state))
                .fold(f32::MIN, f32::max);
            eprintln!("  best static among root children {best:.3}");
        }
    }

    /// The same weights exported with an image per row (`LATTICE_A`) and as
    /// distinct images plus indices (`LATTICE_B`) give the same outputs, on
    /// expansions mixing cached and computed trunks across lattices.
    #[test]
    #[ignore]
    fn trunk_gather_parity() {
        let (Ok(a), Ok(b)) = (std::env::var("LATTICE_A"), std::env::var("LATTICE_B")) else {
            eprintln!("set LATTICE_A and LATTICE_B");
            return;
        };
        let ea = OrtLatticeEval::load(Path::new(&a), "trt", true, 1).unwrap();
        let eb = OrtLatticeEval::load(Path::new(&b), "trt", true, 1).unwrap();
        let mut lats = Vec::new();
        for seed in 0..6u64 {
            let s = StepState::begin(&crate::game::MinionsState::with_bid(3), seed);
            let mut l = crate::lattice::Lattice::new(s).unwrap();
            l.descend(&ea, crate::lattice::Cursor::at(0, 0.0), 1.5)
                .unwrap();
            lats.push(l);
        }
        let mut slots = Vec::new();
        let mut nodes = Vec::new();
        for l in &mut lats {
            for n in 0..l.nodes.len().min(6) as u32 {
                if l.nodes[n as usize].kind == crate::lattice::Kind::Inner {
                    slots.push(l.request(n).0);
                    nodes.push((nodes.len(), n));
                }
            }
        }
        let mut reqs = Vec::new();
        let mut k = 0;
        for (li, l) in lats.iter().enumerate() {
            for n in 0..l.nodes.len().min(6) as u32 {
                if l.nodes[n as usize].kind != crate::lattice::Kind::Inner {
                    continue;
                }
                reqs.push(ExpandReq {
                    root: &l.start,
                    node: &l.nodes[n as usize].state(),
                    slots: &slots[k],
                    // Odd lattices: computed in the call.
                    trunk: if li % 2 == 0 { l.trunk.clone() } else { None },
                });
                k += 1;
            }
        }
        let (oa, _) = ea.both(&reqs, &[]).unwrap();
        let (ob, _) = eb.both(&reqs, &[]).unwrap();
        let mut worst = 0f32;
        for (x, y) in oa.iter().zip(&ob) {
            worst = worst.max((x.value - y.value).abs());
            for (p, q) in x.logits.iter().zip(&y.logits) {
                worst = worst.max((p - q).abs());
            }
            for (p, q) in x.values.iter().zip(&y.values) {
                worst = worst.max((p - q).abs());
            }
        }
        eprintln!("{} expansions, worst difference {worst}", oa.len());
        assert!(worst < 1e-2, "worst difference {worst}");
    }

    /// Two nets (`LATTICE_A`, `LATTICE_B`; either view) on the same lattice
    /// nodes from random openings: mean per-cell prior total variation,
    /// mean |child value| and |node value| differences, and tier-1 values.
    #[test]
    #[ignore]
    fn view_parity() {
        let (Ok(a), Ok(b)) = (std::env::var("LATTICE_A"), std::env::var("LATTICE_B")) else {
            eprintln!("set LATTICE_A and LATTICE_B");
            return;
        };
        use rand::SeedableRng;
        let ea = OrtLatticeEval::load(Path::new(&a), "trt", true, 1).unwrap();
        let eb = OrtLatticeEval::load(Path::new(&b), "trt", true, 1).unwrap();
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(9);
        let (mut tv, mut ncell, mut dv, mut nk, mut dn, mut nn, mut d1, mut n1) =
            (0f64, 0usize, 0f64, 0usize, 0f64, 0usize, 0f64, 0usize);
        let mut by_stage = [(0f64, 0usize); 3];
        for g in 0..24u64 {
            let real = crate::selfplay::random_opening(22, 1.0884, &mut rng).0;
            let start = StepState::begin(&real, g);
            if start.is_terminal() || crate::lattice::necro_kill(&start).is_ok() {
                continue;
            }
            let mut l = crate::lattice::Lattice::new(start.clone()).unwrap();
            for _ in 0..40 {
                l.descend(&ea, crate::lattice::Cursor::at(0, 0.0), 1.5)
                    .unwrap();
            }
            let (_, va) = ea.both(&[], &[&start]).unwrap();
            let (_, vb) = eb.both(&[], &[&start]).unwrap();
            d1 += f64::from((va[0].v - vb[0].v).abs());
            n1 += 1;
            let ids: Vec<u32> = (0..l.nodes.len() as u32)
                .filter(|&n| l.nodes[n as usize].kind == crate::lattice::Kind::Inner)
                .take(64)
                .collect();
            let slots: Vec<_> = ids.iter().map(|&n| l.request(n).0).collect();
            let reqs: Vec<ExpandReq> = ids
                .iter()
                .zip(&slots)
                .map(|(&n, sl)| ExpandReq {
                    root: &l.start,
                    node: &l.nodes[n as usize].state(),
                    slots: sl,
                    trunk: None,
                })
                .collect();
            let (oa, _) = ea.both(&reqs, &[]).unwrap();
            let (ob, _) = eb.both(&reqs, &[]).unwrap();
            for ((x, y), (sl, r)) in oa.iter().zip(&ob).zip(slots.iter().zip(&reqs)) {
                dn += f64::from((x.value - y.value).abs());
                nn += 1;
                for (p, q) in x.values.iter().zip(&y.values) {
                    dv += f64::from((p - q).abs());
                    nk += 1;
                }
                let mut cells: Vec<u8> = sl.iter().map(|&(c, _)| c).collect();
                cells.sort();
                cells.dedup();
                for c in cells {
                    let ix: Vec<usize> = (0..sl.len()).filter(|&i| sl[i].0 == c).collect();
                    if ix.len() < 2 {
                        continue;
                    }
                    let sm = |lg: &[f32]| {
                        let m = ix.iter().map(|&i| lg[i]).fold(f32::MIN, f32::max);
                        let e: Vec<f64> = ix.iter().map(|&i| f64::from(lg[i] - m).exp()).collect();
                        let z: f64 = e.iter().sum();
                        e.into_iter().map(|v| v / z).collect::<Vec<_>>()
                    };
                    let (pa, pb) = (sm(&x.logits), sm(&y.logits));
                    let t: f64 = pa.iter().zip(&pb).map(|(u, v)| (u - v).abs()).sum::<f64>() / 2.0;
                    tv += t;
                    ncell += 1;
                    let st = match r.node.stage {
                        crate::steps::Stage::Fates => 0,
                        crate::steps::Stage::Moves => 1,
                        _ => 2,
                    };
                    by_stage[st].0 += t;
                    by_stage[st].1 += 1;
                }
            }
        }
        eprintln!(
            "prior TV {:.4} over {ncell} cells (fates {:.4}/{}, moves {:.4}/{}, spawns {:.4}/{}); child value |d| {:.4} over {nk}; node value |d| {:.4} over {nn}; tier-1 value |d| {:.4} over {n1}",
            tv / ncell.max(1) as f64,
            by_stage[0].0 / by_stage[0].1.max(1) as f64, by_stage[0].1,
            by_stage[1].0 / by_stage[1].1.max(1) as f64, by_stage[1].1,
            by_stage[2].0 / by_stage[2].1.max(1) as f64, by_stage[2].1,
            dv / nk.max(1) as f64,
            dn / nn.max(1) as f64,
            d1 / n1.max(1) as f64
        );
    }

    /// Priors vs posteriors at both tiers (`LATTICE_DIR`, `N1`, `POSITIONS`):
    /// tier 1's static value / child values / child priors against its
    /// search; tier 2's head node and kid values against the best complete
    /// turn found below them in the root lattice (static: the turn's tier-1
    /// value; deep: its searched value where searched >= 5 times), and the
    /// per-cell prior against the choice of the best turn found.
    #[test]
    #[ignore]
    fn prior_posterior_diag() {
        let Ok(lat) = std::env::var("LATTICE_DIR") else {
            eprintln!("set LATTICE_DIR");
            return;
        };
        let n1: u32 = std::env::var("N1")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100);
        let npos: usize = std::env::var("POSITIONS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(48);
        use rand::SeedableRng;
        let le = OrtLatticeEval::load(Path::new(&lat), "trt", true, 1).unwrap();
        #[derive(Default)]
        struct Acc {
            x: Vec<f64>,
            y: Vec<f64>,
        }
        impl Acc {
            fn add(&mut self, x: f64, y: f64) {
                self.x.push(x);
                self.y.push(y);
            }
            fn show(&self, name: &str) {
                let n = self.x.len() as f64;
                if n < 2.0 {
                    eprintln!("  {name:44} n {n}");
                    return;
                }
                let mx = self.x.iter().sum::<f64>() / n;
                let my = self.y.iter().sum::<f64>() / n;
                let (mut sxy, mut sxx, mut syy, mut mae) = (0.0, 0.0, 0.0, 0.0);
                for (a, b) in self.x.iter().zip(&self.y) {
                    sxy += (a - mx) * (b - my);
                    sxx += (a - mx) * (a - mx);
                    syy += (b - my) * (b - my);
                    mae += (a - b).abs();
                }
                eprintln!(
                    "  {name:44} n {:6}  MAE {:.3}  bias(prior-post) {:+.3}  corr {:.3}  sd prior {:.3} post {:.3}",
                    n as usize,
                    mae / n,
                    mx - my,
                    sxy / (sxx * syy).sqrt().max(1e-12),
                    (sxx / n).sqrt(),
                    (syy / n).sqrt()
                );
            }
        }
        let mut t1v = Acc::default();
        let mut t1c = Acc::default();
        let (mut t1kl, mut t1top, mut t1n, mut t1pm) = (0f64, 0usize, 0usize, 0f64);
        // Same currency for policy and value: whose top pick is the search's?
        // [prior, static value] x [most visited, best searched (n >= 5)].
        let mut t1pick = [[0usize; 2]; 2];
        let mut t1pick_n = [0usize; 2];
        let (mut rho_p, mut rho_v, mut rho_n) = (0f64, 0f64, 0usize);
        let (mut c2top_v, mut c2top_n) = (0usize, 0usize);
        let mut node_s: [Acc; 3] = Default::default();
        let mut node_d = Acc::default();
        let mut kid_s: [Acc; 3] = Default::default();
        let mut kid_d = Acc::default();
        let (mut cells, mut top, mut mass, mut chance) = (0usize, 0usize, 0f64, 0f64);
        let bucket = |c: usize| {
            if c <= 1 {
                0
            } else if c < 10 {
                1
            } else {
                2
            }
        };
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(17);
        let mut done = 0;
        while done < npos {
            let real = crate::selfplay::random_opening(22, 1.0884, &mut rng).0;
            let start = StepState::begin(&real, done as u64);
            if start.is_terminal() || crate::lattice::necro_kill(&start).is_ok() {
                continue;
            }
            done += 1;
            let (_, v0) = le.both(&[], &[&start]).unwrap();
            let mut t = crate::tier1::Tier1::new(start.clone(), Default::default());
            t.run_inflight(&le, n1, 16).unwrap();
            t1v.add(f64::from(v0[0].v), t.root_value());
            let l = t.lattice(0);
            // Tier 1: children.
            let pri = t.priors(0);
            let ch = &t.nodes[0].children;
            let tot: f64 = ch.iter().map(|&c| f64::from(t.nodes[c as usize].n)).sum();
            let mut deep: HashMap<u32, f64> = HashMap::new();
            let (mut best_p, mut best_n) = (0usize, 0usize);
            for (i, &c) in ch.iter().enumerate() {
                let nd = &t.nodes[c as usize];
                let sv = l.nodes[nd.sink as usize].value.map(f64::from);
                if nd.n >= 5 {
                    deep.insert(nd.sink, 1.0 - nd.q());
                    if let Some(sv) = sv {
                        t1c.add(sv, 1.0 - nd.q());
                    }
                }
                if pri[i] > pri[best_p] {
                    best_p = i;
                }
                if nd.n > t.nodes[ch[best_n] as usize].n {
                    best_n = i;
                }
                let q = f64::from(nd.n) / tot.max(1.0);
                if q > 0.0 {
                    t1kl += q * (q / pri[i].max(1e-12)).ln();
                }
            }
            if !ch.is_empty() {
                t1n += 1;
                t1top += usize::from(best_p == best_n);
                t1pm += pri[best_n];
                let sv: Vec<f64> = ch
                    .iter()
                    .map(|&c| {
                        l.nodes[t.nodes[c as usize].sink as usize]
                            .value
                            .map_or(f64::MIN, f64::from)
                    })
                    .collect();
                let best_v = (0..ch.len())
                    .max_by(|&a, &b| sv[a].total_cmp(&sv[b]))
                    .unwrap();
                t1pick_n[0] += 1;
                t1pick[0][0] += usize::from(best_p == best_n);
                t1pick[1][0] += usize::from(best_v == best_n);
                let srch: Vec<usize> = (0..ch.len())
                    .filter(|&i| t.nodes[ch[i] as usize].n >= 5)
                    .collect();
                if srch.len() >= 2 {
                    let q = |i: usize| 1.0 - t.nodes[ch[i] as usize].q();
                    let best_s = *srch
                        .iter()
                        .max_by(|&&a, &&b| q(a).total_cmp(&q(b)))
                        .unwrap();
                    let bp = *srch
                        .iter()
                        .max_by(|&&a, &&b| pri[a].total_cmp(&pri[b]))
                        .unwrap();
                    let bv = *srch
                        .iter()
                        .max_by(|&&a, &&b| sv[a].total_cmp(&sv[b]))
                        .unwrap();
                    t1pick_n[1] += 1;
                    t1pick[0][1] += usize::from(bp == best_s);
                    t1pick[1][1] += usize::from(bv == best_s);
                    if srch.len() >= 3 {
                        let rank = |f: &dyn Fn(usize) -> f64| {
                            let mut ix = srch.clone();
                            ix.sort_by(|&a, &b| f(a).total_cmp(&f(b)));
                            let mut r = vec![0f64; ch.len()];
                            for (k, &i) in ix.iter().enumerate() {
                                r[i] = k as f64;
                            }
                            r
                        };
                        let rq = rank(&|i| q(i));
                        let rp = rank(&|i| pri[i]);
                        let rv = rank(&|i| sv[i]);
                        let sp = |a: &[f64], b: &[f64]| {
                            let n = srch.len() as f64;
                            let d: f64 = srch.iter().map(|&i| (a[i] - b[i]).powi(2)).sum();
                            1.0 - 6.0 * d / (n * (n * n - 1.0))
                        };
                        rho_p += sp(&rp, &rq);
                        rho_v += sp(&rv, &rq);
                        rho_n += 1;
                    }
                }
            }
            // Tier 2: the root lattice's sinks.
            let sinks: Vec<(crate::lattice::Key, f64, f64)> = l
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| n.kind == crate::lattice::Kind::Sink)
                .filter_map(|(i, n)| {
                    n.value.map(|v| {
                        let v = f64::from(v);
                        (n.key, v, deep.get(&(i as u32)).copied().unwrap_or(v))
                    })
                })
                .collect();
            let best = |k: &crate::lattice::Key| {
                let (mut c, mut bs, mut bd) = (0usize, f64::MIN, f64::MIN);
                for (sk, sv, dv) in &sinks {
                    if sk.includes(k) {
                        c += 1;
                        bs = bs.max(*sv);
                        bd = bd.max(*dv);
                    }
                }
                (c, bs, bd)
            };
            for x in &l.nodes {
                if x.kind != crate::lattice::Kind::Inner || !x.expanded || x.n == 0 {
                    continue;
                }
                let (c, bs, bd) = best(&x.key);
                if c > 0 {
                    let hv = x.w / f64::from(x.n);
                    node_s[bucket(c)].add(hv, bs);
                    if c >= 10 {
                        node_d.add(hv, bd);
                    }
                }
                let mut i = 0;
                while i < x.kids.len() {
                    let var = x.kids[i].var;
                    let j = i + x.kids[i..].iter().take_while(|k| k.var == var).count();
                    let mut post: Vec<(usize, f64)> = Vec::new();
                    for k in i..j {
                        let kd = &x.kids[k];
                        if kd.dead {
                            continue;
                        }
                        let (c, bs, bd) = best(&x.key.with(kd.var as usize, kd.choice));
                        if c > 0 {
                            kid_s[bucket(c)].add(f64::from(kd.v), bs);
                            if c >= 10 {
                                kid_d.add(f64::from(kd.v), bd);
                            }
                            post.push((k, bs));
                        }
                    }
                    if post.len() >= 2 {
                        let pb = post.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
                        let pa = (i..j)
                            .filter(|&k| !x.kids[k].dead)
                            .max_by(|&a, &b| x.kids[a].logp.total_cmp(&x.kids[b].logp))
                            .unwrap();
                        let pv = post
                            .iter()
                            .map(|&(k, _)| k)
                            .max_by(|&a, &b| x.kids[a].v.total_cmp(&x.kids[b].v))
                            .unwrap();
                        c2top_v += usize::from(pv == pb);
                        c2top_n += 1;
                        cells += 1;
                        top += usize::from(pa == pb);
                        mass += f64::from(x.kids[pb].logp).exp();
                        chance += 1.0 / (i..j).filter(|&k| !x.kids[k].dead).count() as f64;
                    }
                    i = j;
                }
            }
        }
        eprintln!("prior vs posterior, {npos} positions, n1 {n1}, net {lat}");
        eprintln!("tier 1 (values for the mover):");
        t1v.show("root: net value vs search value");
        t1c.show("children n>=5: net value vs searched");
        eprintln!(
            "  children policy: KL(visits || prior) {:.3}, prior top = most visited {:.3}, prior mass on most visited {:.3} ({t1n} roots)",
            t1kl / t1n.max(1) as f64,
            t1top as f64 / t1n.max(1) as f64,
            t1pm / t1n.max(1) as f64
        );
        eprintln!(
            "  top pick = most visited ({} roots): prior {:.3}, static value {:.3}; = best searched child (n>=5, {} roots): prior {:.3}, static value {:.3}",
            t1pick_n[0],
            t1pick[0][0] as f64 / t1pick_n[0].max(1) as f64,
            t1pick[1][0] as f64 / t1pick_n[0].max(1) as f64,
            t1pick_n[1],
            t1pick[0][1] as f64 / t1pick_n[1].max(1) as f64,
            t1pick[1][1] as f64 / t1pick_n[1].max(1) as f64
        );
        eprintln!(
            "  Spearman vs searched value over children n>=5 ({rho_n} roots): prior {:.3}, static value {:.3}",
            rho_p / rho_n.max(1) as f64,
            rho_v / rho_n.max(1) as f64
        );
        eprintln!("tier 2, root lattice (posterior = best complete turn found below):");
        for (b, name) in ["1 turn", "2-9 turns", "10+ turns"].iter().enumerate() {
            node_s[b].show(&format!("node value vs best static, {name}"));
        }
        node_d.show("node value vs best deep, 10+ turns");
        for (b, name) in ["1 turn", "2-9 turns", "10+ turns"].iter().enumerate() {
            kid_s[b].show(&format!("kid value vs best static, {name}"));
        }
        kid_d.show("kid value vs best deep, 10+ turns");
        eprintln!(
            "  per-cell top pick = best turn's choice: prior {:.3}, kid value {:.3} (uniform {:.3}), prior mass on it {:.3} ({cells} cells)",
            top as f64 / cells.max(1) as f64,
            c2top_v as f64 / c2top_n.max(1) as f64,
            chance / cells.max(1) as f64,
            mass / cells.max(1) as f64
        );
    }

    #[test]
    #[ignore]
    fn lattice_onnx_parity() {
        let (Ok(lat), Ok(steps)) = (std::env::var("LATTICE_DIR"), std::env::var("STEPS_ONNX"))
        else {
            eprintln!("set LATTICE_DIR and STEPS_ONNX");
            return;
        };
        let le = OrtLatticeEval::load(Path::new(&lat), "trt", true, 1).unwrap();
        let se = crate::bfs::OnnxEval::load(Path::new(&steps), "cuda", false, "/tmp/steps_trt", 1)
            .unwrap();
        let mut s = StepState::begin(&crate::game::MinionsState::with_bid(3), 1);
        let mut states = Vec::new();
        for _ in 0..6 {
            states.push(s.clone());
            let mut l = crate::lattice::Lattice::new(s.clone()).unwrap();
            if l.terminal.is_some() {
                break;
            }
            let (sink, _, _) = l
                .descend(&le, crate::lattice::Cursor::at(0, 0.0), 1.5)
                .unwrap();
            assert!(l.trunk.is_some(), "the descent never got a trunk");
            s = l.nodes[sink as usize].state().clone();
            if s.is_terminal() {
                break;
            }
        }
        let refs: Vec<&StepState> = states.iter().collect();
        let a = le.value(&refs).unwrap();
        let views: Vec<View> = states.iter().map(|s| s.view()).collect();
        use crate::bfs::Evaluator;
        let b = se.eval(&views).unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 2e-3, "{a:?} vs {b:?}");
        }
        eprintln!("tier-1 values {a:?} match");
        let mut l = crate::lattice::Lattice::new(states[0].clone()).unwrap();
        let mut cur = crate::lattice::Cursor::at(0, 0.0);
        if let crate::lattice::Need::Expand(n) = l.advance(&mut cur, 1.5).unwrap() {
            let (slots, node) = l.request(n);
            let req = |trunk| ExpandReq {
                root: &l.start,
                node,
                slots: &slots,
                trunk,
            };
            let fresh = le.expand(&[req(None)]).unwrap().pop().unwrap();
            let trunk = fresh.trunk.clone().expect("computed trunk");
            let cached = le
                .expand(&[req(Some(trunk.clone()))])
                .unwrap()
                .pop()
                .unwrap();
            assert!(fresh
                .logits
                .iter()
                .chain(&fresh.values)
                .all(|x| x.is_finite()));
            for (x, y) in fresh.logits.iter().zip(&cached.logits) {
                assert!(
                    (x - y).abs() < 1e-3,
                    "cached trunk differs: {:?} vs {:?}",
                    fresh.logits,
                    cached.logits
                );
            }
            let reqs: Vec<ExpandReq> = (0..5)
                .map(|i| {
                    req(if i % 2 == 0 {
                        None
                    } else {
                        Some(trunk.clone())
                    })
                })
                .collect();
            for bsz in [1usize, 2, 5] {
                let (outs, vals) = le.both(&reqs[..bsz], &refs).unwrap();
                for o in &outs {
                    for (x, y) in o.logits.iter().zip(&fresh.logits) {
                        assert!((x - y).abs() < 1e-3, "batch {bsz} differs");
                    }
                }
                assert!((vals[0].v - a[0]).abs() < 2e-3);
            }
            eprintln!(
                "logits {:?} values {:?} v {}",
                fresh.logits, fresh.values, fresh.value
            );
        }
    }

    #[test]
    fn per_model_lview_v2_meta_and_coexistence_in_same_process() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root_dir = env::temp_dir().join(format!("minions_ort_v2_test_{}_{stamp}", process::id()));
        let v1_dir = root_dir.join("gen1356");
        let v2_dir = root_dir.join("gen1366");
        let v2_lat_only = root_dir.join("v2_lat_only");
        fs::create_dir_all(&v1_dir).unwrap();
        fs::create_dir_all(&v2_dir).unwrap();
        fs::create_dir_all(&v2_lat_only).unwrap();

        fs::write(
            v1_dir.join("lattice.json"),
            r#"{"c_trunk": 96, "trunk_gather": true, "lview": true}"#,
        )
        .unwrap();
        fs::write(v1_dir.join("meta.json"), r#"{"lview": true}"#).unwrap();

        fs::write(
            v2_dir.join("lattice.json"),
            r#"{"c_trunk": 96, "trunk_gather": true, "lview": true}"#,
        )
        .unwrap();
        fs::write(
            v2_dir.join("meta.json"),
            r#"{"lview": true, "lview_v2": true}"#,
        )
        .unwrap();

        fs::write(
            v2_lat_only.join("lattice.json"),
            r#"{"c_trunk": 96, "trunk_gather": true, "lview": true, "lview_v2": true}"#,
        )
        .unwrap();

        let m1 = parse_model_meta(&v1_dir).unwrap();
        let m2 = parse_model_meta(&v2_dir).unwrap();
        let m3 = parse_model_meta(&v2_lat_only).unwrap();
        let _ = fs::remove_dir_all(&root_dir);

        assert!(m1.lview && !m1.lview_v2);
        assert!(m2.lview && m2.lview_v2);
        assert!(m3.lview && m3.lview_v2);

        // Two OrtLatticeEval instances in the same process (champion V1 + candidate V2).
        let eval_v1 = OrtLatticeEval {
            queue: Arc::new(Queue::default()),
            runners: Vec::new(),
            value_prior_tau: 0.0,
            prior_temp: 1.0,
            lview: true,
            lview_v2: false,
            arb_roster: false,
            arb_folded: false,
            arb_compact: false,
            per_side_necro: false,
            d_unit: D_UNIT_LEGACY,
            t0_cache: None,
            sparse_planes: DEFAULT_SPARSE_PLANES,
            n_scalars: N_SCALARS_S16,
            lv_slots: NET_SLOTS_V46,
            bootstrap_match_equity: false,
            cache: Some(Arc::new(T2Cache {
                shards: (0..CACHE_SHARDS).map(|_| Mutex::default()).collect(),
                cap: 1024,
            })),
            t1_val_cache: None,
        };
        let eval_v2 = OrtLatticeEval {
            queue: Arc::new(Queue::default()),
            runners: Vec::new(),
            value_prior_tau: 0.0,
            prior_temp: 1.0,
            lview: true,
            lview_v2: true,
            arb_roster: false,
            arb_folded: false,
            arb_compact: false,
            per_side_necro: false,
            d_unit: D_UNIT_LEGACY,
            t0_cache: None,
            sparse_planes: SPARSE_PLANES,
            n_scalars: N_SCALARS,
            lv_slots: NET_SLOTS_V46,
            bootstrap_match_equity: false,
            cache: Some(Arc::new(T2Cache {
                shards: (0..CACHE_SHARDS).map(|_| Mutex::default()).collect(),
                cap: 1024,
            })),
            t1_val_cache: None,
        };
        assert!(!eval_v1.lview_v2());
        assert!(eval_v2.lview_v2());
        assert!(!eval_lview_v2(&eval_v1));
        assert!(eval_lview_v2(&eval_v2));
        // Interleaved probes never cross-contaminate.
        assert!(!eval_lview_v2(&eval_v1));
        assert!(eval_lview_v2(&eval_v2));

        // Walk to a Stage::Spawns state with a decided spawn=0 cell and verify per-model batch assembly.
        let mut real = MinionsState::with_bid(6);
        real.turn = 1;
        let root_st = StepState::begin(&real, 19);
        let mut cur = root_st.clone();
        while cur.stage != Stage::Spawns {
            let opts = cur.options();
            cur = cur.child(opts[0]);
        }
        let skipped = cur.spawn_cells[cur.idx];
        let node_st = cur.child(0);
        assert_eq!(node_st.stage, Stage::Spawns);
        let trunk: Trunk = vec![f16::ZERO; 96 * CELLS].into();
        let slots = vec![(node_st.spawn_cells[node_st.idx], 0u8)];
        let req = ExpandReq {
            root: &root_st,
            node: &node_st,
            slots: &slots,
            trunk: Some(trunk),
        };

        let reqs = [req];

        let pb1 = prepare_batch(
            &reqs,
            &[&root_st],
            &[],
            eval_v1.lview,
            eval_v1.lview_v2,
            0.0,
            eval_v1.cache.as_deref(),
        );
        let pb2 = prepare_batch(
            &reqs,
            &[&root_st],
            &[],
            eval_v2.lview,
            eval_v2.lview_v2,
            0.0,
            eval_v2.cache.as_deref(),
        );

        let skip_idx = (LV_SPAWN_SKIP * CELLS + skipped as usize) as i32;
        assert!(!pb1.batch.nidx.contains(&skip_idx));
        assert!(pb2.batch.nidx.contains(&skip_idx));
        for k in [3, 6, 8, 11, 13, 14, 15] {
            assert_eq!(pb1.batch.nscal[k].to_bits(), 0f32.to_bits());
            assert_eq!(pb1.batch.rscal[k].to_bits(), 0f32.to_bits());
        }
        assert_eq!(pb2.batch.nscal[14], 1.0);
        assert!(pb2.batch.nscal[15] > 0.0);
        assert_ne!(pb2.batch.rscal[3], 0.0);
        assert_ne!(pb1.keys[0], pb2.keys[0]);
    }

    /// Verbatim `7518e7e` `Batch` + `prepare_batch` + `merge` + `tier-2 inputs`
    /// reference for bit-exact parity verification and CPU microbenchmarks.
    #[derive(Default)]
    struct RefBatch {
        ridx: Vec<i32>,
        rscal: Vec<f32>,
        n1: usize,
        trunk: Vec<TrunkSrc>,
        nidx: Vec<i32>,
        nscal: Vec<f32>,
        kids: Vec<Vec<i32>>,
        slots: usize,
    }

    impl RefBatch {
        fn append(&mut self, o: RefBatch) {
            let off = self.n1;
            self.ridx.extend(o.ridx);
            self.rscal.extend(o.rscal);
            self.n1 += o.n1;
            self.trunk.extend(o.trunk.into_iter().map(|t| match t {
                TrunkSrc::Row(i) => TrunkSrc::Row(i + off),
                g => g,
            }));
            self.nidx.extend(o.nidx);
            self.nscal.extend(o.nscal);
            self.kids.extend(o.kids);
            if self.slots == 0 {
                self.slots = o.slots;
            }
        }
    }

    fn ref_push_act(act: &[u16], sc: &[f32; N_SCALARS], idx: &mut Vec<i32>, scal: &mut Vec<f32>) {
        for i in 0..MAX_ACTIVE {
            idx.push(act.get(i).map_or(SPARSE_DIM as i32, |&x| i32::from(x)));
        }
        scal.extend_from_slice(sc);
    }

    fn ref_node_feats(
        s: &StepState,
        lv: bool,
        lv2: bool,
        root: bool,
    ) -> (Vec<u16>, [f32; N_SCALARS]) {
        let mut act = Vec::with_capacity(MAX_ACTIVE);
        let mut sc = [0f32; N_SCALARS];
        if lv {
            node_features_ver(s, lv2, &mut act, &mut sc);
        } else if root {
            s.view().features(&mut act, &mut sc);
        } else {
            t2_view(s).features(&mut act, &mut sc);
        }
        (act, sc)
    }

    fn ref_prepare_batch(
        reqs: &[ExpandReq],
        states: &[&StepState],
        lv: bool,
        lv2: bool,
        value_prior_tau: f32,
        cache: Option<&T2Cache>,
    ) -> (RefBatch, Vec<usize>, Vec<Option<ExpandOut>>, Vec<Option<u128>>, Vec<Option<usize>>) {
        let mut b = RefBatch {
            slots: if lv { NET_SLOTS } else { SLOTS },
            ..Default::default()
        };
        let live: Vec<usize> = (0..states.len())
            .filter(|&i| !states[i].is_terminal())
            .collect();
        for &i in &live {
            let (act, sc) = ref_node_feats(states[i], lv, lv2, true);
            ref_push_act(&act, &sc, &mut b.ridx, &mut b.rscal);
            b.n1 += 1;
        }
        let mut root_row: HashMap<*const StepState, usize> = HashMap::new();
        let mut root_key: HashMap<*const StepState, u128> = HashMap::new();
        let mut hits: Vec<Option<ExpandOut>> = Vec::with_capacity(reqs.len());
        let mut keys: Vec<Option<u128>> = Vec::new();
        let mut computed = Vec::with_capacity(reqs.len());
        for r in reqs {
            let (act, sc) = ref_node_feats(r.node, lv, lv2, false);
            let kids: Vec<i32> = if lv {
                let st = r.node.stage;
                let ns = NET_SLOTS as i32;
                r.slots
                    .iter()
                    .map(|&(c, s)| c as i32 * ns + i32::from(net_slot(st, s)))
                    .collect()
            } else {
                r.slots
                    .iter()
                    .map(|&(c, s)| c as i32 * SLOTS as i32 + i32::from(s))
                    .collect()
            };
            let key = match (cache, &r.trunk) {
                (Some(c), Some(_)) => {
                    let fp = *root_key
                        .entry(r.root as *const StepState)
                        .or_insert_with(|| {
                            let (ra, rs) = ref_node_feats(r.root, lv, lv2, true);
                            t2_key(0, &ra, &rs, &[])
                        });
                    let k = t2_key(fp, &act, &sc, &kids);
                    if let Some(h) = c.get(k, value_prior_tau) {
                        hits.push(Some(h));
                        continue;
                    }
                    Some(k)
                }
                _ => None,
            };
            hits.push(None);
            keys.push(key);
            let src = match &r.trunk {
                Some(t) => {
                    computed.push(None);
                    TrunkSrc::Given(t.clone())
                }
                None => {
                    let row = *root_row
                        .entry(r.root as *const StepState)
                        .or_insert_with(|| {
                            let (ra, rs) = ref_node_feats(r.root, lv, lv2, true);
                            ref_push_act(&ra, &rs, &mut b.ridx, &mut b.rscal);
                            b.n1 += 1;
                            b.n1 - 1
                        });
                    computed.push(Some(row));
                    TrunkSrc::Row(row)
                }
            };
            b.trunk.push(src);
            ref_push_act(&act, &sc, &mut b.nidx, &mut b.nscal);
            b.kids.push(kids);
        }
        (b, live, hits, keys, computed)
    }

    fn ref_t2_inputs(
        b: &RefBatch,
        t1_h: &[Trunk],
        c: usize,
        gather: bool,
    ) -> (Vec<i32>, Vec<f16>, Vec<i32>) {
        let hw = c * CELLS;
        let n2 = b.kids.len();
        let per_row = (CELLS * if b.slots > 0 { b.slots } else { SLOTS }) as i32;
        let kid: Vec<i32> = b
            .kids
            .iter()
            .enumerate()
            .flat_map(|(i, ks)| ks.iter().map(move |&x| i as i32 * per_row + x))
            .collect();
        let kid = if kid.is_empty() { vec![0] } else { kid };
        let mut h = Vec::with_capacity(if gather { 64 * hw } else { n2 * hw });
        let mut hidx: Vec<i32> = Vec::with_capacity(n2);
        if gather {
            let mut seen: HashMap<(bool, usize), i32> = HashMap::new();
            for tr in &b.trunk {
                let (key, img): ((bool, usize), &[f16]) = match tr {
                    TrunkSrc::Given(x) => ((false, x.as_ptr() as usize), x),
                    TrunkSrc::Row(i) => ((true, *i), &t1_h[*i]),
                };
                let u = *seen.entry(key).or_insert_with(|| {
                    h.extend_from_slice(img);
                    (h.len() / hw - 1) as i32
                });
                hidx.push(u);
            }
        } else {
            for tr in &b.trunk {
                match tr {
                    TrunkSrc::Given(x) => h.extend_from_slice(x),
                    TrunkSrc::Row(i) => h.extend_from_slice(&t1_h[*i]),
                }
            }
        }
        (kid, h, hidx)
    }

    fn build_realistic_workload(
        n_roots: usize,
        nodes_per_root: usize,
        c: usize,
    ) -> (Vec<StepState>, Vec<Vec<(StepState, Vec<(u8, u8)>)>>, Vec<Trunk>) {
        let mut roots = Vec::with_capacity(n_roots);
        let mut groups = Vec::with_capacity(n_roots);
        let mut trunks = Vec::with_capacity(n_roots);
        let hw = c * CELLS;
        for ri in 0..n_roots {
            let mut real = MinionsState::with_bid((ri % 7) as i16 - 2);
            real.turn = 1 + (ri % 5) as u16;
            real.money = [5 + (ri % 6) as u16, 4 + (ri % 5) as u16];
            let root = StepState::begin(&real, 100 + ri as u64);
            let mut cur = root.clone();
            let mut rng = (ri as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut nodes = Vec::with_capacity(nodes_per_root);
            for ni in 0..nodes_per_root {
                let opts = cur.options();
                if cur.is_terminal() || opts.is_empty() {
                    cur = root.clone();
                }
                let opts = cur.options();
                let cell = match cur.stage {
                    Stage::Fates => cur.enemies[cur.idx],
                    Stage::Moves | Stage::PickNecro => cur.friends[cur.idx],
                    Stage::Spawns => cur.spawn_cells[cur.idx],
                    Stage::Terminal
            | Stage::EndDurations
            | Stage::CardSettlement
            | Stage::PostCombatBoard
            | Stage::CombatSpells => 0,
                };
                // Mix normal multi-kid rows and 0-kid decl rows (fv=2).
                let slots: Vec<(u8, u8)> = if ni % 7 == 6 {
                    Vec::new()
                } else {
                    opts.iter().map(|&o| (cell, o)).collect()
                };
                nodes.push((cur.clone(), slots));
                if !opts.is_empty() {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let pick = opts[(rng as usize) % opts.len()];
                    let nxt = cur.child(pick);
                    if nxt.flipped == cur.flipped && nxt.base.turn == cur.base.turn && !nxt.is_terminal() {
                        cur = nxt;
                    } else {
                        cur = root.clone();
                    }
                }
            }
            let trunk: Trunk = (0..hw)
                .map(|k| f16::from_f32(((ri * 31 + k) % 251) as f32 * 0.01 - 1.0))
                .collect::<Vec<_>>()
                .into();
            roots.push(root);
            groups.push(nodes);
            trunks.push(trunk);
        }
        (roots, groups, trunks)
    }

    #[test]
    fn batch_merge_t2_inputs_and_cache_bit_exact_parity() {
        let c = 96usize;
        let hw = c * CELLS;
        let (roots, groups, trunks) = build_realistic_workload(8, 10, c);
        let state_refs: Vec<&StepState> = roots.iter().collect();

        for (lv, lv2) in [(false, false), (true, false), (true, true)] {
            for gather in [true, false] {
                let cache_ref = T2Cache {
                    shards: (0..CACHE_SHARDS).map(|_| Mutex::default()).collect(),
                    cap: 4096,
                };
                let cache_opt = T2Cache {
                    shards: (0..CACHE_SHARDS).map(|_| Mutex::default()).collect(),
                    cap: 4096,
                };

                // Build 4 sub-batches (simulating 4 workers) and merge them.
                let mut ref_all = RefBatch::default();
                let mut opt_jobs: Vec<Job> = Vec::new();
                let mut all_opt_keys = Vec::new();

                for pass in 0..2 {
                    for chunk in 0..4 {
                        let mut reqs = Vec::new();
                        for ri in (chunk * 2)..(chunk * 2 + 2) {
                            for (ni, (node, slots)) in groups[ri].iter().enumerate() {
                                reqs.push(ExpandReq {
                                    root: &roots[ri],
                                    node,
                                    slots,
                                    trunk: if ni % 3 == 0 {
                                        None
                                    } else {
                                        Some(trunks[ri].clone())
                                    },
                                });
                            }
                        }
                        let st_slice = &state_refs[chunk * 2..chunk * 2 + 2];
                        let (rb, rlive, rhits, rkeys, rcomp) =
                            ref_prepare_batch(&reqs, st_slice, lv, lv2, 0.25, Some(&cache_ref));
                        let pb = prepare_batch(&reqs, st_slice, &[], lv, lv2, 0.25, Some(&cache_opt));

                        assert_eq!(pb.live_trunk, rlive);
                        assert!(pb.val_only_plan.is_empty());
                        assert_eq!(pb.keys, rkeys, "t2_key mismatch lv={lv} lv2={lv2}");
                        assert_eq!(pb.computed, rcomp);
                        assert_eq!(pb.hits.len(), rhits.len());
                        for (gh, wh) in pb.hits.iter().zip(&rhits) {
                            match (gh, wh) {
                                (None, None) => {}
                                (Some(a), Some(b)) => {
                                    assert_eq!(a.value.to_bits(), b.value.to_bits());
                                    assert_eq!(a.energy.to_bits(), b.energy.to_bits());
                                    assert_eq!(
                                        a.values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                        b.values.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                                    );
                                    assert_eq!(
                                        a.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                        b.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                                    );
                                }
                                _ => panic!("cache hit/miss mismatch"),
                            }
                        }

                        assert_eq!(pb.batch.n1, rb.n1);
                        assert_eq!(pb.batch.n2(), rb.kids.len());
                        assert_eq!(pb.batch.ridx, rb.ridx);
                        assert_eq!(
                            pb.batch.rscal.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            rb.rscal.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                        );
                        assert_eq!(pb.batch.nidx, rb.nidx);
                        assert_eq!(
                            pb.batch.nscal.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            rb.nscal.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                        );
                        let rb_flat: Vec<i32> = rb.kids.iter().flatten().copied().collect();
                        let rb_lens: Vec<u32> = rb.kids.iter().map(|v| v.len() as u32).collect();
                        assert_eq!(pb.batch.kids_flat, rb_flat);
                        assert_eq!(pb.batch.kids_len, rb_lens);

                        // Populate caches on pass 0 so pass 1 exercises cache hits & truncates.
                        if pass == 0 {
                            for (idx, k) in rkeys.iter().enumerate() {
                                if let Some(k) = k {
                                    let nk = rb_lens[idx] as usize;
                                    let eo = ExpandOut {
                                        logits: (0..nk).map(|j| (j as f32 + 0.5) * 4.0).collect(),
                                        values: (0..nk).map(|j| j as f32 + 0.5).collect(),
                                        value: 0.42 + idx as f32 * 0.001,
                                        energy: -0.17 + idx as f32 * 0.002,
                                        trunk: None,
                                    };
                                    cache_ref.put(*k, &eo, 0.25);
                                    cache_opt.put(*k, &eo, 0.25);
                                }
                            }
                            all_opt_keys.push((
                                pb.batch.n1_trunks(),
                                pb.batch.n1_val_only,
                                pb.batch.n2(),
                                pb.batch.kids_flat.len(),
                            ));
                            ref_all.append(rb);
                            let (tx, _rx) = ReplySlot::new();
                            opt_jobs.push(Job {
                                batch: pb.batch,
                                out: pb.out,
                                tx,
                                enqueued_at: Instant::now(),
                            });
                        } else {
                            // On pass 1 every trunk-bearing req must hit cache!
                            assert!(pb.hits.iter().any(Option::is_some));
                            recycle_bundle(pb.batch, pb.out);
                        }
                    }
                }

                // Merge jobs and compare merged Batch + prepare_t2_indices + materialize_t2_h + direct gather order!
                let mut sizes = Vec::new();
                let mut txs = Vec::new();
                let mut recycled = Vec::new();
                let mut opt_all = Batch::default();
                merge_jobs(&mut opt_jobs, &mut sizes, &mut txs, &mut recycled, &mut opt_all);
                assert_eq!(sizes, all_opt_keys);
                assert_eq!(opt_all.n1, ref_all.n1);
                assert_eq!(opt_all.n2(), ref_all.kids.len());
                assert_eq!(opt_all.ridx, ref_all.ridx);
                assert_eq!(opt_all.nidx, ref_all.nidx);
                assert_eq!(
                    opt_all.nscal.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    ref_all.nscal.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );

                // Synthesize tier-1 output trunks for TrunkSrc::Row entries.
                let t1_h: Vec<Trunk> = (0..opt_all.n1)
                    .map(|i| {
                        (0..hw)
                            .map(|k| f16::from_f32(((i * 19 + k) % 197) as f32 * 0.01))
                            .collect::<Vec<_>>()
                            .into()
                    })
                    .collect();

                let (ref_kid, ref_h, ref_hidx) = ref_t2_inputs(&ref_all, &t1_h, c, gather);
                let mut scratch = RunScratch::default();
                scratch.out_h = t1_h.clone();
                let (nh, t) = prepare_t2_indices(&opt_all, gather, &mut scratch).unwrap();
                materialize_t2_h(&opt_all, c, gather, &mut scratch);

                assert_eq!(t, ref_kid.len());
                assert_eq!(scratch.kid, ref_kid);
                assert_eq!(scratch.hidx, ref_hidx);
                assert_eq!(nh * hw, ref_h.len());
                assert_eq!(
                    scratch.h.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    ref_h.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );

                // Also verify direct-to-pinned gather iterator yields exact same f16 bits.
                if gather {
                    let mut direct_h = Vec::with_capacity(nh * hw);
                    for &pos in &scratch.uniq_pos {
                        let img: &[f16] = match &opt_all.trunk[pos as usize] {
                            TrunkSrc::Given(x) => x,
                            TrunkSrc::Row(i) => &scratch.out_h[*i],
                        };
                        direct_h.extend_from_slice(img);
                    }
                    assert_eq!(
                        direct_h.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        ref_h.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                }

                // Verify unpack with tau=0 (prior_temp=1.0 and 1.5) and tau=0.25, plus Batch recycling.
                let n2 = opt_all.n2();
                let nk = opt_all.kids_flat.len();
                let raw_logit: Vec<f32> = (0..nk).map(|i| (i as f32) * 0.1 - 1.0).collect();
                let raw_value: Vec<f32> = (0..nk).map(|i| (i as f32) * 0.01 + 0.1).collect();
                let raw_v2: Vec<f32> = (0..n2).map(|i| 0.5 + i as f32 * 0.001).collect();
                let raw_en: Vec<f32> = (0..n2).map(|i| -0.2 + i as f32 * 0.003).collect();
                let raw_v1: Vec<f32> = (0..opt_all.n1).map(|i| 0.3 + i as f32 * 0.01).collect();
                let comp: Vec<Option<usize>> = (0..n2)
                    .map(|i| if i % 4 == 0 && opt_all.n1 > 0 { Some(i % opt_all.n1) } else { None })
                    .collect();
                let live_idx: Vec<usize> = (0..opt_all.n1.min(4)).collect();
                let term = vec![0.0f32; live_idx.len()];
                for (tau, temp) in [(0.0f32, 1.0f32), (0.0, 1.5), (0.25, 1.0)] {
                    let o = Outs {
                        v1: raw_v1.clone(),
                        h: t1_h.clone(),
                        logit: raw_logit.clone(),
                        value: raw_value.clone(),
                        kid_lv: Vec::new(),
                        kids_len: opt_all.kids_len.clone(),
                        v2: raw_v2.clone(),
                        energy: raw_en.clone(),
                        shared: None,
                        recycle: recycled.pop().map(|(b, _)| b),
                    };
                    let (outs, vals) =
                        unpack(o, n2, opt_all.n1_trunks(), &comp, &term, &live_idx, &[], tau, temp);
                    assert_eq!(outs.len(), n2);
                    assert_eq!(vals.len(), live_idx.len());
                    let mut at = 0usize;
                    for i in 0..n2 {
                        let k = opt_all.kids_len[i] as usize;
                        assert_eq!(outs[i].values, raw_value[at..at + k]);
                        let want_lg: Vec<f32> = if tau > 0.0 {
                            raw_value[at..at + k].iter().map(|v| v / tau).collect()
                        } else if temp != 1.0 {
                            raw_logit[at..at + k].iter().map(|l| l / temp).collect()
                        } else {
                            raw_logit[at..at + k].to_vec()
                        };
                        assert_eq!(
                            outs[i].logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                            want_lg.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                        );
                        assert_eq!(outs[i].value.to_bits(), raw_v2[i].to_bits());
                        assert_eq!(outs[i].energy.to_bits(), raw_en[i].to_bits());
                        at += k;
                    }
                }
                for (b, o) in recycled {
                    recycle_bundle(b, o);
                }
            }
        }
    }

    #[test]
    fn reply_slot_fast_blocking_and_drop_semantics() {
        // 1) Fast path: send before recv, verify lock-free is_ready().
        let (tx, slot) = ReplySlot::new();
        assert!(!slot.is_ready());
        let mut o = Outs::default();
        o.v1.push(0.75);
        o.v2.push(-0.25);
        tx.send(Ok(o));
        assert!(slot.is_ready());
        let got = slot.recv().expect("fast path ok");
        assert_eq!(got.v1, [0.75]);
        assert_eq!(got.v2, [-0.25]);

        // 2) Blocking path: worker blocks in recv(), runner sends from another thread.
        let (tx, slot) = ReplySlot::new();
        let slot_w = slot.clone();
        let h = spawn(move || {
            let mut o = Outs::default();
            o.v2.extend_from_slice(&[1.25, -2.5]);
            sleep(Duration::from_millis(5));
            tx.send(Ok(o));
        });
        let got = slot_w.recv().expect("blocking path ok");
        assert!(slot.is_ready());
        assert_eq!(got.v2, [1.25, -2.5]);
        h.join().unwrap();

        // 3) Error delivery.
        let (tx, slot) = ReplySlot::new();
        tx.send(Err(anyhow!("synthetic failure")));
        assert!(slot.is_ready());
        let err = slot.recv().err().expect("expected error");
        assert!(err.to_string().contains("synthetic failure"));

        // 4) Drop of ReplySender without send wakes blocked recv() with runner-gone error.
        let (tx, slot) = ReplySlot::new();
        let h = spawn(move || {
            sleep(Duration::from_millis(5));
            drop(tx);
        });
        let err = slot.recv().err().expect("expected closed error");
        assert!(slot.is_ready());
        assert!(err.to_string().contains("lattice runner gone"));
        h.join().unwrap();
    }

    #[test]
    fn batch_bundle_recycling_clears_trunks_and_reuses_capacity() {
        // Drain TLS pool on this thread so the test starts deterministic.
        BATCH_POOL.with(|p| p.borrow_mut().clear());

        let tr: Trunk = vec![f16::from_f32(0.5); 64].into();
        assert_eq!(Arc::strong_count(&tr), 1);

        let BatchBundle { mut batch, out } = take_bundle();
        batch.n1 = 1;
        batch.ridx.extend(repeat_n(1i32, MAX_ACTIVE));
        batch.rscal.extend(repeat_n(0.0f32, N_SCALARS));
        batch.nidx.extend(repeat_n(4i32, MAX_ACTIVE));
        batch.nscal.extend(repeat_n(0.0f32, N_SCALARS));
        batch.kids_flat.extend_from_slice(&[10, 11, 12]);
        batch.kids_len.push(3);
        batch.trunk.push(TrunkSrc::Given(tr.clone()));
        assert_eq!(Arc::strong_count(&tr), 2);

        let (tx, slot) = ReplySlot::new();
        let mut jobs = vec![Job {
            batch,
            out,
            tx,
            enqueued_at: Instant::now(),
        }];
        let mut sizes = Vec::new();
        let mut txs = Vec::new();
        let mut recycled = Vec::new();
        let mut all = Batch::default();
        merge_jobs(&mut jobs, &mut sizes, &mut txs, &mut recycled, &mut all);
        all.trunk.clear();
        assert_eq!(Arc::strong_count(&tr), 1);

        let mut scratch = RunScratch::default();
        scratch.out_v1 = vec![0.42];
        scratch.out_h = vec![tr.clone()];
        scratch.out_logit = vec![0.1, 0.2, 0.3];
        scratch.out_value = vec![0.4, 0.5, 0.6];
        scratch.out_v2 = vec![-0.1];
        scratch.out_energy = vec![0.9];
        assert_eq!(Arc::strong_count(&tr), 2);

        split_outputs(&all, &mut scratch, &sizes, &mut txs, &mut recycled);
        assert!(scratch.out_h.is_empty());
        assert_eq!(Arc::strong_count(&tr), 2); // held only in ReplySlot's Outs

        let o = slot.recv().expect("split ok");
        let (outs, vals) = unpack(o, 1, 1, &[None], &[0.0], &[], &[], 0.0, 1.0);
        assert_eq!(outs.len(), 1);
        assert_eq!(vals.len(), 1);
        assert_eq!(outs[0].logits, [0.1, 0.2, 0.3]);
        assert_eq!(outs[0].values, [0.4, 0.5, 0.6]);
        assert_eq!(outs[0].value, -0.1);
        assert_eq!(outs[0].energy, 0.9);
        // `unpack` recycled `(batch, out)` and cleared `out.h` -> zero Trunk Arc leaks!
        assert_eq!(Arc::strong_count(&tr), 1);

        // Next take_bundle() reuses the pooled Batch capacities without re-allocating,
        // and the runner's `out_pool` reclaimed the `SharedBatchOut` once `unpack` dropped `o`.
        let reused = take_bundle();
        assert!(reused.batch.ridx.capacity() >= 3);
        assert!(reused.out.shared.is_none());
        assert!(reused.out.h.is_empty());
        assert!(reused.out.recycle.is_none());
        {
            let pool = scratch.out_pool.lock().unwrap();
            assert_eq!(pool.len(), 1);
            assert!(pool[0].logit.capacity() >= 3);
            assert!(pool[0].value.capacity() >= 3);
        }

        // Oversized Outs are NOT retained in TLS, and trunks inside are still cleared.
        let mut big_out = Outs::default();
        big_out.logit.reserve(70_000);
        big_out.h.push(tr.clone());
        assert_eq!(Arc::strong_count(&tr), 2);
        recycle_bundle(reused.batch, big_out);
        assert_eq!(Arc::strong_count(&tr), 1);
        BATCH_POOL.with(|p| assert!(p.borrow().is_empty()));
    }

    #[test]
    fn pipe_target_and_concurrent_queue_stress() {
        let q = Queue::default();
        q.sessions.store(3, Relaxed);
        // Simulate steady-state wave of 111 rows -> per = 111 / 3 = 37.
        q.wave16.store(111 * 16, Relaxed);

        // Default (min_rows=0, busy_min=0): exact legacy adaptive formula (37).
        assert_eq!(pipe_target_with(&q, 0, 0, 0, 0), 37);
        assert_eq!(pipe_target_with(&q, 1, 0, 0, 0), 37);
        assert_eq!(pipe_target_with(&q, 2, 0, 0, 0), 37);

        // With min_rows=64 and busy_min=128: busy=0 unaffected, busy=1 -> 64, busy>=2 -> 128.
        assert_eq!(pipe_target_with(&q, 0, 0, 64, 128), 37);
        assert_eq!(pipe_target_with(&q, 1, 0, 64, 128), 64);
        assert_eq!(pipe_target_with(&q, 2, 0, 64, 128), 128);
        assert_eq!(pipe_target_with(&q, 3, 0, 64, 128), 128);

        // Fixed target still respects busy_min floor when busy >= 2.
        assert_eq!(pipe_target_with(&q, 1, 96, 64, 128), 96);
        assert_eq!(pipe_target_with(&q, 2, 96, 64, 128), 128);

        // Verify finish_batch_on_queue lowers stale gather_target when wave/target drops.
        {
            let q2 = Queue::default();
            q2.sessions.store(3, Relaxed);
            q2.busy.store(2, Relaxed);
            q2.wave16.store(300 * 16, Relaxed);
            {
                let mut g = q2.q.lock().unwrap();
                g.gather_waiters = 1;
                g.gather_target = 1000;
            }
            // enq0 == enq_rows -> wave=0 -> nw = 15/16 * 300*16 = 281*16 -> per = 93 < 1000.
            finish_batch_on_queue(&q2, 0);
            let g = q2.q.lock().unwrap();
            assert!(g.gather_target < 1000, "gather_target should tighten on finish");
        }

        // Multi-threaded stress test exercising enqueue_on, pop_batch_from_queue,
        // merge_jobs, split_outputs, finish_batch_on_queue, ReplySlot::is_ready/recv,
        // and clean teardown with 3 runners + 8 workers.
        let q = Arc::new(Queue::default());
        q.sessions.store(3, Relaxed);
        let empty_batches = Arc::new(AtomicUsize::new(0));
        let total_batches = Arc::new(AtomicUsize::new(0));

        let mut runners = Vec::new();
        for _ in 0..3 {
            let qc = q.clone();
            let eb = empty_batches.clone();
            let tb = total_batches.clone();
            runners.push(spawn(move || {
                let mut jobs = Vec::new();
                let mut sizes = Vec::new();
                let mut txs = Vec::new();
                let mut recycled = Vec::new();
                let mut all = Batch::default();
                let mut scratch = RunScratch::default();
                while pop_batch_from_queue(&qc, &mut jobs) {
                    let enq0 = qc.enq_rows.load(Relaxed);
                    if jobs.is_empty() {
                        eb.fetch_add(1, Relaxed);
                    }
                    tb.fetch_add(1, Relaxed);
                    merge_jobs(&mut jobs, &mut sizes, &mut txs, &mut recycled, &mut all);
                    let n1 = all.n1;
                    let n2 = all.n2();
                    let nk = all.kids_flat.len();
                    scratch.out_v1.resize(n1, 0.0);
                    scratch.out_h.clear();
                    for i in 0..n1 {
                        scratch.out_v1[i] = all.rscal[i * N_SCALARS];
                        let tr: Trunk = vec![f16::from_f32(all.rscal[i * N_SCALARS]); 4].into();
                        scratch.out_h.push(tr);
                    }
                    scratch.out_logit.resize(nk, 0.0);
                    scratch.out_value.resize(nk, 0.0);
                    for i in 0..nk {
                        scratch.out_logit[i] = all.kids_flat[i] as f32 * 0.5;
                        scratch.out_value[i] = all.kids_flat[i] as f32 * 0.25;
                    }
                    scratch.out_v2.resize(n2, 0.0);
                    scratch.out_energy.resize(n2, 0.0);
                    for i in 0..n2 {
                        scratch.out_v2[i] = all.nscal[i * N_SCALARS];
                        scratch.out_energy[i] = -all.nscal[i * N_SCALARS];
                    }
                    all.trunk.clear();
                    split_outputs(&all, &mut scratch, &sizes, &mut txs, &mut recycled);
                    finish_batch_on_queue(&qc, enq0);
                }
            }));
        }

        let n_workers = 8usize;
        let iters_per_worker = 250usize;
        let mut workers = Vec::new();
        for wid in 0..n_workers {
            let qc = q.clone();
            workers.push(spawn(move || {
                // Keep 2 in-flight slots per worker (matching pipeline=2).
                let mut inflight: Vec<(Arc<ReplySlot>, f32, usize)> = Vec::new();
                for it in 0..iters_per_worker {
                    let tag = (wid * 10_000 + it) as f32;
                    let n_rows = 1 + (it % 4);
                    let BatchBundle { mut batch, out } = take_bundle();
                    batch.clear();
                    batch.n1 = 1;
                    batch.ridx.extend(repeat_n(0i32, MAX_ACTIVE));
                    let mut rsc = [0f32; N_SCALARS];
                    rsc[0] = tag;
                    batch.rscal.extend_from_slice(&rsc);
                    for r in 0..n_rows {
                        batch.nidx.extend(repeat_n(0i32, MAX_ACTIVE));
                        let mut nsc = [0f32; N_SCALARS];
                        nsc[0] = tag + r as f32;
                        batch.nscal.extend_from_slice(&nsc);
                        batch.kids_flat.extend_from_slice(&[(r as i32) + 1, (r as i32) + 2]);
                        batch.kids_len.push(2);
                    }
                    let slot = enqueue_on(&qc, batch, out);
                    inflight.push((slot, tag, n_rows));
                    if inflight.len() == 2 {
                        // Poll readiness lock-free before draining oldest slot.
                        let _ = inflight[0].0.is_ready();
                        let (sl, tg, nr) = inflight.remove(0);
                        let o = sl.recv().expect("worker recv");
                        let comp = vec![None; nr];
                        let (outs, vals) = unpack(o, nr, 1, &comp, &[0.0], &[0], &[], 0.0, 1.0);
                        assert_eq!(vals[0].v.to_bits(), tg.to_bits());
                        assert_eq!(outs.len(), nr);
                        for (r, eo) in outs.iter().enumerate() {
                            let want = tg + r as f32;
                            assert_eq!(eo.value.to_bits(), want.to_bits());
                            assert_eq!(eo.energy.to_bits(), (-want).to_bits());
                            assert_eq!(eo.logits, [(r as f32 + 1.0) * 0.5, (r as f32 + 2.0) * 0.5]);
                            assert_eq!(eo.values, [(r as f32 + 1.0) * 0.25, (r as f32 + 2.0) * 0.25]);
                        }
                    }
                }
                for (sl, tg, nr) in inflight {
                    let o = sl.recv().expect("worker drain recv");
                    let comp = vec![None; nr];
                    let (outs, vals) = unpack(o, nr, 1, &comp, &[0.0], &[0], &[], 0.0, 1.0);
                    assert_eq!(vals[0].v.to_bits(), tg.to_bits());
                    assert_eq!(outs.len(), nr);
                }
            }));
        }

        for w in workers {
            w.join().unwrap();
        }
        {
            let _g = q.q.lock().unwrap_or_else(|p| p.into_inner());
            q.closed.store(true, Release);
        }
        q.cv.notify_all();
        for r in runners {
            r.join().unwrap();
        }
        assert_eq!(empty_batches.load(Relaxed), 0);
        assert!(total_batches.load(Relaxed) > 0);
    }

    #[test]
    fn hs_cache_slot_assignment_eviction_and_coalescing() {
        let hw = 8usize;
        let mk_trunk = |tag: usize| -> Trunk {
            (0..hw)
                .map(|k| f16::from_f32((tag * 100 + k) as f32 * 0.01))
                .collect::<Vec<_>>()
                .into()
        };
        let trunks: Vec<Trunk> = (0..10).map(mk_trunk).collect();
        let row_trunks: Vec<Trunk> = (10..13).map(mk_trunk).collect();
        let cap = 6usize;
        let mut hc = HsCache::new(cap);
        let mut gpu_hs = vec![f16::ZERO; cap * hw];
        let mut hidx = Vec::new();
        let mut hb = HsBatch::default();

        let apply_uploads = |hb: &HsBatch, srcs: &[TrunkSrc], gpu_hs: &mut [f16]| {
            // Verify uploads are strictly sorted by GPU slot.
            for w in hb.uploads.windows(2) {
                assert!(w[0].0 < w[1].0);
            }
            for &(slot, pos) in &hb.uploads {
                let img: &[f16] = match &srcs[pos as usize] {
                    TrunkSrc::Given(x) => x,
                    TrunkSrc::Row(i) => &row_trunks[*i],
                };
                let s = slot as usize;
                gpu_hs[s * hw..(s + 1) * hw].copy_from_slice(img);
            }
        };
        let verify_gpu = |srcs: &[TrunkSrc], hidx: &[i32], gpu_hs: &[f16]| {
            assert_eq!(srcs.len(), hidx.len());
            for (src, &slot) in srcs.iter().zip(hidx) {
                let s = slot as usize;
                assert!(s < cap);
                let want: &[f16] = match src {
                    TrunkSrc::Given(x) => x,
                    TrunkSrc::Row(i) => &row_trunks[*i],
                };
                assert_eq!(
                    gpu_hs[s * hw..(s + 1) * hw]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>(),
                    want.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
            }
        };

        // 1) Cold batch with duplicate Given and Row trunks -> 3 unique uploads, deduped slots.
        let b1 = vec![
            TrunkSrc::Given(trunks[0].clone()),
            TrunkSrc::Row(0),
            TrunkSrc::Given(trunks[0].clone()),
            TrunkSrc::Given(trunks[1].clone()),
            TrunkSrc::Row(0),
        ];
        let (hits, ups) = hc.acquire(&b1, None, &row_trunks, 0, b1.len(), &mut hidx, &mut hb);
        assert_eq!((hits, ups), (0, 3));
        assert_eq!(hidx[0], hidx[2]);
        assert_eq!(hidx[1], hidx[4]);
        // Not yet published before release -> sibling runner cannot see un-synced slots!
        assert!(hc.map.is_empty());
        apply_uploads(&hb, &b1, &mut gpu_hs);
        verify_gpu(&b1, &hidx, &gpu_hs);
        hc.release(&mut hb, true);
        assert_eq!(hc.map.len(), 3);
        assert!(hc.in_use.iter().all(|&c| c == 0));
        // ABA guard: resident trunks stay alive via Arc clone in cache.
        assert!(Arc::strong_count(&trunks[0]) >= 2);

        // 2) Next batch using the same trunks (including Row(0) now passed as Given!) -> 100% hits, 0 uploads!
        let b2 = vec![
            TrunkSrc::Given(row_trunks[0].clone()),
            TrunkSrc::Given(trunks[1].clone()),
            TrunkSrc::Given(trunks[0].clone()),
        ];
        let (hits, ups) = hc.acquire(&b2, None, &row_trunks, 0, b2.len(), &mut hidx, &mut hb);
        assert_eq!((hits, ups), (3, 0));
        assert!(hb.uploads.is_empty());
        verify_gpu(&b2, &hidx, &gpu_hs);
        hc.release(&mut hb, true);

        // 3) Concurrent overlapping replays from 2 runners:
        //    - Runner A pins trunks[0] (hit) + trunks[2] (new miss)
        //    - Runner B concurrently requests trunks[2] (also miss since A hasn't synced yet!)
        //      + trunks[3], trunks[4], trunks[5] (fills cap=6)
        //    - Neither runner may evict any slot pinned by the other!
        let ba = vec![
            TrunkSrc::Given(trunks[0].clone()),
            TrunkSrc::Given(trunks[2].clone()),
        ];
        let bb = vec![
            TrunkSrc::Given(trunks[2].clone()),
            TrunkSrc::Given(trunks[3].clone()),
            TrunkSrc::Given(trunks[4].clone()),
            TrunkSrc::Given(trunks[5].clone()),
        ];
        let mut hidx_a = Vec::new();
        let mut hidx_b = Vec::new();
        let mut hb_a = HsBatch::default();
        let mut hb_b = HsBatch::default();
        let (ha, ua) = hc.acquire(&ba, None, &row_trunks, 0, ba.len(), &mut hidx_a, &mut hb_a);
        let (hb_hits, ub) = hc.acquire(&bb, None, &row_trunks, 0, bb.len(), &mut hidx_b, &mut hb_b);
        assert_eq!((ha, ua), (1, 1));
        assert_eq!((hb_hits, ub), (0, 4));
        // Runner A's slots and Runner B's slots are completely disjoint!
        assert_ne!(hidx_a[1], hidx_b[0]);
        apply_uploads(&hb_a, &ba, &mut gpu_hs);
        apply_uploads(&hb_b, &bb, &mut gpu_hs);
        verify_gpu(&ba, &hidx_a, &gpu_hs);
        verify_gpu(&bb, &hidx_b, &gpu_hs);
        // A publishes trunks[2] first; B sees duplicate and drops its extra slot cleanly.
        hc.release(&mut hb_a, true);
        hc.release(&mut hb_b, true);
        assert!(hc.in_use.iter().all(|&c| c == 0));
        assert_eq!(
            hc.map.get(&HsKey {
                ptr_or_row: trunks[2].as_ptr() as usize,
                roster_hash64: 0,
                avail: [0, 0],
                necros: [NECRO_BASIC; 2],
            }),
            Some(&(hidx_a[1] as u32))
        );
        assert!(hc.slots[hidx_b[0] as usize].is_none());

        // 4) Failed replay rolls back without publishing or leaking in_use.
        let bf = vec![TrunkSrc::Given(trunks[6].clone())];
        let (_, uf) = hc.acquire(&bf, None, &row_trunks, 0, bf.len(), &mut hidx, &mut hb);
        assert_eq!(uf, 1);
        hc.release(&mut hb, false);
        assert!(!hc.map.contains_key(&HsKey {
            ptr_or_row: trunks[6].as_ptr() as usize,
            roster_hash64: 0,
            avail: [0, 0],
            necros: [NECRO_BASIC; 2],
        }));
        assert!(hc.in_use.iter().all(|&c| c == 0));

        // 5) Sustained churn across 10 trunks with cap=6 -> every row always matches GPU contents.
        for step in 0..32usize {
            let batch: Vec<TrunkSrc> = (0..4)
                .map(|j| {
                    let id = (step + j * 3) % 10;
                    if id < 8 {
                        TrunkSrc::Given(trunks[id].clone())
                    } else {
                        TrunkSrc::Row(id - 8)
                    }
                })
                .collect();
            let _ = hc.acquire(&batch, None, &row_trunks, 0, batch.len(), &mut hidx, &mut hb);
            apply_uploads(&hb, &batch, &mut gpu_hs);
            verify_gpu(&batch, &hidx, &gpu_hs);
            hc.release(&mut hb, true);
        }

        // 6) clear() drops all held Trunk Arcs cleanly.
        drop((b1, b2, ba, bb, bf));
        hc.clear();
        for t in &trunks {
            assert_eq!(Arc::strong_count(t), 1);
        }
        for t in &row_trunks {
            assert_eq!(Arc::strong_count(t), 1);
        }
    }

    #[test]
    fn tier1_and_tier2_chunking_bit_exact_parity() {
        // 1) Default LATTICE_CG2 has 96-row bucket and caps at 512 (no unused 1024),
        // and default LATTICE_CG_KIDS scales for board10 (64 vs 48 on 7x7).
        if env::var_os("LATTICE_CG2").is_none() {
            assert_eq!(cg_buckets("LATTICE_CG2"), vec![16, 32, 64, 96, 128, 256, 512]);
        }
        if env::var_os("LATTICE_CG_KIDS").is_none() {
            assert_eq!(cg_kids_per_row(false), DEFAULT_CG_KIDS);
            assert_eq!(cg_kids_per_row(true), DEFAULT_CG_KIDS_ARB);
        }

        // 2) Tier-1 chunk planner: exact coverage and smallest tail bucket.
        let b1 = [16, 32, 64, 128, 256];
        assert!(plan_tier1_chunks(0, &b1).is_empty());
        assert!(plan_tier1_chunks(10, &[]).is_empty());
        assert_eq!(plan_tier1_chunks(1, &b1), vec![(0, 0, 1)]);
        assert_eq!(plan_tier1_chunks(256, &b1), vec![(4, 0, 256)]);
        // 300 rows -> 256 (bucket 4) + 44 in 64 (bucket 2), NOT two 256-row replays.
        assert_eq!(plan_tier1_chunks(300, &b1), vec![(4, 0, 256), (2, 256, 44)]);
        assert_eq!(
            plan_tier1_chunks(520, &b1),
            vec![(4, 0, 256), (4, 256, 256), (0, 512, 8)]
        );
        for n1 in [1, 15, 16, 17, 63, 64, 65, 255, 256, 257, 511, 512, 513, 1000, MAX_ROWS] {
            let plan = plan_tier1_chunks(n1, &b1);
            let mut next = 0usize;
            for (idx, off, len) in plan {
                assert_eq!(off, next);
                assert!(len > 0 && len <= b1[idx]);
                next += len;
            }
            assert_eq!(next, n1);
        }

        // 3) Tier-2 chunk planner + local range indexing vs single-shot reference.
        let c = 4usize;
        let hw = c * CELLS;
        let given_trunks: Vec<Trunk> = (0..12)
            .map(|i| {
                (0..hw)
                    .map(|k| f16::from_f32(((i * 17 + k) % 101) as f32 * 0.01))
                    .collect::<Vec<_>>()
                    .into()
            })
            .collect();
        let row_trunks: Vec<Trunk> = (0..6)
            .map(|i| {
                (0..hw)
                    .map(|k| f16::from_f32(((i * 23 + k + 7) % 101) as f32 * 0.01 - 0.5))
                    .collect::<Vec<_>>()
                    .into()
            })
            .collect();

        let n2 = 75usize;
        let mut b = Batch {
            n1: row_trunks.len(),
            slots: NET_SLOTS,
            ..Default::default()
        };
        for r in 0..n2 {
            let tr = if r % 5 == 0 {
                TrunkSrc::Row(r % row_trunks.len())
            } else {
                TrunkSrc::Given(given_trunks[r % given_trunks.len()].clone())
            };
            b.trunk.push(tr);
            b.nidx.extend((0..MAX_ACTIVE).map(|j| ((r * 7 + j) % SPARSE_DIM) as i32));
            b.nscal.extend((0..N_SCALARS).map(|j| (r as f32) * 0.01 + (j as f32) * 0.001));
            // Mix 0-kid decl rows and multi-kid rows up to 19 kids.
            let nk = if r % 6 == 0 { 0 } else { 1 + (r * 5) % 19 };
            for k in 0..nk {
                b.kids_flat.push(((r * 13 + k) % (CELLS * NET_SLOTS)) as i32);
            }
            b.kids_len.push(nk as u32);
        }

        // Deterministic row-independent synthetic Tier-2 model.
        let per_row = (CELLS * NET_SLOTS) as i32;
        let eval_t2 = |rows: usize,
                       real_kids: usize,
                       hs: &[f16],
                       hidx: &[i32],
                       nidx: &[i32],
                       nscal: &[f32],
                       kid: &[i32]|
         -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let mut v2 = Vec::with_capacity(rows);
            let mut en = Vec::with_capacity(rows);
            for r in 0..rows {
                let hu = hidx[r] as usize;
                let h0 = hs[hu * hw].to_f32() + hs[hu * hw + hw - 1].to_f32();
                let n0 = nidx[r * MAX_ACTIVE] as f32 * 0.001;
                let s0 = nscal[r * N_SCALARS];
                v2.push(h0 + n0 + s0);
                en.push(h0 * 0.5 - s0);
            }
            let mut logit = Vec::with_capacity(real_kids);
            let mut value = Vec::with_capacity(real_kids);
            for &ki in &kid[..real_kids] {
                let lr = (ki / per_row) as usize;
                let slot = (ki % per_row) as f32 * 0.0001;
                logit.push(v2[lr] + slot);
                value.push(en[lr] - slot);
            }
            (logit, value, v2, en)
        };

        // Single-shot reference.
        let mut sc_ref = RunScratch::default();
        sc_ref.out_h = row_trunks.clone();
        let (_, _) = prepare_t2_indices(&b, true, &mut sc_ref).unwrap();
        materialize_t2_h(&b, c, true, &mut sc_ref);
        let (want_lg, want_val, want_v2, want_en) = eval_t2(
            n2,
            b.kids_flat.len(),
            &sc_ref.h,
            &sc_ref.hidx,
            &b.nidx,
            &b.nscal,
            &sc_ref.kid,
        );

        // Chunked across tight row, kid, and trunk limits -> must be 100% bit-exact.
        for &(max_rows, max_kids, max_trunks) in &[(16, 512, 16), (64, 40, 64), (32, 200, 5)] {
            let chunks = plan_t2_chunks(&b, max_rows, max_kids, max_trunks).expect("chunkable");
            assert!(chunks.len() > 1, "expected multi-chunk split");
            let mut sc = RunScratch::default();
            sc.out_h = row_trunks.clone();
            let mut got_lg = vec![0.0f32; b.kids_flat.len()];
            let mut got_val = vec![0.0f32; b.kids_flat.len()];
            let mut got_v2 = vec![0.0f32; n2];
            let mut got_en = vec![0.0f32; n2];
            for (r0, r1, k0, k1) in chunks {
                let (c_nh, c_t, c_k1) = prepare_t2_range_indices(&b, r0, r1, k0, true, &mut sc);
                assert_eq!(c_k1, k1);
                assert!(r1 - r0 <= max_rows);
                assert!(c_t <= max_kids);
                assert!(c_nh <= max_trunks);
                materialize_t2_h(&b, c, true, &mut sc);
                let (cl, cv, cv2, cen) = eval_t2(
                    r1 - r0,
                    k1 - k0,
                    &sc.h,
                    &sc.hidx,
                    &b.nidx[r0 * MAX_ACTIVE..r1 * MAX_ACTIVE],
                    &b.nscal[r0 * N_SCALARS..r1 * N_SCALARS],
                    &sc.kid,
                );
                got_lg[k0..k1].copy_from_slice(&cl);
                got_val[k0..k1].copy_from_slice(&cv);
                got_v2[r0..r1].copy_from_slice(&cv2);
                got_en[r0..r1].copy_from_slice(&cen);
            }
            assert_eq!(
                got_lg.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want_lg.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                got_val.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want_val.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                got_v2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want_v2.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                got_en.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want_en.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }

        // Single row exceeding max_kids returns None (signals graceful plain fallback).
        assert!(plan_t2_chunks(&b, 16, 4, 16).is_none());
    }

    #[test]
    fn single_session_micro_gather_and_early_busy_release() {
        let q = Arc::new(Queue::default());
        q.sessions.store(1, Relaxed);
        let batches = Arc::new(AtomicUsize::new(0));
        let max_batch_jobs = Arc::new(AtomicUsize::new(0));

        let qc = q.clone();
        let bc = batches.clone();
        let mb = max_batch_jobs.clone();
        let single_us = 2_000u64;
        let runner_h = spawn(move || {
            let mut jobs = Vec::new();
            let mut sizes = Vec::new();
            let mut txs = Vec::new();
            let mut recycled = Vec::new();
            let mut all = Batch::default();
            let mut scratch = RunScratch::default();
            while pop_batch_from_queue_with(&qc, &mut jobs, single_us) {
                let enq0 = qc.enq_rows.load(Relaxed);
                bc.fetch_add(1, Relaxed);
                mb.fetch_max(jobs.len(), Relaxed);
                merge_jobs(&mut jobs, &mut sizes, &mut txs, &mut recycled, &mut all);
                let n2 = all.n2();
                let nk = all.kids_flat.len();
                scratch.out_v1.clear();
                scratch.out_h.clear();
                scratch.out_logit.resize(nk, 0.5);
                scratch.out_value.resize(nk, 0.25);
                scratch.out_v2.resize(n2, 0.0);
                scratch.out_energy.resize(n2, 0.0);
                for i in 0..n2 {
                    scratch.out_v2[i] = all.nscal[i * N_SCALARS];
                    scratch.out_energy[i] = -all.nscal[i * N_SCALARS];
                }
                all.trunk.clear();
                // Release q.busy BEFORE split_outputs (matching production runner).
                finish_batch_on_queue(&qc, enq0);
                split_outputs(&all, &mut scratch, &sizes, &mut txs, &mut recycled);
            }
        });

        // 4 concurrent workers each submitting 4 rows (16 total == min adaptive target 16)
        // synchronized at a barrier so single-session micro-gather batches them together.
        let bar = Arc::new(Barrier::new(4));
        let mut ws = Vec::new();
        for wid in 0..4usize {
            let qc = q.clone();
            let bc = bar.clone();
            ws.push(spawn(move || {
                for it in 0..10usize {
                    bc.wait();
                    let BatchBundle { mut batch, out } = take_bundle();
                    batch.clear();
                    for r in 0..4 {
                        batch.nidx.extend(repeat_n(0i32, MAX_ACTIVE));
                        let mut nsc = [0f32; N_SCALARS];
                        nsc[0] = (wid * 100 + it * 10 + r) as f32;
                        batch.nscal.extend_from_slice(&nsc);
                        batch.kids_flat.push(1);
                        batch.kids_len.push(1);
                    }
                    let sl = enqueue_on_with(&qc, batch, out, single_us);
                    let o = sl.recv().expect("recv ok");
                    let v2 = o.v2_slice();
                    assert_eq!(v2.len(), 4);
                    for r in 0..4 {
                        assert_eq!(v2[r].to_bits(), ((wid * 100 + it * 10 + r) as f32).to_bits());
                    }
                }
            }));
        }
        for w in ws {
            w.join().unwrap();
        }

        // Also verify a lone 1-row submit completes cleanly via single_us timeout (no hang).
        let BatchBundle { mut batch, out } = take_bundle();
        batch.clear();
        batch.nidx.extend(repeat_n(0i32, MAX_ACTIVE));
        let mut nsc = [0f32; N_SCALARS];
        nsc[0] = 999.0;
        batch.nscal.extend_from_slice(&nsc);
        batch.kids_flat.push(1);
        batch.kids_len.push(1);
        let sl = enqueue_on_with(&q, batch, out, single_us);
        let o = sl.recv().expect("lone submit ok");
        assert_eq!(o.v2_slice(), [999.0]);

        {
            let _g = q.q.lock().unwrap();
            q.closed.store(true, Release);
        }
        q.cv.notify_all();
        runner_h.join().unwrap();
        assert!(
            max_batch_jobs.load(Relaxed) >= 2,
            "single-session micro-gather should batch concurrent submits"
        );
        assert!(batches.load(Relaxed) < 41);
    }

    #[test]
    fn lazy_plain_sessions_state_and_error_handling() {
        let cfg = PlainSessionCfg {
            dir: PathBuf::from("/nonexistent_lattice_ort_test_dir"),
            ep: "cpu".to_string(),
            fp16: false,
            t1_quant: T1Quant::Fp16,
            c: 96,
            gather: true,
            sparse_planes: SPARSE_PLANES,
            n_scalars: N_SCALARS,
            lv_slots: NET_SLOTS_V46,
            arb_roster: false,
            arb_folded: false,
            arb_compact: false,
            has_t2_energy: false,
            per_side_necro: false,
            d_unit: D_UNIT_LEGACY,
            build_mu: Arc::new(Mutex::new(())),
        };
        let mut plain = PlainSessions::lazy(cfg);
        assert!(plain.s1.is_none());
        assert!(plain.s2.is_none());
        assert!(plain.s2e.is_none());
        // Lazily invoking s1/s2 on a missing path returns Err cleanly without panicking.
        assert!(plain.s1().is_err());
        assert!(plain.s2().is_err());
        assert!(plain.s2e().is_err());
        assert!(plain.s1.is_none());
        assert!(plain.s2.is_none());
        assert!(plain.s2e.is_none());
    }

    #[test]
    fn value_only_tier1_partition_merge_split_and_unpack_parity() {
        // 1) Chunked D2H trunk slice helper (`tier1_chunk_h_take`) across pure
        // value-only, partial prefix, and multi-chunk straddling cases.
        assert_eq!(tier1_chunk_h_take(0, 0, 256), 0);
        assert_eq!(tier1_chunk_h_take(0, 256, 64), 0);
        assert_eq!(tier1_chunk_h_take(20, 0, 256), 20);
        assert_eq!(tier1_chunk_h_take(20, 256, 44), 0);
        assert_eq!(tier1_chunk_h_take(280, 0, 256), 256);
        assert_eq!(tier1_chunk_h_take(280, 256, 144), 24);
        assert_eq!(tier1_chunk_h_take(280, 400, 64), 0);

        // 2) Multi-job prepare_batch -> merge_jobs -> synthetic tier1/tier2 ->
        // split_outputs -> unpack with mixed trunk-needed states, value-only
        // states, and trunk-less ExpandReqs.
        let c = 4usize;
        let hw = c * CELLS;
        let (roots, groups, trunks) = build_realistic_workload(6, 3, c);

        struct JobMeta {
            slot: Arc<ReplySlot>,
            n_reqs: usize,
            n1_tr: usize,
            computed: Vec<Option<usize>>,
            terminal: Vec<f32>,
            live_trunk: Vec<usize>,
            live_val_only: Vec<usize>,
            want_trunks: Vec<bool>,
            want_v1: Vec<f32>,
        }

        // Deterministic row-independent synthetic tier-1 value from (ridx, rscal).
        let synth_v1 = |ridx: &[i32], rscal: &[f32]| -> f32 {
            let mut acc = 0.0f32;
            for (k, &x) in ridx.iter().enumerate() {
                if x != SPARSE_DIM as i32 {
                    acc += (x as f32) * 1e-4 + (k as f32) * 1e-5;
                }
            }
            for (k, &s) in rscal.iter().enumerate() {
                acc += s * (0.01 * (k + 1) as f32);
            }
            acc
        };

        // Build 3 jobs:
        // - Job 0: mixed states [true, false, false] + 1 trunk-less ExpandReq + 1 given-trunk ExpandReq
        // - Job 1: pure value-only states [false, false] + 0 ExpandReqs (zero trunks!)
        // - Job 2: mixed states [false, true] + 2 trunk-less ExpandReqs sharing 1 root
        let mut jobs = Vec::new();
        let mut metas = Vec::new();
        let configs: [(Vec<usize>, Vec<bool>, Vec<(usize, usize, bool)>); 3] = [
            (vec![0, 1, 2], vec![true, false, false], vec![(0, 0, false), (1, 0, true)]),
            (vec![3, 4], vec![false, false], vec![]),
            (vec![5, 2], vec![false, true], vec![(4, 0, false), (4, 1, false)]),
        ];

        for (st_ids, st_tr, req_spec) in configs {
            let states: Vec<&StepState> = st_ids.iter().map(|&i| &roots[i]).collect();
            let reqs: Vec<ExpandReq> = req_spec
                .iter()
                .map(|&(ri, ni, has_tr)| ExpandReq {
                    root: &roots[ri],
                    node: &groups[ri][ni].0,
                    slots: &groups[ri][ni].1,
                    trunk: if has_tr { Some(trunks[ri].clone()) } else { None },
                })
                .collect();

            // Reference values from full-trunk prepare_batch on the same states.
            let pb_ref = prepare_batch(&reqs, &states, &[], true, true, 0.0, None);
            let want_v1: Vec<f32> = (0..states.len())
                .map(|i| {
                    synth_v1(
                        &pb_ref.batch.ridx[i * MAX_ACTIVE..(i + 1) * MAX_ACTIVE],
                        &pb_ref.batch.rscal[i * N_SCALARS..(i + 1) * N_SCALARS],
                    )
                })
                .collect();
            recycle_bundle(pb_ref.batch, pb_ref.out);

            let pb = prepare_batch(&reqs, &states, &st_tr, true, true, 0.0, None);
            let n1_tr = pb.batch.n1_trunks();
            assert_eq!(pb.batch.n1_val_only, pb.val_only_plan.len());
            let (tx, slot) = ReplySlot::new();
            let terminal: Vec<f32> = states.iter().map(|s| s.terminal_value()).collect();
            let live_val_only: Vec<usize> = pb.val_only_plan.iter().map(|&(i, _)| i).collect();
            metas.push(JobMeta {
                slot,
                n_reqs: pb.keys.len(),
                n1_tr,
                computed: pb.computed,
                terminal,
                live_trunk: pb.live_trunk,
                live_val_only,
                want_trunks: st_tr,
                want_v1,
            });
            jobs.push(Job {
                batch: pb.batch,
                out: pb.out,
                tx,
                enqueued_at: Instant::now(),
            });
        }

        let mut sizes = Vec::new();
        let mut txs = Vec::new();
        let mut recycled = Vec::new();
        let mut all = Batch::default();
        merge_jobs(&mut jobs, &mut sizes, &mut txs, &mut recycled, &mut all);

        // Verify partition: 4 trunk-needed rows (Job0: 1 state + 1 root; Job1: 0; Job2: 1 state + 1 root)
        // followed by 5 value-only rows (Job0: 2; Job1: 2; Job2: 1).
        assert_eq!(all.n1_trunks(), 4);
        assert_eq!(all.n1_val_only, 5);
        assert_eq!(all.n1, 9);
        for tr in &all.trunk {
            if let TrunkSrc::Row(r) = *tr {
                assert!(r < all.n1_trunks());
            }
        }

        // Synthesize tier-1 (allocating trunks ONLY for `[0..all.n1_trunks())`!) + tier-2.
        let mut scratch = RunScratch::default();
        scratch.out_v1.clear();
        scratch.out_h.clear();
        for i in 0..all.n1 {
            let v = synth_v1(
                &all.ridx[i * MAX_ACTIVE..(i + 1) * MAX_ACTIVE],
                &all.rscal[i * N_SCALARS..(i + 1) * N_SCALARS],
            );
            scratch.out_v1.push(v);
            if i < all.n1_trunks() {
                let tr: Trunk = vec![f16::from_f32(v); hw].into();
                scratch.out_h.push(tr);
            }
        }
        assert_eq!(scratch.out_h.len(), all.n1_trunks());
        let n2 = all.n2();
        let nk = all.kids_flat.len();
        scratch.out_logit = vec![0.1; nk];
        scratch.out_value = vec![0.2; nk];
        scratch.out_v2 = vec![0.3; n2];
        scratch.out_energy = vec![-0.4; n2];

        // Verify prepare_t2_indices works cleanly with rebased TrunkSrc::Row indices.
        let (nh, _) = prepare_t2_indices(&all, true, &mut scratch).unwrap();
        assert!(nh > 0);
        all.trunk.clear();

        split_outputs(&all, &mut scratch, &sizes, &mut txs, &mut recycled);
        assert!(scratch.out_h.is_empty());

        for m in metas {
            let o = m.slot.recv().expect("job reply ok");
            assert_eq!(o.h.len(), m.n1_tr);
            let (outs, vals) = unpack(
                o,
                m.n_reqs,
                m.n1_tr,
                &m.computed,
                &m.terminal,
                &m.live_trunk,
                &m.live_val_only,
                0.0,
                1.0,
            );
            assert_eq!(vals.len(), m.want_v1.len());
            for (i, (got, &want_v)) in vals.iter().zip(&m.want_v1).enumerate() {
                assert_eq!(got.v.to_bits(), want_v.to_bits());
                if m.want_trunks[i] {
                    let tr = got.trunk.as_ref().expect("trunk-needed state must get trunk");
                    assert_eq!(tr.len(), hw);
                    assert_eq!(tr[0].to_bits(), f16::from_f32(want_v).to_bits());
                } else {
                    assert!(
                        got.trunk.is_none(),
                        "value-only state must receive None trunk (zero 9.4 KB alloc)"
                    );
                }
            }
            for (eo, comp) in outs.iter().zip(&m.computed) {
                assert_eq!(eo.trunk.is_some(), comp.is_some());
                if let Some(tr) = &eo.trunk {
                    assert_eq!(tr.len(), hw);
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn runner_pipeline_cpu_microbench() {
        let c = 96usize;
        let hw = c * CELLS;
        // Simulate live gen 1368: 140 tier-2 rows/call across ~100 distinct trunks (16 worker batches merged).
        let n_workers = 16usize;
        let rows_per_worker = 9usize; // 16 * 9 = 144 rows/call
        let n_roots = 128usize;
        let (roots, groups, trunks) = build_realistic_workload(n_roots, 4, c);

        // 1) prepare_batch microbench (V1 & V2, 16-req submit sharing 4 roots, matching --inflight 16).
        for (label, lv2) in [("V1", false), ("V2", true)] {
            let mut reqs = Vec::with_capacity(16);
            for ri in 0..4 {
                for (node, slots) in &groups[ri] {
                    reqs.push(ExpandReq {
                        root: &roots[ri],
                        node,
                        slots,
                        trunk: Some(trunks[ri].clone()),
                    });
                }
            }
            let states: Vec<&StepState> = roots[..4].iter().collect();
            let iters = 1500usize;
            let mut sink = 0u64;

            let t0 = Instant::now();
            for _ in 0..iters {
                let (rb, _, _, _, _) = ref_prepare_batch(&reqs, &states, true, lv2, 0.0, None);
                sink = sink.wrapping_add(rb.nidx.len() as u64 + rb.kids.len() as u64);
            }
            let d_ref = t0.elapsed();

            let t1 = Instant::now();
            for _ in 0..iters {
                let pb = prepare_batch(&reqs, &states, &[], true, lv2, 0.0, None);
                sink = sink.wrapping_add(pb.batch.nidx.len() as u64 + pb.batch.kids_flat.len() as u64);
                recycle_bundle(pb.batch, pb.out);
            }
            let d_opt = t1.elapsed();
            eprintln!(
                "prepare_batch {label} (16 reqs / 4 roots): ref {:.2} us -> opt {:.2} us ({:.2}x)",
                d_ref.as_secs_f64() * 1e6 / iters as f64,
                d_opt.as_secs_f64() * 1e6 / iters as f64,
                d_ref.as_secs_f64() / d_opt.as_secs_f64(),
            );
            black_box(sink);
        }

        // Helper to build a single worker's RefBatch / Batch (~9 rows, distinct trunks, ~25 kids/row).
        let mk_ref_job = |w: usize, round: usize| -> RefBatch {
            let mut b = RefBatch {
                slots: NET_SLOTS,
                ..Default::default()
            };
            for r in 0..rows_per_worker {
                let tr_i = (w * rows_per_worker + r + round * 3) % n_roots;
                b.trunk.push(TrunkSrc::Given(trunks[tr_i].clone()));
                b.nidx.extend(0..MAX_ACTIVE as i32);
                b.nscal.extend(repeat_n(0.5f32, N_SCALARS));
                b.kids.push((0..24i32).collect());
            }
            b
        };
        let fill_opt_job = |b: &mut Batch, w: usize, round: usize| {
            b.clear();
            b.slots = NET_SLOTS;
            b.n_scalars = N_SCALARS;
            b.reserve_totals(0, rows_per_worker, rows_per_worker * 24, N_SCALARS);
            for r in 0..rows_per_worker {
                let tr_i = (w * rows_per_worker + r + round * 3) % n_roots;
                b.trunk.push(TrunkSrc::Given(trunks[tr_i].clone()));
                b.nidx.extend(0..MAX_ACTIVE as i32);
                b.nscal.extend(repeat_n(0.5f32, N_SCALARS));
                b.kids_flat.extend(0..24i32);
                b.kids_len.push(24);
            }
        };

        // 2) Single-threaded ABBA merge + tier-2 inputs + split/ReplySlot (144 rows, 128 distinct trunks).
        let rounds = 400usize;
        let mut sink = 0u64;
        let mut ref_merge_ns = 0u128;
        let mut ref_t2in_ns = 0u128;
        let mut opt_merge_ns = 0u128;
        let mut opt_t2in_ns = 0u128;
        let mut opt_direct_ns = 0u128;
        let mut ref_split_ns = 0u128;
        let mut opt_split_ns = 0u128;
        let mut all = Batch::default();
        let mut scratch = RunScratch::default();
        let mut jobs: Vec<Job> = Vec::with_capacity(n_workers);
        let mut sizes = Vec::with_capacity(n_workers);
        let mut txs = Vec::with_capacity(n_workers);
        let mut recycled: Vec<(Batch, Outs)> = Vec::with_capacity(n_workers);
        let mut pool: Vec<(Batch, Outs)> = (0..n_workers)
            .map(|_| (Batch::default(), Outs::default()))
            .collect();
        let mut fake_pin = vec![f16::ZERO; n_roots * hw];

        // Warmup once so persistent buffers reach steady-state capacity.
        let mut warm_slots = Vec::with_capacity(n_workers);
        for w in 0..n_workers {
            fill_opt_job(&mut pool[w].0, w, 0);
            let (tx, sl) = ReplySlot::new();
            warm_slots.push(sl);
            jobs.push(Job {
                batch: take(&mut pool[w].0),
                out: take(&mut pool[w].1),
                tx,
                enqueued_at: Instant::now(),
            });
        }
        merge_jobs(&mut jobs, &mut sizes, &mut txs, &mut recycled, &mut all);
        let _ = prepare_t2_indices(&all, true, &mut scratch).unwrap();
        materialize_t2_h(&all, c, true, &mut scratch);
        let nk_tot = all.kids_flat.len();
        let n2_tot = all.n2();
        scratch.out_v1.clear();
        scratch.out_h.clear();
        scratch.out_logit.resize(nk_tot, 0.25);
        scratch.out_value.resize(nk_tot, 0.5);
        scratch.out_v2.resize(n2_tot, 0.1);
        scratch.out_energy.resize(n2_tot, -0.1);
        split_outputs(&all, &mut scratch, &sizes, &mut txs, &mut recycled);
        pool.clear();
        for sl in warm_slots {
            let mut o = sl.recv().unwrap();
            let b = o.recycle.take().unwrap();
            o.clear();
            pool.push((b, o));
        }
        all.trunk.clear();

        type LegacySlot = (Option<Receiver<Result<Outs>>>, Option<Result<Outs>>);

        for round in 0..rounds {
            let ref_first = (round & 1) == 0;
            for step in 0..2 {
                if (step == 0) == ref_first {
                    let rjobs: Vec<RefBatch> =
                        (0..n_workers).map(|w| mk_ref_job(w, round)).collect();
                    let tm = Instant::now();
                    let mut all_r = RefBatch::default();
                    for j in rjobs {
                        all_r.append(j);
                    }
                    ref_merge_ns += tm.elapsed().as_nanos();
                    let tp = Instant::now();
                    let (kid, h, hidx) = ref_t2_inputs(&all_r, &[], c, true);
                    ref_t2in_ns += tp.elapsed().as_nanos();
                    sink = sink.wrapping_add(
                        kid.len() as u64 + h.len() as u64 + hidx.len() as u64,
                    );

                    // Legacy split + sync_channel + Arc<Mutex<Slot>> probe + recv (channel setup excluded to match opt).
                    let mut legacy_txs = Vec::with_capacity(n_workers);
                    let mut legacy_slots: Vec<Arc<Mutex<LegacySlot>>> =
                        Vec::with_capacity(n_workers);
                    for _ in 0..n_workers {
                        let (tx, rx) = sync_channel::<Result<Outs>>(1);
                        legacy_txs.push(tx);
                        legacy_slots.push(Arc::new(Mutex::new((Some(rx), None))));
                    }
                    let ts = Instant::now();
                    let mut o2 = 0usize;
                    let mut ok = 0usize;
                    for (tx, &(_, _, m2, mk)) in legacy_txs.drain(..).zip(sizes.iter()) {
                        let part = Outs {
                            v1: Vec::new(),
                            h: Vec::new(),
                            logit: scratch.out_logit[ok..ok + mk].to_vec(),
                            value: scratch.out_value[ok..ok + mk].to_vec(),
                            kid_lv: Vec::new(),
                            kids_len: all.kids_len[o2..o2 + m2].to_vec(),
                            v2: scratch.out_v2[o2..o2 + m2].to_vec(),
                            energy: scratch.out_energy[o2..o2 + m2].to_vec(),
                            shared: None,
                            recycle: None,
                        };
                        o2 += m2;
                        ok += mk;
                        let _ = tx.send(Ok(part));
                    }
                    for sl in &legacy_slots {
                        let mut g = sl.lock().unwrap();
                        if g.1.is_none() {
                            if let Some(rx) = &g.0 {
                                match rx.try_recv() {
                                    Ok(o) => g.1 = Some(o),
                                    Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => {}
                                }
                            }
                        }
                        if let Some(Ok(o)) = g.1.take() {
                            sink = sink.wrapping_add(o.logit.len() as u64);
                        }
                    }
                    ref_split_ns += ts.elapsed().as_nanos();
                } else {
                    jobs.clear();
                    let mut opt_slots = Vec::with_capacity(n_workers);
                    for (w, (mut b, o)) in pool.drain(..).enumerate() {
                        fill_opt_job(&mut b, w, round);
                        let (tx, sl) = ReplySlot::new();
                        opt_slots.push(sl);
                        jobs.push(Job {
                            batch: b,
                            out: o,
                            tx,
                            enqueued_at: Instant::now(),
                        });
                    }
                    let tm = Instant::now();
                    merge_jobs(&mut jobs, &mut sizes, &mut txs, &mut recycled, &mut all);
                    opt_merge_ns += tm.elapsed().as_nanos();

                    let tp = Instant::now();
                    let (nh, t) = prepare_t2_indices(&all, true, &mut scratch).unwrap();
                    materialize_t2_h(&all, c, true, &mut scratch);
                    opt_t2in_ns += tp.elapsed().as_nanos();
                    sink = sink.wrapping_add(t as u64 + scratch.h.len() as u64 + nh as u64);

                    // Direct-to-pinned gather: index prep + single gather straight into pinned staging.
                    let td = Instant::now();
                    let (nh2, t2) = prepare_t2_indices(&all, true, &mut scratch).unwrap();
                    let mut off = 0usize;
                    for &pos in &scratch.uniq_pos {
                        let img: &[f16] = match &all.trunk[pos as usize] {
                            TrunkSrc::Given(x) => x,
                            TrunkSrc::Row(i) => &scratch.out_h[*i],
                        };
                        fake_pin[off..off + hw].copy_from_slice(img);
                        off += hw;
                    }
                    opt_direct_ns += td.elapsed().as_nanos();
                    sink =
                        sink.wrapping_add(t2 as u64 + nh2 as u64 + fake_pin[0].to_bits() as u64);

                    // Zero-alloc split_outputs + ReplySlot lock-free probe + recv + recycle.
                    let ts = Instant::now();
                    split_outputs(&all, &mut scratch, &sizes, &mut txs, &mut recycled);
                    for sl in opt_slots {
                        debug_assert!(sl.is_ready());
                        let mut o = sl.recv().unwrap();
                        sink = sink.wrapping_add(o.logit_slice().len() as u64);
                        let b = o.recycle.take().unwrap();
                        o.clear();
                        pool.push((b, o));
                    }
                    opt_split_ns += ts.elapsed().as_nanos();

                    all.trunk.clear();
                }
            }
        }
        eprintln!(
            "1-thread ABBA merge (144 rows): ref {:.1} us -> opt {:.1} us ({:.2}x)",
            ref_merge_ns as f64 / 1e3 / rounds as f64,
            opt_merge_ns as f64 / 1e3 / rounds as f64,
            ref_merge_ns as f64 / opt_merge_ns.max(1) as f64,
        );
        eprintln!(
            "1-thread ABBA tier-2 inputs (144 rows, 128 trunks = 1.2 MB): ref {:.1} us -> opt {:.1} us ({:.2}x) | direct-pin {:.1} us ({:.2}x)",
            ref_t2in_ns as f64 / 1e3 / rounds as f64,
            opt_t2in_ns as f64 / 1e3 / rounds as f64,
            ref_t2in_ns as f64 / opt_t2in_ns.max(1) as f64,
            opt_direct_ns as f64 / 1e3 / rounds as f64,
            ref_t2in_ns as f64 / opt_direct_ns.max(1) as f64,
        );
        eprintln!(
            "1-thread ABBA split+ReplySlot+probe (16 jobs / 144 rows): ref {:.1} us -> opt {:.1} us ({:.2}x)",
            ref_split_ns as f64 / 1e3 / rounds as f64,
            opt_split_ns as f64 / 1e3 / rounds as f64,
            ref_split_ns as f64 / opt_split_ns.max(1) as f64,
        );

        // 3) Contended 16-worker heap-churn ABBA bench (reproduces gen 1368/1427 mimalloc storm!).
        let stop = Arc::new(AtomicBool::new(false));
        let bar = Arc::new(Barrier::new(17));
        let mut churners = Vec::new();
        for tid in 0..16usize {
            let stop_c = stop.clone();
            let bar_c = bar.clone();
            churners.push(spawn(move || {
                bar_c.wait();
                let mut ring: Vec<Vec<u8>> = Vec::with_capacity(64);
                let mut i = tid;
                while !stop_c.load(SeqCst) {
                    // Mix 64 KiB - 512 KiB allocations matching live lattice growth/eviction.
                    let sz = (64 + (i % 7) * 64) << 10;
                    let mut v = vec![(i & 0xff) as u8; sz];
                    black_box(v.as_mut_ptr());
                    if ring.len() == 64 {
                        ring[i & 63] = v;
                    } else {
                        ring.push(v);
                    }
                    i = i.wrapping_add(1);
                }
                black_box(ring.len());
            }));
        }
        bar.wait();

        let cr = 200usize;
        let mut c_ref_merge = 0u128;
        let mut c_ref_t2in = 0u128;
        let mut c_ref_split = 0u128;
        let mut c_opt_merge = 0u128;
        let mut c_opt_t2in = 0u128;
        let mut c_opt_split = 0u128;
        for round in 0..cr {
            let ref_first = (round & 1) == 0;
            for step in 0..2 {
                if (step == 0) == ref_first {
                    let rjobs: Vec<RefBatch> =
                        (0..n_workers).map(|w| mk_ref_job(w, round)).collect();
                    let tm = Instant::now();
                    let mut all_r = RefBatch::default();
                    for j in rjobs {
                        all_r.append(j);
                    }
                    c_ref_merge += tm.elapsed().as_nanos();
                    let tp = Instant::now();
                    let (kid, h, hidx) = ref_t2_inputs(&all_r, &[], c, true);
                    c_ref_t2in += tp.elapsed().as_nanos();
                    sink = sink.wrapping_add(
                        kid.len() as u64 + h.len() as u64 + hidx.len() as u64,
                    );

                    let mut legacy_txs = Vec::with_capacity(n_workers);
                    let mut legacy_slots: Vec<Arc<Mutex<LegacySlot>>> =
                        Vec::with_capacity(n_workers);
                    for _ in 0..n_workers {
                        let (tx, rx) = sync_channel::<Result<Outs>>(1);
                        legacy_txs.push(tx);
                        legacy_slots.push(Arc::new(Mutex::new((Some(rx), None))));
                    }
                    let ts = Instant::now();
                    let mut o2 = 0usize;
                    let mut ok = 0usize;
                    for (tx, &(_, _, m2, mk)) in legacy_txs.drain(..).zip(sizes.iter()) {
                        let part = Outs {
                            v1: Vec::new(),
                            h: Vec::new(),
                            logit: scratch.out_logit[ok..ok + mk].to_vec(),
                            value: scratch.out_value[ok..ok + mk].to_vec(),
                            kid_lv: Vec::new(),
                            kids_len: all.kids_len[o2..o2 + m2].to_vec(),
                            v2: scratch.out_v2[o2..o2 + m2].to_vec(),
                            energy: scratch.out_energy[o2..o2 + m2].to_vec(),
                            shared: None,
                            recycle: None,
                        };
                        o2 += m2;
                        ok += mk;
                        let _ = tx.send(Ok(part));
                    }
                    for sl in &legacy_slots {
                        let mut g = sl.lock().unwrap();
                        if g.1.is_none() {
                            if let Some(rx) = &g.0 {
                                match rx.try_recv() {
                                    Ok(o) => g.1 = Some(o),
                                    Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => {}
                                }
                            }
                        }
                        if let Some(Ok(o)) = g.1.take() {
                            sink = sink.wrapping_add(o.logit.len() as u64);
                        }
                    }
                    c_ref_split += ts.elapsed().as_nanos();
                } else {
                    jobs.clear();
                    let mut opt_slots = Vec::with_capacity(n_workers);
                    for (w, (mut b, o)) in pool.drain(..).enumerate() {
                        fill_opt_job(&mut b, w, round);
                        let (tx, sl) = ReplySlot::new();
                        opt_slots.push(sl);
                        jobs.push(Job {
                            batch: b,
                            out: o,
                            tx,
                            enqueued_at: Instant::now(),
                        });
                    }
                    let tm = Instant::now();
                    merge_jobs(&mut jobs, &mut sizes, &mut txs, &mut recycled, &mut all);
                    c_opt_merge += tm.elapsed().as_nanos();

                    let tp = Instant::now();
                    let (nh, t) = prepare_t2_indices(&all, true, &mut scratch).unwrap();
                    materialize_t2_h(&all, c, true, &mut scratch);
                    c_opt_t2in += tp.elapsed().as_nanos();
                    sink = sink.wrapping_add(t as u64 + scratch.h.len() as u64 + nh as u64);

                    let ts = Instant::now();
                    split_outputs(&all, &mut scratch, &sizes, &mut txs, &mut recycled);
                    for sl in opt_slots {
                        debug_assert!(sl.is_ready());
                        let mut o = sl.recv().unwrap();
                        sink = sink.wrapping_add(o.logit_slice().len() as u64);
                        let b = o.recycle.take().unwrap();
                        o.clear();
                        pool.push((b, o));
                    }
                    c_opt_split += ts.elapsed().as_nanos();

                    all.trunk.clear();
                }
            }
        }
        stop.store(true, SeqCst);
        for h in churners {
            let _ = h.join();
        }
        eprintln!(
            "16-worker-churn ABBA merge (144 rows): ref {:.1} us -> opt {:.1} us ({:.2}x)",
            c_ref_merge as f64 / 1e3 / cr as f64,
            c_opt_merge as f64 / 1e3 / cr as f64,
            c_ref_merge as f64 / c_opt_merge.max(1) as f64,
        );
        eprintln!(
            "16-worker-churn ABBA tier-2 inputs (144 rows, 128 trunks): ref {:.1} us -> opt {:.1} us ({:.2}x)",
            c_ref_t2in as f64 / 1e3 / cr as f64,
            c_opt_t2in as f64 / 1e3 / cr as f64,
            c_ref_t2in as f64 / c_opt_t2in.max(1) as f64,
        );
        eprintln!(
            "16-worker-churn ABBA split+ReplySlot+probe (16 jobs / 144 rows): ref {:.1} us -> opt {:.1} us ({:.2}x)",
            c_ref_split as f64 / 1e3 / cr as f64,
            c_opt_split as f64 / 1e3 / cr as f64,
            c_ref_split as f64 / c_opt_split.max(1) as f64,
        );
        black_box(sink);
    }

    #[test]
    fn deserialize_indexed_parallel_preserves_counts_parallelism_and_errors() {
        // 1. Empty inputs return empty vectors immediately.
        let (e1, e2) =
            deserialize_indexed_parallel(0, &|_| Ok::<usize, Error>(1), 0, &|_| Ok(2), 4).unwrap();
        assert!(e1.is_empty() && e2.is_empty());

        // 2. Parallel execution with bounded concurrency and exact output counts/order.
        let c1 = AtomicUsize::new(0);
        let c2 = AtomicUsize::new(0);
        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let bar = Barrier::new(4);
        let enter = || {
            let cur = active.fetch_add(1, SeqCst) + 1;
            let mut prev = peak.load(SeqCst);
            while cur > prev {
                match peak.compare_exchange(prev, cur, SeqCst, SeqCst) {
                    Ok(_) => break,
                    Err(p) => prev = p,
                }
            }
        };
        let (s1, s2) = deserialize_indexed_parallel(
            4,
            &|idx| {
                enter();
                let id = c1.fetch_add(1, SeqCst);
                if id < 4 {
                    bar.wait();
                }
                active.fetch_sub(1, SeqCst);
                Ok(idx)
            },
            6,
            &|idx| {
                enter();
                let _ = c2.fetch_add(1, SeqCst);
                sleep(Duration::from_millis(1));
                active.fetch_sub(1, SeqCst);
                Ok(100 + idx)
            },
            4,
        )
        .unwrap();
        assert_eq!(s1, vec![0, 1, 2, 3]);
        assert_eq!(s2, vec![100, 101, 102, 103, 104, 105]);
        assert_eq!(peak.load(SeqCst), 4, "must run up to max_threads concurrently");

        // 3. Single-threaded mode (`max_threads = 1`) works identically.
        let (o1, o2) =
            deserialize_indexed_parallel(2, &|i| Ok::<usize, Error>(7 + i), 3, &|j| Ok(9 + j), 1)
                .unwrap();
        assert_eq!(o1, vec![7, 8]);
        assert_eq!(o2, vec![9, 10, 11]);

        // 4. Errors from either mk1 or mk2 propagate cleanly.
        let err1 = deserialize_indexed_parallel(
            3,
            &|_| Err::<usize, Error>(anyhow!("mk1 boom")),
            2,
            &|_| Ok(1),
            4,
        );
        assert!(err1.is_err());
        let err2 = deserialize_indexed_parallel(
            2,
            &|_| Ok::<usize, Error>(1),
            3,
            &|_| Err(anyhow!("mk2 boom")),
            4,
        );
        assert!(err2.is_err());
    }

    #[test]
    fn water_sparse_planes_25_vs_26_meta_padding_and_trt_cache_names() {
        // 1. TRT cache suffix isolation: 25-plane legacy keeps `.trt_cache`, 26-plane mandates `_p26.trt_cache`.
        assert_eq!(trt_cache_name("tier1", 25, 16, 46), "tier1.trt_cache");
        assert_eq!(trt_cache_name("tier2", 25, 16, 46), "tier2.trt_cache");
        assert_eq!(trt_cache_name("tier1_cg", 25, 16, 46), "tier1_cg.trt_cache");
        assert_eq!(
            trt_cache_name("tier2_cg_u4096", 25, 16, 46),
            "tier2_cg_u4096.trt_cache"
        );
        assert_eq!(trt_cache_name("tier1", 26, 16, 46), "tier1_p26.trt_cache");
        assert_eq!(trt_cache_name("tier2", 26, 16, 46), "tier2_p26.trt_cache");
        assert_eq!(trt_cache_name("tier1_cg", 26, 16, 46), "tier1_cg_p26.trt_cache");
        assert_eq!(
            trt_cache_name("tier2_cg_u4096", 26, 16, 46),
            "tier2_cg_u4096_p26.trt_cache"
        );

        // 2. `parse_model_meta` defaults to 25 when absent, parses 26 from lattice.json or meta.json, and rejects invalid values.
        let tmp = env::temp_dir().join(format!(
            "lattice_ort_sparse_planes_test_{}",
            process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let d_leg = tmp.join("leg25");
        let d_lat26 = tmp.join("lat26");
        let d_meta26 = tmp.join("meta26");
        let d_bad = tmp.join("bad27");
        for d in [&d_leg, &d_lat26, &d_meta26, &d_bad] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(
            d_leg.join("lattice.json"),
            r#"{"c_trunk":128,"trunk_gather":true,"lview":true,"lview_v2":true}"#,
        )
        .unwrap();
        fs::write(
            d_lat26.join("lattice.json"),
            r#"{"c_trunk":128,"trunk_gather":true,"lview":true,"lview_v2":true,"sparse_planes":26}"#,
        )
        .unwrap();
        fs::write(
            d_meta26.join("lattice.json"),
            r#"{"c_trunk":128,"trunk_gather":true,"lview":true}"#,
        )
        .unwrap();
        fs::write(
            d_meta26.join("meta.json"),
            r#"{"lview_v2":true,"sparse_planes":26}"#,
        )
        .unwrap();
        fs::write(
            d_bad.join("lattice.json"),
            r#"{"c_trunk":128,"sparse_planes":27}"#,
        )
        .unwrap();

        assert_eq!(parse_model_meta(&d_leg).unwrap().sparse_planes, 25);
        assert_eq!(parse_model_meta(&d_lat26).unwrap().sparse_planes, 26);
        assert_eq!(parse_model_meta(&d_meta26).unwrap().sparse_planes, 26);
        assert!(parse_model_meta(&d_bad).is_err());
        let _ = fs::remove_dir_all(&tmp);

        // 3. `prepare_batch_with_planes` on a 2-row water batch:
        //    - 25-plane clamps plane-25 water indices to `25 * CELLS` while preserving exact `2 * MAX_ACTIVE` stride.
        //    - 26-plane keeps all plane-25 water indices verbatim and pads trailing slots to `26 * CELLS`.
        let mut rng = ChaCha8Rng::seed_from_u64(0x5A7E_0026);
        let (gy1, w1) = generate_random_map(&mut rng, true);
        let (gy2, w2) = generate_random_map(&mut rng, true);
        assert_ne!(w1, 0);
        assert_ne!(w2, 0);
        let s1 = StepState::begin(&MinionsState::with_map_and_bid(3, gy1, w1), 1);
        let s2 = StepState::begin(&MinionsState::with_map_and_bid(4, gy2, w2), 2);
        let states = [&s1, &s2];

        let pb25 = prepare_batch_with_planes(&[], &states, &[], true, true, 25, N_SCALARS, NET_SLOTS, 0.0, None);
        let pb26 = prepare_batch_with_planes(&[], &states, &[], true, true, 26, N_SCALARS, NET_SLOTS, 0.0, None);

        let pad25 = (25 * CELLS) as i32;
        let pad26 = (26 * CELLS) as i32;
        assert_eq!(pb25.batch.ridx.len(), 2 * MAX_ACTIVE);
        assert_eq!(pb26.batch.ridx.len(), 2 * MAX_ACTIVE);
        assert!(
            pb25.batch.ridx.iter().all(|&x| (0..=pad25).contains(&x)),
            "25-plane batch must never emit index > {pad25}"
        );
        assert!(
            pb26.batch.ridx.iter().all(|&x| (0..=pad26).contains(&x)),
            "26-plane batch must stay within 0..={pad26}"
        );
        for (row_i, w) in [w1, w2].iter().enumerate() {
            let row25 = &pb25.batch.ridx[row_i * MAX_ACTIVE..(row_i + 1) * MAX_ACTIVE];
            let row26 = &pb26.batch.ridx[row_i * MAX_ACTIVE..(row_i + 1) * MAX_ACTIVE];
            let water_feats_26: usize = row26
                .iter()
                .filter(|&&x| x >= pad25 && x < pad26)
                .count();
            assert_eq!(
                water_feats_26,
                w.count_ones() as usize,
                "26-plane row {row_i} must carry every water cell on plane 25"
            );
            // Non-water features in row25 and row26 must match position-for-position!
            for j in 0..MAX_ACTIVE {
                if row26[j] < pad25 {
                    assert_eq!(row25[j], row26[j], "row {row_i} slot {j} drifted!");
                } else {
                    assert_eq!(row25[j], pad25, "row {row_i} slot {j} must clamp to pad25");
                }
            }
        }
    }

    #[test]
    fn dynamic_n_scalars_16_vs_22_meta_trt_cache_profiles_stride_and_wrapper() {
        // 1. TRT cache naming preserves `_p26.trt_cache` for 16-scalar models and isolates `_p26_s22.trt_cache` for 22-scalar models.
        assert_eq!(trt_cache_name("tier1", 26, 16, 46), "tier1_p26.trt_cache");
        assert_eq!(trt_cache_name("tier1_cg", 26, 16, 46), "tier1_cg_p26.trt_cache");
        assert_eq!(
            trt_cache_name("tier2_cg_u4096", 26, 16, 46),
            "tier2_cg_u4096_p26.trt_cache"
        );
        assert_eq!(trt_cache_name("tier1", 26, 22, 46), "tier1_p26_s22.trt_cache");
        assert_eq!(
            trt_cache_name("tier1_cg", 26, 22, 46),
            "tier1_cg_p26_s22.trt_cache"
        );
        assert_eq!(
            trt_cache_name("tier2_cg_u4096", 26, 22, 46),
            "tier2_cg_u4096_p26_s22.trt_cache"
        );
        assert_eq!(trt_cache_name("tier1", 25, 22, 46), "tier1_s22.trt_cache");

        // 2. TensorRT profile strings carry the exact dynamic scalar width.
        assert_eq!(
            tier1_profile_str(128, 16),
            format!("ridx:128x{MAX_ACTIVE},rscal:128x16")
        );
        assert_eq!(
            tier1_profile_str(128, 22),
            format!("ridx:128x{MAX_ACTIVE},rscal:128x22")
        );
        assert_eq!(
            tier2_profile_str(64, 512, 32, 128, true, 16),
            format!("hs:32x128x{MAPN}x{MAPN},hidx:64,nidx:64x{MAX_ACTIVE},nscal:64x16,kid:512")
        );
        assert_eq!(
            tier2_profile_str(64, 512, 32, 128, true, 22),
            format!("hs:32x128x{MAPN}x{MAPN},hidx:64,nidx:64x{MAX_ACTIVE},nscal:64x22,kid:512")
        );

        // 3. `parse_model_meta` defaults n_scalars to 16, parses 22 from lattice.json or meta.json, and rejects unsupported values.
        let tmp = temp_dir().join(format!(
            "lattice_ort_n_scalars_test_{}",
            process_id()
        ));
        let _ = remove_dir_all(&tmp);
        let d_def = tmp.join("def16");
        let d_lat22 = tmp.join("lat22");
        let d_meta22 = tmp.join("meta22");
        let d_bad = tmp.join("bad17");
        for d in [&d_def, &d_lat22, &d_meta22, &d_bad] {
            create_dir_all(d).unwrap();
        }
        write_file(
            d_def.join("lattice.json"),
            r#"{"c_trunk":128,"trunk_gather":true,"lview":true,"lview_v2":true,"sparse_planes":26}"#,
        )
        .unwrap();
        write_file(
            d_lat22.join("lattice.json"),
            r#"{"c_trunk":128,"trunk_gather":true,"lview":true,"lview_v2":true,"sparse_planes":26,"n_scalars":22}"#,
        )
        .unwrap();
        write_file(
            d_meta22.join("lattice.json"),
            r#"{"c_trunk":128,"trunk_gather":true,"lview":true,"lview_v2":true,"sparse_planes":26}"#,
        )
        .unwrap();
        write_file(d_meta22.join("meta.json"), r#"{"n_scalars":22}"#).unwrap();
        write_file(
            d_bad.join("lattice.json"),
            r#"{"c_trunk":128,"n_scalars":17}"#,
        )
        .unwrap();

        assert_eq!(parse_model_meta(&d_def).unwrap().n_scalars, N_SCALARS_S16);
        assert!(!parse_model_meta(&d_def).unwrap().bootstrap_match_equity);
        assert_eq!(parse_model_meta(&d_lat22).unwrap().n_scalars, N_SCALARS);
        assert!(!parse_model_meta(&d_lat22).unwrap().bootstrap_match_equity);
        assert_eq!(parse_model_meta(&d_meta22).unwrap().n_scalars, N_SCALARS);
        assert!(!parse_model_meta(&d_meta22).unwrap().bootstrap_match_equity);
        assert!(parse_model_meta(&d_bad).is_err());

        // `bootstrap_match_equity` parsed from lattice.json or meta.json (default false).
        let d_boot_lat = tmp.join("boot_lat");
        let d_boot_meta = tmp.join("boot_meta");
        let d_boot_override = tmp.join("boot_override");
        for d in [&d_boot_lat, &d_boot_meta, &d_boot_override] {
            create_dir_all(d).unwrap();
        }
        write_file(
            d_boot_lat.join("lattice.json"),
            r#"{"c_trunk":128,"n_scalars":22,"bootstrap_match_equity":true}"#,
        )
        .unwrap();
        write_file(
            d_boot_meta.join("lattice.json"),
            r#"{"c_trunk":128,"n_scalars":22}"#,
        )
        .unwrap();
        write_file(
            d_boot_meta.join("meta.json"),
            r#"{"bootstrap_match_equity":true}"#,
        )
        .unwrap();
        write_file(
            d_boot_override.join("lattice.json"),
            r#"{"c_trunk":128,"n_scalars":22,"bootstrap_match_equity":false}"#,
        )
        .unwrap();
        write_file(
            d_boot_override.join("meta.json"),
            r#"{"bootstrap_match_equity":true}"#,
        )
        .unwrap();
        assert!(parse_model_meta(&d_boot_lat).unwrap().bootstrap_match_equity);
        assert!(parse_model_meta(&d_boot_meta).unwrap().bootstrap_match_equity);
        assert!(!parse_model_meta(&d_boot_override).unwrap().bootstrap_match_equity);
        let _ = remove_dir_all(&tmp);

        // 4. `use_match_equity_wrapper()` is `true` for 16-scalar models, `false` for trained
        // 22-scalar models, and `true` for step-0 zero-init 22-scalar models with `bootstrap_match_equity`.
        let eval_s16 = OrtLatticeEval {
            queue: Arc::new(Queue::default()),
            runners: Vec::new(),
            value_prior_tau: 0.0,
            prior_temp: 1.0,
            lview: true,
            lview_v2: true,
            arb_roster: false,
            arb_folded: false,
            arb_compact: false,
            per_side_necro: false,
            d_unit: D_UNIT_LEGACY,
            t0_cache: None,
            sparse_planes: SPARSE_PLANES,
            n_scalars: N_SCALARS_S16,
            lv_slots: NET_SLOTS_V46,
            bootstrap_match_equity: false,
            cache: None,
            t1_val_cache: None,
        };
        let eval_s22 = OrtLatticeEval {
            queue: Arc::new(Queue::default()),
            runners: Vec::new(),
            value_prior_tau: 0.0,
            prior_temp: 1.0,
            lview: true,
            lview_v2: true,
            arb_roster: false,
            arb_folded: false,
            arb_compact: false,
            per_side_necro: false,
            d_unit: D_UNIT_LEGACY,
            t0_cache: None,
            sparse_planes: SPARSE_PLANES,
            n_scalars: N_SCALARS,
            lv_slots: NET_SLOTS,
            bootstrap_match_equity: false,
            cache: None,
            t1_val_cache: None,
        };
        let eval_s22_boot = OrtLatticeEval {
            queue: Arc::new(Queue::default()),
            runners: Vec::new(),
            value_prior_tau: 0.0,
            prior_temp: 1.0,
            lview: true,
            lview_v2: true,
            arb_roster: false,
            arb_folded: false,
            arb_compact: false,
            per_side_necro: false,
            d_unit: D_UNIT_LEGACY,
            t0_cache: None,
            sparse_planes: SPARSE_PLANES,
            n_scalars: N_SCALARS,
            lv_slots: NET_SLOTS,
            bootstrap_match_equity: true,
            cache: None,
            t1_val_cache: None,
        };
        assert_eq!(eval_s16.n_scalars(), N_SCALARS_S16);
        assert_eq!(eval_s22.n_scalars(), N_SCALARS);
        assert!(eval_s16.use_match_equity_wrapper());
        assert!(!eval_s22.use_match_equity_wrapper());
        assert!(eval_s22_boot.use_match_equity_wrapper());

        // 5. Tight scalar packing + merge_jobs + t2_key isolation for n_scalars = 16 vs 22.
        let mut ms1 = MinionsState::with_bid(3).with_points_to_win(2);
        ms1.scores = [1, 0];
        let mut ms2 = MinionsState::with_bid(3).with_points_to_win(2);
        ms2.scores = [0, 1];
        let st1 = StepState::begin(&ms1, 1);
        let st2 = StepState::begin(&ms2, 2);
        let reqs = [
            ExpandReq {
                root: &st1,
                node: &st1,
                slots: &[(0, 0)],
                trunk: None,
            },
            ExpandReq {
                root: &st2,
                node: &st2,
                slots: &[(0, 0)],
                trunk: None,
            },
        ];
        let states = [&st1, &st2];
        let pb16 = prepare_batch_with_planes(
            &reqs,
            &states,
            &[true, false],
            true,
            true,
            SPARSE_PLANES,
            N_SCALARS_S16,
            NET_SLOTS_V46,
            0.0,
            None,
        );
        let pb22 = prepare_batch_with_planes(
            &reqs,
            &states,
            &[true, false],
            true,
            true,
            SPARSE_PLANES,
            N_SCALARS,
            NET_SLOTS,
            0.0,
            None,
        );
        assert_eq!(pb16.batch.rscal.len(), pb16.batch.n1 * N_SCALARS_S16);
        assert_eq!(pb16.batch.nscal.len(), pb16.batch.n2() * N_SCALARS_S16);
        assert_eq!(pb22.batch.rscal.len(), pb22.batch.n1 * N_SCALARS);
        assert_eq!(pb22.batch.nscal.len(), pb22.batch.n2() * N_SCALARS);

        // Verify exact prefix equality and multi-point tail values on row 0 ([1,0], ptw=2 -> pts_left_me=1/3, opp=2/3).
        assert_eq!(
            &pb16.batch.rscal[..N_SCALARS_S16],
            &pb22.batch.rscal[..N_SCALARS_S16]
        );
        assert!((pb22.batch.rscal[17] - (1.0 / 3.0)).abs() < 1e-6);
        assert!((pb22.batch.rscal[18] - (2.0 / 3.0)).abs() < 1e-6);

        // Verify merge_jobs preserves 16-scalar stride cleanly across trunk + value-only partition!
        let (tx, _rx) = ReplySlot::new();
        let mut jobs = vec![Job {
            batch: pb16.batch,
            out: pb16.out,
            tx,
            enqueued_at: Instant::now(),
        }];
        let mut sizes = Vec::new();
        let mut txs = Vec::new();
        let mut recycled = Vec::new();
        let mut all = Batch::default();
        merge_jobs(&mut jobs, &mut sizes, &mut txs, &mut recycled, &mut all);
        assert_eq!(all.stride_scalars(), N_SCALARS_S16);
        assert_eq!(all.rscal.len(), all.n1 * N_SCALARS_S16);
        assert_eq!(all.nscal.len(), all.n2() * N_SCALARS_S16);

        // Verify root_fp_with ignores sc[16..22] for 16-scalar nets and distinguishes them for 22-scalar nets!
        let mut act = Vec::new();
        let fp16_a = root_fp_with(&st1, true, true, N_SCALARS_S16, None, &mut act);
        let fp16_b = root_fp_with(&st2, true, true, N_SCALARS_S16, None, &mut act);
        let fp22_a = root_fp_with(&st1, true, true, N_SCALARS, None, &mut act);
        let fp22_b = root_fp_with(&st2, true, true, N_SCALARS, None, &mut act);
        assert_eq!(fp16_a, fp16_b, "16-scalar cache key must ignore score-only diffs");
        assert_ne!(fp22_a, fp22_b, "22-scalar cache key must distinguish score diffs");
    }

    #[test]
    fn arb_meta_cache_keys_and_legacy_guard() {
        // 1. parse_model_meta auto-detects arb_roster, lv_slots=67, n_scalars=18.
        let dir = temp_dir().join(format!("minions_arb_meta_{}", process_id()));
        let _ = remove_dir_all(&dir);
        create_dir_all(&dir).unwrap();
        write_file(
            dir.join("lattice.json"),
            r#"{"c_trunk":64,"arb_roster":true,"lview":true,"lview_v2":true,"lv_slots":67,"n_global_scalars":18,"use_match_equity_wrapper":false}"#,
        )
        .unwrap();
        let meta = parse_model_meta(&dir).unwrap();
        assert!(meta.arb_roster);
        assert!(meta.lview);
        assert!(meta.lview_v2);
        assert_eq!(meta.lv_slots, NET_SLOTS_ARB_K67);
        assert_eq!(meta.n_scalars, N_GLOBAL_SCALARS_S18);
        assert!(!meta.per_side_necro);
        assert!(!meta.bootstrap_match_equity);
        let _ = remove_dir_all(&dir);

        // 2. TRT cache filenames include `_arb_` tag and never collide with legacy nets.
        let c_leg = trt_cache_name_with("tier2", SPARSE_PLANES, N_SCALARS, NET_SLOTS, false);
        let c_arb = trt_cache_name_with(
            "tier2",
            SPARSE_PLANES,
            N_GLOBAL_SCALARS_S18,
            NET_SLOTS_ARB,
            true,
        );
        assert!(c_arb.contains("_arb_"), "expected _arb_ tag, got {c_arb}");
        assert_ne!(c_leg, c_arb);
        assert_eq!(EXILE_SLOT_ARB, 66);

        // 3. Cross-roster isolation of arb_root_fp, arb_t2_key, and HsCache (HsKey).
        let classic: RosterRef = &CLASSIC_UNIT_TABLE;
        let mut defs_alt = *classic.slots();
        defs_alt[0] = UnitDef::new(6, 3, 2, 3, 2, 1, false, false, false, false);
        let alt = UnitTable::intern(&defs_alt);

        let s_classic = MinionsState::with_bid(0).with_roster(classic, [CLASSIC_AVAIL; 2]);
        let avail_asym = [(1u32 << 2) | (1u32 << 4), (1u32 << 3) | (1u32 << 5)];
        let s_asym = MinionsState::with_bid(0).with_roster(classic, avail_asym);
        let s_alt = MinionsState::with_bid(0).with_roster(alt, [CLASSIC_AVAIL; 2]);

        let r_classic = StepState::begin(&s_classic, 11);
        let r_asym = StepState::begin(&s_asym, 11);
        let r_alt = StepState::begin(&s_alt, 11);

        let t_classic = arb_turn_inputs(&r_classic.base);
        let t_asym = arb_turn_inputs(&r_asym.base);
        let t_alt = arb_turn_inputs(&r_alt.base);
        assert_eq!(t_classic, t_asym);

        let fp_classic = arb_root_fp(
            r_classic.base.roster.hash64,
            r_classic.base.avail,
            r_classic.base.necros,
            &t_classic,
            N_GLOBAL_SCALARS,
        );
        let fp_asym = arb_root_fp(
            r_asym.base.roster.hash64,
            r_asym.base.avail,
            r_asym.base.necros,
            &t_asym,
            N_GLOBAL_SCALARS,
        );
        let fp_alt = arb_root_fp(
            r_alt.base.roster.hash64,
            r_alt.base.avail,
            r_alt.base.necros,
            &t_alt,
            N_GLOBAL_SCALARS,
        );
        assert_ne!(fp_classic, fp_asym, "avail difference must separate arb_root_fp");
        assert_ne!(fp_classic, fp_alt, "roster difference must separate arb_root_fp");

        let n_classic = arb_node_inputs(&r_classic);
        let n_asym = arb_node_inputs(&r_asym);
        let kids = [0i32, 1i32];
        assert_ne!(
            arb_t2_key(fp_classic, &n_classic, N_GLOBAL_SCALARS, &kids),
            arb_t2_key(fp_asym, &n_asym, N_GLOBAL_SCALARS, &kids),
            "T2Cache keys must never collide across avail masks"
        );

        let mut hs_cache = HsCache::new(16);
        let shared_tr: Trunk = Arc::from(vec![f16::ZERO; 4]);
        let make_meta = |r: RosterRef, av: [u32; 2], t: &ArbTurnInputs| -> Arc<ArbTurnMeta> {
            let rtbl = roster_tbl_of(r);
            let rtbl_flat = pack_rtbl_for_d_unit(&rtbl, D_UNIT);
            let rnecro_flat = pack_rnecro_for_d_unit(NECRO_BASIC.def, NECRO_BASIC.def, D_UNIT);
            Arc::new(ArbTurnMeta {
                unfolded: Some(Box::new(ArbTurnUnfolded {
                    rboard: t.rboard.map(i32::from),
                    rterr: t.rterr.map(i32::from),
                    rdur: t.rdur,
                })),
                t0: Arc::new(T0Out {
                    ctx: [0.0; T0_CTX_DIM],
                    slot: [[0.0; T0_SLOT_DIM]; MAX_ROSTER_SLOTS],
                    rtbl_flat,
                    rnecro_flat,
                    folded: None,
                }),
                roster_hash64: r.hash64,
                avail: av,
                necros: [NECRO_BASIC; 2],
            })
        };
        let trunks = [TrunkSrc::Given(Arc::clone(&shared_tr)), TrunkSrc::Given(Arc::clone(&shared_tr))];
        let metas = [
            make_meta(classic, [CLASSIC_AVAIL; 2], &t_classic),
            make_meta(classic, avail_asym, &t_asym),
        ];
        let mut hidx = Vec::new();
        let mut hb = HsBatch::default();
        let (hits, misses) = hs_cache.acquire(&trunks, Some(&metas), &[], 0, 2, &mut hidx, &mut hb);
        assert_eq!(hits, 0);
        assert_eq!(misses, 2, "identical Trunk ptr with different avail must allocate 2 distinct slots");
        assert_ne!(hidx[0], hidx[1]);
        hs_cache.release(&mut hb, true);

        // 4. Legacy non-arb guard rejects non-canonical-classic states cleanly.
        let legacy_eval = OrtLatticeEval {
            queue: Arc::new(Queue::default()),
            runners: Vec::new(),
            value_prior_tau: 0.0,
            prior_temp: 1.0,
            lview: true,
            lview_v2: true,
            arb_roster: false,
            arb_folded: false,
            arb_compact: false,
            per_side_necro: false,
            d_unit: D_UNIT_LEGACY,
            t0_cache: None,
            sparse_planes: SPARSE_PLANES,
            n_scalars: N_SCALARS,
            lv_slots: NET_SLOTS,
            bootstrap_match_equity: false,
            cache: None,
            t1_val_cache: None,
        };
        let err_val = match legacy_eval.both(&[], &[&r_asym]) {
            Err(e) => e,
            Ok(_) => panic!("expected legacy guard error for asym4"),
        };
        assert!(
            err_val.to_string().contains("non-canonical-classic"),
            "unexpected error: {err_val}"
        );
        let err_alt = match legacy_eval.both(&[], &[&r_alt]) {
            Err(e) => e,
            Ok(_) => panic!("expected legacy guard error for custom roster"),
        };
        assert!(
            err_alt.to_string().contains("non-canonical-classic"),
            "unexpected error: {err_alt}"
        );
        let req_asym = [ExpandReq {
            root: &r_asym,
            node: &r_asym,
            slots: &[],
            trunk: None,
        }];
        let err_exp = match legacy_eval.both(&req_asym, &[]) {
            Err(e) => e,
            Ok(_) => panic!("expected legacy guard error for expand req"),
        };
        assert!(
            err_exp.to_string().contains("non-canonical-classic"),
            "unexpected error: {err_exp}"
        );
        // Probe helper round-trip.
        assert_eq!(eval_arb_roster_opt(&legacy_eval), Some(false));
        set_probe_arb_roster(true);
        assert_eq!(PROBE_ARB_ROSTER.with(|c| c.take()), Some(true));

        // 5. Thread-local BATCH_POOL isolation: recycling an arb Batch then preparing
        // a legacy batch on the same thread (mixed arb24 vs gen532 eval) must clear `b.arb = None`.
        let mut polluted = Batch::default();
        polluted.arb = Some(ArbBatch::default());
        recycle_bundle(polluted, Outs::default());
        let pb_leg = prepare_batch_with_planes(
            &[],
            &[&r_classic],
            &[true],
            true,
            true,
            SPARSE_PLANES,
            N_SCALARS,
            NET_SLOTS,
            0.0,
            None,
        );
        assert!(
            pb_leg.batch.arb.is_none(),
            "legacy prepare_batch_with_planes must clear recycled Batch.arb"
        );
        recycle_bundle(pb_leg.batch, pb_leg.out);
    }

    #[test]
    fn arb_folded_sparse_kid_packing_matches_lview_move_deltas() {
        // Verify every `(cell, mv_dir)` pair across all `CELLS * 37` move slots + `EXILE_SLOT_ARB` (66)
        // against both `lview::net_slot_for(67, ...)` and `turn::{OFFSETS, move_dest_opt}`.
        assert_eq!(MOVE_SLOTS, N_OFFSETS);
        assert_eq!(MOVE_OFF, 3);
        assert_eq!(ARB_SPAWN_SLOT_START, 42);
        assert_eq!(ARB_SPAWN_SLOT_END, 66);
        assert_eq!(EXILE_SLOT_ARB, 66);

        for row in [0usize, 1, 7] {
            for cell in 0..CELLS {
                let x = (cell % MAPN) as i32;
                let y = (cell / MAPN) as i32;
                // 1. All 37 move offsets (`slot = 3..40`).
                for (mv_dir, &(dx, dy)) in OFFSETS.iter().enumerate() {
                    let slot = net_slot_for(NET_SLOTS_ARB, Stage::Moves, mv_dir as u8) as usize;
                    assert_eq!(slot, MOVE_OFF + mv_dir);
                    let (ks, ksrc, kdst, kmv, kspi, kspm) = pack_arb_folded_kid(row, cell, slot);
                    assert_eq!(ks, slot as i32);
                    assert_eq!(ksrc, (row * CELLS + cell) as i32);
                    let nx = x + i32::from(dx);
                    let ny = y + i32::from(dy);
                    let in_bounds = nx >= 0 && nx < MAPN as i32 && ny >= 0 && ny < MAPN as i32;
                    let opt = move_dest_opt(cell, mv_dir as u8);
                    assert_eq!(opt.is_some(), in_bounds);
                    if let Some(dst_cell) = opt {
                        assert_eq!(dst_cell, (ny * MAPN as i32 + nx) as usize);
                        assert_eq!(kdst, (row * CELLS + dst_cell) as i32);
                        assert_eq!(kmv, 0.25);
                    } else {
                        assert_eq!(kdst, ksrc);
                        assert_eq!(kmv, 0.0);
                    }
                    assert_eq!(kspi, (row * MAX_ROSTER_SLOTS) as i32);
                    assert_eq!(kspm, 0.0);
                }

                // 2. Exile slot (`slot = 66`): uses `mv_dir = 0` (`(0, 0)`), so `k_dst = k_src`, `k_mv_scale = 0.25`.
                let exile_slot = net_slot_for(NET_SLOTS_ARB, Stage::Moves, MOVE_EXILE) as usize;
                assert_eq!(exile_slot, EXILE_SLOT_ARB);
                let (ks, ksrc, kdst, kmv, kspi, kspm) = pack_arb_folded_kid(row, cell, exile_slot);
                assert_eq!(ks, 66);
                assert_eq!(ksrc, (row * CELLS + cell) as i32);
                assert_eq!(kdst, ksrc);
                assert_eq!(kmv, 0.25);
                assert_eq!(kspi, (row * MAX_ROSTER_SLOTS) as i32);
                assert_eq!(kspm, 0.0);

                // 3. Fates (`0..3`) and non-roster spawns (`40=skip, 41=Zombie`): neither move nor spawn gather.
                for slot in [0usize, 1, 2, 40, 41] {
                    let (ks, ksrc, kdst, kmv, kspi, kspm) = pack_arb_folded_kid(row, cell, slot);
                    assert_eq!(ks, slot as i32);
                    assert_eq!(ksrc, (row * CELLS + cell) as i32);
                    assert_eq!(kdst, ksrc);
                    assert_eq!(kmv, 0.0);
                    assert_eq!(kspi, (row * MAX_ROSTER_SLOTS) as i32);
                    assert_eq!(kspm, 0.0);
                }

                // 4. Roster spawn slots (`42..66` -> choices `2..26` -> roster slots `0..24`).
                for roster_slot in 0..MAX_ROSTER_SLOTS {
                    let slot =
                        net_slot_for(NET_SLOTS_ARB, Stage::Spawns, (roster_slot + 2) as u8) as usize;
                    assert_eq!(slot, 42 + roster_slot);
                    let (ks, ksrc, kdst, kmv, kspi, kspm) = pack_arb_folded_kid(row, cell, slot);
                    assert_eq!(ks, slot as i32);
                    assert_eq!(ksrc, (row * CELLS + cell) as i32);
                    assert_eq!(kdst, ksrc);
                    assert_eq!(kmv, 0.0);
                    assert_eq!(kspi, (row * MAX_ROSTER_SLOTS + roster_slot) as i32);
                    assert_eq!(kspm, 1.0);
                }
            }
        }

        // 5. Batch packing with multi-row offsets, padded dummy kids, 0-kid row, and single-row slice packing.
        let c0 = 0usize;
        let c1 = MAPN + 1;
        let move_e = OFFSETS.iter().position(|&d| d == (1, 0)).unwrap();
        let move_w = OFFSETS.iter().position(|&d| d == (-1, 0)).unwrap();
        let kids_flat = vec![
            (c0 * NET_SLOTS_ARB + MOVE_OFF + move_e) as i32,
            (c0 * NET_SLOTS_ARB + MOVE_OFF + move_w) as i32, // off-board west from x=0
            (c1 * NET_SLOTS_ARB + EXILE_SLOT_ARB) as i32,
            (c1 * NET_SLOTS_ARB + ARB_SPAWN_SLOT_START + 5) as i32,
        ];
        let b = Batch {
            kids_flat: kids_flat.clone(),
            kids_len: vec![2, 0, 2],
            slots: NET_SLOTS_ARB,
            ..Default::default()
        };
        let mut scratch = RunScratch::default();
        let (out_len, k1) = prepare_t2_folded_kids(&b, 0, 3, 0, 6, &mut scratch);
        assert_eq!(out_len, 6);
        assert_eq!(k1, 4);
        assert_eq!(
            scratch.k_slot,
            vec![(MOVE_OFF + move_e) as i32, (MOVE_OFF + move_w) as i32, 66, 47, 0, 0]
        );
        assert_eq!(
            scratch.k_src,
            vec![0, 0, (2 * CELLS + c1) as i32, (2 * CELLS + c1) as i32, 0, 0]
        );
        assert_eq!(
            scratch.k_dst,
            vec![1, 0, (2 * CELLS + c1) as i32, (2 * CELLS + c1) as i32, 0, 0]
        );
        assert_eq!(scratch.k_mv_scale, vec![0.25, 0.0, 0.25, 0.0, 0.0, 0.0]);
        assert_eq!(
            scratch.k_sp_idx,
            vec![0, 0, (2 * MAX_ROSTER_SLOTS) as i32, (2 * MAX_ROSTER_SLOTS + 5) as i32, 0, 0]
        );
        assert_eq!(scratch.k_sp_mask, vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

        // 0-kid chunk produces 1 zero dummy kid.
        let (zero_len, zk1) = prepare_t2_folded_kids(&b, 1, 2, 2, 0, &mut scratch);
        assert_eq!(zero_len, 1);
        assert_eq!(zk1, 2);
        assert_eq!(scratch.k_slot, vec![0]);
        assert_eq!(scratch.k_src, vec![0]);
        assert_eq!(scratch.k_dst, vec![0]);
        assert_eq!(scratch.k_mv_scale, vec![0.0]);
        assert_eq!(scratch.k_sp_idx, vec![0]);
        assert_eq!(scratch.k_sp_mask, vec![0.0]);

        // Single-row slice packing uses local row = 0.
        let sl_len = prepare_t2_folded_kids_slice(&kids_flat[2..4], 3, &mut scratch);
        assert_eq!(sl_len, 3);
        assert_eq!(scratch.k_slot, vec![66, 47, 0]);
        assert_eq!(scratch.k_src, vec![c1 as i32, c1 as i32, 0]);
        assert_eq!(scratch.k_dst, vec![c1 as i32, c1 as i32, 0]);
        assert_eq!(scratch.k_mv_scale, vec![0.25, 0.0, 0.0]);
        assert_eq!(scratch.k_sp_idx, vec![0, 5, 0]);
        assert_eq!(scratch.k_sp_mask, vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn arb_folded_meta_static_trt_profiles_caches_and_staging() {
        let dir = temp_dir().join(format!("minions_arb_folded_meta_{}", process_id()));
        let _ = remove_dir_all(&dir);
        let d_leg = dir.join("leg");
        let d_arb_v1 = dir.join("arb_v1");
        let d_folded = dir.join("arb_folded");
        let d_bad_no_arb = dir.join("bad_no_arb");
        let d_bad_chs = dir.join("bad_chs");
        for d in [&d_leg, &d_arb_v1, &d_folded, &d_bad_no_arb, &d_bad_chs] {
            create_dir_all(d).unwrap();
        }
        write_file(
            d_leg.join("lattice.json"),
            r#"{"c_trunk":128,"trunk_gather":true,"lview":true,"lview_v2":true,"n_scalars":22,"lv_slots":47}"#,
        )
        .unwrap();
        write_file(
            d_arb_v1.join("lattice.json"),
            r#"{"c_trunk":128,"trunk_gather":true,"arb_roster":true,"n_global_scalars":18,"lv_slots":67}"#,
        )
        .unwrap();
        write_file(
            d_folded.join("lattice.json"),
            r#"{"c_trunk":128,"trunk_gather":true,"arb_roster":true,"arb_folded":true,"c_hs":48,"d_unit_pad":16,"n_global_scalars":18,"lv_slots":67}"#,
        )
        .unwrap();
        write_file(
            d_bad_no_arb.join("lattice.json"),
            r#"{"c_trunk":128,"arb_folded":true,"c_hs":48}"#,
        )
        .unwrap();
        write_file(
            d_bad_chs.join("lattice.json"),
            r#"{"c_trunk":128,"arb_roster":true,"arb_folded":true,"c_hs":0}"#,
        )
        .unwrap();

        let m_leg = parse_model_meta(&d_leg).unwrap();
        assert!(!m_leg.arb_roster && !m_leg.arb_folded);
        assert_eq!(m_leg.c_hs, 128);

        let m_v1 = parse_model_meta(&d_arb_v1).unwrap();
        assert!(m_v1.arb_roster && !m_v1.arb_folded);
        assert_eq!(m_v1.c_hs, 128);

        let m_f = parse_model_meta(&d_folded).unwrap();
        assert!(m_f.arb_roster && m_f.arb_folded);
        assert_eq!(m_f.c_trunk, 128);
        assert_eq!(m_f.c_hs, 48);

        assert!(parse_model_meta(&d_bad_no_arb).is_err());
        assert!(parse_model_meta(&d_bad_chs).is_err());

        // Static TRT default & override semantics.
        assert!(!static_trt_on_with_env(false, None));
        assert!(static_trt_on_with_env(true, None));
        assert!(static_trt_on_with_env(false, Some("1")));
        assert!(static_trt_on_with_env(false, Some("true")));
        assert!(!static_trt_on_with_env(true, Some("0")));
        assert!(!static_trt_on_with_env(true, Some("FALSE")));
        assert_eq!(DEFAULT_CG_KIDS_ARB, 64);

        // Compact static bucket ladders vs dynamic ladders + dedup/sort.
        assert_eq!(
            default_cg_buckets("LATTICE_CG1", true),
            vec![64, 128, 192, 256]
        );
        assert_eq!(
            default_cg_buckets("LATTICE_CG2", true),
            vec![32, 64, 128, 192, 224, 256, 384]
        );
        assert_eq!(
            default_cg_buckets("LATTICE_CG2", false),
            vec![16, 32, 64, 96, 128, 256, 512]
        );
        assert_eq!(parse_bucket_list("256, 64, 64, 128, 0", true), vec![64, 128, 256]);

        // TRT cache filename isolation and `.trt_cache` suffix for prune_trt_caches.
        let c_v1 = trt_cache_name_with_folded(
            "tier2_cg_u4096",
            25,
            18,
            67,
            true,
            false,
            128,
            D_UNIT_LEGACY,
        );
        let c_f = trt_cache_name_with_folded(
            "tier2_cg_u4096",
            25,
            18,
            67,
            true,
            true,
            48,
            D_UNIT_LEGACY,
        );
        let c_st1 = trt_cache_name_with_folded(
            "tier1_st_b256",
            25,
            18,
            67,
            true,
            true,
            48,
            D_UNIT_LEGACY,
        );
        let c_st2 = trt_cache_name_with_folded(
            "tier2_st_u4096_b256_k64",
            25,
            18,
            67,
            true,
            true,
            48,
            D_UNIT_LEGACY,
        );
        assert_eq!(c_v1, "tier2_cg_u4096_arb_s18_k67.trt_cache");
        assert_eq!(c_f, "tier2_cg_u4096_arbf48_s18_k67.trt_cache");
        assert_eq!(c_st1, "tier1_st_b256_arbf48_s18_k67.trt_cache");
        assert_eq!(c_st2, "tier2_st_u4096_b256_k64_arbf48_s18_k67.trt_cache");
        assert_ne!(c_v1, c_f);

        // `trt_cache_has_engine` detects `.engine` files accurately.
        let cache_empty = dir.join("c_empty.trt_cache");
        let cache_warm = dir.join("c_warm.trt_cache");
        create_dir_all(&cache_empty).unwrap();
        create_dir_all(&cache_warm).unwrap();
        assert!(!trt_cache_has_engine(&cache_empty));
        write_file(cache_warm.join("TensorrtExecutionProvider_TRTKernel_0.engine"), b"x").unwrap();
        assert!(trt_cache_has_engine(&cache_warm));

        // Exact 17-input profile string for `Tier2ExportArbFolded`.
        let prof = tier2_profile_str_arb_folded(256, 256 * 64, 4096, 48, N_GLOBAL_SCALARS_S18);
        let expected_inputs = [
            format!("yh_base:4096x48x{MAPN}x{MAPN}"),
            "ufinal48:4096x27x48".to_string(),
            "ureinf48:4096x48x48".to_string(),
            "utbl16:4096x24x16".to_string(),
            "uslot_fc:4096x24x32".to_string(),
            "ustat_b:4096x24x2".to_string(),
            "hidx:256".to_string(),
            format!("nfinal:256x{CELLS}"),
            format!("nflags:256x{CELLS}"),
            "nreinf:256x24x2".to_string(),
            "nscal:256x18".to_string(),
            "k_slot:16384".to_string(),
            "k_src:16384".to_string(),
            "k_dst:16384".to_string(),
            "k_mv_scale:16384".to_string(),
            "k_sp_idx:16384".to_string(),
            "k_sp_mask:16384".to_string(),
        ];
        assert_eq!(prof, expected_inputs.join(","));

        // `deserialize_indexed_parallel` preserves exact index order.
        let (s1, s2) = deserialize_indexed_parallel(
            4,
            &|i| Ok::<usize, Error>(100 + i),
            6,
            &|j| Ok(200 + j),
            4,
        )
        .unwrap();
        assert_eq!(s1, vec![100, 101, 102, 103]);
        assert_eq!(s2, vec![200, 201, 202, 203, 204, 205]);

        // Folded unique-turn staging (`materialize_t2_arb_folded_meta`) + dedup (`prepare_t2_range_indices_arb`).
        let c_hs = 48usize;
        let tr0: Trunk = Arc::from(vec![f16::from_f32(1.0); c_hs * CELLS]);
        let tr1: Trunk = Arc::from(vec![f16::from_f32(2.0); c_hs * CELLS]);
        let mk_meta = |tag: f32, hash: u64| -> Arc<ArbTurnMeta> {
            Arc::new(ArbTurnMeta {
                unfolded: None,
                t0: Arc::new(T0Out {
                    ctx: [0.0; T0_CTX_DIM],
                    slot: [[0.0; T0_SLOT_DIM]; MAX_ROSTER_SLOTS],
                    rtbl_flat: vec![0.0; MAX_ROSTER_SLOTS * D_UNIT].into_boxed_slice(),
                    rnecro_flat: vec![0.0; 2 * D_UNIT].into_boxed_slice(),
                    folded: Some(T0Folded {
                        final48: vec![f16::from_f32(tag); ARB_FINAL_LUT_ROWS * c_hs],
                        reinf48: vec![f16::from_f32(tag + 1.0); ARB_REINF_LUT_ROWS * c_hs],
                        tbl16: vec![f16::from_f32(tag + 2.0); MAX_ROSTER_SLOTS * D_UNIT_PAD],
                        slot_fc: vec![f16::from_f32(tag + 3.0); MAX_ROSTER_SLOTS * T0_SLOT_DIM],
                        stat_b: vec![f16::from_f32(tag + 4.0); MAX_ROSTER_SLOTS * 2],
                        packed: Vec::new(),
                    }),
                }),
                roster_hash64: hash,
                avail: [CLASSIC_AVAIL; 2],
                necros: [NECRO_BASIC; 2],
            })
        };
        let m0 = mk_meta(10.0, 1);
        let m1 = mk_meta(20.0, 2);
        let arb = ArbBatch {
            turn_meta: vec![Arc::clone(&m0), Arc::clone(&m1), Arc::clone(&m0)],
            ..Default::default()
        };
        let batch = Batch {
            trunk: vec![
                TrunkSrc::Given(Arc::clone(&tr0)),
                TrunkSrc::Given(Arc::clone(&tr1)),
                TrunkSrc::Given(Arc::clone(&tr0)),
            ],
            kids_flat: vec![
                EXILE_SLOT_ARB as i32,
                (ARB_SPAWN_SLOT_START + 3) as i32,
                MOVE_OFF as i32,
            ],
            kids_len: vec![1, 1, 1],
            slots: NET_SLOTS_ARB,
            arb: Some(ArbBatch::default()),
            ..Default::default()
        };
        // Attach real `arb` to `batch` so `batch_trunk_key` sees the distinct `turn_meta`.
        let batch = Batch {
            arb: Some(arb),
            ..batch
        };
        let mut scratch = RunScratch::default();
        let (nh, t, k1) = prepare_t2_range_indices_arb(&batch, 0, 3, 0, true, &mut scratch);
        assert_eq!((nh, t, k1), (2, 3, 3));
        assert_eq!(scratch.hidx, vec![0, 1, 0]);
        assert_eq!(scratch.k_slot, vec![66, 45, 3]);
        assert_eq!(scratch.k_mv_scale, vec![0.25, 0.0, 0.25]);
        assert_eq!(scratch.k_sp_mask, vec![0.0, 1.0, 0.0]);
        materialize_t2_arb_folded_meta(batch.arb.as_ref().unwrap(), c_hs, &mut scratch).unwrap();
        assert_eq!(scratch.arb_ufinal48.len(), 2 * ARB_FINAL_LUT_ROWS * c_hs);
        assert_eq!(scratch.arb_ureinf48.len(), 2 * ARB_REINF_LUT_ROWS * c_hs);
        assert_eq!(scratch.arb_utbl16.len(), 2 * MAX_ROSTER_SLOTS * D_UNIT_PAD);
        assert_eq!(scratch.arb_uslot_fc.len(), 2 * MAX_ROSTER_SLOTS * T0_SLOT_DIM);
        assert_eq!(scratch.arb_ustat_b.len(), 2 * MAX_ROSTER_SLOTS * 2);
        assert_eq!(scratch.arb_ufinal48[0], f16::from_f32(10.0));
        assert_eq!(
            scratch.arb_ufinal48[ARB_FINAL_LUT_ROWS * c_hs],
            f16::from_f32(20.0)
        );
        assert_eq!(scratch.arb_ustat_b[0], f16::from_f32(14.0));
        assert_eq!(
            scratch.arb_ustat_b[MAX_ROSTER_SLOTS * 2],
            f16::from_f32(24.0)
        );

        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn t1_int8_meta_cache_and_cuda_sync_flags() {
        // 1. parse_cuda_sync_flags: default spin (None), blocking (0x04), yield (0x02).
        assert_eq!(parse_cuda_sync_flags(None), None);
        assert_eq!(parse_cuda_sync_flags(Some("")), None);
        assert_eq!(parse_cuda_sync_flags(Some("spin")), None);
        assert_eq!(parse_cuda_sync_flags(Some("SPIN")), None);
        assert_eq!(
            parse_cuda_sync_flags(Some("blocking")),
            Some(CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC)
        );
        assert_eq!(
            parse_cuda_sync_flags(Some(" Blocking ")),
            Some(CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC)
        );
        assert_eq!(
            parse_cuda_sync_flags(Some("yield")),
            Some(CUDA_DEVICE_SCHEDULE_YIELD)
        );
        assert_eq!(
            parse_cuda_sync_flags(Some(" YIELD ")),
            Some(CUDA_DEVICE_SCHEDULE_YIELD)
        );
        assert_eq!(parse_cuda_sync_flags(Some("unknown")), None);

        // 2. t1_int8_enabled_with_env kill-switch behavior.
        assert!(!t1_int8_enabled_with_env(false, None));
        assert!(!t1_int8_enabled_with_env(false, Some("1")));
        assert!(t1_int8_enabled_with_env(true, None));
        assert!(t1_int8_enabled_with_env(true, Some("1")));
        assert!(!t1_int8_enabled_with_env(true, Some("0")));
        assert!(!t1_int8_enabled_with_env(true, Some(" 0 ")));
        assert!(!t1_int8_enabled_with_env(true, Some("false")));
        assert!(!t1_int8_enabled_with_env(true, Some("FALSE")));

        // 3. parse_model_meta reads t1_int8 from lattice.json with meta.json fallback.
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = temp_dir().join(format!("lattice_ort_t1_int8_{}_{stamp}", process_id()));
        let d_def = root.join("def");
        let d_lat = root.join("lat");
        let d_meta = root.join("meta");
        for d in [&d_def, &d_lat, &d_meta] {
            create_dir_all(d).unwrap();
        }
        write_file(
            d_def.join("lattice.json"),
            r#"{"c_trunk": 96, "trunk_gather": true, "arb_roster": true, "arb_folded": true, "c_hs": 48}"#,
        )
        .unwrap();
        write_file(
            d_lat.join("lattice.json"),
            r#"{"c_trunk": 96, "trunk_gather": true, "arb_roster": true, "arb_folded": true, "c_hs": 48, "t1_int8": true}"#,
        )
        .unwrap();
        write_file(
            d_meta.join("lattice.json"),
            r#"{"c_trunk": 96, "trunk_gather": true, "arb_roster": true, "arb_folded": true, "c_hs": 48}"#,
        )
        .unwrap();
        write_file(d_meta.join("meta.json"), r#"{"t1_int8": true}"#).unwrap();

        assert!(!parse_model_meta(&d_def).unwrap().t1_int8);
        assert!(parse_model_meta(&d_lat).unwrap().t1_int8);
        assert!(parse_model_meta(&d_meta).unwrap().t1_int8);

        // 4. _i8 cache name isolates tier1 INT8 from FP16 and keeps `.trt_cache` suffix.
        let i8_name = trt_cache_name_with_folded(
            "tier1_st_b256_i8",
            SPARSE_PLANES,
            N_GLOBAL_SCALARS_S18,
            NET_SLOTS_ARB_K67,
            true,
            true,
            48,
            D_UNIT_LEGACY,
        );
        assert_eq!(i8_name, "tier1_st_b256_i8_arbf48_s18_k67.trt_cache");
        assert!(i8_name.ends_with(".trt_cache"));

        let _ = remove_dir_all(&root);
    }

    #[test]
    fn slot_run_end_and_slab_layouts_and_packing() {
        // 1. Contiguous-slot run coalescing for HsCache miss uploads.
        let ups = [(2, 10), (3, 11), (4, 12), (9, 13), (15, 14), (16, 15)];
        assert_eq!(Graphs::slot_run_end(&ups, 0), 3);
        assert_eq!(Graphs::slot_run_end(&ups, 3), 4);
        assert_eq!(Graphs::slot_run_end(&ups, 4), 6);

        let check_non_overlapping = |mut ranges: Vec<(usize, usize)>, total: usize| {
            assert_eq!(total % SLAB_ALIGN, 0);
            ranges.sort_by_key(|&(start, _)| start);
            let mut prev_end = 0usize;
            for (start, len) in ranges {
                assert_eq!(start % SLAB_ALIGN, 0, "offset {start} not 256B aligned");
                assert!(
                    start >= prev_end,
                    "overlap: start {start} < prev_end {prev_end}"
                );
                assert!(
                    start + len <= total,
                    "range [{start}..{}) exceeds total {total}",
                    start + len
                );
                prev_end = start + len;
            }
        };

        // 2. T1 arb + legacy slab layouts.
        let (b1, c) = (256usize, 48usize);
        let (o1_arb, in1_arb, out1_arb) =
            t1_slab_layout(b1, c, N_GLOBAL_SCALARS, true, D_UNIT, true);
        check_non_overlapping(
            vec![
                (o1_arb.rboard, b1 * CELLS * size_of::<i32>()),
                (o1_arb.rterr, b1 * CELLS * size_of::<i32>()),
                (o1_arb.rscal, b1 * N_GLOBAL_SCALARS * size_of::<f32>()),
                (o1_arb.rreinf, b1 * MAX_ROSTER_SLOTS * 2 * size_of::<f32>()),
                (
                    o1_arb.rtbl,
                    b1 * MAX_ROSTER_SLOTS * D_UNIT * size_of::<f32>(),
                ),
                (o1_arb.rt0_ctx, b1 * T0_CTX_DIM * size_of::<f32>()),
                (o1_arb.rnecro, b1 * 2 * D_UNIT * size_of::<f32>()),
            ],
            in1_arb,
        );
        assert_eq!(o1_arb.v1, 0);
        check_non_overlapping(
            vec![
                (o1_arb.v1, b1 * size_of::<f32>()),
                (o1_arb.h, b1 * c * CELLS * size_of::<f16>()),
            ],
            out1_arb,
        );

        let (o1_leg, in1_leg, out1_leg) =
            t1_slab_layout(b1, c, N_SCALARS, false, D_UNIT_LEGACY, false);
        check_non_overlapping(
            vec![
                (o1_leg.ridx, b1 * MAX_ACTIVE * size_of::<i32>()),
                (o1_leg.rscal, b1 * N_SCALARS * size_of::<f32>()),
            ],
            in1_leg,
        );
        check_non_overlapping(
            vec![
                (o1_leg.v1, b1 * size_of::<f32>()),
                (o1_leg.h, b1 * c * CELLS * size_of::<f16>()),
            ],
            out1_leg,
        );

        // 3. T2 arb_folded slab layout (with and without energy) + exact tail zeroing/padding.
        let (b2, t2) = (64usize, 64 * 64);
        for has_energy in [true, false] {
            let (o2, in2, out2) = t2_slab_layout(b2, t2, N_GLOBAL_SCALARS, true, true, has_energy);
            check_non_overlapping(
                vec![
                    (o2.hidx, b2 * size_of::<i32>()),
                    (o2.nfinal, b2 * CELLS * size_of::<i32>()),
                    (o2.nflags, b2 * CELLS * size_of::<i32>()),
                    (o2.nreinf, b2 * MAX_ROSTER_SLOTS * 2 * size_of::<f32>()),
                    (o2.nscal, b2 * N_GLOBAL_SCALARS * size_of::<f32>()),
                    (o2.k_slot, t2 * size_of::<i32>()),
                    (o2.k_src, t2 * size_of::<i32>()),
                    (o2.k_dst, t2 * size_of::<i32>()),
                    (o2.k_mv_scale, t2 * size_of::<f32>()),
                    (o2.k_sp_idx, t2 * size_of::<i32>()),
                    (o2.k_sp_mask, t2 * size_of::<f32>()),
                ],
                in2,
            );
            assert_eq!(o2.v2, 0);
            let mut out_ranges = vec![
                (o2.v2, b2 * size_of::<f32>()),
                (o2.logit, t2 * size_of::<f32>()),
                (o2.value, t2 * size_of::<f32>()),
            ];
            if has_energy {
                let en_off = o2.energy.expect("energy offset present");
                assert!(en_off < o2.logit);
                out_ranges.push((en_off, b2 * size_of::<f32>()));
            } else {
                assert!(o2.energy.is_none());
            }
            assert!(o2.logit < o2.value);
            check_non_overlapping(out_ranges, out2);

            // Pack partial batch into dirty slab buffer and verify live data + tail padding.
            let mut raw = vec![0xABAB_ABABu32; (in2 + SLAB_ALIGN) / size_of::<u32>()];
            let base_raw = raw.as_mut_ptr() as usize;
            let base = align_up(base_raw, SLAB_ALIGN) as *mut u8;
            let hidx = [7i32, 11, 13];
            let k_slot = [1i32, 2, 3, 4, 5];
            let k_mv = [0.25f32, 0.0, 0.25, 0.0, 0.25];
            // SAFETY: `base` is 256B-aligned with at least `in2` writable bytes.
            unsafe {
                pack_slab_i32_tail(base, o2.hidx, &hidx, b2, hidx[0]);
                pack_slab_zero_tail(base, o2.k_slot, &k_slot, t2);
                pack_slab_zero_tail(base, o2.k_mv_scale, &k_mv, t2);
                let got_hidx = from_raw_parts(base.add(o2.hidx) as *const i32, b2);
                assert_eq!(&got_hidx[..3], &hidx);
                assert!(got_hidx[3..].iter().all(|&x| x == 7));
                let got_kslot = from_raw_parts(base.add(o2.k_slot) as *const i32, t2);
                assert_eq!(&got_kslot[..5], &k_slot);
                assert!(got_kslot[5..].iter().all(|&x| x == 0));
                let got_kmv = from_raw_parts(base.add(o2.k_mv_scale) as *const f32, t2);
                assert_eq!(&got_kmv[..5], &k_mv);
                assert!(got_kmv[5..].iter().all(|&x| x.to_bits() == 0));
            }
        }
    }

    #[test]
    fn packed_kid_direct_to_slab_bit_exact_all_slots() {
        // 1. Exhaustive bit-exact verification across ALL `CELLS * NET_SLOTS_ARB` slots and multiple rows.
        for row in [0usize, 1, 7, 255] {
            for cell in 0..CELLS {
                for slot in 0..NET_SLOTS_ARB {
                    let want = pack_arb_folded_kid(row, cell, slot);
                    let pk = PackedKid::pack(cell, slot);
                    let got = pk.unpack(row);
                    assert_eq!(got.0, want.0, "k_slot mismatch row={row} cell={cell} slot={slot}");
                    assert_eq!(got.1, want.1, "k_src mismatch row={row} cell={cell} slot={slot}");
                    assert_eq!(got.2, want.2, "k_dst mismatch row={row} cell={cell} slot={slot}");
                    assert_eq!(
                        got.3.to_bits(),
                        want.3.to_bits(),
                        "k_mv_scale mismatch row={row} cell={cell} slot={slot}"
                    );
                    assert_eq!(got.4, want.4, "k_sp_idx mismatch row={row} cell={cell} slot={slot}");
                    assert_eq!(
                        got.5.to_bits(),
                        want.5.to_bits(),
                        "k_sp_mask mismatch row={row} cell={cell} slot={slot}"
                    );
                    // Also check `from_flat` round-trip.
                    assert_eq!(
                        PackedKid::from_flat((cell * NET_SLOTS_ARB + slot) as i32, NET_SLOTS_ARB),
                        pk
                    );
                }
            }
        }

        // 2. Direct-to-slab packing (`pack_folded_kids_to_slab` + `pack_slab_u8_to_*_tail`)
        //    produces 100% bit-exact bytes in a 256B-aligned slab vs `prepare_t2_folded_kids`
        //    + `pack_slab_zero_tail` across multi-row batches, 0-kid rows, single-row split, and tails.
        let mut all_packed = Vec::with_capacity(CELLS * NET_SLOTS_ARB);
        let mut all_flat = Vec::with_capacity(CELLS * NET_SLOTS_ARB);
        for cell in 0..CELLS {
            for slot in 0..NET_SLOTS_ARB {
                all_packed.push(PackedKid::pack(cell, slot));
                all_flat.push((cell * NET_SLOTS_ARB + slot) as i32);
            }
        }
        // Distribute all `CELLS * NET_SLOTS_ARB` kids across rows (including an empty 0-kid row).
        let mut kids_len = Vec::new();
        let mut rem = all_packed.len();
        let mut r_idx = 0usize;
        while rem > 0 {
            if r_idx == 2 {
                kids_len.push(0u32);
            } else {
                let take = rem.min(137);
                kids_len.push(take as u32);
                rem -= take;
            }
            r_idx += 1;
        }
        let n_rows = kids_len.len();
        let cap_rows = n_rows + 3;
        let cap_t = all_packed.len() + 19;
        let (offs, in_bytes, _) =
            t2_slab_layout(cap_rows, cap_t, N_GLOBAL_SCALARS, true, true, true);

        let nfinal_u8: Vec<u8> = (0..n_rows * CELLS).map(|i| (i % 27) as u8).collect();
        let nflags_u8: Vec<u8> = (0..n_rows * CELLS).map(|i| (i % 32) as u8).collect();
        let nreinf_u8: Vec<u8> = (0..n_rows * MAX_ROSTER_SLOTS * 2)
            .map(|i| (i % 9) as u8)
            .collect();
        let nfinal_i32: Vec<i32> = nfinal_u8.iter().map(|&x| i32::from(x)).collect();
        let nflags_i32: Vec<i32> = nflags_u8.iter().map(|&x| i32::from(x)).collect();
        let nreinf_f32: Vec<f32> = nreinf_u8.iter().map(|&x| f32::from(x)).collect();
        let hidx: Vec<i32> = (0..n_rows as i32).collect();
        let nscal: Vec<f32> = (0..n_rows * N_GLOBAL_SCALARS)
            .map(|i| (i as f32) * 0.125)
            .collect();

        let b_packed = Batch {
            kids_len: kids_len.clone(),
            slots: NET_SLOTS_ARB,
            arb: Some(ArbBatch {
                packed_kids: all_packed.clone(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let b_flat = Batch {
            kids_flat: all_flat.clone(),
            kids_len: kids_len.clone(),
            slots: NET_SLOTS_ARB,
            ..Default::default()
        };

        // Reference slab packed via `prepare_t2_folded_kids` (from `kids_flat`) + `pack_slab_zero_tail`.
        let mut scratch = RunScratch::default();
        let (out_len, k1) = prepare_t2_folded_kids(&b_flat, 0, n_rows, 0, 0, &mut scratch);
        assert_eq!(out_len, all_flat.len());
        assert_eq!(k1, all_flat.len());

        // Allocate 256B-aligned buffers (sentinel-filled with 0xA5 so every tail zero is verified!).
        let mut ref_backing = vec![0xA5u8; in_bytes + 256];
        let mut got_backing = vec![0xA5u8; in_bytes + 256];
        let ref_align = (256 - (ref_backing.as_ptr() as usize % 256)) % 256;
        let got_align = (256 - (got_backing.as_ptr() as usize % 256)) % 256;
        let ref_base = unsafe { ref_backing.as_mut_ptr().add(ref_align) };
        let got_base = unsafe { got_backing.as_mut_ptr().add(got_align) };

        // SAFETY: both pointers are 256B-aligned with `in_bytes` writable bytes.
        unsafe {
            pack_slab_i32_tail(ref_base, offs.hidx, &hidx, cap_rows, hidx[0]);
            pack_slab_zero_tail(ref_base, offs.nfinal, &nfinal_i32, cap_rows * CELLS);
            pack_slab_zero_tail(ref_base, offs.nflags, &nflags_i32, cap_rows * CELLS);
            pack_slab_zero_tail(
                ref_base,
                offs.nreinf,
                &nreinf_f32,
                cap_rows * MAX_ROSTER_SLOTS * 2,
            );
            pack_slab_zero_tail(ref_base, offs.nscal, &nscal, cap_rows * N_GLOBAL_SCALARS);
            pack_slab_zero_tail(ref_base, offs.k_slot, &scratch.k_slot, cap_t);
            pack_slab_zero_tail(ref_base, offs.k_src, &scratch.k_src, cap_t);
            pack_slab_zero_tail(ref_base, offs.k_dst, &scratch.k_dst, cap_t);
            pack_slab_zero_tail(ref_base, offs.k_mv_scale, &scratch.k_mv_scale, cap_t);
            pack_slab_zero_tail(ref_base, offs.k_sp_idx, &scratch.k_sp_idx, cap_t);
            pack_slab_zero_tail(ref_base, offs.k_sp_mask, &scratch.k_sp_mask, cap_t);

            pack_slab_i32_tail(got_base, offs.hidx, &hidx, cap_rows, hidx[0]);
            pack_slab_u8_to_i32_tail(got_base, offs.nfinal, &nfinal_u8, cap_rows * CELLS);
            pack_slab_u8_to_i32_tail(got_base, offs.nflags, &nflags_u8, cap_rows * CELLS);
            pack_slab_u8_to_f32_tail(
                got_base,
                offs.nreinf,
                &nreinf_u8,
                cap_rows * MAX_ROSTER_SLOTS * 2,
            );
            pack_slab_zero_tail(got_base, offs.nscal, &nscal, cap_rows * N_GLOBAL_SCALARS);
            pack_folded_kids_to_slab(
                got_base,
                &offs,
                cap_t,
                FoldedKidsSrc::from_batch_rows(&b_packed, 0, n_rows, 0),
            );
        }
        assert_eq!(
            &got_backing[got_align..got_align + in_bytes],
            &ref_backing[ref_align..ref_align + in_bytes],
            "direct-to-slab PackedKid + u8-widen bytes must be 100% bit-exact"
        );

        // 3. Single-row split slice and 0-kid chunk direct-to-slab parity.
        let (offs_sr, sr_bytes, _) = t2_slab_layout(1, 32, N_GLOBAL_SCALARS, true, true, true);
        let mut sr_ref = vec![0x5Au8; sr_bytes + 256];
        let mut sr_got = vec![0x5Au8; sr_bytes + 256];
        let sr_ra = (256 - (sr_ref.as_ptr() as usize % 256)) % 256;
        let sr_ga = (256 - (sr_got.as_ptr() as usize % 256)) % 256;
        let sr_rb = unsafe { sr_ref.as_mut_ptr().add(sr_ra) };
        let sr_gb = unsafe { sr_got.as_mut_ptr().add(sr_ga) };

        let _ = prepare_t2_folded_kids_slice(&all_flat[100..121], 0, &mut scratch);
        unsafe {
            pack_slab_zero_tail(sr_rb, offs_sr.k_slot, &scratch.k_slot, 32);
            pack_slab_zero_tail(sr_rb, offs_sr.k_src, &scratch.k_src, 32);
            pack_slab_zero_tail(sr_rb, offs_sr.k_dst, &scratch.k_dst, 32);
            pack_slab_zero_tail(sr_rb, offs_sr.k_mv_scale, &scratch.k_mv_scale, 32);
            pack_slab_zero_tail(sr_rb, offs_sr.k_sp_idx, &scratch.k_sp_idx, 32);
            pack_slab_zero_tail(sr_rb, offs_sr.k_sp_mask, &scratch.k_sp_mask, 32);

            pack_folded_kids_to_slab(
                sr_gb,
                &offs_sr,
                32,
                FoldedKidsSrc::from_batch_single_row(&b_packed, 100, 121),
            );
        }
        for (off, bytes) in [
            (offs_sr.k_slot, 32 * size_of::<i32>()),
            (offs_sr.k_src, 32 * size_of::<i32>()),
            (offs_sr.k_dst, 32 * size_of::<i32>()),
            (offs_sr.k_mv_scale, 32 * size_of::<f32>()),
            (offs_sr.k_sp_idx, 32 * size_of::<i32>()),
            (offs_sr.k_sp_mask, 32 * size_of::<f32>()),
        ] {
            assert_eq!(
                &sr_got[sr_ga + off..sr_ga + off + bytes],
                &sr_ref[sr_ra + off..sr_ra + off + bytes]
            );
        }

        // Empty 0-kid row fills all `cap_t` kid slots with zero.
        unsafe {
            pack_folded_kids_to_slab(
                sr_gb,
                &offs_sr,
                32,
                FoldedKidsSrc::from_batch_rows(&b_packed, 2, 3, 274),
            );
        }
        for (off, bytes) in [
            (offs_sr.k_slot, 32 * size_of::<i32>()),
            (offs_sr.k_src, 32 * size_of::<i32>()),
            (offs_sr.k_dst, 32 * size_of::<i32>()),
            (offs_sr.k_mv_scale, 32 * size_of::<f32>()),
            (offs_sr.k_sp_idx, 32 * size_of::<i32>()),
            (offs_sr.k_sp_mask, 32 * size_of::<f32>()),
        ] {
            assert!(
                sr_got[sr_ga + off..sr_ga + off + bytes]
                    .iter()
                    .all(|&b| b == 0),
                "0-kid chunk must zero-fill all kid buffers"
            );
        }
    }

    #[test]
    fn shared_batch_out_arb_merge_split_and_single_job_zero_copy() {
        BATCH_POOL.with(|p| p.borrow_mut().clear());
        let mk_t0 = |tag: f32| -> Arc<T0Out> {
            let mut rtbl_flat = vec![0.0f32; MAX_ROSTER_SLOTS * D_UNIT];
            for (i, x) in rtbl_flat.iter_mut().enumerate() {
                *x = tag + (i as f32) * 0.01;
            }
            let mut ctx = [0.0f32; T0_CTX_DIM];
            for (i, x) in ctx.iter_mut().enumerate() {
                *x = tag - (i as f32) * 0.1;
            }
            Arc::new(T0Out {
                ctx,
                slot: [[tag; T0_SLOT_DIM]; MAX_ROSTER_SLOTS],
                rtbl_flat: rtbl_flat.into_boxed_slice(),
                rnecro_flat: vec![tag; 2 * D_UNIT].into_boxed_slice(),
                folded: None,
            })
        };
        let t0_a = mk_t0(1.0);
        let t0_b = mk_t0(2.0);
        let tr0: Trunk = vec![f16::from_f32(1.5); 8].into();
        let tr1: Trunk = vec![f16::from_f32(2.5); 8].into();

        // Build 2 arb_folded jobs (with both trunk-needed and value-only T1 rows + packed_kids T2 rows).
        let mk_arb_job = |t0: &Arc<T0Out>, base_val: u8, pk_start: usize| -> (Job, Arc<ReplySlot>) {
            let mut b = Batch::default();
            b.n1 = 2;
            b.n1_val_only = 1;
            b.n_scalars = N_GLOBAL_SCALARS;
            b.slots = NET_SLOTS_ARB;
            b.rscal.extend(repeat_n(base_val as f32, 2 * N_GLOBAL_SCALARS));
            b.nscal.extend(repeat_n((base_val + 10) as f32, N_GLOBAL_SCALARS));
            b.trunk.push(TrunkSrc::Row(0));
            b.kids_len.push(3);
            let mut arb = ArbBatch::default();
            arb.rboard.extend(repeat_n(base_val, 2 * CELLS));
            arb.rterr.extend(repeat_n(base_val + 1, 2 * CELLS));
            arb.rreinf
                .extend(repeat_n(base_val + 2, 2 * MAX_ROSTER_SLOTS * 2));
            arb.t1_t0.push(Arc::clone(t0));
            arb.t1_t0.push(Arc::clone(t0));
            arb.turn_meta.push(Arc::new(ArbTurnMeta {
                unfolded: None,
                t0: Arc::clone(t0),
                roster_hash64: u64::from(base_val),
                avail: [CLASSIC_AVAIL; 2],
                necros: [NECRO_BASIC; 2],
            }));
            arb.nfinal.extend(repeat_n(base_val + 3, CELLS));
            arb.nflags.extend(repeat_n(base_val + 4, CELLS));
            arb.nreinf
                .extend(repeat_n(base_val + 5, MAX_ROSTER_SLOTS * 2));
            for i in 0..3 {
                arb.packed_kids
                    .push(PackedKid::pack(pk_start + i, MOVE_OFF + i));
            }
            b.arb = Some(arb);
            let (tx, sl) = ReplySlot::new();
            (
                Job {
                    batch: b,
                    out: Outs::default(),
                    tx,
                    enqueued_at: Instant::now(),
                },
                sl,
            )
        };

        let (j0, sl0) = mk_arb_job(&t0_a, 1, 0);
        let (j1, sl1) = mk_arb_job(&t0_b, 2, 5);
        let mut jobs = vec![j0, j1];
        let mut sizes = Vec::new();
        let mut txs = Vec::new();
        let mut recycled = Vec::new();
        let mut all = Batch::default();
        merge_jobs(&mut jobs, &mut sizes, &mut txs, &mut recycled, &mut all);

        assert_eq!(all.n1, 4);
        assert_eq!(all.n1_trunks(), 2);
        assert_eq!(all.n1_val_only, 2);
        assert_eq!(all.total_kids(), 6);
        let arb_all = all.arb.as_ref().unwrap();
        assert_eq!(arb_all.packed_kids.len(), 6);
        assert_eq!(arb_all.t1_t0.len(), 4);
        assert!(all.kids_flat.is_empty());

        // Verify `pack_slab_t1_rtbl_tail` + `pack_slab_t1_ctx_tail` + `pack_slab_t1_rnecro_tail` match `flatten_t1_t0`.
        let (o1, b1_bytes, _) = t1_slab_layout(6, 48, N_GLOBAL_SCALARS, true, D_UNIT, true);
        let mut t1_slab = vec![0xCCu8; b1_bytes + 256];
        let a1 = (256 - (t1_slab.as_ptr() as usize % 256)) % 256;
        let p1 = unsafe { t1_slab.as_mut_ptr().add(a1) };
        let mut scratch = RunScratch::default();
        flatten_t1_t0(
            &arb_all.t1_t0,
            D_UNIT,
            true,
            &mut scratch.widen_f32_b,
            &mut scratch.widen_f32_c,
            &mut scratch.widen_f32_d,
        );
        unsafe {
            pack_slab_t1_rtbl_tail(p1, o1.rtbl, &arb_all.t1_t0, 6, D_UNIT);
            pack_slab_t1_ctx_tail(p1, o1.rt0_ctx, &arb_all.t1_t0, 6);
            pack_slab_t1_rnecro_tail(p1, o1.rnecro, &arb_all.t1_t0, 6, D_UNIT);
            let got_rtbl = from_raw_parts(
                p1.add(o1.rtbl) as *const f32,
                6 * MAX_ROSTER_SLOTS * D_UNIT,
            );
            let got_ctx = from_raw_parts(p1.add(o1.rt0_ctx) as *const f32, 6 * T0_CTX_DIM);
            let got_necro = from_raw_parts(p1.add(o1.rnecro) as *const f32, 6 * 2 * D_UNIT);
            assert_eq!(&got_rtbl[..scratch.widen_f32_b.len()], &scratch.widen_f32_b);
            assert!(got_rtbl[scratch.widen_f32_b.len()..].iter().all(|&x| x == 0.0));
            assert_eq!(&got_ctx[..scratch.widen_f32_c.len()], &scratch.widen_f32_c);
            assert!(got_ctx[scratch.widen_f32_c.len()..].iter().all(|&x| x == 0.0));
            assert_eq!(&got_necro[..scratch.widen_f32_d.len()], &scratch.widen_f32_d);
            assert!(got_necro[scratch.widen_f32_d.len()..].iter().all(|&x| x == 0.0));
        }

        // Populate synthetic runner outputs and run zero-copy `split_outputs`.
        scratch.out_v1 = vec![10.0, 20.0, 11.0, 21.0];
        scratch.out_h = vec![tr0.clone(), tr1.clone()];
        scratch.out_logit = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        scratch.out_value = vec![1.1, 1.2, 1.3, 2.1, 2.2, 2.3];
        scratch.out_v2 = vec![-0.5, 0.75];
        scratch.out_energy = vec![3.0, 4.0];

        split_outputs(&all, &mut scratch, &sizes, &mut txs, &mut recycled);
        assert!(scratch.out_pool.lock().unwrap().is_empty());

        let o0 = sl0.recv().unwrap();
        let o1_out = sl1.recv().unwrap();
        let (e0, v0) = unpack(o0, 1, 1, &[Some(0)], &[0.0, 0.0], &[0], &[1], 0.0, 1.0);
        // Pool still empty because `o1_out` still holds the second Arc to `SharedOutLease`.
        assert!(scratch.out_pool.lock().unwrap().is_empty());
        let (e1, v1) = unpack(o1_out, 1, 1, &[Some(0)], &[0.0, 0.0], &[0], &[1], 0.0, 1.0);
        // Once both workers unpack and drop `SharedOutSlice`, buffer returns to `out_pool`!
        assert_eq!(scratch.out_pool.lock().unwrap().len(), 1);

        assert_eq!(e0[0].logits, [0.1, 0.2, 0.3]);
        assert_eq!(e0[0].values, [1.1, 1.2, 1.3]);
        assert_eq!(e0[0].value, -0.5);
        assert_eq!(e0[0].energy, 3.0);
        assert_eq!(v0[0].v, 10.0);
        assert_eq!(v0[1].v, 11.0);

        assert_eq!(e1[0].logits, [0.4, 0.5, 0.6]);
        assert_eq!(e1[0].values, [2.1, 2.2, 2.3]);
        assert_eq!(e1[0].value, 0.75);
        assert_eq!(e1[0].energy, 4.0);
        assert_eq!(v1[0].v, 20.0);
        assert_eq!(v1[1].v, 21.0);

        // Single-job zero-copy `split_outputs_single` path.
        let (j_single, sl_single) = mk_arb_job(&t0_a, 3, 2);
        scratch.out_v1 = vec![30.0, 31.0];
        scratch.out_h = vec![tr0.clone()];
        scratch.out_logit = vec![9.1, 9.2, 9.3];
        scratch.out_value = vec![8.1, 8.2, 8.3];
        scratch.out_v2 = vec![0.25];
        scratch.out_energy = vec![-1.5];
        split_outputs_single(j_single, &mut scratch);
        let o_s = sl_single.recv().unwrap();
        let (e_s, v_s) = unpack(o_s, 1, 1, &[Some(0)], &[0.0, 0.0], &[0], &[1], 0.0, 1.0);
        assert_eq!(e_s[0].logits, [9.1, 9.2, 9.3]);
        assert_eq!(e_s[0].values, [8.1, 8.2, 8.3]);
        assert_eq!(e_s[0].value, 0.25);
        assert_eq!(e_s[0].energy, -1.5);
        assert_eq!(v_s[0].v, 30.0);
        assert_eq!(v_s[1].v, 31.0);
        assert_eq!(scratch.out_pool.lock().unwrap().len(), 1);
    }

    #[test]
    fn dual_width_d_unit_meta_trt_cache_and_packing() {
        // 1. parse_model_meta: absent -> 13, 13 -> 13, 15 -> 15 (lattice.json & meta.json), invalid -> Err.
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = temp_dir().join(format!("lattice_ort_dunit_{}_{stamp}", process_id()));
        let d_abs = root.join("abs");
        let d_13 = root.join("d13");
        let d_15 = root.join("d15");
        let d_meta15 = root.join("meta15");
        let d_bad14 = root.join("bad14");
        let d_bad16 = root.join("bad16");
        for d in [&d_abs, &d_13, &d_15, &d_meta15, &d_bad14, &d_bad16] {
            create_dir_all(d).unwrap();
        }
        write_file(
            d_abs.join("lattice.json"),
            r#"{"c_trunk":96,"trunk_gather":true,"arb_roster":true,"arb_folded":true,"c_hs":48}"#,
        )
        .unwrap();
        write_file(
            d_13.join("lattice.json"),
            r#"{"c_trunk":96,"trunk_gather":true,"arb_roster":true,"arb_folded":true,"c_hs":48,"d_unit":13}"#,
        )
        .unwrap();
        write_file(
            d_15.join("lattice.json"),
            r#"{"c_trunk":96,"trunk_gather":true,"arb_roster":true,"arb_folded":true,"c_hs":48,"d_unit":15,"d_unit_pad":16}"#,
        )
        .unwrap();
        write_file(
            d_meta15.join("lattice.json"),
            r#"{"c_trunk":96,"trunk_gather":true,"arb_roster":true,"arb_folded":true,"c_hs":48}"#,
        )
        .unwrap();
        write_file(d_meta15.join("meta.json"), r#"{"d_unit":15}"#).unwrap();
        write_file(
            d_bad14.join("lattice.json"),
            r#"{"c_trunk":96,"trunk_gather":true,"arb_roster":true,"d_unit":14}"#,
        )
        .unwrap();
        write_file(
            d_bad16.join("lattice.json"),
            r#"{"c_trunk":96,"trunk_gather":true,"arb_roster":true,"d_unit":16}"#,
        )
        .unwrap();

        assert_eq!(parse_model_meta(&d_abs).unwrap().d_unit, D_UNIT_LEGACY);
        assert_eq!(parse_model_meta(&d_13).unwrap().d_unit, 13);
        assert_eq!(parse_model_meta(&d_15).unwrap().d_unit, 15);
        assert_eq!(parse_model_meta(&d_meta15).unwrap().d_unit, 15);
        assert!(parse_model_meta(&d_bad14).is_err());
        assert!(parse_model_meta(&d_bad16).is_err());
        let _ = remove_dir_all(&root);

        // 2. trt_cache_name_with_folded keeps legacy names for d_unit=13 and appends _d15 for d_unit=15.
        let c13_f = trt_cache_name_with_folded(
            "tier2_cg_u4096",
            SPARSE_PLANES,
            N_GLOBAL_SCALARS_S18,
            NET_SLOTS_ARB_K67,
            true,
            true,
            48,
            13,
        );
        let c15_f = trt_cache_name_with_folded(
            "tier2_cg_u4096",
            SPARSE_PLANES,
            N_GLOBAL_SCALARS_S18,
            NET_SLOTS_ARB_K67,
            true,
            true,
            48,
            15,
        );
        let c13_u = trt_cache_name_with_folded(
            "tier2",
            SPARSE_PLANES,
            N_GLOBAL_SCALARS_S18,
            NET_SLOTS_ARB_K67,
            true,
            false,
            128,
            13,
        );
        let c15_u = trt_cache_name_with_folded(
            "tier2",
            SPARSE_PLANES,
            N_GLOBAL_SCALARS_S18,
            NET_SLOTS_ARB_K67,
            true,
            false,
            128,
            15,
        );
        let c15_t1_i8 = trt_cache_name_with_folded(
            "tier1_st_b256_i8",
            SPARSE_PLANES,
            N_GLOBAL_SCALARS_S18,
            NET_SLOTS_ARB_K67,
            true,
            true,
            48,
            15,
        );
        assert_eq!(c13_f, "tier2_cg_u4096_arbf48_s18_k67.trt_cache");
        assert_eq!(c15_f, "tier2_cg_u4096_arbf48_s18_k67_d15.trt_cache");
        assert_eq!(c13_u, "tier2_arb_s18_k67.trt_cache");
        assert_eq!(c15_u, "tier2_arb_s18_k67_d15.trt_cache");
        assert_eq!(c15_t1_i8, "tier1_st_b256_i8_arbf48_s18_k67_d15.trt_cache");
        assert_ne!(c13_f, c15_f);
        assert_ne!(c13_u, c15_u);

        // Profile strings size rtbl/utbl dynamically while folded utbl16 stays D_UNIT_PAD=16.
        assert!(tier1_profile_str_arb(64, N_GLOBAL_SCALARS_S18, 13, false).contains("rtbl:64x24x13"));
        assert!(tier1_profile_str_arb(64, N_GLOBAL_SCALARS_S18, 15, false).contains("rtbl:64x24x15"));
        assert!(tier2_profile_str_arb(64, 1024, 32, 96, N_GLOBAL_SCALARS_S18, 13, false).contains("utbl:32x24x13"));
        assert!(tier2_profile_str_arb(64, 1024, 32, 96, N_GLOBAL_SCALARS_S18, 15, false).contains("utbl:32x24x15"));
        assert!(tier2_profile_str_arb_folded(64, 1024, 32, 48, N_GLOBAL_SCALARS_S18).contains("utbl16:32x24x16"));

        // 3. M10 critical packing: d_unit=13 MUST extract [row[0..13], row[15], row[16]],
        //    preserving can_buy_me/opp instead of picking up flurry/blink at [13..15]!
        let mut defs = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
        defs[0] = CAT_SORCERER; // flurry=1, blink=1, **
        defs[1] = CAT_WIGHT; // flurry=1, blink=0
        defs[2] = CAT_HORROR; // flurry=1, blink=1
        let roster = UnitTable::intern(&defs);
        // Slot 0: buyable by opp ONLY (can_buy_me=0, can_buy_opp=1) while flurry=1, blink=1!
        // Slot 1: buyable by me ONLY (can_buy_me=1, can_buy_opp=0) while flurry=1, blink=0!
        // Slot 2: buyable by NEITHER (can_buy_me=0, can_buy_opp=0) while flurry=1, blink=1!
        let avail_me = 1u32 << (2 + 1);
        let avail_opp = 1u32 << (2 + 0);
        let rs = roster_static_of(roster, avail_me, avail_opp);
        let rtbl = roster_tbl_of(roster);

        let mut flat13 = vec![-1.0f32; MAX_ROSTER_SLOTS * (13 + 2)];
        pack_roster_static_for_d_unit(&rs, 13, &mut flat13);
        let mut flat15 = vec![-1.0f32; MAX_ROSTER_SLOTS * (15 + 2)];
        pack_roster_static_for_d_unit(&rs, 15, &mut flat15);

        // Slot 0: d_unit=13 must have can_buy_me=0, can_buy_opp=1 at indices 13, 14 (NOT flurry=1, blink=1!).
        assert_eq!(&flat13[0..13], &rs[0][0..13]);
        assert_eq!(flat13[13], 0.0, "d_unit=13 slot 0 must preserve can_buy_me=0");
        assert_eq!(flat13[14], 1.0, "d_unit=13 slot 0 must preserve can_buy_opp=1");
        // Slot 1: can_buy_me=1, can_buy_opp=0.
        assert_eq!(&flat13[15..28], &rs[1][0..13]);
        assert_eq!(flat13[28], 1.0);
        assert_eq!(flat13[29], 0.0);
        // Slot 2: can_buy_me=0, can_buy_opp=0 (despite flurry=1, blink=1!).
        assert_eq!(&flat13[30..43], &rs[2][0..13]);
        assert_eq!(flat13[43], 0.0, "d_unit=13 must NOT leak flurry=1 into can_buy_me");
        assert_eq!(flat13[44], 0.0, "d_unit=13 must NOT leak blink=1 into can_buy_opp");

        // d_unit=15 packs full row[0..17] verbatim.
        for s in 0..MAX_ROSTER_SLOTS {
            assert_eq!(&flat15[s * 17..(s + 1) * 17], &rs[s]);
        }

        // 4. Dynamic rtbl / slab / flatten / materialize_t2_arb_meta for BOTH d_unit=13 and d_unit=15.
        for d_unit in [13usize, 15usize] {
            let rtbl_flat = pack_rtbl_for_d_unit(&rtbl, d_unit);
            assert_eq!(rtbl_flat.len(), MAX_ROSTER_SLOTS * d_unit);
            for s in 0..MAX_ROSTER_SLOTS {
                assert_eq!(&rtbl_flat[s * d_unit..(s + 1) * d_unit], &rtbl[s][..d_unit]);
            }
            let rnecro_flat = pack_rnecro_for_d_unit(NECRO_BASIC.def, NECRO_BASIC.def, d_unit);
            let t0 = Arc::new(T0Out {
                ctx: [0.5; T0_CTX_DIM],
                slot: [[0.25; T0_SLOT_DIM]; MAX_ROSTER_SLOTS],
                rtbl_flat: rtbl_flat.clone(),
                rnecro_flat: rnecro_flat.clone(),
                folded: None,
            });
            let t0s = vec![Arc::clone(&t0), Arc::clone(&t0)];
            let (o1, in1_bytes, _) =
                t1_slab_layout(4, 48, N_GLOBAL_SCALARS_S18, true, d_unit, false);
            let mut slab = vec![0xAAu8; in1_bytes + 256];
            let align_off = (256 - (slab.as_ptr() as usize % 256)) % 256;
            let base = unsafe { slab.as_mut_ptr().add(align_off) };
            let mut scratch = RunScratch::default();
            flatten_t1_t0(
                &t0s,
                d_unit,
                false,
                &mut scratch.widen_f32_b,
                &mut scratch.widen_f32_c,
                &mut scratch.widen_f32_d,
            );
            assert_eq!(scratch.widen_f32_b.len(), 2 * MAX_ROSTER_SLOTS * d_unit);
            unsafe {
                pack_slab_t1_rtbl_tail(base, o1.rtbl, &t0s, 4, d_unit);
                let got = from_raw_parts(
                    base.add(o1.rtbl) as *const f32,
                    4 * MAX_ROSTER_SLOTS * d_unit,
                );
                assert_eq!(&got[..scratch.widen_f32_b.len()], &scratch.widen_f32_b);
                assert!(got[scratch.widen_f32_b.len()..].iter().all(|&x| x == 0.0));
            }
            let arb = ArbBatch {
                turn_meta: vec![Arc::new(ArbTurnMeta {
                    unfolded: Some(Box::new(ArbTurnUnfolded {
                        rboard: [0; CELLS],
                        rterr: [0; CELLS],
                        rdur: [[0; RDUR_CHANNELS]; CELLS],
                    })),
                    t0: Arc::clone(&t0),
                    roster_hash64: roster.hash64,
                    avail: [avail_me, avail_opp],
                    necros: [NECRO_BASIC; 2],
                })],
                ..Default::default()
            };
            scratch.uniq_pos = vec![0];
            materialize_t2_arb_meta(&arb, d_unit, false, false, &mut scratch);
            assert_eq!(scratch.arb_utbl.as_slice(), &*rtbl_flat);
        }
    }

    #[test]
    fn dual_width_cpu_ort_d13_vs_d15_parity() {
        // Optional live CPU ORT parity test when LATTICE_TEST_D13_DIR and LATTICE_TEST_D15_DIR
        // point to a matched (d_unit=13, upgraded d_unit=15) ONNX checkpoint pair.
        let (Ok(d13_dir), Ok(d15_dir)) = (
            env_var("LATTICE_TEST_D13_DIR"),
            env_var("LATTICE_TEST_D15_DIR"),
        ) else {
            return;
        };
        let e13 = OrtLatticeEval::load(Path::new(&d13_dir), "cpu", false, 1).unwrap();
        let e15 = OrtLatticeEval::load(Path::new(&d15_dir), "cpu", false, 1).unwrap();
        assert_eq!(e13.d_unit(), 13);
        assert_eq!(e15.d_unit(), 15);

        let mut max_v1 = 0.0f32;
        let mut max_v2 = 0.0f32;
        let mut max_logit = 0.0f32;
        let mut max_val = 0.0f32;

        let mut check_state = |tag: &str, root: &StepState| {
            let (_, v13) = e13.both(&[], &[root]).unwrap();
            let (_, v15) = e15.both(&[], &[root]).unwrap();
            let dv1 = (v13[0].v - v15[0].v).abs();
            max_v1 = max_v1.max(dv1);
            assert!(
                dv1 < 1e-3,
                "{tag}: v1 mismatch d13={} vs d15={} (diff={dv1})",
                v13[0].v,
                v15[0].v
            );

            // Check expand at the current stage and walk forward through Fates -> Moves -> Spawns.
            let mut cur = root.clone();
            let mut stages_checked = 0usize;
            for _ in 0..24 {
                if cur.stage == Stage::Terminal {
                    break;
                }
                let kids = cur.children();
                if kids.is_empty() {
                    break;
                }
                let cell = match cur.stage {
                    Stage::Fates => cur.enemies[cur.idx],
                    Stage::Moves | Stage::PickNecro => cur.friends[cur.idx],
                    Stage::Spawns => cur.spawn_cells[cur.idx],
                    Stage::Terminal
                    | Stage::EndDurations
                    | Stage::CardSettlement
                    | Stage::PostCombatBoard
                    | Stage::CombatSpells => break,
                };
                let slots: Vec<(u8, u8)> = kids.iter().map(|&ch| (cell, ch)).collect();
                let req13 = ExpandReq {
                    root,
                    node: &cur,
                    slots: &slots,
                    trunk: v13[0].trunk.clone(),
                };
                let req15 = ExpandReq {
                    root,
                    node: &cur,
                    slots: &slots,
                    trunk: v15[0].trunk.clone(),
                };
                let (ex13, _) = e13.both(&[req13], &[]).unwrap();
                let (ex15, _) = e15.both(&[req15], &[]).unwrap();
                let dv2 = (ex13[0].value - ex15[0].value).abs();
                max_v2 = max_v2.max(dv2);
                assert!(
                    dv2 < 1e-3,
                    "{tag} stage {:?}: v2 mismatch d13={} vs d15={}",
                    cur.stage,
                    ex13[0].value,
                    ex15[0].value
                );
                assert_eq!(ex13[0].logits.len(), ex15[0].logits.len());
                for (a, b) in ex13[0].logits.iter().zip(&ex15[0].logits) {
                    let dl = (a - b).abs();
                    max_logit = max_logit.max(dl);
                    assert!(dl < 2e-3, "{tag} stage {:?}: logit mismatch d13={a} vs d15={b}", cur.stage);
                }
                for (a, b) in ex13[0].values.iter().zip(&ex15[0].values) {
                    let dv = (a - b).abs();
                    max_val = max_val.max(dv);
                    assert!(dv < 2e-3, "{tag} stage {:?}: value mismatch d13={a} vs d15={b}", cur.stage);
                }
                stages_checked += 1;
                // Advance to next stage quickly: stay on Fates, stay on Moves, then stop after Spawns.
                if cur.stage == Stage::Spawns {
                    break;
                }
                let pick = if cur.stage == Stage::Fates && kids.contains(&TARGET_STAY) {
                    TARGET_STAY
                } else {
                    kids[0]
                };
                cur.apply(pick);
            }
            assert!(stages_checked > 0, "{tag}: no stages expanded");
        };

        // 1. Classic 4-unit roster.
        let base = MinionsState::with_bid(0);
        let mut root = StepState::begin(&base, 17);
        root.ensure_turn_lists();
        check_state("classic", &root);

        // 2. Six random 24-slot permutations of the 15-unit legacy catalog (flurry=false, blink=false),
        //    covering T0 non-prefix packing across all 24 slots, Tier1 stem, and Tier2 Fates/Moves/Spawns.
        let mut rng = ChaCha8Rng::seed_from_u64(0xD13_D15_2026);
        let n = N as u8;
        for case in 0..6usize {
            let mut slot_idxs: Vec<usize> = (0..MAX_ROSTER_SLOTS).collect();
            for i in (1..slot_idxs.len()).rev() {
                let j = rng.gen_range(0..=i);
                slot_idxs.swap(i, j);
            }
            let mut slots = [UnitDef::EMPTY; MAX_ROSTER_SLOTS];
            let k = rng.gen_range(6..=15);
            let mut chosen_slots = Vec::with_capacity(k);
            for (ci, &si) in slot_idxs.iter().take(k).enumerate() {
                let cat = ADOPTED_CATALOG[ci].def;
                debug_assert!(!cat.is_flurry() && !cat.is_blink());
                slots[si] = cat;
                chosen_slots.push(si as u8);
            }
            let roster = UnitTable::from_slice(&slots);
            let full = roster.all_buyable_mask();
            let avail_me = full & (rng.gen::<u32>() | (1u32 << chosen_slots[0]));
            let avail_opp = full & (rng.gen::<u32>() | (1u32 << chosen_slots[1]));
            let mut st = MinionsState::with_bid(0).with_roster(roster, [avail_me, avail_opp]);
            st.cells.fill(0);
            st.pstate.fill(0);
            st.turn = rng.gen_range(2..=12);
            st.side = (case & 1) as u8;
            st.phase = PHASE_ATTACK;
            st.spawn_locked = false;
            st.money = [rng.gen_range(5..=14), rng.gen_range(5..=14)];
            st.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
            st.cells[idx(n - 1, n - 1) as usize] = encode_cell(1, Unit::NECROMANCER);
            // Place 2 friendly and 2 enemy units from the permuted 24-slot roster.
            let coords = [(2, 2), (2, 3), (3, 2), (3, 3)];
            for (pi, &(x, y)) in coords.iter().enumerate() {
                let sd = if pi < 2 { st.side } else { 1 - st.side };
                let u = Unit::slot(chosen_slots[pi % chosen_slots.len()]);
                st.cells[idx(x, y) as usize] = encode_cell(sd, u);
            }
            // Add a reinforcement in a high slot to exercise reinforcement & spawn paths.
            st.reinforcements[st.side as usize][Unit::slot(chosen_slots[0]).reinforcement_slot().unwrap()] = 1;
            let mut sroot = StepState::begin(&st, 100 + case as u64);
            sroot.ensure_turn_lists();
            check_state(&format!("rand24_{case}"), &sroot);
        }
        eprintln!(
            "dual_width_cpu_ort_d13_vs_d15_parity: 7 rosters (classic + 6 random 24-slot) max_abs: v1={max_v1:.2e}, v2={max_v2:.2e}, logit={max_logit:.2e}, val={max_val:.2e}"
        );
    }

    #[test]
    fn necro_meta_profiles_cache_keys_and_s18_guard() {
        let base = temp_dir().join(format!("necro_ort_meta_test_{}", process_id()));
        let _ = remove_dir_all(&base);
        create_dir_all(&base).unwrap();

        // 1. parse_model_meta s18 default, explicit s18/s22, and per_side_necro invariant.
        let d_legacy = base.join("legacy_s18_default");
        create_dir_all(&d_legacy).unwrap();
        write_file(
            d_legacy.join("lattice.json"),
            r#"{"c_trunk": 128, "trunk_gather": true, "arb_roster": true, "arb_folded": true, "d_unit": 15}"#,
        )
        .unwrap();
        let m_legacy = parse_model_meta(&d_legacy).unwrap();
        assert_eq!(m_legacy.n_scalars, N_GLOBAL_SCALARS_S18);
        assert!(!m_legacy.per_side_necro);

        let d_s22 = base.join("s22_ok");
        create_dir_all(&d_s22).unwrap();
        write_file(
            d_s22.join("lattice.json"),
            r#"{"c_trunk": 128, "trunk_gather": true, "arb_roster": true, "arb_folded": true, "d_unit": 15, "n_global_scalars": 22, "per_side_necro": true}"#,
        )
        .unwrap();
        let m_s22 = parse_model_meta(&d_s22).unwrap();
        assert_eq!(m_s22.n_scalars, N_GLOBAL_SCALARS_S22);
        assert_eq!(m_s22.lv_slots, NET_SLOTS_ARB_K67);
        assert!(m_s22.per_side_necro);

        for (tag, body) in [
            (
                "bad_s18_true",
                r#"{"c_trunk": 128, "arb_roster": true, "n_global_scalars": 18, "per_side_necro": true}"#,
            ),
            (
                "bad_s22_false",
                r#"{"c_trunk": 128, "arb_roster": true, "n_global_scalars": 22, "per_side_necro": false}"#,
            ),
            (
                "bad_s22_missing_flag",
                r#"{"c_trunk": 128, "arb_roster": true, "n_global_scalars": 22}"#,
            ),
            (
                "bad_s20",
                r#"{"c_trunk": 128, "arb_roster": true, "n_global_scalars": 20}"#,
            ),
        ] {
            let dp = base.join(tag);
            create_dir_all(&dp).unwrap();
            write_file(dp.join("lattice.json"), body).unwrap();
            assert!(parse_model_meta(&dp).is_err(), "{tag} must be rejected");
        }
        let _ = remove_dir_all(&base);

        // 2. _s18 vs _s22 TRT cache isolation and profile strings.
        let c_s18_f = trt_cache_name_with_folded(
            "tier1",
            SPARSE_PLANES,
            N_GLOBAL_SCALARS_S18,
            NET_SLOTS_ARB_K67,
            true,
            true,
            64,
            D_UNIT,
        );
        let c_s22_f = trt_cache_name_with_folded(
            "tier1",
            SPARSE_PLANES,
            N_GLOBAL_SCALARS_S22,
            NET_SLOTS_ARB_K67,
            true,
            true,
            64,
            D_UNIT,
        );
        assert_ne!(c_s18_f, c_s22_f);
        assert!(c_s18_f.contains("_s18_"));
        assert!(c_s22_f.contains("_s22_"));

        let p1_s18 = tier1_profile_str_arb(32, N_GLOBAL_SCALARS_S18, D_UNIT, false);
        let p1_s22 = tier1_profile_str_arb(32, N_GLOBAL_SCALARS_S22, D_UNIT, true);
        assert!(!p1_s18.contains("rnecro:"));
        assert!(p1_s18.contains("rscal:32x18"));
        assert!(p1_s22.contains("rscal:32x22"));
        assert!(p1_s22.contains(&format!(",rnecro:32x2x{D_UNIT}")));

        let p2_u_s18 = tier2_profile_str_arb(64, 512, 8, 128, N_GLOBAL_SCALARS_S18, D_UNIT, false);
        let p2_u_s22 = tier2_profile_str_arb(64, 512, 8, 128, N_GLOBAL_SCALARS_S22, D_UNIT, true);
        assert!(!p2_u_s18.contains("unecro:"));
        assert!(p2_u_s22.contains(&format!(",unecro:8x2x{D_UNIT}")));
        assert!(p2_u_s22.contains("nscal:64x22"));

        let p2_f_s22 = tier2_profile_str_arb_folded(64, 512, 8, 64, N_GLOBAL_SCALARS_S22);
        assert!(p2_f_s22.contains("nscal:64x22"));
        assert!(!p2_f_s22.contains("unecro:"));

        // 3. N3: arb_root_fp & arb_t2_key isolate Necros even when rscal is identical (Deadly vs Ranged).
        let mut s_deadly = MinionsState::with_bid(3);
        s_deadly.necros = [NECRO_DEADLY, NECRO_BASIC];
        let mut s_ranged = MinionsState::with_bid(3);
        s_ranged.necros = [NECRO_RANGED, NECRO_BASIC];
        let mut s_swap = MinionsState::with_bid(3);
        s_swap.necros = [NECRO_BASIC, NECRO_DEADLY];

        let st_d = StepState::begin(&s_deadly, 11);
        let st_r = StepState::begin(&s_ranged, 11);
        let t_d = arb_turn_inputs(&s_deadly);
        let t_r = arb_turn_inputs(&s_ranged);
        let t_s = arb_turn_inputs(&s_swap);
        assert_eq!(t_d.rscal, t_r.rscal, "Deadly vs Ranged have identical rscal");
        let fp_d = arb_root_fp(
            s_deadly.roster.hash64,
            s_deadly.avail,
            s_deadly.necros,
            &t_d,
            N_GLOBAL_SCALARS,
        );
        let fp_r = arb_root_fp(
            s_ranged.roster.hash64,
            s_ranged.avail,
            s_ranged.necros,
            &t_r,
            N_GLOBAL_SCALARS,
        );
        let fp_s = arb_root_fp(
            s_swap.roster.hash64,
            s_swap.avail,
            s_swap.necros,
            &t_s,
            N_GLOBAL_SCALARS,
        );
        assert_ne!(fp_d, fp_r, "arb_root_fp must distinguish Deadly vs Ranged");
        assert_ne!(fp_d, fp_s, "arb_root_fp must distinguish swapped Necro sides");
        let n_d = arb_node_inputs(&st_d);
        let n_r = arb_node_inputs(&st_r);
        let k_d = arb_t2_key(fp_d, &n_d, N_GLOBAL_SCALARS, &[0i32, 1]);
        let k_r = arb_t2_key(fp_r, &n_r, N_GLOBAL_SCALARS, &[0i32, 1]);
        assert_ne!(k_d, k_r, "arb_t2_key must not collide across Necro variants");

        // 4. N4: T0Key hashes/compares (necro_me, necro_opp) and pack_rnecro_for_d_unit swaps cleanly.
        let k0 = T0Key {
            roster: s_deadly.roster,
            avail_me: CLASSIC_AVAIL,
            avail_opp: CLASSIC_AVAIL,
            necro_me: NECRO_DEADLY.def,
            necro_opp: NECRO_ZOMBIE.def,
        };
        let k1 = T0Key {
            roster: s_deadly.roster,
            avail_me: CLASSIC_AVAIL,
            avail_opp: CLASSIC_AVAIL,
            necro_me: NECRO_ZOMBIE.def,
            necro_opp: NECRO_DEADLY.def,
        };
        assert!(k0 != k1);
        let mut h0 = DefaultHasher::new();
        let mut h1 = DefaultHasher::new();
        k0.hash(&mut h0);
        k1.hash(&mut h1);
        assert_ne!(h0.finish(), h1.finish());

        let r0 = pack_rnecro_for_d_unit(NECRO_DEADLY.def, NECRO_ZOMBIE.def, D_UNIT);
        let r1 = pack_rnecro_for_d_unit(NECRO_ZOMBIE.def, NECRO_DEADLY.def, D_UNIT);
        assert_eq!(r0.len(), 2 * D_UNIT);
        assert_eq!(&r0[..D_UNIT], &r1[D_UNIT..]);
        assert_eq!(&r0[D_UNIT..], &r1[..D_UNIT]);

        // 5. N5: s18 arb_roster evaluator fails fast on non-basic Necro states & reqs.
        let eval_s18 = OrtLatticeEval {
            queue: Arc::new(Queue::default()),
            runners: Vec::new(),
            value_prior_tau: 0.0,
            prior_temp: 1.0,
            lview: true,
            lview_v2: true,
            arb_roster: true,
            arb_folded: true,
            arb_compact: false,
            per_side_necro: false,
            d_unit: D_UNIT,
            t0_cache: None,
            sparse_planes: SPARSE_PLANES,
            n_scalars: N_GLOBAL_SCALARS_S18,
            lv_slots: NET_SLOTS_ARB,
            bootstrap_match_equity: false,
            cache: None,
            t1_val_cache: None,
        };
        let err_state = eval_s18.submit_with_trunks(&[], &[&st_d], &[false]);
        assert!(err_state.is_err(), "s18 must reject non-basic Necro in states");
        let dummy_req = [ExpandReq {
            root: &st_d,
            node: &st_d,
            slots: &[(0, 0)],
            trunk: None,
        }];
        let err_req = eval_s18.submit_with_trunks(&dummy_req, &[], &[]);
        assert!(err_req.is_err(), "s18 must reject non-basic Necro in reqs");
    }

    #[test]
    fn dual_width_cpu_ort_s18_vs_s22_parity() {
        let (Ok(dir_s18), Ok(dir_s22)) = (
            env_var("LATTICE_TEST_S18_DIR"),
            env_var("LATTICE_TEST_S22_DIR"),
        ) else {
            eprintln!("skipping live CPU ORT parity (set LATTICE_TEST_S18_DIR and LATTICE_TEST_S22_DIR)");
            return;
        };
        let eval_s18 = OrtLatticeEval::load(Path::new(&dir_s18), "cpu", false, 1).unwrap();
        let eval_s22 = OrtLatticeEval::load(Path::new(&dir_s22), "cpu", false, 1).unwrap();
        assert!(!eval_s18.per_side_necro());
        assert_eq!(eval_s18.n_scalars, N_GLOBAL_SCALARS_S18);
        assert!(eval_s22.per_side_necro());
        assert_eq!(eval_s22.n_scalars, N_GLOBAL_SCALARS_S22);

        let mut rng = ChaCha8Rng::seed_from_u64(0x518_5220_CAFE);
        let mut max_v1_diff = 0.0f32;
        let mut max_v2_diff = 0.0f32;
        let mut max_e_diff = 0.0f32;
        let mut max_logit_diff = 0.0f32;
        let mut max_val_diff = 0.0f32;

        for trial in 0..8u64 {
            let kind = match trial % 4 {
                0 => RosterKind::Classic,
                1 => RosterKind::TechlineVar,
                2 => RosterKind::Random,
                _ => RosterKind::Asym4,
            };
            let (roster, avail) = sample_roster(&mut rng, kind);
            let (gy, water) = generate_random_map(&mut rng, trial % 2 == 1);
            let mut base = MinionsState::with_map_and_bid(3, gy, water).with_roster(roster, avail);
            base.turn = (trial % 4) as u16;
            base.spawn_locked = base.turn == 0;
            base.money = [7 + (trial % 3) as u16, 4 + (trial % 2) as u16];
            base.prime_nw_hist();

            let mut root = StepState::begin(&base, 1000 + trial);
            root.ensure_turn_lists();
            let (_, v18) = eval_s18.both(&[], &[&root]).unwrap();
            let (_, v22) = eval_s22.both(&[], &[&root]).unwrap();
            max_v1_diff = max_v1_diff.max((v18[0].v - v22[0].v).abs());

            let mut cur = root.clone();
            for _ in 0..3 {
                if cur.is_terminal() {
                    break;
                }
                let kids = cur.children();
                if kids.is_empty() {
                    break;
                }
                let cell = match cur.stage {
                    Stage::Fates => cur.enemies[cur.idx],
                    Stage::Moves | Stage::PickNecro => cur.friends[cur.idx],
                    Stage::Spawns => cur.spawn_cells[cur.idx],
                    Stage::Terminal
                    | Stage::EndDurations
                    | Stage::CardSettlement
                    | Stage::PostCombatBoard
                    | Stage::CombatSpells => break,
                };
                let slots: Vec<(u8, u8)> = kids.iter().take(8).map(|&ch| (cell, ch)).collect();
                let req18 = ExpandReq {
                    root: &root,
                    node: &cur,
                    slots: &slots,
                    trunk: v18[0].trunk.clone(),
                };
                let req22 = ExpandReq {
                    root: &root,
                    node: &cur,
                    slots: &slots,
                    trunk: v22[0].trunk.clone(),
                };
                let (o18, _) = eval_s18.both(&[req18], &[]).unwrap();
                let (o22, _) = eval_s22.both(&[req22], &[]).unwrap();
                max_v2_diff = max_v2_diff.max((o18[0].value - o22[0].value).abs());
                max_e_diff = max_e_diff.max((o18[0].energy - o22[0].energy).abs());
                for (&a, &b) in o18[0].logits.iter().zip(&o22[0].logits) {
                    max_logit_diff = max_logit_diff.max((a - b).abs());
                }
                for (&a, &b) in o18[0].values.iter().zip(&o22[0].values) {
                    max_val_diff = max_val_diff.max((a - b).abs());
                }
                cur.apply(kids[(trial as usize) % kids.len()]);
            }
        }
        eprintln!(
            "CPU ORT s18 vs s22 parity (8 rosters): v1={max_v1_diff:.2e} v2={max_v2_diff:.2e} \
             energy={max_e_diff:.2e} logit={max_logit_diff:.2e} val={max_val_diff:.2e}"
        );
        assert!(max_v1_diff < 1e-4, "v1 parity diff {max_v1_diff}");
        assert!(max_v2_diff < 1e-4, "v2 parity diff {max_v2_diff}");
        assert!(max_e_diff < 1e-4, "energy parity diff {max_e_diff}");
        assert!(max_logit_diff < 1e-4, "logit parity diff {max_logit_diff}");
        assert!(max_val_diff < 1e-4, "value parity diff {max_val_diff}");

        // Verify s18 rejects non-basic Necro while s22 evaluates all non-basic Necros cleanly
        // and responds meaningfully to Necro stat differences (plus B=2 T0 swap consistency).
        let (roster, avail) = sample_roster(&mut rng, RosterKind::TechlineVar);
        let (gy, water) = generate_random_map(&mut rng, true);
        let make_st = |necros: [NecroSpec; 2]| {
            let mut b = MinionsState::with_map_and_bid(3, gy, water)
                .with_roster(roster, avail)
                .with_necros(necros);
            b.turn = 2;
            b.spawn_locked = false;
            b.money = [8, 5];
            b.prime_nw_hist();
            StepState::begin(&b, 4242)
        };
        let st_basic = make_st([NECRO_BASIC, NECRO_BASIC]);
        let st_deadly = make_st([NECRO_DEADLY, NECRO_BASIC]);
        let st_flurry = make_st([NECRO_FLURRY, NECRO_ZOMBIE]);
        let st_asym_ab = make_st([NECRO_ARCANE, NECRO_MOUNTED]);
        let st_asym_ba = make_st([NECRO_MOUNTED, NECRO_ARCANE]);

        assert!(
            eval_s18.both(&[], &[&st_deadly]).is_err(),
            "s18 must reject non-basic Necro"
        );
        let (_, vb) = eval_s22.both(&[], &[&st_basic]).unwrap();
        let (_, vd) = eval_s22.both(&[], &[&st_deadly]).unwrap();
        let (_, vf) = eval_s22.both(&[], &[&st_flurry]).unwrap();
        let (_, vab) = eval_s22.both(&[], &[&st_asym_ab]).unwrap();
        let (_, vba) = eval_s22.both(&[], &[&st_asym_ba]).unwrap();
        for (lbl, v) in [
            ("basic", vb[0].v),
            ("deadly", vd[0].v),
            ("flurry", vf[0].v),
            ("ab", vab[0].v),
            ("ba", vba[0].v),
        ] {
            assert!(v.is_finite() && (-1.0..=1.0).contains(&v), "{lbl} v1={v}");
        }
        // T0Cache paired swap: evaluating ab caches ba too; re-evaluating ba must be identical.
        let (_, vba2) = eval_s22.both(&[], &[&st_asym_ba]).unwrap();
        assert!((vba[0].v - vba2[0].v).abs() < 1e-6);
        let necro_delta = (vd[0].v - vb[0].v)
            .abs()
            .max((vf[0].v - vb[0].v).abs())
            .max((vab[0].v - vba[0].v).abs());
        eprintln!(
            "CPU ORT s22 non-basic Necros: basic={:.4} deadly={:.4} flurry_vs_zombie={:.4} \
             arcane_vs_mounted={:.4} mounted_vs_arcane={:.4} max_delta={:.4}",
            vb[0].v, vd[0].v, vf[0].v, vab[0].v, vba[0].v, necro_delta
        );
        assert!(
            necro_delta > 1e-4,
            "s22 model must respond to non-basic Necro stat differences (got {necro_delta})"
        );
    }

    #[test]
    fn t2_cache_f16_roundtrip_and_parity() {
        let cache = T2Cache::with_mb(4);
        assert_eq!(
            cache.cap,
            ((4usize << 20) * 4 / 5 / size_of::<u16>() / 2 / CACHE_SHARDS).min(u32::MAX as usize)
        );
        let mut rng = ChaCha8Rng::seed_from_u64(0x7432_6631);
        let values: Vec<f32> = (0..128).map(|_| rng.gen::<f32>()).collect();
        let logits: Vec<f32> = (0..128).map(|_| rng.gen_range(-8.0f32..8.0f32)).collect();
        let src = ExpandOut {
            logits: logits.clone(),
            values: values.clone(),
            value: 0.612_345_67,
            energy: -3.251_234_5,
            trunk: None,
        };
        let k4 = 0x1111_2222_3333_4444_5555_6666_7777_8888u128;
        assert!(cache.get(k4, 0.0).is_none());
        cache.put(k4, &src, 0.0);
        let got4 = cache.get(k4, 0.0).expect("cache hit (tau=0)");
        assert_eq!(got4.value.to_bits(), src.value.to_bits());
        assert_eq!(got4.energy.to_bits(), src.energy.to_bits());
        assert_eq!(got4.values.len(), values.len());
        assert_eq!(got4.logits.len(), logits.len());
        let max_v_err = got4
            .values
            .iter()
            .zip(&values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_v_err < 5e-4,
            "f16 round-trip value error {max_v_err} >= 5e-4 on [0, 1]"
        );
        let max_l_err = got4
            .logits
            .iter()
            .zip(&logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_l_err < 5e-3, "f16 round-trip logit error {max_l_err}");

        // With `tau > 0`, only `values` are stored (4x denser) and `logits = values / tau`,
        // plus NaN energy round-trips cleanly.
        let src_nan = ExpandOut {
            logits: Vec::new(),
            values: values.clone(),
            value: 0.42,
            energy: f32::NAN,
            trunk: None,
        };
        let kvp = 0x9999_aaaa_bbbb_cccc_dddd_eeee_ffff_0000u128;
        cache.put(kvp, &src_nan, 100.0);
        let got_vp = cache.get(kvp, 100.0).expect("cache hit (tau=100)");
        assert_eq!(got_vp.value.to_bits(), src_nan.value.to_bits());
        assert!(got_vp.energy.is_nan());
        for (&v, &l) in got_vp.values.iter().zip(&got_vp.logits) {
            assert_eq!(l.to_bits(), (v / 100.0).to_bits());
        }
    }

    #[test]
    fn t1_coalescing_and_pure_t2_bypass() {
        let q = Arc::new(Queue::default());
        q.sessions.store(2, Relaxed);
        q.t1_max_b.store(256, Relaxed);

        let mk_t1 = |rows: usize| {
            let mut b = Batch::default();
            b.n1 = rows;
            b
        };
        let mk_t2 = |rows: usize, kids: usize| {
            let mut b = Batch::default();
            b.kids_len.resize(rows, (kids / rows.max(1)) as u32);
            b.kids_flat.resize(kids, 0);
            b
        };

        // 1. Sub-target T1 job held in queue while pure-T2 job dispatches immediately!
        let _s_t1_a = enqueue_on(&q, mk_t1(40), Outs::default());
        let _s_t2 = enqueue_on(&q, mk_t2(64, 1024), Outs::default());
        let mut popped = Vec::new();
        assert!(pop_batch_from_queue_cfg(&q, &mut popped, 0, 192, 50_000, true, 0, 0));
        assert_eq!(popped.len(), 1);
        assert_eq!(popped[0].batch.n1, 0, "pure-T2 must bypass T1 coalescing");
        assert_eq!(popped[0].batch.n2(), 64);
        finish_batch_on_queue(&q, 0);

        // 2. Additional T1 jobs reaching target (40 + 80 + 80 = 200 >= 192) coalesce & fire immediately.
        let _s_t1_b = enqueue_on(&q, mk_t1(80), Outs::default());
        let _s_t1_c = enqueue_on(&q, mk_t1(80), Outs::default());
        let t0 = Instant::now();
        assert!(pop_batch_from_queue_cfg(&q, &mut popped, 0, 192, 50_000, true, 0, 0));
        assert!(t0.elapsed() < Duration::from_millis(20));
        let sum_n1: usize = popped.iter().map(|j| j.batch.n1).sum();
        assert_eq!(sum_n1, 200);
        finish_batch_on_queue(&q, 0);

        // 3. Queue close wakes a sub-target T1 job immediately with zero hang.
        let _s_t1_tail = enqueue_on(&q, mk_t1(12), Outs::default());
        {
            let _g = q.q.lock().unwrap();
            q.closed.store(true, Release);
        }
        q.cv.notify_all();
        let t1 = Instant::now();
        assert!(pop_batch_from_queue_cfg(&q, &mut popped, 0, 192, 50_000, true, 0, 0));
        assert!(t1.elapsed() < Duration::from_millis(20));
        assert_eq!(popped.len(), 1);
        assert_eq!(popped[0].batch.n1, 12);
        finish_batch_on_queue(&q, 0);
        assert!(!pop_batch_from_queue_cfg(&q, &mut popped, 0, 192, 50_000, true, 0, 0));
    }

    #[test]
    fn t2_bucket_aligned_popping() {
        let buckets = [(64, 4096), (128, 8192), (192, 12288), (256, 16384), (384, 24576)];
        // Small b64/b128 buckets must NOT prematurely chop multi-job waves.
        assert!(!should_stop_t2_bucket_align(58, 2000, 58, 2000, &buckets));
        assert!(!should_stop_t2_bucket_align(116, 4000, 58, 2000, &buckets));
        // At >=85% of b192 (174 >= 163.2), pushing to 232 > 192 stops cleanly.
        assert!(should_stop_t2_bucket_align(174, 6000, 58, 2000, &buckets));
        // Below 85% of b192 (150 < 163.2), pushing to 200 still allowed.
        assert!(!should_stop_t2_bucket_align(150, 6000, 50, 2000, &buckets));
        // Kid-based >=85% of b256 (14000 >= 13926.4), pushing over 16384 stops cleanly.
        assert!(should_stop_t2_bucket_align(180, 14_000, 40, 3_000, &buckets));

        // End-to-end queue test: four 58-row T2 jobs split as [174] (3 jobs -> b192) + [58] (1 job).
        let q = Arc::new(Queue::default());
        q.sessions.store(2, Relaxed);
        let _ = q.t2_buckets.set(buckets.to_vec());
        let mk_t2 = |rows: usize, kids: usize| {
            let mut b = Batch::default();
            b.kids_len.resize(rows, (kids / rows) as u32);
            b.kids_flat.resize(kids, 0);
            b
        };
        let _s1 = enqueue_on(&q, mk_t2(58, 2000), Outs::default());
        let _s2 = enqueue_on(&q, mk_t2(58, 2000), Outs::default());
        let _s3 = enqueue_on(&q, mk_t2(58, 2000), Outs::default());
        let _s4 = enqueue_on(&q, mk_t2(58, 2000), Outs::default());
        let mut popped = Vec::new();
        assert!(pop_batch_from_queue_cfg(&q, &mut popped, 0, 192, 0, true, 0, 0));
        assert_eq!(popped.len(), 3, "should stop at 174 rows (b192) before spilling to b256");
        finish_batch_on_queue(&q, 0);
        assert!(pop_batch_from_queue_cfg(&q, &mut popped, 0, 192, 0, true, 0, 0));
        assert_eq!(popped.len(), 1);
        assert_eq!(popped[0].batch.n2(), 58);
    }

    #[test]
    fn arb_base_lru_identity_and_isolation() {
        let mut lru = ArbBaseLru::default();
        let s0 = MinionsState::with_bid(3);
        let (idx0, hit0) = lru.get_or_insert(&s0);
        assert!(!hit0);
        let (idx1, hit1) = lru.get_or_insert(&s0);
        assert!(hit1 && idx0 == idx1);
        let fp0 = lru.root_fp_at(idx0, &s0, N_GLOBAL_SCALARS);
        assert_eq!(lru.root_fp_at(idx0, &s0, N_GLOBAL_SCALARS), fp0);

        // Mutating any turn-start state field must miss rather than alias.
        let mut s_money = s0.clone();
        s_money.money[0] += 1;
        assert!(!lru.get_or_insert(&s_money).1);

        let mut s_turn = s0.clone();
        s_turn.turn += 1;
        assert!(!lru.get_or_insert(&s_turn).1);

        let mut s_water = s0.clone();
        s_water.water |= 1u128 << 5;
        assert!(!lru.get_or_insert(&s_water).1);

        let mut s_necro = s0.clone();
        s_necro.necros[0] = NECRO_ARCANE;
        assert!(!lru.get_or_insert(&s_necro).1);

        let mut s_avail = s0.clone();
        s_avail.avail[0] ^= 1u32 << 2;
        assert!(!lru.get_or_insert(&s_avail).1);

        // Original `s0` still hits cleanly in the 64-entry LRU.
        assert!(lru.get_or_insert(&s0).1);
    }

    #[test]
    fn trt_arch_sig_and_parallel_timing_copy() {
        assert_eq!(
            trt_arch_sig(25, N_GLOBAL_SCALARS_S22, NET_SLOTS_ARB_K67, true, true, 48, D_UNIT, false),
            "arbf48_s22_k67_d15"
        );
        assert_eq!(
            trt_arch_sig(25, N_GLOBAL_SCALARS_S22, NET_SLOTS_ARB_K67, true, true, 48, D_UNIT, true),
            "arbf48_s22_k67_d15_i8"
        );
        assert_eq!(
            trt_arch_sig(25, N_GLOBAL_SCALARS_S36, NET_SLOTS_ARB_K73, true, true, 48, D_UNIT, false),
            "arbf48_s36_k73_d15"
        );
        assert_eq!(
            trt_arch_sig(25, N_GLOBAL_SCALARS_S18, NET_SLOTS_ARB_K67, true, false, 128, D_UNIT_LEGACY, false),
            "arb_s18_k67"
        );

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let root = temp_dir().join(format!("lattice_ort_tc_merge_{}_{stamp}", process_id()));
        let shared = root.join("shared");
        create_dir_all(&shared).unwrap();
        assert!(!dir_has_timing_file(&shared));
        write_file(shared.join("cache_sm89.timing"), b"seed").unwrap();
        assert!(dir_has_timing_file(&shared));

        let (s1, s2) = build_cold_static_parallel(
            2,
            &|i, td| {
                let d = td.expect("temp timing dir");
                assert!(d.join("cache_sm89.timing").is_file());
                if i == 1 {
                    write_file(d.join("cache_sm89.timing"), b"larger_timing_blob_12345")?;
                }
                Ok(i)
            },
            2,
            &|j, td| {
                let d = td.expect("temp timing dir");
                assert!(d.join("cache_sm89.timing").is_file());
                Ok(j + 10)
            },
            2,
            Some(&shared),
        )
        .unwrap();
        assert_eq!(s1, vec![0, 1]);
        assert_eq!(s2, vec![10, 11]);
        let merged = read_to_string(shared.join("cache_sm89.timing")).unwrap();
        assert_eq!(merged, "larger_timing_blob_12345");
        let _ = remove_dir_all(&root);
    }

    #[test]
    fn wave1_decoupled_t2_buckets_t1_b192_and_min_cost_picker() {
        // 1. Default decoupled 10-bucket Pareto T2 table with (32, 2048) + b224 (static TRT).
        let b_static = default_t2_buckets(true, 64);
        assert_eq!(
            b_static,
            vec![
                (32, 2048),
                (64, 4096),
                (128, 8192),
                (192, 8192),
                (224, 8192),
                (224, 12288),
                (256, 12288),
                (256, 16384),
                (384, 16384),
                (384, 24576),
            ]
        );
        // Min-cost picker: small batch picks (32, 2048); wave at (198, 7000) picks (224, 8192)!
        let pick = |rows: usize, kids: usize| -> (usize, usize) {
            b_static
                .iter()
                .copied()
                .filter(|&(br, bk)| br >= rows && bk >= kids)
                .min_by_key(|&(br, bk)| t2_bucket_cost(br, bk))
                .expect("bucket fits")
        };
        assert_eq!(pick(15, 600), (32, 2048));
        assert_eq!(pick(32, 2048), (32, 2048));
        assert_eq!(pick(33, 1000), (64, 4096));
        assert_eq!(pick(198, 7000), (224, 8192));
        assert_eq!(pick(198, 8191), (224, 8192));
        assert_eq!(pick(198, 8193), (224, 12288));
        assert_eq!(pick(230, 10_000), (256, 12288));
        assert_eq!(pick(230, 14_000), (256, 16384));
        assert_eq!(pick(300, 14_000), (384, 16384));
        assert_eq!(pick(300, 20_000), (384, 24576));

        // 2. Parser supports B:K, BxK, and legacy B*kpr formats + dedup/sort.
        assert_eq!(
            parse_t2_bucket_list("224:8192, 192x8192, 64, 224:8192, 0", 64, true),
            vec![(64, 4096), (192, 8192), (224, 8192)]
        );

        // 3. T1 b192 bucket alignment stop (>= 85% of b128=108.8, b192=163.2, b256=217.6).
        let t1b = [64usize, 128, 192, 256];
        assert!(!should_stop_t1_bucket_align(60, 40, &t1b)); // b64 ignored
        assert!(should_stop_t1_bucket_align(120, 40, &t1b)); // 120 >= 85% of b128, 160 > 128 -> stop at 94%-full b128
        assert!(!should_stop_t1_bucket_align(100, 40, &t1b)); // 100 < 85% of b128
        assert!(!should_stop_t1_bucket_align(150, 50, &t1b)); // 150 < 85% of b192
        assert!(should_stop_t1_bucket_align(170, 40, &t1b)); // 170 >= 85% of b192, 210 > 192
        assert!(!should_stop_t1_bucket_align(170, 20, &t1b)); // 190 <= 192 fits!
        assert!(should_stop_t1_bucket_align(225, 40, &t1b)); // 225 >= 85% of b256, 265 > 256
    }

    #[test]
    fn wave1_compact_slab_k_pack_7bit_and_energy_meta() {
        // 1. Compact T2 slab layout (s36): u8 nfinal/nflags/nreinf, f16 nscal, k_pack LAST, interleaved kid_lv f16[T,2].
        let (b2, t2, ns) = (224usize, 8192usize, N_GLOBAL_SCALARS_S36);
        let (o_c, in_c, out_c) = t2_slab_layout_ext(b2, t2, ns, true, true, true, false);
        let (_o_l, in_l, out_l) = t2_slab_layout_ext(b2, t2, ns, true, true, false, true);
        assert!(in_c < in_l / 3, "compact slab {in_c} must be >3x smaller than legacy {in_l}");
        assert!(out_c <= out_l / 2, "compact output slab {out_c} must be >=2x smaller than legacy {out_l}");
        assert_eq!(o_c.k_pack % SLAB_ALIGN, 0);
        assert_eq!(
            align_up(o_c.k_pack + t2 * size_of::<i32>(), SLAB_ALIGN),
            in_c,
            "k_pack must be placed LAST so H2D can truncate dead kid tail"
        );
        assert!(o_c.kid_lv.expect("kid_lv offset") > o_c.v2);
        assert!(o_c.energy.is_none());

        // 2. Energy-only T2 slab layout.
        let (o_e, in_e, out_e) = t2e_slab_layout(32, ns);
        assert_eq!(o_e.v2, 0);
        assert!(o_e.energy.expect("energy offset") > o_e.v2);
        assert_eq!(in_e % SLAB_ALIGN, 0);
        assert_eq!(out_e % SLAB_ALIGN, 0);

        // 3. 7-bit cell & 7-bit slot round-trip in PackedKid::cell_slot_14 (including k67=66 and future k73=72!).
        for slot in [0usize, 3, 39, 42, 65, 66, 72, 127] {
            for cell in [0usize, 1, 24, CELLS - 1] {
                let pk = PackedKid::pack(cell, slot);
                let cs14 = pk.cell_slot_14();
                assert_eq!((cs14 & 0x7F) as usize, cell);
                assert_eq!(((cs14 >> 7) & 0x7F) as usize, slot);
            }
        }

        // Direct-to-slab k_pack + f16 nscal packing check.
        let mut raw = vec![0x5Au8; in_c + SLAB_ALIGN];
        let align_off = (SLAB_ALIGN - (raw.as_ptr() as usize % SLAB_ALIGN)) % SLAB_ALIGN;
        let base = unsafe { raw.as_mut_ptr().add(align_off) };
        let b_pack = Batch {
            kids_len: vec![2, 0, 1],
            slots: NET_SLOTS_ARB,
            arb: Some(ArbBatch {
                packed_kids: vec![
                    PackedKid::pack(5, 3),
                    PackedKid::pack(48, 66),
                    PackedKid::pack(99.min(CELLS - 1), 45),
                ],
                ..Default::default()
            }),
            ..Default::default()
        };
        let nscal_src = [0.25f32, -0.5, 1.5, 0.125];
        unsafe {
            pack_slab_f32_to_f16_tail(base, o_c.nscal, &nscal_src, 8);
            let written = pack_compact_kids_to_slab(
                base,
                o_c.k_pack,
                6,
                FoldedKidsSrc::from_batch_rows(&b_pack, 0, 3, 0),
            );
            assert_eq!(written, 3);
            let got_ns = from_raw_parts(base.add(o_c.nscal) as *const f16, 8);
            for (i, &w) in nscal_src.iter().enumerate() {
                assert_eq!(got_ns[i], f16::from_f32(w));
            }
            assert!(got_ns[4..].iter().all(|&x| x == f16::ZERO));
            let got_kp = from_raw_parts(base.add(o_c.k_pack) as *const i32, 6);
            assert_eq!(got_kp[0], (3 << 7) | 5);
            assert_eq!(got_kp[1], (66 << 7) | 48);
            assert_eq!(got_kp[2], (2 << 14) | (45 << 7) | 99.min(CELLS - 1) as i32);
            // Tail beyond `written` is intentionally untouched for tail-truncated H2D DMA.
            assert_eq!(&got_kp[3..6], &[0x5A5A_5A5A; 3]);
        }

        // 4. Profile strings, cache name isolation (`arbc48` vs `arbf48`), and parse_model_meta.
        assert_eq!(ut0_pack_len(48), 75 * 48 + 1200);
        let prof_c = tier2_profile_str_arb_compact(224, 8192, 4096, 48, 22);
        assert!(prof_c.contains("ut0_pack:4096x4800"));
        assert!(prof_c.contains("nscal:224x22"));
        assert!(prof_c.contains("k_pack:8192"));
        let prof_e = tier2_energy_profile_str(32, 4096, 48, 22);
        assert!(prof_e.contains("ut0_pack:4096x4800"));
        assert!(prof_e.contains("nscal:32x22"));
        assert!(!prof_e.contains("k_pack"));

        let cname_c = trt_cache_name_ext("tier2_st_u4096_b224_k8192", 25, 22, 67, true, true, true, 48, D_UNIT);
        let cname_f = trt_cache_name_ext("tier2_st_u4096_b224_k8192", 25, 22, 67, true, true, false, 48, D_UNIT);
        assert!(cname_c.contains("_arbc48_"));
        assert!(cname_f.contains("_arbf48_"));
        assert_ne!(cname_c, cname_f);

        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = temp_dir().join(format!("lattice_ort_w1_meta_{}_{stamp}", process_id()));
        create_dir_all(&dir).unwrap();
        write_file(
            dir.join("lattice.json"),
            r#"{"c_trunk":128,"trunk_gather":true,"arb_roster":true,"arb_folded":true,"arb_compact":true,"split_ehead":true,"c_hs":48,"d_unit":15,"n_global_scalars":22,"per_side_necro":true,"lv_slots":67}"#,
        )
        .unwrap();
        write_file(dir.join("tier2_energy.onnx"), b"stub").unwrap();
        let meta = parse_model_meta(&dir).unwrap();
        assert!(meta.arb_folded && meta.arb_compact && meta.has_t2_energy);
        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn wave23_off_runner_kid_lv_and_nscal_f16_bit_exact() {
        // 1. Bit-exact `kid_lv: f16[K, 2]` off-runner unpacking across all (tau, temp) regimes,
        //    including zero-kid rows, subnormals, -0.0, and multi-job `split_outputs` slicing.
        let raw_pairs: Vec<(f16, f16)> = vec![
            (f16::from_f32(1.25), f16::from_f32(-0.5)),
            (f16::from_f32(-0.0), f16::from_f32(0.0)),
            (f16::from_bits(0x0001), f16::from_f32(0.9995)),
            (f16::from_f32(-3.75), f16::from_f32(0.125)),
            (f16::from_f32(6.5), f16::from_f32(-0.875)),
        ];
        let mut flat_klv = Vec::with_capacity(raw_pairs.len() * 2);
        let mut ref_logit = Vec::with_capacity(raw_pairs.len());
        let mut ref_value = Vec::with_capacity(raw_pairs.len());
        for &(l, v) in &raw_pairs {
            flat_klv.push(l);
            flat_klv.push(v);
            ref_logit.push(l.to_f32());
            ref_value.push(v.to_f32());
        }

        for (tau, temp) in [(0.0f32, 1.0f32), (0.0, 1.5), (0.25, 1.0)] {
            // Multi-job merged batch: job 0 has 2 rows (2 kids + 0 kids), job 1 has 2 rows (0 kids + 3 kids).
            let mut scratch = RunScratch::default();
            scratch.out_kid_lv = flat_klv.clone();
            scratch.out_v2 = vec![0.1, 0.2, 0.3, 0.4];
            scratch.out_energy = vec![f32::NAN; 4];
            let all = Batch {
                kids_len: vec![2, 0, 0, 3],
                ..Default::default()
            };
            let (tx0, sl0) = ReplySlot::new();
            let (tx1, sl1) = ReplySlot::new();
            let mut txs = vec![tx0, tx1];
            let mut rec = vec![
                (Batch::default(), Outs::default()),
                (Batch::default(), Outs::default()),
            ];
            let sizes = [(0usize, 0usize, 2usize, 2usize), (0, 0, 2, 3)];
            split_outputs(&all, &mut scratch, &sizes, &mut txs, &mut rec);
            let o0 = sl0.recv().unwrap();
            let o1 = sl1.recv().unwrap();
            assert_eq!(o0.kid_lv_slice().unwrap().len(), 4);
            assert_eq!(o1.kid_lv_slice().unwrap().len(), 6);
            let (ex0, _) = unpack(o0, 2, 0, &[None, None], &[], &[], &[], tau, temp);
            let (ex1, _) = unpack(o1, 2, 0, &[None, None], &[], &[], &[], tau, temp);

            // Reference path using pre-converted `f32` `out_logit`/`out_value`.
            let o_ref = Outs {
                logit: ref_logit.clone(),
                value: ref_value.clone(),
                kids_len: vec![2, 0, 0, 3],
                v2: vec![0.1, 0.2, 0.3, 0.4],
                energy: vec![f32::NAN; 4],
                ..Default::default()
            };
            let (ex_ref, _) =
                unpack(o_ref, 4, 0, &[None, None, None, None], &[], &[], &[], tau, temp);
            let got: Vec<ExpandOut> = ex0.into_iter().chain(ex1).collect();
            assert_eq!(got.len(), ex_ref.len());
            for (g, r) in got.iter().zip(ex_ref.iter()) {
                assert_eq!(
                    g.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    r.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "off-runner kid_lv logits must be bit-exact (tau={tau}, temp={temp})"
                );
                assert_eq!(
                    g.values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    r.values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "off-runner kid_lv values must be bit-exact (tau={tau}, temp={temp})"
                );
            }
        }

        // 2. Worker-narrowed `ArbBatch::nscal_f16` round-trips bit-exactly through
        //    `push_t2_row`, `merge_jobs`, `split_independent_mixed_batch`, and `extract_arb_t2_sub_batch`.
        let ns = N_GLOBAL_SCALARS_S50;
        let dummy_t0 = Arc::new(T0Out {
            ctx: [0.0; T0_CTX_DIM],
            slot: [[0.0; T0_SLOT_DIM]; MAX_ROSTER_SLOTS],
            rtbl_flat: vec![0.0; MAX_ROSTER_SLOTS * D_UNIT_SPELLS].into_boxed_slice(),
            rnecro_flat: vec![0.0; 2 * D_UNIT_SPELLS].into_boxed_slice(),
            folded: None,
        });
        let mk_meta = |h: u64| {
            Arc::new(ArbTurnMeta {
                unfolded: None,
                t0: Arc::clone(&dummy_t0),
                roster_hash64: h,
                avail: [0xFF, 0xAA],
                necros: [NECRO_BASIC; 2],
            })
        };
        let mk_node = |seed: f32| {
            let mut nscal = [0.0f32; N_GLOBAL_SCALARS];
            for (i, v) in nscal.iter_mut().take(ns).enumerate() {
                *v = seed + (i as f32) * 0.125 - 1.5;
            }
            ArbNodeInputs {
                nfinal: [0u8; CELLS],
                nflags: [0u8; CELLS],
                nreinf: [[0u8; 2]; MAX_ROSTER_SLOTS],
                nscal,
                nspell: [[0u8; NUM_SPELLS]; RSPELL_CHANNELS],
                ndur: [[0u8; RDUR_CHANNELS]; CELLS],
            }
        };
        let tr: Trunk = vec![f16::ONE; 8].into();
        let node0 = mk_node(0.25);
        let node1 = mk_node(-2.5);
        let mut b0 = Batch {
            n_scalars: ns,
            slots: NET_SLOTS_ARB_K98,
            ..Default::default()
        };
        let mut a0 = ArbBatch::default();
        a0.push_t2_row(mk_meta(11), &node0, &mut b0.nscal, ns, true);
        b0.trunk.push(TrunkSrc::Given(tr.clone()));
        b0.kids_len.push(0);
        b0.arb = Some(a0);
        assert!(b0.nscal.is_empty(), "compact push_t2_row must not populate f32 b.nscal");

        let mut b1 = Batch {
            n_scalars: ns,
            slots: NET_SLOTS_ARB_K98,
            ..Default::default()
        };
        let mut a1 = ArbBatch::default();
        a1.push_t2_row(mk_meta(22), &node1, &mut b1.nscal, ns, true);
        b1.trunk.push(TrunkSrc::Given(tr.clone()));
        b1.kids_len.push(1);
        a1.packed_kids.push(PackedKid::pack(3, 5));
        b1.arb = Some(a1);

        let (tx0, _r0) = ReplySlot::new();
        let (tx1, _r1) = ReplySlot::new();
        let mut jobs = vec![
            Job {
                batch: b0,
                out: Outs::default(),
                tx: tx0,
                enqueued_at: Instant::now(),
            },
            Job {
                batch: b1,
                out: Outs::default(),
                tx: tx1,
                enqueued_at: Instant::now(),
            },
        ];
        let mut sizes = Vec::new();
        let mut txs = Vec::new();
        let mut rec = Vec::new();
        let mut merged = Batch::default();
        merge_jobs(&mut jobs, &mut sizes, &mut txs, &mut rec, &mut merged);
        let m_arb = merged.arb.as_ref().unwrap();
        assert!(merged.nscal.is_empty());
        assert_eq!(m_arb.nscal_f16.len(), 2 * ns);
        for i in 0..ns {
            assert_eq!(m_arb.nscal_f16[i].to_bits(), f16::from_f32(node0.nscal[i]).to_bits());
            assert_eq!(
                m_arb.nscal_f16[ns + i].to_bits(),
                f16::from_f32(node1.nscal[i]).to_bits()
            );
        }

        // Sub-batch extraction for mixed energy/expand split keeps exact `nscal_f16` bits.
        let sub = extract_arb_t2_sub_batch(&merged, m_arb, &[1], true);
        let sub_arb = sub.arb.as_ref().unwrap();
        assert!(sub.nscal.is_empty());
        assert_eq!(sub_arb.nscal_f16.len(), ns);
        for i in 0..ns {
            assert_eq!(
                sub_arb.nscal_f16[i].to_bits(),
                f16::from_f32(node1.nscal[i]).to_bits()
            );
        }
    }

    #[test]
    fn wave23_active_slice_h2d_bounds_and_tail_thresholds() {
        let t2_row_s50 = t2_compact_row_bytes(N_GLOBAL_SCALARS_S50, true);
        let t1_row_s50 = t1_arb_row_bytes(N_GLOBAL_SCALARS_S50, D_UNIT_SPELLS, true, true);
        assert!(t2_row_s50 > 0);
        assert!(t1_row_s50 > t2_row_s50);

        // Full bucket always uses single-slab 1-DMA.
        assert!(!should_use_active_slice_h2d_with_mode(
            64,
            64,
            t2_row_s50,
            ActiveSliceMode::Auto
        ));
        assert!(!should_use_active_slice_h2d_with_mode(
            256,
            256,
            t1_row_s50,
            ActiveSliceMode::Force
        ));
        // Small padded tail (< 32 KB) stays on single-slab 1-DMA in Auto, but triggers in Force.
        assert!(!should_use_active_slice_h2d_with_mode(
            58,
            64,
            t2_row_s50,
            ActiveSliceMode::Auto
        ));
        assert!(should_use_active_slice_h2d_with_mode(
            58,
            64,
            t2_row_s50,
            ActiveSliceMode::Force
        ));
        // Large padded tail (>= 32 KB) switches to active-slice-only copies in Auto, disabled in Off.
        assert!(should_use_active_slice_h2d_with_mode(
            58,
            128,
            t2_row_s50,
            ActiveSliceMode::Auto
        ));
        assert!(!should_use_active_slice_h2d_with_mode(
            58,
            128,
            t2_row_s50,
            ActiveSliceMode::Off
        ));
        assert!(should_use_active_slice_h2d_with_mode(
            65,
            192,
            t2_row_s50,
            ActiveSliceMode::Auto
        ));
        assert!(should_use_active_slice_h2d_with_mode(
            30,
            64,
            t1_row_s50,
            ActiveSliceMode::Auto
        ));
        assert!(should_use_active_slice_h2d_with_mode(
            140,
            256,
            t1_row_s50,
            ActiveSliceMode::Auto
        ));
        // Env parser for LATTICE_ACTIVE_SLICE_H2D.
        assert_eq!(parse_active_slice_mode(None), ActiveSliceMode::Auto);
        assert_eq!(parse_active_slice_mode(Some("1")), ActiveSliceMode::Auto);
        assert_eq!(parse_active_slice_mode(Some("0")), ActiveSliceMode::Off);
        assert_eq!(parse_active_slice_mode(Some("false")), ActiveSliceMode::Off);
        assert_eq!(parse_active_slice_mode(Some("force")), ActiveSliceMode::Force);
        assert_eq!(parse_active_slice_mode(Some("ALWAYS")), ActiveSliceMode::Force);

        // Active-slice pack helpers (`cap == src.len()`) never write past active bounds,
        // while `hidx` padding fills all `b` entries with `hidx_pad` for `HsCache` safety.
        let mut buf = vec![0xA5u8; 512];
        let align_off = (SLAB_ALIGN - (buf.as_ptr() as usize % SLAB_ALIGN)) % SLAB_ALIGN;
        let base = unsafe { buf.as_mut_ptr().add(align_off) };
        let hidx = [7i32, 3, 9];
        unsafe {
            pack_slab_i32_tail(base, 0, &hidx, 6, hidx[0]);
            let got = from_raw_parts(base as *const i32, 6);
            assert_eq!(got, &[7, 3, 9, 7, 7, 7]);
            // Guard byte immediately after the 6 i32s (24 bytes) stays untouched.
            assert_eq!(*base.add(24), 0xA5);

            // Active-only u8->i32 pack writes exact `src.len()` elements without touching tail.
            let src_u8 = [1u8, 2, 26];
            pack_slab_u8_to_i32_tail(base, 32, &src_u8, src_u8.len());
            let got_u8 = from_raw_parts(base.add(32) as *const i32, 3);
            assert_eq!(got_u8, &[1, 2, 26]);
            assert_eq!(*base.add(32 + 12), 0xA5);
        }
    }

    #[test]
    fn wave23_hs_cache_d2d_two_sessions_and_eviction_safety() {
        let mk_trunk = |v: f32| -> Trunk { vec![f16::from_f32(v); 16].into() };
        let dummy_t0 = Arc::new(T0Out {
            ctx: [0.0; T0_CTX_DIM],
            slot: [[0.0; T0_SLOT_DIM]; MAX_ROSTER_SLOTS],
            rtbl_flat: vec![0.0; MAX_ROSTER_SLOTS * D_UNIT_LEGACY].into_boxed_slice(),
            rnecro_flat: vec![0.0; 2 * D_UNIT_LEGACY].into_boxed_slice(),
            folded: None,
        });
        let mk_meta = |h: u64| {
            Arc::new(ArbTurnMeta {
                unfolded: None,
                t0: Arc::clone(&dummy_t0),
                roster_hash64: h,
                avail: [1, 2],
                necros: [NECRO_BASIC; 2],
            })
        };

        // 1. Arb mode D2D -> `hs_only_map` -> atomic single-owner T2 claim -> zero `yh_base` H2D,
        //    plus concurrent `LATTICE_SESSIONS=2` race safety and deduplication on `release`.
        let mut hc = HsCache::with_d2d_reserve(8, 2);
        let tr0 = mk_trunk(1.0);
        let tr1 = mk_trunk(2.0);
        let m0 = mk_meta(100);
        let m1 = mk_meta(200);
        let kmeta = [T1KeyMeta::from_turn_meta(&m0), T1KeyMeta::from_turn_meta(&m1)];
        let mut d2d_slots = Vec::new();
        hc.acquire_d2d(2, &mut d2d_slots);
        assert_eq!(d2d_slots.len(), 2);
        assert_eq!(hc.pinned_slots, 2);
        hc.release_d2d(&d2d_slots, &[tr0.clone(), tr1.clone()], Some(&kmeta), false, true);
        assert_eq!(hc.pinned_slots, 0);
        assert_eq!(hc.hs_only_map.len(), 2);
        assert!(hc.map.is_empty());

        // Runner 0 claims tr0 (duplicated twice in batch) + tr1 from `hs_only_map`:
        // `hb0.uploads` MUST be empty (`0` `yh_base` H2D!), `hb0.arb_uploads` has 2 slots!
        let mut hidx0 = Vec::new();
        let mut hb0 = HsBatch::default();
        let batch0 = [
            TrunkSrc::Given(tr0.clone()),
            TrunkSrc::Given(tr0.clone()),
            TrunkSrc::Given(tr1.clone()),
        ];
        let meta0 = [Arc::clone(&m0), Arc::clone(&m0), Arc::clone(&m1)];
        let (hits0, hs_ups0) = hc.acquire(&batch0, Some(&meta0), &[], 0, 3, &mut hidx0, &mut hb0);
        assert_eq!(hits0, 0);
        assert_eq!(hs_ups0, 0, "D2D hits must skip yh_base H2D upload");
        assert!(hb0.uploads.is_empty());
        assert_eq!(hb0.arb_uploads.len(), 2);
        assert_eq!(hb0.d2d_hits, 2);
        assert_eq!(hidx0[0], hidx0[1]);
        assert_ne!(hidx0[0], hidx0[2]);
        assert!(hc.hs_only_map.is_empty(), "claimed slots must be removed from hs_only_map");

        // Concurrent Runner 1 requests tr0 BEFORE Runner 0 calls `release`: must NOT touch Runner 0's slot!
        let mut hidx1 = Vec::new();
        let mut hb1 = HsBatch::default();
        let batch1 = [TrunkSrc::Given(tr0.clone())];
        let meta1 = [Arc::clone(&m0)];
        let (hits1, hs_ups1) = hc.acquire(&batch1, Some(&meta1), &[], 0, 1, &mut hidx1, &mut hb1);
        assert_eq!(hits1, 0);
        assert_eq!(hs_ups1, 1);
        assert_ne!(hidx1[0], hidx0[0], "LATTICE_SESSIONS=2 runners must use disjoint slots in flight");

        // Runner 0 publishes first, then Runner 1 publishes (duplicate slot freed cleanly).
        hc.release(&mut hb0, true);
        hc.release(&mut hb1, true);
        assert_eq!(hc.pinned_slots, 0);
        assert!(hc.slots[hidx1[0] as usize].is_none());

        // Subsequent T2 acquire for tr0 + tr1 is a 100% full hit (0 hs uploads, 0 arb uploads).
        let (hits2, hs_ups2) = hc.acquire(&batch0, Some(&meta0), &[], 0, 3, &mut hidx0, &mut hb0);
        assert_eq!(hits2, 3);
        assert_eq!(hs_ups2, 0);
        assert!(hb0.arb_uploads.is_empty());
        hc.release(&mut hb0, true);

        // 2. Non-arb `publish_to_full_map = true` hits `map` immediately on first T2 acquire.
        let mut hc_classic = HsCache::with_d2d_reserve(6, 1);
        let tr_c = mk_trunk(3.0);
        hc_classic.acquire_d2d(1, &mut d2d_slots);
        hc_classic.release_d2d(&d2d_slots, &[tr_c.clone()], None, true, true);
        let (hc_hits, hc_ups) = hc_classic.acquire(
            &[TrunkSrc::Given(tr_c)],
            None,
            &[],
            0,
            1,
            &mut hidx0,
            &mut hb0,
        );
        assert_eq!(hc_hits, 1);
        assert_eq!(hc_ups, 0);
        hc_classic.release(&mut hb0, true);

        // 3. Eviction safety + reserve bound: `d2d_reserve` leaves guaranteed room for sibling runner,
        //    and evicting an unconsumed `hs_only_map` slot cleanly falls back to cold miss H2D.
        let mut hc_ev = HsCache::with_d2d_reserve(4, 2);
        let trs: Vec<Trunk> = (0..5).map(|i| mk_trunk(10.0 + i as f32)).collect();
        let ms: Vec<Arc<ArbTurnMeta>> = (0..5).map(|i| mk_meta(500 + i)).collect();
        let km: Vec<T1KeyMeta> = ms.iter().map(|m| T1KeyMeta::from_turn_meta(m)).collect();
        // Only 4 - 2 = 2 slots may be claimed by `acquire_d2d` (leaving 2 reserved!).
        hc_ev.acquire_d2d(4, &mut d2d_slots);
        assert_eq!(d2d_slots.len(), 2);
        hc_ev.release_d2d(&d2d_slots, &trs[..2], Some(&km[..2]), false, true);
        assert_eq!(hc_ev.hs_only_map.len(), 2);
        // Fill all 4 slots with hot T2 misses (tr[2], tr[3], tr[4], plus tr[1] evicted if needed).
        for idx in 2..5 {
            let _ = hc_ev.acquire(
                &[TrunkSrc::Given(trs[idx].clone())],
                Some(&[Arc::clone(&ms[idx])]),
                &[],
                0,
                1,
                &mut hidx0,
                &mut hb0,
            );
            hc_ev.release(&mut hb0, true);
        }
        // At least one of trs[0..2] was evicted from `hs_only_map`; acquiring both must succeed cleanly.
        let (_, _) = hc_ev.acquire(
            &[TrunkSrc::Given(trs[0].clone()), TrunkSrc::Given(trs[1].clone())],
            Some(&[Arc::clone(&ms[0]), Arc::clone(&ms[1])]),
            &[],
            0,
            2,
            &mut hidx0,
            &mut hb0,
        );
        assert!(
            hb0.uploads.len() + hb0.d2d_hits == 2,
            "each unmapped trunk must resolve via either cold H2D or surviving D2D"
        );
        hc_ev.release(&mut hb0, true);

        // 4. Error rollback (`publish_ok = false`) leaks zero pins or map entries.
        hc_ev.acquire_d2d(2, &mut d2d_slots);
        assert!(hc_ev.pinned_slots > 0);
        hc_ev.release_d2d(&d2d_slots, &[], None, false, false);
        assert_eq!(hc_ev.pinned_slots, 0);
        assert!(hc_ev.in_use.iter().all(|&c| c == 0));
    }

    #[test]
    fn wave23_t1_quant_fp16_int8_fp8_cache_isolation() {
        // 1. Pairwise distinct `.trt_cache` names and timing subdirs for FP16 vs INT8 vs FP8.
        let s_fp16 = trt_t1_cache_stem("tier1_st_b256", T1Quant::Fp16);
        let s_int8 = trt_t1_cache_stem("tier1_st_b256", T1Quant::Int8);
        let s_fp8 = trt_t1_cache_stem("tier1_st_b256", T1Quant::Fp8);
        assert_eq!(s_fp16, "tier1_st_b256");
        assert_eq!(s_int8, "tier1_st_b256_i8");
        assert_eq!(s_fp8, "tier1_st_b256_f8");

        let c_fp16 = trt_cache_name_ext(&s_fp16, 25, N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K104, true, true, true, 48, D_UNIT_SPELLS_FULL);
        let c_int8 = trt_cache_name_ext(&s_int8, 25, N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K104, true, true, true, 48, D_UNIT_SPELLS_FULL);
        let c_fp8 = trt_cache_name_ext(&s_fp8, 25, N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K104, true, true, true, 48, D_UNIT_SPELLS_FULL);
        assert_ne!(c_fp16, c_int8);
        assert_ne!(c_fp16, c_fp8);
        assert_ne!(c_int8, c_fp8);
        assert!(c_fp8.ends_with(".trt_cache"));

        let a_fp16 = trt_arch_sig_with_quant(25, N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K104, true, true, true, 48, D_UNIT_SPELLS_FULL, T1Quant::Fp16);
        let a_int8 = trt_arch_sig_with_quant(25, N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K104, true, true, true, 48, D_UNIT_SPELLS_FULL, T1Quant::Int8);
        let a_fp8 = trt_arch_sig_with_quant(25, N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K104, true, true, true, 48, D_UNIT_SPELLS_FULL, T1Quant::Fp8);
        assert_eq!(a_fp16, "arbc48_s50_k104_d20");
        assert_eq!(a_int8, "arbc48_s50_k104_d20_i8");
        assert_eq!(a_fp8, "arbc48_s50_k104_d20_f8");

        // 2. Kill-switch + metadata parsing for `t1_fp8` and `t1_quant` + mutual-exclusion guard.
        assert!(!t1_fp8_enabled_with_env(false, None));
        assert!(t1_fp8_enabled_with_env(true, None));
        assert!(t1_fp8_enabled_with_env(true, Some("1")));
        assert!(!t1_fp8_enabled_with_env(true, Some("0")));
        assert!(!t1_fp8_enabled_with_env(true, Some("false")));

        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = temp_dir().join(format!("lattice_ort_t1_fp8_{}_{stamp}", process_id()));
        let d_fp8 = root.join("fp8");
        let d_qstr = root.join("qstr");
        let d_both = root.join("both");
        for d in [&d_fp8, &d_qstr, &d_both] {
            create_dir_all(d).unwrap();
        }
        write_file(
            d_fp8.join("lattice.json"),
            r#"{"c_trunk": 96, "trunk_gather": true, "arb_roster": true, "arb_folded": true, "c_hs": 48, "t1_fp8": true}"#,
        )
        .unwrap();
        write_file(
            d_qstr.join("lattice.json"),
            r#"{"c_trunk": 96, "trunk_gather": true, "arb_roster": true, "arb_folded": true, "c_hs": 48}"#,
        )
        .unwrap();
        write_file(d_qstr.join("meta.json"), r#"{"t1_quant": "fp8"}"#).unwrap();
        write_file(
            d_both.join("lattice.json"),
            r#"{"c_trunk": 96, "trunk_gather": true, "arb_roster": true, "arb_folded": true, "c_hs": 48, "t1_int8": true, "t1_fp8": true}"#,
        )
        .unwrap();

        let m_fp8 = parse_model_meta(&d_fp8).unwrap();
        assert_eq!(m_fp8.t1_quant(), T1Quant::Fp8);
        assert!(m_fp8.t1_fp8 && !m_fp8.t1_int8);
        let m_qstr = parse_model_meta(&d_qstr).unwrap();
        assert_eq!(m_qstr.t1_quant(), T1Quant::Fp8);
        assert!(parse_model_meta(&d_both).is_err());

        let _ = remove_dir_all(&root);
    }

    /// GPU-gated deterministic bit-exact digest & `LATTICE_SESSIONS=2` stress test for
    /// Wave-23 D2D + active-slice H2D + off-runner `kid_lv`/`nscal_f16`.
    /// Run 4 times on a quiet GPU host with `LATTICE_DIR=<model_dir>` and
    /// `(LATTICE_HS_D2D={0,1}, LATTICE_ACTIVE_SLICE_H2D={0,force})` and compare digests.
    #[test]
    #[ignore]
    fn wave23_gpu_d2d_active_slice_digest_and_two_session_stress() {
        let Ok(dir_str) = env_var("LATTICE_DIR") else {
            eprintln!("set LATTICE_DIR");
            return;
        };
        let dir = Path::new(&dir_str);
        let meta = parse_model_meta(dir).expect("parse lattice.json");
        let eval = Arc::new(OrtLatticeEval::load(dir, "trt", true, 2).expect("load 2-session TRT"));

        let spells_on = is_spells_model(meta.n_scalars);
        let spell_mask = if meta.d_unit >= D_UNIT_SPELLS_FULL {
            WAVE6_SPELL_MASK
        } else {
            WAVE2_SPELL_MASK
        };
        let mut states = Vec::with_capacity(24);
        for seed in 0u64..24 {
            let mut rng = ChaCha8Rng::seed_from_u64(0x5723_0001 + seed);
            let (gy, water) = generate_random_map(&mut rng, true);
            let mut st = MinionsState::with_map(gy, water);
            if meta.arb_roster {
                let (tbl, avail) = sample_roster(&mut rng, RosterKind::Random);
                st.roster = tbl;
                st.avail = avail;
                if meta.per_side_necro {
                    st.necros = [NECRO_BASIC, NECRO_RANGED];
                }
            }
            if spells_on {
                st.spells_enabled = true;
                st.spells = Some(Box::new(SpellState::new(
                    spell_mask,
                    false,
                    0x5723_0001 + seed,
                )));
            }
            st.prime_nw_hist();
            states.push(StepState::begin(&st, seed));
        }

        let fnv_f32 = |h: &mut u64, x: f32| {
            let bits = if x.is_nan() { 0x7fc0_0000u32 } else { x.to_bits() };
            for b in bits.to_le_bytes() {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let fnv_f16 = |h: &mut u64, x: f16| {
            for b in x.to_bits().to_le_bytes() {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };

        // 1. Pure-T1 batch (24 states, need_trunk=true) -> exercises D2D staging + active-slice T1 in.
        let s_refs: Vec<&StepState> = states.iter().collect();
        let (_, vals1) = eval.both(&[], &s_refs).expect("T1 batch");
        assert_eq!(vals1.len(), states.len());
        let mut h_v1 = 0xcbf2_9ce4_8422_2325u64;
        let mut h_tr = 0xcbf2_9ce4_8422_2325u64;
        let trunks: Vec<Trunk> = vals1
            .iter()
            .map(|v| {
                fnv_f32(&mut h_v1, v.v);
                let tr = v.trunk.as_ref().expect("T1 trunk").clone();
                for &x in tr.iter() {
                    fnv_f16(&mut h_tr, x);
                }
                tr
            })
            .collect();

        // 2. T2 expand + T2E zero-kid batch reusing the freshly staged trunks -> exercises D2D hits +
        //    off-runner `nscal_f16` + off-runner `kid_lv` + active-slice T2/T2E in.
        let sample_slots: Vec<Vec<(u8, u8)>> = (0..states.len())
            .map(|i| {
                if i % 4 == 0 {
                    Vec::new()
                } else {
                    vec![(0u8, 0u8), (1, 1), ((i as u8 * 3) % (CELLS as u8), 2)]
                }
            })
            .collect();
        let reqs: Vec<ExpandReq> = states
            .iter()
            .enumerate()
            .map(|(i, s)| ExpandReq {
                root: s,
                node: s,
                slots: &sample_slots[i],
                trunk: Some(trunks[i].clone()),
            })
            .collect();
        let (ex_ref, _) = eval.both(&reqs, &[]).expect("T2/T2E batch");
        let mut h_t2 = 0xcbf2_9ce4_8422_2325u64;
        for o in &ex_ref {
            fnv_f32(&mut h_t2, o.value);
            fnv_f32(&mut h_t2, o.energy);
            for &l in &o.logits {
                fnv_f32(&mut h_t2, l);
            }
            for &v in &o.values {
                fnv_f32(&mut h_t2, v);
            }
        }

        // 3. Mixed T1+T2 batch (`trunk: None`, `TrunkSrc::Row`) -> exercises same-batch D2D -> T2 hit.
        let mixed_reqs: Vec<ExpandReq> = states[..8]
            .iter()
            .enumerate()
            .map(|(i, s)| ExpandReq {
                root: s,
                node: s,
                slots: &sample_slots[i],
                trunk: None,
            })
            .collect();
        let (ex_mix, _) = eval.both(&mixed_reqs, &[]).expect("mixed batch");
        let mut h_mix = 0xcbf2_9ce4_8422_2325u64;
        for (i, o) in ex_mix.iter().enumerate() {
            assert_eq!(o.value.to_bits(), ex_ref[i].value.to_bits());
            assert_eq!(
                o.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ex_ref[i].logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                o.values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                ex_ref[i].values.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            fnv_f32(&mut h_mix, o.value);
            fnv_f32(&mut h_mix, o.energy);
        }

        // 4. `LATTICE_SESSIONS=2` concurrent stress across 8 worker threads (200 total submits).
        let states_arc = Arc::new(states);
        let trunks_arc = Arc::new(trunks);
        let slots_arc = Arc::new(sample_slots);
        let ex_ref_arc = Arc::new(ex_ref);
        let vals_ref_arc = Arc::new(vals1);
        thread_scope(|sc| {
            for tid in 0..8usize {
                let ev = Arc::clone(&eval);
                let sts = Arc::clone(&states_arc);
                let trs = Arc::clone(&trunks_arc);
                let sls = Arc::clone(&slots_arc);
                let erf = Arc::clone(&ex_ref_arc);
                let vrf = Arc::clone(&vals_ref_arc);
                sc.spawn(move || {
                    for round in 0..25usize {
                        let base = (tid * 3 + round) % sts.len();
                        let idxs = [base, (base + 5) % sts.len(), (base + 11) % sts.len()];
                        let t1_s: Vec<&StepState> = idxs.iter().map(|&k| &sts[k]).collect();
                        let t2_r: Vec<ExpandReq> = idxs
                            .iter()
                            .map(|&k| ExpandReq {
                                root: &sts[k],
                                node: &sts[k],
                                slots: &sls[k],
                                trunk: Some(trs[k].clone()),
                            })
                            .collect();
                        let need_tr = [round % 2 == 0, true, false];
                        let (got_ex, got_v) = ev
                            .submit_with_trunks(&t2_r, &t1_s, &need_tr)
                            .expect("submit")
                            .wait()
                            .expect("wait");
                        for (j, &k) in idxs.iter().enumerate() {
                            assert_eq!(got_v[j].v.to_bits(), vrf[k].v.to_bits());
                            assert_eq!(got_ex[j].value.to_bits(), erf[k].value.to_bits());
                            assert_eq!(
                                got_ex[j].logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                erf[k].logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                            );
                        }
                    }
                });
            }
        });

        eprintln!(
            "WAVE23_GPU_DIGEST d2d={} active_slice={:?} v1=0x{h_v1:016x} h=0x{h_tr:016x} t2=0x{h_t2:016x} mixed=0x{h_mix:016x}{}",
            hs_d2d_on(),
            active_slice_mode(),
            hs_cache_report()
        );
    }

    #[test]
    fn wave1_off_runner_trunk_materialization_and_dedup() {
        let stride = 8usize;
        let mut scratch = RunScratch::default();
        scratch.out_v1 = vec![0.25, 0.75, 0.5];
        scratch.out_h_stride = stride;
        scratch.out_h_flat = (0..2 * stride)
            .map(|i| f16::from_f32((i as f32) * 0.5 + 1.0))
            .collect();
        scratch.out_h.clear(); // Off-runner mode: out_h stays empty on runner!
        scratch.out_v2 = vec![0.1, 0.2, 0.3];
        scratch.out_energy = vec![-1.0, -2.0, -3.0];
        scratch.out_logit = vec![1.0, 2.0, 3.0];
        scratch.out_value = vec![0.4, 0.5, 0.6];

        let mut b = Batch::default();
        b.n1 = 3;
        b.n1_val_only = 1; // 2 trunk-needed rows + 1 value-only row
        b.kids_len = vec![1, 1, 1];
        b.kids_flat = vec![0, 0, 0];
        let (tx, sl) = ReplySlot::new();
        let job = Job {
            batch: b,
            out: Outs::default(),
            tx,
            enqueued_at: Instant::now(),
        };
        split_outputs_single(job, &mut scratch);
        let o = sl.recv().unwrap();
        assert!(o.h.is_empty(), "runner must not allocate Arc<[f16]> trunks");
        // Request 0 and 2 share root 0, request 1 uses root 1; state 0 also uses root 0.
        let (outs, vals) = unpack(
            o,
            3,
            2,
            &[Some(0), Some(1), Some(0)],
            &[0.0, 0.0, 0.0],
            &[0, 1],
            &[2],
            0.0,
            1.0,
        );
        let tr_r0_a = outs[0].trunk.as_ref().expect("req 0 trunk");
        let tr_r1 = outs[1].trunk.as_ref().expect("req 1 trunk");
        let tr_r0_b = outs[2].trunk.as_ref().expect("req 2 trunk");
        let tr_v0 = vals[0].trunk.as_ref().expect("val 0 trunk");
        let tr_v1 = vals[1].trunk.as_ref().expect("val 1 trunk");
        assert!(vals[2].trunk.is_none());
        // Deduplicated Arc<[f16]> pointer identity across repeated root 0 & val 0!
        assert!(Arc::ptr_eq(tr_r0_a, tr_r0_b));
        assert!(Arc::ptr_eq(tr_r0_a, tr_v0));
        assert!(Arc::ptr_eq(tr_r1, tr_v1));
        assert_eq!(tr_r0_a.len(), stride);
        assert_eq!(tr_r0_a[0], f16::from_f32(1.0));
        assert_eq!(tr_r1[0], f16::from_f32(1.0 + (stride as f32) * 0.5));
        assert_eq!(vals[0].v, 0.25);
        assert_eq!(vals[1].v, 0.75);
        assert_eq!(vals[2].v, 0.5);
    }

    #[test]
    fn wave1_cpu_ort_legacy_vs_compact_and_mixed_energy_parity() {
        let (Ok(dir_leg), Ok(dir_cmp)) = (
            env_var("LATTICE_TEST_LEGACY_DIR"),
            env_var("LATTICE_TEST_COMPACT_DIR"),
        ) else {
            return;
        };
        let meta_leg = parse_model_meta(Path::new(&dir_leg)).unwrap();
        let meta_cmp = parse_model_meta(Path::new(&dir_cmp)).unwrap();
        assert!(meta_leg.arb_folded && !meta_leg.arb_compact);
        assert!(meta_cmp.arb_folded && meta_cmp.arb_compact && meta_cmp.has_t2_energy);
        let eval_leg = OrtLatticeEval::load(Path::new(&dir_leg), "cpu", false, 1).unwrap();
        let eval_cmp = OrtLatticeEval::load(Path::new(&dir_cmp), "cpu", false, 1).unwrap();
        assert!(eval_leg.arb_folded && eval_cmp.arb_folded);

        let mut rng = ChaCha8Rng::seed_from_u64(0x5731_0642_CAFE);
        let mut max_v1 = 0.0f32;
        let mut max_v2 = 0.0f32;
        let mut max_en = 0.0f32;
        let mut max_lg = 0.0f32;
        let mut max_vl = 0.0f32;

        for trial in 0..4u64 {
            let (roster, avail) = sample_roster(&mut rng, RosterKind::TechlineVar);
            let (gy, water) = generate_random_map(&mut rng, trial % 2 == 1);
            let mut base = MinionsState::with_map_and_bid(3, gy, water)
                .with_roster(roster, avail)
                .with_necros([NECRO_DEADLY, NECRO_BASIC]);
            base.turn = 2;
            base.spawn_locked = false;
            base.money = [8, 5];
            base.prime_nw_hist();
            let mut root = StepState::begin(&base, 500 + trial);
            root.ensure_turn_lists();

            // 1. T1 parity (with off-runner trunk materialization).
            let (_, v_leg) = eval_leg.both(&[], &[&root]).unwrap();
            let (_, v_cmp) = eval_cmp.both(&[], &[&root]).unwrap();
            max_v1 = max_v1.max((v_leg[0].v - v_cmp[0].v).abs());

            // 2. Mixed batch: row 0 = energy-only (slots = &[]), row 1 = expand (non-empty slots),
            //    row 2 = another energy-only (slots = &[]). Exercises split & merge order!
            let kids = root.children();
            let cell = match root.stage {
                Stage::Fates => root.enemies[root.idx],
                Stage::Moves | Stage::PickNecro => root.friends[root.idx],
                Stage::Spawns => root.spawn_cells[root.idx],
                Stage::Terminal
                | Stage::EndDurations
                | Stage::CardSettlement
                | Stage::PostCombatBoard
                | Stage::CombatSpells => continue,
            };
            let slots: Vec<(u8, u8)> = kids.iter().take(6).map(|&ch| (cell, ch)).collect();
            let reqs_leg = [
                ExpandReq { root: &root, node: &root, slots: &[], trunk: v_leg[0].trunk.clone() },
                ExpandReq { root: &root, node: &root, slots: &slots, trunk: v_leg[0].trunk.clone() },
                ExpandReq { root: &root, node: &root, slots: &[], trunk: v_leg[0].trunk.clone() },
            ];
            let reqs_cmp = [
                ExpandReq { root: &root, node: &root, slots: &[], trunk: v_cmp[0].trunk.clone() },
                ExpandReq { root: &root, node: &root, slots: &slots, trunk: v_cmp[0].trunk.clone() },
                ExpandReq { root: &root, node: &root, slots: &[], trunk: v_cmp[0].trunk.clone() },
            ];
            let (o_leg, _) = eval_leg.both(&reqs_leg, &[]).unwrap();
            let (o_cmp, _) = eval_cmp.both(&reqs_cmp, &[]).unwrap();
            assert_eq!(o_leg.len(), 3);
            assert_eq!(o_cmp.len(), 3);
            // Energy rows (0 and 2): both v2 and energy match legacy; expand row (1): v2, logits, values match!
            for idx_e in [0usize, 2] {
                max_v2 = max_v2.max((o_leg[idx_e].value - o_cmp[idx_e].value).abs());
                max_en = max_en.max((o_leg[idx_e].energy - o_cmp[idx_e].energy).abs());
                assert!(o_cmp[idx_e].energy.is_finite());
            }
            max_v2 = max_v2.max((o_leg[1].value - o_cmp[1].value).abs());
            assert!(o_cmp[1].energy.is_nan(), "expand row with split ehead returns NaN energy");
            for (&a, &b) in o_leg[1].logits.iter().zip(&o_cmp[1].logits) {
                max_lg = max_lg.max((a - b).abs());
            }
            for (&a, &b) in o_leg[1].values.iter().zip(&o_cmp[1].values) {
                max_vl = max_vl.max((a - b).abs());
            }
        }
        eprintln!(
            "Rust CPU ORT gen642 legacy vs W1 compact parity: v1={max_v1:.2e} v2={max_v2:.2e} energy={max_en:.2e} logit={max_lg:.2e} val={max_vl:.2e}"
        );
        assert!(max_v1 < 1e-4, "v1 diff {max_v1}");
        assert!(max_v2 < 2e-3, "v2 diff {max_v2}");
        assert!(max_en < 3e-3, "energy diff {max_en}");
        assert!(max_lg < 4e-3, "logit diff {max_lg}");
        assert!(max_vl < 2e-3, "val diff {max_vl}");
    }

    #[test]
    fn t1_val_dedup_exact_obs_never_merges_different_opp_hands() {
        // Soundness guardrail (`#187`): two sibling worlds with identical boards, mana, necros,
        // and turn, where side-to-move is the opponent (`side == 1`) and ONLY the opponent's own
        // hand differs (`Shield` vs `Drain`), MUST NEVER be merged by within-batch dedup or
        // `T1ValCache`. Meanwhile, two states with identical `tier1.onnx` observable encodings
        // (same `rspell`, `rdur`, `rboard`, `rterr`, `rreinf`, `rscal`, roster/necros) ARE
        // deduplicated within-batch and served from `T1ValCache` on subsequent calls!
        let mut base = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_BASIC, NECRO_DEADLY]);
        base.cells = [0; CELLS];
        base.pstate = [0; CELLS];
        base.water = 0;
        base.side = 1; // opponent to move (e.g. post-root sink / depth-1 node)
        base.phase = PHASE_ATTACK;
        base.turn = 5;
        base.spawn_locked = false;
        base.money = [4, 4];
        base.reinforcements = [[0; NUM_BUYABLE]; 2];
        base.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        base.cells[idx(9, 9) as usize] = encode_cell(1, Unit::NECROMANCER);
        base.spells_enabled = true;

        let mut sp_shield = SpellState::empty_hands(WAVE6_SPELL_MASK, true, 1001);
        sp_shield.cold_mut().offered = None;
        sp_shield.cold_mut().hands[1][SpellId::Shield.index()] = 1;

        let mut sp_drain = SpellState::empty_hands(WAVE6_SPELL_MASK, true, 1002);
        sp_drain.cold_mut().offered = None;
        sp_drain.cold_mut().hands[1][SpellId::Drain.index()] = 1;

        let mut s_w0 = base.clone();
        s_w0.spells = Some(Box::new(sp_shield.clone()));
        s_w0.prime_nw_hist();

        let mut s_w1 = base.clone();
        s_w1.spells = Some(Box::new(sp_drain));
        s_w1.prime_nw_hist();

        // Identical board `pos_key`, different opponent hand -> MUST NOT merge!
        assert_eq!(s_w0.cells, s_w1.cells);
        let st_w0 = StepState::begin(&s_w0, 1);
        let st_w1 = StepState::begin(&s_w1, 2);
        let st_w0_dup = StepState::begin(&s_w0, 3);

        let t1_cache = T1ValCache::new(64);
        let mut lru = ArbBaseLru::default();
        let mut val_row_map =
            HashMap::with_hasher(FastFixedState::with_seed(0x6172_625f_7661_6c35));
        let mut n1_vo_pushed = 0usize;
        let mut plan = Vec::new();
        let mut store = Vec::new();

        // Submit [w0 (Shield), w1 (Drain), w0_dup (Shield)] in one batch:
        // w0 and w1 MUST produce 2 distinct GPU rows; w0_dup MUST dedup onto w0's row!
        let r0 = resolve_arb_val_only(
            &mut lru,
            &mut val_row_map,
            Some(&t1_cache),
            &st_w0,
            0,
            N_GLOBAL_SCALARS_S50,
            &mut n1_vo_pushed,
            &mut plan,
            &mut store,
        );
        let r1 = resolve_arb_val_only(
            &mut lru,
            &mut val_row_map,
            Some(&t1_cache),
            &st_w1,
            1,
            N_GLOBAL_SCALARS_S50,
            &mut n1_vo_pushed,
            &mut plan,
            &mut store,
        );
        let r2 = resolve_arb_val_only(
            &mut lru,
            &mut val_row_map,
            Some(&t1_cache),
            &st_w0_dup,
            2,
            N_GLOBAL_SCALARS_S50,
            &mut n1_vo_pushed,
            &mut plan,
            &mut store,
        );

        let (_, fp0) = r0.expect("w0 must require a GPU row");
        let (_, fp1) = r1.expect("w1 (different opp hand) MUST NOT merge with w0");
        assert_ne!(fp0, fp1, "different opponent hands must yield distinct arb_root_fp");
        assert!(r2.is_none(), "exact identical observable state w0_dup must dedup within batch");
        assert_eq!(n1_vo_pushed, 2);
        assert_eq!(
            plan,
            vec![
                (0, ValOnlySrc::ValRow(0)),
                (1, ValOnlySrc::ValRow(1)),
                (2, ValOnlySrc::ValRow(0)),
            ]
        );

        // Unpack distinct GPU values (0.71 for Shield world, 0.29 for Drain world) and populate cache.
        let mut out = Outs::default();
        out.v1 = vec![0.71, 0.29];
        let (_e, vals) = unpack_with_val_plan(
            out,
            0,
            0,
            &[],
            &[0.0, 0.0, 0.0],
            &[],
            &plan,
            &store,
            Some(&t1_cache),
            0.0,
            1.0,
        );
        assert!((vals[0].v - 0.71).abs() < 1e-6);
        assert!((vals[1].v - 0.29).abs() < 1e-6);
        assert!((vals[2].v - 0.71).abs() < 1e-6);

        // Second call: both worlds hit `T1ValCache` with their own distinct exact values (0 GPU rows).
        val_row_map.clear();
        n1_vo_pushed = 0;
        plan.clear();
        store.clear();
        assert!(resolve_arb_val_only(
            &mut lru,
            &mut val_row_map,
            Some(&t1_cache),
            &st_w0,
            0,
            N_GLOBAL_SCALARS_S50,
            &mut n1_vo_pushed,
            &mut plan,
            &mut store,
        )
        .is_none());
        assert!(resolve_arb_val_only(
            &mut lru,
            &mut val_row_map,
            Some(&t1_cache),
            &st_w1,
            1,
            N_GLOBAL_SCALARS_S50,
            &mut n1_vo_pushed,
            &mut plan,
            &mut store,
        )
        .is_none());
        assert_eq!(n1_vo_pushed, 0);
        assert_eq!(
            plan,
            vec![(0, ValOnlySrc::Cached(0.71)), (1, ValOnlySrc::Cached(0.29))]
        );

        // Side-to-move = Hero (`side == 0`) with identical Hero hand and opponent hand SIZE
        // (even though opponent's hidden card differs: Shield vs Drain -> not in Hero's obs!)
        // MUST share the exact same `tier1.onnx` observable input and dedup cleanly!
        let mut h0 = s_w0.clone();
        h0.side = 0;
        h0.prime_nw_hist();
        let mut h1 = s_w1.clone();
        h1.side = 0;
        h1.prime_nw_hist();
        let st_h0 = StepState::begin(&h0, 10);
        let st_h1 = StepState::begin(&h1, 11);
        val_row_map.clear();
        n1_vo_pushed = 0;
        plan.clear();
        store.clear();
        assert!(resolve_arb_val_only(
            &mut lru,
            &mut val_row_map,
            Some(&t1_cache),
            &st_h0,
            0,
            N_GLOBAL_SCALARS_S50,
            &mut n1_vo_pushed,
            &mut plan,
            &mut store,
        )
        .is_some());
        assert!(resolve_arb_val_only(
            &mut lru,
            &mut val_row_map,
            Some(&t1_cache),
            &st_h1,
            1,
            N_GLOBAL_SCALARS_S50,
            &mut n1_vo_pushed,
            &mut plan,
            &mut store,
        )
        .is_none());
        assert_eq!(n1_vo_pushed, 1, "Hero-to-move identical observable states must dedup to 1 T1 row");
    }

    #[test]
    fn t2_idle_micro_gather_coalesces_small_batches_and_respects_cap() {
        let mk_t2 = |rows: usize| {
            let mut b = Batch::default();
            b.kids_len.resize(rows, 16);
            b.kids_flat.resize(rows * 16, 0);
            b
        };

        // 1. With `sessions == 2`, `busy == 0`, `t2_idle_us = 40ms`, `t2_idle_min = 64`:
        //    a single 16-row job waits for more rows, and wakes IMMEDIATELY once total >= 64!
        let q = Arc::new(Queue::default());
        q.sessions.store(2, Relaxed);
        let _s1 = enqueue_on(&q, mk_t2(16), Outs::default());
        let qc = Arc::clone(&q);
        let producer = spawn(move || {
            sleep(Duration::from_millis(4));
            let _s2 = enqueue_on(&qc, mk_t2(24), Outs::default());
            let _s3 = enqueue_on(&qc, mk_t2(24), Outs::default());
            (_s2, _s3)
        });
        let t0 = Instant::now();
        let mut popped = Vec::new();
        assert!(pop_batch_from_queue_cfg(
            &q,
            &mut popped,
            0,
            192,
            0,
            false,
            40_000,
            64,
        ));
        let elapsed = t0.elapsed();
        let _keep = producer.join().unwrap();
        let sum_rows: usize = popped.iter().map(|j| j.batch.n2()).sum();
        assert_eq!(
            sum_rows, 64,
            "idle micro-gather must coalesce 16+24+24=64 T2 rows into 1 batch"
        );
        assert!(
            elapsed < Duration::from_millis(30),
            "hitting t2_idle_min=64 must wake immediately instead of waiting full 40ms cap (elapsed={elapsed:?})"
        );
        finish_batch_on_queue(&q, 0);

        // 2. When no more jobs arrive, `t2_idle_us` cap releases cleanly without hanging.
        let _s_solo = enqueue_on(&q, mk_t2(10), Outs::default());
        let t1 = Instant::now();
        assert!(pop_batch_from_queue_cfg(
            &q,
            &mut popped,
            0,
            192,
            0,
            false,
            8_000,
            64,
        ));
        assert!(t1.elapsed() >= Duration::from_millis(6));
        assert_eq!(popped.len(), 1);
        assert_eq!(popped[0].batch.n2(), 10);
        finish_batch_on_queue(&q, 0);

        // 3. When `sessions == 1`, `t2_idle_us` never stalls single-session firing.
        q.sessions.store(1, Relaxed);
        let _s_one = enqueue_on(&q, mk_t2(4), Outs::default());
        let t2 = Instant::now();
        assert!(pop_batch_from_queue_cfg(
            &q,
            &mut popped,
            0,
            192,
            0,
            false,
            50_000,
            64,
        ));
        assert!(
            t2.elapsed() < Duration::from_millis(15),
            "sessions==1 must bypass multi-session t2_idle_us"
        );
        assert_eq!(popped.len(), 1);
        finish_batch_on_queue(&q, 0);
    }

    #[test]
    fn mixed_independent_batch_splits_zero_copy_and_preserves_outputs() {
        let trunk_a: Trunk = vec![f16::from_f32(0.25); 8].into();
        let trunk_b: Trunk = vec![f16::from_f32(-0.5); 8].into();
        let dummy_t0 = Arc::new(T0Out {
            ctx: [0.0; T0_CTX_DIM],
            slot: [[0.0; T0_SLOT_DIM]; MAX_ROSTER_SLOTS],
            rtbl_flat: vec![0.0; MAX_ROSTER_SLOTS * D_UNIT].into_boxed_slice(),
            rnecro_flat: vec![0.0; 2 * D_UNIT].into_boxed_slice(),
            folded: None,
        });
        let dummy_meta = Arc::new(ArbTurnMeta {
            unfolded: None,
            t0: Arc::clone(&dummy_t0),
            roster_hash64: 0x1234,
            avail: [0, 0],
            necros: [NECRO_BASIC, NECRO_BASIC],
        });

        // 1. Mixed arb24 + spells batch with `TrunkSrc::Given` splits cleanly with zero data loss.
        let mut arb = ArbBatch::default();
        arb.rboard.extend_from_slice(&[1u8; 2 * CELLS]);
        arb.rterr.extend_from_slice(&[2u8; 2 * CELLS]);
        arb.rreinf.extend_from_slice(&[3u8; 2 * MAX_ROSTER_SLOTS * 2]);
        arb.rspell.extend_from_slice(&[4u8; 2 * RSPELL_LEN]);
        arb.rdur.extend_from_slice(&[5u8; 2 * RDUR_LEN]);
        arb.t1_t0.push(Arc::clone(&dummy_t0));
        arb.t1_t0.push(Arc::clone(&dummy_t0));
        arb.turn_meta.push(Arc::clone(&dummy_meta));
        arb.turn_meta.push(Arc::clone(&dummy_meta));
        arb.nfinal.extend_from_slice(&[6u8; 2 * CELLS]);
        arb.nflags.extend_from_slice(&[7u8; 2 * CELLS]);
        arb.nreinf.extend_from_slice(&[8u8; 2 * MAX_ROSTER_SLOTS * 2]);
        arb.nspell.extend_from_slice(&[9u8; 2 * RSPELL_LEN]);
        arb.ndur.extend_from_slice(&[10u8; 2 * RDUR_LEN]);
        arb.packed_kids
            .extend_from_slice(&[PackedKid::pack(1, 2), PackedKid::pack(3, 4), PackedKid::pack(5, 6)]);

        let mut b = Batch {
            ridx: Vec::new(),
            rscal: vec![0.1; 2 * N_GLOBAL_SCALARS_S50],
            n1: 2,
            n1_val_only: 1,
            trunk: vec![TrunkSrc::Given(trunk_a.clone()), TrunkSrc::Given(trunk_b.clone())],
            nidx: Vec::new(),
            nscal: vec![0.2; 2 * N_GLOBAL_SCALARS_S50],
            kids_flat: Vec::new(),
            kids_len: vec![2, 1],
            slots: NET_SLOTS_ARB_K104,
            n_scalars: N_GLOBAL_SCALARS_S50,
            arb: Some(arb),
        };
        let (t2, _t2_out) =
            split_independent_mixed_batch(&mut b).expect("independent mixed batch must split");
        assert_eq!(b.n1, 2);
        assert_eq!(b.n1_val_only, 1);
        assert_eq!(b.n2(), 0);
        assert!(b.trunk.is_empty() && b.nscal.is_empty() && b.kids_len.is_empty());
        let b_arb = b.arb.as_ref().expect("t1 arb");
        assert_eq!(b_arb.rboard.len(), 2 * CELLS);
        assert_eq!(b_arb.rspell.len(), 2 * RSPELL_LEN);
        assert_eq!(b_arb.rdur.len(), 2 * RDUR_LEN);
        assert_eq!(b_arb.t1_t0.len(), 2);
        assert!(b_arb.turn_meta.is_empty() && b_arb.nfinal.is_empty() && b_arb.packed_kids.is_empty());

        assert_eq!(t2.n1, 0);
        assert_eq!(t2.n1_val_only, 0);
        assert_eq!(t2.n2(), 2);
        assert_eq!(t2.slots, NET_SLOTS_ARB_K104);
        assert_eq!(t2.n_scalars, N_GLOBAL_SCALARS_S50);
        assert_eq!(t2.nscal.len(), 2 * N_GLOBAL_SCALARS_S50);
        assert_eq!(t2.kids_len, vec![2, 1]);
        let t2_arb = t2.arb.as_ref().expect("t2 arb");
        assert!(t2_arb.rboard.is_empty() && t2_arb.rspell.is_empty() && t2_arb.t1_t0.is_empty());
        assert_eq!(t2_arb.turn_meta.len(), 2);
        assert_eq!(t2_arb.nfinal.len(), 2 * CELLS);
        assert_eq!(t2_arb.nspell.len(), 2 * RSPELL_LEN);
        assert_eq!(t2_arb.ndur.len(), 2 * RDUR_LEN);
        assert_eq!(t2_arb.packed_kids.len(), 3);

        // 2. Mixed batch with `TrunkSrc::Row(0)` MUST NOT split.
        let mut dep = Batch {
            n1: 1,
            trunk: vec![TrunkSrc::Given(trunk_a.clone()), TrunkSrc::Row(0)],
            kids_len: vec![1, 1],
            kids_flat: vec![0, 1],
            ..Default::default()
        };
        assert!(
            split_independent_mixed_batch(&mut dep).is_none(),
            "batch with TrunkSrc::Row dependency must remain unsplit"
        );
        assert_eq!(dep.n1, 1);
        assert_eq!(dep.n2(), 2);

        // 3. Bit-identical unpack comparison between single combined `Outs` and split `(o_t1, o_t2)`.
        let tr_out: Trunk = vec![f16::from_f32(0.75); 8].into();
        let combined = Outs {
            v1: vec![0.42, -0.17],
            h: vec![tr_out.clone()],
            logit: vec![1.1, -0.3, 2.5],
            value: vec![0.2, 0.8, -0.4],
            kid_lv: Vec::new(),
            kids_len: vec![2, 1],
            v2: vec![0.33, -0.66],
            energy: vec![0.9, 0.1],
            shared: None,
            recycle: None,
        };
        let o_t1 = Outs {
            v1: combined.v1.clone(),
            h: combined.h.clone(),
            ..Default::default()
        };
        let o_t2 = Outs {
            logit: combined.logit.clone(),
            value: combined.value.clone(),
            kids_len: combined.kids_len.clone(),
            v2: combined.v2.clone(),
            energy: combined.energy.clone(),
            ..Default::default()
        };
        let val_plan = vec![(1usize, ValOnlySrc::ValRow(0))];
        let val_store = vec![(0xdead_beefu128, ValOnlySrc::ValRow(0))];
        let cache_single = T1ValCache::new(64);
        let cache_split = T1ValCache::new(64);
        let (exp_s, val_s) = unpack_with_val_plan(
            combined,
            2,
            1,
            &[None, None],
            &[0.0, 0.0],
            &[0],
            &val_plan,
            &val_store,
            Some(&cache_single),
            0.0,
            1.0,
        );
        let (exp_p, val_p) = unpack_split_with_val_plan(
            o_t1,
            o_t2,
            2,
            1,
            &[None, None],
            &[0.0, 0.0],
            &[0],
            &val_plan,
            &val_store,
            Some(&cache_split),
            0.0,
            1.0,
        );
        assert_eq!(exp_s.len(), exp_p.len());
        for (a, b) in exp_s.iter().zip(&exp_p) {
            assert_eq!(a.value.to_bits(), b.value.to_bits());
            assert_eq!(a.energy.to_bits(), b.energy.to_bits());
            assert_eq!(
                a.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                a.values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.values.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            assert!(a.trunk.is_none() && b.trunk.is_none());
        }
        assert_eq!(val_s.len(), val_p.len());
        for (a, b) in val_s.iter().zip(&val_p) {
            assert_eq!(a.v.to_bits(), b.v.to_bits());
            assert_eq!(a.trunk.as_deref(), b.trunk.as_deref());
        }
        assert_eq!(
            cache_single.get(0xdead_beefu128).map(f32::to_bits),
            cache_split.get(0xdead_beefu128).map(f32::to_bits)
        );
    }

    #[test]
    fn t2_idle_adaptive_min_and_pipe_fires_telemetry() {
        if env_var("LATTICE_T2_IDLE_US").is_err() {
            assert_eq!(t2_idle_us(), 1000);
        }
        if env_var("LATTICE_T2_IDLE_MIN").is_err() {
            assert_eq!(t2_idle_min_rows(), 32);
        }
        if env_var("LATTICE_T1_GATHER_US").is_err() {
            assert_eq!(t1_gather_us_for(2), 3000);
        }

        let q = Arc::new(Queue::default());
        q.sessions.store(2, Relaxed);

        // Cold queue (`wave16 == 0`) keeps configured `t2_idle_min`.
        assert_eq!(effective_t2_idle_min(&q, 64), 64);
        assert_eq!(effective_t2_idle_min(&q, 32), 32);

        // Mid-sized wave (`wave == 96`, `sessions == 2` -> `per == 48`): adapts 64 -> 48, preserves 32.
        q.wave16.store(16 * 96, Relaxed);
        assert_eq!(effective_t2_idle_min(&q, 64), 48);
        assert_eq!(effective_t2_idle_min(&q, 32), 32);
        // CPU-starved wave (`wave == 40`, `sessions == 2` -> `per == 20`): floors at 32 (`b32` bucket),
        // never exceeding configured `t2_idle_min`.
        q.wave16.store(16 * 40, Relaxed);
        assert_eq!(effective_t2_idle_min(&q, 64), 32);
        assert_eq!(effective_t2_idle_min(&q, 32), 32);
        assert_eq!(effective_t2_idle_min(&q, 16), 16);
        // Very small wave (`wave == 16`, `per == 8`): still floors at 32, never exceeds `t2_idle_min`.
        q.wave16.store(16 * 16, Relaxed);
        assert_eq!(effective_t2_idle_min(&q, 64), 32);
        assert_eq!(effective_t2_idle_min(&q, 8), 8);
        // GPU-bound queue (`wave == 240`, `per == 120`): preserves full `t2_idle_min`.
        q.wave16.store(16 * 240, Relaxed);
        assert_eq!(effective_t2_idle_min(&q, 64), 64);

        let mk_t2 = |rows: usize| {
            let mut b = Batch::default();
            b.kids_len.resize(rows, 8);
            b.kids_flat.resize(rows * 8, 0);
            b
        };

        // 1. With `wave == 96` (`eff_idle_min == 48`) and `t2_idle_min = 64`, `t2_idle_us = 40ms`:
        //    48 rows must fire IMMEDIATELY instead of sleeping 40ms!
        q.wave16.store(16 * 96, Relaxed);
        let wave_before = PIPE_FIRES[1].load(Relaxed);
        let idle_before = PIPE_FIRES[0].load(Relaxed);
        let _s1 = enqueue_on(&q, mk_t2(48), Outs::default());
        let mut popped = Vec::new();
        let t0 = Instant::now();
        assert!(pop_batch_from_queue_cfg(
            &q,
            &mut popped,
            0,
            192,
            0,
            false,
            40_000,
            64,
        ));
        assert!(
            t0.elapsed() < Duration::from_millis(15),
            "adaptive eff_idle_min=48 must fire immediately instead of waiting 40ms"
        );
        assert_eq!(popped.len(), 1);
        assert!(
            PIPE_FIRES[0].load(Relaxed) > idle_before
                || PIPE_FIRES[1].load(Relaxed) > wave_before
                || !pipe_on(),
            "adaptive idle-min hit must fire as gpu-idle or wave (never cap)"
        );
        finish_batch_on_queue(&q, 0);

        // 1b. With `wave == 40` (`per == 20`, floored to `eff_idle_min == 32`) and `t2_idle_min = 64`,
        //     `t2_idle_us = 40ms`: 32 rows must fire IMMEDIATELY instead of sleeping 40ms!
        q.wave16.store(16 * 40, Relaxed);
        let wave_before1b = PIPE_FIRES[1].load(Relaxed);
        let idle_before1b = PIPE_FIRES[0].load(Relaxed);
        let _s1a = enqueue_on(&q, mk_t2(32), Outs::default());
        let t0a = Instant::now();
        assert!(pop_batch_from_queue_cfg(
            &q,
            &mut popped,
            0,
            192,
            0,
            false,
            40_000,
            64,
        ));
        assert!(
            t0a.elapsed() < Duration::from_millis(15),
            "floored eff_idle_min=32 must fire immediately instead of waiting 40ms"
        );
        assert_eq!(popped.len(), 1);
        assert!(
            PIPE_FIRES[0].load(Relaxed) > idle_before1b
                || PIPE_FIRES[1].load(Relaxed) > wave_before1b
                || !pipe_on(),
            "floored idle-min hit must fire as gpu-idle or wave (never cap)"
        );
        finish_batch_on_queue(&q, 0);

        // 2. When `wave == 240` (`busy_target == 120`) and `queued == 32 == eff_idle_min < busy_target`,
        //    early GPU-idle fire must attribute specifically to `PIPE_FIRES[0]` (`gpu-idle`).
        q.wave16.store(16 * 240, Relaxed);
        let idle_before2 = PIPE_FIRES[0].load(Relaxed);
        let _s1b = enqueue_on(&q, mk_t2(32), Outs::default());
        let t0b = Instant::now();
        assert!(pop_batch_from_queue_cfg(
            &q,
            &mut popped,
            0,
            192,
            0,
            false,
            40_000,
            32,
        ));
        assert!(t0b.elapsed() < Duration::from_millis(15));
        assert!(
            PIPE_FIRES[0].load(Relaxed) > idle_before2 || !pipe_on(),
            "early GPU-idle fire below busy wave target must attribute to PIPE_FIRES[0] (gpu-idle)"
        );
        finish_batch_on_queue(&q, 0);

        // 3. When queued < eff_idle_min floor (20 >= per=20, but 20 < 32 floor) and cap expires,
        //    must NOT fire early and must attribute to `cap` (`PIPE_FIRES[2]`).
        q.wave16.store(16 * 40, Relaxed);
        let cap_before = PIPE_FIRES[2].load(Relaxed);
        let _s2 = enqueue_on(&q, mk_t2(20), Outs::default());
        let t1 = Instant::now();
        assert!(pop_batch_from_queue_cfg(
            &q,
            &mut popped,
            0,
            192,
            0,
            false,
            6_000,
            64,
        ));
        assert!(t1.elapsed() >= Duration::from_millis(4));
        assert!(
            PIPE_FIRES[2].load(Relaxed) > cap_before || !pipe_on(),
            "idle-gather timeout must attribute to PIPE_FIRES[2] (cap)"
        );
        finish_batch_on_queue(&q, 0);
    }

    #[test]
    fn t1_idle_and_mixed_gather_caps_and_wakeup_on_busy_drop() {
        let mk_t1 = |n1: usize, n2: usize| {
            let mut b = Batch::default();
            b.n1 = n1;
            b.kids_len.resize(n2, 4);
            b.kids_flat.resize(n2 * 4, 0);
            b
        };

        // 1. Sub-target pure-T1 with `busy == 0` and empty `t2_jobs` must fire within
        //    `T1_IDLE_GATHER_CAP_US` (~1.5 ms), NOT sleep for `t1_gather_us = 80 ms`!
        let q = Arc::new(Queue::default());
        q.sessions.store(2, Relaxed);
        let _s1 = enqueue_on(&q, mk_t1(16, 0), Outs::default());
        let mut popped = Vec::new();
        let t0 = Instant::now();
        assert!(pop_batch_from_queue_cfg(
            &q,
            &mut popped,
            0,
            192,
            80_000,
            false,
            0,
            0,
        ));
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(25),
            "idle GPU must cap T1 wait near T1_IDLE_GATHER_CAP_US, not 80ms (elapsed={elapsed:?})"
        );
        assert_eq!(popped.len(), 1);
        assert_eq!(popped[0].batch.n1, 16);
        finish_batch_on_queue(&q, 0);

        // 2. Un-splittable mixed `(n1 > 0, n2 > 0)` job while `busy == 1` must cap T1 wait
        //    near `T1_MIXED_GATHER_CAP_US` (~2 ms), waking a parked `t1_waiter` cleanly!
        q.busy.store(1, Release);
        let _s2 = enqueue_on(&q, mk_t1(8, 0), Outs::default());
        let qc = Arc::clone(&q);
        let waiter = spawn(move || {
            let t = Instant::now();
            let mut p = Vec::new();
            let ok = pop_batch_from_queue_cfg(&qc, &mut p, 0, 192, 80_000, false, 0, 0);
            (ok, p.len(), t.elapsed())
        });
        sleep(Duration::from_millis(3));
        let _s3 = enqueue_on(&q, mk_t1(4, 12), Outs::default());
        let (ok, cnt, w_elapsed) = waiter.join().unwrap();
        assert!(ok && cnt == 2);
        assert!(
            w_elapsed < Duration::from_millis(35),
            "mixed T1+T2 job must tighten parked t1_waiter well below 80ms (elapsed={w_elapsed:?})"
        );
        finish_batch_on_queue(&q, 0);
        q.busy.store(0, Release);

        // 3. `finish_batch_on_queue` dropping `busy` from `1 -> 0` wakes a parked `t1_waiter`
        //    so it fires immediately on the idle GPU instead of sleeping 80ms.
        q.busy.store(1, Release);
        let _s4 = enqueue_on(&q, mk_t1(12, 0), Outs::default());
        let qc = Arc::clone(&q);
        let waiter2 = spawn(move || {
            let t = Instant::now();
            let mut p = Vec::new();
            let ok = pop_batch_from_queue_cfg(&qc, &mut p, 0, 192, 80_000, false, 0, 0);
            (ok, p.len(), t.elapsed())
        });
        sleep(Duration::from_millis(4));
        finish_batch_on_queue(&q, 0);
        let (ok2, cnt2, w2_elapsed) = waiter2.join().unwrap();
        assert!(ok2 && cnt2 == 1);
        assert!(
            w2_elapsed < Duration::from_millis(35),
            "busy 1->0 transition must wake parked t1_waiter cleanly (elapsed={w2_elapsed:?})"
        );
        finish_batch_on_queue(&q, 0);
    }

    #[test]
    fn split_mixed_concurrent_sessions_one_and_two_shutdown_drain() {
        for sessions in [1usize, 2usize] {
            let q = Arc::new(Queue::default());
            q.sessions.store(sessions, Relaxed);
            q.t1_max_b.store(256, Relaxed);
            let trunk: Trunk = vec![f16::from_f32(0.5); 4].into();

            // Spawn `sessions` mock runners servicing both T1 and T2 batches cleanly.
            let mut runners = Vec::new();
            for _ in 0..sessions {
                let qc = Arc::clone(&q);
                runners.push(spawn(move || {
                    let mut jobs = Vec::new();
                    while pop_batch_from_queue_cfg(&qc, &mut jobs, 0, 64, 3_000, false, 1_000, 32) {
                        let enq0 = qc.enq_rows.load(Relaxed);
                        for mut j in jobs.drain(..) {
                            let n1 = j.batch.n1;
                            let n2 = j.batch.n2();
                            let nk: usize = j.batch.kids_len.iter().map(|&k| k as usize).sum();
                            let mut out = Outs::default();
                            out.v1 = (0..n1).map(|i| 10.0 + i as f32).collect();
                            out.v2 = (0..n2).map(|i| 20.0 + i as f32).collect();
                            out.logit = vec![0.5; nk];
                            out.value = vec![0.25; nk];
                            out.kids_len = j.batch.kids_len.clone();
                            j.batch.clear();
                            out.recycle = Some(j.batch);
                            j.tx.send(Ok(out));
                        }
                        finish_batch_on_queue(&qc, enq0);
                    }
                }));
            }

            // Spawn 6 workers submitting a mix of pure-T1, pure-T2, splittable mixed,
            // and un-splittable (`TrunkSrc::Row`) mixed batches.
            let mut workers = Vec::new();
            for w in 0..6usize {
                let qc = Arc::clone(&q);
                let tr = trunk.clone();
                workers.push(spawn(move || {
                    for iter in 0..24usize {
                        match (w + iter) % 4 {
                            0 => {
                                // Pure T1
                                let mut b = Batch::default();
                                b.n1 = 4;
                                let s = enqueue_on(&qc, b, Outs::default());
                                let o = s.recv().unwrap();
                                assert_eq!(o.v1.len(), 4);
                                recycle_outs(o);
                            }
                            1 => {
                                // Pure T2
                                let mut b = Batch::default();
                                b.trunk = vec![TrunkSrc::Given(tr.clone()); 6];
                                b.kids_len = vec![2; 6];
                                b.kids_flat = vec![0; 12];
                                let s = enqueue_on(&qc, b, Outs::default());
                                let o = s.recv().unwrap();
                                assert_eq!(o.v2.len(), 6);
                                recycle_outs(o);
                            }
                            2 => {
                                // Splittable mixed (`TrunkSrc::Given`)
                                let mut b = Batch::default();
                                b.n1 = 3;
                                b.trunk = vec![TrunkSrc::Given(tr.clone()); 5];
                                b.kids_len = vec![2; 5];
                                b.kids_flat = vec![0; 10];
                                let (t2_b, t2_o) = split_independent_mixed_batch(&mut b)
                                    .expect("must split independent mixed batch");
                                let s2 = enqueue_on(&qc, t2_b, t2_o);
                                let s1 = enqueue_on(&qc, b, Outs::default());
                                let o2 = s2.recv().unwrap();
                                let o1 = s1.recv().unwrap();
                                assert_eq!(o1.v1.len(), 3);
                                assert_eq!(o2.v2.len(), 5);
                                recycle_outs(o1);
                                recycle_outs(o2);
                            }
                            _ => {
                                // Un-splittable mixed (`TrunkSrc::Row`)
                                let mut b = Batch::default();
                                b.n1 = 2;
                                b.trunk = vec![TrunkSrc::Row(0), TrunkSrc::Given(tr.clone())];
                                b.kids_len = vec![2, 2];
                                b.kids_flat = vec![0; 4];
                                assert!(split_independent_mixed_batch(&mut b).is_none());
                                let s = enqueue_on(&qc, b, Outs::default());
                                let o = s.recv().unwrap();
                                assert_eq!(o.v1.len(), 2);
                                assert_eq!(o.v2.len(), 2);
                                recycle_outs(o);
                            }
                        }
                    }
                }));
            }

            for w in workers {
                w.join().unwrap();
            }
            // Enqueue one trailing sub-target T1 job right before shutdown to verify drain.
            let mut tail = Batch::default();
            tail.n1 = 2;
            let tail_slot = enqueue_on(&q, tail, Outs::default());
            {
                let _g = q.q.lock().unwrap();
                q.closed.store(true, Release);
            }
            q.cv.notify_all();
            let tail_out = tail_slot.recv().unwrap();
            assert_eq!(tail_out.v1.len(), 2);
            recycle_outs(tail_out);
            for r in runners {
                r.join().unwrap();
            }
            let g = q.q.lock().unwrap();
            assert!(g.is_empty());
            assert_eq!(g.queued_n1, 0);
            assert_eq!(g.queued_t1_n2, 0);
            assert_eq!(g.queued_t2_only, 0);
            assert_eq!(g.queued_rows, 0);
        }
    }
}

#[cfg(test)]
mod exile_tests {
    use std::fs::{create_dir_all, remove_dir_all, write};
    use std::path::PathBuf;
    use std::process::id as process_id;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::{
        check_arb_necro_sel_compat, parse_model_meta, prepare_batch_with_planes, trt_cache_name,
        trt_cache_name_ext, ArbBaseLru, OrtLatticeEval, PackedKid, Queue, CELLS, D_UNIT,
        D_UNIT_LEGACY, SPARSE_PLANES,
    };
    use crate::game::{MinionsState, PHASE_ATTACK};
    use crate::lattice::{ExpandReq, LatticeEval};
    use crate::lview::{
        EXILE_SLOT, NET_SLOTS, NET_SLOTS_ARB_K67, NET_SLOTS_ARB_K73, NET_SLOTS_V46,
        N_GLOBAL_SCALARS_S22, N_GLOBAL_SCALARS_S36,
    };
    use crate::map::{idx, N};
    use crate::steps::{Stage, StepState, N_SCALARS, N_SCALARS_S16};
    use crate::turn::MOVE_EXILE;
    use crate::units::{Unit, NECRO_DEADLY, NECRO_RANGED, NUM_UNITS};

    fn put(s: &mut MinionsState, c: u8, side: u8, u: Unit) {
        s.cells[c as usize] = 1 + u.0 + NUM_UNITS as u8 * side;
    }

    fn tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = PathBuf::from(format!(
            "/tmp/minions_exile_ort_{}_{}_{}",
            tag,
            process_id(),
            nanos
        ));
        create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn dynamic_lv_slots_46_and_47_meta_cache_and_batch_stride() {
        // 1. Metadata parsing: absent -> 46, explicit 46 -> 46, explicit 47 -> 47, invalid -> Err.
        let d_absent = tmp_dir("absent");
        write(
            d_absent.join("lattice.json"),
            r#"{"c_trunk": 128, "trunk_gather": true, "sparse_planes": 26, "n_scalars": 16, "lview": true, "lview_v2": true}"#,
        )
        .unwrap();
        let m_absent = parse_model_meta(&d_absent).unwrap();
        assert_eq!(m_absent.lv_slots, NET_SLOTS_V46);
        assert_eq!(m_absent.sparse_planes, SPARSE_PLANES);
        let _ = remove_dir_all(&d_absent);

        let d_46 = tmp_dir("s46");
        write(
            d_46.join("lattice.json"),
            r#"{"c_trunk": 128, "trunk_gather": true, "sparse_planes": 26, "n_scalars": 22, "lview": true, "lview_v2": true, "lv_slots": 46}"#,
        )
        .unwrap();
        assert_eq!(parse_model_meta(&d_46).unwrap().lv_slots, 46);
        let _ = remove_dir_all(&d_46);

        let d_47 = tmp_dir("s47");
        write(
            d_47.join("lattice.json"),
            r#"{"c_trunk": 128, "trunk_gather": true, "sparse_planes": 26, "n_scalars": 22, "lview": true, "lview_v2": true, "lv_slots": 47}"#,
        )
        .unwrap();
        assert_eq!(parse_model_meta(&d_47).unwrap().lv_slots, 47);
        let _ = remove_dir_all(&d_47);

        let d_bad = tmp_dir("sbad");
        write(
            d_bad.join("lattice.json"),
            r#"{"c_trunk": 128, "trunk_gather": true, "sparse_planes": 26, "n_scalars": 22, "lview": true, "lview_v2": true, "lv_slots": 48}"#,
        )
        .unwrap();
        assert!(parse_model_meta(&d_bad).is_err());
        let _ = remove_dir_all(&d_bad);

        // 2. TRT cache naming: 46 preserves legacy filenames unchanged; 47 appends `_k47`.
        assert_eq!(
            trt_cache_name("tier2", 26, N_SCALARS_S16, 46),
            "tier2_p26.trt_cache"
        );
        assert_eq!(
            trt_cache_name("tier2", 26, N_SCALARS, 46),
            "tier2_p26_s22.trt_cache"
        );
        assert_eq!(
            trt_cache_name("tier2", 26, N_SCALARS_S16, 47),
            "tier2_p26_k47.trt_cache"
        );
        assert_eq!(
            trt_cache_name("tier2", 26, N_SCALARS, 47),
            "tier2_p26_s22_k47.trt_cache"
        );

        // 3. OrtLatticeEval::lv_slots() & LatticeEval trait delegation.
        let eval_46 = OrtLatticeEval {
            queue: Arc::new(Queue::default()),
            runners: Vec::new(),
            value_prior_tau: 0.0,
            prior_temp: 1.0,
            lview: true,
            lview_v2: true,
            arb_roster: false,
            arb_folded: false,
            arb_compact: false,
            per_side_necro: false,
            d_unit: D_UNIT_LEGACY,
            t0_cache: None,
            sparse_planes: SPARSE_PLANES,
            n_scalars: N_SCALARS_S16,
            lv_slots: NET_SLOTS_V46,
            bootstrap_match_equity: false,
            cache: None,
            t1_val_cache: None,
        };
        let eval_47 = OrtLatticeEval {
            queue: Arc::new(Queue::default()),
            runners: Vec::new(),
            value_prior_tau: 0.0,
            prior_temp: 1.0,
            lview: true,
            lview_v2: true,
            arb_roster: false,
            arb_folded: false,
            arb_compact: false,
            per_side_necro: false,
            d_unit: D_UNIT_LEGACY,
            t0_cache: None,
            sparse_planes: SPARSE_PLANES,
            n_scalars: N_SCALARS,
            lv_slots: NET_SLOTS,
            bootstrap_match_equity: false,
            cache: None,
            t1_val_cache: None,
        };
        assert_eq!(eval_46.lv_slots(), 46);
        assert_eq!(eval_47.lv_slots(), 47);
        assert_eq!(LatticeEval::lv_slots(&eval_46), 46);
        assert_eq!(LatticeEval::lv_slots(&eval_47), 47);

        // 4. prepare_batch_with_planes kid-flat stride for 46 vs 47 (including EXILE_SLOT = 46).
        let mut s = MinionsState::with_bid(0);
        s.cells.fill(0);
        s.pstate.fill(0);
        s.turn = 2;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        let c_n0 = idx(0, 0);
        let c_z0 = idx(1, 0);
        let c_n1 = idx((N - 1) as u8, (N - 1) as u8);
        put(&mut s, c_n0, 0, Unit::NECROMANCER);
        put(&mut s, c_z0, 0, Unit::ZOMBIE);
        put(&mut s, c_n1, 1, Unit::NECROMANCER);

        let root = StepState::begin(&s, 7);
        let mut node = root.clone();
        while node.stage == Stage::Fates {
            let v = node.children()[0];
            node.apply(v);
        }
        assert_eq!(node.stage, Stage::Moves);

        // `ExpandReq::slots` holds `(cell, choice)`: Stage::Moves maps choice 0 -> slot 3, choice 1 -> slot 4,
        // and choice MOVE_EXILE (37) -> EXILE_SLOT (46).
        let slots_46 = [(c_z0, 0u8), (c_z0, 1u8)];
        let req_46 = [ExpandReq {
            root: &root,
            node: &node,
            slots: &slots_46,
            trunk: None,
        }];
        let pb_46 = prepare_batch_with_planes(
            &req_46,
            &[],
            &[],
            true,
            true,
            SPARSE_PLANES,
            N_SCALARS_S16,
            NET_SLOTS_V46,
            0.0,
            None,
        );
        assert_eq!(pb_46.batch.slots, 46);
        assert_eq!(
            pb_46.batch.kids_flat,
            vec![
                (c_z0 as usize * 46 + 3) as i32,
                (c_z0 as usize * 46 + 4) as i32,
            ]
        );

        let slots_47 = [(c_z0, 0u8), (c_z0, MOVE_EXILE)];
        let req_47 = [ExpandReq {
            root: &root,
            node: &node,
            slots: &slots_47,
            trunk: None,
        }];
        let pb_47 = prepare_batch_with_planes(
            &req_47,
            &[],
            &[],
            true,
            true,
            SPARSE_PLANES,
            N_SCALARS,
            NET_SLOTS,
            0.0,
            None,
        );
        assert_eq!(pb_47.batch.slots, 47);
        assert_eq!(
            pb_47.batch.kids_flat,
            vec![
                (c_z0 as usize * 47 + 3) as i32,
                (c_z0 as usize * 47 + EXILE_SLOT) as i32,
            ]
        );
    }

    #[test]
    fn s36_k73_meta_packing_lru_and_s22_fail_fast() {
        let base_dir = tmp_dir("s36_k73");
        let _ = remove_dir_all(&base_dir);
        create_dir_all(&base_dir).unwrap();

        // 1. parse_model_meta accepts (18,67), (22,67), (36,73) and rejects invalid combos.
        for (tag, body, want_ns, want_ls, want_psn) in [
            (
                "s18_k67",
                r#"{"c_trunk":128,"arb_roster":true,"n_global_scalars":18,"lv_slots":67}"#,
                18usize,
                67usize,
                false,
            ),
            (
                "s22_k67",
                r#"{"c_trunk":128,"arb_roster":true,"n_global_scalars":22,"per_side_necro":true,"lv_slots":67}"#,
                22usize,
                67usize,
                true,
            ),
            (
                "s36_k73",
                r#"{"c_trunk":128,"arb_roster":true,"n_global_scalars":36,"per_side_necro":true,"lv_slots":73,"adv_necro_sel":true}"#,
                36usize,
                73usize,
                true,
            ),
        ] {
            let d = base_dir.join(tag);
            create_dir_all(&d).unwrap();
            write(d.join("lattice.json"), body).unwrap();
            let m = parse_model_meta(&d).unwrap();
            assert_eq!(m.n_scalars, want_ns, "{tag}");
            assert_eq!(m.lv_slots, want_ls, "{tag}");
            assert_eq!(m.per_side_necro, want_psn, "{tag}");
        }
        for (tag, body) in [
            (
                "bad_s22_k73",
                r#"{"c_trunk":128,"arb_roster":true,"n_global_scalars":22,"per_side_necro":true,"lv_slots":73}"#,
            ),
            (
                "bad_s36_k67",
                r#"{"c_trunk":128,"arb_roster":true,"n_global_scalars":36,"per_side_necro":true,"lv_slots":67}"#,
            ),
            (
                "bad_s36_no_psn",
                r#"{"c_trunk":128,"arb_roster":true,"n_global_scalars":36,"per_side_necro":false,"lv_slots":73}"#,
            ),
        ] {
            let d = base_dir.join(tag);
            create_dir_all(&d).unwrap();
            write(d.join("lattice.json"), body).unwrap();
            assert!(parse_model_meta(&d).is_err(), "{tag} must be rejected");
        }
        let _ = remove_dir_all(&base_dir);

        // 2. TRT cache isolation for _s36_k73_ vs _s22_k67_.
        let c22 = trt_cache_name_ext(
            "tier2",
            SPARSE_PLANES,
            N_GLOBAL_SCALARS_S22,
            NET_SLOTS_ARB_K67,
            true,
            true,
            true,
            48,
            D_UNIT,
        );
        let c36 = trt_cache_name_ext(
            "tier2",
            SPARSE_PLANES,
            N_GLOBAL_SCALARS_S36,
            NET_SLOTS_ARB_K73,
            true,
            true,
            true,
            48,
            D_UNIT,
        );
        assert_ne!(c22, c36);
        assert!(c22.contains("_s22_k67_"), "{c22}");
        assert!(c36.contains("_s36_k73_"), "{c36}");

        // 3. PackedKid::from_flat dual-width k67 vs k73 and zero MoveGather/SpawnGather on PickNecro slots 67..73.
        for cell in [0usize, 17, CELLS - 1] {
            let pk_ex67 = PackedKid::from_flat((cell * NET_SLOTS_ARB_K67 + 66) as i32, NET_SLOTS_ARB_K67);
            let pk_ex73 = PackedKid::from_flat((cell * NET_SLOTS_ARB_K73 + 66) as i32, NET_SLOTS_ARB_K73);
            assert_eq!(pk_ex67, pk_ex73);
            assert_eq!(pk_ex73.unpack(0).0, 66);
            for slot in 67..73usize {
                let pk = PackedKid::from_flat((cell * NET_SLOTS_ARB_K73 + slot) as i32, NET_SLOTS_ARB_K73);
                let (ks, ksrc, kdst, kmv, _kspi, kspm) = pk.unpack(2);
                assert_eq!(ks, slot as i32);
                assert_eq!(ksrc, (2 * CELLS + cell) as i32);
                assert_eq!(kdst, ksrc);
                assert_eq!(kmv, 0.0);
                assert_eq!(kspm, 0.0);
            }
        }

        // 4. ArbBaseLru isolates adv_necro_sel, necros_used, and necro_pick_pending.
        let mut lru = ArbBaseLru::default();
        let s0 = MinionsState::with_bid(2).with_points_to_win(2);
        let s1 = s0.clone().with_adv_necro_sel(true);
        let s2 = s1.clone().with_necro_pick_pending([true, false]);
        let s3 = s2.clone().with_necros_used([0b00_0010, 0]);
        assert!(!lru.get_or_insert(&s0).1);
        assert!(!lru.get_or_insert(&s1).1);
        assert!(!lru.get_or_insert(&s2).1);
        assert!(!lru.get_or_insert(&s3).1);
        assert!(lru.get_or_insert(&s0).1);
        assert!(lru.get_or_insert(&s3).1);

        // 5. S7 strict fail-fast on s18/s22 vs allowed 1-pt --eval-necros vs s36.
        let ok_eval_necros = MinionsState::with_bid(1).with_necros([NECRO_DEADLY, NECRO_RANGED]);
        assert!(check_arb_necro_sel_compat(N_GLOBAL_SCALARS_S22, &ok_eval_necros, Stage::Fates).is_ok());
        assert!(check_arb_necro_sel_compat(N_GLOBAL_SCALARS_S22, &s1, Stage::Fates).is_err());
        assert!(check_arb_necro_sel_compat(N_GLOBAL_SCALARS_S22, &s2, Stage::PickNecro).is_err());
        let extra_hist = ok_eval_necros
            .clone()
            .with_necros_used([(1 << 2) | (1 << 0), 1 << 3]);
        assert!(check_arb_necro_sel_compat(N_GLOBAL_SCALARS_S22, &extra_hist, Stage::Fates).is_err());
        assert!(check_arb_necro_sel_compat(N_GLOBAL_SCALARS_S36, &s1, Stage::Fates).is_ok());
        assert!(check_arb_necro_sel_compat(N_GLOBAL_SCALARS_S36, &s2, Stage::PickNecro).is_ok());
        assert!(check_arb_necro_sel_compat(N_GLOBAL_SCALARS_S36, &extra_hist, Stage::Fates).is_ok());
    }
}

#[cfg(test)]
mod spells_wave1_tests {
    use std::env::{temp_dir, var as env_var};
    use std::fs::{create_dir_all, remove_dir_all, write as fs_write};
    use std::path::Path;
    use std::process::id as process_id;
    use std::sync::Arc;

    use super::{
        check_arb_spells_compat, parse_model_meta, trt_cache_name_ext, OrtLatticeEval, D_UNIT,
        D_UNIT_SPELLS, NET_SLOTS_ARB_K73, NET_SLOTS_ARB_K98, N_GLOBAL_SCALARS_S36,
        N_GLOBAL_SCALARS_S50,
    };
    use crate::game::{encode_cell, MinionsState, PHASE_ATTACK};
    use crate::lattice::{ExpandReq, LatticeEval};
    use crate::map::{idx, NUM_CELLS};
    use crate::spells::{SpellId, SpellState, WAVE1_SPELL_MASK};
    use crate::steps::{Stage, StepState, SPELL_PHASE_S1_WELL};
    use crate::units::{Unit, NECRO_BASIC, NECRO_MANA};

    #[test]
    fn s50_k98_d16_meta_trt_key_and_fail_fast() {
        // 1. parse_model_meta parses s50/k98/d16 cleanly.
        let td = temp_dir().join(format!("minions_spells_w1_ort_{}", process_id()));
        let _ = remove_dir_all(&td);
        create_dir_all(&td).unwrap();
        let meta_json = r#"{
            "c_trunk": 128,
            "arb_roster": true,
            "arb_folded": true,
            "arb_compact": true,
            "per_side_necro": true,
            "adv_necro_sel": true,
            "lview": true,
            "lview_v2": true,
            "c_hs": 48,
            "n_global_scalars": 50,
            "lv_slots": 98,
            "d_unit": 16,
            "spells_enabled": true,
            "sparse_planes": 26
        }"#;
        fs_write(td.join("lattice.json"), meta_json).unwrap();
        let meta = parse_model_meta(&td).unwrap();
        assert!(meta.arb_roster && meta.arb_compact);
        assert_eq!(meta.n_scalars, N_GLOBAL_SCALARS_S50);
        assert_eq!(meta.lv_slots, NET_SLOTS_ARB_K98);
        assert_eq!(meta.d_unit, D_UNIT_SPELLS);
        let _ = remove_dir_all(&td);

        // 2. Isolated TRT cache key includes `_s50_k98_d16`.
        let key = trt_cache_name_ext(
            "tier2",
            26,
            N_GLOBAL_SCALARS_S50,
            NET_SLOTS_ARB_K98,
            true,
            false,
            true,
            64,
            D_UNIT_SPELLS,
        );
        assert!(
            key.contains("_s50_k98_d16"),
            "TRT cache key must isolate s50/k98/d16, got {key}"
        );

        // 3. Strict fail-fast when < s50 model sees spells_enabled, spell stage, or NECRO_MANA.
        let s_plain = MinionsState::with_bid(2);
        let s_spells = MinionsState::with_bid(2).with_spells_wave1(11);
        let s_mana = MinionsState::with_bid(2).with_necros([NECRO_MANA, NECRO_BASIC]);
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S36, NET_SLOTS_ARB_K73, D_UNIT, &s_plain, Stage::Fates).is_ok());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S36, NET_SLOTS_ARB_K73, D_UNIT, &s_spells, Stage::Fates).is_err());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S36, NET_SLOTS_ARB_K73, D_UNIT, &s_plain, Stage::EndDurations).is_err());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S36, NET_SLOTS_ARB_K73, D_UNIT, &s_plain, Stage::CardSettlement).is_err());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S36, NET_SLOTS_ARB_K73, D_UNIT, &s_mana, Stage::Fates).is_err());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K98, D_UNIT_SPELLS, &s_spells, Stage::EndDurations).is_ok());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K98, D_UNIT_SPELLS, &s_spells, Stage::CardSettlement).is_ok());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K98, D_UNIT_SPELLS, &s_mana, Stage::Fates).is_ok());
    }

    #[test]
    #[ignore]
    fn cpu_ort_s50_parity_against_gen660() {
        let src_dir = env_var("TEST_S50_SRC_DIR").unwrap_or_else(|_| {
            "/home/matir/playground/data/models/minions/board10/nets/gen660".to_string()
        });
        let dst_dir = env_var("TEST_S50_ORT_DIR").unwrap_or_else(|_| "/tmp/test_s50_ort".to_string());
        let ev36 = OrtLatticeEval::load(Path::new(&src_dir), "cpu", false, 1).unwrap();
        let ev50 = OrtLatticeEval::load(Path::new(&dst_dir), "cpu", false, 1).unwrap();

        // 1. Spell-less parity across tier1, tier2 (with kids), and tier2_energy (0 kids).
        let base = MinionsState::with_bid(2).with_adv_necro_sel(true);
        let mut root = StepState::begin(&base, 7);
        let (_, v36) = ev36.both(&[], &[&root]).unwrap();
        let (_, v50) = ev50.both(&[], &[&root]).unwrap();
        let dv1 = (v36[0].v - v50[0].v).abs();
        assert!(
            dv1 < 1e-4,
            "tier1 value parity mismatch: v36={} v50={} diff={dv1}",
            v36[0].v,
            v50[0].v
        );

        let opts = root.options();
        let cell = match root.stage {
            Stage::Fates => root.enemies[root.idx],
            Stage::Moves | Stage::PickNecro => root.friends[root.idx],
            Stage::Spawns => root.spawn_cells[root.idx],
            Stage::Terminal
            | Stage::EndDurations
            | Stage::CardSettlement
            | Stage::PostCombatBoard
            | Stage::CombatSpells => 0,
        };
        let slots: Vec<(u8, u8)> = opts.iter().take(6).map(|&ch| (cell, ch)).collect();
        let reqs36 = [
            ExpandReq { root: &root, node: &root, slots: &slots, trunk: v36[0].trunk.clone() },
            ExpandReq { root: &root, node: &root, slots: &[], trunk: v36[0].trunk.clone() },
        ];
        let reqs50 = [
            ExpandReq { root: &root, node: &root, slots: &slots, trunk: v50[0].trunk.clone() },
            ExpandReq { root: &root, node: &root, slots: &[], trunk: v50[0].trunk.clone() },
        ];
        let (e36, _) = ev36.both(&reqs36, &[]).unwrap();
        let (e50, _) = ev50.both(&reqs50, &[]).unwrap();
        let mut max_lp = 0.0f32;
        for (&a, &b) in e36[0].logits.iter().zip(e50[0].logits.iter()) {
            max_lp = max_lp.max((a - b).abs());
        }
        let de = (e36[1].energy - e50[1].energy).abs();
        assert!(max_lp < 1e-4, "tier2 logits parity mismatch: max_lp={max_lp}");
        assert!(
            de < 5e-4,
            "tier2_energy parity mismatch: e36={} e50={} diff={de}",
            e36[1].energy,
            e50[1].energy
        );

        // 2. Spells-enabled evaluation on s50/k98/d16 (EndDurations + CardSettlement + NECRO_MANA)
        //    and strict fail-fast on s36.
        let mut sb = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_MANA, NECRO_BASIC]);
        sb.cells = [0; NUM_CELLS];
        sb.pstate = [0; NUM_CELLS];
        sb.water = 0;
        sb.side = 0;
        sb.phase = PHASE_ATTACK;
        sb.spawn_locked = true;
        sb.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        sb.cells[idx(0, 1) as usize] = encode_cell(0, Unit::ZOMBIE);
        sb.cells[idx(4, 4) as usize] = encode_cell(1, Unit::NECROMANCER);
        sb.cells[idx(4, 3) as usize] = encode_cell(1, Unit::ZOMBIE);
        let mut sp = SpellState::empty_hands(WAVE1_SPELL_MASK, false, 42);
        sp.mana = -1;
        {
            let c = sp.cold_mut();
            c.hands[0][SpellId::Shield as usize] = 1;
            c.hands[0][SpellId::Weaken as usize] = 1;
            c.hands[0][SpellId::ManaWell as usize] = 1;
            c.hands[1][SpellId::Drain as usize] = 1;
        }
        sb.spells_enabled = true;
        sb.spells = Some(Box::new(sp));

        let sroot = StepState::begin(&sb, 13);
        assert!(
            ev36.both(&[], &[&sroot]).is_err(),
            "s36 MUST reject spells_enabled position"
        );
        let (_, sv50) = ev50.both(&[], &[&sroot]).unwrap();
        assert!(sv50[0].v.is_finite());

        let mut st_ed = sroot.clone();
        st_ed.stage = Stage::EndDurations;
        st_ed.post = Some(Arc::new(sb.clone()));
        let ed_slots: Vec<(u8, u8)> = st_ed
            .spell_options()
            .into_iter()
            .map(|(ch, c)| (c, ch))
            .collect();
        let mut sb_cs = sb.clone().with_necros([NECRO_BASIC, NECRO_BASIC]);
        sb_cs.spells.as_deref_mut().unwrap().mana = -1;
        let mut st_cs = StepState::begin(&sb_cs, 14);
        st_cs.stage = Stage::CardSettlement;
        st_cs.spell_phase = SPELL_PHASE_S1_WELL;
        st_cs.post = Some(Arc::new(sb_cs));
        let cs_slots: Vec<(u8, u8)> = st_cs
            .spell_options()
            .into_iter()
            .map(|(ch, c)| (c, ch))
            .collect();
        assert_eq!(cs_slots.len(), 2, "S1 CardSettlement must expose 2 kids (use/skip mana_well)");
        let sreqs = [
            ExpandReq { root: &sroot, node: &st_ed, slots: &ed_slots, trunk: sv50[0].trunk.clone() },
            ExpandReq { root: &sroot, node: &st_cs, slots: &cs_slots, trunk: sv50[0].trunk.clone() },
            ExpandReq { root: &sroot, node: &st_ed, slots: &[], trunk: sv50[0].trunk.clone() },
        ];
        let (se50, _) = ev50.both(&sreqs, &[]).unwrap();
        assert_eq!(se50[0].logits.len(), ed_slots.len());
        assert_eq!(se50[1].logits.len(), cs_slots.len());
        assert!(se50[0].logits.iter().all(|x| x.is_finite()));
        assert!(se50[1].logits.iter().all(|x| x.is_finite()));
        assert!(se50[2].energy.is_finite());
        eprintln!(
            "CPU ORT s50/k98/d16 parity OK: dv1={dv1:.3e} max_lp={max_lp:.3e} de={de:.3e} (ed_kids={} cs_kids={})",
            ed_slots.len(),
            cs_slots.len()
        );
    }
}

#[cfg(test)]
mod spells_full46_tests {
    use std::env::{set_var, temp_dir, var as env_var};
    use std::fs::{create_dir_all, read_to_string, remove_dir_all, write as fs_write};
    use std::path::PathBuf;
    use std::process::{id as process_id, Command};

    use serde_json::{from_str as json_from_str, json, Value as JsonValue};

    use super::{
        check_arb_spells_compat, parse_model_meta, trt_cache_name_ext, ut0_pack_len_for,
        ArbBaseLru, OrtLatticeEval, D_UNIT, D_UNIT_SPELLS, D_UNIT_SPELLS_FULL, NET_SLOTS_ARB_K104,
        NET_SLOTS_ARB_K73, NET_SLOTS_ARB_K98, N_GLOBAL_SCALARS_S36, N_GLOBAL_SCALARS_S50,
    };
    use crate::bitboard::bit;
    use crate::game::{encode_cell, MinionsState, PHASE_ATTACK};
    use crate::lattice::{ExpandReq, LatticeEval};
    use crate::lview::{
        arb_node_inputs, arb_turn_inputs, necro_vecs_of_20, net_slot_for, roster_static_of_20,
        roster_tbl_of_20,
    };
    use crate::map::{idx, N, NUM_CELLS};
    use crate::spells::{SpellId, SpellState, WAVE2_SPELL_MASK};
    use crate::steps::{
        Stage, StepState, PCB_DONE_CHOICE, PCB_NECRO_BASE_CHOICE, SPELL_PHASE_S0_ALT_CARD,
    };
    use crate::units::{TerrainKind, Unit, NECRO_BASIC, NECRO_MANA, NUM_BUYABLE};

    #[test]
    fn s50_k104_d20_meta_trt_key_ut0_pack_terrain_lru_and_fail_fast() {
        let td = temp_dir().join(format!("minions_full46_meta_{}", process_id()));
        let _ = remove_dir_all(&td);
        create_dir_all(&td).unwrap();
        let meta_json = r#"{
            "c_trunk": 128,
            "arb_roster": true,
            "arb_folded": true,
            "arb_compact": true,
            "per_side_necro": true,
            "adv_necro_sel": true,
            "lview": true,
            "lview_v2": true,
            "c_hs": 48,
            "n_global_scalars": 50,
            "lv_slots": 104,
            "d_unit": 20,
            "spells_enabled": true,
            "sparse_planes": 26
        }"#;
        fs_write(td.join("lattice.json"), meta_json).unwrap();
        let meta = parse_model_meta(&td).unwrap();
        assert!(meta.arb_roster && meta.arb_compact);
        assert_eq!(meta.n_scalars, N_GLOBAL_SCALARS_S50);
        assert_eq!(meta.lv_slots, NET_SLOTS_ARB_K104);
        assert_eq!(meta.d_unit, D_UNIT_SPELLS_FULL);
        // Reject mixed (s50, k98, d20) and (s50, k104, d16) per M5 freeze.
        for bad in [
            r#"{"c_trunk":128,"arb_roster":true,"arb_folded":true,"arb_compact":true,"per_side_necro":true,"adv_necro_sel":true,"lview":true,"lview_v2":true,"c_hs":48,"n_global_scalars":50,"lv_slots":98,"d_unit":20,"spells_enabled":true}"#,
            r#"{"c_trunk":128,"arb_roster":true,"arb_folded":true,"arb_compact":true,"per_side_necro":true,"adv_necro_sel":true,"lview":true,"lview_v2":true,"c_hs":48,"n_global_scalars":50,"lv_slots":104,"d_unit":16,"spells_enabled":true}"#,
        ] {
            fs_write(td.join("lattice.json"), bad).unwrap();
            assert!(parse_model_meta(&td).is_err(), "mixed k98/d20 or k104/d16 must be rejected");
        }
        let _ = remove_dir_all(&td);

        // Isolated TRT cache key includes `_s50_k104_d20`.
        let k98 = trt_cache_name_ext(
            "tier2",
            26,
            N_GLOBAL_SCALARS_S50,
            NET_SLOTS_ARB_K98,
            true,
            false,
            true,
            48,
            D_UNIT_SPELLS,
        );
        let k104 = trt_cache_name_ext(
            "tier2",
            26,
            N_GLOBAL_SCALARS_S50,
            NET_SLOTS_ARB_K104,
            true,
            false,
            true,
            48,
            D_UNIT_SPELLS_FULL,
        );
        assert_ne!(k98, k104);
        assert!(k104.contains("_s50_k104_d20"), "got {k104}");

        // ut0_pack_len_for switches cleanly between 1200 (d<=16) and 1392 (d>16).
        assert_eq!(ut0_pack_len_for(48, D_UNIT_SPELLS), 75 * 48 + 1200);
        assert_eq!(ut0_pack_len_for(48, D_UNIT_SPELLS_FULL), 75 * 48 + 1392);

        // Fail-fast: s36 rejects PostCombatBoard/CombatSpells; legacy s50/k98/d16 rejects Wave-3+
        // state (CombatSpells, terrains, blockades, W5 banners, W3+ active_mask); Full-46 s50/k104/d20 accepts all.
        let s_plain = MinionsState::with_bid(2);
        let s_spells = MinionsState::with_bid(2).with_spells_wave1(11);
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S36, NET_SLOTS_ARB_K73, D_UNIT, &s_plain, Stage::PostCombatBoard).is_err());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S36, NET_SLOTS_ARB_K73, D_UNIT, &s_plain, Stage::CombatSpells).is_err());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K98, D_UNIT_SPELLS, &s_spells, Stage::PostCombatBoard).is_ok());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K98, D_UNIT_SPELLS, &s_spells, Stage::CombatSpells).is_err());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K104, D_UNIT_SPELLS_FULL, &s_spells, Stage::PostCombatBoard).is_ok());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K104, D_UNIT_SPELLS_FULL, &s_spells, Stage::CombatSpells).is_ok());

        // ArbBaseLru isolates differing (terrains, blockades) + k98 rejects terrains/blockades/W5 banners.
        let mut lru = ArbBaseLru::default();
        let mut s_a = MinionsState::with_bid(2).with_spells_wave1(17);
        let mut s_b = s_a.clone();
        s_b.spells.as_deref_mut().unwrap().terrains[TerrainKind::Firestorm as usize] = idx(1, 1);
        let mut s_c = s_a.clone();
        s_c.spells.as_deref_mut().unwrap().blockades[0] |= bit(idx(2, 2));
        let mut s_w5 = s_a.clone();
        s_w5.spells.as_deref_mut().unwrap().unit_durs[idx(0, 0) as usize].banners = 1;
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K98, D_UNIT_SPELLS, &s_b, Stage::Fates).is_err());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K98, D_UNIT_SPELLS, &s_c, Stage::Fates).is_err());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K98, D_UNIT_SPELLS, &s_w5, Stage::Fates).is_err());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K104, D_UNIT_SPELLS_FULL, &s_b, Stage::Fates).is_ok());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K104, D_UNIT_SPELLS_FULL, &s_c, Stage::Fates).is_ok());
        assert!(check_arb_spells_compat(N_GLOBAL_SCALARS_S50, NET_SLOTS_ARB_K104, D_UNIT_SPELLS_FULL, &s_w5, Stage::Fates).is_ok());
        assert!(!lru.get_or_insert(&s_a).1);
        assert!(!lru.get_or_insert(&s_b).1);
        assert!(!lru.get_or_insert(&s_c).1);
        assert!(lru.get_or_insert(&s_a).1);
        assert!(lru.get_or_insert(&s_b).1);
        assert!(lru.get_or_insert(&s_c).1);
        // Keep s_a mutable check clean.
        s_a.spells.as_deref_mut().unwrap().blockades[0] |= bit(idx(2, 2));
        assert!(lru.get_or_insert(&s_a).1);
    }

    #[test]
    fn cpu_ort_full46_s50_k104_d20_dur21_flags8_parity() {
        // Export a small Full-46 (s50/k104/d20/dur21/flags8) model via python/minions_lattice_learner.py
        // and verify Rust CPU ORT (`OrtLatticeEval`) matches PyTorch eager within `< 1e-4` across
        // `t0`, `tier1`, `tier2` (including `PostCombatBoard`, `EndDurations`, `S0_ALT_CARD`, `k104`,
        // `dur21` with terrains/blockades), and `tier2_energy`!
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
            .expect("repo root")
            .to_path_buf();
        let venv_candidates = [
            repo_root.join("python/.venv/bin/python"),
            PathBuf::from("/home/matir/playground/python/.venv/bin/python"),
        ];
        let py_bin = venv_candidates
            .into_iter()
            .find(|p| p.exists())
            .unwrap_or_else(|| PathBuf::from("python3"));
        let td = temp_dir().join(format!("minions_full46_ort_parity_{}", process_id()));
        let _ = remove_dir_all(&td);
        create_dir_all(&td).unwrap();

        // Build a rich Wave-2 position with terrains, blockades, NECRO_MANA, and S0_ALT_CARD.
        let mut s = MinionsState::with_map_and_bid(0, 0, 0).with_necros([NECRO_MANA, NECRO_BASIC]);
        s.cells = [0; NUM_CELLS];
        s.pstate = [0; NUM_CELLS];
        s.water = 0;
        s.side = 0;
        s.phase = PHASE_ATTACK;
        s.spawn_locked = false;
        s.money = [3, 0];
        s.reinforcements = [[0; NUM_BUYABLE]; 2];
        s.cells[idx(0, 0) as usize] = encode_cell(0, Unit::NECROMANCER);
        s.cells[idx(1, 0) as usize] = encode_cell(0, Unit::SKELETON);
        s.cells[idx(4, 4) as usize] = encode_cell(1, Unit::NECROMANCER);
        s.cells[idx(4, 3) as usize] = encode_cell(1, Unit::GHOST);
        let mut sp = SpellState::empty_hands(WAVE2_SPELL_MASK, false, 0x1357);
        sp.mana = 1;
        sp.terrains[TerrainKind::Firestorm as usize] = idx(2, 2);
        sp.terrains[TerrainKind::Flood as usize] = idx(3, 2);
        sp.blockades[0] |= bit(idx(2, 2)) | bit(idx(2, 3));
        {
            let c = sp.cold_mut();
            c.hands[0][SpellId::RaiseZombie as usize] = 1;
            c.hands[0][SpellId::Shield as usize] = 1;
            c.hands[0][SpellId::Weaken as usize] = 1;
            c.hands[1][SpellId::Drain as usize] = 1;
        }
        s.spells_enabled = true;
        s.spells = Some(Box::new(sp));

        let mut root = StepState::begin(&s, 17);
        root.allow_exile = true;
        let mut st_pcb = root.clone();
        while st_pcb.stage == Stage::Fates {
            let c = st_pcb.undecided()[0];
            let w = *st_pcb.witness();
            st_pcb = st_pcb.lattice_child_at(Some(c), 0, w);
        }
        assert_eq!(st_pcb.stage, Stage::PostCombatBoard);
        let pcb_slots: Vec<(u8, u8)> = st_pcb
            .spell_options()
            .into_iter()
            .take(8)
            .map(|(ch, c)| (c, ch))
            .collect();
        let st_ed = st_pcb
            .spell_child(PCB_NECRO_BASE_CHOICE, idx(0, 0))
            .spell_child(Unit::SKELETON.0, idx(1, 0))
            .spell_child(Unit::ZOMBIE.0, idx(0, 1))
            .spell_child(PCB_DONE_CHOICE, 0);
        assert_eq!(st_ed.stage, Stage::EndDurations);
        let ed_slots: Vec<(u8, u8)> = st_ed
            .spell_options()
            .into_iter()
            .take(6)
            .map(|(ch, c)| (c, ch))
            .collect();
        let st_s0 = st_ed.spell_child(0, 0);
        assert_eq!(st_s0.stage, Stage::CardSettlement);
        assert_eq!(st_s0.spell_phase, SPELL_PHASE_S0_ALT_CARD);
        let s0_slots: Vec<(u8, u8)> = st_s0
            .spell_options()
            .into_iter()
            .map(|(ch, c)| (c, ch))
            .collect();
        let mut st_cs = st_pcb.clone();
        st_cs.stage = Stage::CombatSpells;
        // Exercise Full-46 k104 extra slots 98..=103 (`choice = 1..=6` on CombatSpells) + slot 75.
        let cs_slots: Vec<(u8, u8)> = vec![
            (0, 0),
            (idx(2, 2), 1),
            (idx(2, 2), 2),
            (idx(3, 2), 3),
            (idx(3, 3), 4),
            (idx(1, 2), 5),
            (idx(4, 3), 6),
        ];

        // Serialize the exact Rust-encoded inputs so Python evaluates the identical tensors in PyTorch!
        let ti = arb_turn_inputs(&root.base);
        let rstat = roster_static_of_20(root.base.roster, root.base.avail[0], root.base.avail[1]);
        let rtbl = roster_tbl_of_20(root.base.roster);
        let rnecro = necro_vecs_of_20(&root.base);
        let ni_pcb = arb_node_inputs(&st_pcb);
        let ni_ed = arb_node_inputs(&st_ed);
        let ni_s0 = arb_node_inputs(&st_s0);
        let ni_cs = arb_node_inputs(&st_cs);
        let enc_slots = |stage: Stage, slots: &[(u8, u8)]| -> Vec<(usize, usize)> {
            slots
                .iter()
                .map(|&(cell, ch)| {
                    (
                        cell as usize,
                        net_slot_for(NET_SLOTS_ARB_K104, stage, ch) as usize,
                    )
                })
                .collect()
        };
        let payload = json!({
            "board_n": N,
            "rstat": rstat,
            "rtbl": rtbl,
            "rnecro": rnecro,
            "rboard": ti.rboard.to_vec(),
            "rterr": ti.rterr.to_vec(),
            "rscal": ti.rscal.to_vec(),
            "rreinf": ti.rreinf.to_vec(),
            "rspell": ti.rspell.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
            "rdur": ti.rdur.iter().map(|c| c.to_vec()).collect::<Vec<_>>(),
            "nodes": [
                {
                    "nfinal": ni_pcb.nfinal.to_vec(),
                    "nflags": ni_pcb.nflags.to_vec(),
                    "nscal": ni_pcb.nscal.to_vec(),
                    "nreinf": ni_pcb.nreinf.to_vec(),
                    "nspell": ni_pcb.nspell.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
                    "ndur": ni_pcb.ndur.iter().map(|c| c.to_vec()).collect::<Vec<_>>(),
                    "kids": enc_slots(st_pcb.stage, &pcb_slots),
                },
                {
                    "nfinal": ni_ed.nfinal.to_vec(),
                    "nflags": ni_ed.nflags.to_vec(),
                    "nscal": ni_ed.nscal.to_vec(),
                    "nreinf": ni_ed.nreinf.to_vec(),
                    "nspell": ni_ed.nspell.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
                    "ndur": ni_ed.ndur.iter().map(|c| c.to_vec()).collect::<Vec<_>>(),
                    "kids": enc_slots(st_ed.stage, &ed_slots),
                },
                {
                    "nfinal": ni_s0.nfinal.to_vec(),
                    "nflags": ni_s0.nflags.to_vec(),
                    "nscal": ni_s0.nscal.to_vec(),
                    "nreinf": ni_s0.nreinf.to_vec(),
                    "nspell": ni_s0.nspell.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
                    "ndur": ni_s0.ndur.iter().map(|c| c.to_vec()).collect::<Vec<_>>(),
                    "kids": enc_slots(st_s0.stage, &s0_slots),
                },
                {
                    "nfinal": ni_cs.nfinal.to_vec(),
                    "nflags": ni_cs.nflags.to_vec(),
                    "nscal": ni_cs.nscal.to_vec(),
                    "nreinf": ni_cs.nreinf.to_vec(),
                    "nspell": ni_cs.nspell.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
                    "ndur": ni_cs.ndur.iter().map(|c| c.to_vec()).collect::<Vec<_>>(),
                    "kids": enc_slots(st_cs.stage, &cs_slots),
                },
            ]
        });
        let req_path = td.join("inputs.json");
        let ref_path = td.join("ref.json");
        let model_dir = td.join("model");
        create_dir_all(&model_dir).unwrap();
        fs_write(&req_path, payload.to_string()).unwrap();

        let py_script = r#"
import json, os, sys
import torch
sys.path.insert(0, os.path.join(sys.argv[1], "python"))
with open(sys.argv[2]) as f:
    inp = json.load(f)
os.environ["MINIONS_N"] = str(inp["board_n"])
import minions_lattice_learner as mll

torch.manual_seed(12345)
dev = torch.device("cpu")
t0 = mll.RosterT0Net(d_unit=20).to(dev)
pos = mll.PosNetArb(ch=32, blocks=2, d_unit=20, n_global_scalars=50, per_side_necro=True, dur_feat_dim=21).to(dev)
trunk = mll.TrunkArb(pos).to(dev)
t2 = mll.T2NetArb(
    c_trunk=32, ch=24, blocks=2, lview=True, kid_move_gather=True,
    d_unit=20, n_global_scalars=50, per_side_necro=True, lv_slots=104,
    dur_feat_dim=21, flags_dim=8,
).to(dev)
# Perturb zero-init weights slightly so every Full-46 branch (d20, k104, dur21, flags8) is active.
with torch.no_grad():
    for m in (t0, trunk, t2):
        for p in m.parameters():
            if p.numel() > 0 and p.abs().max().item() == 0.0:
                p.normal_(0.0, 0.05)
t0.eval(); trunk.eval(); t2.eval()
mll.export_onnx_arb(t0, trunk, t2, sys.argv[3], dev, folded=True, compact=True, split_ehead=True)

with torch.no_grad():
    rstat = torch.tensor([inp["rstat"]], dtype=torch.float32, device=dev)
    rtbl = torch.tensor([inp["rtbl"]], dtype=torch.float32, device=dev)
    rnecro = torch.tensor([inp["rnecro"]], dtype=torch.float32, device=dev)
    rboard = torch.tensor([inp["rboard"]], dtype=torch.int32, device=dev)
    rterr = torch.tensor([inp["rterr"]], dtype=torch.int32, device=dev)
    rscal = torch.tensor([inp["rscal"]], dtype=torch.float32, device=dev)
    rreinf = torch.tensor([inp["rreinf"]], dtype=torch.float32, device=dev)
    rspell = torch.tensor([inp["rspell"]], dtype=torch.uint8, device=dev)
    rdur = torch.tensor([inp["rdur"]], dtype=torch.uint8, device=dev)

    f_w = mll.fold_t2_arb_weights(t2)
    t0_mod = mll.T0ExportFolded(t0, t2, folded=f_w).to(dev).eval()
    t1_mod = mll.Tier1ExportArbFolded(trunk, t2, use_t2_value=True, pos_value=True, folded=f_w).to(dev).eval()
    t2_mod = mll.Tier2ExportArbCompact(t2, folded=f_w, include_ehead=False).to(dev).eval()
    t2e_mod = mll.Tier2EnergyExportArbFolded(t2, folded=f_w).to(dev).eval()

    t0_ctx, t0_slot, r_final48, r_reinf48, r_tbl16, r_slot_fc, r_stat_b = t0_mod(rstat, rnecro)
    ut0_pack = mll.pack_ut0_tensors(r_final48, r_reinf48, r_tbl16, r_slot_fc, r_stat_b)
    v1_f, h_f = t1_mod(rboard, rterr, rscal, rreinf, rtbl, t0_ctx, rnecro, rspell, rdur)
    h_eager, _ = trunk(rboard, rterr, rscal, rreinf, rtbl, t0_ctx, rnecro=rnecro, rspell=rspell, rdur=rdur)
    _, v1_eager = t2.forward_root(
        h_eager, rboard, rterr, rtbl, t0_ctx, rreinf, rscal, rnecro=rnecro, rspell=rspell, rdur=rdur
    )
    out = {
        "v1": float(v1_f[0].item()),
        "v1_eager": float(torch.sigmoid(v1_eager[0]).item()),
        "nodes": [],
    }
    hidx = torch.zeros(1, dtype=torch.int32, device=dev)
    for nd in inp["nodes"]:
        nfinal = torch.tensor([nd["nfinal"]], dtype=torch.int32, device=dev)
        nflags = torch.tensor([nd["nflags"]], dtype=torch.uint8, device=dev)
        nscal = torch.tensor([nd["nscal"]], dtype=torch.float32, device=dev)
        nreinf = torch.tensor([nd["nreinf"]], dtype=torch.float32, device=dev)
        nspell = torch.tensor([nd["nspell"]], dtype=torch.uint8, device=dev)
        ndur = torch.tensor([nd["ndur"]], dtype=torch.uint8, device=dev)
        k_pack = torch.tensor([(sl << 7) | cell for (cell, sl) in nd["kids"]], dtype=torch.int32, device=dev)
        nv_f, kid_lv_f = t2_mod(h_f, ut0_pack, hidx, nfinal, nflags, nreinf, nscal, nspell, ndur, k_pack)
        _, en_f = t2e_mod(h_f, ut0_pack, hidx, nfinal, nflags, nreinf, nscal, nspell, ndur)
        lp_f = kid_lv_f[:, 0].float()
        kv_f = kid_lv_f[:, 1].float()
        lp_e, kv_e_log, nv_e_log, aux_e = t2(
            h_eager, rboard, rterr, rtbl, t0_ctx, t0_slot, nfinal, nflags, nreinf, nscal,
            rnecro=rnecro, rdur=rdur, ndur=ndur, nspell=nspell,
        )
        kv_e = torch.sigmoid(kv_e_log)
        nv_e = torch.sigmoid(nv_e_log)
        out["nodes"].append({
            "logits": [float(x) for x in lp_f.tolist()],
            "values": [float(x) for x in kv_f.tolist()],
            "value": float(nv_f[0].item()),
            "energy": float(en_f[0].item()),
            "logits_eager": [float(lp_e[0, cell * 104 + sl].item()) for (cell, sl) in nd["kids"]],
            "values_eager": [float(kv_e[0, cell * 104 + sl].item()) for (cell, sl) in nd["kids"]],
            "value_eager": float(nv_e[0].item()),
            "energy_eager": float(aux_e[0, 1].item()),
        })
with open(sys.argv[4], "w") as f:
    json.dump(out, f)
"#;
        let out = Command::new(&py_bin)
            .arg("-c")
            .arg(py_script)
            .arg(&repo_root)
            .arg(&req_path)
            .arg(&model_dir)
            .arg(&ref_path)
            .env("CUDA_VISIBLE_DEVICES", "")
            .output()
            .expect("spawn python for Full-46 ONNX export");
        assert!(
            out.status.success(),
            "python Full-46 export failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );

        // Locate ORT shared lib if not already set in env.
        if env_var("ORT_DYLIB_PATH").is_err() {
            let candidates = [
                repo_root.join("python/.venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.26.0"),
                repo_root.join("python/.venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so"),
                PathBuf::from("/home/matir/playground/python/.venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.26.0"),
            ];
            for c in &candidates {
                if c.exists() {
                    set_var("ORT_DYLIB_PATH", c);
                    break;
                }
            }
        }

        let ref_json: JsonValue = json_from_str(&read_to_string(&ref_path).unwrap()).unwrap();
        let ev = OrtLatticeEval::load(&model_dir, "cpu", false, 1).unwrap();
        let (_, v_rust) = ev.both(&[], &[&root]).unwrap();
        let v1_ref = ref_json["v1"].as_f64().unwrap() as f32;
        let dv1 = (v_rust[0].v - v1_ref).abs();
        assert!(
            dv1 < 1e-4,
            "Full-46 T1 value parity mismatch: rust={} py={} diff={dv1}",
            v_rust[0].v,
            v1_ref
        );

        let reqs = [
            ExpandReq {
                root: &root,
                node: &st_pcb,
                slots: &pcb_slots,
                trunk: v_rust[0].trunk.clone(),
            },
            ExpandReq {
                root: &root,
                node: &st_ed,
                slots: &ed_slots,
                trunk: v_rust[0].trunk.clone(),
            },
            ExpandReq {
                root: &root,
                node: &st_s0,
                slots: &s0_slots,
                trunk: v_rust[0].trunk.clone(),
            },
            ExpandReq {
                root: &root,
                node: &st_cs,
                slots: &cs_slots,
                trunk: v_rust[0].trunk.clone(),
            },
            ExpandReq {
                root: &root,
                node: &st_pcb,
                slots: &[],
                trunk: v_rust[0].trunk.clone(),
            },
            ExpandReq {
                root: &root,
                node: &st_ed,
                slots: &[],
                trunk: v_rust[0].trunk.clone(),
            },
            ExpandReq {
                root: &root,
                node: &st_s0,
                slots: &[],
                trunk: v_rust[0].trunk.clone(),
            },
            ExpandReq {
                root: &root,
                node: &st_cs,
                slots: &[],
                trunk: v_rust[0].trunk.clone(),
            },
        ];
        let (exp_rust, _) = ev.both(&reqs, &[]).unwrap();
        let mut max_lp = 0.0f32;
        let mut max_kv = 0.0f32;
        let mut max_nv = 0.0f32;
        let mut max_en = 0.0f32;
        let mut max_eager = 0.0f32;
        for i in 0..4 {
            let ref_nd = &ref_json["nodes"][i];
            let lp_ref: Vec<f32> = ref_nd["logits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let kv_ref: Vec<f32> = ref_nd["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let lp_e: Vec<f32> = ref_nd["logits_eager"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let kv_e: Vec<f32> = ref_nd["values_eager"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let nv_ref = ref_nd["value"].as_f64().unwrap() as f32;
            let en_ref = ref_nd["energy"].as_f64().unwrap() as f32;
            let nv_e = ref_nd["value_eager"].as_f64().unwrap() as f32;
            let en_e = ref_nd["energy_eager"].as_f64().unwrap() as f32;
            assert_eq!(exp_rust[i].logits.len(), lp_ref.len());
            for (&a, &b) in exp_rust[i].logits.iter().zip(lp_ref.iter()) {
                max_lp = max_lp.max((a - b).abs());
            }
            for (&a, &b) in exp_rust[i].values.iter().zip(kv_ref.iter()) {
                max_kv = max_kv.max((a - b).abs());
            }
            for (&a, &b) in exp_rust[i].logits.iter().zip(lp_e.iter()) {
                max_eager = max_eager.max((a - b).abs());
            }
            for (&a, &b) in exp_rust[i].values.iter().zip(kv_e.iter()) {
                max_eager = max_eager.max((a - b).abs());
            }
            max_nv = max_nv.max((exp_rust[i].value - nv_ref).abs());
            max_en = max_en.max((exp_rust[i + 4].energy - en_ref).abs());
            max_eager = max_eager
                .max((exp_rust[i].value - nv_e).abs())
                .max((exp_rust[i + 4].energy - en_e).abs());
        }
        // `kid_lv` is exported in FP16 (`fp16_io=True`), where 1 ULP near 0.5 is 2^-11 = 0.00048828125;
        // `v1`, `v2` (`nv`), and `energy` (`en`) are FP32 (< 1e-4).
        assert!(max_lp <= 5e-4, "Full-46 T2 folded logits diff={max_lp}");
        assert!(max_kv <= 5e-4, "Full-46 T2 folded kid values diff={max_kv}");
        assert!(max_nv < 1e-4, "Full-46 T2 folded node value diff={max_nv}");
        assert!(max_en < 1e-4, "Full-46 T2 folded energy diff={max_en}");
        assert!(max_eager < 1e-3, "Full-46 T2 eager FP32 diff={max_eager}");
        eprintln!(
            "CPU ORT Full-46 s50/k104/d20/dur21/flags8 parity OK: dv1={dv1:.3e} max_lp={max_lp:.3e} max_kv={max_kv:.3e} max_nv={max_nv:.3e} max_en={max_en:.3e} max_fp32_eager={max_eager:.3e}"
        );
        let _ = remove_dir_all(&td);
    }
}
