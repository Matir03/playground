//! Quantized NNUE for the cheap tier 2 (2026-10-30, the user's design: a
//! Stockfish-style network called on each child in the step tree's fixed
//! order, accumulators kept on the nodes, int8 layers with AVX2 / AVX-VNNI).
//!
//! The layout and integer scaling follow Stockfish's NNUE (SFNNv5+): an int16
//! feature transformer (accumulator), the pairwise product of its two clipped
//! halves packed to uint8, then per layer stack (here: one per step stage --
//! fates, moves, spawns, a complete turn) fc0 L1/2 -> 16 (the 16th output a
//! passthrough added to the result), squared and plain clipped ReLU of the
//! other 15 -> 30 (+2 zero pad) uint8, fc1 32 -> 32, clipped ReLU, fc2 32 ->
//! 1. Weights are int8 with scale 64, activations uint8 with 127 = 1.0, the
//! accumulator int16 with 255 = 1.0; the output is a logit (value for the
//! root's mover after a sigmoid).
//!
//! Float equivalent (the trainer must match): t = clamp(a1, 0, 1) * clamp(a2,
//! 0, 1) * 127/128 (a = accumulator halves); y0 = W0 t + b0; h = [clamp(y0,
//! 0, 1)^2 * 127/128, clamp(y0, 0, 1)] (first 15); y1 = clamp(W1 h + b1, 0,
//! 1); out = W2 y1 + b2 + y0[15].
//!
//! Kernels are written from Stockfish's (src/nnue/layers/affine_transform*.h,
//! nnue_feature_transformer.h) with Rust intrinsics; a scalar path computes
//! the same integers (tests check equality).

use std::arch::x86_64::*;

use crate::steps::{Stage, StepState};

pub const STACKS: usize = 4;
const FC0_OUT: usize = 16;
const FC1_IN: usize = 32;
const FC1_OUT: usize = 32;
/// Output scale: int32 at fc2 / (64 * 127) is the float logit.
const OUT_SCALE: f32 = 64.0 * 127.0;

pub struct Net8 {
    pub l1: usize,
    pub n_feat: usize,
    /// [n_feat][l1]
    pub ft_w: Vec<i16>,
    pub ft_b: Vec<i16>,
    pub stacks: Vec<Stack>,
}

/// One layer stack. fc0 weights are stored in Stockfish's blocked order for
/// the 4-input broadcast kernel: for input chunk i (inputs 4i..4i+4) and
/// output o, bytes at [(i * FC0_OUT + o) * 4 ..][..4].
pub struct Stack {
    pub fc0_w: Vec<i8>,
    pub fc0_b: [i32; FC0_OUT],
    /// [(chunk * FC1_OUT + o) * 4 ..][..4], 8 chunks of 4 inputs.
    pub fc1_w: Vec<i8>,
    pub fc1_b: [i32; FC1_OUT],
    pub fc2_w: [i8; FC1_OUT],
    pub fc2_b: i32,
}

/// An accumulator (int16, 32-byte aligned via the Vec of __m256i words).
#[derive(Clone)]
pub struct Acc {
    pub v: Vec<__m256i>,
}

impl Acc {
    /// Add a per-position bias (the trunk head's projection), wrapping like
    /// the feature rows.
    pub fn add_i16(&mut self, b: &[i16]) {
        for (x, y) in self.as_i16_mut().iter_mut().zip(b) {
            *x = x.wrapping_add(*y);
        }
    }

    pub fn zeros(l1: usize) -> Acc {
        Acc {
            v: vec![unsafe { _mm256_setzero_si256() }; l1 / 16],
        }
    }
    fn as_i16(&self) -> &[i16] {
        unsafe { std::slice::from_raw_parts(self.v.as_ptr() as *const i16, self.v.len() * 16) }
    }
    fn as_i16_mut(&mut self) -> &mut [i16] {
        unsafe {
            std::slice::from_raw_parts_mut(self.v.as_mut_ptr() as *mut i16, self.v.len() * 16)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Isa {
    Scalar,
    Avx2,
    Vnni,
}

pub fn detect() -> Isa {
    if is_x86_feature_detected!("avxvnni") && is_x86_feature_detected!("avx2") {
        Isa::Vnni
    } else if is_x86_feature_detected!("avx2") {
        Isa::Avx2
    } else {
        Isa::Scalar
    }
}

/// Scratch buffers for one evaluation (aligned).
pub struct Scratch {
    t: Vec<__m256i>,
    h: [u8; FC1_IN],
    y1: [u8; FC1_OUT],
}

impl Net8 {
    /// Random weights in Stockfish-like ranges (benchmarks and tests).
    pub fn random(l1: usize, n_feat: usize, seed: u64) -> Net8 {
        use rand::{Rng, SeedableRng};
        assert!(l1 % 64 == 0);
        let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut i8v = |n: usize| -> Vec<i8> { (0..n).map(|_| r.gen_range(-40i8..=40)).collect() };
        let ft_w: Vec<i16> = {
            let mut r2 = rand_chacha::ChaCha8Rng::seed_from_u64(seed ^ 1);
            (0..n_feat * l1)
                .map(|_| r2.gen_range(-30i16..=30))
                .collect()
        };
        let ft_b = vec![60i16; l1];
        let stacks = (0..STACKS)
            .map(|_| Stack {
                fc0_w: i8v(l1 / 2 * FC0_OUT),
                fc0_b: [500; FC0_OUT],
                fc1_w: i8v(FC1_IN * FC1_OUT),
                fc1_b: [300; FC1_OUT],
                fc2_w: {
                    let v = i8v(FC1_OUT);
                    let mut a = [0i8; FC1_OUT];
                    a.copy_from_slice(&v);
                    a
                },
                fc2_b: 0,
            })
            .collect();
        Net8 {
            l1,
            n_feat,
            ft_w,
            ft_b,
            stacks,
        }
    }

    pub fn scratch(&self) -> Scratch {
        Scratch {
            t: vec![unsafe { _mm256_setzero_si256() }; self.l1 / 2 / 32],
            h: [0; FC1_IN],
            y1: [0; FC1_OUT],
        }
    }

    /// The accumulator of a feature set from scratch.
    pub fn refresh(&self, feats: &[u16], acc: &mut Acc) {
        let a = acc.as_i16_mut();
        a.copy_from_slice(&self.ft_b);
        for &f in feats {
            let row = &self.ft_w[f as usize * self.l1..(f as usize + 1) * self.l1];
            for (x, w) in a.iter_mut().zip(row) {
                *x = x.wrapping_add(*w);
            }
        }
    }

    /// `dst = src + rows(add) - rows(sub)` (a child's accumulator from its
    /// parent's: the incremental update).
    pub fn update(&self, isa: Isa, src: &Acc, add: &[u16], sub: &[u16], dst: &mut Acc) {
        match isa {
            Isa::Scalar => {
                let (s, d) = (src.as_i16(), dst.as_i16_mut());
                d.copy_from_slice(s);
                for &f in add {
                    for (x, w) in d.iter_mut().zip(&self.ft_w[f as usize * self.l1..]) {
                        *x = x.wrapping_add(*w);
                    }
                }
                for &f in sub {
                    for (x, w) in d.iter_mut().zip(&self.ft_w[f as usize * self.l1..]) {
                        *x = x.wrapping_sub(*w);
                    }
                }
            }
            _ => unsafe { self.update_avx2(src, add, sub, dst) },
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn update_avx2(&self, src: &Acc, add: &[u16], sub: &[u16], dst: &mut Acc) {
        // Stockfish's update in register-sized tiles: each tile of the
        // accumulator is loaded once, every changed row applied, stored once.
        const TILE: usize = 8; // 8 ymm = 128 int16
        let n = self.l1 / 16;
        let mut t = 0;
        while t < n {
            let w = TILE.min(n - t);
            let mut r = [_mm256_setzero_si256(); TILE];
            for k in 0..w {
                r[k] = src.v[t + k];
            }
            for &f in add {
                let p = self.ft_w.as_ptr().add(f as usize * self.l1 + t * 16) as *const __m256i;
                for k in 0..w {
                    r[k] = _mm256_add_epi16(r[k], _mm256_loadu_si256(p.add(k)));
                }
            }
            for &f in sub {
                let p = self.ft_w.as_ptr().add(f as usize * self.l1 + t * 16) as *const __m256i;
                for k in 0..w {
                    r[k] = _mm256_sub_epi16(r[k], _mm256_loadu_si256(p.add(k)));
                }
            }
            for k in 0..w {
                dst.v[t + k] = r[k];
            }
            t += w;
        }
    }

    /// The network's logit for an accumulator, stack `stack`.
    pub fn eval(&self, isa: Isa, acc: &Acc, stack: usize, sc: &mut Scratch) -> f32 {
        let s = &self.stacks[stack];
        let y = match isa {
            Isa::Scalar => self.eval_scalar(acc, s),
            Isa::Avx2 => unsafe { self.eval_simd::<false>(acc, s, sc) },
            Isa::Vnni => unsafe { self.eval_vnni(acc, s, sc) },
        };
        y as f32 / OUT_SCALE
    }

    fn transform_scalar(&self, acc: &Acc) -> Vec<u8> {
        let a = acc.as_i16();
        let h = self.l1 / 2;
        (0..h)
            .map(|j| {
                let x = i32::from(a[j]).clamp(0, 255);
                let y = i32::from(a[j + h]).clamp(0, 255);
                ((x * y) >> 9) as u8
            })
            .collect()
    }

    fn eval_scalar(&self, acc: &Acc, s: &Stack) -> i32 {
        let t = self.transform_scalar(acc);
        let mut y0 = s.fc0_b;
        for (i, ch) in t.chunks_exact(4).enumerate() {
            for (o, y) in y0.iter_mut().enumerate() {
                let w = &s.fc0_w[(i * FC0_OUT + o) * 4..][..4];
                *y += (0..4)
                    .map(|k| i32::from(ch[k]) * i32::from(w[k]))
                    .sum::<i32>();
            }
        }
        let h = hidden(&y0);
        let y1 = fc1_scalar(s, &h);
        fc2(s, &y1) + y0[FC0_OUT - 1]
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn transform_avx2(&self, acc: &Acc, out: &mut [__m256i]) {
        // Stockfish: clamp both halves to [0, 255], multiply, >> 9, pack to
        // uint8 (packus interleaves 128-bit lanes: a permute restores order).
        let half = self.l1 / 2 / 16; // ymm words per half
        let zero = _mm256_setzero_si256();
        let max = _mm256_set1_epi16(255);
        let mut j = 0;
        while j < half {
            let a0 = _mm256_min_epi16(_mm256_max_epi16(acc.v[j], zero), max);
            let b0 = _mm256_min_epi16(_mm256_max_epi16(acc.v[j + half], zero), max);
            let a1 = _mm256_min_epi16(_mm256_max_epi16(acc.v[j + 1], zero), max);
            let b1 = _mm256_min_epi16(_mm256_max_epi16(acc.v[j + 1 + half], zero), max);
            let p0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, b0), 9);
            let p1 = _mm256_srli_epi16(_mm256_mullo_epi16(a1, b1), 9);
            out[j / 2] = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0b11_01_10_00);
            j += 2;
        }
    }

    /// fc0 by Stockfish's sparse kernel: only the nonzero 4-byte input
    /// chunks, each broadcast against its 16 outputs' weights (2 ymm).
    #[target_feature(enable = "avx2")]
    unsafe fn eval_simd<const VNNI: bool>(&self, acc: &Acc, s: &Stack, sc: &mut Scratch) -> i32 {
        self.transform_avx2(acc, &mut sc.t);
        let t = std::slice::from_raw_parts(sc.t.as_ptr() as *const i32, self.l1 / 2 / 4);
        let mut o0 = _mm256_loadu_si256(s.fc0_b.as_ptr() as *const __m256i);
        let mut o1 = _mm256_loadu_si256(s.fc0_b.as_ptr().add(8) as *const __m256i);
        let w = s.fc0_w.as_ptr() as *const __m256i;
        let ones = _mm256_set1_epi16(1);
        for (i, &chunk) in t.iter().enumerate() {
            if chunk == 0 {
                continue;
            }
            let x = _mm256_set1_epi32(chunk);
            let w0 = _mm256_loadu_si256(w.add(2 * i));
            let w1 = _mm256_loadu_si256(w.add(2 * i + 1));
            o0 = _mm256_add_epi32(o0, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), ones));
            o1 = _mm256_add_epi32(o1, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), ones));
        }
        let mut y0 = [0i32; FC0_OUT];
        _mm256_storeu_si256(y0.as_mut_ptr() as *mut __m256i, o0);
        _mm256_storeu_si256(y0.as_mut_ptr().add(8) as *mut __m256i, o1);
        sc.h = hidden(&y0);
        sc.y1 = fc1_simd(s, &sc.h);
        fc2(s, &sc.y1) + y0[FC0_OUT - 1]
    }

    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn eval_vnni(&self, acc: &Acc, s: &Stack, sc: &mut Scratch) -> i32 {
        self.transform_avx2(acc, &mut sc.t);
        let t = std::slice::from_raw_parts(sc.t.as_ptr() as *const i32, self.l1 / 2 / 4);
        let mut o0 = _mm256_loadu_si256(s.fc0_b.as_ptr() as *const __m256i);
        let mut o1 = _mm256_loadu_si256(s.fc0_b.as_ptr().add(8) as *const __m256i);
        let w = s.fc0_w.as_ptr() as *const __m256i;
        for (i, &chunk) in t.iter().enumerate() {
            if chunk == 0 {
                continue;
            }
            let x = _mm256_set1_epi32(chunk);
            o0 = _mm256_dpbusd_avx_epi32(o0, x, _mm256_loadu_si256(w.add(2 * i)));
            o1 = _mm256_dpbusd_avx_epi32(o1, x, _mm256_loadu_si256(w.add(2 * i + 1)));
        }
        let mut y0 = [0i32; FC0_OUT];
        _mm256_storeu_si256(y0.as_mut_ptr() as *mut __m256i, o0);
        _mm256_storeu_si256(y0.as_mut_ptr().add(8) as *mut __m256i, o1);
        sc.h = hidden(&y0);
        sc.y1 = fc1_simd(s, &sc.h);
        fc2(s, &sc.y1) + y0[FC0_OUT - 1]
    }
}

/// Squared and plain clipped ReLU of fc0's first 15 outputs (int32 with 64 *
/// 127 = 1.0) -> 30 uint8 (127 = 1.0), 2 zero pad.
fn hidden(y0: &[i32; FC0_OUT]) -> [u8; FC1_IN] {
    let mut h = [0u8; FC1_IN];
    for k in 0..FC0_OUT - 1 {
        let c = (y0[k] >> 6).clamp(0, 127);
        h[k] = ((c * c) >> 7) as u8;
        h[FC0_OUT - 1 + k] = c as u8;
    }
    h
}

fn fc1_scalar(s: &Stack, h: &[u8; FC1_IN]) -> [u8; FC1_OUT] {
    let mut y = s.fc1_b;
    for (i, ch) in h.chunks_exact(4).enumerate() {
        for (o, yo) in y.iter_mut().enumerate() {
            let w = &s.fc1_w[(i * FC1_OUT + o) * 4..][..4];
            *yo += (0..4)
                .map(|k| i32::from(ch[k]) * i32::from(w[k]))
                .sum::<i32>();
        }
    }
    let mut out = [0u8; FC1_OUT];
    for (o, v) in out.iter_mut().zip(y) {
        *o = (v >> 6).clamp(0, 127) as u8;
    }
    out
}

#[target_feature(enable = "avx2")]
unsafe fn fc1_simd(s: &Stack, h: &[u8; FC1_IN]) -> [u8; FC1_OUT] {
    let hi = std::slice::from_raw_parts(h.as_ptr() as *const i32, FC1_IN / 4);
    let w = s.fc1_w.as_ptr() as *const __m256i;
    let ones = _mm256_set1_epi16(1);
    let mut o = [_mm256_setzero_si256(); 4];
    for (k, ok) in o.iter_mut().enumerate() {
        *ok = _mm256_loadu_si256(s.fc1_b.as_ptr().add(8 * k) as *const __m256i);
    }
    for (i, &chunk) in hi.iter().enumerate() {
        if chunk == 0 {
            continue;
        }
        let x = _mm256_set1_epi32(chunk);
        for (k, ok) in o.iter_mut().enumerate() {
            let wk = _mm256_loadu_si256(w.add(4 * i + k));
            *ok = _mm256_add_epi32(*ok, _mm256_madd_epi16(_mm256_maddubs_epi16(x, wk), ones));
        }
    }
    let mut y = [0i32; FC1_OUT];
    for (k, ok) in o.iter().enumerate() {
        _mm256_storeu_si256(y.as_mut_ptr().add(8 * k) as *mut __m256i, *ok);
    }
    let mut out = [0u8; FC1_OUT];
    for (o, v) in out.iter_mut().zip(y) {
        *o = (v >> 6).clamp(0, 127) as u8;
    }
    out
}

fn fc2(s: &Stack, y1: &[u8; FC1_OUT]) -> i32 {
    s.fc2_b
        + y1.iter()
            .zip(&s.fc2_w)
            .map(|(&a, &b)| i32::from(a) * i32::from(b))
            .sum::<i32>()
}

/// Evaluations per second for one thread: per parent, `kids` children each
/// = parent accumulator + `add` new rows - `sub` rows, then the layers.
pub fn bench(
    l1: usize,
    n_feat: usize,
    kids: usize,
    add: usize,
    sub: usize,
    secs: f64,
    isa: Isa,
) -> (f64, f64) {
    use rand::{Rng, SeedableRng};
    let net = Net8::random(l1, n_feat, 7);
    let mut r = rand_chacha::ChaCha8Rng::seed_from_u64(3);
    let feats: Vec<u16> = (0..40).map(|_| r.gen_range(0..n_feat as u16)).collect();
    let mut parent = Acc::zeros(l1);
    net.refresh(&feats, &mut parent);
    let mut child = Acc::zeros(l1);
    let mut sc = net.scratch();
    let t0 = std::time::Instant::now();
    let (mut n, mut sink) = (0u64, 0f32);
    let adds: Vec<Vec<u16>> = (0..64)
        .map(|_| (0..add).map(|_| r.gen_range(0..n_feat as u16)).collect())
        .collect();
    let subs: Vec<Vec<u16>> = (0..64)
        .map(|_| (0..sub).map(|_| r.gen_range(0..n_feat as u16)).collect())
        .collect();
    while t0.elapsed().as_secs_f64() < secs {
        for k in 0..kids * 64 {
            net.update(isa, &parent, &adds[k % 64], &subs[k % 64], &mut child);
            sink += net.eval(isa, &child, k % STACKS, &mut sc);
            n += 1;
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    (n as f64 / dt, sink as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(feature = "board10", ignore = "7x7 positions or fixtures")]
    fn step_delta_matches_scratch() {
        use crate::steps::{RawStep, StepState};
        let mut rng = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let (mut checked, mut fell_back) = (0usize, 0usize);
        let (mut add, mut sub) = (Vec::new(), Vec::new());
        for game in 0..40u64 {
            let mut s = StepState::begin(
                &crate::game::MinionsState::with_bid((game % 3) as i16),
                game,
            );
            for _ in 0..400 {
                if s.is_terminal() {
                    break;
                }
                let opts = s.options();
                if opts.is_empty() {
                    break;
                }
                let pf = feats_of(&s);
                for &o in &opts {
                    for realize in [false, true] {
                        let mut c = s.clone();
                        let _ = c.raw_step(o, realize);
                        if step_delta(&s, &pf, &c, &mut add, &mut sub) {
                            let mut m = pf.clone();
                            for x in &sub {
                                let i = m.iter().position(|y| y == x).expect("removed row present");
                                m.remove(i);
                            }
                            m.extend_from_slice(&add);
                            m.sort_unstable();
                            assert_eq!(
                                m,
                                feats_of(&c),
                                "delta != scratch (game {game}, option {o}, realize {realize})"
                            );
                            checked += 1;
                        } else {
                            fell_back += 1;
                        }
                    }
                }
                let o = opts[(next() % opts.len() as u64) as usize];
                match s.raw_step(o, true) {
                    RawStep::Leaf => s = s.clone().raw_finish(),
                    RawStep::Illegal => break,
                    _ => {}
                }
            }
        }
        eprintln!("step_delta: {checked} children exact, {fell_back} fell back");
        assert!(checked > 1000 && fell_back * 10 < checked);
    }

    /// Timing: feats_of + diff vs step_delta on the same children (random play, mid-game states only).
    #[test]
    #[ignore]
    fn step_delta_bench() {
        use crate::steps::{RawStep, StepState};
        let mut rng = 0x2545f4914f6cdd1du64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut pairs: Vec<(StepState, Vec<u16>, StepState)> = Vec::new();
        for game in 0..200u64 {
            let mut s = StepState::begin(
                &crate::game::MinionsState::with_bid((game % 3) as i16),
                game,
            );
            for step in 0..600 {
                if s.is_terminal() {
                    break;
                }
                let opts = s.options();
                if opts.is_empty() {
                    break;
                }
                if step > 60 && pairs.len() < 200_000 {
                    let pf = feats_of(&s);
                    for &o in &opts {
                        let mut c = s.clone();
                        let _ = c.raw_step(o, false);
                        pairs.push((s.clone(), pf.clone(), c));
                    }
                }
                let o = opts[(next() % opts.len() as u64) as usize];
                match s.raw_step(o, true) {
                    RawStep::Leaf => s = s.clone().raw_finish(),
                    RawStep::Illegal => break,
                    _ => {}
                }
            }
        }
        let units: f64 =
            pairs.iter().map(|(_, pf, _)| pf.len() as f64).sum::<f64>() / pairs.len() as f64;
        let (mut add, mut sub) = (Vec::new(), Vec::new());
        let mut sink = 0usize;
        let t0 = std::time::Instant::now();
        for (_, pf, c) in &pairs {
            let cf = feats_of(c);
            diff(pf, &cf, &mut add, &mut sub);
            sink += add.len() + sub.len();
        }
        let t1 = std::time::Instant::now();
        let mut fb = 0;
        for (p, pf, c) in &pairs {
            if !step_delta(p, pf, c, &mut add, &mut sub) {
                fb += 1;
                let cf = feats_of(c);
                diff(pf, &cf, &mut add, &mut sub);
            }
            sink += add.len() + sub.len();
        }
        let t2 = std::time::Instant::now();
        let n = pairs.len() as f64;
        eprintln!(
            "{} children (mean {units:.1} parent features): scratch {:.0} ns, delta {:.0} ns per child; {fb} fallbacks ({sink})",
            pairs.len(),
            (t1 - t0).as_nanos() as f64 / n,
            (t2 - t1).as_nanos() as f64 / n
        );
    }

    #[test]
    fn simd_matches_scalar() {
        let net = Net8::random(512, 1300, 11);
        let mut sc = net.scratch();
        let mut acc = Acc::zeros(512);
        let mut child = Acc::zeros(512);
        for s in 0..50u16 {
            let feats: Vec<u16> = (0..40).map(|k| (s * 37 + k * 31) % 1300).collect();
            net.refresh(&feats, &mut acc);
            let add = [(s * 7) % 1300, (s * 13 + 5) % 1300];
            let sub = [feats[3]];
            let mut c2 = Acc::zeros(512);
            net.update(Isa::Scalar, &acc, &add, &sub, &mut c2);
            let want = net.eval(Isa::Scalar, &c2, s as usize % STACKS, &mut sc);
            for isa in [Isa::Avx2, Isa::Vnni] {
                if isa == Isa::Vnni && detect() != Isa::Vnni {
                    continue;
                }
                net.update(isa, &acc, &add, &sub, &mut child);
                assert_eq!(child.as_i16(), c2.as_i16());
                let got = net.eval(isa, &child, s as usize % STACKS, &mut sc);
                assert_eq!(got, want, "{isa:?} position {s}");
            }
        }
    }
}

/// Feature count of the legacy 7x7 tier-2 NNUE: 1225 (25x49) lattice-view plane-cell
/// features, then one-hot scalar buckets (n8train.py `scalar_features`).
/// Step-2 plane-25 water indices (`>= BASE`) are dropped in [`feats_of`] so they
/// never alias into the scalar bucket range.
pub const BASE: usize = 1225;
pub const N_FEAT: usize = BASE + 176;

/// A step state's features, sorted (the lattice view's active plane-cell
/// features, then money 2 x 32, reinforcements 10 x 8 and turns left 32
/// buckets; numpy's round-half-even).
pub fn feats_of(s: &crate::steps::StepState) -> Vec<u16> {
    let mut act = Vec::with_capacity(crate::steps::MAX_ACTIVE + 13);
    let mut sc = [0f32; crate::steps::N_SCALARS];
    crate::lview::node_features(s, &mut act, &mut sc);
    act.truncate(crate::steps::MAX_ACTIVE);
    act.retain(|&f| (f as usize) < BASE);
    act.extend_from_slice(&scalar_feats(&sc));
    act.sort_unstable();
    act
}

/// The 13 scalar bucket features (ascending: each block's base is above the previous block's range).
pub fn scalar_feats(sc: &[f32; crate::steps::N_SCALARS]) -> [u16; 13] {
    let b = |x: f32, hi: f32| x.round_ties_even().clamp(0.0, hi) as usize;
    let mut out = [0u16; 13];
    out[0] = (BASE + b(sc[0] * 10.0, 31.0)) as u16;
    out[1] = (BASE + 32 + b(sc[1] * 10.0, 31.0)) as u16;
    for k in 0..10 {
        out[2 + k] = (BASE + 64 + 8 * k + b(sc[2 + k], 7.0)) as u16;
    }
    out[12] = (BASE + 144 + b(sc[12] * 30.0, 31.0)) as u16;
    out
}

/// Incremental features (2026-11-01): the accumulator rows to add and remove from `parent` (whose sorted features
/// are `pf`) to `child` = `parent` plus decisions, as [`diff`]`(pf, feats_of(child))` gives them (as multisets):
/// the new decisions' plane features plus the changed scalar buckets. False (nothing usable) when the delta does
/// not apply or truncation at `MAX_ACTIVE` could differ; the caller falls back to [`feats_of`].
pub fn step_delta(
    parent: &crate::steps::StepState,
    pf: &[u16],
    child: &crate::steps::StepState,
    add: &mut Vec<u16>,
    sub: &mut Vec<u16>,
) -> bool {
    let np = pf.partition_point(|&f| (f as usize) < BASE);
    if np >= crate::steps::MAX_ACTIVE || pf.len() != np + 13 {
        return false;
    }
    let mut sc = [0f32; crate::steps::N_SCALARS];
    if !crate::lview::step_delta_parts(parent, child, add, &mut sc)
        || np + add.len() > crate::steps::MAX_ACTIVE
    {
        return false;
    }
    let cs = scalar_feats(&sc);
    sub.clear();
    for k in 0..13 {
        if cs[k] != pf[np + k] {
            add.push(cs[k]);
            sub.push(pf[np + k]);
        }
    }
    true
}

/// `a` and `b` sorted: rows to add (in b only) and to remove (in a only).
pub fn diff(a: &[u16], b: &[u16], add: &mut Vec<u16>, sub: &mut Vec<u16>) {
    add.clear();
    sub.clear();
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        if j == b.len() || (i < a.len() && a[i] < b[j]) {
            sub.push(a[i]);
            i += 1;
        } else if i == a.len() || b[j] < a[i] {
            add.push(b[j]);
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
}

impl Net8 {
    /// n8train.py's export: magic N8NN, u32 l1, n_feat, stacks; ft_w i16,
    /// ft_b i16, then per stack fc0_w i8 (blocked), fc0_b i32 [16], fc1_w i8
    /// (blocked), fc1_b i32 [32], fc2_w i8 [32], fc2_b i32.
    pub fn load(path: &std::path::Path) -> anyhow::Result<Net8> {
        let b = std::fs::read(path)?;
        anyhow::ensure!(
            b.len() >= 16 && &b[..4] == b"N8NN",
            "{}: not an N8NN file",
            path.display()
        );
        let u = |i: usize| u32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let (l1, n_feat, stacks) = (u(0), u(1), u(2));
        anyhow::ensure!(
            // STACKS value stacks, then optionally as many energy stacks (prior logits)
            l1 % 64 == 0 && (stacks == STACKS || stacks == 2 * STACKS),
            "{}: l1 {l1} stacks {stacks}",
            path.display()
        );
        let mut at = 16usize;
        let mut bytes = |n: usize| -> anyhow::Result<&[u8]> {
            anyhow::ensure!(at + n <= b.len(), "truncated");
            let s = &b[at..at + n];
            at += n;
            Ok(s)
        };
        let i16s = |s: &[u8]| -> Vec<i16> {
            s.chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect()
        };
        let i32s = |s: &[u8]| -> Vec<i32> {
            s.chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let ft_w = i16s(bytes(2 * n_feat * l1)?);
        let ft_b = i16s(bytes(2 * l1)?);
        let mut st = Vec::new();
        for _ in 0..stacks {
            let fc0_w: Vec<i8> = bytes(l1 / 2 * FC0_OUT)?.iter().map(|&x| x as i8).collect();
            let fc0_b: [i32; FC0_OUT] = i32s(bytes(4 * FC0_OUT)?).try_into().unwrap();
            let fc1_w: Vec<i8> = bytes(FC1_IN * FC1_OUT)?.iter().map(|&x| x as i8).collect();
            let fc1_b: [i32; FC1_OUT] = i32s(bytes(4 * FC1_OUT)?).try_into().unwrap();
            let fc2_w: [i8; FC1_OUT] = bytes(FC1_OUT)?
                .iter()
                .map(|&x| x as i8)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let fc2_b = i32s(bytes(4)?)[0];
            st.push(Stack {
                fc0_w,
                fc0_b,
                fc1_w,
                fc1_b,
                fc2_w,
                fc2_b,
            });
        }
        anyhow::ensure!(
            at == b.len(),
            "{}: {} trailing bytes",
            path.display(),
            b.len() - at
        );
        Ok(Net8 {
            l1,
            n_feat,
            ft_w,
            ft_b,
            stacks: st,
        })
    }
}

/// The trunk head (n8train.py --trunk, 2026-10-31): the root's trunk image
/// (c_in x cells, channel-major) through a 1x1 conv (c_mid, ReLU) and a
/// linear layer to l1, added to the accumulator at 255 = 1.0. It runs once
/// per tier-1 node (float); only the commits are updated incrementally.
pub struct TrunkHead {
    pub c_in: usize,
    pub cells: usize,
    pub c_mid: usize,
    pub l1: usize,
    h1_w: Vec<f32>,
    h1_b: Vec<f32>,
    h2_w: Vec<f32>,
    h2_b: Vec<f32>,
}

impl TrunkHead {
    pub fn load(path: &std::path::Path) -> anyhow::Result<TrunkHead> {
        let b = std::fs::read(path)?;
        anyhow::ensure!(
            b.len() >= 20 && &b[..4] == b"N8TH",
            "{}: not an N8TH file",
            path.display()
        );
        let u = |k: usize| u32::from_le_bytes(b[4 + 4 * k..8 + 4 * k].try_into().unwrap()) as usize;
        let (c_in, cells, c_mid, l1) = (u(0), u(1), u(2), u(3));
        let mut o = 20;
        let mut take = |n: usize| -> anyhow::Result<Vec<f32>> {
            anyhow::ensure!(b.len() >= o + 4 * n, "{}: truncated", path.display());
            let v = b[o..o + 4 * n]
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            o += 4 * n;
            Ok(v)
        };
        let h1_w = take(c_mid * c_in)?;
        let h1_b = take(c_mid)?;
        let h2_w = take(l1 * c_mid * cells)?;
        let h2_b = take(l1)?;
        Ok(TrunkHead {
            c_in,
            cells,
            c_mid,
            l1,
            h1_w,
            h1_b,
            h2_w,
            h2_b,
        })
    }

    /// The accumulator bias of a trunk image.
    pub fn bias(&self, trunk: &[half::f16]) -> Vec<i16> {
        let t: Vec<f32> = trunk.iter().map(|x| x.to_f32()).collect();
        self.bias_f32(&t)
    }

    pub fn bias_f32(&self, t: &[f32]) -> Vec<i16> {
        assert_eq!(t.len(), self.c_in * self.cells);
        let mut mid = vec![0f32; self.c_mid * self.cells];
        for m in 0..self.c_mid {
            let w = &self.h1_w[m * self.c_in..(m + 1) * self.c_in];
            let out = &mut mid[m * self.cells..(m + 1) * self.cells];
            out.fill(self.h1_b[m]);
            for (c, &wc) in w.iter().enumerate() {
                for (o, &x) in out.iter_mut().zip(&t[c * self.cells..(c + 1) * self.cells]) {
                    *o += wc * x;
                }
            }
            for o in out.iter_mut() {
                *o = o.max(0.0);
            }
        }
        let n = mid.len();
        (0..self.l1)
            .map(|j| {
                let w = &self.h2_w[j * n..(j + 1) * n];
                let s: f32 = w.iter().zip(&mid).map(|(a, b)| a * b).sum::<f32>() + self.h2_b[j];
                (s * 255.0).round().clamp(-32767.0, 32767.0) as i16
            })
            .collect()
    }
}

/// Per-node slot head (2026-11-01, user-approved design; slottrain.py --ft-from): reads a node's nnue8 accumulator
/// (the walk's running one) once -> h (hid) through a per-stage MLP, then each option's prior logit and value mean
/// (logit) from a slot embedding E[stage, cell, option] . h + b[stage, option]. One forward per node instead of one
/// per option.
pub struct SlotHead {
    pub l1: usize,
    pub hid: usize,
    pub cells: usize,
    pub slots: usize,
    fc0_w: [Vec<f32>; 3],
    fc0_b: [Vec<f32>; 3],
    fc1_w: [Vec<f32>; 3],
    fc1_b: [Vec<f32>; 3],
    emb: Vec<f32>,
    bias: Vec<f32>,
    /// fc0 in int8 (round(w * scale)), laid out [input chunk of 4][output][4] for VNNI dot products on the u8
    /// transform (t_u8 = (x * y) >> 9, i.e. t * 65025 / 512).
    fc0_q: [Vec<i8>; 3],
    fc0_scale: [f32; 3],
    /// SLOT2 (slottrain --delta): per input feature a 3 x hid vector; an option adds the sum over the features its
    /// child gains minus those it loses (nnue8::step_delta) to its slot embedding.
    pd: Option<Vec<f32>>,
}

impl SlotHead {
    pub fn load(path: &std::path::Path) -> anyhow::Result<SlotHead> {
        let b = std::fs::read(path)?;
        anyhow::ensure!(
            b.len() >= 24 && (&b[..5] == b"SLOT1" || &b[..5] == b"SLOT2"),
            "{}: not a SLOT1/SLOT2 file",
            path.display()
        );
        let delta = &b[..5] == b"SLOT2";
        let u =
            |k: usize| u32::from_le_bytes(b[8 + 4 * k..12 + 4 * k].try_into().unwrap()) as usize;
        let (l1, hid, cells, slots) = (u(0), u(1), u(2), u(3));
        let mut o = 24;
        let mut take = |n: usize| -> anyhow::Result<Vec<f32>> {
            anyhow::ensure!(b.len() >= o + 4 * n, "{}: truncated", path.display());
            let v = b[o..o + 4 * n]
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            o += 4 * n;
            Ok(v)
        };
        let (mut fc0_w, mut fc0_b, mut fc1_w, mut fc1_b) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..3 {
            // stored [o][j]; kept transposed ([j][o]) for the column update in `outputs`
            let w = take(hid * l1 / 2)?;
            let h2 = l1 / 2;
            let mut wt = vec![0f32; hid * h2];
            for o in 0..hid {
                for j in 0..h2 {
                    wt[j * hid + o] = w[o * h2 + j];
                }
            }
            fc0_w.push(wt);
            fc0_b.push(take(hid)?);
            fc1_w.push(take(hid * hid)?);
            fc1_b.push(take(hid)?);
        }
        let emb = take(3 * cells * slots * 3 * hid)?;
        let bias = take(3 * slots * 3)?;
        let pd = if delta {
            Some(take(N_FEAT * 3 * hid)?)
        } else {
            None
        };
        anyhow::ensure!(
            o == b.len(),
            "{}: {} trailing bytes",
            path.display(),
            b.len() - o
        );
        let arr = |v: Vec<Vec<f32>>| -> [Vec<f32>; 3] { v.try_into().unwrap() };
        anyhow::ensure!(
            hid % 8 == 0 && hid <= 64 && l1 <= 2048,
            "{}: hid {hid} / l1 {l1} unsupported",
            path.display()
        );
        let h2 = l1 / 2;
        let mut fc0_q: Vec<Vec<i8>> = Vec::new();
        let mut fc0_scale = [0f32; 3];
        for (st, wt) in fc0_w.iter().enumerate() {
            // wt is [j][o]
            let m = wt.iter().fold(0f32, |a, &x| a.max(x.abs())).max(1e-6);
            let sc = 127.0 / m;
            fc0_scale[st] = sc;
            let mut q = vec![0i8; h2 * hid];
            for j in 0..h2 {
                for o in 0..hid {
                    q[((j / 4) * hid + o) * 4 + j % 4] =
                        (wt[j * hid + o] * sc).round().clamp(-127.0, 127.0) as i8;
                }
            }
            fc0_q.push(q);
        }
        Ok(SlotHead {
            l1,
            hid,
            cells,
            slots,
            fc0_w: arr(fc0_w),
            fc0_b: arr(fc0_b),
            fc1_w: arr(fc1_w),
            fc1_b: arr(fc1_b),
            emb,
            bias,
            fc0_q: fc0_q.try_into().unwrap(),
            fc0_scale,
            pd,
        })
    }

    /// The prior logits and value means (logits) of `opts` at a node with accumulator `acc`, whose variable is
    /// `cell` (>= cells - 1: the last row) in `stage` (0 fates, 1 moves, 2 spawns).
    pub fn outputs(
        &self,
        acc: &Acc,
        stage: usize,
        cell: usize,
        opts: &[u8],
        prior: &mut Vec<f32>,
        mean: &mut Vec<f32>,
    ) {
        self.outputs_sd(acc, stage, cell, opts, prior, mean, None, None)
    }

    /// Whether options need their feature deltas ([`Self::outputs_sd`]'s `deltas`).
    pub fn has_delta(&self) -> bool {
        self.pd.is_some()
    }

    /// [`Self::outputs`], also each option's value sd (logit scale, exp of the log-sd head) into `sd`.
    #[allow(clippy::too_many_arguments)]
    pub fn outputs_sd(
        &self,
        acc: &Acc,
        stage: usize,
        cell: usize,
        opts: &[u8],
        prior: &mut Vec<f32>,
        mean: &mut Vec<f32>,
        mut sd: Option<&mut Vec<f32>>,
        deltas: Option<&[(Vec<u16>, Vec<u16>)]>,
    ) {
        let a = acc.as_i16();
        let h2 = self.l1 / 2;
        // the float network's clamp(a, 0, 1) * clamp(b, 0, 1), from the int16 accumulator (255 = 1.0)
        // the float product (non-VNNI fallback only; computed lazily below: under VNNI it was 512 wasted lanes/node)
        let float_t = || {
            let mut t = [0f32; 1024];
            for j in 0..h2 {
                let x = i32::from(a[j]).clamp(0, 255);
                let y = i32::from(a[j + h2]).clamp(0, 255);
                t[j] = (x * y) as f32 * (1.0 / 65025.0);
            }
            t
        };
        let (k, st) = (self.hid, stage.min(2));
        let mut h0 = self.fc0_b[st].clone();
        if vnni() {
            let mut tq = [0u8; 1024];
            for j in 0..h2 {
                let x = i32::from(a[j]).clamp(0, 255);
                let y = i32::from(a[j + h2]).clamp(0, 255);
                tq[j] = ((x * y) >> 9) as u8;
            }
            let mut y = [0i32; 64];
            unsafe { fc0_vnni(&self.fc0_q[st], &tq[..h2], k, &mut y[..k]) };
            let f = 512.0 / 65025.0 / self.fc0_scale[st];
            for o in 0..k {
                h0[o] += y[o] as f32 * f;
            }
        } else if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let t = float_t();
            unsafe { fc0_columns_avx2(&self.fc0_w[st], &t[..h2], &mut h0) };
        } else {
            let t = float_t();
            fc0_columns(&self.fc0_w[st], &t[..h2], &mut h0);
        }
        for y in h0.iter_mut() {
            *y = y.clamp(0.0, 1.0);
        }
        let mut h1 = self.fc1_b[st].clone();
        for (o, y) in h1.iter_mut().enumerate() {
            let w = &self.fc1_w[st][o * k..(o + 1) * k];
            *y += w.iter().zip(&h0).map(|(p, q)| p * q).sum::<f32>();
            *y = y.clamp(0.0, 1.0);
        }
        let cell = cell.min(self.cells - 1);
        prior.clear();
        mean.clear();
        if let Some(v) = sd.as_deref_mut() {
            v.clear();
        }
        let mut ed = [0f32; 192];
        for (oi, &op) in opts.iter().enumerate() {
            let s = (op as usize).min(self.slots - 1);
            let mut e = &self.emb[((st * self.cells + cell) * self.slots + s) * 3 * k..][..3 * k];
            if let (Some(pd), Some(ds)) = (self.pd.as_ref(), deltas) {
                let ed = &mut ed[..3 * k];
                ed.copy_from_slice(e);
                let (add, sub) = &ds[oi];
                for &f in add {
                    if (f as usize) < N_FEAT {
                        for (x, w) in ed
                            .iter_mut()
                            .zip(&pd[f as usize * 3 * k..(f as usize + 1) * 3 * k])
                        {
                            *x += w;
                        }
                    }
                }
                for &f in sub {
                    if (f as usize) < N_FEAT {
                        for (x, w) in ed
                            .iter_mut()
                            .zip(&pd[f as usize * 3 * k..(f as usize + 1) * 3 * k])
                        {
                            *x -= w;
                        }
                    }
                }
                e = &ed[..3 * k];
            }
            let bb = &self.bias[(st * self.slots + s) * 3..][..3];
            prior.push(e[..k].iter().zip(&h1).map(|(p, q)| p * q).sum::<f32>() + bb[0]);
            mean.push(e[k..2 * k].iter().zip(&h1).map(|(p, q)| p * q).sum::<f32>() + bb[1]);
            if let Some(v) = sd.as_deref_mut() {
                let ls = e[2 * k..3 * k]
                    .iter()
                    .zip(&h1)
                    .map(|(p, q)| p * q)
                    .sum::<f32>()
                    + bb[2];
                v.push(ls.clamp(-5.0, 3.0).exp());
            }
        }
    }

    /// The (stage, cell) [`Self::outputs`] wants for a step state's current variable (the RW_EXP_DUMP convention).
    pub fn var_of(s: &StepState) -> (usize, usize) {
        debug_assert!(!s.is_lazy_turn(), "var_of called on lazy StepState");
        let (st, c) = match s.stage {
            Stage::Fates => (0, s.enemies.get(s.idx)),
            Stage::Moves => (1, s.friends.get(s.idx)),
            _ => (2, s.spawn_cells.get(s.idx)),
        };
        (st, c.map_or(255, |&c| c as usize))
    }
}

fn vnni() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var_os("SLOT_FLOAT").is_none()
            && is_x86_feature_detected!("avxvnni")
            && is_x86_feature_detected!("avx2")
    })
}

/// y = Wq^T t (int8 weights laid out [chunk][o][4], u8 inputs), skipping all-zero 4-input chunks.
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn fc0_vnni(wq: &[i8], t: &[u8], k: usize, y: &mut [i32]) {
    let nb = k / 8;
    let mut acc = [_mm256_setzero_si256(); 8];
    let w = wq.as_ptr() as *const __m256i;
    let t4 = std::slice::from_raw_parts(t.as_ptr() as *const i32, t.len() / 4);
    for (i, &chunk) in t4.iter().enumerate() {
        if chunk == 0 {
            continue;
        }
        let x = _mm256_set1_epi32(chunk);
        for b in 0..nb {
            acc[b] = _mm256_dpbusd_avx_epi32(acc[b], x, _mm256_loadu_si256(w.add(i * nb + b)));
        }
    }
    for b in 0..nb {
        _mm256_storeu_si256(y.as_mut_ptr().add(8 * b) as *mut __m256i, acc[b]);
    }
}

/// y += W^T t with W stored [j][o] (o fastest): one column per nonzero input (the clamped products are often 0).
#[inline(always)]
fn fc0_columns(wt: &[f32], t: &[f32], y: &mut [f32]) {
    let k = y.len();
    for (j, &x) in t.iter().enumerate() {
        if x == 0.0 {
            continue;
        }
        for (yy, &w) in y.iter_mut().zip(&wt[j * k..(j + 1) * k]) {
            *yy += x * w;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn fc0_columns_avx2(wt: &[f32], t: &[f32], y: &mut [f32]) {
    fc0_columns(wt, t, y)
}

#[cfg(test)]
mod slot_tests {
    use super::*;

    /// SLOT_DIR (slottrain.py --ft-from output: slot.bin, slot_parity.jsonl) and SLOT_NET (the n8.bin whose
    /// transformer it was trained on): Rust outputs vs PyTorch's on the parity cases.
    #[test]
    #[ignore]
    fn slot_parity() {
        let (Ok(dir), Ok(netp)) = (std::env::var("SLOT_DIR"), std::env::var("SLOT_NET")) else {
            eprintln!("set SLOT_DIR and SLOT_NET");
            return;
        };
        let dir = std::path::Path::new(&dir);
        let net = Net8::load(std::path::Path::new(&netp)).unwrap();
        let sh = SlotHead::load(&dir.join("slot.bin")).unwrap();
        let (mut worst_p, mut worst_m, mut n) = (0f32, 0f32, 0);
        for l in std::fs::read_to_string(dir.join("slot_parity.jsonl"))
            .unwrap()
            .lines()
        {
            let c: serde_json::Value = serde_json::from_str(l).unwrap();
            let mut feats: Vec<u16> = c["feats"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u16)
                .collect();
            feats.sort_unstable();
            let mut acc = Acc::zeros(net.l1);
            net.refresh(&feats, &mut acc);
            let slots: Vec<u8> = c["slots"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u8)
                .collect();
            let (mut p, mut m) = (Vec::new(), Vec::new());
            let deltas: Vec<(Vec<u16>, Vec<u16>)> = c["child_feats"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|row| {
                            let mut cf: Vec<u16> = row
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|v| v.as_u64().unwrap() as u16)
                                .collect();
                            cf.sort_unstable();
                            let (mut ad, mut sb) = (Vec::new(), Vec::new());
                            diff(&feats, &cf, &mut ad, &mut sb);
                            (ad, sb)
                        })
                        .collect()
                })
                .unwrap_or_default();
            sh.outputs_sd(
                &acc,
                c["stage"].as_u64().unwrap() as usize,
                c["cell"].as_u64().unwrap() as usize,
                &slots,
                &mut p,
                &mut m,
                None,
                (!deltas.is_empty()).then_some(&deltas[..]),
            );
            for (k, (&pp, &mm)) in p.iter().zip(&m).enumerate() {
                worst_p = worst_p.max((pp - c["prior"][k].as_f64().unwrap() as f32).abs());
                worst_m = worst_m.max((mm - c["mean"][k].as_f64().unwrap() as f32).abs());
                n += 1;
            }
        }
        eprintln!("slot parity over {n} options: max |prior diff| {worst_p:.4}, max |mean diff| {worst_m:.4}");
        assert!(n > 0 && worst_p < 0.1 && worst_m < 0.1);
    }
}
