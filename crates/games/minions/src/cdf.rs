//! The learner's --cdf head (python/minions_lattice_learner.py `CdfHead`) on
//! the CPU, from a tier-1 value's trunk image: the distribution of a turn
//! start's tier-1 target, for its mover. Exported by
//! python/minions_cdf_export.py as `cdf.bin` in the net directory. About
//! 100k multiply-adds a node, so the search runs it where it needs one.

use anyhow::Result;
use half::f16;
use std::path::Path;

pub const BINS: usize = 64;

pub struct CdfHead {
    c: usize,
    cells: usize,
    hidden: usize,
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
}

impl std::fmt::Debug for CdfHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CdfHead(c {}, hidden {})", self.c, self.hidden)
    }
}

/// A distribution of a value in [0, 1]: `surv[k]` = P(X > (k + 0.5) / 64),
/// non-increasing.
#[derive(Clone, Debug)]
pub struct Dist {
    pub surv: [f32; BINS],
}

impl Dist {
    pub fn mean(&self) -> f64 {
        self.surv.iter().map(|&p| f64::from(p)).sum::<f64>() / BINS as f64
    }

    /// The u-quantile (u in (0, 1)), interpolated between thresholds.
    pub fn quantile(&self, u: f64) -> f64 {
        // P(X <= t_k) = 1 - surv[k], increasing in k.
        let mut lo = (0.0, 0.0); // (cdf, x)
        for k in 0..BINS {
            let c = 1.0 - f64::from(self.surv[k]);
            let x = (k as f64 + 0.5) / BINS as f64;
            if c >= u {
                let (c0, x0) = lo;
                return if c > c0 {
                    x0 + (x - x0) * (u - c0) / (c - c0)
                } else {
                    x
                };
            }
            lo = (c, x);
        }
        let (c0, x0) = lo;
        x0 + (1.0 - x0) * ((u - c0) / (1.0 - c0).max(1e-9)).clamp(0.0, 1.0)
    }
}

impl CdfHead {
    pub fn load(path: &Path) -> Result<Self> {
        let b = std::fs::read(path)?;
        anyhow::ensure!(
            b.len() > 24 && &b[..8] == b"CDFHEAD1",
            "{}: not a cdf.bin",
            path.display()
        );
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
        let (c, cells, hidden, bins) = (u(8), u(12), u(16), u(20));
        anyhow::ensure!(bins == BINS, "cdf.bin has {bins} bins");
        let mut o = 24;
        let mut take = |n: usize| -> Vec<f32> {
            let v = b[o..o + 4 * n]
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect();
            o += 4 * n;
            v
        };
        let h = CdfHead {
            c,
            cells,
            hidden,
            conv_w: take(8 * c),
            conv_b: take(8),
            fc1_w: take(hidden * 8 * cells),
            fc1_b: take(hidden),
            fc2_w: take(BINS * hidden),
            fc2_b: take(BINS),
        };
        anyhow::ensure!(o == b.len(), "cdf.bin size");
        Ok(h)
    }

    /// The distribution for a trunk image (`[C, cells]`, f16), or None if
    /// its size does not match.
    pub fn dist(&self, trunk: &[f16]) -> Option<Dist> {
        if trunk.len() != self.c * self.cells {
            return None;
        }
        let mut y = vec![0f32; 8 * self.cells];
        for o in 0..8 {
            let w = &self.conv_w[o * self.c..(o + 1) * self.c];
            for cell in 0..self.cells {
                let mut s = self.conv_b[o];
                for (ch, &wv) in w.iter().enumerate() {
                    s += wv * trunk[ch * self.cells + cell].to_f32();
                }
                y[o * self.cells + cell] = s.max(0.0);
            }
        }
        let mut h = vec![0f32; self.hidden];
        for j in 0..self.hidden {
            let w = &self.fc1_w[j * y.len()..(j + 1) * y.len()];
            h[j] = (self.fc1_b[j] + w.iter().zip(&y).map(|(a, b)| a * b).sum::<f32>()).max(0.0);
        }
        let mut surv = [0f32; BINS];
        let mut prev = 1f32;
        for k in 0..BINS {
            let w = &self.fc2_w[k * self.hidden..(k + 1) * self.hidden];
            let z = self.fc2_b[k] + w.iter().zip(&h).map(|(a, b)| a * b).sum::<f32>();
            let p = 1.0 / (1.0 + (-z).exp());
            prev = prev.min(p);
            surv[k] = prev;
        }
        Some(Dist { surv })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_invert_the_survival() {
        // Uniform on [0, 1]: surv[k] = 1 - t_k.
        let mut surv = [0f32; BINS];
        for (k, s) in surv.iter_mut().enumerate() {
            *s = 1.0 - (k as f32 + 0.5) / BINS as f32;
        }
        let d = Dist { surv };
        assert!((d.mean() - 0.5).abs() < 0.01);
        for u in [0.1, 0.25, 0.5, 0.9] {
            assert!((d.quantile(u) - u).abs() < 0.02, "u {u}: {}", d.quantile(u));
        }
    }
}
