//! Core math primitives: complex numbers, radix-2 FFT, window functions, and robust statistics.

use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub const fn zero() -> Self {
        Self { re: 0.0, im: 0.0 }
    }

    #[inline]
    pub fn from_polar(r: f64, theta: f64) -> Self {
        Self {
            re: r * theta.cos(),
            im: r * theta.sin(),
        }
    }

    #[inline]
    pub fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    #[inline]
    pub fn sub(self, other: Self) -> Self {
        Self {
            re: self.re - other.re,
            im: self.im - other.im,
        }
    }

    #[inline]
    pub fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }

    #[inline]
    pub fn div(self, other: Self) -> Self {
        let denom = other.re * other.re + other.im * other.im;
        if denom == 0.0 {
            return Self::zero();
        }
        Self {
            re: (self.re * other.re + self.im * other.im) / denom,
            im: (self.im * other.re - self.re * other.im) / denom,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }
}

/// In-place iterative radix-2 Cooley-Tukey FFT.
///
/// Panics if `buf.len()` is not a power of two.
pub fn fft_in_place(buf: &mut [Complex], inverse: bool) {
    let n = buf.len();
    assert!(n.is_power_of_two(), "FFT length must be a power of two");
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    // Butterfly stages
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * PI / (len as f64);
        let wlen = Complex::new(angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            let mut w = Complex::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half].mul(w);
                buf[start + k] = u.add(v);
                buf[start + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
}

/// Compute normalized linear autocorrelation `r[0..=max_lag]` via zero-padded FFT.
///
/// Returns `None` if signal energy is zero.
pub fn normalized_autocorrelation(signal: &[f64], max_lag: usize) -> Option<Vec<f64>> {
    let n = signal.len();
    if n == 0 {
        return None;
    }
    let min_fft = (n + max_lag + 1).next_power_of_two().max((2 * n).next_power_of_two());
    let mut buf = vec![Complex::zero(); min_fft];
    for (i, &v) in signal.iter().enumerate() {
        buf[i].re = v;
    }

    fft_in_place(&mut buf, false);
    for c in buf.iter_mut() {
        let p = c.norm_sq();
        c.re = p;
        c.im = 0.0;
    }
    fft_in_place(&mut buf, true);

    let r0 = buf[0].re;
    if r0 <= 1e-24 || !r0.is_finite() {
        return None;
    }

    let limit = max_lag.min(n - 1);
    let mut out = Vec::with_capacity(limit + 1);
    for lag in 0..=limit {
        out.push(buf[lag].re / r0);
    }
    Some(out)
}

/// Symmetric Hanning window matching Praat's frame windowing.
pub fn hanning_window(n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let nf = n as f64;
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * ((i as f64) + 0.5) / nf).cos())
        .collect()
}

/// Praat's exact Gaussian window for Burg formant analysis:
/// `w(x) = (exp(-48 x^2) - exp(-12)) / (1 - exp(-12))` for `x in (-0.5, 0.5)`.
pub fn praat_gaussian_window(n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let edge = (-12.0_f64).exp();
    let denom = 1.0 - edge;
    let nf = n as f64;
    (0..n)
        .map(|i| {
            let x = ((i as f64) + 0.5) / nf - 0.5;
            ((-48.0 * x * x).exp() - edge) / denom
        })
        .collect()
}

/// Linearly interpolated percentile matching `numpy.percentile` (`p` in `0.0..=100.0`).
pub fn percentile(values: &[f64], p: f64) -> Option<f64> {
    let mut clean: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if clean.is_empty() {
        return None;
    }
    clean.sort_by(|a, b| a.total_cmp(b));
    let clamped_p = p.clamp(0.0, 100.0);
    if clean.len() == 1 {
        return Some(clean[0]);
    }
    let pos = (clamped_p / 100.0) * ((clean.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    Some(clean[lo] + frac * (clean[hi] - clean[lo]))
}

pub fn median(values: &[f64]) -> Option<f64> {
    percentile(values, 50.0)
}

/// Weighted quantile (`q` in `0.0..=1.0`) over `(value, weight)` pairs.
pub fn weighted_quantile(pairs: &[(f64, f64)], q: f64) -> Option<f64> {
    let mut clean: Vec<(f64, f64)> = pairs
        .iter()
        .copied()
        .filter(|&(v, w)| v.is_finite() && w.is_finite() && w > 0.0)
        .collect();
    if clean.is_empty() {
        return None;
    }
    clean.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total_w: f64 = clean.iter().map(|&(_, w)| w).sum();
    if total_w <= 0.0 {
        return None;
    }
    if clean.len() == 1 {
        return Some(clean[0].0);
    }

    let target = q.clamp(0.0, 1.0) * total_w;
    let mut cum = 0.0;
    let mut prev_val = clean[0].0;
    let mut prev_mid = 0.0;

    for (idx, &(v, w)) in clean.iter().enumerate() {
        let mid = cum + 0.5 * w;
        if idx == 0 {
            if target <= mid {
                return Some(v);
            }
        } else if target <= mid {
            let span = (mid - prev_mid).max(1e-12);
            let frac = ((target - prev_mid) / span).clamp(0.0, 1.0);
            return Some(prev_val + frac * (v - prev_val));
        }
        cum += w;
        prev_val = v;
        prev_mid = mid;
    }

    Some(clean[clean.len() - 1].0)
}

/// Weighted arithmetic mean over `(value, weight)` pairs.
pub fn weighted_mean(pairs: &[(f64, f64)]) -> Option<f64> {
    let mut num = 0.0;
    let mut den = 0.0;
    for &(v, w) in pairs {
        if v.is_finite() && w.is_finite() && w > 0.0 {
            num += v * w;
            den += w;
        }
    }
    if den > 0.0 { Some(num / den) } else { None }
}

/// Weighted geometric mean (log-space / semitone mean) for strictly positive values like `f0`.
pub fn weighted_geo_mean(pairs: &[(f64, f64)]) -> Option<f64> {
    let mut num = 0.0;
    let mut den = 0.0;
    for &(v, w) in pairs {
        if v.is_finite() && v > 0.0 && w.is_finite() && w > 0.0 {
            num += v.ln() * w;
            den += w;
        }
    }
    if den > 0.0 {
        Some((num / den).exp())
    } else {
        None
    }
}
