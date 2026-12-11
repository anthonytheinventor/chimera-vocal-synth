//! FIR decimator: Kaiser-windowed sinc low-pass, integer factor M.
//! `push()` one input sample at a time; when it returns true, `value` holds the next output sample.

use crate::math::{PI, js_max, sin, sqrt};

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..30 {
        let q = x / (2.0 * k as f64);
        term *= q * q;
        sum += term;
        if term < 1e-12 * sum {
            break;
        }
    }
    sum
}

/// Kaiser-windowed sinc low-pass; `cutoff` as a fraction of the input sample rate (0..0.5).
pub fn design_lowpass(taps: usize, cutoff: f64, beta: f64) -> Vec<f64> {
    let mut h = vec![0.0; taps];
    let mid = (taps as f64 - 1.0) / 2.0;
    let i0b = bessel_i0(beta);
    let mut sum = 0.0;
    for (i, hi) in h.iter_mut().enumerate() {
        let x = i as f64 - mid;
        let sinc = if x == 0.0 { 2.0 * cutoff } else { sin(2.0 * PI * cutoff * x) / (PI * x) };
        let r = (2.0 * i as f64) / (taps as f64 - 1.0) - 1.0;
        let w = bessel_i0(beta * sqrt(js_max(0.0, 1.0 - r * r))) / i0b;
        *hi = sinc * w;
        sum += *hi;
    }
    for hi in h.iter_mut() {
        *hi /= sum;
    }
    h
}

#[derive(Clone, Debug)]
pub struct Decimator {
    pub factor: usize,
    h: Vec<f64>,
    buf: Vec<f64>,
    pos: usize,
    count: usize,
    pub value: f64,
    /// os2-research: single precision (the taps reversed, the history doubled), NEON on arm32
    h32: Vec<f32>,
    buf32: Vec<f32>,
}

impl Decimator {
    pub fn new(factor: usize) -> Self {
        Self::with_taps(factor, 24)
    }

    pub fn with_taps(factor: usize, taps_per_phase: usize) -> Self {
        let taps = if factor == 1 { 1 } else { factor * taps_per_phase + 1 };
        let h = if factor == 1 { vec![1.0] } else { design_lowpass(taps, 0.46 / factor as f64, 8.5) };
        Decimator { factor, h, buf: vec![0.0; taps * 2], pos: 0, count: 0, value: 0.0, h32: Vec::new(), buf32: Vec::new() }
    }

    /// os2-research: run in single precision (true) or in f64 as before (false). The history
    /// restarts at zero either way.
    pub fn set_f32(&mut self, on: bool) {
        let n = self.h.len();
        if on {
            // reversed taps padded to a multiple of 4 (zeros past the end)
            let np = n.div_ceil(4) * 4;
            self.h32 = (0..np).map(|i| if i < n { self.h[n - 1 - i] as f32 } else { 0.0 }).collect();
            self.buf32 = vec![0.0; 2 * n + 4];
        } else {
            self.h32.clear();
            self.buf32.clear();
        }
        self.buf.fill(0.0);
        self.pos = 0;
        self.count = 0;
    }

    #[inline]
    fn push32(&mut self, x: f64) -> bool {
        let n = self.h.len();
        let xf = x as f32;
        self.buf32[self.pos] = xf;
        self.buf32[self.pos + n] = xf;
        self.pos = if self.pos + 1 == n { 0 } else { self.pos + 1 };
        self.count += 1;
        if self.count < self.factor {
            return false;
        }
        self.count = 0;
        let b = &self.buf32[self.pos..self.pos + self.h32.len()];
        self.value = dot32(&self.h32, b) as f64;
        true
    }

    /// Push one input sample; returns true when an output sample is ready in `value`.
    #[inline]
    pub fn push(&mut self, x: f64) -> bool {
        if !self.h32.is_empty() {
            return self.push32(x);
        }
        if self.factor == 1 {
            // the one tap, 1 (MPC port: the sum below without the history)
            self.value = 0.0 + x;
            return true;
        }
        let n = self.h.len();
        self.buf[self.pos] = x;
        self.buf[self.pos + n] = x;
        self.pos = if self.pos + 1 == n { 0 } else { self.pos + 1 };
        self.count += 1;
        if self.count < self.factor {
            return false;
        }
        self.count = 0;
        let start = self.pos; // oldest sample
        let b = &self.buf[start..start + n];
        let mut acc = 0.0;
        for i in 0..n {
            acc += self.h[n - 1 - i] * b[i];
        }
        self.value = acc;
        true
    }
}

/// Σ h[i]·b[i] over h's length, a multiple of 4 (b at least as long)
#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline]
fn dot32(h: &[f32], b: &[f32]) -> f32 {
    use core::arch::arm::*;
    assert!(b.len() >= h.len() && h.len() % 4 == 0);
    // SAFETY: i + 4 <= h.len() <= b.len()
    unsafe {
        let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0;
        while i + 8 <= h.len() {
            a0 = vmlaq_f32(a0, vld1q_f32(h.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
            a1 = vmlaq_f32(a1, vld1q_f32(h.as_ptr().add(i + 4)), vld1q_f32(b.as_ptr().add(i + 4)));
            i += 8;
        }
        if i < h.len() {
            a0 = vmlaq_f32(a0, vld1q_f32(h.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
        }
        let a = vaddq_f32(a0, a1);
        let s = vadd_f32(vget_low_f32(a), vget_high_f32(a));
        vget_lane_f32::<0>(s) + vget_lane_f32::<1>(s)
    }
}

#[cfg(not(all(target_arch = "arm", feature = "neon")))]
#[inline]
fn dot32(h: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 4];
    for (k, (x, y)) in h.iter().zip(b).enumerate() {
        acc[k & 3] += x * y;
    }
    (acc[0] + acc[2]) + (acc[1] + acc[3])
}
