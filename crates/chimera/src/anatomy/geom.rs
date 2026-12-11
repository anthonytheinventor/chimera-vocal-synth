//! 2D geometry helpers for articulatory models. Builders that produce point lists write into a
//! caller's `Vec` (cleared first) so per-control-step geometry allocates nothing once warm.

use crate::math::{acos, atan2, cos, hyp as hypot, sin};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

#[inline(always)]
pub const fn v(x: f64, y: f64) -> Vec2 {
    Vec2 { x, y }
}
#[inline(always)]
pub fn add(a: Vec2, b: Vec2) -> Vec2 {
    v(a.x + b.x, a.y + b.y)
}
#[inline(always)]
pub fn sub(a: Vec2, b: Vec2) -> Vec2 {
    v(a.x - b.x, a.y - b.y)
}
#[inline(always)]
pub fn scale(a: Vec2, s: f64) -> Vec2 {
    v(a.x * s, a.y * s)
}
#[inline(always)]
pub fn len(a: Vec2) -> f64 {
    hypot(a.x, a.y)
}
#[inline(always)]
pub fn dist(a: Vec2, b: Vec2) -> f64 {
    hypot(a.x - b.x, a.y - b.y)
}
#[inline(always)]
pub fn norm(a: Vec2) -> Vec2 {
    let l = hypot(a.x, a.y);
    let l = if l == 0.0 || l.is_nan() { 1.0 } else { l };
    v(a.x / l, a.y / l)
}
#[inline(always)]
pub fn lerp_v(a: Vec2, b: Vec2, t: f64) -> Vec2 {
    v(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}
#[inline(always)]
pub fn polar(c: Vec2, r: f64, ang: f64) -> Vec2 {
    v(c.x + r * cos(ang), c.y + r * sin(ang))
}
#[inline(always)]
pub fn rotate_about(p: Vec2, c: Vec2, ang: f64) -> Vec2 {
    let s = sin(ang);
    let co = cos(ang);
    let dx = p.x - c.x;
    let dy = p.y - c.y;
    v(c.x + dx * co - dy * s, c.y + dx * s + dy * co)
}

/// Polyline stored as flat arrays for fast intersection.
#[derive(Clone, Debug, Default)]
pub struct Polyline {
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
}

impl Polyline {
    pub fn with_capacity(n: usize) -> Self {
        Polyline { xs: Vec::with_capacity(n), ys: Vec::with_capacity(n) }
    }
    #[inline]
    pub fn push(&mut self, p: Vec2) -> &mut Self {
        self.xs.push(p.x);
        self.ys.push(p.y);
        self
    }
    pub fn append(&mut self, pts: &[Vec2], skip_first: bool) -> &mut Self {
        for p in &pts[usize::from(skip_first).min(pts.len())..] {
            self.push(*p);
        }
        self
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.xs.len()
    }
    pub fn is_empty(&self) -> bool {
        self.xs.is_empty()
    }
    #[inline]
    pub fn point(&self, i: usize) -> Vec2 {
        v(self.xs[i], self.ys[i])
    }
    pub fn to_points(&self, out: &mut Vec<Vec2>) {
        out.clear();
        out.extend(self.xs.iter().zip(&self.ys).map(|(&x, &y)| v(x, y)));
    }
    pub fn clear(&mut self) {
        self.xs.clear();
        self.ys.clear();
    }
}

/// Segments per bounding box in a polyline's box index (see [`BoxIndex`]).
pub const BOX_SEGS: usize = 8;
/// The indexes' single-precision tests hold for coordinates up to this (cm; a head is well inside):
/// past it, or for a NaN, a query looks at everything.
const INDEX_RANGE: f64 = 30.0;
/// The margin (cm) around what those tests prove: 30 cm in single precision is good to 2e-6, and no
/// value they compare is more than a few such roundings off.
const INDEX_MARGIN: f32 = 1e-4;

/// A box index of a polyline for the ray queries (MPC port): the bounding box of each run of
/// `BOX_SEGS` segments, as its centre and half sides in single precision, four boxes a group. A
/// query skips a box only when no segment in it can give a result (proved with a margin), so the
/// answers are the scan's, in the same order. Rebuild it whenever the polyline changes.
#[derive(Clone, Debug, Default)]
pub struct BoxIndex {
    groups: Vec<Box4>,
    wild: bool,
}

#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
struct Box4 {
    cx: [f32; 4],
    cy: [f32; 4],
    hx: [f32; 4],
    hy: [f32; 4],
}

impl BoxIndex {
    /// Room for a polyline of `points`.
    pub fn with_capacity(points: usize) -> BoxIndex {
        BoxIndex { groups: Vec::with_capacity(points.div_ceil(BOX_SEGS * 4) + 1), wild: false }
    }

    pub fn build(&mut self, pl: &Polyline) {
        self.groups.clear();
        self.wild = false;
        let nseg = pl.xs.len().saturating_sub(1);
        let mut i0 = 0;
        let mut at = 0;
        while i0 < nseg {
            let i1 = (i0 + BOX_SEGS).min(nseg);
            let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
            for (&x, &y) in pl.xs[i0..=i1].iter().zip(&pl.ys[i0..=i1]) {
                b[0] = if x < b[0] { x } else { b[0] };
                b[1] = if y < b[1] { y } else { b[1] };
                b[2] = if x > b[2] { x } else { b[2] };
                b[3] = if y > b[3] { y } else { b[3] };
                self.wild |= x.is_nan() || y.is_nan();
            }
            self.wild |= !(b[0] >= -INDEX_RANGE && b[1] >= -INDEX_RANGE && b[2] <= INDEX_RANGE && b[3] <= INDEX_RANGE);
            if at == 0 {
                // a place without a box is never looked at
                self.groups.push(Box4 { cx: [1e15; 4], cy: [1e15; 4], hx: [0.0; 4], hy: [0.0; 4] });
            }
            let g = self.groups.last_mut().unwrap();
            g.cx[at] = (0.5 * (b[0] + b[2])) as f32;
            g.cy[at] = (0.5 * (b[1] + b[3])) as f32;
            g.hx[at] = (0.5 * (b[2] - b[0])) as f32;
            g.hy[at] = (0.5 * (b[3] - b[1])) as f32;
            at = (at + 1) & 3;
            i0 = i1;
        }
    }

    /// Calls `f` with the first segment of each box the line through o along d may cross, in order.
    /// (A box every point of which lies clearly on one side of the line is left out: no segment in
    /// it can cross. The side test is linear, so its extremes over a box are the centre's value
    /// plus and minus the half sides'.)
    #[inline(always)]
    fn crossed(&self, ox: f64, oy: f64, dx: f64, dy: f64, mut f: impl FnMut(usize)) {
        let all = self.wild || !(ox.abs() <= INDEX_RANGE && oy.abs() <= INDEX_RANGE && dx.abs() <= 1.0 && dy.abs() <= 1.0);
        let (x, y, dx, dy) = (ox as f32, oy as f32, dx as f32, dy as f32);
        for (c, g) in self.groups.iter().enumerate() {
            let near = if all { [true; 4] } else { g.near(x, y, dx, dy) };
            for (q, n) in near.into_iter().enumerate() {
                if n {
                    f((4 * c + q) * BOX_SEGS);
                }
            }
        }
    }
}

impl Box4 {
    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    #[inline(always)]
    fn near(&self, x: f32, y: f32, dx: f32, dy: f32) -> [bool; 4] {
        core::array::from_fn(|q| {
            let c = dx * (self.cy[q] - y) - dy * (self.cx[q] - x);
            c.abs() <= dx.abs() * self.hy[q] + dy.abs() * self.hx[q] + INDEX_MARGIN
        })
    }

    #[cfg(all(target_arch = "arm", feature = "neon"))]
    #[inline(always)]
    fn near(&self, x: f32, y: f32, dx: f32, dy: f32) -> [bool; 4] {
        use core::arch::arm::*;
        // SAFETY: four values each
        unsafe {
            let cx = vsubq_f32(vld1q_f32(self.cx.as_ptr()), vdupq_n_f32(x));
            let cy = vsubq_f32(vld1q_f32(self.cy.as_ptr()), vdupq_n_f32(y));
            let (hx, hy) = (vld1q_f32(self.hx.as_ptr()), vld1q_f32(self.hy.as_ptr()));
            let c = vmlsq_f32(vmulq_f32(vdupq_n_f32(dx), cy), vdupq_n_f32(dy), cx);
            let h = vmlaq_f32(vmlaq_f32(vdupq_n_f32(INDEX_MARGIN), vdupq_n_f32(dx.abs()), hy), vdupq_n_f32(dy.abs()), hx);
            let m = vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(vcleq_f32(vabsq_f32(c), h))));
            [m as u16 != 0, (m >> 16) as u16 != 0, (m >> 32) as u16 != 0, (m >> 48) != 0]
        }
    }
}

/// A polyline's segments in single precision, four a group (MPC port), for the queries that want
/// the nearest segment: they leave out the segments that cannot be it (proved with a margin) and
/// compute the rest as the scan does, so the answers are the scan's. Rebuild it whenever the
/// polyline changes.
#[derive(Clone, Debug, Default)]
pub struct SegIndex {
    groups: Vec<Seg4>,
    /// false: too many segments, or coordinates out of range
    ok: bool,
}

/// Most segments a [`SegIndex`] holds.
const MAX_SEGS: usize = 256;

#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
struct Seg4 {
    ax: [f32; 4],
    ay: [f32; 4],
    ex: [f32; 4],
    ey: [f32; 4],
    /// 1 / length² (0 for a point)
    inv: [f32; 4],
}

/// What [`SegIndex::near`] found, a group of four lanes an entry.
struct Near {
    /// about each segment's squared distance from the point
    d2: [core::mem::MaybeUninit<[f32; 4]>; MAX_SEGS / 4],
    /// not 0: the segment may cross the ray from the point towards +x
    cross: [core::mem::MaybeUninit<[u32; 4]>; MAX_SEGS / 4],
}

impl SegIndex {
    /// Room for a polyline of `points`.
    pub fn with_capacity(points: usize) -> SegIndex {
        SegIndex { groups: Vec::with_capacity(points.div_ceil(4) + 1), ok: false }
    }

    pub fn build(&mut self, pl: &Polyline) {
        self.groups.clear();
        let n = pl.xs.len();
        self.ok = (2..=MAX_SEGS).contains(&n) && pl.xs.iter().chain(&pl.ys).all(|x| x.abs() <= INDEX_RANGE);
        if !self.ok {
            return;
        }
        for (x, y) in pl.xs.windows(5).step_by(4).zip(pl.ys.windows(5).step_by(4)) {
            self.push(x, y);
        }
        let done = self.groups.len() * 4;
        if done + 1 < n {
            self.push(&pl.xs[done..], &pl.ys[done..]);
        }
    }

    /// A group from its points (2 to 5).
    #[inline(always)]
    fn push(&mut self, x: &[f64], y: &[f64]) {
        // a lane without a segment is a point far away
        let mut g = Seg4 { ax: [1e15; 4], ay: [1e15; 4], ex: [0.0; 4], ey: [0.0; 4], inv: [0.0; 4] };
        for q in 0..(x.len() - 1).min(4) {
            let (ex, ey) = (x[q + 1] - x[q], y[q + 1] - y[q]);
            let l2 = ex * ex + ey * ey;
            g.ax[q] = x[q] as f32;
            g.ay[q] = y[q] as f32;
            g.ex[q] = ex as f32;
            g.ey[q] = ey as f32;
            g.inv[q] = if l2 > 1e-12 { 1.0 / l2 as f32 } else { 0.0 };
        }
        self.groups.push(g);
    }

    /// Calls `f` with each segment that can be the nearest to the point (its squared distance is
    /// within the rounding of the smallest), and with `cross` each one that can cross the ray from
    /// the point towards +x (the second argument: which of the two it is), in order. Returns false
    /// when it cannot tell (nothing was called), or when every segment is farther than `rmax`.
    ///
    /// The margin: the lengths and offsets are exact to 2e-6 cm, the foot of the perpendicular to
    /// 1e-5 along the segment, so a distance D is found within e = 3e-5 and two squared distances
    /// that are equal differ by at most 4·e·D; 0.001·D² + 1e-4 is more than five times that for
    /// every D.
    #[inline(always)]
    pub fn near(&self, px: f64, py: f64, cross: bool, rmax: f64, mut f: impl FnMut(usize, bool, bool)) -> Found {
        if !(self.ok && px.abs() <= INDEX_RANGE && py.abs() <= INDEX_RANGE) {
            return Found::Unknown;
        }
        let mut at = Near { d2: [const { core::mem::MaybeUninit::uninit() }; MAX_SEGS / 4], cross: [const { core::mem::MaybeUninit::uninit() }; MAX_SEGS / 4] };
        let least = self.measure(px as f32, py as f32, cross, &mut at);
        if least as f64 > rmax * rmax * 1.001 + 1e-4 {
            return Found::TooFar;
        }
        let lim = least * 1.001 + 1e-4;
        for c in 0..self.groups.len() {
            // SAFETY: `measure` wrote a d2 for every group, and a cross when asked
            let (d2, cr) = unsafe { (at.d2[c].assume_init_ref(), if cross { at.cross[c].assume_init_ref() } else { &[0; 4] }) };
            if !any_near(d2, cr, lim, cross) {
                continue;
            }
            for q in 0..4 {
                let (n, x) = (d2[q] <= lim, cr[q] != 0);
                if n || x {
                    f(4 * c + q, n, x);
                }
            }
        }
        Found::Near
    }

    #[cfg(not(all(target_arch = "arm", feature = "neon")))]
    #[inline(always)]
    fn measure(&self, px: f32, py: f32, cross: bool, at: &mut Near) -> f32 {
        let mut least = f32::INFINITY;
        for (c, g) in self.groups.iter().enumerate() {
            let mut d2 = [0.0f32; 4];
            let mut cr = [0u32; 4];
            for q in 0..4 {
                let (dx, dy, ex, ey) = (px - g.ax[q], py - g.ay[q], g.ex[q], g.ey[q]);
                let t = ((dx * ex + dy * ey) * g.inv[q]).clamp(0.0, 1.0);
                let (rx, ry) = (dx - ex * t, dy - ey * t);
                d2[q] = rx * rx + ry * ry;
                least = least.min(d2[q]);
                cr[q] = ((dy - 0.5 * ey).abs() <= 0.5 * ey.abs() + INDEX_MARGIN && dx - ex.max(0.0) <= INDEX_MARGIN) as u32;
            }
            at.d2[c].write(d2);
            if cross {
                at.cross[c].write(cr);
            }
        }
        least
    }

    /// See the scalar version.
    #[cfg(all(target_arch = "arm", feature = "neon"))]
    #[inline(always)]
    fn measure(&self, px: f32, py: f32, cross: bool, at: &mut Near) -> f32 {
        use core::arch::arm::*;
        // SAFETY: at most MAX_SEGS / 4 groups (build checks), each five runs of four values
        unsafe {
            let (px, py) = (vdupq_n_f32(px), vdupq_n_f32(py));
            let (zero, one, half, margin) = (vdupq_n_f32(0.0), vdupq_n_f32(1.0), vdupq_n_f32(0.5), vdupq_n_f32(INDEX_MARGIN));
            let mut least = vdupq_n_f32(f32::INFINITY);
            let mut g = self.groups.as_ptr() as *const f32;
            let mut ld = || {
                let v = vld1q_f32(g);
                g = g.add(4);
                v
            };
            let mut out = at.d2.as_mut_ptr() as *mut f32;
            let mut cr = at.cross.as_mut_ptr() as *mut u32;
            for _ in 0..self.groups.len() {
                let dx = vsubq_f32(px, ld());
                let dy = vsubq_f32(py, ld());
                let (ex, ey) = (ld(), ld());
                let t = vmulq_f32(vmlaq_f32(vmulq_f32(dx, ex), dy, ey), ld());
                let t = vminq_f32(vmaxq_f32(t, zero), one);
                let (rx, ry) = (vmlsq_f32(dx, ex, t), vmlsq_f32(dy, ey, t));
                let d2 = vmlaq_f32(vmulq_f32(rx, rx), ry, ry);
                least = vminq_f32(least, d2);
                vst1q_f32(out, d2);
                out = out.add(4);
                if cross {
                    let h = vmulq_f32(ey, half);
                    let y = vcleq_f32(vabdq_f32(dy, h), vaddq_f32(vabsq_f32(h), margin));
                    let x = vcleq_f32(vsubq_f32(dx, vmaxq_f32(ex, zero)), margin);
                    vst1q_u32(cr, vandq_u32(x, y));
                    cr = cr.add(4);
                }
            }
            let m = vmin_f32(vget_low_f32(least), vget_high_f32(least));
            vget_lane_f32::<0>(vpmin_f32(m, m))
        }
    }
}

/// What a nearest-segment query came to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Found {
    Near,
    /// every segment is farther than asked
    TooFar,
    /// the index does not hold for this polyline or point: scan it
    Unknown,
}

#[cfg(not(all(target_arch = "arm", feature = "neon")))]
#[inline(always)]
fn any_near(d2: &[f32; 4], cr: &[u32; 4], lim: f32, _cross: bool) -> bool {
    d2.iter().any(|d| *d <= lim) || cr.iter().any(|c| *c != 0)
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
#[inline(always)]
fn any_near(d2: &[f32; 4], cr: &[u32; 4], lim: f32, cross: bool) -> bool {
    use core::arch::arm::*;
    // SAFETY: four values each
    unsafe {
        let mut m = vcleq_f32(vld1q_f32(d2.as_ptr()), vdupq_n_f32(lim));
        if cross {
            m = vorrq_u32(m, vld1q_u32(cr.as_ptr()));
        }
        vget_lane_u64::<0>(vreinterpret_u64_u32(vorr_u32(vget_low_u32(m), vget_high_u32(m)))) != 0
    }
}

/// The crossings of the ray's line with the segments from `i0` of one box: calls `f` with each
/// one's t and segment. (As [`crossing_t`]; a point's side is worked out once for the two segments
/// it joins.)
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn box_crossings(ox: f64, oy: f64, dx: f64, dy: f64, pl: &Polyline, i0: usize, mut f: impl FnMut(f64, usize)) {
    let end = (i0 + BOX_SEGS + 1).min(pl.xs.len());
    if i0 >= end {
        return; // a place in the index without a box
    }
    let (xs, ys) = (&pl.xs[i0..end], &pl.ys[i0..end]);
    let side = |x: f64, y: f64| dx * (y - oy) - dy * (x - ox) >= 0.0;
    let mut sa = side(xs[0], ys[0]);
    for (q, (x, y)) in xs.windows(2).zip(ys.windows(2)).enumerate() {
        let sb = side(x[1], y[1]);
        if sa != sb {
            sa = sb;
            let t = cross_at(ox, oy, dx, dy, x[0], y[0], x[1], y[1]);
            f(t, i0 + q);
        }
    }
}

/// [`ray_polyline`] with the polyline's [`BoxIndex`]: the same crossings in the same order.
#[allow(clippy::too_many_arguments)]
pub fn ray_polyline_ix(ox: f64, oy: f64, dx: f64, dy: f64, pl: &Polyline, boxes: &BoxIndex, t_min: f64, t_max: f64, out: &mut [f64]) -> usize {
    let mut n = 0;
    boxes.crossed(ox, oy, dx, dy, |i0| {
        box_crossings(ox, oy, dx, dy, pl, i0, |t, _| {
            if t >= t_min && t <= t_max && n < out.len() {
                out[n] = t;
                n += 1;
            }
        })
    });
    n
}

/// [`ray_crossings`] with the polyline's [`BoxIndex`]: the same crossings in the same order.
#[allow(clippy::too_many_arguments)]
pub fn ray_crossings_ix(ox: f64, oy: f64, dx: f64, dy: f64, pl: &Polyline, boxes: &BoxIndex, t_min: f64, t_max: f64, out_t: &mut [f64], exit: &mut [bool]) -> usize {
    let mut n = 0;
    let (xs, ys) = (&pl.xs, &pl.ys);
    boxes.crossed(ox, oy, dx, dy, |i0| {
        box_crossings(ox, oy, dx, dy, pl, i0, |t, i| {
            if t >= t_min && t <= t_max && n < out_t.len() {
                out_t[n] = t;
                exit[n] = dx * (ys[i + 1] - ys[i]) - dy * (xs[i + 1] - xs[i]) < 0.0;
                n += 1;
            }
        })
    });
    n
}

/// All intersections of the ray o + t·d (t in [t_min, t_max]) with a polyline.
/// Writes parameters t into `out` and returns their count.
#[allow(clippy::too_many_arguments)]
pub fn ray_polyline(ox: f64, oy: f64, dx: f64, dy: f64, pl: &Polyline, t_min: f64, t_max: f64, out: &mut [f64]) -> usize {
    let mut n = 0;
    let (xs, ys) = (&pl.xs, &pl.ys);
    for i in 0..xs.len().saturating_sub(1) {
        let t = crossing_t(ox, oy, dx, dy, xs[i], ys[i], xs[i + 1], ys[i + 1]);
        if t >= t_min && t <= t_max && n < out.len() {
            out[n] = t;
            n += 1;
        }
    }
    n
}

/// Where segment A→B crosses the line through o along d (as t along d), or NaN. A segment
/// crosses only if its ends lie on different sides of the line, a point on the line counting as
/// the positive side: a polyline passing through a vertex then crosses once, and one that only
/// touches the line at a vertex crosses twice at the same t or not at all.
#[allow(clippy::too_many_arguments)]
#[inline]
fn crossing_t(ox: f64, oy: f64, dx: f64, dy: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let sa = dx * (ay - oy) - dy * (ax - ox) >= 0.0;
    let sb = dx * (by - oy) - dy * (bx - ox) >= 0.0;
    if sa == sb {
        return f64::NAN;
    }
    cross_at(ox, oy, dx, dy, ax, ay, bx, by)
}

/// [`crossing_t`] for a segment known to cross the line.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn cross_at(ox: f64, oy: f64, dx: f64, dy: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let ex = bx - ax;
    let ey = by - ay;
    let den = dx * ey - dy * ex;
    if den.abs() < 1e-15 {
        return f64::NAN;
    }
    ((ax - ox) * ey - (ay - oy) * ex) / den
}

/// Like `ray_polyline`, also telling for each crossing whether the ray leaves the tissue (the
/// polyline's right-hand side, along its direction) for the air: `exit[i]` is true then.
#[allow(clippy::too_many_arguments)]
pub fn ray_crossings(ox: f64, oy: f64, dx: f64, dy: f64, pl: &Polyline, t_min: f64, t_max: f64, out_t: &mut [f64], exit: &mut [bool]) -> usize {
    let mut n = 0;
    let (xs, ys) = (&pl.xs, &pl.ys);
    for i in 0..xs.len().saturating_sub(1) {
        let t = crossing_t(ox, oy, dx, dy, xs[i], ys[i], xs[i + 1], ys[i + 1]);
        if t >= t_min && t <= t_max && n < out_t.len() {
            out_t[n] = t;
            // leaving the tissue (on the polyline's right) for the air: the ray turns left across it
            exit[n] = dx * (ys[i + 1] - ys[i]) - dy * (xs[i + 1] - xs[i]) < 0.0;
            n += 1;
        }
    }
    n
}

/// Sample a cubic Bézier into `count` points (including both ends), appended to `out`.
pub fn bezier3(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, count: usize, out: &mut Vec<Vec2>) {
    out.clear();
    for i in 0..count {
        let t = i as f64 / (count as f64 - 1.0);
        let u = 1.0 - t;
        let a = u * u * u;
        let b = 3.0 * u * u * t;
        let c = 3.0 * u * t * t;
        let d = t * t * t;
        out.push(v(a * p0.x + b * p1.x + c * p2.x + d * p3.x, a * p0.y + b * p1.y + c * p2.y + d * p3.y));
    }
}

/// Sample a quadratic Bézier into `out` (cleared first).
pub fn bezier2(p0: Vec2, p1: Vec2, p2: Vec2, count: usize, out: &mut Vec<Vec2>) {
    out.clear();
    for i in 0..count {
        let t = i as f64 / (count as f64 - 1.0);
        let u = 1.0 - t;
        out.push(v(u * u * p0.x + 2.0 * u * t * p1.x + t * t * p2.x, u * u * p0.y + 2.0 * u * t * p1.y + t * t * p2.y));
    }
}

/// Arc from angle a0 to a1 (radians, either direction), `count` points, into `out` (cleared first).
pub fn arc(c: Vec2, r: f64, a0: f64, a1: f64, count: usize, out: &mut Vec<Vec2>) {
    out.clear();
    for i in 0..count {
        out.push(polar(c, r, a0 + ((a1 - a0) * i as f64) / (count as f64 - 1.0)));
    }
}

/// Catmull–Rom spline through points (uniform), `per` samples per segment.
pub fn catmull_rom(pts: &[Vec2], per: usize) -> Vec<Vec2> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity((pts.len() - 1) * per + 1);
    for i in 0..pts.len() - 1 {
        let p0 = pts[i.saturating_sub(1)];
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p3 = pts[(i + 2).min(pts.len() - 1)];
        for k in 0..per {
            let t = k as f64 / per as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            out.push(v(
                0.5 * (2.0 * p1.x + (-p0.x + p2.x) * t + (2.0 * p0.x - 5.0 * p1.x + 4.0 * p2.x - p3.x) * t2 + (-p0.x + 3.0 * p1.x - 3.0 * p2.x + p3.x) * t3),
                0.5 * (2.0 * p1.y + (-p0.y + p2.y) * t + (2.0 * p0.y - 5.0 * p1.y + 4.0 * p2.y - p3.y) * t2 + (-p0.y + 3.0 * p1.y - 3.0 * p2.y + p3.y) * t3),
            ));
        }
    }
    out.push(pts[pts.len() - 1]);
    out
}

/// Upper (or lower) tangent point from external point p to circle (c, r): its angle on the circle.
pub fn tangent_angle(c: Vec2, r: f64, p: Vec2, upper: bool) -> Option<f64> {
    let d = dist(c, p);
    if d <= r * 1.0001 {
        return None;
    }
    let base = atan2(p.y - c.y, p.x - c.x);
    let off = acos(r / d);
    Some(if upper { base + off } else { base - off })
}
