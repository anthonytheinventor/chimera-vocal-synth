//! The airway's step in single precision, four nodes at a time (MPC port).
//!
//! The 32-bit MPCs run plugins on a Cortex-A17, whose NEON unit does four single-precision
//! operations at once and no double-precision ones. This step keeps the airway's state (the
//! geometry's areas and volumes, pressures, the flows through each tube's own sections, walls,
//! the moving-wall source) in `f32` arrays indexed by node, and runs the bulk of the step, the
//! geometry update included, as straight vector loops:
//!
//! - every series branch inside a tube joins node k to node k + 1, so it is stored at node k as
//!   a "link": its coefficients and its flow read nodes k and k + 1 from two contiguous loads;
//! - the flow sum of node k is then u[k - 1] − u[k] from the links, plus whatever the few other
//!   branches (ports, the series joints between tubes) add in a scalar pass;
//! - walls and ordinary nodes are per node; the special nodes (sealed, junctions under the
//!   compliance floor, radiating ends) and the nearly closed nodes whose displaced volume goes to
//!   their neighbours get scalar passes with the step's own formulas.
//!
//! The kinetic loss of the links is always linearized about the last flow ([`APPROX_KINETIC`])
//! and the walls multiply by their reciprocal denominators ([`APPROX_WALLS`]). The ports and
//! joints follow `approx`. The volume redistribution of nearly closed nodes sees every node's new
//! area, where the f64 step saw the new areas of the nodes before it only.
//!
//! The f64 arrays stay the network's public state between control steps: the voice calls
//! [`AirwayNetwork::fast_export`] before its control-rate work (which sets ramps, reads flows,
//! flushes decayed state, tests for silence) and [`AirwayNetwork::fast_import`] after it. Within a
//! control step the ports' flows and the pressures at their ends are kept current in the f64
//! arrays every sample, since the voice reads them (the glottis, the lungs). `ext_flow` is not
//! supported, and `enable_junction_floor` is read when the fast step is turned on.
//!
//! With the `neon` feature on 32-bit ARM (nightly Rust) the loops use NEON intrinsics; elsewhere
//! the same arithmetic runs as scalar `f32` loops (the reference for the tests). The two differ
//! by rounding: NEON's divide and square root are estimates refined by two Newton steps, and NEON
//! flushes denormals to zero.

use super::*;

#[derive(Clone, Debug, Default)]
pub(super) struct Fast {
    /// node slots, a multiple of 4 covering every node; the arrays hold np + 4 (lub np + 5)
    np: usize,
    /// per node slot: the branch of the link k → k + 1, or usize::MAX
    link_branch: Vec<usize>,
    /// per branch: its link's node slot, or -1 when it runs in the scalar pass
    link_of: Vec<i32>,
    /// ports and series joints between tubes, in branch order
    scalar_br: Vec<usize>,
    /// series joints between tubes (their geometry in the scalar pass)
    joints: Vec<usize>,
    fixed: Vec<usize>,
    junctions: Vec<usize>,
    /// (junction node, branch) for every series branch ending at a junction
    junction_series: Vec<(usize, usize)>,
    /// port ends: their pressures go back to the f64 array every sample
    watch: Vec<usize>,
    /// nodes for the scalar node pass, rebuilt per geometry update
    special: Vec<usize>,
    /// per radiator, per geometry update: T/2L and 1/2R
    rad_h: Vec<f64>,
    rad_g: Vec<f64>,
    // geometry state and ramps (from the f64 arrays at each import)
    ar: Vec<f32>,
    am: Vec<f32>,
    dxa: Vec<f32>,
    vol: Vec<f32>,
    ast: Vec<f32>,
    amst: Vec<f32>,
    dxst: Vec<f32>,
    // per geometry update
    ia: Vec<f32>,
    iam: Vec<f32>,
    hl: Vec<f32>,
    hr: Vec<f32>,
    raw: Vec<f32>,
    gc: Vec<f32>,
    gtc: Vec<f32>,
    /// per link slot: its effective area (Reynolds numbers) and last inertance (energy-safe)
    lae: Vec<f32>,
    llp: Vec<f32>,
    /// per junction node: Σ 1/L of its open series branches
    glsum: Vec<f64>,
    /// the scalar pass's branches (ports and joints), in branch order
    sb: Vec<Sb>,
    // state (lub[k + 1] is the link k → k + 1, lub[0] stays 0)
    p: Vec<f32>,
    lub: Vec<f32>,
    lmom: Vec<f32>,
    lpsrc: Vec<f32>,
    /// the links the noise wrote into `lpsrc` this sample (at most one a source): only those are
    /// zeroed for the next, not the whole array (MPC port; the same values as clearing it all)
    lp_dirty: Vec<u32>,
    /// more writes than `lp_dirty` holds: clear the whole array next time
    lp_all: bool,
    wv: Vec<f32>,
    wy: Vec<f32>,
    vs1: Vec<f32>,
    vs2: Vec<f32>,
    fs: Vec<f32>,
    // link coefficients (closed and empty slots: open 0, bq 1, the rest 0)
    lopen: Vec<f32>,
    lbl: Vec<f32>,
    lbq: Vec<f32>,
    lkf: Vec<f32>,
    lkb: Vec<f32>,
    // node coefficients
    tcs: Vec<f32>,
    ws: Vec<f32>,
    spill: Vec<f32>,
    // constants per node (0 where they do not apply): link slot, ordinary node, wall
    islink: Vec<f32>,
    plain: Vec<f32>,
    wmask: Vec<f32>,
    perim: Vec<f32>,
    viscf: Vec<f32>,
    wn: Vec<f32>,
    wk: Vec<f32>,
    winv: Vec<f32>,
    wrad: Vec<f32>,
    /// os2-research: per node slot, set by the geometry's vector pass: u32::MAX where the node is
    /// not simple (a candidate for the scalar node pass), and where it may spill its moving-wall
    /// source (raw != 0 and amin < squeeze area); the scalar passes skip groups of four with none
    nspec: Vec<u32>,
    nsqz: Vec<u32>,
    /// os2-research: the nodes whose pressures the voice reads every sample (None = every port end)
    watch_only: Option<Vec<usize>>,
    /// os2-research: the lean step (one fused vector pass, one Newton step in the links' divide,
    /// the radiating ends' divide per geometry update); changes the output bits
    lean: bool,
    /// the scalar branches' flow sums (lean: the fused pass adds them and clears them)
    sfs: Vec<f32>,
    /// per radiator (lean): c/T - h/2 - g and 1/(c/T + h/2 + g), per geometry update
    rad_a: Vec<f64>,
    rad_bi: Vec<f64>,
    /// os2-research (lean): the links' bq and L, the nodes' T/C and the moving-wall source glide
    /// from one geometry update to the next instead of holding (no line at fs / geo_every)
    interp: bool,
    d_bq: Vec<f32>,
    d_bl: Vec<f32>,
    d_tc: Vec<f32>,
    d_sp: Vec<f32>,
    d_kf: Vec<f32>,
    d_kb: Vec<f32>,
    d_ws: Vec<f32>,
    /// per radiator: the glides of rad_a, rad_bi, rad_h, rad_g
    d_rad: Vec<[f64; 4]>,
    /// glide sub-step (samples): the glides advance every `gsub` samples, the full geometry every
    /// `geo_every`; the held values step at fs / gsub (above the output band at 2x with 4)
    gsub: usize,
    /// which glides run (bits: 1 bq+L, 2 kinetic, 4 T/C, 8 spill, 16 wall surface, 32 radiators,
    /// 64 joints, 128 energy-safe rescale at each sub-step)
    gmask: u32,
}

/// A branch of the scalar pass (a port or a series joint between tubes) with its constants,
/// its coefficients and its state in one place: the per-sample pass reads this instead of a
/// dozen bounds-checked arrays (MPC port). u, mom and l_prev go back to the f64 arrays at each
/// export, u every sample (the voice reads the ports' flows).
#[derive(Clone, Debug, Default)]
struct Sb {
    j: usize,
    a: usize,
    b: usize,
    port: bool,
    /// an end is a junction (a port adds its 1/L there every sample)
    junction: bool,
    half: bool,
    slit: f64,
    len: f64,
    extra_r: f64,
    kin: f64,
    kex: f64,
    /// coefficients: per geometry update for a joint, per area change for a port
    open: bool,
    ap: f64,
    l: f64,
    r: f64,
    kf: f64,
    kb: f64,
    u: f64,
    mom: f64,
    lprev: f64,
    /// os2-research (lean, glides): a joint's l, r, kf, kb per sample
    d: [f64; 4],
    /// os2-research: l/T + r and 1/l with the coefficients (exact: the same expressions, once)
    bq: f64,
    il: f64,
}

/// Constants of one geometry update.
#[derive(Clone, Copy)]
struct GeoK {
    gf: f32,
    inv_tg: f32,
    min_a: f32,
    sq_min: f32,
    cl: f32,
    sq: f32,
    hrho: f32,
    hvisc: f32,
    inv_t: f32,
    t: f32,
    inv_rc2: f32,
    symmetric: bool,
    energy_safe: bool,
}

impl AirwayNetwork {
    /// Run the step in single precision, vectorized on NEON (MPC port; see the `fast` module).
    /// Call after `finalize`. Turning it off copies the state back.
    pub fn set_fast(&mut self, on: bool) {
        if !on {
            self.fast_export();
            self.fast = None;
            // the f64 geometry recomputes everything the fast step kept to itself
            self.geo_phase = 0;
            return;
        }
        assert!(self.finalized, "set_fast before finalize");
        if self.fast.is_some() {
            return;
        }
        let n = self.n_nodes;
        let nb = self.n_branches;
        let np = n.div_ceil(4) * 4;
        let len = np + 4;
        let mut f = Fast { np, ..Default::default() };
        f.link_branch = vec![usize::MAX; len];
        f.link_of = vec![-1; nb];
        for j in 0..nb {
            let (a, b) = (self.b_a[j], self.b_b[j]);
            if self.b_kind[j] == KIND_SERIES && b == a + 1 && self.node_tube[a] == self.node_tube[b] && f.link_branch[a] == usize::MAX {
                f.link_branch[a] = j;
                f.link_of[j] = a as i32;
            } else {
                f.scalar_br.push(j);
                if self.b_kind[j] == KIND_SERIES {
                    f.joints.push(j);
                }
            }
            if self.b_kind[j] == KIND_SERIES {
                for k in [a, b] {
                    if self.is_junction[k] {
                        f.junction_series.push((k, j));
                    }
                }
            }
        }
        for k in 0..n {
            if self.fixed[k] {
                f.fixed.push(k);
            }
            if self.is_junction[k] {
                f.junctions.push(k);
            }
        }
        for &j in &f.scalar_br {
            if self.b_kind[j] == KIND_PORT {
                for k in [self.b_a[j], self.b_b[j]] {
                    if !f.watch.contains(&k) {
                        f.watch.push(k);
                    }
                }
            }
        }
        let z = || vec![0.0f32; len];
        for v in [
            &mut f.ar, &mut f.am, &mut f.vol, &mut f.ast, &mut f.amst, &mut f.dxst, &mut f.ia, &mut f.iam, &mut f.hl, &mut f.hr, &mut f.raw, &mut f.gc, &mut f.gtc, &mut f.lae, &mut f.llp, &mut f.p, &mut f.lmom, &mut f.lpsrc, &mut f.wv, &mut f.wy, &mut f.vs1, &mut f.vs2, &mut f.fs, &mut f.lopen, &mut f.lbl, &mut f.lkf, &mut f.lkb, &mut f.tcs, &mut f.ws, &mut f.spill, &mut f.islink, &mut f.plain, &mut f.wmask, &mut f.perim, &mut f.viscf, &mut f.wn, &mut f.wk, &mut f.winv, &mut f.wrad,
        ] {
            *v = z();
        }
        // slots past the last node: a section length of 1 keeps their volume, and so their
        // compliance's reciprocal, finite
        f.lp_dirty = Vec::with_capacity(len);
        f.dxa = vec![1.0; len];
        f.lbq = vec![1.0; len];
        f.lub = vec![0.0; len + 1];
        f.nspec = vec![0; len];
        f.sfs = vec![0.0; len];
        f.d_bq = vec![0.0; len];
        f.d_bl = vec![0.0; len];
        f.d_tc = vec![0.0; len];
        f.d_sp = vec![0.0; len];
        f.d_kf = vec![0.0; len];
        f.d_kb = vec![0.0; len];
        f.d_ws = vec![0.0; len];
        f.nsqz = vec![0; len];
        f.glsum = vec![0.0; n];
        f.sb = f
            .scalar_br
            .iter()
            .map(|&j| {
                let (a, b) = (self.b_a[j], self.b_b[j]);
                Sb {
                    j,
                    a,
                    b,
                    port: self.b_kind[j] == KIND_PORT,
                    junction: self.is_junction[a] | self.is_junction[b],
                    half: self.port_half[j],
                    slit: self.port_slit[j],
                    len: self.port_len[j],
                    extra_r: self.port_extra_r[j],
                    kin: self.port_kin[j],
                    kex: self.port_kex[j],
                    ap: f64::NAN,
                    ..Default::default()
                }
            })
            .collect();
        f.special = Vec::with_capacity(n);
        let nr = self.rad_nodes.len();
        f.rad_h = vec![0.0; nr];
        f.rad_g = vec![0.0; nr];
        f.rad_a = vec![0.0; nr];
        f.rad_bi = vec![0.0; nr];
        f.d_rad = vec![[0.0; 4]; nr];
        for k in 0..n {
            f.islink[k] = if f.link_branch[k] != usize::MAX { 1.0 } else { 0.0 };
            let plain = !self.fixed[k] && self.rad_of[k] < 0 && !(self.is_junction[k] && self.enable_junction_floor);
            f.plain[k] = if plain { 1.0 } else { 0.0 };
            f.perim[k] = self.wall_perim[k] as f32;
            f.viscf[k] = self.visc_f[k] as f32;
            if self.has_wall[k] {
                f.wmask[k] = 1.0;
                f.wn[k] = self.wall_num[k] as f32;
                f.wk[k] = self.wall_k[k] as f32;
                f.winv[k] = self.wall_inv_den[k] as f32;
                f.wrad[k] = self.wall_rad[k] as f32;
            }
        }
        for j in 0..nb {
            if f.link_of[j] >= 0 {
                f.llp[f.link_of[j] as usize] = self.l_prev[j] as f32;
            }
        }
        self.fast = Some(Box::new(f));
        self.fast_import();
        self.geo_phase = 0;
    }

    /// os2-research: copy only these nodes' pressures to the f64 array every sample (the voice reads
    /// the glottis' two ends); the rest go back at each export as before. Exact for the voice.
    pub fn set_fast_watch(&mut self, nodes: &[usize]) {
        if let Some(f) = self.fast.as_mut() {
            f.watch_only = Some(nodes.to_vec());
        }
    }

    /// os2-research: the lean step (see `Fast::lean`); off by default.
    pub fn set_fast_lean(&mut self, on: bool) {
        if let Some(f) = self.fast.as_mut() {
            f.lean = on;
            f.sfs.fill(0.0);
            f.lpsrc.fill(0.0);
            f.lp_dirty.clear();
        }
        self.geo_phase = 0;
    }

    /// os2-research: with the lean step, the geometry's coefficients glide between updates.
    pub fn set_fast_interp(&mut self, on: bool) {
        self.set_fast_glides(on, 1, 0xff);
    }

    /// os2-research: glides every `sub` samples (`geo_every` a multiple of it), `mask` as
    /// `Fast::gmask`.
    pub fn set_fast_glides(&mut self, on: bool, sub: usize, mask: u32) {
        if let Some(f) = self.fast.as_mut() {
            f.interp = on;
            f.gsub = sub.max(1);
            f.gmask = mask;
            for v in [&mut f.d_bq, &mut f.d_bl, &mut f.d_tc, &mut f.d_sp, &mut f.d_kf, &mut f.d_kb, &mut f.d_ws] {
                v.fill(0.0);
            }
        }
        self.geo_phase = 0;
    }

    pub fn is_fast(&self) -> bool {
        self.fast.is_some()
    }

    /// Copy the single-precision state into the public f64 arrays (no-op unless fast).
    pub fn fast_export(&mut self) {
        let Some(f) = self.fast.take() else { return };
        for k in 0..self.n_nodes {
            if !self.fixed[k] {
                self.p[k] = f.p[k] as f64;
            }
            self.area[k] = f.ar[k] as f64;
            self.amin[k] = f.am[k] as f64;
            self.dx[k] = f.dxa[k] as f64;
            self.vol[k] = f.vol[k] as f64;
            self.wall_v[k] = f.wv[k] as f64;
            self.wall_y[k] = f.wy[k] as f64;
            self.wall_u[k] = (f.ws[k] * f.wv[k]) as f64;
            self.vol_src1[k] = f.vs1[k] as f64;
            self.vol_src2[k] = f.vs2[k] as f64;
        }
        for s in &f.sb {
            self.u[s.j] = s.u;
            self.mom[s.j] = s.mom;
            self.l_prev[s.j] = s.lprev;
        }
        for j in 0..self.n_branches {
            let a = f.link_of[j];
            if a >= 0 {
                let a = a as usize;
                self.u[j] = f.lub[a + 1] as f64;
                self.mom[j] = f.lmom[a] as f64;
                self.l_prev[j] = f.llp[a] as f64;
                self.branch_area[j] = f.lae[a] as f64;
            }
        }
        self.fast = Some(f);
    }

    /// Load the single-precision state from the public f64 arrays (no-op unless fast).
    pub fn fast_import(&mut self) {
        let Some(mut f) = self.fast.take() else { return };
        for k in 0..self.n_nodes {
            f.p[k] = self.p[k] as f32;
            f.ar[k] = self.area[k] as f32;
            f.am[k] = self.amin[k] as f32;
            f.dxa[k] = self.dx[k] as f32;
            f.vol[k] = self.vol[k] as f32;
            f.ast[k] = self.area_step[k] as f32;
            f.amst[k] = self.amin_step[k] as f32;
            f.dxst[k] = self.dx_step[k] as f32;
            f.wv[k] = self.wall_v[k] as f32;
            f.wy[k] = self.wall_y[k] as f32;
            f.vs1[k] = self.vol_src1[k] as f32;
            f.vs2[k] = self.vol_src2[k] as f32;
        }
        for s in f.sb.iter_mut() {
            s.u = self.u[s.j];
            s.mom = self.mom[s.j];
            s.lprev = self.l_prev[s.j];
        }
        for j in 0..self.n_branches {
            let a = f.link_of[j];
            if a >= 0 {
                let a = a as usize;
                f.lub[a + 1] = self.u[j] as f32;
                f.lmom[a] = self.mom[j] as f32;
                f.llp[a] = self.l_prev[j] as f32;
            }
        }
        self.fast = Some(f);
    }

    /// The geometry update: ramps, the half-section terms, the moving-wall source, the links'
    /// and joints' coefficients, the nodes' compliance and wall surface.
    fn fast_geometry(&mut self, f: &mut Fast) {
        let n = self.n_nodes;
        let gf = self.geo_every as f64;
        let k = GeoK {
            gf: gf as f32,
            inv_tg: (self.inv_t / gf) as f32,
            min_a: self.min_node_area as f32,
            sq_min: sqrt(self.min_node_area) as f32,
            cl: self.closed_area as f32,
            sq: self.squeeze_area as f32,
            hrho: (0.5 * RHO) as f32,
            hvisc: (0.5 * sqrt((RHO * MU * self.viscous_omega) / 2.0) * self.viscous_scale) as f32,
            inv_t: self.inv_t as f32,
            t: self.t as f32,
            inv_rc2: (1.0 / RHO_C2) as f32,
            symmetric: self.symmetric_kinetic,
            energy_safe: self.energy_safe && !(f.lean && f.interp),
        };
        let glide = f.lean && f.interp;
        if glide {
            // the values the last window ended on (the glides reached them)
            f.d_bq.copy_from_slice(&f.lbq);
            f.d_bl.copy_from_slice(&f.lbl);
            f.d_tc.copy_from_slice(&f.tcs);
            f.d_sp.copy_from_slice(&f.spill);
            f.d_kf.copy_from_slice(&f.lkf);
            f.d_kb.copy_from_slice(&f.lkb);
            f.d_ws.copy_from_slice(&f.ws);
        }
        f.geo_nodes(&k);
        f.geo_links(&k);
        // the moving-wall source of nearly closed nodes goes partly to their open neighbours
        if self.enable_volume_source {
            f.spill[..n].copy_from_slice(&f.raw[..n]);
            let sq = self.squeeze_area as f32;
            for i in 0..n {
                // os2-research: groups of four with no candidate are skipped (exact: the mask is
                // this test, made by the vector pass)
                if i & 3 == 0 && f.nsqz[i] | f.nsqz[i + 1] | f.nsqz[i + 2] | f.nsqz[i + 3] == 0 {
                    continue;
                }
                if f.nsqz[i] == 0 {
                    continue;
                }
                let raw = f.raw[i];
                let ae = f.am[i];
                if raw == 0.0 || ae >= sq {
                    continue;
                }
                let tt = ae / sq;
                let keep = tt * tt * (3.0 - 2.0 * tt);
                let sp = raw * (1.0 - keep);
                f.spill[i] -= sp;
                let (s0, s1) = (self.nbr_start[i], self.nbr_start[i + 1]);
                let open = |m: usize| f.ar[m].min(f.am[m]) >= sq || self.amin_target[m] as f32 >= sq;
                let n_open = (s0..s1).filter(|&e| open(self.nbr_list[e])).count();
                if n_open > 0 {
                    let share = sp / n_open as f32;
                    for e in s0..s1 {
                        let m = self.nbr_list[e];
                        if f.ar[m].min(f.am[m]) >= sq || self.amin_target[m] as f32 >= sq {
                            f.spill[m] += share;
                        }
                    }
                }
            }
        }
        let steps = (self.geo_every / f.gsub.max(1)).max(1) as f32;
        if glide {
            f.glide_setup(steps, self.energy_safe && f.gmask & 128 != 0);
        }
        // series joints between tubes: the f64 step's formulas on the new geometry; the ports'
        // cached coefficients depend on the geometry too
        let half_rho = 0.5 * RHO;
        let visc = sqrt((RHO * MU * self.viscous_omega) / 2.0) * self.viscous_scale;
        let closed = self.closed_area;
        let symmetric = self.symmetric_kinetic;
        for sb in f.sb.iter_mut() {
            if sb.port {
                sb.ap = f64::NAN;
                continue;
            }
            let was_open = sb.open;
            let old = [sb.l, sb.r, sb.kf, sb.kb];
            sb.d = [0.0; 4];
            let (a, b) = (sb.a, sb.b);
            let (aa, ab, ma, mb) = (f.ar[a] as f64, f.ar[b] as f64, f.am[a] as f64, f.am[b] as f64);
            let a_eff = if ma < mb { ma } else { mb };
            self.branch_area[sb.j] = a_eff;
            sb.open = !((if aa < ab { aa } else { ab }) < closed || a_eff < closed);
            if !sb.open {
                continue;
            }
            let (ia, ib, ima, imb) = (f.ia[a] as f64, f.ia[b] as f64, f.iam[a] as f64, f.iam[b] as f64);
            sb.l = half_rho * (f.hl[a] as f64 + f.hl[b] as f64);
            sb.r = 0.5 * visc * (f.hr[a] as f64 + f.hr[b] as f64);
            let (ef, eb) = (ima - ib, imb - ia);
            let mut kf = if ef > 0.0 { half_rho * ef * ef } else { 0.0 };
            let mut kb = if eb > 0.0 { half_rho * eb * eb } else { 0.0 };
            if eb > 0.0 {
                kf += 0.1 * half_rho * eb * eb;
            }
            if ef > 0.0 {
                kb += 0.1 * half_rho * ef * ef;
            }
            if symmetric {
                let km = if kf > kb { kf } else { kb };
                kf = km;
                kb = km;
            }
            sb.kf = kf;
            sb.kb = kb;
            if glide && was_open && f.gmask & 64 != 0 {
                let ig = 1.0 / steps as f64;
                let new = [sb.l, sb.r, sb.kf, sb.kb];
                for q in 0..4 {
                    sb.d[q] = (new[q] - old[q]) * ig;
                }
                sb.l = old[0] + sb.d[0];
                sb.r = old[1] + sb.d[1];
                sb.kf = old[2] + sb.d[2];
                sb.kb = old[3] + sb.d[3];
            }
            sb.bq = sb.l * self.inv_t + sb.r;
        }
        // junctions: Σ 1/L of the open series branches (the ports add theirs every sample)
        for v in f.glsum.iter_mut() {
            *v = 0.0;
        }
        for &(node, j) in &f.junction_series {
            let li = f.link_of[j];
            let l = if li >= 0 {
                let s = li as usize;
                if f.lopen[s] == 0.0 {
                    continue;
                }
                f.lbl[s] as f64
            } else {
                let Some(sb) = f.sb.iter().find(|x| x.j == j) else { continue };
                if !sb.open {
                    continue;
                }
                sb.l
            };
            f.glsum[node] += 1.0 / l;
        }
        // the scalar node pass: sealed cells, junction floors, radiating ends
        let cl = self.closed_area as f32;
        f.special.clear();
        let mut i = 0;
        while i < n {
            // os2-research: whole groups of simple nodes skipped (the mask is the vector pass's own
            // test, so the list is the same)
            if i & 3 == 0 && f.nspec[i] | f.nspec[i + 1] | f.nspec[i + 2] | f.nspec[i + 3] == 0 {
                i += 4;
                continue;
            }
            let ii = i;
            i += 1;
            let i = ii;
            if self.fixed[i] {
                continue;
            }
            if f.plain[i] == 0.0 || f.ar[i] < cl || f.am[i] < cl {
                f.special.push(i);
            }
        }
        let t = self.t;
        for r in 0..self.rad_nodes.len() {
            let old = [f.rad_a[r], f.rad_bi[r], f.rad_h[r], f.rad_g[r]];
            let i = self.rad_nodes[r];
            let a = js_max(f.ar[i] as f64, 1e-4);
            let lr = (8.0 * RHO) / (3.0 * PI * sqrt(PI * a));
            let rr = (128.0 * RHO * C_SOUND) / (9.0 * PI * PI * a);
            f.rad_h[r] = t / (2.0 * lr);
            f.rad_g[r] = 0.5 / rr;
            if f.lean {
                // the radiating end's own compliance (the floor applies to junctions only)
                let c = f.gc[i] as f64;
                let (h, g) = (f.rad_h[r], f.rad_g[r]);
                f.rad_a[r] = c * self.inv_t - 0.5 * h - g;
                // 0 marks a radiating junction under the floor: its compliance can change per sample
                f.rad_bi[r] = if self.is_junction[i] && self.enable_junction_floor { 0.0 } else { 1.0 / (c * self.inv_t + 0.5 * h + g) };
                if glide && old[1] != 0.0 && f.rad_bi[r] != 0.0 && f.gmask & 32 != 0 {
                    let ig = 1.0 / steps as f64;
                    let new = [f.rad_a[r], f.rad_bi[r], f.rad_h[r], f.rad_g[r]];
                    for q in 0..4 {
                        f.d_rad[r][q] = (new[q] - old[q]) * ig;
                    }
                    f.rad_a[r] = old[0] + f.d_rad[r][0];
                    f.rad_bi[r] = old[1] + f.d_rad[r][1];
                    f.rad_h[r] = old[2] + f.d_rad[r][2];
                    f.rad_g[r] = old[3] + f.d_rad[r][3];
                } else {
                    f.d_rad[r] = [0.0; 4];
                }
            }
            if !(f.ar[i] < cl || f.am[i] < cl) {
                // energy-safe radiation inertance: constant until the next update, so the f64
                // step's per-sample test can only pass on this first sample
                let lp = self.rad_l_prev[r];
                if glide && f.gmask & 32 != 0 && f.d_rad[r][1] != 0.0 {
                    // gliding: the rescale follows the glide (h = T/2L), one sub-step at a time;
                    // here the first step's (old + one step against the old)
                    let (h1, h0) = (f.rad_h[r], f.rad_h[r] - f.d_rad[r][2]);
                    if h1 < h0 && h0 > 0.0 {
                        self.rad_ul[r] *= h1 / h0;
                    }
                } else if lp > 0.0 && lr > lp {
                    self.rad_ul[r] *= lp / lr;
                }
                self.rad_l_prev[r] = lr;
            }
        }
    }

    /// One sample of the single-precision step.
    pub(super) fn fast_sample(&mut self) -> f64 {
        let mut f = self.fast.take().expect("fast step");
        if self.geo_phase == 0 {
            self.fast_geometry(&mut f);
        } else if f.lean && f.interp && self.geo_phase % f.gsub == 0 {
            f.glide_step(self.energy_safe && f.gmask & 128 != 0);
            for sb in f.sb.iter_mut() {
                if !sb.port && sb.open {
                    sb.l += sb.d[0];
                    sb.r += sb.d[1];
                    sb.kf += sb.d[2];
                    sb.kb += sb.d[3];
                    sb.bq = sb.l * self.inv_t + sb.r;
                }
            }
            for r in 0..f.rad_a.len() {
                let d = f.d_rad[r];
                f.rad_a[r] += d[0];
                f.rad_bi[r] += d[1];
                let h0 = f.rad_h[r];
                f.rad_h[r] += d[2];
                f.rad_g[r] += d[3];
                if d[2] < 0.0 && h0 > 0.0 {
                    // the inertance grows: the energy-safe rescale of its flow, per sub-step
                    self.rad_ul[r] *= f.rad_h[r] / h0;
                }
            }
        }
        self.geo_phase += 1;
        if self.geo_phase >= self.geo_every {
            self.geo_phase = 0;
        }
        debug_assert!(self.ext_flow.iter().all(|&x| x == 0.0), "the fast step ignores ext_flow");
        for &k in &f.fixed {
            f.p[k] = self.p[k] as f32;
        }
        if f.lean {
            for &k in &f.junctions {
                self.inv_lsum[k] = f.glsum[k];
            }
            for &j in &f.scalar_br {
                self.psrc[j] = 0.0;
            }
            // lpsrc was cleared by the last fused pass (zeroing its written links again is harmless)
            f.clear_lpsrc();
            if !self.noise.is_empty() {
                self.fast_noise(&mut f);
            }
            let wall_rad_sum = if LEAN_FUSED {
                self.fast_scalar_branches(&mut f);
                let vc = if self.enable_volume_source { self.vol_lp_coef as f32 } else { -1.0 };
                f.fused(self.inv_t as f32, self.t as f32, vc) as f64
            } else {
                // the separate passes, in the plain step's order
                if self.enable_volume_source {
                    f.vol_source(self.vol_lp_coef as f32);
                } else {
                    f.fs.fill(0.0);
                }
                f.links(self.inv_t as f32);
                f.link_flows();
                self.fast_scalar_branches(&mut f);
                let w = f.walls(self.t as f32) as f64;
                f.nodes();
                w
            };
            let rad_total = self.fast_special_nodes(&mut f, wall_rad_sum);
            match &f.watch_only {
                Some(w) => {
                    for &k in w {
                        self.p[k] = f.p[k] as f64;
                    }
                }
                None => {
                    for &k in &f.watch {
                        self.p[k] = f.p[k] as f64;
                    }
                }
            }
            self.fast = Some(f);
            let out = (rad_total - self.rad_prev_total) * self.inv_t;
            self.rad_prev_total = rad_total;
            self.out = out;
            return out;
        }
        // 1) moving-wall source → flow sums
        if self.enable_volume_source {
            f.vol_source(self.vol_lp_coef as f32);
        } else {
            f.fs.fill(0.0);
        }
        for &k in &f.junctions {
            self.inv_lsum[k] = f.glsum[k];
        }
        // 2) noise → series pressure sources
        f.clear_lpsrc();
        for &j in &f.scalar_br {
            self.psrc[j] = 0.0;
        }
        if !self.noise.is_empty() {
            self.fast_noise(&mut f);
        }
        // 3) branches: the links four at a time, then the ports and joints
        f.links(self.inv_t as f32);
        f.link_flows();
        self.fast_scalar_branches(&mut f);
        // 4) walls, 5) nodes
        let wall_rad_sum = f.walls(self.t as f32) as f64;
        f.nodes();
        let rad_total = self.fast_special_nodes(&mut f, wall_rad_sum);
        match &f.watch_only {
            Some(w) => {
                for &k in w {
                    self.p[k] = f.p[k] as f64;
                }
            }
            None => {
                for &k in &f.watch {
                    self.p[k] = f.p[k] as f64;
                }
            }
        }
        self.fast = Some(f);
        let out = (rad_total - self.rad_prev_total) * self.inv_t;
        self.rad_prev_total = rad_total;
        self.out = out;
        out
    }

    /// [`AirwayNetwork::compute_noise`] on the fast state.
    fn fast_noise(&mut self, f: &mut Fast) {
        let scale = self.noise_scale * sqrt(96000.0 / self.fs);
        let sat = 12000.0 * 12000.0 - RE_CRIT * RE_CRIT;
        for i in 0..self.noise.len() {
            let s = &mut self.noise[i];
            let li = f.link_of[s.src];
            let (a, u) = if li >= 0 { (f.lae[li as usize] as f64, f.lub[li as usize + 1] as f64) } else { (self.branch_area[s.src], self.u[s.src]) };
            let mut amp = 0.0;
            if a > self.closed_area {
                let re = (u.abs() * 2.0) / (NU * sqrt(PI * a));
                if re > RE_CRIT {
                    let x = re * re - RE_CRIT * RE_CRIT;
                    amp = (s.gain * scale * x) / (1.0 + x / sat);
                }
            }
            let w = self.rng.bipolar() * 1.732;
            s.hp += (1.0 - s.hp_coef) * (w - s.hp);
            let hp_out = w - s.hp;
            s.lp1 += s.lp_coef * (hp_out - s.lp1);
            s.lp2 += s.lp_coef * (s.lp1 - s.lp2);
            s.level = amp;
            if amp == 0.0 {
                continue;
            }
            let v = amp * s.lp2;
            let (j, v) = if u >= 0.0 { (s.fwd, v) } else { (s.bwd, -v) };
            let lj = f.link_of[j];
            if lj >= 0 {
                f.lpsrc[lj as usize] += v as f32;
                // room for every link was reserved: no allocation on the audio thread
                if f.lp_dirty.len() < f.lp_dirty.capacity() {
                    f.lp_dirty.push(lj as u32);
                } else {
                    f.lp_all = true;
                }
            } else {
                self.psrc[j] += v;
            }
        }
    }

    /// The branches outside the links (ports, series joints between tubes): the f64 step's
    /// formulas on the f32 pressures, flow sums and geometry.
    fn fast_scalar_branches(&mut self, f: &mut Fast) {
        let inv_t = self.inv_t;
        let closed = self.closed_area;
        let half_rho = 0.5 * RHO;
        let visc = sqrt((RHO * MU * self.viscous_omega) / 2.0) * self.viscous_scale;
        let symmetric = self.symmetric_kinetic;
        let energy_safe = self.energy_safe;
        let lin_kin = self.approx & APPROX_KINETIC != 0;
        let n = self.n_nodes;
        let tgt: &mut Vec<f32> = if f.lean && LEAN_FUSED { &mut f.sfs } else { &mut f.fs };
        for s in f.sb.iter_mut() {
            let (j, a, b) = (s.j, s.a, s.b);
            if s.port {
                // SAFETY (this loop): j is a branch, a and b nodes (finalize checks them)
                let mut ap = unsafe { *self.port_area.get_unchecked(j) + *self.port_area_step.get_unchecked(j) };
                if ap < 0.0 {
                    ap = 0.0;
                }
                unsafe {
                    *self.port_area.get_unchecked_mut(j) = ap;
                    *self.branch_area.get_unchecked_mut(j) = ap;
                }
                if ap < closed {
                    s.u = 0.0;
                    s.mom = 0.0;
                    self.u[j] = 0.0;
                    continue;
                }
                if ap != s.ap {
                    // a new area or a new geometry: the coefficients again (else last sample's)
                    let ip = 1.0 / ap;
                    let mut ll = RHO * s.len * ip;
                    if s.half {
                        ll += half_rho * (f.hl[a] as f64 + f.hl[b] as f64);
                    }
                    s.l = ll;
                    let w = s.slit;
                    let rr = if w > 0.0 { (12.0 * MU * s.len * w * w) * ip * ip * ip } else { visc * 2.0 * sqrt(PI) * s.len * sqrt(ap) * ip * ip };
                    s.r = rr + s.extra_r;
                    let ex_f = ip - f.ia[b] as f64;
                    let ex_b = ip - f.ia[a] as f64;
                    let kin = s.kin * half_rho * ip * ip;
                    let mut kf = kin + s.kex * half_rho * (if ex_f > 0.0 { ex_f * ex_f } else { 0.0 });
                    let mut kb = kin + s.kex * half_rho * (if ex_b > 0.0 { ex_b * ex_b } else { 0.0 });
                    if symmetric {
                        let km = if kf > kb { kf } else { kb };
                        kf = km;
                        kb = km;
                    }
                    s.kf = kf;
                    s.kb = kb;
                    s.ap = ap;
                    s.bq = s.l * inv_t + s.r;
                    s.il = 1.0 / s.l;
                }
            } else if !s.open {
                s.u = 0.0;
                s.mom = 0.0;
                self.u[j] = 0.0;
                continue;
            }
            let (l, r, kf, kb) = (s.l, s.r, s.kf, s.kb);
            let m0 = if energy_safe && l < s.lprev { l * s.u } else { s.mom };
            debug_assert!(a < n && b < n);
            // SAFETY: a branch's ends are nodes (finalize checks it) and the node arrays hold n + 4
            let (pa, pb) = unsafe { (*f.p.get_unchecked(a) as f64, *f.p.get_unchecked(b) as f64) };
            let c = pa - pb + unsafe { *self.psrc.get_unchecked(j) } + m0 * inv_t;
            let bq = s.bq;
            debug_assert!(bq == l * inv_t + r);
            let u = if lin_kin {
                let up = s.u;
                let k = if c >= 0.0 { kf } else { kb };
                c / (bq + k * (if up < 0.0 { -up } else { up }))
            } else if c >= 0.0 {
                if kf > 0.0 { (2.0 * c) / (bq + sqrt(bq * bq + 4.0 * kf * c)) } else { c / bq }
            } else if kb > 0.0 {
                (2.0 * c) / (bq + sqrt(bq * bq - 4.0 * kb * c))
            } else {
                c / bq
            };
            s.u = u;
            s.mom = l * u;
            s.lprev = l;
            unsafe {
                *self.u.get_unchecked_mut(j) = u;
            }
            // SAFETY: as above
            unsafe {
                *tgt.get_unchecked_mut(a) -= u as f32;
                *tgt.get_unchecked_mut(b) += u as f32;
            }
            if s.port && s.junction {
                let il = s.il;
                unsafe {
                    *self.inv_lsum.get_unchecked_mut(a) += il;
                    *self.inv_lsum.get_unchecked_mut(b) += il;
                }
            }
        }
    }

    /// The nodes the vector pass leaves alone: sealed cells, junctions under the compliance
    /// floor and radiating ends, with the f64 step's formulas. Returns the radiated flow total.
    fn fast_special_nodes(&mut self, f: &mut Fast, wall_rad_sum: f64) -> f64 {
        let t = self.t;
        let inv_t = self.inv_t;
        let t2 = t * t;
        let cl = self.closed_area as f32;
        let floor = self.enable_junction_floor;
        let mut rad_total = wall_rad_sum;
        for &k in &f.special {
            // SAFETY: k is a node
            if unsafe { *f.ar.get_unchecked(k) < cl || *f.am.get_unchecked(k) < cl } {
                let rr = self.rad_of[k];
                if rr >= 0 {
                    f.p[k] *= 0.98;
                } else {
                    let mut sum = 0.0;
                    let mut cnt = 0usize;
                    for e in self.nbr_start[k]..self.nbr_start[k + 1] {
                        let m = self.nbr_list[e];
                        if f.ar[m] >= cl && f.am[m] >= cl {
                            sum += f.p[m] as f64;
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        let pk = f.p[k] as f64;
                        f.p[k] = (pk + 0.02 * (sum / cnt as f64 - pk)) as f32;
                    }
                }
                if rr >= 0 {
                    let rr = rr as usize;
                    self.rad_ul[rr] *= 0.995;
                    self.rad_u[rr] = self.rad_ul[rr];
                    rad_total += self.rad_ul[rr];
                }
                continue;
            }
            // os2-research: the same arithmetic without bounds checks (exact). SAFETY: a special
            // node is a node (k < n, the node arrays hold n + 4) and rad_of[k] indexes the radiators.
            unsafe {
                let mut c = *f.gc.get_unchecked(k) as f64;
                let mut tc = *f.gtc.get_unchecked(k) as f64;
                if *self.is_junction.get_unchecked(k) && floor {
                    let c_min = (t2 * *self.inv_lsum.get_unchecked(k)) / 2.4;
                    if c < c_min {
                        c = c_min;
                        tc = t / c;
                    }
                }
                let r = *self.rad_of.get_unchecked(k);
                let pk = f.p.get_unchecked_mut(k);
                let fsk = *f.fs.get_unchecked(k) as f64;
                if r < 0 {
                    *pk = (*pk as f64 + tc * fsk) as f32;
                } else {
                    let r = r as usize;
                    let (h, g) = (*f.rad_h.get_unchecked(r), *f.rad_g.get_unchecked(r));
                    let p_old = *pk as f64;
                    let ul_prev = *self.rad_ul.get_unchecked(r);
                    let bi = *f.rad_bi.get_unchecked(r);
                    let p_new = if f.lean && bi != 0.0 {
                        (p_old * *f.rad_a.get_unchecked(r) + fsk - ul_prev) * bi
                    } else {
                        (p_old * (c * inv_t - 0.5 * h - g) + fsk - ul_prev) / (c * inv_t + 0.5 * h + g)
                    };
                    *pk = p_new as f32;
                    let ul = ul_prev + h * (p_old + p_new);
                    *self.rad_ul.get_unchecked_mut(r) = ul;
                    let ur = 0.5 * (ul_prev + ul) + g * (p_new + p_old);
                    *self.rad_u.get_unchecked_mut(r) = ur;
                    rad_total += ur;
                }
            }
        }
        rad_total
    }
}

// ---------------------------------------------------------------- the vector loops
//
// Each runs over every node slot (np, a multiple of 4): the slots past the last node, links
// that do not exist or are closed, and nodes without walls all have zero coefficients (a link's
// bq is 1 there and an empty slot's section length 1, so the reciprocals stay finite), so their
// values stay zero.

impl Fast {
    /// `lpsrc` back to zero: the links the noise wrote last sample (all of it after an overflow)
    #[inline]
    fn clear_lpsrc(&mut self) {
        if self.lp_all {
            self.lpsrc.fill(0.0);
            self.lp_all = false;
        } else {
            for &j in &self.lp_dirty {
                self.lpsrc[j as usize] = 0.0;
            }
        }
        self.lp_dirty.clear();
    }
}

#[cfg(not(all(target_arch = "arm", feature = "neon")))]
impl Fast {
    fn geo_nodes(&mut self, k: &GeoK) {
        for i in 0..self.np {
            let a = (self.ar[i] + self.ast[i] * k.gf).max(0.0);
            self.ar[i] = a;
            let m = (self.am[i] + self.amst[i] * k.gf).max(0.0).min(a);
            self.am[i] = m;
            let d = self.dxa[i] + self.dxst[i] * k.gf;
            self.dxa[i] = d;
            let ia = 1.0 / a.max(1e-6);
            self.ia[i] = ia;
            self.iam[i] = 1.0 / m.max(1e-6);
            let sa = a.sqrt();
            self.hl[i] = d * ia;
            self.hr[i] = self.perim[i] * d * sa * ia * ia * self.viscf[i];
            let v = a.max(k.min_a) * d;
            self.raw[i] = (self.vol[i] - v) * k.inv_tg;
            self.vol[i] = v;
            let s = if a > k.min_a { sa } else { k.sq_min };
            self.ws[i] = self.wmask[i] * self.perim[i] * s * d;
            let c = v * k.inv_rc2;
            self.gc[i] = c;
            let tc = k.t * (1.0 / c);
            self.gtc[i] = tc;
            let simple = self.plain[i] != 0.0 && a >= k.cl && m >= k.cl;
            self.tcs[i] = if simple { tc } else { 0.0 };
            self.nspec[i] = if simple { 0 } else { u32::MAX };
            self.nsqz[i] = if !(self.raw[i] == 0.0 || m >= k.sq) { u32::MAX } else { 0 };
        }
    }

    fn geo_links(&mut self, k: &GeoK) {
        for i in 0..self.np {
            let (aa, ab, ma, mb) = (self.ar[i], self.ar[i + 1], self.am[i], self.am[i + 1]);
            let ae = ma.min(mb);
            self.lae[i] = ae;
            let open = self.islink[i] != 0.0 && aa.min(ab) >= k.cl && ae >= k.cl;
            if !open {
                self.lopen[i] = 0.0;
                self.lbl[i] = 0.0;
                self.lbq[i] = 1.0;
                self.lkf[i] = 0.0;
                self.lkb[i] = 0.0;
                continue;
            }
            let l = k.hrho * (self.hl[i] + self.hl[i + 1]);
            let r = k.hvisc * (self.hr[i] + self.hr[i + 1]);
            let ef = (self.iam[i] - self.ia[i + 1]).max(0.0);
            let eb = (self.iam[i + 1] - self.ia[i]).max(0.0);
            let (ef2, eb2) = (ef * ef, eb * eb);
            let mut kf = k.hrho * (ef2 + 0.1 * eb2);
            let mut kb = k.hrho * (eb2 + 0.1 * ef2);
            if k.symmetric {
                let km = kf.max(kb);
                kf = km;
                kb = km;
            }
            if k.energy_safe && l < self.llp[i] {
                self.lmom[i] = l * self.lub[i + 1];
            }
            self.llp[i] = l;
            self.lopen[i] = 1.0;
            self.lbl[i] = l;
            self.lbq[i] = l * k.inv_t + r;
            self.lkf[i] = kf;
            self.lkb[i] = kb;
        }
    }

    fn vol_source(&mut self, c: f32) {
        for i in 0..self.np {
            self.vs1[i] += c * (self.spill[i] - self.vs1[i]);
            self.vs2[i] += c * (self.vs1[i] - self.vs2[i]);
            self.fs[i] = self.vs2[i];
        }
    }

    fn links(&mut self, inv_t: f32) {
        for i in 0..self.np {
            let c = self.p[i] - self.p[i + 1] + self.lpsrc[i] + self.lmom[i] * inv_t;
            let kk = if c >= 0.0 { self.lkf[i] } else { self.lkb[i] };
            let den = self.lbq[i] + kk * self.lub[i + 1].abs();
            let u = c * (1.0 / den) * self.lopen[i];
            self.lub[i + 1] = u;
            self.lmom[i] = self.lbl[i] * u;
        }
    }

    fn link_flows(&mut self) {
        for i in 0..self.np {
            self.fs[i] += self.lub[i] - self.lub[i + 1];
        }
    }

    fn walls(&mut self, t: f32) -> f32 {
        let mut acc = 0.0f32;
        for i in 0..self.np {
            let v = (self.wn[i] * self.wv[i] + self.p[i] - self.wk[i] * self.wy[i]) * self.winv[i];
            self.wv[i] = v;
            self.wy[i] += t * v;
            let uw = self.ws[i] * v;
            self.fs[i] -= uw;
            acc += uw * self.wrad[i];
        }
        acc
    }

    fn nodes(&mut self) {
        for i in 0..self.np {
            self.p[i] += self.tcs[i] * self.fs[i];
        }
    }

    /// os2-research, the lean step: the moving-wall source (vc < 0: off), the links, the flow
    /// sums with the scalar branches' (which it clears, with the noise's link sources), the walls
    /// and the nodes in one pass. Returns the walls' radiated flow.
    fn fused(&mut self, inv_t: f32, t: f32, vc: f32) -> f32 {
        let mut acc = 0.0f32;
        let mut uprev = 0.0f32; // lub[0]
        for i in 0..self.np {
            let mut fsum = self.sfs[i];
            self.sfs[i] = 0.0;
            if vc >= 0.0 {
                self.vs1[i] += vc * (self.spill[i] - self.vs1[i]);
                self.vs2[i] += vc * (self.vs1[i] - self.vs2[i]);
                fsum += self.vs2[i];
            }
            let p0 = self.p[i];
            let c = p0 - self.p[i + 1] + self.lpsrc[i] + self.lmom[i] * inv_t;
            self.lpsrc[i] = 0.0;
            let kk = if c >= 0.0 { self.lkf[i] } else { self.lkb[i] };
            let den = self.lbq[i] + kk * self.lub[i + 1].abs();
            let u = c * (1.0 / den) * self.lopen[i];
            self.lub[i + 1] = u;
            self.lmom[i] = self.lbl[i] * u;
            fsum += uprev - u;
            uprev = u;
            let v = (self.wn[i] * self.wv[i] + p0 - self.wk[i] * self.wy[i]) * self.winv[i];
            self.wv[i] = v;
            self.wy[i] += t * v;
            let uw = self.ws[i] * v;
            fsum -= uw;
            acc += uw * self.wrad[i];
            self.fs[i] = fsum;
            self.p[i] = p0 + self.tcs[i] * fsum;
        }
        acc
    }

    /// os2-research: after a geometry update, each glided coefficient's step toward the new value
    /// (`steps` sub-steps to reach it) and its first value (one step from the old). The old values
    /// are the d_* arrays (copied before the update). A link that opens or closes and a node that
    /// changes pass jump to the new value.
    fn glide_setup(&mut self, steps: f32, es: bool) {
        let ig = 1.0 / steps;
        let m = self.gmask;
        for i in 0..self.np {
            let (ol, nl) = (self.d_bl[i], self.lbl[i]);
            let link = ol != 0.0 && nl != 0.0;
            let lin = |d: &mut f32, v: &mut f32, on: bool| {
                if on {
                    *d = (*v - *d) * ig;
                    *v += *d - *d * steps;
                } else {
                    *d = 0.0;
                }
            };
            lin(&mut self.d_bq[i], &mut self.lbq[i], link && m & 1 != 0);
            lin(&mut self.d_bl[i], &mut self.lbl[i], link && m & 1 != 0);
            lin(&mut self.d_kf[i], &mut self.lkf[i], link && m & 2 != 0);
            lin(&mut self.d_kb[i], &mut self.lkb[i], link && m & 2 != 0);
            let (ot, nt) = (self.d_tc[i], self.tcs[i]);
            lin(&mut self.d_tc[i], &mut self.tcs[i], ot != 0.0 && nt != 0.0 && m & 4 != 0);
            lin(&mut self.d_sp[i], &mut self.spill[i], m & 8 != 0);
            lin(&mut self.d_ws[i], &mut self.ws[i], m & 16 != 0);
            if es && self.d_bl[i] < 0.0 {
                self.lmom[i] = self.lbl[i] * self.lub[i + 1];
            }
        }
    }

    /// os2-research: one glide sub-step; `es`: an inertance that shrinks takes its momentum from
    /// the flow (the energy-safe rescale the geometry update does)
    fn glide_step(&mut self, es: bool) {
        for i in 0..self.np {
            self.lbq[i] += self.d_bq[i];
            self.lbl[i] += self.d_bl[i];
            self.lkf[i] += self.d_kf[i];
            self.lkb[i] += self.d_kb[i];
            self.tcs[i] += self.d_tc[i];
            self.spill[i] += self.d_sp[i];
            self.ws[i] += self.d_ws[i];
            if es && self.d_bl[i] < 0.0 {
                self.lmom[i] = self.lbl[i] * self.lub[i + 1];
            }
        }
    }
}

/// os2-research: the lean step's one fused vector pass (false: the plain step's separate passes, which counted
/// about 110 instructions per frame fewer at 2x on arm32: the fused loop's ~25 streams cost an address add each)
const LEAN_FUSED: bool = false;

/// os2-research: the lean links' divide with two Newton steps (false: one)
#[cfg(all(target_arch = "arm", feature = "neon"))]
const LEAN_TWO_NEWTON: bool = false;

#[cfg(all(target_arch = "arm", feature = "neon"))]
mod neon {
    use core::arch::arm::*;

    /// 1/d: the estimate and two Newton steps (about full single precision)
    #[inline(always)]
    pub unsafe fn recip(d: float32x4_t) -> float32x4_t {
        unsafe {
            let r = vrecpeq_f32(d);
            let r = vmulq_f32(r, vrecpsq_f32(d, r));
            vmulq_f32(r, vrecpsq_f32(d, r))
        }
    }

    /// √a for a ≥ 0: a · 1/√a, the estimate and two Newton steps (0 at 0)
    #[inline(always)]
    pub unsafe fn sqrt(a: float32x4_t) -> float32x4_t {
        unsafe {
            let x = vmaxq_f32(a, vdupq_n_f32(1e-30));
            let r = vrsqrteq_f32(x);
            let r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(x, r), r));
            let r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(x, r), r));
            vmulq_f32(a, r)
        }
    }
}

#[cfg(all(target_arch = "arm", feature = "neon"))]
impl Fast {
    // SAFETY (every loop): i + 4 <= np, the node arrays hold np + 4 values and lub np + 5, so
    // the loads at i + 1 stay inside them.
    fn geo_nodes(&mut self, k: &GeoK) {
        use core::arch::arm::*;
        unsafe {
            let z = vdupq_n_f32(0.0);
            let gf = vdupq_n_f32(k.gf);
            let (tiny, min_a, sq_min, cl) = (vdupq_n_f32(1e-6), vdupq_n_f32(k.min_a), vdupq_n_f32(k.sq_min), vdupq_n_f32(k.cl));
            let (inv_tg, inv_rc2, t) = (vdupq_n_f32(k.inv_tg), vdupq_n_f32(k.inv_rc2), vdupq_n_f32(k.t));
            let (ar, am, dxa, vol) = (self.ar.as_mut_ptr(), self.am.as_mut_ptr(), self.dxa.as_mut_ptr(), self.vol.as_mut_ptr());
            let (ast, amst, dxst) = (self.ast.as_ptr(), self.amst.as_ptr(), self.dxst.as_ptr());
            let (iap, iamp, hl, hr, raw) = (self.ia.as_mut_ptr(), self.iam.as_mut_ptr(), self.hl.as_mut_ptr(), self.hr.as_mut_ptr(), self.raw.as_mut_ptr());
            let (ws, gc, gtc, tcs) = (self.ws.as_mut_ptr(), self.gc.as_mut_ptr(), self.gtc.as_mut_ptr(), self.tcs.as_mut_ptr());
            let (wmask, perim, viscf, plain) = (self.wmask.as_ptr(), self.perim.as_ptr(), self.viscf.as_ptr(), self.plain.as_ptr());
            let (nspec, nsqz, sqv) = (self.nspec.as_mut_ptr(), self.nsqz.as_mut_ptr(), vdupq_n_f32(k.sq));
            for i in (0..self.np).step_by(4) {
                let a = vmaxq_f32(vmlaq_f32(vld1q_f32(ar.add(i)), vld1q_f32(ast.add(i)), gf), z);
                vst1q_f32(ar.add(i), a);
                let m = vminq_f32(vmaxq_f32(vmlaq_f32(vld1q_f32(am.add(i)), vld1q_f32(amst.add(i)), gf), z), a);
                vst1q_f32(am.add(i), m);
                let d = vmlaq_f32(vld1q_f32(dxa.add(i)), vld1q_f32(dxst.add(i)), gf);
                vst1q_f32(dxa.add(i), d);
                let ia = neon::recip(vmaxq_f32(a, tiny));
                vst1q_f32(iap.add(i), ia);
                vst1q_f32(iamp.add(i), neon::recip(vmaxq_f32(m, tiny)));
                let sa = neon::sqrt(a);
                vst1q_f32(hl.add(i), vmulq_f32(d, ia));
                let pd = vmulq_f32(vld1q_f32(perim.add(i)), d);
                vst1q_f32(hr.add(i), vmulq_f32(vmulq_f32(vmulq_f32(pd, sa), vmulq_f32(ia, ia)), vld1q_f32(viscf.add(i))));
                let v = vmulq_f32(vmaxq_f32(a, min_a), d);
                let rawv = vmulq_f32(vsubq_f32(vld1q_f32(vol.add(i)), v), inv_tg);
                vst1q_f32(raw.add(i), rawv);
                vst1q_f32(vol.add(i), v);
                let s = vbslq_f32(vcgtq_f32(a, min_a), sa, sq_min);
                vst1q_f32(ws.add(i), vmulq_f32(vmulq_f32(vld1q_f32(wmask.add(i)), pd), s));
                let c = vmulq_f32(v, inv_rc2);
                vst1q_f32(gc.add(i), c);
                let tc = vmulq_f32(t, neon::recip(c));
                vst1q_f32(gtc.add(i), tc);
                let simple = vandq_u32(vandq_u32(vcgtq_f32(vld1q_f32(plain.add(i)), z), vcgeq_f32(a, cl)), vcgeq_f32(m, cl));
                vst1q_f32(tcs.add(i), vbslq_f32(simple, tc, z));
                vst1q_u32(nspec.add(i), vmvnq_u32(simple));
                // not (raw == 0 or amin >= squeeze area): the spill pass's own test, NaN included
                vst1q_u32(nsqz.add(i), vmvnq_u32(vorrq_u32(vceqq_f32(rawv, z), vcgeq_f32(m, sqv))));
            }
        }
    }

    fn geo_links(&mut self, k: &GeoK) {
        use core::arch::arm::*;
        unsafe {
            let z = vdupq_n_f32(0.0);
            let one = vdupq_n_f32(1.0);
            let tenth = vdupq_n_f32(0.1);
            let (cl, hrho, hvisc, inv_t) = (vdupq_n_f32(k.cl), vdupq_n_f32(k.hrho), vdupq_n_f32(k.hvisc), vdupq_n_f32(k.inv_t));
            let (ar, am, iap, iamp, hl, hr, islink) = (self.ar.as_ptr(), self.am.as_ptr(), self.ia.as_ptr(), self.iam.as_ptr(), self.hl.as_ptr(), self.hr.as_ptr(), self.islink.as_ptr());
            let (lae, llp, lmom, lub) = (self.lae.as_mut_ptr(), self.llp.as_mut_ptr(), self.lmom.as_mut_ptr(), self.lub.as_ptr());
            let (lopen, lbl, lbq, lkf, lkb) = (self.lopen.as_mut_ptr(), self.lbl.as_mut_ptr(), self.lbq.as_mut_ptr(), self.lkf.as_mut_ptr(), self.lkb.as_mut_ptr());
            for i in (0..self.np).step_by(4) {
                let (aa, ab, ma, mb) = (vld1q_f32(ar.add(i)), vld1q_f32(ar.add(i + 1)), vld1q_f32(am.add(i)), vld1q_f32(am.add(i + 1)));
                let ae = vminq_f32(ma, mb);
                vst1q_f32(lae.add(i), ae);
                let open = vandq_u32(vandq_u32(vcgtq_f32(vld1q_f32(islink.add(i)), z), vcgeq_f32(vminq_f32(aa, ab), cl)), vcgeq_f32(ae, cl));
                let l = vmulq_f32(hrho, vaddq_f32(vld1q_f32(hl.add(i)), vld1q_f32(hl.add(i + 1))));
                let r = vmulq_f32(hvisc, vaddq_f32(vld1q_f32(hr.add(i)), vld1q_f32(hr.add(i + 1))));
                let ef = vmaxq_f32(vsubq_f32(vld1q_f32(iamp.add(i)), vld1q_f32(iap.add(i + 1))), z);
                let eb = vmaxq_f32(vsubq_f32(vld1q_f32(iamp.add(i + 1)), vld1q_f32(iap.add(i))), z);
                let (ef2, eb2) = (vmulq_f32(ef, ef), vmulq_f32(eb, eb));
                let mut kf = vmulq_f32(hrho, vmlaq_f32(ef2, tenth, eb2));
                let mut kb = vmulq_f32(hrho, vmlaq_f32(eb2, tenth, ef2));
                if k.symmetric {
                    let km = vmaxq_f32(kf, kb);
                    kf = km;
                    kb = km;
                }
                if k.energy_safe {
                    let grow = vandq_u32(open, vcltq_f32(l, vld1q_f32(llp.add(i))));
                    let m0 = vld1q_f32(lmom.add(i));
                    vst1q_f32(lmom.add(i), vbslq_f32(grow, vmulq_f32(l, vld1q_f32(lub.add(i + 1))), m0));
                }
                vst1q_f32(llp.add(i), vbslq_f32(open, l, vld1q_f32(llp.add(i))));
                vst1q_f32(lopen.add(i), vbslq_f32(open, one, z));
                vst1q_f32(lbl.add(i), vbslq_f32(open, l, z));
                vst1q_f32(lbq.add(i), vbslq_f32(open, vmlaq_f32(r, l, inv_t), one));
                vst1q_f32(lkf.add(i), vbslq_f32(open, kf, z));
                vst1q_f32(lkb.add(i), vbslq_f32(open, kb, z));
            }
        }
    }

    fn vol_source(&mut self, c: f32) {
        use core::arch::arm::*;
        unsafe {
            let cv = vdupq_n_f32(c);
            let (sp, s1, s2, fs) = (self.spill.as_ptr(), self.vs1.as_mut_ptr(), self.vs2.as_mut_ptr(), self.fs.as_mut_ptr());
            for i in (0..self.np).step_by(4) {
                let a = vld1q_f32(s1.add(i));
                let a = vmlaq_f32(a, cv, vsubq_f32(vld1q_f32(sp.add(i)), a));
                vst1q_f32(s1.add(i), a);
                let b = vld1q_f32(s2.add(i));
                let b = vmlaq_f32(b, cv, vsubq_f32(a, b));
                vst1q_f32(s2.add(i), b);
                vst1q_f32(fs.add(i), b);
            }
        }
    }

    fn links(&mut self, inv_t: f32) {
        use core::arch::arm::*;
        unsafe {
            let it = vdupq_n_f32(inv_t);
            let zero = vdupq_n_f32(0.0);
            let (p, ps, m, ub) = (self.p.as_ptr(), self.lpsrc.as_ptr(), self.lmom.as_mut_ptr(), self.lub.as_mut_ptr());
            let (kf, kb, bq, bl, op) = (self.lkf.as_ptr(), self.lkb.as_ptr(), self.lbq.as_ptr(), self.lbl.as_ptr(), self.lopen.as_ptr());
            for i in (0..self.np).step_by(4) {
                let dp = vsubq_f32(vld1q_f32(p.add(i)), vld1q_f32(p.add(i + 1)));
                let c = vmlaq_f32(vaddq_f32(dp, vld1q_f32(ps.add(i))), vld1q_f32(m.add(i)), it);
                let kk = vbslq_f32(vcgeq_f32(c, zero), vld1q_f32(kf.add(i)), vld1q_f32(kb.add(i)));
                let den = vmlaq_f32(vld1q_f32(bq.add(i)), kk, vabsq_f32(vld1q_f32(ub.add(i + 1))));
                let u = vmulq_f32(vmulq_f32(c, neon::recip(den)), vld1q_f32(op.add(i)));
                vst1q_f32(ub.add(i + 1), u);
                vst1q_f32(m.add(i), vmulq_f32(vld1q_f32(bl.add(i)), u));
            }
        }
    }

    fn link_flows(&mut self) {
        use core::arch::arm::*;
        unsafe {
            let (ub, fs) = (self.lub.as_ptr(), self.fs.as_mut_ptr());
            for i in (0..self.np).step_by(4) {
                let d = vsubq_f32(vld1q_f32(ub.add(i)), vld1q_f32(ub.add(i + 1)));
                vst1q_f32(fs.add(i), vaddq_f32(vld1q_f32(fs.add(i)), d));
            }
        }
    }

    fn walls(&mut self, t: f32) -> f32 {
        use core::arch::arm::*;
        unsafe {
            let tv = vdupq_n_f32(t);
            let mut acc = vdupq_n_f32(0.0);
            let (p, wv, wy, fs) = (self.p.as_ptr(), self.wv.as_mut_ptr(), self.wy.as_mut_ptr(), self.fs.as_mut_ptr());
            let (wn, wk, wi, ws, wr) = (self.wn.as_ptr(), self.wk.as_ptr(), self.winv.as_ptr(), self.ws.as_ptr(), self.wrad.as_ptr());
            for i in (0..self.np).step_by(4) {
                let y = vld1q_f32(wy.add(i));
                let num = vmlsq_f32(vmlaq_f32(vld1q_f32(p.add(i)), vld1q_f32(wn.add(i)), vld1q_f32(wv.add(i))), vld1q_f32(wk.add(i)), y);
                let v = vmulq_f32(num, vld1q_f32(wi.add(i)));
                vst1q_f32(wv.add(i), v);
                vst1q_f32(wy.add(i), vmlaq_f32(y, tv, v));
                let uw = vmulq_f32(vld1q_f32(ws.add(i)), v);
                vst1q_f32(fs.add(i), vsubq_f32(vld1q_f32(fs.add(i)), uw));
                acc = vmlaq_f32(acc, uw, vld1q_f32(wr.add(i)));
            }
            let s = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
            vget_lane_f32::<0>(s) + vget_lane_f32::<1>(s)
        }
    }

    fn glide_setup(&mut self, steps: f32, es: bool) {
        use core::arch::arm::*;
        unsafe {
            let ig = vdupq_n_f32(1.0 / steps);
            let sm1 = vdupq_n_f32(steps - 1.0);
            let z = vdupq_n_f32(0.0);
            let m = self.gmask;
            let all = vdupq_n_u32(u32::MAX);
            let none = vdupq_n_u32(0);
            let (b1, b2, b4, b8, b16) = (
                if m & 1 != 0 { all } else { none },
                if m & 2 != 0 { all } else { none },
                if m & 4 != 0 { all } else { none },
                if m & 8 != 0 { all } else { none },
                if m & 16 != 0 { all } else { none },
            );
            // d = (new - old)/steps; v = new - (steps - 1)·d (one step past the old); off: d = 0, v = new
            macro_rules! lin {
                ($d:expr, $v:expr, $on:expr, $i:expr) => {{
                    let dp = $d.add($i);
                    let vp = $v.add($i);
                    let nv = vld1q_f32(vp);
                    let d = vbslq_f32($on, vmulq_f32(vsubq_f32(nv, vld1q_f32(dp)), ig), z);
                    vst1q_f32(dp, d);
                    vst1q_f32(vp, vmlsq_f32(nv, d, sm1));
                    d
                }};
            }
            let (dbq, dbl, dkf, dkb, dtc, dsp, dws) = (self.d_bq.as_mut_ptr(), self.d_bl.as_mut_ptr(), self.d_kf.as_mut_ptr(), self.d_kb.as_mut_ptr(), self.d_tc.as_mut_ptr(), self.d_sp.as_mut_ptr(), self.d_ws.as_mut_ptr());
            let (bq, bl, kf, kb, tc, sp, ws) = (self.lbq.as_mut_ptr(), self.lbl.as_mut_ptr(), self.lkf.as_mut_ptr(), self.lkb.as_mut_ptr(), self.tcs.as_mut_ptr(), self.spill.as_mut_ptr(), self.ws.as_mut_ptr());
            let (lm, ub) = (self.lmom.as_mut_ptr(), self.lub.as_ptr());
            for i in (0..self.np).step_by(4) {
                let link = vandq_u32(vmvnq_u32(vceqq_f32(vld1q_f32(dbl.add(i)), z)), vmvnq_u32(vceqq_f32(vld1q_f32(bl.add(i)), z)));
                let node = vandq_u32(vmvnq_u32(vceqq_f32(vld1q_f32(dtc.add(i)), z)), vmvnq_u32(vceqq_f32(vld1q_f32(tc.add(i)), z)));
                lin!(dbq, bq, vandq_u32(link, b1), i);
                let dl = lin!(dbl, bl, vandq_u32(link, b1), i);
                lin!(dkf, kf, vandq_u32(link, b2), i);
                lin!(dkb, kb, vandq_u32(link, b2), i);
                lin!(dtc, tc, vandq_u32(node, b4), i);
                lin!(dsp, sp, b8, i);
                lin!(dws, ws, b16, i);
                if es {
                    let shrink = vcltq_f32(dl, z);
                    let mv = vmulq_f32(vld1q_f32(bl.add(i)), vld1q_f32(ub.add(i + 1)));
                    vst1q_f32(lm.add(i), vbslq_f32(shrink, mv, vld1q_f32(lm.add(i))));
                }
            }
        }
    }

    fn glide_step(&mut self, es: bool) {
        use core::arch::arm::*;
        unsafe {
            let z = vdupq_n_f32(0.0);
            let m = self.gmask;
            let (dbq, dbl, dkf, dkb, dtc, dsp, dws) = (self.d_bq.as_ptr(), self.d_bl.as_ptr(), self.d_kf.as_ptr(), self.d_kb.as_ptr(), self.d_tc.as_ptr(), self.d_sp.as_ptr(), self.d_ws.as_ptr());
            let (bq, bl, kf, kb, tc, sp, ws) = (self.lbq.as_mut_ptr(), self.lbl.as_mut_ptr(), self.lkf.as_mut_ptr(), self.lkb.as_mut_ptr(), self.tcs.as_mut_ptr(), self.spill.as_mut_ptr(), self.ws.as_mut_ptr());
            let (lm, ub) = (self.lmom.as_mut_ptr(), self.lub.as_ptr());
            for i in (0..self.np).step_by(4) {
                if m & 1 != 0 {
                    vst1q_f32(bq.add(i), vaddq_f32(vld1q_f32(bq.add(i)), vld1q_f32(dbq.add(i))));
                    let dl = vld1q_f32(dbl.add(i));
                    let l = vaddq_f32(vld1q_f32(bl.add(i)), dl);
                    vst1q_f32(bl.add(i), l);
                    if es {
                        let mv = vmulq_f32(l, vld1q_f32(ub.add(i + 1)));
                        vst1q_f32(lm.add(i), vbslq_f32(vcltq_f32(dl, z), mv, vld1q_f32(lm.add(i))));
                    }
                }
                if m & 2 != 0 {
                    vst1q_f32(kf.add(i), vaddq_f32(vld1q_f32(kf.add(i)), vld1q_f32(dkf.add(i))));
                    vst1q_f32(kb.add(i), vaddq_f32(vld1q_f32(kb.add(i)), vld1q_f32(dkb.add(i))));
                }
                if m & 4 != 0 {
                    vst1q_f32(tc.add(i), vaddq_f32(vld1q_f32(tc.add(i)), vld1q_f32(dtc.add(i))));
                }
                if m & 8 != 0 {
                    vst1q_f32(sp.add(i), vaddq_f32(vld1q_f32(sp.add(i)), vld1q_f32(dsp.add(i))));
                }
                if m & 16 != 0 {
                    vst1q_f32(ws.add(i), vaddq_f32(vld1q_f32(ws.add(i)), vld1q_f32(dws.add(i))));
                }
            }
        }
    }

    /// See the scalar version. Group i's node update lands after its link read p[i + 4] (the next
    /// group's first node, not updated yet), so one pass keeps the step's order.
    fn fused(&mut self, inv_t: f32, t: f32, vc: f32) -> f32 {
        use core::arch::arm::*;
        unsafe {
            let it = vdupq_n_f32(inv_t);
            let tv = vdupq_n_f32(t);
            let zero = vdupq_n_f32(0.0);
            let vol = vc >= 0.0;
            let cv = vdupq_n_f32(vc);
            let (p, ps, m, ub) = (self.p.as_mut_ptr(), self.lpsrc.as_mut_ptr(), self.lmom.as_mut_ptr(), self.lub.as_mut_ptr());
            let (kf, kb, bq, bl, op) = (self.lkf.as_ptr(), self.lkb.as_ptr(), self.lbq.as_ptr(), self.lbl.as_ptr(), self.lopen.as_ptr());
            let (sp, s1, s2, sfs) = (self.spill.as_ptr(), self.vs1.as_mut_ptr(), self.vs2.as_mut_ptr(), self.sfs.as_mut_ptr());
            let (wv, wy, fs, tc) = (self.wv.as_mut_ptr(), self.wy.as_mut_ptr(), self.fs.as_mut_ptr(), self.tcs.as_ptr());
            let (wn, wk, wi, ws, wr) = (self.wn.as_ptr(), self.wk.as_ptr(), self.winv.as_ptr(), self.ws.as_ptr(), self.wrad.as_ptr());
            let mut acc = zero;
            let mut uprev = zero; // lane 3 is lub[i] for the next group; lub[0] = 0
            for i in (0..self.np).step_by(4) {
                let mut fsum = vld1q_f32(sfs.add(i));
                vst1q_f32(sfs.add(i), zero);
                if vol {
                    let a = vld1q_f32(s1.add(i));
                    let a = vmlaq_f32(a, cv, vsubq_f32(vld1q_f32(sp.add(i)), a));
                    vst1q_f32(s1.add(i), a);
                    let b = vld1q_f32(s2.add(i));
                    let b = vmlaq_f32(b, cv, vsubq_f32(a, b));
                    vst1q_f32(s2.add(i), b);
                    fsum = vaddq_f32(fsum, b);
                }
                let p0 = vld1q_f32(p.add(i));
                let dp = vsubq_f32(p0, vld1q_f32(p.add(i + 1)));
                let c = vmlaq_f32(vaddq_f32(dp, vld1q_f32(ps.add(i))), vld1q_f32(m.add(i)), it);
                vst1q_f32(ps.add(i), zero);
                let kk = vbslq_f32(vcgeq_f32(c, zero), vld1q_f32(kf.add(i)), vld1q_f32(kb.add(i)));
                let den = vmlaq_f32(vld1q_f32(bq.add(i)), kk, vabsq_f32(vld1q_f32(ub.add(i + 1))));
                let r = vrecpeq_f32(den);
                let r = vmulq_f32(r, vrecpsq_f32(den, r));
                let r = if LEAN_TWO_NEWTON { vmulq_f32(r, vrecpsq_f32(den, r)) } else { r };
                let u = vmulq_f32(vmulq_f32(c, r), vld1q_f32(op.add(i)));
                vst1q_f32(ub.add(i + 1), u);
                vst1q_f32(m.add(i), vmulq_f32(vld1q_f32(bl.add(i)), u));
                // lub[i..i + 4]: the previous group's lane 3, then u0, u1, u2
                let ul = vextq_f32::<3>(uprev, u);
                uprev = u;
                fsum = vaddq_f32(fsum, vsubq_f32(ul, u));
                let y = vld1q_f32(wy.add(i));
                let num = vmlsq_f32(vmlaq_f32(p0, vld1q_f32(wn.add(i)), vld1q_f32(wv.add(i))), vld1q_f32(wk.add(i)), y);
                let v = vmulq_f32(num, vld1q_f32(wi.add(i)));
                vst1q_f32(wv.add(i), v);
                vst1q_f32(wy.add(i), vmlaq_f32(y, tv, v));
                let uw = vmulq_f32(vld1q_f32(ws.add(i)), v);
                fsum = vsubq_f32(fsum, uw);
                acc = vmlaq_f32(acc, uw, vld1q_f32(wr.add(i)));
                vst1q_f32(fs.add(i), fsum);
                vst1q_f32(p.add(i), vmlaq_f32(p0, vld1q_f32(tc.add(i)), fsum));
            }
            let s = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
            vget_lane_f32::<0>(s) + vget_lane_f32::<1>(s)
        }
    }

    fn nodes(&mut self) {
        use core::arch::arm::*;
        unsafe {
            let (p, tc, fs) = (self.p.as_mut_ptr(), self.tcs.as_ptr(), self.fs.as_ptr());
            for i in (0..self.np).step_by(4) {
                vst1q_f32(p.add(i), vmlaq_f32(vld1q_f32(p.add(i)), vld1q_f32(tc.add(i)), vld1q_f32(fs.add(i))));
            }
        }
    }
}
