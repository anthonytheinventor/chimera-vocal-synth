//! The single-precision airway step (MPC port, `AirwayNetwork::set_fast`) against the f64 step:
//! the same speech within rounding, at every device rate, allocation-free, and switchable while
//! a voice runs. These run the scalar `f32` loops; the NEON loops (32-bit ARM, `--features neon`)
//! are the same arithmetic.
use chimera::anatomy::human::{BODY_CHILD, BODY_FEMALE, BODY_MALE, HumanBody};
use chimera::airway::network::{APPROX_KINETIC, APPROX_WALLS};
use chimera::phonetics::ipa::tokenize_ipa;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};
use chimera::voice::human_voice::{HumanVoice, SourcePatch, oversample_for};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static GLOBAL: Counting = Counting;

/// stops, fricatives, a nasal and a velar nasal, voiced and voiceless
const WORDS: &str = "ðə mˈun ʃˈaɪnz ˈɑn ə sˈɪŋɪŋ pˈɑt";
const VOICES: [(HumanBody, &str, f64); 3] = [(BODY_MALE, "male", 112.0), (BODY_FEMALE, "female", 205.0), (BODY_CHILD, "child", 250.0)];

/// The MPC settings: 1x, lean sections, geometry every 4 control steps and every 4 samples, no
/// second geometry pass after a contact correction, the cheaper arithmetic.
fn mpc_voice(fs: f64, body: HumanBody, os: usize, fast: bool) -> HumanVoice {
    let mut v = HumanVoice::with_sections(fs, body, os, 2.0, 1.4);
    v.set_anat_every(4);
    v.set_geo_every(4);
    v.set_contact_reapply(false);
    v.airway.net.approx = APPROX_WALLS | APPROX_KINETIC;
    v.set_fast_airway(fast);
    v
}

fn speak(v: &mut HumanVoice, name: &str, f0: f64, fs: f64) -> Vec<f32> {
    let plan = plan_utterance(&tokenize_ipa(WORDS), &PlanOptions { body: name.into(), t0: 0.05, f0: Some(f0), ..Default::default() });
    v.set_source(&SourcePatch::f0(f0));
    v.schedule(&plan.gestures);
    let mut out = vec![0.0f32; (fs * (plan.end + 0.3)) as usize / 128 * 128];
    for chunk in out.chunks_mut(128) {
        v.render(chunk);
    }
    out
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / x.len() as f64).sqrt()
}

/// How far below the f64 output the difference lies (dB)
fn below(reference: &[f32], got: &[f32]) -> f64 {
    let d: Vec<f32> = reference.iter().zip(got).map(|(a, b)| a - b).collect();
    20.0 * (rms(reference) / rms(&d).max(1e-30)).log10()
}

#[test]
fn the_fast_step_speaks_like_the_f64_step() {
    for (body, name, f0) in VOICES {
        let a = speak(&mut mpc_voice(44100.0, body, 1, false), name, f0, 44100.0);
        let b = speak(&mut mpc_voice(44100.0, body, 1, true), name, f0, 44100.0);
        assert!(b.iter().all(|x| x.is_finite()), "{name}: non-finite samples");
        let db = below(&a, &b);
        println!("{name}: the f32 step's difference is {db:.1} dB below the f64 step's output");
        assert!(db > 50.0, "{name}: difference only {db:.1} dB below the signal");
    }
}

#[test]
fn the_fast_step_holds_at_every_device_rate() {
    // as the f64 step does (engine.rs, issue #33): each rate at its own oversampling
    for fs in [16000.0, 22050.0, 32000.0, 44100.0, 48000.0, 96000.0] {
        let os = oversample_for(fs);
        for (body, name, f0) in VOICES {
            let a = speak(&mut mpc_voice(fs, body, os, false), name, f0, fs);
            let b = speak(&mut mpc_voice(fs, body, os, true), name, f0, fs);
            assert!(b.iter().all(|x| x.is_finite()), "{name} at {fs} Hz: non-finite samples");
            let (ra, rb) = (rms(&a), rms(&b));
            assert!(rb > 0.9 * ra && rb < 1.1 * ra, "{name} at {fs} Hz: RMS {rb:.4}, the f64 step {ra:.4}");
        }
    }
}

#[test]
fn the_fast_step_does_not_allocate() {
    let mut v = mpc_voice(44100.0, BODY_MALE, 1, true);
    let plan = plan_utterance(&tokenize_ipa(WORDS), &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(112.0), ..Default::default() });
    v.schedule(&plan.gestures);
    let mut buf = [0.0f32; 128];
    for _ in 0..40 {
        v.render(&mut buf);
    }
    let before = ALLOCS.load(Ordering::Relaxed);
    for _ in 0..((plan.end * 44100.0) as usize / 128) {
        v.render(&mut buf);
    }
    let after = ALLOCS.load(Ordering::Relaxed);
    // other tests in this binary run on other threads and allocate: count only when alone
    if std::env::var("RUST_TEST_THREADS").as_deref() == Ok("1") {
        assert_eq!(after, before, "allocations while rendering with the fast step");
    }
}

#[test]
fn the_fast_step_can_be_switched_while_speaking() {
    let (fs, f0) = (44100.0, 112.0);
    let reference = speak(&mut mpc_voice(fs, BODY_MALE, 1, false), "male", f0, fs);
    let mut v = mpc_voice(fs, BODY_MALE, 1, false);
    let plan = plan_utterance(&tokenize_ipa(WORDS), &PlanOptions { body: "male".into(), t0: 0.05, f0: Some(f0), ..Default::default() });
    v.set_source(&SourcePatch::f0(f0));
    v.schedule(&plan.gestures);
    let mut out = vec![0.0f32; reference.len()];
    for (i, chunk) in out.chunks_mut(128).enumerate() {
        // on and off at block boundaries that are not control-step boundaries' multiples
        if i % 37 == 5 {
            v.set_fast_airway(i % 2 == 1);
        }
        v.render(chunk);
    }
    assert!(out.iter().all(|x| x.is_finite()));
    let db = below(&reference, &out);
    println!("switched every 37 blocks: {db:.1} dB below");
    assert!(db > 40.0, "switching the fast step on and off changed the speech: {db:.1} dB");
}

/// os2-research: the lean oversampled step (fused pass, geometry every 16 samples with glides in
/// sub-steps of 4) against the plain fast step, at every device rate and the 2x the MPC would use.
#[test]
fn the_lean_glided_step_holds_and_speaks_like_the_fast_step() {
    for fs in [16000.0, 22050.0, 32000.0, 44100.0, 48000.0, 96000.0] {
        let os = oversample_for(fs).max(2);
        for (body, name, f0) in VOICES {
            let a = speak(&mut mpc_voice(fs, body, os, true), name, f0, fs);
            let mut v = mpc_voice(fs, body, os, true);
            v.set_geo_every(16);
            v.set_lean_step(true);
            v.airway.net.set_fast_glides(true, 4, 0xff);
            let b = speak(&mut v, name, f0, fs);
            assert!(b.iter().all(|x| x.is_finite()), "{name} at {fs} Hz: non-finite samples");
            let (ra, rb) = (rms(&a), rms(&b));
            println!("{name} at {fs} Hz x{os}: RMS {rb:.4} against {ra:.4}, difference {:.1} dB below", below(&a, &b));
            assert!(rb > 0.9 * ra && rb < 1.1 * ra, "{name} at {fs} Hz: RMS {rb:.4}, the fast step {ra:.4}");
        }
    }
}
