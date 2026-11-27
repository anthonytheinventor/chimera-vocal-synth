//! The Singer's lookahead (MPC port): with a delay, a note's vowel lands that long after its
//! note; a back-to-back next note whose consonants start sooner ends the previous note first.
use chimera::control::singer::{Singer, syllables_from};
use chimera::engine::Engine;
use chimera::phonetics::english::EnglishG2P;
use chimera::phonetics::planner::EXHALE_LABEL;
use chimera::phonetics::syllables::lyrics_to_syllables;

const FS: f64 = 44100.0;

fn render(e: &mut Engine, s: f64) {
    let mut buf = vec![0.0f32; (s * FS) as usize];
    e.render(&mut buf);
}

/// Sing "cat" then "sat" with no gap; returns (latest end of anything left from "cat" that is
/// not a breath-out, the start of "sat"'s first gesture), on the voice clock.
fn hand_over(delay: f64) -> (f64, f64) {
    let mut e = Engine::new(FS);
    let mut s = Singer::new();
    let g2p = EnglishG2P::new();
    s.set_syllables(syllables_from(&lyrics_to_syllables("cat sat", &g2p)));
    s.delay = delay;
    render(&mut e, 0.2);
    s.note_on(&mut e, 60, 100.0);
    render(&mut e, 0.5);
    s.note_off(&mut e, 60);
    s.note_on(&mut e, 62, 100.0);
    let gs = e.voice().score.gestures();
    // "sat": the newest vibrato is its pitch tag (note tag + 1)
    let vib = gs.iter().filter(|g| g.label.is_some_and(|l| l.as_str() == "vibrato")).max_by(|a, b| a.t0.total_cmp(&b.t0)).unwrap();
    let b = vib.tag.unwrap() - 1.0;
    let onset = gs.iter().filter(|g| g.tag == Some(b) || g.tag == Some(b + 1.0)).map(|g| g.t0 - g.ramp_in).fold(f64::INFINITY, f64::min);
    let left = gs
        .iter()
        .filter(|g| g.tag != Some(b) && g.tag != Some(b + 1.0) && !g.label.is_some_and(|l| l.as_str() == EXHALE_LABEL))
        .map(|g| g.t1)
        .fold(f64::NEG_INFINITY, f64::max);
    (left, onset)
}

#[test]
fn with_a_lookahead_the_hand_over_is_as_live() {
    // live, "cat"'s coda overlaps "sat"'s onset (the gestures blend); with a lookahead the
    // overlap is the same, not the delay longer
    let (left0, onset0) = hand_over(0.0);
    let (left, onset) = hand_over(0.18);
    let (live, ahead) = (left0 - onset0, left - onset);
    eprintln!("overlap live {:.0} ms, with the lookahead {:.0} ms", live * 1000.0, ahead * 1000.0);
    assert!((ahead - live).abs() < 0.03, "hand-over differs: live {:.0} ms, lookahead {:.0} ms", live * 1000.0, ahead * 1000.0);
}
