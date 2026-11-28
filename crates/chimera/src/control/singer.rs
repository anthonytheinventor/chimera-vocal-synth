//! Live singing from notes: the lyrics are syllables with a cursor, and each note sings the next
//! syllable at its pitch. A key pressed while the previous one is down sings legato; a "-" in the
//! lyrics holds the vowel onto a new pitch (melisma); releasing the sounding key while another is
//! down glides back to it; velocity sets the breath; the release sings the coda.
//!
//! Real time: once built, nothing here allocates or frees, so a plugin can call it from its audio
//! thread. Only [`syllables_from`] and building a [`Singer`] allocate; do those elsewhere and hand
//! the result to [`Singer::set_syllables`]. The browser has its own copy of this logic in
//! `src/ui/singing.ts`, which also keeps the piano roll.

use crate::anatomy::human::BodyMix;
use crate::control::score::{ControlKey, Gesture};
use crate::engine::Engine;
use crate::phonetics::Syllable;
use crate::phonetics::planner::EXHALE_LABEL;
use crate::phonetics::sing::{LiveNoteOn, LiveSyllable, MelismaOptions, plan_melisma_into, plan_note_off_into, plan_note_on_into};

/// Gestures planned on arrival start this far ahead of the voice clock (as the browser does).
const LEAD: f64 = 0.006;
/// Keys the singer tracks: one per MIDI note.
const MAX_KEYS: usize = 128;
/// Endings remembered, so a following note can silence their breath-out.
const MAX_TAILS: usize = 8;
/// Room for more gestures than a live note plans (18 segments at most).
const SCRATCH: usize = 256;

#[derive(Clone, Copy)]
struct Sounding {
    midi: u8,
    /// the syllable whose vowel is sounding (a melisma keeps its parent's, for the coda)
    syl: LiveSyllable,
    tag: f64,
}

/// Lyrics as a [`Singer`] holds them. Never empty: no words sing "ah". Allocates.
pub fn syllables_from(syllables: &[Syllable]) -> Vec<LiveSyllable> {
    if syllables.is_empty() {
        return vec![LiveSyllable::ah()];
    }
    syllables.iter().map(LiveSyllable::from).collect()
}

/// Breath level for a MIDI velocity (1 at the on-screen keys' default of 96).
fn breath_for(velocity: f64) -> f64 {
    0.62 + 0.4 * (velocity / 96.0).clamp(0.0, 1.0) + 0.12 * ((velocity - 96.0) / 31.0).max(0.0)
}

pub struct Singer {
    syllables: Vec<LiveSyllable>,
    cursor: usize,
    sung: Option<usize>,
    /// keys down, oldest first
    keys: Vec<u8>,
    sounding: Option<Sounding>,
    /// gesture tags: a note uses tag (articulation, breath) and tag + 1 (pitch, vibrato)
    next_tag: f64,
    /// endings (glide, coda) that may still be playing: tag, and tag + 1 for the breath-out
    tails: Vec<f64>,
    /// endings whose breath-out has not been dropped by a following note
    exhales_live: bool,
    scratch: Vec<Gesture>,
    pub body: BodyMix,
    /// vibrato depth on held vowels (cents)
    pub vibrato: f64,
    /// Lookahead (s; 0 = off, live playing): each note's vowel starts exactly this long after its
    /// note, its consonants as far ahead of that as they need, and its release, coda and pitch
    /// moves this long after theirs. A host told of the delay (latency) puts the vowels on the
    /// beat. Notes whose consonants need longer than this land their vowel late by the rest.
    pub delay: f64,
    /// With a lookahead: the last note's ending (release and coda) still to come, so a next note
    /// whose consonants start sooner can end it in time.
    ending: Option<Ending>,
    /// a second plan buffer (a re-planned coda while the next note's plan is in `scratch`)
    scratch2: Vec<Gesture>,
}

/// A released note whose ending (vowel release, then coda) lands later, at `at` (voice clock).
#[derive(Clone, Copy)]
struct Ending {
    syl: LiveSyllable,
    midi: u8,
    note_tag: f64,
    tail_tag: Option<f64>,
    at: f64,
}

impl Default for Singer {
    fn default() -> Self {
        Self::new()
    }
}

impl Singer {
    pub fn new() -> Singer {
        Singer {
            syllables: vec![LiveSyllable::ah()],
            cursor: 0,
            sung: None,
            keys: Vec::with_capacity(MAX_KEYS),
            sounding: None,
            next_tag: 2.0,
            tails: Vec::with_capacity(MAX_TAILS + 1),
            exhales_live: false,
            scratch: Vec::with_capacity(SCRATCH),
            body: BodyMix::MALE,
            vibrato: 35.0,
            delay: 0.0,
            ending: None,
            scratch2: Vec::with_capacity(SCRATCH),
        }
    }

    /// The syllable the next note sings.
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// The syllable being sung now.
    pub fn sung(&self) -> Option<usize> {
        self.sung
    }

    /// The MIDI note sounding now.
    pub fn sounding_note(&self) -> Option<u8> {
        self.sounding.as_ref().map(|s| s.midi)
    }

    /// Whether any key is down.
    pub fn any_key_down(&self) -> bool {
        !self.keys.is_empty()
    }

    /// The voice clock moved by `delta` (s): a new voice took over and its clock started elsewhere
    /// (MPC port: a body change keeps the notes sounding, their gestures carried across). The
    /// ending still to come is moved with it.
    pub fn rebase(&mut self, delta: f64) {
        if let Some(end) = self.ending.as_mut() {
            end.at += delta;
        }
    }

    /// New lyrics from [`syllables_from`]: the cursor goes back to the first syllable, a note
    /// still sounding keeps its own coda. Returns the old lyrics, for the caller to free
    /// somewhere it may. An empty `Vec` is ignored and handed back.
    pub fn set_syllables(&mut self, syllables: Vec<LiveSyllable>) -> Vec<LiveSyllable> {
        if syllables.is_empty() {
            return syllables;
        }
        self.cursor = 0;
        self.sung = None;
        core::mem::replace(&mut self.syllables, syllables)
    }

    /// Point the cursor at a syllable (clamped to the lyrics).
    pub fn set_cursor(&mut self, i: usize) {
        self.cursor = i.min(self.syllables.len() - 1);
    }

    /// Release a tag now, or `after` seconds from now (the lookahead).
    fn release_after(e: &mut Engine, tag: f64, after: f64) {
        if after > 0.0 {
            let t = e.clock() + after;
            e.release_at(tag, t);
        } else {
            e.release(tag);
        }
    }

    fn take_tag(&mut self) -> f64 {
        let t = self.next_tag;
        self.next_tag += 2.0;
        t
    }

    /// The syllable a melisma at index i continues.
    fn parent_of(&self, i: usize) -> LiveSyllable {
        self.syllables[..=i].iter().rev().find(|s| !s.melisma).copied().unwrap_or_else(LiveSyllable::ah)
    }

    fn start_note(&mut self, e: &mut Engine, syl: LiveSyllable, midi: u8, velocity: f64) {
        let tag = self.take_tag();
        let from = self.sounding.take();
        self.scratch.clear();
        let o = LiveNoteOn { body: self.body, vibrato: self.vibrato, tag, legato_from: from.map(|f| (f.syl, f.midi as f64)) };
        let vowel = plan_note_on_into(&syl, midi as f64, &o, &mut self.scratch);
        // with a lookahead, the note starts so its held vowel lands `delay` after now; the
        // previous note lets go as this one starts
        let start = if self.delay > 0.0 {
            (self.delay - vowel).max(LEAD)
        } else {
            LEAD
        };
        let after = start - LEAD;
        // with a lookahead, the last note's ending may still be ahead, after this note's first
        // consonant: its vowel lets go and its coda starts as this onset begins, the hand-over
        // live playing has (the coda overlapping the onset, as the gestures blend)
        // (live, a note-off and the next note-on at the same moment release at once and schedule
        // both plans at LEAD; here they share this note's lead, `start`, and release at `after`)
        if let Some(end) = self.ending.take() {
            let let_go = e.clock() + after;
            if end.at > let_go {
                self.scratch2.clear();
                if end.tail_tag.is_some() {
                    plan_note_off_into(&end.syl, end.midi as f64, self.body, &mut self.scratch2);
                }
                e.release_at(end.note_tag, let_go);
                e.release_at(end.note_tag + 1.0, let_go);
                if let Some(tt) = end.tail_tag {
                    // the coda planned for later goes (it has not started), and comes at let_go
                    e.release(tt);
                    e.release(tt + 1.0);
                    self.tails.retain(|&t| t != tt);
                    if !self.scratch2.is_empty() {
                        let tag = self.take_tag();
                        for g in self.scratch2.iter_mut() {
                            g.tag = Some(if g.label.is_some_and(|l| l.as_str() == EXHALE_LABEL) { tag + 1.0 } else { tag });
                        }
                        e.schedule(&self.scratch2, start, false);
                        self.tails.push(tag);
                        if self.tails.len() > MAX_TAILS {
                            self.tails.remove(0);
                        }
                        self.exhales_live = true;
                    }
                }
            }
        }
        // earlier codas may finish, but their breath-out must not open the folds on this onset
        if self.exhales_live {
            for i in 0..self.tails.len() {
                Self::release_after(e, self.tails[i] + 1.0, after);
            }
        }
        self.exhales_live = false;
        if let Some(f) = &from {
            Self::release_after(e, f.tag, after);
            Self::release_after(e, f.tag + 1.0, after);
        }
        let breath = breath_for(velocity);
        for g in self.scratch.iter_mut() {
            if let Some(b) = g.targets.get(ControlKey::BREATH) {
                g.targets.set(ControlKey::BREATH, b * breath);
            }
        }
        e.schedule(&self.scratch, start, false);
        self.sounding = Some(Sounding { midi, syl, tag });
    }

    /// The held vowel moves to a new pitch (melisma, or back to a key still down).
    fn glide(&mut self, e: &mut Engine, midi: u8) {
        let delay = self.delay;
        let Some(s) = self.sounding.as_mut() else { return };
        Self::release_after(e, s.tag + 1.0, delay);
        s.midi = midi;
        let tag = s.tag;
        self.scratch.clear();
        plan_melisma_into(midi as f64, &MelismaOptions { vibrato: self.vibrato, tag }, &mut self.scratch);
        e.schedule(&self.scratch, delay + LEAD, false);
    }

    /// A key went down. `velocity` in MIDI units (0–127).
    pub fn note_on(&mut self, e: &mut Engine, midi: u8, velocity: f64) {
        self.keys.retain(|&k| k != midi);
        self.keys.push(midi);
        let i = self.cursor % self.syllables.len();
        let syl = self.syllables[i];
        if syl.melisma && self.sounding.is_some() {
            self.glide(e, midi);
        } else if syl.melisma {
            // a melisma with nothing held: sing its vowel again, without the onset
            let parent = LiveSyllable { onset: Default::default(), ..self.parent_of(i) };
            self.start_note(e, parent, midi, velocity);
        } else {
            self.start_note(e, syl, midi, velocity);
        }
        self.sung = Some(i);
        self.cursor = (i + 1) % self.syllables.len();
    }

    /// A key went up.
    pub fn note_off(&mut self, e: &mut Engine, midi: u8) {
        self.keys.retain(|&k| k != midi);
        let Some(s) = self.sounding else { return };
        if s.midi != midi {
            return;
        }
        if let Some(&k) = self.keys.last() {
            self.glide(e, k);
            return;
        }
        self.sounding = None;
        Self::release_after(e, s.tag, self.delay);
        Self::release_after(e, s.tag + 1.0, self.delay);
        self.sung = None;
        // with a lookahead the ending is still ahead: a next note may need to end it sooner
        self.ending = (self.delay > 0.0).then(|| Ending { syl: s.syl, midi, note_tag: s.tag, tail_tag: None, at: e.clock() + self.delay });
        // a melisma comes next: this vowel carries on there, and the coda waits for the chain's end
        if self.syllables.get(self.cursor).is_some_and(|n| n.melisma) {
            return;
        }
        self.scratch.clear();
        plan_note_off_into(&s.syl, midi as f64, self.body, &mut self.scratch);
        if self.scratch.is_empty() {
            return;
        }
        let tag = self.take_tag();
        for g in self.scratch.iter_mut() {
            g.tag = Some(if g.label.is_some_and(|l| l.as_str() == EXHALE_LABEL) { tag + 1.0 } else { tag });
        }
        e.schedule(&self.scratch, self.delay + LEAD, false);
        if let Some(end) = self.ending.as_mut() {
            end.tail_tag = Some(tag);
        }
        self.tails.push(tag);
        if self.tails.len() > MAX_TAILS {
            self.tails.remove(0); // long finished by now
        }
        self.exhales_live = true;
    }

    /// Stop everything sung (transport stop, all-notes-off, reset). The cursor stays.
    pub fn stop_all(&mut self, e: &mut Engine) {
        self.ending = None;
        if let Some(s) = self.sounding.take() {
            e.release(s.tag);
            e.release(s.tag + 1.0);
        }
        for t in &self.tails {
            e.release(*t);
            e.release(t + 1.0);
        }
        self.tails.clear();
        self.exhales_live = false;
        self.keys.clear();
        self.sung = None;
    }
}
