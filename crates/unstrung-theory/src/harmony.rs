use std::collections::BTreeMap;

use unstrung_protocol::{
    BranchKind, BranchLeftEvent, BranchRightEvent, BranchSet, ChordSpec, InstrumentCategory,
    MeasureBranch, MeasureScore, OrchestraHints,
};

use crate::error::TheoryError;

/// Major diatonic pitch-class offsets relative to tonic.
pub const MAJOR_SCALE_INTERVALS: [u8; 7] = [0, 2, 4, 5, 7, 9, 11];
/// Natural minor diatonic pitch-class offsets relative to tonic.
pub const NATURAL_MINOR_SCALE_INTERVALS: [u8; 7] = [0, 2, 3, 5, 7, 8, 10];
/// Harmonic minor pitch-class offsets relative to tonic.
pub const HARMONIC_MINOR_SCALE_INTERVALS: [u8; 7] = [0, 2, 3, 5, 7, 8, 11];
/// Major pentatonic pitch-class offsets relative to tonic.
pub const PENTATONIC_MAJOR_INTERVALS: [u8; 5] = [0, 2, 4, 7, 9];
/// Minor pentatonic pitch-class offsets relative to tonic.
pub const PENTATONIC_MINOR_INTERVALS: [u8; 5] = [0, 3, 5, 7, 10];

const PC_NAMES_FLAT: [&str; 12] = [
    "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B",
];

/// Returns canonical note name for a pitch class `0..=11`.
pub fn pitch_class_name(pc: u8) -> &'static str {
    PC_NAMES_FLAT[(pc % 12) as usize]
}

/// Returns the 7 diatonic pitch classes `(0..12)` for `(home_tonic_pc, is_minor)`.
pub fn scale_pitch_classes(home_tonic_pc: u8, is_minor: bool) -> [u8; 7] {
    let tonic = home_tonic_pc % 12;
    let template = if is_minor {
        &NATURAL_MINOR_SCALE_INTERVALS
    } else {
        &MAJOR_SCALE_INTERVALS
    };
    let mut out = [0u8; 7];
    for (i, &interval) in template.iter().enumerate() {
        out[i] = (tonic + interval) % 12;
    }
    out
}

/// Returns piano-playable open left-hand voicing intervals (in semitones above chord root)
/// for a chord quality string (case-insensitive).
pub fn chord_intervals(quality: &str) -> &'static [i8] {
    match quality.trim().to_ascii_lowercase().as_str() {
        "min" | "m" | "minor" => &[0, 7, 12, 15, 19],
        "maj7" | "major7" => &[0, 7, 11, 16, 19],
        "min7" | "m7" | "minor7" => &[0, 7, 10, 15, 19],
        "dom7" | "7" => &[0, 7, 10, 16, 19],
        "dom7sus4" | "7sus4" => &[0, 7, 10, 17, 19],
        "m6" | "min6" => &[0, 7, 9, 15, 19],
        "maj6" | "6" => &[0, 7, 9, 16, 19],
        "dim" => &[0, 6, 12, 15],
        "dim7" => &[0, 6, 9, 15],
        "m7b5" | "half_dim7" | "ø7" => &[0, 6, 10, 15],
        "aug" | "+" => &[0, 8, 12, 16],
        "sus2" => &[0, 7, 14, 19],
        "sus4" | "sus" => &[0, 7, 12, 17],
        "add9" => &[0, 7, 12, 14, 16],
        "minadd9" | "madd9" => &[0, 7, 12, 14, 15],
        "maj9" => &[0, 7, 11, 14, 16],
        "min9" | "m9" => &[0, 7, 10, 14, 15],
        "dom9" | "9" => &[0, 7, 10, 14, 16],
        "min_maj7" | "mmaj7" => &[0, 7, 11, 15, 19],
        "power" | "5" => &[0, 7, 12],
        _ => &[0, 7, 12, 16, 19],
    }
}

/// Returns compact pitch-class intervals (`0..12`) defining a chord quality.
pub fn chord_pc_intervals(quality: &str) -> &'static [u8] {
    match quality.trim().to_ascii_lowercase().as_str() {
        "min" | "m" | "minor" => &[0, 3, 7],
        "maj7" | "major7" => &[0, 4, 7, 11],
        "min7" | "m7" | "minor7" => &[0, 3, 7, 10],
        "dom7" | "7" => &[0, 4, 7, 10],
        "dom7sus4" | "7sus4" => &[0, 5, 7, 10],
        "m6" | "min6" => &[0, 3, 7, 9],
        "maj6" | "6" => &[0, 4, 7, 9],
        "dim" => &[0, 3, 6],
        "dim7" => &[0, 3, 6, 9],
        "m7b5" | "half_dim7" | "ø7" => &[0, 3, 6, 10],
        "aug" | "+" => &[0, 4, 8],
        "sus2" => &[0, 2, 7],
        "sus4" | "sus" => &[0, 5, 7],
        "add9" => &[0, 2, 4, 7],
        "minadd9" | "madd9" => &[0, 2, 3, 7],
        "maj9" => &[0, 2, 4, 7, 11],
        "min9" | "m9" => &[0, 2, 3, 7, 10],
        "dom9" | "9" => &[0, 2, 4, 7, 10],
        "min_maj7" | "mmaj7" => &[0, 3, 7, 11],
        "power" | "5" => &[0, 7],
        _ => &[0, 4, 7],
    }
}

/// Computes absolute pitch classes for a `ChordSpec` relative to `home_tonic_pc`.
pub fn chord_pitch_classes(home_tonic_pc: u8, chord: &ChordSpec) -> Vec<u8> {
    let root_pc = (home_tonic_pc + chord.root_rel_pc) % 12;
    let mut pcs: Vec<u8> = chord_pc_intervals(&chord.quality)
        .iter()
        .map(|&iv| (root_pc + iv) % 12)
        .collect();
    if let Some(bass) = chord.bass_rel_pc {
        let bass_pc = (home_tonic_pc + bass) % 12;
        if !pcs.contains(&bass_pc) {
            pcs.push(bass_pc);
        }
    }
    pcs
}

/// Returns true if `midi` belongs to the diatonic scale of `(home_tonic_pc, is_minor)`.
pub fn is_note_in_key(midi: u8, home_tonic_pc: u8, is_minor: bool) -> bool {
    let pc = midi % 12;
    scale_pitch_classes(home_tonic_pc, is_minor).contains(&pc)
}

/// Computes the legal pitch-class set for a musical context.
///
/// When `chord` is `None` or `chord.is_borrowed == false`, the legal pitch-class set is strictly
/// the diatonic key `(home_tonic_pc, is_minor)`, guaranteeing 0 out-of-key wrong notes.
/// When `chord` is explicitly marked `is_borrowed == true`, its chord tones are also legal.
pub fn legal_pitch_classes(
    home_tonic_pc: u8,
    is_minor: bool,
    chord: Option<&ChordSpec>,
) -> Vec<u8> {
    let mut pcs = scale_pitch_classes(home_tonic_pc, is_minor).to_vec();
    if let Some(c) = chord
        && c.is_borrowed
    {
        for pc in chord_pitch_classes(home_tonic_pc, c) {
            if !pcs.contains(&pc) {
                pcs.push(pc);
            }
        }
    }
    pcs
}

/// Snaps a single MIDI note to the nearest legal pitch class within `[min_midi, max_midi]`.
/// Returns `(snapped_midi, was_repaired)`.
pub fn snap_midi_to_legal(
    midi: u8,
    legal_pcs: &[u8],
    preferred_chord_pcs: &[u8],
    min_midi: u8,
    max_midi: u8,
) -> (u8, bool) {
    let lo = min_midi.min(max_midi).min(127);
    let hi = max_midi.max(min_midi).min(127);
    let clamped = midi.clamp(lo, hi);

    if legal_pcs.is_empty() {
        return (clamped, clamped != midi);
    }
    let cur_pc = clamped % 12;
    if legal_pcs.contains(&cur_pc) {
        return (clamped, clamped != midi);
    }

    let mut best_note = clamped;
    let mut best_score = i32::MAX;

    for cand in lo..=hi {
        let pc = cand % 12;
        if !legal_pcs.contains(&pc) {
            continue;
        }
        let dist = (cand as i32 - clamped as i32).abs();
        let chord_bonus = if preferred_chord_pcs.contains(&pc) {
            0
        } else {
            1
        };
        let score = dist * 4 + chord_bonus;
        if score < best_score {
            best_score = score;
            best_note = cand;
        }
    }

    (best_note, best_note != midi)
}

/// Projects all notes in `notes` onto the legal harmony/key set within `[min_midi, max_midi]`.
/// Returns the number of notes repaired.
pub fn project_notes_to_key(
    notes: &mut [u8],
    home_tonic_pc: u8,
    is_minor: bool,
    chord: Option<&ChordSpec>,
    min_midi: u8,
    max_midi: u8,
) -> u32 {
    let legal = legal_pitch_classes(home_tonic_pc, is_minor, chord);
    let preferred = chord
        .map(|c| chord_pitch_classes(home_tonic_pc, c))
        .unwrap_or_default();
    let mut repaired = 0u32;
    for note in notes.iter_mut() {
        let (snapped, changed) = snap_midi_to_legal(*note, &legal, &preferred, min_midi, max_midi);
        if changed {
            *note = snapped;
            repaired += 1;
        }
    }
    repaired
}

/// Projects every left-hand, right-hand, and ornament note in `branch` onto legal harmony/scale
/// tones, guaranteeing zero out-of-key wrong notes and valid piano bounds (`21..=108`).
/// Returns the total count of repaired notes.
pub fn project_to_legal_harmony(
    branch: &mut MeasureBranch,
    home_tonic_pc: u8,
    is_minor: bool,
    chord: Option<&ChordSpec>,
) -> u32 {
    let legal = legal_pitch_classes(home_tonic_pc, is_minor, chord);
    let preferred = chord
        .map(|c| chord_pitch_classes(home_tonic_pc, c))
        .unwrap_or_default();

    let mut repaired = 0u32;

    for ev in &mut branch.left_events {
        for n in &mut ev.notes {
            let (snapped, changed) = snap_midi_to_legal(*n, &legal, &preferred, 21, 96);
            if changed {
                *n = snapped;
                repaired += 1;
            }
        }
        dedup_sorted_notes(&mut ev.notes, &mut ev.velocities);
    }

    for ev in &mut branch.right_events {
        for n in &mut ev.notes {
            let (snapped, changed) = snap_midi_to_legal(*n, &legal, &preferred, 21, 108);
            if changed {
                *n = snapped;
                repaired += 1;
            }
        }
        dedup_sorted_notes(&mut ev.notes, &mut ev.velocities);

        for o in &mut ev.ornament_notes {
            let (snapped, changed) = snap_midi_to_legal(*o, &legal, &preferred, 21, 108);
            if changed {
                *o = snapped;
                repaired += 1;
            }
        }
    }

    repaired
}

fn dedup_sorted_notes(notes: &mut Vec<u8>, velocities: &mut Vec<u8>) {
    if notes.is_empty() {
        return;
    }
    let mut pairs: Vec<(u8, u8)> = notes
        .iter()
        .enumerate()
        .map(|(i, &m)| (m, velocities.get(i).copied().unwrap_or(76)))
        .collect();
    pairs.sort_by_key(|p| p.0);
    pairs.dedup_by_key(|p| p.0);

    notes.clear();
    let had_vels = !velocities.is_empty();
    if had_vels {
        velocities.clear();
    }
    for (m, v) in pairs {
        notes.push(m);
        if had_vels {
            velocities.push(v);
        }
    }
}

/// Formats a `ChordSpec` in `home_tonic_pc` as a standard chord symbol (e.g. `"Cmaj7"`, `"G/B"`).
pub fn format_chord_symbol(home_tonic_pc: u8, chord: &ChordSpec) -> String {
    let root_pc = (home_tonic_pc + chord.root_rel_pc) % 12;
    let root_name = pitch_class_name(root_pc);
    let quality_lower = chord.quality.trim().to_ascii_lowercase();
    let q_suffix = match quality_lower.as_str() {
        "maj" | "" => "",
        "min" | "m" => "m",
        "min7" | "m7" => "m7",
        "maj7" => "maj7",
        "dom7" | "7" => "7",
        "dom7sus4" | "7sus4" => "7sus4",
        "m6" => "m6",
        "maj6" | "6" => "6",
        "dim" => "dim",
        "dim7" => "dim7",
        "m7b5" | "half_dim7" => "m7b5",
        "aug" => "aug",
        "sus2" => "sus2",
        "sus4" => "sus4",
        "add9" => "add9",
        "maj9" => "maj9",
        "min9" | "m9" => "m9",
        "dom9" | "9" => "9",
        other => other,
    };
    if let Some(bass_rel) = chord.bass_rel_pc {
        let bass_pc = (home_tonic_pc + bass_rel) % 12;
        format!("{root_name}{q_suffix}/{}", pitch_class_name(bass_pc))
    } else {
        format!("{root_name}{q_suffix}")
    }
}

/// Parses a chord symbol (`"Am7"`, `"Fmaj7"`, `"G/B"`) or Roman numeral (`"I"`, `"vi7"`, `"IVmaj7"`,
/// `"V7/3"`, `"bVImaj7"`) into a `ChordSpec` relative to `(home_tonic_pc, is_minor)`.
pub fn parse_chord_symbol(
    symbol: &str,
    home_tonic_pc: u8,
    is_minor: bool,
) -> Result<ChordSpec, TheoryError> {
    let trimmed = symbol.trim();
    if trimmed.is_empty() {
        return Err(TheoryError::InvalidHarmony("empty chord symbol".to_string()));
    }

    let (main_part, slash_part) = match trimmed.split_once('/') {
        Some((left, right)) => (left.trim(), Some(right.trim())),
        None => (trimmed, None),
    };

    if let Some(roman_spec) = try_parse_roman(main_part, slash_part, trimmed, is_minor) {
        return Ok(roman_spec);
    }

    let (root_pc, rest) = parse_note_name_prefix(main_part).ok_or_else(|| {
        TheoryError::InvalidHarmony(format!("unrecognized chord symbol '{symbol}'"))
    })?;

    let root_rel_pc = (root_pc + 12 - (home_tonic_pc % 12)) % 12;
    let quality = normalize_quality_token(rest);
    let bass_rel_pc = match slash_part {
        Some(bass_str) => {
            let (bpc, rem) = parse_note_name_prefix(bass_str).ok_or_else(|| {
                TheoryError::InvalidHarmony(format!("invalid slash bass '{bass_str}' in '{symbol}'"))
            })?;
            if !rem.is_empty() {
                return Err(TheoryError::InvalidHarmony(format!(
                    "unexpected trailing characters '{rem}' in slash bass of '{symbol}'"
                )));
            }
            Some((bpc + 12 - (home_tonic_pc % 12)) % 12)
        }
        None => None,
    };

    let scale = scale_pitch_classes(home_tonic_pc, is_minor);
    let chord_tones = chord_pc_intervals(&quality);
    let is_borrowed = chord_tones
        .iter()
        .any(|&iv| !scale.contains(&((root_pc + iv) % 12)));

    let tension = match quality.as_str() {
        "dom7" | "dim7" | "m7b5" => 0.72,
        "maj7" | "min7" | "add9" | "sus4" => 0.36,
        _ if root_rel_pc == 7 => 0.62,
        _ if root_rel_pc == 0 => 0.15,
        _ => 0.42,
    };

    Ok(ChordSpec {
        root_rel_pc,
        quality,
        bass_rel_pc,
        roman: trimmed.to_string(),
        is_borrowed,
        tension,
        tension_phase: if root_rel_pc == 0 {
            "home".to_string()
        } else if root_rel_pc == 7 {
            "critical".to_string()
        } else {
            "departing".to_string()
        },
    })
}

fn parse_note_name_prefix(s: &str) -> Option<(u8, &str)> {
    let mut chars = s.chars();
    let letter = chars.next()?;
    let base: u8 = match letter.to_ascii_uppercase() {
        'C' => 0,
        'D' => 2,
        'E' => 4,
        'F' => 5,
        'G' => 7,
        'A' => 9,
        'B' => 11,
        _ => return None,
    };
    let rest = chars.as_str();
    if let Some(after) = rest.strip_prefix('#').or_else(|| rest.strip_prefix('♯')) {
        Some(((base + 1) % 12, after))
    } else if let Some(after) = rest.strip_prefix('b').or_else(|| rest.strip_prefix('♭')) {
        Some(((base + 11) % 12, after))
    } else {
        Some((base, rest))
    }
}

fn normalize_quality_token(tok: &str) -> String {
    match tok.trim() {
        "" | "maj" | "M" => "maj".to_string(),
        "m" | "min" | "-" => "min".to_string(),
        "maj7" | "M7" | "Δ7" => "maj7".to_string(),
        "m7" | "min7" | "-7" => "min7".to_string(),
        "7" | "dom7" => "dom7".to_string(),
        "7sus4" | "dom7sus4" => "dom7sus4".to_string(),
        "m6" | "min6" => "m6".to_string(),
        "6" | "maj6" => "maj6".to_string(),
        "dim" | "o" => "dim".to_string(),
        "dim7" | "o7" => "dim7".to_string(),
        "m7b5" | "ø7" | "half_dim7" => "m7b5".to_string(),
        "aug" | "+" => "aug".to_string(),
        "sus2" => "sus2".to_string(),
        "sus4" | "sus" => "sus4".to_string(),
        "add9" => "add9".to_string(),
        "madd9" | "minadd9" => "minadd9".to_string(),
        "maj9" | "M9" => "maj9".to_string(),
        "m9" | "min9" => "min9".to_string(),
        "9" | "dom9" => "dom9".to_string(),
        "mMaj7" | "min_maj7" => "min_maj7".to_string(),
        "5" | "power" => "power".to_string(),
        other => other.to_ascii_lowercase(),
    }
}

fn try_parse_roman(
    main_part: &str,
    slash_part: Option<&str>,
    full_label: &str,
    is_minor: bool,
) -> Option<ChordSpec> {
    let mut s = main_part;
    let mut accidental: i8 = 0;
    if let Some(rest) = s.strip_prefix('♭').or_else(|| s.strip_prefix('b')) {
        accidental = -1;
        s = rest;
    } else if let Some(rest) = s.strip_prefix('♯').or_else(|| s.strip_prefix('#')) {
        accidental = 1;
        s = rest;
    }

    let numerals = [
        ("VII", 7u8, false),
        ("vii", 7, true),
        ("III", 3, false),
        ("iii", 3, true),
        ("VI", 6, false),
        ("vi", 6, true),
        ("IV", 4, false),
        ("iv", 4, true),
        ("II", 2, false),
        ("ii", 2, true),
        ("V", 5, false),
        ("v", 5, true),
        ("I", 1, false),
        ("i", 1, true),
    ];

    let (degree, is_lower, qual_tail) = numerals
        .iter()
        .find_map(|&(pat, deg, low)| s.strip_prefix(pat).map(|rest| (deg, low, rest)))?;

    let scale_ref = if is_minor {
        &NATURAL_MINOR_SCALE_INTERVALS
    } else {
        &MAJOR_SCALE_INTERVALS
    };
    let base_rel = scale_ref[(degree - 1) as usize] as i8;
    let root_rel_pc = ((base_rel + accidental + 12) % 12) as u8;

    let quality = if qual_tail.is_empty() {
        if is_lower { "min".to_string() } else { "maj".to_string() }
    } else if qual_tail == "7" {
        if is_lower {
            "min7".to_string()
        } else if degree == 5 {
            "dom7".to_string()
        } else {
            "maj7".to_string()
        }
    } else if is_lower && qual_tail.starts_with('6') {
        "m6".to_string()
    } else if is_lower && !qual_tail.starts_with('m') && !qual_tail.starts_with('o') && !qual_tail.starts_with("dim") {
        normalize_quality_token(&format!("m{qual_tail}"))
    } else {
        normalize_quality_token(qual_tail)
    };

    let bass_rel_pc = slash_part.and_then(|sl| {
        match sl {
            "3" => {
                let third = if quality.starts_with("min") || quality.starts_with("m") && !quality.starts_with("maj") || quality.starts_with("dim") {
                    3
                } else {
                    4
                };
                Some((root_rel_pc + third) % 12)
            }
            "5" => Some((root_rel_pc + 7) % 12),
            "7" => Some((root_rel_pc + 10) % 12),
            _ => None,
        }
    });

    let scale_pcs = scale_pitch_classes(0, is_minor);
    let is_borrowed = accidental != 0
        || chord_pc_intervals(&quality)
            .iter()
            .any(|&iv| !scale_pcs.contains(&((root_rel_pc + iv) % 12)));

    Some(ChordSpec {
        root_rel_pc,
        quality,
        bass_rel_pc,
        roman: full_label.to_string(),
        is_borrowed,
        tension: if degree == 5 { 0.72 } else if degree == 1 { 0.16 } else { 0.42 },
        tension_phase: if degree == 1 {
            "home".to_string()
        } else if degree == 5 {
            "critical".to_string()
        } else {
            "departing".to_string()
        },
    })
}

/// Identifies the closest `(root_rel_pc, quality, bass_rel_pc)` from a slice of MIDI notes.
pub fn identify_chord_from_midis(
    midis: &[u8],
    home_tonic_pc: u8,
    is_minor: bool,
) -> ChordSpec {
    if midis.is_empty() {
        return ChordSpec {
            root_rel_pc: 0,
            quality: if is_minor { "min".to_string() } else { "maj".to_string() },
            bass_rel_pc: None,
            roman: if is_minor { "i".to_string() } else { "I".to_string() },
            is_borrowed: false,
            tension: 0.16,
            tension_phase: "home".to_string(),
        };
    }

    let tonic = home_tonic_pc % 12;
    let lowest = *midis.iter().min().unwrap_or(&48);
    let bass_pc = lowest % 12;
    let mut unique_pcs: Vec<u8> = midis.iter().map(|m| m % 12).collect();
    unique_pcs.sort_unstable();
    unique_pcs.dedup();

    let candidates = [
        ("maj", &[0u8, 4, 7][..]),
        ("min", &[0, 3, 7]),
        ("maj7", &[0, 4, 7, 11]),
        ("min7", &[0, 3, 7, 10]),
        ("dom7", &[0, 4, 7, 10]),
        ("dim", &[0, 3, 6]),
        ("dim7", &[0, 3, 6, 9]),
        ("sus4", &[0, 5, 7]),
        ("sus2", &[0, 2, 7]),
    ];

    let mut best_root_pc = bass_pc;
    let mut best_quality = if is_minor { "min" } else { "maj" };
    let mut best_score = i32::MIN;

    for &root in &unique_pcs {
        for &(qual, tpl) in &candidates {
            let tpl_pcs: Vec<u8> = tpl.iter().map(|&iv| (root + iv) % 12).collect();
            let hits = unique_pcs.iter().filter(|pc| tpl_pcs.contains(pc)).count() as i32;
            let misses = tpl_pcs.iter().filter(|pc| !unique_pcs.contains(pc)).count() as i32;
            let extras = unique_pcs.iter().filter(|pc| !tpl_pcs.contains(pc)).count() as i32;
            let bass_bonus = if root == bass_pc { 2 } else { 0 };
            let score = hits * 5 - misses * 2 - extras * 3 + bass_bonus;
            if score > best_score {
                best_score = score;
                best_root_pc = root;
                best_quality = qual;
            }
        }
    }

    let root_rel_pc = (best_root_pc + 12 - tonic) % 12;
    let bass_rel_pc = if bass_pc != best_root_pc {
        Some((bass_pc + 12 - tonic) % 12)
    } else {
        None
    };

    let scale = scale_pitch_classes(tonic, is_minor);
    let is_borrowed = !scale.contains(&best_root_pc)
        || chord_pc_intervals(best_quality)
            .iter()
            .any(|&iv| !scale.contains(&((best_root_pc + iv) % 12)));

    let mut spec = ChordSpec {
        root_rel_pc,
        quality: best_quality.to_string(),
        bass_rel_pc,
        roman: String::new(),
        is_borrowed,
        tension: if root_rel_pc == 7 { 0.65 } else if root_rel_pc == 0 { 0.16 } else { 0.40 },
        tension_phase: if root_rel_pc == 0 {
            "home".to_string()
        } else if root_rel_pc == 7 {
            "critical".to_string()
        } else {
            "departing".to_string()
        },
    };
    spec.roman = format_chord_symbol(tonic, &spec);
    spec
}

/// Generates all 7 deterministic theory-derived voicing branches for a `MeasureScore`.
///
/// Explicitly marked as pure deterministic music theory (`[Deterministic Theory]`) and never
/// masquerades as generative AI/LLM output.
pub fn generate_deterministic_branches(
    measure: &MeasureScore,
    home_tonic_pc: u8,
    is_minor: bool,
) -> BranchSet {
    let std_branch = synthesize_standard_branch(measure, home_tonic_pc, is_minor);
    let primary_chord = measure.chords.first().map(|c| &c.chord);

    let mut out: BranchSet = BTreeMap::new();
    for kind in BranchKind::ALL {
        let derived = if kind == BranchKind::Standard {
            std_branch.clone()
        } else {
            derive_deterministic_branch(&std_branch, kind, home_tonic_pc, is_minor, primary_chord)
        };
        out.insert(kind, derived);
    }
    out
}

/// Builds the deterministic `Standard` branch from a `MeasureScore`, preserving polyphony on
/// simultaneous melody beats and bass voicings.
pub fn synthesize_standard_branch(
    measure: &MeasureScore,
    home_tonic_pc: u8,
    is_minor: bool,
) -> MeasureBranch {
    let tonic = home_tonic_pc % 12;
    let mut left_events = Vec::new();

    if measure.chords.is_empty() {
        let root_midi = 48 + tonic;
        let q = if is_minor { "min" } else { "maj" };
        let notes: Vec<u8> = chord_intervals(q)
            .iter()
            .map(|&iv| (root_midi as i16 + iv as i16).clamp(24, 72) as u8)
            .collect();
        let vels = vec![70u8; notes.len()];
        left_events.push(BranchLeftEvent {
            beat: 0.0,
            notes,
            velocities: vels,
            duration_beats: measure.beats_per_measure.max(1.0),
            arpeggio_spread_ms: 25.0,
            pedal_depth: 0.72,
            channel: 0,
        });
    } else {
        for c in &measure.chords {
            let root_midi = 48 + ((tonic + c.chord.root_rel_pc) % 12);
            let mut notes: Vec<u8> = chord_intervals(&c.chord.quality)
                .iter()
                .map(|&iv| (root_midi as i16 + iv as i16).clamp(24, 72) as u8)
                .collect();

            if let Some(bass_rel) = c.chord.bass_rel_pc {
                let bass_pc = (tonic + bass_rel) % 12;
                let mut bass_midi = 36 + bass_pc;
                while bass_midi + 12 < notes.first().copied().unwrap_or(48) {
                    bass_midi += 12;
                }
                if bass_midi < 24 {
                    bass_midi += 12;
                }
                notes.retain(|&n| n != bass_midi);
                notes.insert(0, bass_midi);
                notes.sort_unstable();
            }

            let base_vel = (c.dynamics.clamp(0.15, 1.0) * 108.0).round() as u8;
            let velocities: Vec<u8> = notes
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    if i == 0 {
                        base_vel
                    } else {
                        base_vel.saturating_sub(6)
                    }
                })
                .collect();

            let spread_ms = match c.arp_style.as_str() {
                "baroque_wave" => 18.0,
                "raindrop_wave" => 22.0,
                "nocturne_sweep" => 30.0,
                _ => 25.0,
            };

            left_events.push(BranchLeftEvent {
                beat: c.beat,
                notes,
                velocities,
                duration_beats: c.duration.max(0.25),
                arpeggio_spread_ms: spread_ms,
                pedal_depth: c.pedal_depth.clamp(0.0, 1.0),
                channel: c.channel.min(15),
            });
        }
    }

    // Group simultaneous melody notes (within 0.02 beats) on the same channel so polyphonic
    // intervals/octaves stay together while distinct instruments keep their own channels.
    let mut sorted_melody = measure.melody.clone();
    sorted_melody.sort_by(|a, b| {
        a.beat
            .partial_cmp(&b.beat)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.channel.min(15).cmp(&b.channel.min(15)))
            .then(a.rel_semitone.cmp(&b.rel_semitone))
            .then(a.midi_override.cmp(&b.midi_override))
    });

    let mut right_events: Vec<BranchRightEvent> = Vec::new();
    for note in &sorted_melody {
        let ch = note.channel.min(15);
        let midi = note
            .midi_override
            .unwrap_or_else(|| (72 + tonic as i16 + note.rel_semitone).clamp(21, 108) as u8);
        let vel = note.velocity.clamp(16, 127);

        if let Some(existing) = right_events
            .iter_mut()
            .rev()
            .take_while(|ev| (ev.beat - note.beat).abs() <= 0.02)
            .find(|ev| ev.channel == ch)
        {
            if !existing.notes.contains(&midi) {
                existing.notes.push(midi);
                existing.velocities.push(vel);
            }
            existing.duration_beats = existing.duration_beats.max(note.duration.max(0.125));
            continue;
        }

        right_events.push(BranchRightEvent {
            beat: note.beat,
            notes: vec![midi],
            velocities: vec![vel],
            duration_beats: note.duration.max(0.125),
            articulation: if note.articulation.is_empty() {
                "legato".to_string()
            } else {
                note.articulation.clone()
            },
            ornament_notes: Vec::new(),
            channel: ch,
        });
    }

    let chord_symbol = measure
        .chords
        .first()
        .map(|c| format_chord_symbol(tonic, &c.chord))
        .unwrap_or_else(|| pitch_class_name(tonic).to_string());

    MeasureBranch {
        chord_symbol,
        harmony_note: "[Deterministic Theory] Standard score voicing".to_string(),
        left_events,
        right_events,
        orchestra_hints: OrchestraHints::default(),
    }
}

/// Derives a deterministic stylistic variation branch from a `Standard` `MeasureBranch` while
/// projecting modified pitches onto legal harmony tones (0 out-of-key wrong notes).
pub fn derive_deterministic_branch(
    standard: &MeasureBranch,
    kind: BranchKind,
    home_tonic_pc: u8,
    is_minor: bool,
    chord: Option<&ChordSpec>,
) -> MeasureBranch {
    let tonic = home_tonic_pc % 12;
    let mut out = match kind {
        BranchKind::Standard => {
            let mut b = standard.clone();
            b.harmony_note = "[Deterministic Theory] Standard score voicing".to_string();
            b
        }
        BranchKind::Sparse => {
            let left_events = standard
                .left_events
                .iter()
                .map(|ev| {
                    let mut notes = Vec::new();
                    let mut vels = Vec::new();
                    if let Some(&n0) = ev.notes.first() {
                        notes.push(n0);
                        vels.push(ev.velocities.first().copied().unwrap_or(68).saturating_sub(6));
                    }
                    if let Some(&n1) = ev.notes.get(1) {
                        notes.push(n1);
                        vels.push(ev.velocities.get(1).copied().unwrap_or(62).saturating_sub(6));
                    }
                    BranchLeftEvent {
                        beat: ev.beat,
                        notes,
                        velocities: vels,
                        duration_beats: ev.duration_beats,
                        arpeggio_spread_ms: 18.0,
                        pedal_depth: (ev.pedal_depth * 0.65).clamp(0.25, 0.55),
                        channel: ev.channel,
                    }
                })
                .collect();

            let right_events = standard
                .right_events
                .iter()
                .map(|ev| {
                    let top_idx = ev
                        .notes
                        .iter()
                        .enumerate()
                        .max_by_key(|&(_, &m)| m)
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    let top_note = ev.notes.get(top_idx).copied();
                    let top_vel = ev.velocities.get(top_idx).copied().unwrap_or(72);
                    BranchRightEvent {
                        beat: ev.beat,
                        notes: top_note.into_iter().collect(),
                        velocities: top_note.map(|_| top_vel).into_iter().collect(),
                        duration_beats: ev.duration_beats,
                        articulation: "legato".to_string(),
                        ornament_notes: Vec::new(),
                        channel: ev.channel,
                    }
                })
                .collect();

            MeasureBranch {
                chord_symbol: standard.chord_symbol.clone(),
                harmony_note: "[Deterministic Theory] Sparse two-voice transparent voicing"
                    .to_string(),
                left_events,
                right_events,
                orchestra_hints: OrchestraHints {
                    strings_gain: 0.10,
                    erhu_gain: 0.0,
                    guzheng_gain: 0.0,
                    clarinet_gain: 0.0,
                },
            }
        }
        BranchKind::Virtuoso => {
            let left_events = standard
                .left_events
                .iter()
                .map(|ev| {
                    let mut notes = ev.notes.clone();
                    let mut vels = ev.velocities.clone();
                    if let Some(&low) = notes.iter().min()
                        && low >= 36
                    {
                        notes.insert(0, low - 12);
                        vels.insert(0, vels.first().copied().unwrap_or(82).saturating_add(6).min(120));
                    }
                    if let Some(&hi) = notes.iter().max()
                        && hi + 12 <= 72
                    {
                        notes.push(hi + 12);
                        vels.push(vels.last().copied().unwrap_or(78));
                    }
                    BranchLeftEvent {
                        beat: ev.beat,
                        notes,
                        velocities: vels,
                        duration_beats: ev.duration_beats,
                        arpeggio_spread_ms: 20.0,
                        pedal_depth: 0.86,
                        channel: ev.channel,
                    }
                })
                .collect();

            let right_events = standard
                .right_events
                .iter()
                .map(|ev| {
                    let mut notes = ev.notes.clone();
                    let mut vels = ev.velocities.clone();
                    if let Some(&top) = notes.iter().max() {
                        if top + 12 <= 104 && !notes.contains(&(top + 12)) {
                            notes.push(top + 12);
                            vels.push(vels.last().copied().unwrap_or(92).saturating_add(6).min(124));
                        } else if top >= 60 && !notes.contains(&(top - 12)) {
                            notes.insert(0, top - 12);
                            vels.insert(0, vels.first().copied().unwrap_or(84));
                        }
                    }
                    BranchRightEvent {
                        beat: ev.beat,
                        notes,
                        velocities: vels,
                        duration_beats: ev.duration_beats,
                        articulation: "climax".to_string(),
                        ornament_notes: Vec::new(),
                        channel: ev.channel,
                    }
                })
                .collect();

            MeasureBranch {
                chord_symbol: standard.chord_symbol.clone(),
                harmony_note: "[Deterministic Theory] Virtuoso octave-doubled concert bloom"
                    .to_string(),
                left_events,
                right_events,
                orchestra_hints: OrchestraHints {
                    strings_gain: 0.35,
                    erhu_gain: 0.0,
                    guzheng_gain: 0.15,
                    clarinet_gain: 0.0,
                },
            }
        }
        BranchKind::DarkMinor => {
            let darken_note = |n: u8| -> u8 {
                let rel = (n + 12 - tonic) % 12;
                if (rel == 4 || rel == 9 || rel == 11) && n > 21 {
                    n - 1
                } else {
                    n
                }
            };
            let left_events = standard
                .left_events
                .iter()
                .map(|ev| BranchLeftEvent {
                    beat: ev.beat,
                    notes: ev.notes.iter().map(|&n| darken_note(n)).collect(),
                    velocities: ev.velocities.clone(),
                    duration_beats: ev.duration_beats,
                    arpeggio_spread_ms: 28.0,
                    pedal_depth: 0.78,
                    channel: ev.channel,
                })
                .collect();
            let right_events = standard
                .right_events
                .iter()
                .map(|ev| BranchRightEvent {
                    beat: ev.beat,
                    notes: ev.notes.iter().map(|&n| darken_note(n)).collect(),
                    velocities: ev.velocities.clone(),
                    duration_beats: ev.duration_beats,
                    articulation: ev.articulation.clone(),
                    ornament_notes: ev.ornament_notes.iter().map(|&n| darken_note(n)).collect(),
                    channel: ev.channel,
                })
                .collect();

            let mut b = MeasureBranch {
                chord_symbol: format!("{}m", standard.chord_symbol.trim_end_matches('m')),
                harmony_note: "[Deterministic Theory] Parallel natural-minor modal inflection"
                    .to_string(),
                left_events,
                right_events,
                orchestra_hints: OrchestraHints {
                    strings_gain: 0.25,
                    erhu_gain: 0.22,
                    guzheng_gain: 0.0,
                    clarinet_gain: 0.15,
                },
            };
            // Guarantee zero wrong notes against the parallel minor key.
            let dark_chord = chord.map(|c| {
                let mut cloned = c.clone();
                if cloned.quality == "maj" {
                    cloned.quality = "min".to_string();
                } else if cloned.quality == "maj7" {
                    cloned.quality = "min7".to_string();
                }
                cloned.is_borrowed = false;
                cloned
            });
            project_to_legal_harmony(&mut b, tonic, true, dark_chord.as_ref());
            return b;
        }
        BranchKind::Jazz => {
            let scale = scale_pitch_classes(tonic, is_minor);
            let add_diatonic_interval = |base: u8, semitones_approx: u8| -> u8 {
                let target = base.saturating_add(semitones_approx).min(76);
                let (snapped, _) = snap_midi_to_legal(target, &scale, &[], 36, 76);
                snapped
            };
            let left_events = standard
                .left_events
                .iter()
                .map(|ev| {
                    let mut notes = ev.notes.clone();
                    let mut vels = ev.velocities.clone();
                    if let Some(&root) = notes.first() {
                        let seventh = add_diatonic_interval(root, 10);
                        if !notes.contains(&seventh) {
                            notes.push(seventh);
                            vels.push(68);
                        }
                        let ninth = add_diatonic_interval(root, 14);
                        if !notes.contains(&ninth) {
                            notes.push(ninth);
                            vels.push(66);
                        }
                    }
                    BranchLeftEvent {
                        beat: ev.beat,
                        notes,
                        velocities: vels,
                        duration_beats: ev.duration_beats,
                        arpeggio_spread_ms: 22.0,
                        pedal_depth: 0.52,
                        channel: ev.channel,
                    }
                })
                .collect();

            MeasureBranch {
                chord_symbol: format!("{}9", standard.chord_symbol),
                harmony_note: "[Deterministic Theory] Diatonic 7th/9th jazz extension voicing"
                    .to_string(),
                left_events,
                right_events: standard.right_events.clone(),
                orchestra_hints: OrchestraHints {
                    strings_gain: 0.0,
                    erhu_gain: 0.0,
                    guzheng_gain: 0.0,
                    clarinet_gain: 0.30,
                },
            }
        }
        BranchKind::Baroque => {
            let legal = legal_pitch_classes(tonic, is_minor, chord);
            let right_events = standard
                .right_events
                .iter()
                .map(|ev| {
                    let ornament_notes = if let Some(&top) = ev.notes.iter().max() {
                        let upper = upper_scale_neighbor(top, &legal);
                        vec![upper, top]
                    } else {
                        Vec::new()
                    };
                    BranchRightEvent {
                        beat: ev.beat,
                        notes: ev.notes.clone(),
                        velocities: ev.velocities.clone(),
                        duration_beats: ev.duration_beats,
                        articulation: "tenuto".to_string(),
                        ornament_notes,
                        channel: ev.channel,
                    }
                })
                .collect();
            let left_events = standard
                .left_events
                .iter()
                .map(|ev| BranchLeftEvent {
                    beat: ev.beat,
                    notes: ev.notes.clone(),
                    velocities: ev.velocities.clone(),
                    duration_beats: ev.duration_beats,
                    arpeggio_spread_ms: 16.0,
                    pedal_depth: 0.38,
                    channel: ev.channel,
                })
                .collect();

            MeasureBranch {
                chord_symbol: standard.chord_symbol.clone(),
                harmony_note: "[Deterministic Theory] Baroque upper-mordent counterpoint"
                    .to_string(),
                left_events,
                right_events,
                orchestra_hints: OrchestraHints {
                    strings_gain: 0.18,
                    erhu_gain: 0.0,
                    guzheng_gain: 0.20,
                    clarinet_gain: 0.18,
                },
            }
        }
        BranchKind::VampImprov => {
            let mut right_events: Vec<BranchRightEvent> = standard
                .right_events
                .iter()
                .enumerate()
                .map(|(idx, ev)| {
                    let src_idx = standard.right_events.len().saturating_sub(1 + idx);
                    let src = &standard.right_events[src_idx];
                    BranchRightEvent {
                        beat: ev.beat,
                        notes: src.notes.clone(),
                        velocities: ev.velocities.clone(),
                        duration_beats: ev.duration_beats,
                        articulation: "legato".to_string(),
                        ornament_notes: Vec::new(),
                        channel: ev.channel,
                    }
                })
                .collect();
            if right_events.is_empty() {
                right_events = standard.right_events.clone();
            }

            MeasureBranch {
                chord_symbol: standard.chord_symbol.clone(),
                harmony_note: "[Deterministic Theory] Vamp rhythmic variation loop".to_string(),
                left_events: standard.left_events.clone(),
                right_events,
                orchestra_hints: OrchestraHints {
                    strings_gain: 0.15,
                    erhu_gain: 0.0,
                    guzheng_gain: 0.12,
                    clarinet_gain: 0.12,
                },
            }
        }
    };

    project_to_legal_harmony(&mut out, tonic, is_minor, chord);
    out
}

fn upper_scale_neighbor(midi: u8, legal_pcs: &[u8]) -> u8 {
    for step in 1..=4u8 {
        let cand = midi.saturating_add(step).min(108);
        if legal_pcs.contains(&(cand % 12)) {
            return cand;
        }
    }
    midi
}

/// Applies left-hand physical keyboard row color to a chord voicing:
/// - `row_color == 0`: standard score chord voicing
/// - `row_color > 0` (forward row): open / suspended voicing stripping the 3rd (root + 5th + 9th/octave)
/// - `row_color < 0` (back row): darker rich 7th/9th voicing adding minor 7th & 9th extensions
pub fn apply_row_chord_color(root_midi: u8, quality: &str, row_color: i8) -> Vec<u8> {
    let root = root_midi.clamp(21, 96);
    let q = quality.trim().to_ascii_lowercase();

    let mut notes: Vec<u8> = if row_color == 0 {
        chord_intervals(&q)
            .iter()
            .map(|&iv| (root as i16 + iv as i16).clamp(24, 96) as u8)
            .collect()
    } else if row_color > 0 {
        let fifth: i8 = match q.as_str() {
            "dim" | "dim7" | "m7b5" | "half_dim7" | "ø7" => 6,
            "aug" | "+" => 8,
            _ => 7,
        };
        [0i8, fifth, 12, 14, 12 + fifth]
            .iter()
            .map(|&iv| (root as i16 + iv as i16).clamp(24, 96) as u8)
            .collect()
    } else {
        let intervals: &[i8] = match q.as_str() {
            "dim" | "dim7" | "m7b5" | "half_dim7" | "ø7" => &[0, 6, 10, 14, 15],
            "aug" | "+" => &[0, 8, 10, 14, 16],
            "min" | "m" | "minor" | "min7" | "m7" | "minor7" | "m6" | "min6" | "minadd9"
            | "madd9" | "min9" | "m9" | "min_maj7" | "mmaj7" => &[0, 7, 10, 14, 15],
            "sus4" | "sus" | "dom7sus4" | "7sus4" => &[0, 7, 10, 14, 17],
            _ => &[0, 7, 10, 14, 16],
        };
        intervals
            .iter()
            .map(|&iv| (root as i16 + iv as i16).clamp(24, 96) as u8)
            .collect()
    };

    notes.sort_unstable();
    notes.dedup();
    notes
}

fn shift_into_register(midi: u8, min_midi: u8, max_midi: u8) -> u8 {
    let mut m = midi as i16;
    let lo = min_midi as i16;
    let hi = max_midi as i16;
    while m < lo {
        m += 12;
    }
    while m > hi {
        m -= 12;
    }
    m.clamp(lo, hi) as u8
}

/// Voices a chord and/or melody idiomatically for a given [`InstrumentCategory`].
pub fn voice_chord_for_category(
    chord_midis: &[u8],
    melody_midis: &[u8],
    category: InstrumentCategory,
) -> Vec<u8> {
    if chord_midis.is_empty() && melody_midis.is_empty() {
        return Vec::new();
    }

    let mut clean_chord: Vec<u8> = chord_midis
        .iter()
        .copied()
        .filter(|&m| (21..=108).contains(&m))
        .collect();
    clean_chord.sort_unstable();
    clean_chord.dedup();

    let mut clean_melody: Vec<u8> = melody_midis
        .iter()
        .copied()
        .filter(|&m| (21..=108).contains(&m))
        .collect();
    clean_melody.sort_unstable();
    clean_melody.dedup();

    let mut out = match category {
        InstrumentCategory::Keyboard => {
            let mut combined = clean_chord;
            for &m in &clean_melody {
                if !combined.contains(&m) {
                    combined.push(m);
                }
            }
            combined
        }
        InstrumentCategory::Bass => {
            let root = clean_chord
                .first()
                .copied()
                .or_else(|| clean_melody.first().copied())
                .unwrap_or(36);
            vec![shift_into_register(root, 28, 47)]
        }
        InstrumentCategory::BowedString => {
            if let Some(&top) = clean_melody.last() {
                let lead = shift_into_register(top, 55, 86);
                let mut res = vec![lead];
                if let Some(harmony) = clean_chord.iter().rev().find_map(|&n| {
                    let s = shift_into_register(n, 55, 74);
                    ((lead as i16 - s as i16).abs() >= 3).then_some(s)
                }) {
                    res.push(harmony);
                }
                res
            } else {
                let mut res = Vec::new();
                for &n in clean_chord.iter().rev().take(3) {
                    res.push(shift_into_register(n, 55, 81));
                }
                res
            }
        }
        InstrumentCategory::PluckedString => {
            let mut res = Vec::new();
            for &n in clean_chord.iter().take(4) {
                res.push(shift_into_register(n, 48, 81));
            }
            for &m in &clean_melody {
                res.push(shift_into_register(m, 55, 84));
            }
            res
        }
        InstrumentCategory::Woodwind => {
            let pick = clean_melody
                .last()
                .copied()
                .or_else(|| clean_chord.last().copied())
                .unwrap_or(67);
            vec![shift_into_register(pick, 58, 84)]
        }
        InstrumentCategory::Brass => {
            if let Some(&top) = clean_melody.last() {
                let lead = shift_into_register(top, 48, 72);
                let mut res = vec![lead];
                if let Some(&bass) = clean_chord.first() {
                    let anchor = shift_into_register(bass, 43, 62);
                    if (lead as i16 - anchor as i16).abs() >= 5 {
                        res.push(anchor);
                    }
                }
                res
            } else {
                let mut res = Vec::new();
                if let Some(&first) = clean_chord.first() {
                    res.push(shift_into_register(first, 43, 62));
                }
                if clean_chord.len() >= 2 {
                    res.push(shift_into_register(clean_chord[1], 50, 70));
                }
                res
            }
        }
        InstrumentCategory::Percussion => {
            let root = clean_chord
                .first()
                .copied()
                .or_else(|| clean_melody.first().copied())
                .unwrap_or(48);
            vec![shift_into_register(root, 36, 59)]
        }
        InstrumentCategory::Synth => {
            let mut res = Vec::new();
            if let Some(&first) = clean_chord.first() {
                res.push(shift_into_register(first, 36, 48));
            }
            for &n in clean_chord.iter().skip(1).take(3) {
                res.push(shift_into_register(n, 60, 84));
            }
            for &m in &clean_melody {
                res.push(shift_into_register(m, 60, 86));
            }
            if res.is_empty()
                && let Some(&m) = clean_melody.first()
            {
                res.push(shift_into_register(m, 48, 84));
            }
            res
        }
    };

    out.sort_unstable();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use unstrung_protocol::{ChordEvent, MelodyNote};

    #[test]
    fn chord_intervals_cover_all_repertoire_qualities() {
        let required = [
            "add9", "dim7", "dom7", "dom7sus4", "m6", "maj", "maj7", "min", "min7", "sus4",
        ];
        for q in required {
            let iv = chord_intervals(q);
            assert!(iv.len() >= 3, "quality {q} empty");
            assert_eq!(iv[0], 0);
        }
    }

    #[test]
    fn project_to_legal_harmony_eliminates_out_of_key_notes() {
        // C major: C D E F G A B (0, 2, 4, 5, 7, 9, 11)
        let mut branch = MeasureBranch {
            chord_symbol: "C".to_string(),
            harmony_note: String::new(),
            left_events: vec![BranchLeftEvent {
                beat: 0.0,
                notes: vec![48, 49, 54, 55], // C# (49) & F# (54) are out of C major
                velocities: vec![72; 4],
                duration_beats: 4.0,
                arpeggio_spread_ms: 24.0,
                pedal_depth: 0.7,
                channel: 0,
            }],
            right_events: vec![BranchRightEvent {
                beat: 0.0,
                notes: vec![73, 75, 78], // C#5, Eb5, F#5 all out of C major
                velocities: vec![84; 3],
                duration_beats: 1.0,
                articulation: "legato".to_string(),
                ornament_notes: vec![70], // Bb4 out of C major
                channel: 0,
            }],
            orchestra_hints: OrchestraHints::default(),
        };

        let repaired = project_to_legal_harmony(&mut branch, 0, false, None);
        assert!(repaired >= 5);

        for ev in &branch.left_events {
            for &m in &ev.notes {
                assert!(is_note_in_key(m, 0, false), "left note {m} still out of key");
            }
        }
        for ev in &branch.right_events {
            for &m in &ev.notes {
                assert!(is_note_in_key(m, 0, false), "right note {m} still out of key");
            }
            for &m in &ev.ornament_notes {
                assert!(is_note_in_key(m, 0, false), "ornament note {m} still out of key");
            }
        }
    }

    #[test]
    fn deterministic_branches_generate_all_seven_variants() {
        let measure = MeasureScore {
            measure_index: 0,
            section_name: "Test".to_string(),
            beats_per_measure: 4.0,
            rubato_factor: 1.0,
            causal_note: String::new(),
            chords: vec![ChordEvent {
                beat: 0.0,
                duration: 4.0,
                chord: ChordSpec {
                    root_rel_pc: 0,
                    quality: "maj7".to_string(),
                    bass_rel_pc: None,
                    roman: "Imaj7".to_string(),
                    is_borrowed: false,
                    tension: 0.2,
                    tension_phase: "home".to_string(),
                },
                arp_style: "lyrical_roll".to_string(),
                dynamics: 0.6,
                pedal_depth: 0.75,
                pedal_refresh: true,
                arp_density: None,
                channel: 0,
            }],
            melody: vec![
                MelodyNote {
                    beat: 0.0,
                    duration: 1.0,
                    rel_semitone: 4,
                    velocity: 78,
                    articulation: "legato".to_string(),
                    midi_override: None,
                    channel: 0,
                },
                MelodyNote {
                    beat: 1.0,
                    duration: 1.0,
                    rel_semitone: 7,
                    velocity: 82,
                    articulation: "legato".to_string(),
                    midi_override: None,
                    channel: 0,
                },
            ],
        };

        let branches = generate_deterministic_branches(&measure, 2, false);
        assert_eq!(branches.len(), 7);
        for kind in BranchKind::ALL {
            let br = branches.get(&kind).expect("branch present");
            assert!(br.harmony_note.contains("Deterministic Theory"));
            assert!(!br.left_events.is_empty());
            assert!(!br.right_events.is_empty());
        }
    }

    #[test]
    fn row_chord_color_produces_open_standard_and_dark_extensions() {
        let root = 48u8; // C3
        let std_maj = apply_row_chord_color(root, "maj", 0);
        let open_maj = apply_row_chord_color(root, "maj", 1);
        let dark_maj = apply_row_chord_color(root, "maj", -1);

        assert_ne!(std_maj, open_maj);
        assert_ne!(std_maj, dark_maj);
        assert_ne!(open_maj, dark_maj);
        // Open (+1) must strip the 3rd (E = pc 4, Eb = pc 3) and include 9th (D = pc 2)
        assert!(open_maj.iter().all(|&m| (m - root) % 12 != 4 && (m - root) % 12 != 3));
        assert!(open_maj.iter().any(|&m| (m - root) % 12 == 2));
        // Dark (-1) must include minor 7th (pc 10) and 9th (pc 2)
        assert!(dark_maj.iter().any(|&m| (m - root) % 12 == 10));
        assert!(dark_maj.iter().any(|&m| (m - root) % 12 == 2));
    }

    #[test]
    fn voice_chord_for_category_covers_all_instrument_families() {
        let chord = [48u8, 55, 60, 64, 67];
        let melody = [76u8];
        let all_cats = [
            InstrumentCategory::Keyboard,
            InstrumentCategory::BowedString,
            InstrumentCategory::PluckedString,
            InstrumentCategory::Bass,
            InstrumentCategory::Woodwind,
            InstrumentCategory::Brass,
            InstrumentCategory::Percussion,
            InstrumentCategory::Synth,
        ];
        for cat in all_cats {
            let voiced = voice_chord_for_category(&chord, &melody, cat);
            assert!(!voiced.is_empty(), "category {cat:?} returned empty voicing");
            for &n in &voiced {
                assert!((21..=108).contains(&n));
            }
        }
        let bass = voice_chord_for_category(&chord, &[], InstrumentCategory::Bass);
        assert_eq!(bass.len(), 1);
        assert!(bass[0] <= 47);

        let woodwind = voice_chord_for_category(&chord, &melody, InstrumentCategory::Woodwind);
        assert_eq!(woodwind.len(), 1);
        assert!((58..=84).contains(&woodwind[0]));
    }

    #[test]
    fn synthesize_standard_branch_groups_melody_by_beat_and_channel() {
        let measure = MeasureScore {
            measure_index: 0,
            section_name: "Ensemble".to_string(),
            beats_per_measure: 4.0,
            rubato_factor: 1.0,
            causal_note: String::new(),
            chords: vec![ChordEvent {
                beat: 0.0,
                duration: 4.0,
                chord: ChordSpec {
                    root_rel_pc: 0,
                    quality: "maj".to_string(),
                    bass_rel_pc: None,
                    roman: "I".to_string(),
                    is_borrowed: false,
                    tension: 0.2,
                    tension_phase: "home".to_string(),
                },
                arp_style: "lyrical_roll".to_string(),
                dynamics: 0.6,
                pedal_depth: 0.75,
                pedal_refresh: true,
                arp_density: None,
                channel: 10, // Harp
            }],
            melody: vec![
                MelodyNote {
                    beat: 0.0,
                    duration: 1.0,
                    rel_semitone: 0,
                    velocity: 80,
                    articulation: "legato".to_string(),
                    midi_override: Some(74),
                    channel: 8, // Flute
                },
                MelodyNote {
                    beat: 0.0,
                    duration: 1.0,
                    rel_semitone: 0,
                    velocity: 78,
                    articulation: "legato".to_string(),
                    midi_override: Some(69),
                    channel: 2, // Erhu
                },
                MelodyNote {
                    beat: 0.01,
                    duration: 1.0,
                    rel_semitone: 4,
                    velocity: 82,
                    articulation: "legato".to_string(),
                    midi_override: Some(78),
                    channel: 8, // Same Flute beat
                },
            ],
        };

        let branches = generate_deterministic_branches(&measure, 2, false);
        let std_b = branches.get(&BranchKind::Standard).unwrap();
        assert_eq!(std_b.left_events[0].channel, 10);
        assert_eq!(std_b.right_events.len(), 2);
        let erhu_ev = std_b.right_events.iter().find(|e| e.channel == 2).unwrap();
        let flute_ev = std_b.right_events.iter().find(|e| e.channel == 8).unwrap();
        assert_eq!(erhu_ev.notes, vec![69]);
        assert_eq!(flute_ev.notes, vec![74, 78]);
    }
}
