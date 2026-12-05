use std::collections::{BTreeMap, HashMap};

use midly::num::{u15, u24, u28, u4, u7};
use midly::{
    Format, Header, MetaMessage, MidiMessage, Smf, Timing, Track, TrackEvent, TrackEventKind,
};

use unstrung_protocol::{
    ActionSequence, ChordEvent, ChordSpec, ConcertPiece, Difficulty, MeasureScore, MelodyNote,
    PieceSource,
};

use crate::error::TheoryError;
use crate::harmony::{chord_intervals, identify_chord_from_midis, pitch_class_name};

const DEFAULT_TPQN: u16 = 480;
const DEFAULT_US_PER_BEAT: u32 = 500_000; // 120 BPM

/// Parsed note extracted from a Standard MIDI File.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedMidiNote {
    pub track_idx: usize,
    pub channel: u8,
    pub midi: u8,
    pub velocity: u8,
    pub start_beat: f64,
    pub end_beat: f64,
    pub start_sec: f64,
    pub end_sec: f64,
}

/// Complete low-level MIDI parse result shared by [`parse_midi_to_piece`] and style extraction.
#[derive(Debug, Clone)]
pub struct ParsedMidiData {
    pub avg_bpm: f32,
    pub beats_per_measure: f32,
    pub duration_sec: f32,
    pub home_tonic_pc: u8,
    pub is_minor_mode: bool,
    pub notes: Vec<ParsedMidiNote>,
    pub cc64_events: Vec<(f64, u8)>,
}

/// Parses raw `.mid` bytes into [`ParsedMidiData`] (fail-fast on invalid SMF or empty tonal tracks).
pub fn parse_midi_raw(bytes: &[u8]) -> Result<ParsedMidiData, TheoryError> {
    let smf = Smf::parse(bytes)
        .map_err(|e| TheoryError::InvalidMidi(format!("SMF parse failed: {e}")))?;

    let tpb_f64 = match smf.header.timing {
        Timing::Metrical(tpb) => {
            let v = tpb.as_int();
            if v == 0 {
                return Err(TheoryError::InvalidMidi(
                    "metrical timing has zero ticks per beat".to_string(),
                ));
            }
            v as f64
        }
        Timing::Timecode(fps, subframe) => {
            let tps = fps.as_f32() as f64 * (subframe as f64).max(1.0);
            if tps <= 0.0 {
                return Err(TheoryError::InvalidMidi(
                    "invalid SMPTE timecode timing".to_string(),
                ));
            }
            // Treat nominal 120 BPM (2 beats/sec) for tick->beat scaling when SMPTE is used.
            tps * 0.5
        }
    };

    let mut tempo_changes: Vec<(u64, u32)> = Vec::new();
    let mut beats_per_measure: f32 = 4.0;
    let mut explicit_key: Option<(u8, bool)> = None;
    let mut cc64_raw: Vec<(u64, u8)> = Vec::new();

    struct ActiveNote {
        velocity: u8,
        start_tick: u64,
    }
    let mut raw_notes: Vec<(usize, u8, u8, u8, u64, u64)> = Vec::new();
    let mut max_tick: u64 = 0;

    for (track_idx, track) in smf.tracks.iter().enumerate() {
        let mut abs_tick: u64 = 0;
        let mut active: HashMap<(u8, u8), ActiveNote> = HashMap::new();

        for ev in track {
            abs_tick += ev.delta.as_int() as u64;
            max_tick = max_tick.max(abs_tick);

            match ev.kind {
                TrackEventKind::Meta(MetaMessage::Tempo(us_per_beat)) => {
                    let us = us_per_beat.as_int().max(1);
                    tempo_changes.push((abs_tick, us));
                }
                TrackEventKind::Meta(MetaMessage::TimeSignature(num, denom_pow, _, _)) => {
                    if num > 0 {
                        let denom = 2.0f32.powi(denom_pow as i32).max(1.0);
                        beats_per_measure = (num as f32 * 4.0 / denom).clamp(1.0, 16.0);
                    }
                }
                TrackEventKind::Meta(MetaMessage::KeySignature(sf, is_minor)) => {
                    if explicit_key.is_none() {
                        let offset = if is_minor { 9 } else { 0 };
                        let tonic = ((sf as i32 * 7 + offset).rem_euclid(12)) as u8;
                        explicit_key = Some((tonic, is_minor));
                    }
                }
                TrackEventKind::Midi { channel, message } => {
                    let ch = channel.as_int();
                    if ch == 9 {
                        // Skip GM percussion channel for pitched harmony & melody extraction.
                        continue;
                    }
                    match message {
                        MidiMessage::NoteOn { key, vel } => {
                            let k = key.as_int();
                            let v = vel.as_int();
                            if v > 0 {
                                if let Some(prev) = active.insert(
                                    (ch, k),
                                    ActiveNote {
                                        velocity: v,
                                        start_tick: abs_tick,
                                    },
                                ) {
                                    let end_t = abs_tick.max(prev.start_tick + 1);
                                    raw_notes.push((track_idx, ch, k, prev.velocity, prev.start_tick, end_t));
                                }
                            } else if let Some(prev) = active.remove(&(ch, k)) {
                                let end_t = abs_tick.max(prev.start_tick + 1);
                                raw_notes.push((track_idx, ch, k, prev.velocity, prev.start_tick, end_t));
                            }
                        }
                        MidiMessage::NoteOff { key, .. } => {
                            let k = key.as_int();
                            if let Some(prev) = active.remove(&(ch, k)) {
                                let end_t = abs_tick.max(prev.start_tick + 1);
                                raw_notes.push((track_idx, ch, k, prev.velocity, prev.start_tick, end_t));
                            }
                        }
                        MidiMessage::Controller { controller, value } => {
                            if controller.as_int() == 64 {
                                cc64_raw.push((abs_tick, value.as_int()));
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }

        // Close any dangling notes cleanly at end of track.
        for ((ch, k), prev) in active {
            let end_t = abs_tick.max(prev.start_tick + (tpb_f64 * 0.5) as u64);
            raw_notes.push((track_idx, ch, k, prev.velocity, prev.start_tick, end_t));
        }
    }

    if raw_notes.is_empty() {
        return Err(TheoryError::EmptyMidi(
            "no pitched MIDI note-on events found".to_string(),
        ));
    }

    // Build sorted tempo map.
    tempo_changes.sort_by_key(|t| t.0);
    tempo_changes.dedup_by_key(|t| t.0);
    if tempo_changes.first().map(|t| t.0) != Some(0) {
        tempo_changes.insert(0, (0, DEFAULT_US_PER_BEAT));
    }

    let tick_to_sec = |tick: u64| -> f64 {
        let mut sec = 0.0;
        let mut prev_tick = 0u64;
        let mut cur_us = tempo_changes[0].1;
        for &(t_tick, us) in &tempo_changes {
            if t_tick >= tick {
                break;
            }
            if t_tick > prev_tick {
                let beats = (t_tick - prev_tick) as f64 / tpb_f64;
                sec += beats * (cur_us as f64 / 1_000_000.0);
                prev_tick = t_tick;
            }
            cur_us = us;
        }
        let rem_beats = (tick - prev_tick) as f64 / tpb_f64;
        sec + rem_beats * (cur_us as f64 / 1_000_000.0)
    };

    let mut notes: Vec<ParsedMidiNote> = raw_notes
        .into_iter()
        .map(|(track_idx, channel, midi, velocity, st, et)| ParsedMidiNote {
            track_idx,
            channel,
            midi,
            velocity,
            start_beat: st as f64 / tpb_f64,
            end_beat: et as f64 / tpb_f64,
            start_sec: tick_to_sec(st),
            end_sec: tick_to_sec(et),
        })
        .collect();

    notes.sort_by(|a, b| {
        a.start_beat
            .partial_cmp(&b.start_beat)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.midi.cmp(&b.midi))
    });

    let total_sec = notes
        .iter()
        .map(|n| n.end_sec)
        .fold(0.0f64, f64::max)
        .max(tick_to_sec(max_tick));

    let total_beats = notes
        .iter()
        .map(|n| n.end_beat)
        .fold(0.0f64, f64::max);

    let avg_bpm = if total_sec > 0.05 && total_beats > 0.1 {
        ((total_beats / total_sec) * 60.0).clamp(20.0, 300.0) as f32
    } else {
        (60_000_000.0 / tempo_changes[0].1 as f64).clamp(20.0, 300.0) as f32
    };

    let (home_tonic_pc, is_minor_mode) =
        explicit_key.unwrap_or_else(|| estimate_key_krumhansl(&notes));

    let cc64_events = cc64_raw
        .into_iter()
        .map(|(tick, val)| (tick as f64 / tpb_f64, val))
        .collect();

    Ok(ParsedMidiData {
        avg_bpm,
        beats_per_measure,
        duration_sec: total_sec as f32,
        home_tonic_pc,
        is_minor_mode,
        notes,
        cc64_events,
    })
}

/// Krumhansl-Schmuckler pitch-class profile key estimator.
pub fn estimate_key_krumhansl(notes: &[ParsedMidiNote]) -> (u8, bool) {
    const MAJOR_PROFILE: [f64; 12] = [
        6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
    ];
    const MINOR_PROFILE: [f64; 12] = [
        6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
    ];

    let mut pc_weights = [0.0f64; 12];
    for n in notes {
        let dur = (n.end_beat - n.start_beat).max(0.1);
        pc_weights[(n.midi % 12) as usize] += dur;
    }

    let mean_w = pc_weights.iter().sum::<f64>() / 12.0;
    let mut best_tonic = 0u8;
    let mut best_minor = false;
    let mut best_corr = f64::NEG_INFINITY;

    for tonic in 0..12usize {
        for (is_minor, profile) in [(false, &MAJOR_PROFILE), (true, &MINOR_PROFILE)] {
            let mean_p = profile.iter().sum::<f64>() / 12.0;
            let mut num = 0.0;
            let mut den_w = 0.0;
            let mut den_p = 0.0;
            for i in 0..12 {
                let w = pc_weights[(tonic + i) % 12] - mean_w;
                let p = profile[i] - mean_p;
                num += w * p;
                den_w += w * w;
                den_p += p * p;
            }
            let corr = if den_w > 0.0 && den_p > 0.0 {
                num / (den_w.sqrt() * den_p.sqrt())
            } else {
                0.0
            };
            if corr > best_corr {
                best_corr = corr;
                best_tonic = tonic as u8;
                best_minor = is_minor;
            }
        }
    }

    (best_tonic, best_minor)
}

/// Splits parsed notes into `(left_hand_indices, right_hand_indices)` using track register
/// separation when available, falling back cleanly to adaptive pitch split around middle C.
pub fn split_hands(notes: &[ParsedMidiNote]) -> (Vec<usize>, Vec<usize>) {
    let mut track_pitches: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    for n in notes {
        track_pitches.entry(n.track_idx).or_default().push(n.midi);
    }

    let mut left_tracks = Vec::new();
    let mut right_tracks = Vec::new();
    if track_pitches.len() >= 2 {
        let mut medians: Vec<(usize, u8)> = track_pitches
            .into_iter()
            .map(|(idx, mut p)| {
                p.sort_unstable();
                (idx, p[p.len() / 2])
            })
            .collect();
        medians.sort_by_key(|x| x.1);
        let low_med = medians.first().map(|x| x.1).unwrap_or(48);
        let high_med = medians.last().map(|x| x.1).unwrap_or(72);
        if high_med.saturating_sub(low_med) >= 7 {
            let mid_split = ((low_med as u16 + high_med as u16) / 2) as u8;
            for (idx, med) in medians {
                if med < mid_split {
                    left_tracks.push(idx);
                } else {
                    right_tracks.push(idx);
                }
            }
        }
    }

    let mut left = Vec::new();
    let mut right = Vec::new();

    if !left_tracks.is_empty() && !right_tracks.is_empty() {
        for (i, n) in notes.iter().enumerate() {
            if left_tracks.contains(&n.track_idx) && n.midi < 72 {
                left.push(i);
            } else if right_tracks.contains(&n.track_idx) && n.midi >= 48 {
                right.push(i);
            } else if n.midi < 60 {
                left.push(i);
            } else {
                right.push(i);
            }
        }
    } else {
        for (i, n) in notes.iter().enumerate() {
            if n.midi < 60 {
                left.push(i);
            } else {
                right.push(i);
            }
        }
        // If one side ended up empty in a single-register piece, use median split.
        if left.is_empty() || right.is_empty() {
            let mut pitches: Vec<u8> = notes.iter().map(|n| n.midi).collect();
            pitches.sort_unstable();
            let median = pitches[pitches.len() / 2];
            left.clear();
            right.clear();
            for (i, n) in notes.iter().enumerate() {
                if n.midi < median {
                    left.push(i);
                } else {
                    right.push(i);
                }
            }
            if left.is_empty() {
                // Keep melody playable on right hand even if single-voice monophonic line.
                right = (0..notes.len()).collect();
            }
        }
    }

    (left, right)
}

/// Parses a Standard MIDI File (`.mid`) into a playable [`ConcertPiece`].
pub fn parse_midi_to_piece(
    bytes: &[u8],
    id: &str,
    title: &str,
) -> Result<ConcertPiece, TheoryError> {
    let parsed = parse_midi_raw(bytes)?;
    let (left_indices, right_indices) = split_hands(&parsed.notes);

    let bpb = parsed.beats_per_measure.max(1.0);
    let max_beat = parsed
        .notes
        .iter()
        .map(|n| n.end_beat)
        .fold(0.0f64, f64::max);
    let total_measures = ((max_beat / bpb as f64).ceil() as u32).max(1);

    let mut measure_left: Vec<Vec<&ParsedMidiNote>> = vec![Vec::new(); total_measures as usize];
    let mut measure_right: Vec<Vec<&ParsedMidiNote>> = vec![Vec::new(); total_measures as usize];

    for idx in left_indices {
        let note = &parsed.notes[idx];
        let m = ((note.start_beat / bpb as f64).floor() as usize).min(measure_left.len() - 1);
        measure_left[m].push(note);
    }
    for idx in right_indices {
        let note = &parsed.notes[idx];
        let m = ((note.start_beat / bpb as f64).floor() as usize).min(measure_right.len() - 1);
        measure_right[m].push(note);
    }

    let mut measures = Vec::with_capacity(total_measures as usize);
    let mut last_chord = ChordSpec {
        root_rel_pc: 0,
        quality: if parsed.is_minor_mode {
            "min".to_string()
        } else {
            "maj".to_string()
        },
        bass_rel_pc: None,
        roman: if parsed.is_minor_mode {
            "i".to_string()
        } else {
            "I".to_string()
        },
        is_borrowed: false,
        tension: 0.16,
        tension_phase: "home".to_string(),
    };

    for m_idx in 0..total_measures as usize {
        let m_start_beat = m_idx as f64 * bpb as f64;
        let l_notes = &measure_left[m_idx];
        let r_notes = &measure_right[m_idx];

        // Cluster left-hand notes within 0.25-beat onset window into chords.
        let mut chords: Vec<ChordEvent> = Vec::new();
        if !l_notes.is_empty() {
            let mut clusters: Vec<(f64, Vec<&ParsedMidiNote>)> = Vec::new();
            for &n in l_notes {
                let rel_beat = (n.start_beat - m_start_beat).max(0.0);
                if let Some(last) = clusters.last_mut()
                    && (rel_beat - last.0).abs() <= 0.25
                {
                    last.1.push(n);
                    continue;
                }
                clusters.push((rel_beat, vec![n]));
            }

            for c_i in 0..clusters.len() {
                let (beat, ref group) = clusters[c_i];
                let midis: Vec<u8> = group.iter().map(|n| n.midi).collect();
                let avg_vel = group.iter().map(|n| n.velocity as f32).sum::<f32>()
                    / group.len().max(1) as f32;
                let max_dur = group
                    .iter()
                    .map(|n| (n.end_beat - n.start_beat) as f32)
                    .fold(0.5f32, f32::max);
                let next_beat = clusters
                    .get(c_i + 1)
                    .map(|c| c.0 as f32)
                    .unwrap_or(bpb);
                let dur = (next_beat - beat as f32).clamp(0.25, bpb).max(max_dur.min(bpb));

                let spec = identify_chord_from_midis(
                    &midis,
                    parsed.home_tonic_pc,
                    parsed.is_minor_mode,
                );
                last_chord = spec.clone();

                chords.push(ChordEvent {
                    beat: (beat as f32).clamp(0.0, bpb - 0.05),
                    duration: dur,
                    chord: spec,
                    arp_style: "lyrical_roll".to_string(),
                    dynamics: (avg_vel / 115.0).clamp(0.25, 0.98),
                    pedal_depth: 0.72,
                    pedal_refresh: true,
                    arp_density: None,
                    channel: 0,
                });
            }
        } else {
            chords.push(ChordEvent {
                beat: 0.0,
                duration: bpb,
                chord: last_chord.clone(),
                arp_style: "lyrical_roll".to_string(),
                dynamics: 0.45,
                pedal_depth: 0.65,
                pedal_refresh: true,
                arp_density: None,
                channel: 0,
            });
        }

        let melody: Vec<MelodyNote> = r_notes
            .iter()
            .map(|n| {
                let rel_beat = ((n.start_beat - m_start_beat) as f32).clamp(0.0, bpb - 0.01);
                let dur = ((n.end_beat - n.start_beat) as f32).clamp(0.125, bpb);
                let rel_semi = n.midi as i16 - (72 + parsed.home_tonic_pc as i16);
                let articulation = if dur < 0.35 {
                    "bell"
                } else if dur >= 1.5 {
                    "tenuto"
                } else {
                    "legato"
                };
                MelodyNote {
                    beat: rel_beat,
                    duration: dur,
                    rel_semitone: rel_semi,
                    velocity: n.velocity.clamp(16, 127),
                    articulation: articulation.to_string(),
                    midi_override: None,
                    channel: n.channel.min(15),
                }
            })
            .collect();

        measures.push(MeasureScore {
            measure_index: m_idx as u32,
            section_name: format!("Bar {}", m_idx + 1),
            beats_per_measure: bpb,
            rubato_factor: 1.0,
            causal_note: format!(
                "Imported MIDI {} {}",
                pitch_class_name(parsed.home_tonic_pc),
                if parsed.is_minor_mode { "minor" } else { "major" }
            ),
            chords,
            melody,
        });
    }

    let note_density = parsed.notes.len() as f32 / total_measures.max(1) as f32;
    let difficulty = if note_density < 6.0 {
        Difficulty::Beginner
    } else if note_density < 14.0 {
        Difficulty::Intermediate
    } else if note_density < 24.0 {
        Difficulty::Advanced
    } else {
        Difficulty::Concert
    };

    Ok(ConcertPiece {
        schema_version: 4,
        id: id.to_string(),
        title: title.to_string(),
        title_en: title.to_string(),
        subtitle: format!(
            "MIDI Import · {:.0} BPM · {} {}",
            parsed.avg_bpm,
            pitch_class_name(parsed.home_tonic_pc),
            if parsed.is_minor_mode { "min" } else { "maj" }
        ),
        composer: "MIDI Import".to_string(),
        composer_en: "MIDI Import".to_string(),
        home_tonic_pc: parsed.home_tonic_pc,
        is_minor_mode: parsed.is_minor_mode,
        base_bpm: parsed.avg_bpm,
        beats_per_measure: bpb,
        default_arp_style: "lyrical_roll".to_string(),
        difficulty,
        tags: vec!["midi-import".to_string()],
        duration_sec: parsed.duration_sec,
        favorite: false,
        source: PieceSource::MidiImport,
        description: format!("Parsed {} notes across {} measures", parsed.notes.len(), measures.len()),
        default_channel_gains: BTreeMap::new(),
        measures,
    })
}

/// Exports an [`ActionSequence`] into a valid multi-channel Type-1 SMF (`.mid`) byte buffer
/// containing tempo meta-events, note-on/off pairs, and CC64/CC11 control changes.
pub fn export_action_sequence_to_midi(seq: &ActionSequence) -> Result<Vec<u8>, TheoryError> {
    let bpm = if seq.bpm.is_finite() && seq.bpm > 0.0 {
        seq.bpm as f64
    } else {
        return Err(TheoryError::MidiExportError(format!(
            "invalid sequence BPM {}",
            seq.bpm
        )));
    };

    let tpqn = DEFAULT_TPQN;
    let us_per_beat = ((60_000_000.0 / bpm).round() as u32).clamp(100_000, 3_000_000);
    let ms_to_tick = |ms: f64| -> u32 {
        if !ms.is_finite() || ms <= 0.0 {
            0
        } else {
            ((ms * bpm * tpqn as f64) / 60_000.0).round() as u32
        }
    };

    // Tempo & time-signature track (Track 0).
    let tempo_track: Track<'static> = vec![
        TrackEvent {
            delta: u28::from(0),
            kind: TrackEventKind::Meta(MetaMessage::Tempo(u24::from(us_per_beat))),
        },
        TrackEvent {
            delta: u28::from(0),
            kind: TrackEventKind::Meta(MetaMessage::TimeSignature(4, 2, 24, 8)),
        },
        TrackEvent {
            delta: u28::from(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        },
    ];

    #[derive(Clone)]
    struct ScheduledMidiMsg {
        tick: u32,
        order_prio: u8,
        channel: u8,
        msg: MidiMessage,
    }

    let mut per_channel: BTreeMap<u8, Vec<ScheduledMidiMsg>> = BTreeMap::new();
    let mut open_notes: HashMap<(u8, u8), u32> = HashMap::new();
    let mut max_tick = ms_to_tick(seq.duration_ms);

    for ev in &seq.events {
        let ch = ev.channel.min(15);
        let key = ev.midi.min(127);
        let tick = ms_to_tick(ev.timestamp_ms);
        max_tick = max_tick.max(tick);

        if ev.is_note_on && ev.velocity > 0 {
            // Close prior sounding note on same key cleanly if overlapping.
            if open_notes.insert((ch, key), tick).is_some() {
                per_channel.entry(ch).or_default().push(ScheduledMidiMsg {
                    tick,
                    order_prio: 0,
                    channel: ch,
                    msg: MidiMessage::NoteOff {
                        key: u7::from(key),
                        vel: u7::from(64),
                    },
                });
            }
            per_channel.entry(ch).or_default().push(ScheduledMidiMsg {
                tick,
                order_prio: 2,
                channel: ch,
                msg: MidiMessage::NoteOn {
                    key: u7::from(key),
                    vel: u7::from(ev.velocity.min(127)),
                },
            });
        } else {
            open_notes.remove(&(ch, key));
            per_channel.entry(ch).or_default().push(ScheduledMidiMsg {
                tick,
                order_prio: 0,
                channel: ch,
                msg: MidiMessage::NoteOff {
                    key: u7::from(key),
                    vel: u7::from(64),
                },
            });
        }
    }

    // Close any unclosed notes at end of sequence.
    let end_tick = max_tick.max(1);
    for ((ch, key), _) in open_notes {
        per_channel.entry(ch).or_default().push(ScheduledMidiMsg {
            tick: end_tick,
            order_prio: 0,
            channel: ch,
            msg: MidiMessage::NoteOff {
                key: u7::from(key),
                vel: u7::from(64),
            },
        });
    }

    for ctrl in &seq.controls {
        let ch = ctrl.channel.min(15);
        let cc = ctrl.cc.min(127);
        let val = (ctrl.value.clamp(0.0, 1.0) * 127.0).round() as u8;
        let tick = ms_to_tick(ctrl.timestamp_ms);
        per_channel.entry(ch).or_default().push(ScheduledMidiMsg {
            tick,
            order_prio: 1,
            channel: ch,
            msg: MidiMessage::Controller {
                controller: u7::from(cc),
                value: u7::from(val.min(127)),
            },
        });
    }

    let mut tracks: Vec<Track<'static>> = vec![tempo_track];

    if per_channel.is_empty() {
        let empty_track = vec![TrackEvent {
            delta: u28::from(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        }];
        tracks.push(empty_track);
    } else {
        for (ch, mut msgs) in per_channel {
            msgs.sort_by_key(|m| (m.tick, m.order_prio));
            let mut track = Track::new();
            let mut prev_tick = 0u32;
            for item in msgs {
                let delta = item.tick.saturating_sub(prev_tick);
                prev_tick = item.tick;
                track.push(TrackEvent {
                    delta: u28::from(delta),
                    kind: TrackEventKind::Midi {
                        channel: u4::from(item.channel),
                        message: item.msg,
                    },
                });
            }
            let _ = ch;
            track.push(TrackEvent {
                delta: u28::from(0),
                kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
            });
            tracks.push(track);
        }
    }

    let smf = Smf {
        header: Header::new(Format::Parallel, Timing::Metrical(u15::from(tpqn))),
        tracks,
    };

    let mut buf = Vec::with_capacity(1024);
    smf.write_std(&mut buf)
        .map_err(|e| TheoryError::MidiExportError(format!("SMF write failed: {e}")))?;
    Ok(buf)
}

/// Exports a [`ConcertPiece`] into a valid multi-track Type-1 Standard MIDI File (`.mid`).
pub fn export_piece_to_midi(piece: &ConcertPiece) -> Result<Vec<u8>, TheoryError> {
    if piece.measures.is_empty() {
        return Err(TheoryError::MidiExportError(
            "cannot export piece with zero measures".to_string(),
        ));
    }
    let bpm = if piece.base_bpm.is_finite() && piece.base_bpm > 0.0 {
        piece.base_bpm as f64
    } else {
        return Err(TheoryError::MidiExportError(format!(
            "invalid piece BPM {}",
            piece.base_bpm
        )));
    };

    let tpqn = DEFAULT_TPQN;
    let us_per_beat = ((60_000_000.0 / bpm).round() as u32).clamp(100_000, 3_000_000);
    let tonic = piece.home_tonic_pc % 12;
    let key_sf = key_signature_sharps_flats(tonic, piece.is_minor_mode);

    let (ts_num, ts_den_pow) = if (piece.beats_per_measure - 3.0).abs() < 0.05 {
        (3u8, 2u8)
    } else if (piece.beats_per_measure - 6.0).abs() < 0.05 {
        (6u8, 3u8)
    } else {
        (piece.beats_per_measure.round().clamp(1.0, 12.0) as u8, 2u8)
    };

    let tempo_track: Track<'static> = vec![
        TrackEvent {
            delta: u28::from(0),
            kind: TrackEventKind::Meta(MetaMessage::Tempo(u24::from(us_per_beat))),
        },
        TrackEvent {
            delta: u28::from(0),
            kind: TrackEventKind::Meta(MetaMessage::TimeSignature(ts_num, ts_den_pow, 24, 8)),
        },
        TrackEvent {
            delta: u28::from(0),
            kind: TrackEventKind::Meta(MetaMessage::KeySignature(key_sf, piece.is_minor_mode)),
        },
        TrackEvent {
            delta: u28::from(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        },
    ];

    #[derive(Clone)]
    struct Ev {
        tick: u32,
        prio: u8,
        channel: u8,
        msg: MidiMessage,
    }

    let mut rh_events: Vec<Ev> = Vec::new();
    let mut lh_events: Vec<Ev> = Vec::new();
    let mut cursor_beats = 0.0f64;

    for m in &piece.measures {
        let m_bpb = m.beats_per_measure.max(1.0) as f64;

        for c in &m.chords {
            let start_beat = cursor_beats + c.beat.max(0.0) as f64;
            let dur_beats = c.duration.clamp(0.125, m_bpb as f32) as f64;
            let start_tick = (start_beat * tpqn as f64).round() as u32;
            let end_tick = ((start_beat + dur_beats) * tpqn as f64).round() as u32;

            if c.pedal_refresh {
                lh_events.push(Ev {
                    tick: start_tick,
                    prio: 0,
                    channel: 0,
                    msg: MidiMessage::Controller {
                        controller: u7::from(64),
                        value: u7::from(0),
                    },
                });
                let ped_val = (c.pedal_depth.clamp(0.0, 1.0) * 127.0).round() as u8;
                lh_events.push(Ev {
                    tick: start_tick + 12,
                    prio: 1,
                    channel: 0,
                    msg: MidiMessage::Controller {
                        controller: u7::from(64),
                        value: u7::from(ped_val.min(127)),
                    },
                });
            }

            let root_midi = 48 + ((tonic + c.chord.root_rel_pc) % 12);
            let mut chord_notes: Vec<u8> = chord_intervals(&c.chord.quality)
                .iter()
                .map(|&iv| (root_midi as i16 + iv as i16).clamp(24, 59) as u8)
                .collect();
            if let Some(bass_rel) = c.chord.bass_rel_pc {
                let bass_midi = 36 + ((tonic + bass_rel) % 12);
                chord_notes.retain(|&x| x != bass_midi);
                chord_notes.insert(0, bass_midi);
            }
            chord_notes.sort_unstable();
            chord_notes.dedup();

            let ch = c.channel.min(15);
            let vel = (c.dynamics.clamp(0.15, 1.0) * 108.0).round() as u8;
            for (idx, midi) in chord_notes.into_iter().enumerate() {
                let arp_tick = start_tick + (idx as u32 * 14);
                let off_tick = end_tick.max(arp_tick + 30);
                lh_events.push(Ev {
                    tick: arp_tick,
                    prio: 2,
                    channel: ch,
                    msg: MidiMessage::NoteOn {
                        key: u7::from(midi),
                        vel: u7::from(vel.clamp(16, 127)),
                    },
                });
                lh_events.push(Ev {
                    tick: off_tick,
                    prio: 0,
                    channel: ch,
                    msg: MidiMessage::NoteOff {
                        key: u7::from(midi),
                        vel: u7::from(64),
                    },
                });
            }
        }

        for n in &m.melody {
            let start_beat = cursor_beats + n.beat.max(0.0) as f64;
            let dur_beats = n.duration.max(0.125) as f64;
            let start_tick = (start_beat * tpqn as f64).round() as u32;
            let end_tick = ((start_beat + dur_beats) * tpqn as f64)
                .round()
                .max((start_tick + 20) as f64) as u32;

            let midi = n
                .midi_override
                .unwrap_or_else(|| (72 + tonic as i16 + n.rel_semitone).clamp(21, 108) as u8);
            let vel = n.velocity.clamp(16, 127);
            let ch = n.channel.min(15);

            rh_events.push(Ev {
                tick: start_tick,
                prio: 2,
                channel: ch,
                msg: MidiMessage::NoteOn {
                    key: u7::from(midi),
                    vel: u7::from(vel),
                },
            });
            rh_events.push(Ev {
                tick: end_tick,
                prio: 0,
                channel: ch,
                msg: MidiMessage::NoteOff {
                    key: u7::from(midi),
                    vel: u7::from(64),
                },
            });
        }

        cursor_beats += m_bpb;
    }

    let build_track = |mut evs: Vec<Ev>| -> Track<'static> {
        evs.sort_by_key(|e| (e.tick, e.prio));
        let mut tr = Track::new();
        let mut prev = 0u32;
        for e in evs {
            let delta = e.tick.saturating_sub(prev);
            prev = e.tick;
            tr.push(TrackEvent {
                delta: u28::from(delta),
                kind: TrackEventKind::Midi {
                    channel: u4::from(e.channel),
                    message: e.msg,
                },
            });
        }
        tr.push(TrackEvent {
            delta: u28::from(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        });
        tr
    };

    let smf = Smf {
        header: Header::new(Format::Parallel, Timing::Metrical(u15::from(tpqn))),
        tracks: vec![tempo_track, build_track(rh_events), build_track(lh_events)],
    };

    let mut out = Vec::with_capacity(2048);
    smf.write_std(&mut out)
        .map_err(|e| TheoryError::MidiExportError(format!("SMF write failed: {e}")))?;
    Ok(out)
}

fn key_signature_sharps_flats(tonic_pc: u8, is_minor: bool) -> i8 {
    let major_pc = if is_minor {
        (tonic_pc + 3) % 12
    } else {
        tonic_pc % 12
    };
    match major_pc {
        0 => 0,  // C
        7 => 1,  // G
        2 => 2,  // D
        9 => 3,  // A
        4 => 4,  // E
        11 => 5, // B
        6 => 6,  // F# / Gb
        1 => -5, // Db
        8 => -4, // Ab
        3 => -3, // Eb
        10 => -2, // Bb
        5 => -1, // F
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unstrung_protocol::{ActionEvent, BranchKind, ControlFrame, HandRole};

    #[test]
    fn action_sequence_midi_export_and_parse_round_trip() {
        let seq = ActionSequence {
            schema_version: 4,
            piece_id: "test_seq".to_string(),
            title: "Test Action Sequence".to_string(),
            bpm: 90.0,
            duration_ms: 2000.0,
            events: vec![
                ActionEvent {
                    timestamp_ms: 0.0,
                    hand: HandRole::Left,
                    channel: 0,
                    midi: 48,
                    velocity: 74,
                    is_note_on: true,
                    measure_index: 0,
                    branch: BranchKind::Standard,
                },
                ActionEvent {
                    timestamp_ms: 0.0,
                    hand: HandRole::Right,
                    channel: 0,
                    midi: 72,
                    velocity: 88,
                    is_note_on: true,
                    measure_index: 0,
                    branch: BranchKind::Standard,
                },
                ActionEvent {
                    timestamp_ms: 666.7,
                    hand: HandRole::Right,
                    channel: 0,
                    midi: 76,
                    velocity: 92,
                    is_note_on: true,
                    measure_index: 0,
                    branch: BranchKind::Standard,
                },
                ActionEvent {
                    timestamp_ms: 1333.3,
                    hand: HandRole::Right,
                    channel: 0,
                    midi: 72,
                    velocity: 0,
                    is_note_on: false,
                    measure_index: 0,
                    branch: BranchKind::Standard,
                },
                ActionEvent {
                    timestamp_ms: 1333.3,
                    hand: HandRole::Right,
                    channel: 0,
                    midi: 76,
                    velocity: 0,
                    is_note_on: false,
                    measure_index: 0,
                    branch: BranchKind::Standard,
                },
                ActionEvent {
                    timestamp_ms: 1900.0,
                    hand: HandRole::Left,
                    channel: 0,
                    midi: 48,
                    velocity: 0,
                    is_note_on: false,
                    measure_index: 0,
                    branch: BranchKind::Standard,
                },
            ],
            controls: vec![
                ControlFrame {
                    timestamp_ms: 0.0,
                    channel: 0,
                    cc: 64,
                    value: 0.85,
                },
                ControlFrame {
                    timestamp_ms: 500.0,
                    channel: 2,
                    cc: 11,
                    value: 0.70,
                },
            ],
        };

        let bytes = export_action_sequence_to_midi(&seq).expect("export seq to midi");
        assert!(bytes.starts_with(b"MThd"));
        let parsed = parse_midi_raw(&bytes).expect("parse exported midi");
        assert!(parsed.notes.iter().any(|n| n.midi == 48));
        assert!(parsed.notes.iter().any(|n| n.midi == 72));
        assert!(parsed.notes.iter().any(|n| n.midi == 76));
        assert!(!parsed.cc64_events.is_empty());
    }

    #[test]
    fn concert_piece_midi_export_parse_round_trip() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/repertoire");
        let files = [
            "canon_variation.unstrung.json",
            "moonlight_sonata.unstrung.json",
            "clair_de_lune.unstrung.json",
            "gymnopedie_no1.unstrung.json",
            "romance_de_amor_guitar.unstrung.json",
            "fisherman_song_guzheng.unstrung.json",
            "spring_river_pipa.unstrung.json",
            "sakura_koto_flute.unstrung.json",
        ];
        for fname in files {
            let json = std::fs::read_to_string(dir.join(fname)).expect("read repertoire piece");
            let piece: ConcertPiece = serde_json::from_str(&json).expect("deserialize piece");

            let midi_bytes = export_piece_to_midi(&piece).expect("export piece to midi");
            let reparsed = parse_midi_to_piece(&midi_bytes, &piece.id, &piece.title)
                .expect("reparse exported midi");

            assert_eq!(reparsed.home_tonic_pc, piece.home_tonic_pc, "{fname}");
            assert_eq!(reparsed.is_minor_mode, piece.is_minor_mode, "{fname}");
            assert!((reparsed.base_bpm - piece.base_bpm).abs() < 2.0, "{fname}");
            assert!(!reparsed.measures.is_empty(), "{fname}");
            assert!(reparsed.measures.iter().any(|m| !m.melody.is_empty()), "{fname}");
        }

        // Fail-fast check on corrupt MIDI bytes.
        assert!(parse_midi_to_piece(b"NOT_A_MIDI", "bad", "Bad").is_err());
    }
}
