use std::collections::{BTreeMap, HashMap};
use std::time::{SystemTime, UNIX_EPOCH};

use unstrung_protocol::{
    BranchKind, ChordEvent, ChordSpec, ConcertPiece, Difficulty, HummingTranscription,
    MeasureScore, MelodyNote, PieceSource, StoryboardPlan, StoryboardSection, StyleFingerprint,
};

use crate::error::TheoryError;
use crate::harmony::{
    chord_pc_intervals, identify_chord_from_midis, legal_pitch_classes, parse_chord_symbol,
    pitch_class_name, scale_pitch_classes, snap_midi_to_legal,
};
use crate::midi_io::{parse_midi_raw, split_hands, ParsedMidiNote};

/// Extracts a symbolic [`StyleFingerprint`] from one or more real `.mid` files.
pub fn extract_style_fingerprint(
    id: &str,
    name: &str,
    midis: &[(&str, &[u8])],
) -> Result<StyleFingerprint, TheoryError> {
    if id.trim().is_empty() {
        return Err(TheoryError::InvalidStyleInput(
            "style id must not be empty".to_string(),
        ));
    }
    if midis.is_empty() {
        return Err(TheoryError::InvalidStyleInput(
            "at least one .mid file is required".to_string(),
        ));
    }

    let mut source_files = Vec::with_capacity(midis.len());
    let mut transition_counts: BTreeMap<(u8, u8), u32> = BTreeMap::new();
    let mut onset_hist = [0.0f64; 16];
    let mut total_onsets = 0usize;
    let mut syncopation_weighted = 0.0f64;

    let mut voicing_counts: HashMap<Vec<i8>, usize> = HashMap::new();
    let mut left_pitches: Vec<u8> = Vec::new();
    let mut right_pitches: Vec<u8> = Vec::new();

    let mut phrase_vel_sum = [0.0f64; 8];
    let mut phrase_vel_cnt = [0usize; 8];

    let mut bpm_weighted_sum = 0.0f64;
    let mut duration_sum = 0.0f64;
    let mut polyphony_sum = 0.0f64;
    let mut polyphony_samples = 0usize;

    for &(filename, bytes) in midis {
        if bytes.is_empty() {
            return Err(TheoryError::InvalidStyleInput(format!(
                "MIDI file '{filename}' is empty"
            )));
        }
        let parsed = parse_midi_raw(bytes)?;
        source_files.push(filename.to_string());

        let dur_weight = (parsed.duration_sec as f64).max(1.0);
        bpm_weighted_sum += parsed.avg_bpm as f64 * dur_weight;
        duration_sum += dur_weight;

        let bpb = parsed.beats_per_measure.max(1.0) as f64;
        let (left_idx, right_idx) = split_hands(&parsed.notes);

        for &idx in &left_idx {
            left_pitches.push(parsed.notes[idx].midi);
        }
        for &idx in &right_idx {
            right_pitches.push(parsed.notes[idx].midi);
        }

        // 16-slot beat onset subdivision histogram + syncopation + 8-point phrase velocity curve.
        let phrase_beats = (bpb * 4.0).max(4.0);
        for n in &parsed.notes {
            let beat_in_bar = n.start_beat.rem_euclid(bpb);
            let slot = (((beat_in_bar / bpb) * 16.0).floor() as usize).min(15);
            onset_hist[slot] += 1.0;
            total_onsets += 1;

            let slot_weight = match slot {
                0 | 4 | 8 | 12 => 0.0,
                2 | 6 | 10 | 14 => 0.55,
                _ => 1.0,
            };
            let crosses_beat =
                n.start_beat.floor() < (n.end_beat - 0.05).floor() && !slot.is_multiple_of(4);
            syncopation_weighted += slot_weight + if crosses_beat { 0.35 } else { 0.0 };

            let phrase_frac = (n.start_beat.rem_euclid(phrase_beats)) / phrase_beats;
            let vel_bucket = ((phrase_frac * 8.0).floor() as usize).min(7);
            phrase_vel_sum[vel_bucket] += n.velocity as f64 / 127.0;
            phrase_vel_cnt[vel_bucket] += 1;
        }

        // Cluster left-hand notes (or low-register notes) to extract chord transitions and voicings.
        let chord_source: Vec<&ParsedMidiNote> = if !left_idx.is_empty() {
            left_idx.iter().map(|&i| &parsed.notes[i]).collect()
        } else {
            parsed.notes.iter().collect()
        };

        let mut clusters: Vec<(f64, Vec<u8>)> = Vec::new();
        for n in chord_source {
            if let Some(last) = clusters.last_mut()
                && (n.start_beat - last.0).abs() <= 0.25
            {
                last.1.push(n.midi);
                continue;
            }
            clusters.push((n.start_beat, vec![n.midi]));
        }

        let mut chord_roots: Vec<u8> = Vec::with_capacity(clusters.len());
        for (_, mut midis_cluster) in clusters {
            midis_cluster.sort_unstable();
            midis_cluster.dedup();
            let spec = identify_chord_from_midis(
                &midis_cluster,
                parsed.home_tonic_pc,
                parsed.is_minor_mode,
            );
            chord_roots.push(spec.root_rel_pc);

            if midis_cluster.len() >= 2 {
                let bass = midis_cluster[0] as i16;
                let intervals: Vec<i8> = midis_cluster
                    .iter()
                    .map(|&m| (m as i16 - bass).clamp(0, 48) as i8)
                    .filter(|&iv| iv <= 36)
                    .collect();
                if intervals.len() >= 2 {
                    *voicing_counts.entry(intervals).or_insert(0) += 1;
                }
            }
        }

        for pair in chord_roots.windows(2) {
            *transition_counts.entry((pair[0], pair[1])).or_insert(0) += 1;
        }

        // Sample simultaneous sounding voices every 0.25 beats for polyphony density.
        let max_beat = parsed
            .notes
            .iter()
            .map(|n| n.end_beat)
            .fold(0.0f64, f64::max);
        let mut t = 0.0;
        while t < max_beat {
            let active = parsed
                .notes
                .iter()
                .filter(|n| n.start_beat <= t + 0.01 && n.end_beat > t + 0.01)
                .count();
            if active > 0 {
                polyphony_sum += active as f64;
                polyphony_samples += 1;
            }
            t += 0.25;
        }
    }

    // Normalize outgoing harmonic transition probabilities per source root pitch class.
    let mut from_totals: BTreeMap<u8, u32> = BTreeMap::new();
    for (&(from, _), &cnt) in &transition_counts {
        *from_totals.entry(from).or_insert(0) += cnt;
    }
    let mut harmonic_transitions = BTreeMap::new();
    for ((from, to), cnt) in transition_counts {
        let denom = *from_totals.get(&from).unwrap_or(&1) as f32;
        harmonic_transitions.insert(format!("{from}->{to}"), cnt as f32 / denom.max(1.0));
    }

    let mut onset_subdivision_hist = [0.0f32; 16];
    if total_onsets > 0 {
        for (dst, &cnt) in onset_subdivision_hist.iter_mut().zip(onset_hist.iter()) {
            *dst = (cnt / total_onsets as f64) as f32;
        }
    }

    let syncopation_index = if total_onsets > 0 {
        (syncopation_weighted / total_onsets as f64).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };

    let mut ranked_voicings: Vec<(Vec<i8>, usize)> = voicing_counts.into_iter().collect();
    ranked_voicings.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let accompaniment_voicings: Vec<Vec<i8>> =
        ranked_voicings.into_iter().take(6).map(|(v, _)| v).collect();

    let left_register = percentile_bounds(&mut left_pitches, [36, 60]);
    let right_register = percentile_bounds(&mut right_pitches, [60, 88]);

    let mut phrase_velocity_curve = [0.60f32; 8];
    let mut valid_buckets = Vec::new();
    for i in 0..8 {
        if phrase_vel_cnt[i] > 0 {
            phrase_velocity_curve[i] =
                (phrase_vel_sum[i] / phrase_vel_cnt[i] as f64).clamp(0.10, 1.0) as f32;
            valid_buckets.push(i);
        }
    }
    if !valid_buckets.is_empty() {
        for (i, dst) in phrase_velocity_curve.iter_mut().enumerate() {
            if phrase_vel_cnt[i] == 0 {
                let nearest = *valid_buckets
                    .iter()
                    .min_by_key(|&&b| b.abs_diff(i))
                    .unwrap();
                // Read from valid bucket via temporary copy.
                let sum = phrase_vel_sum[nearest] / phrase_vel_cnt[nearest] as f64;
                *dst = sum.clamp(0.10, 1.0) as f32;
            }
        }
    }

    let avg_bpm = if duration_sum > 0.0 {
        (bpm_weighted_sum / duration_sum) as f32
    } else {
        84.0
    };
    let polyphony_density = if polyphony_samples > 0 {
        (polyphony_sum / polyphony_samples as f64) as f32
    } else {
        1.0
    };

    let summary = format!(
        "BPM {:.1} | Polyphony {:.2} | Syncopation {:.2} | LH {}..{} | RH {}..{} | {} MIDI file(s)",
        avg_bpm,
        polyphony_density,
        syncopation_index,
        left_register[0],
        left_register[1],
        right_register[0],
        right_register[1],
        source_files.len()
    );

    Ok(StyleFingerprint {
        id: id.to_string(),
        name: name.to_string(),
        source_files,
        created_at: utc_iso8601_now(),
        harmonic_transitions,
        onset_subdivision_hist,
        accompaniment_voicings,
        left_register,
        right_register,
        phrase_velocity_curve,
        avg_bpm,
        polyphony_density,
        syncopation_index,
        summary,
    })
}

/// Converts a [`StoryboardPlan`] (with optional [`HummingTranscription`] melody and optional
/// [`StyleFingerprint`]) into a complete playable [`ConcertPiece`].
pub fn apply_style_to_storyboard(
    plan: &StoryboardPlan,
    humming: Option<&HummingTranscription>,
    style: Option<&StyleFingerprint>,
    id: &str,
) -> ConcertPiece {
    let tonic = plan.key_tonic_pc % 12;
    let is_minor = plan.is_minor;
    let bpm = if plan.bpm.is_finite() && plan.bpm > 0.0 {
        plan.bpm.clamp(30.0, 240.0)
    } else {
        style.map(|s| s.avg_bpm).unwrap_or(84.0).clamp(30.0, 240.0)
    };
    let bpb = parse_time_signature_beats(&plan.time_signature);

    let rh_bounds = style.map(|s| s.right_register).unwrap_or([60, 88]);
    let rh_min = rh_bounds[0].clamp(48, 84);
    let rh_max = rh_bounds[1].max(rh_min + 12).min(104);

    let sections: Vec<StoryboardSection> = if plan.sections.is_empty() {
        vec![StoryboardSection {
            name: "Main Theme".to_string(),
            role: "theme".to_string(),
            bars: 4,
            energy: 0.6,
            branch: BranchKind::Standard,
            instruments: vec!["piano".to_string()],
            chord_progression: if is_minor {
                vec!["i", "VI", "III", "VII"]
                    .into_iter()
                    .map(String::from)
                    .collect()
            } else {
                vec!["I", "V", "vi", "IV"]
                    .into_iter()
                    .map(String::from)
                    .collect()
            },
            arrangement_note: "Generated default 4-bar theme".to_string(),
        }]
    } else {
        plan.sections.clone()
    };

    // Quantize humming notes to beat timeline if provided.
    struct QuantizedHum {
        beat: f32,
        duration: f32,
        midi: u8,
        velocity: u8,
    }
    let mut hum_notes: Vec<QuantizedHum> = Vec::new();
    let mut hum_total_beats: f32 = 0.0;
    if let Some(h) = humming
        && !h.notes.is_empty()
    {
        let min_start = h
            .notes
            .iter()
            .map(|n| n.start_sec)
            .fold(f32::INFINITY, f32::min)
            .max(0.0);
        let beats_per_sec = bpm / 60.0;
        for n in &h.notes {
            let b_start = ((n.start_sec - min_start).max(0.0) * beats_per_sec * 4.0).round() / 4.0;
            let dur = (((n.end_sec - n.start_sec).max(0.12) * beats_per_sec) * 4.0).round() / 4.0;
            let dur_clamped = dur.clamp(0.25, bpb);
            let mut m = n.midi.clamp(rh_min, rh_max);
            while m < rh_min {
                m += 12;
            }
            while m > rh_max && m >= 12 {
                m -= 12;
            }
            hum_total_beats = hum_total_beats.max(b_start + dur_clamped);
            hum_notes.push(QuantizedHum {
                beat: b_start,
                duration: dur_clamped,
                midi: m,
                velocity: n.velocity.clamp(32, 122),
            });
        }
        hum_total_beats = (hum_total_beats / bpb).ceil().max(1.0) * bpb;
    }

    // Choose preferred melodic subdivision offsets from StyleFingerprint (or steady beats).
    let active_slots = style
        .map(|s| select_style_beat_offsets(&s.onset_subdivision_hist, bpb))
        .unwrap_or_else(|| default_beat_offsets(bpb));

    let total_bars: u32 = sections.iter().map(|s| s.bars.max(1)).sum();
    let mut measures = Vec::with_capacity(total_bars as usize);
    let mut measure_idx = 0u32;
    let scale = scale_pitch_classes(tonic, is_minor);

    for sec in &sections {
        let bars = sec.bars.max(1);
        let energy = sec.energy.clamp(0.1, 1.0);
        let arp_style = match sec.branch {
            BranchKind::Sparse => "raindrop_wave",
            BranchKind::Baroque => "baroque_wave",
            BranchKind::DarkMinor => "nocturne_sweep",
            _ => "lyrical_roll",
        };
        let default_prog = if is_minor {
            ["i", "VI", "iv", "V"]
        } else {
            ["I", "V", "vi", "IV"]
        };

        for b in 0..bars {
            let chord_tok = if !sec.chord_progression.is_empty() {
                sec.chord_progression[(b as usize) % sec.chord_progression.len()].as_str()
            } else {
                default_prog[(b as usize) % default_prog.len()]
            };

            let chord_spec = parse_chord_symbol(chord_tok, tonic, is_minor).unwrap_or_else(|_| {
                ChordSpec {
                    root_rel_pc: 0,
                    quality: if is_minor {
                        "min".to_string()
                    } else {
                        "maj".to_string()
                    },
                    bass_rel_pc: None,
                    roman: if is_minor { "i" } else { "I" }.to_string(),
                    is_borrowed: false,
                    tension: 0.2,
                    tension_phase: "home".to_string(),
                }
            });

            let phrase_bucket = (((measure_idx % 8) as f32 / 7.0) * 7.0).round() as usize;
            let style_curve_val = style
                .map(|s| s.phrase_velocity_curve[phrase_bucket.min(7)])
                .unwrap_or(0.65);

            let chord_dynamics = (0.32 + energy * 0.42 + style_curve_val * 0.22).clamp(0.25, 0.96);

            let chords = vec![ChordEvent {
                beat: 0.0,
                duration: bpb,
                chord: chord_spec.clone(),
                arp_style: arp_style.to_string(),
                dynamics: chord_dynamics,
                pedal_depth: if sec.branch == BranchKind::Baroque {
                    0.42
                } else {
                    0.76
                },
                pedal_refresh: true,
                arp_density: Some(match sec.branch {
                    BranchKind::Sparse => 2,
                    BranchKind::Virtuoso => 6,
                    _ => 4,
                }),
                channel: 0,
            }];

            let legal = legal_pitch_classes(tonic, is_minor, Some(&chord_spec));
            let chord_pcs: Vec<u8> = chord_pc_intervals(&chord_spec.quality)
                .iter()
                .map(|&iv| (tonic + chord_spec.root_rel_pc + iv) % 12)
                .collect();

            let mut melody: Vec<MelodyNote> = Vec::new();
            if !hum_notes.is_empty() && hum_total_beats > 0.0 {
                let bar_global_start = (measure_idx as f32 * bpb) % hum_total_beats;
                let bar_global_end = bar_global_start + bpb;
                for hn in &hum_notes {
                    if hn.beat >= bar_global_start && hn.beat < bar_global_end {
                        let local_beat = hn.beat - bar_global_start;
                        let octave_lift = if energy > 0.78 && hn.midi + 12 <= 100 {
                            12u8
                        } else {
                            0u8
                        };
                        let (snapped, _) = snap_midi_to_legal(
                            hn.midi + octave_lift,
                            &legal,
                            &chord_pcs,
                            rh_min,
                            rh_max.max(rh_min + 12),
                        );
                        let vel = ((hn.velocity as f32 * (0.65 + energy * 0.45)).round() as u8)
                            .clamp(38, 122);
                        melody.push(MelodyNote {
                            beat: local_beat,
                            duration: hn.duration.min(bpb - local_beat).max(0.25),
                            rel_semitone: snapped as i16 - (72 + tonic as i16),
                            velocity: vel,
                            articulation: if energy > 0.75 {
                                "climax".to_string()
                            } else {
                                "legato".to_string()
                            },
                            midi_override: None,
                            channel: 0,
                        });
                    }
                }
            }

            // If humming had a silent bar or no humming provided, derive motif from style + chord.
            if melody.is_empty() {
                let target_center = ((rh_min as u16 + rh_max as u16) / 2) as u8;
                for (step_i, &beat_off) in active_slots.iter().enumerate() {
                    if beat_off >= bpb {
                        continue;
                    }
                    let next_beat = active_slots
                        .get(step_i + 1)
                        .copied()
                        .unwrap_or(bpb)
                        .min(bpb);
                    let dur = (next_beat - beat_off).max(0.25);

                    let tone_pc = chord_pcs[(step_i + b as usize) % chord_pcs.len().max(1)];
                    let mut midi = (target_center / 12) * 12 + tone_pc;
                    if step_i % 2 == 1 {
                        // Passing scale step for lyrical motion.
                        let scale_pc = scale[((step_i + b as usize) * 2) % scale.len()];
                        midi = (target_center / 12) * 12 + scale_pc;
                    }
                    if energy > 0.75 && midi + 12 <= rh_max {
                        midi += 12;
                    }
                    let (snapped, _) =
                        snap_midi_to_legal(midi, &legal, &chord_pcs, rh_min, rh_max);

                    let vel_bucket = ((beat_off / bpb) * 7.0).round() as usize;
                    let curve = style
                        .map(|s| s.phrase_velocity_curve[vel_bucket.min(7)])
                        .unwrap_or(0.68);
                    let vel = ((42.0 + energy * 48.0 + curve * 28.0).round() as u8).clamp(36, 120);

                    melody.push(MelodyNote {
                        beat: beat_off,
                        duration: dur,
                        rel_semitone: snapped as i16 - (72 + tonic as i16),
                        velocity: vel,
                        articulation: if step_i == 0 {
                            "bell".to_string()
                        } else {
                            "legato".to_string()
                        },
                        midi_override: None,
                        channel: 0,
                    });
                }
            }

            measures.push(MeasureScore {
                measure_index: measure_idx,
                section_name: sec.name.clone(),
                beats_per_measure: bpb,
                rubato_factor: if sec.role.eq_ignore_ascii_case("outro") {
                    0.92
                } else {
                    1.0
                },
                causal_note: if sec.arrangement_note.is_empty() {
                    format!("{} · {} ({})", sec.name, sec.role, chord_tok)
                } else {
                    sec.arrangement_note.clone()
                },
                chords,
                melody,
            });
            measure_idx += 1;
        }
    }

    let total_beats: f32 = measures.iter().map(|m| m.beats_per_measure).sum();
    let duration_sec = total_beats * 60.0 / bpm;

    let mut tags = vec!["storyboard".to_string()];
    if !plan.style_label.is_empty() {
        tags.push(plan.style_label.to_ascii_lowercase().replace(' ', "-"));
    }
    if style.is_some() {
        tags.push("style-conditioned".to_string());
    }

    ConcertPiece {
        schema_version: 4,
        id: id.to_string(),
        title: plan.title.clone(),
        title_en: plan.title.clone(),
        subtitle: format!(
            "{} · {} BPM · {} {}",
            plan.style_label,
            bpm.round(),
            pitch_class_name(tonic),
            if is_minor { "minor" } else { "major" }
        ),
        composer: if plan.generated_by_model.is_empty() {
            "Storyboard Director".to_string()
        } else {
            plan.generated_by_model.clone()
        },
        composer_en: plan.generated_by_model.clone(),
        home_tonic_pc: tonic,
        is_minor_mode: is_minor,
        base_bpm: bpm,
        beats_per_measure: bpb,
        default_arp_style: "lyrical_roll".to_string(),
        difficulty: Difficulty::Intermediate,
        tags,
        duration_sec,
        favorite: false,
        source: PieceSource::HummingStoryboard,
        default_channel_gains: BTreeMap::new(),
        description: format!(
            "{} sections · {} measures · style: {}",
            sections.len(),
            measures.len(),
            style.map(|s| s.name.as_str()).unwrap_or("none")
        ),
        measures,
    }
}

fn percentile_bounds(pitches: &mut [u8], default_bounds: [u8; 2]) -> [u8; 2] {
    if pitches.is_empty() {
        return default_bounds;
    }
    pitches.sort_unstable();
    let lo_idx = (pitches.len() as f32 * 0.05).floor() as usize;
    let hi_idx = ((pitches.len() as f32 * 0.95).floor() as usize).min(pitches.len() - 1);
    let lo = pitches[lo_idx].clamp(21, 108);
    let hi = pitches[hi_idx].max(lo).clamp(21, 108);
    [lo, hi]
}

fn parse_time_signature_beats(ts: &str) -> f32 {
    if let Some((num_s, den_s)) = ts.trim().split_once('/')
        && let (Ok(num), Ok(den)) = (num_s.trim().parse::<f32>(), den_s.trim().parse::<f32>())
        && num > 0.0
        && den > 0.0
    {
        return (num * 4.0 / den).clamp(2.0, 12.0);
    }
    4.0
}

fn select_style_beat_offsets(hist: &[f32; 16], bpb: f32) -> Vec<f32> {
    let mut ranked: Vec<(usize, f32)> = hist.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut beats: Vec<f32> = ranked
        .into_iter()
        .take(4)
        .filter(|&(_, w)| w > 0.01)
        .map(|(slot, _)| (slot as f32 / 16.0) * bpb)
        .collect();
    if beats.is_empty() {
        return default_beat_offsets(bpb);
    }
    beats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    beats.dedup_by(|a, b| (*a - *b).abs() < 0.125);
    beats
}

fn default_beat_offsets(bpb: f32) -> Vec<f32> {
    let count = (bpb.floor() as usize).clamp(2, 6);
    (0..count).map(|i| i as f32).collect()
}

/// Pure-stdlib UTC ISO-8601 formatter (`YYYY-MM-DDTHH:MM:SSZ`) without extra dependencies.
fn utc_iso8601_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    // Howard Hinnant's civil-from-days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;
    use unstrung_protocol::{ActionEvent, ActionSequence, ControlFrame, HandRole, TranscribedNote};

    #[test]
    fn extract_style_fingerprint_from_real_midi_bytes() {
        // Build a syncopated multi-bar ActionSequence and encode to real SMF .mid bytes.
        let bpm = 104.0f32;
        let beat_ms = 60_000.0 / bpm as f64;
        let mut events = Vec::new();

        // Bar 0 & Bar 1: Left-hand Cmaj7 -> Am7 chords + syncopated right-hand melody.
        let lh_chords = [
            (0.0, vec![48u8, 55, 59, 64]),
            (4.0, vec![45, 52, 55, 60]),
            (8.0, vec![41, 48, 53, 57]),
            (12.0, vec![43, 50, 55, 59]),
        ];
        for (b, notes) in lh_chords {
            for m in notes {
                events.push(ActionEvent {
                    timestamp_ms: b * beat_ms,
                    hand: HandRole::Left,
                    channel: 0,
                    midi: m,
                    velocity: 72,
                    is_note_on: true,
                    measure_index: (b / 4.0) as u32,
                    branch: BranchKind::Standard,
                });
                events.push(ActionEvent {
                    timestamp_ms: (b + 3.5) * beat_ms,
                    hand: HandRole::Left,
                    channel: 0,
                    midi: m,
                    velocity: 0,
                    is_note_on: false,
                    measure_index: (b / 4.0) as u32,
                    branch: BranchKind::Standard,
                });
            }
        }

        // Syncopated 16th/8th offbeat melody across 4 bars.
        let rh_beats = [0.0, 0.75, 1.5, 2.25, 3.0, 4.0, 4.75, 5.5, 6.5, 8.0, 9.25, 10.5, 12.75];
        for (i, &b) in rh_beats.iter().enumerate() {
            let midi = 72 + [0, 4, 7, 11, 9, 7, 5, 4, 2, 0, 4, 7, 12][i];
            let vel = 64 + ((i % 4) as u8) * 10;
            events.push(ActionEvent {
                timestamp_ms: b * beat_ms,
                hand: HandRole::Right,
                channel: 0,
                midi,
                velocity: vel,
                is_note_on: true,
                measure_index: (b / 4.0) as u32,
                branch: BranchKind::Standard,
            });
            events.push(ActionEvent {
                timestamp_ms: (b + 0.5) * beat_ms,
                hand: HandRole::Right,
                channel: 0,
                midi,
                velocity: 0,
                is_note_on: false,
                measure_index: (b / 4.0) as u32,
                branch: BranchKind::Standard,
            });
        }

        let seq = ActionSequence {
            schema_version: 4,
            piece_id: "style_src".to_string(),
            title: "Style Source".to_string(),
            bpm,
            duration_ms: 16.0 * beat_ms,
            events,
            controls: vec![ControlFrame {
                timestamp_ms: 0.0,
                channel: 0,
                cc: 64,
                value: 0.75,
            }],
        };
        let midi_bytes = crate::midi_io::export_action_sequence_to_midi(&seq).expect("export mid");

        let fp = extract_style_fingerprint("test_style", "Syncopated Pop", &[("demo.mid", &midi_bytes)])
            .expect("extract style fingerprint");

        assert_eq!(fp.id, "test_style");
        assert!((fp.avg_bpm - bpm).abs() < 2.0);
        assert!(fp.syncopation_index > 0.10);
        assert!(!fp.harmonic_transitions.is_empty());
        assert!(!fp.accompaniment_voicings.is_empty());
        let hist_sum: f32 = fp.onset_subdivision_hist.iter().sum();
        assert!((hist_sum - 1.0).abs() < 0.01);
        assert!(fp.left_register[0] <= fp.left_register[1]);
        assert!(fp.right_register[0] <= fp.right_register[1]);
        assert!(fp.polyphony_density > 1.0);
    }

    #[test]
    fn apply_style_to_storyboard_produces_playable_piece_with_humming() {
        let plan = StoryboardPlan {
            title: "Autumn Sketch".to_string(),
            style_label: "Lyrical Ballad".to_string(),
            bpm: 84.0,
            time_signature: "4/4".to_string(),
            key_tonic_pc: 0,
            is_minor: false,
            sections: vec![
                StoryboardSection {
                    name: "Intro".to_string(),
                    role: "intro".to_string(),
                    bars: 2,
                    energy: 0.45,
                    branch: BranchKind::Sparse,
                    instruments: vec!["piano".to_string()],
                    chord_progression: vec!["I".to_string(), "V".to_string()],
                    arrangement_note: "Gentle raindrop entry".to_string(),
                },
                StoryboardSection {
                    name: "Chorus".to_string(),
                    role: "chorus".to_string(),
                    bars: 2,
                    energy: 0.85,
                    branch: BranchKind::Virtuoso,
                    instruments: vec!["piano".to_string(), "strings".to_string()],
                    chord_progression: vec!["IVmaj7".to_string(), "V7".to_string()],
                    arrangement_note: "Swell into octave chorus".to_string(),
                },
            ],
            generated_by_model: "test-director".to_string(),
        };

        let humming = HummingTranscription {
            backend: "dsp_yin".to_string(),
            duration_sec: 3.0,
            estimated_bpm: 84.0,
            key_tonic_pc: 0,
            is_minor: false,
            notes: vec![
                TranscribedNote {
                    start_sec: 0.0,
                    end_sec: 0.7,
                    midi: 72,
                    velocity: 80,
                    confidence: 0.95,
                    pitch_bend_cents: 0.0,
                },
                TranscribedNote {
                    start_sec: 0.75,
                    end_sec: 1.45,
                    midi: 76,
                    velocity: 86,
                    confidence: 0.92,
                    pitch_bend_cents: 0.0,
                },
            ],
            tempo_curve: Vec::new(),
            pitch_contour: Vec::new(),
        };

        let piece = apply_style_to_storyboard(&plan, Some(&humming), None, "autumn_sketch");
        assert_eq!(piece.measures.len(), 4);
        assert_eq!(piece.source, PieceSource::HummingStoryboard);
        assert!(piece.measures.iter().all(|m| !m.chords.is_empty() && !m.melody.is_empty()));
    }
}
