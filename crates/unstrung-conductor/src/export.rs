use std::collections::{BTreeMap, BTreeSet};

use unstrung_protocol::{
    ActionSequence, BranchKind, BranchSet, ConcertPiece, InstrumentBlend, InstrumentCategory,
    MeasureBranch, MeasureScore, PhraseShapingConfig, PieceSource,
};
use unstrung_theory::{
    PhraseArcShaper, PhraseVelocityContext, VoiceRole, generate_deterministic_branches,
    voice_chord_for_category,
};

use crate::engine::SynthCommand;
use crate::error::ConductorError;

/// Timestamped synthesizer command produced by offline score/recording export helpers.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedSynthCommand {
    pub timestamp_ms: f64,
    pub command: SynthCommand,
}

/// Extra compiled measure appended on stage (e.g. via live LLM continuation) beyond the
/// persisted SQLite measure list.
#[derive(Debug, Clone)]
pub struct ExtraCompiledMeasure {
    pub measure_index: u32,
    pub beats_per_measure: f32,
    pub rubato_factor: f32,
    pub pedal_refresh: bool,
    pub branches: BranchSet,
}

/// Thread-safe snapshot of [`crate::ConductorEngine`] performance parameters used for lock-free
/// offline audio synthesis.
#[derive(Debug, Clone)]
pub struct PieceExportSnapshot {
    pub active_branch: BranchKind,
    pub blend: InstrumentBlend,
    pub channel_categories: BTreeMap<u8, InstrumentCategory>,
    pub phrase_shaping: PhraseShapingConfig,
    pub cached_branches: BTreeMap<u32, BranchSet>,
    pub extra_measures: Vec<ExtraCompiledMeasure>,
}

impl Default for PieceExportSnapshot {
    fn default() -> Self {
        let mut channel_categories = BTreeMap::new();
        channel_categories.insert(0, InstrumentCategory::Keyboard);
        channel_categories.insert(1, InstrumentCategory::BowedString);
        channel_categories.insert(2, InstrumentCategory::BowedString);
        channel_categories.insert(3, InstrumentCategory::PluckedString);
        channel_categories.insert(4, InstrumentCategory::Woodwind);
        channel_categories.insert(5, InstrumentCategory::PluckedString);
        channel_categories.insert(6, InstrumentCategory::PluckedString);
        channel_categories.insert(7, InstrumentCategory::Bass);
        channel_categories.insert(8, InstrumentCategory::Woodwind);
        channel_categories.insert(9, InstrumentCategory::Brass);
        channel_categories.insert(10, InstrumentCategory::PluckedString);
        channel_categories.insert(11, InstrumentCategory::PluckedString);
        channel_categories.insert(12, InstrumentCategory::PluckedString);
        Self {
            active_branch: BranchKind::Standard,
            blend: InstrumentBlend::default(),
            channel_categories,
            phrase_shaping: PhraseShapingConfig::default(),
            cached_branches: BTreeMap::new(),
            extra_measures: Vec::new(),
        }
    }
}

fn category_for_channel(
    map: &BTreeMap<u8, InstrumentCategory>,
    channel: u8,
) -> InstrumentCategory {
    if let Some(&cat) = map.get(&channel) {
        return cat;
    }
    match channel {
        0 => InstrumentCategory::Keyboard,
        1 | 2 => InstrumentCategory::BowedString,
        3 | 5 | 6 | 10 | 11 | 12 => InstrumentCategory::PluckedString,
        4 | 8 => InstrumentCategory::Woodwind,
        7 => InstrumentCategory::Bass,
        9 => InstrumentCategory::Brass,
        _ => InstrumentCategory::Keyboard,
    }
}

fn is_channel_configured(configured_channels: &BTreeSet<u8>, ch: u8) -> bool {
    ch <= 15 && (configured_channels.is_empty() || configured_channels.contains(&ch))
}

fn resolve_channel(raw_ch: u8, configured_channels: &BTreeSet<u8>) -> u8 {
    let ch = raw_ch.min(15);
    if is_channel_configured(configured_channels, ch) {
        ch
    } else {
        0
    }
}

fn is_sustain_channel(map: &BTreeMap<u8, InstrumentCategory>, ch: u8) -> bool {
    ch == 0
        || matches!(
            category_for_channel(map, ch),
            InstrumentCategory::Keyboard | InstrumentCategory::PluckedString
        )
}

fn build_piece_default_blend(
    piece: &ConcertPiece,
    configured_channels: &BTreeSet<u8>,
) -> Option<InstrumentBlend> {
    if !piece.default_channel_gains.is_empty() {
        let mut blend = InstrumentBlend::default();
        for ch in 0u8..16 {
            blend.set_channel_gain(ch, 0.0);
        }
        let mut any_valid = false;
        for (&raw_ch, &raw_gain) in &piece.default_channel_gains {
            if raw_ch <= 15 && raw_gain.is_finite() {
                any_valid = true;
                let target_ch = resolve_channel(raw_ch, configured_channels);
                let clamped = raw_gain.clamp(0.0, 1.5);
                let prev = blend.gain_for_channel(target_ch);
                blend.set_channel_gain(target_ch, prev.max(clamped));
            }
        }
        if !any_valid {
            blend.set_channel_gain(0, 1.0);
        }
        return Some(blend);
    }

    if piece.source != PieceSource::MidiImport {
        let mut has_non_zero = false;
        let mut accomp_chs = BTreeSet::new();
        let mut lead_chs = BTreeSet::new();
        for m in &piece.measures {
            for c in &m.chords {
                if c.channel > 0 {
                    has_non_zero = true;
                }
                if c.channel <= 15 {
                    accomp_chs.insert(resolve_channel(c.channel, configured_channels));
                }
            }
            for n in &m.melody {
                if n.channel > 0 {
                    has_non_zero = true;
                }
                if n.channel <= 15 {
                    lead_chs.insert(resolve_channel(n.channel, configured_channels));
                }
            }
        }
        if has_non_zero {
            let mut blend = InstrumentBlend::default();
            for ch in 0u8..16 {
                blend.set_channel_gain(ch, 0.0);
            }
            for ch in accomp_chs {
                blend.set_channel_gain(ch, 0.70);
            }
            for ch in lead_chs {
                blend.set_channel_gain(ch, 0.90);
            }
            return Some(blend);
        }
    }

    None
}

fn articulation_duration_scale(articulation: &str) -> f64 {
    match articulation.trim().to_ascii_lowercase().as_str() {
        "staccato" | "spiccato" => 0.48,
        "bell" | "martellato" => 0.85,
        "tenuto" => 0.98,
        "climax" | "espressivo" | "legato" => 0.94,
        _ => 0.92,
    }
}

fn compute_measure_gains(
    base_blend: &InstrumentBlend,
    arr: &MeasureBranch,
    configured_channels: &BTreeSet<u8>,
    forced_channels: &BTreeSet<u8>,
) -> BTreeMap<u8, f32> {
    let mut gains = BTreeMap::new();
    for ch in 0u8..16 {
        let mut g = base_blend.gain_for_channel(ch);
        let hint = match ch {
            1 => arr.orchestra_hints.strings_gain,
            2 => arr.orchestra_hints.erhu_gain,
            3 => arr.orchestra_hints.guzheng_gain,
            4 => arr.orchestra_hints.clarinet_gain,
            _ => 0.0,
        };
        if hint > 0.01 && (configured_channels.is_empty() || configured_channels.contains(&ch)) {
            g += hint * 0.38;
        }
        if forced_channels.contains(&ch) && g < 0.78 {
            g = if ch == 0 { 1.0 } else { 0.85 };
        }
        if g >= 0.04 && (configured_channels.is_empty() || configured_channels.contains(&ch)) {
            gains.insert(ch, g.clamp(0.04, 1.5));
        } else if ch == 0 {
            gains.insert(0, g.clamp(0.0, 1.5));
        }
    }
    gains
}

#[derive(Clone)]
struct PendingNote {
    on_ms: f64,
    off_ms: f64,
    channel: u8,
    midi: u8,
    velocity: u8,
}

fn push_note(
    notes: &mut Vec<PendingNote>,
    on_ms: f64,
    off_ms: f64,
    channel: u8,
    midi: u8,
    velocity: u8,
) {
    if channel > 15 || midi > 127 || velocity == 0 {
        return;
    }
    let clean_on = on_ms.max(0.0);
    let clean_off = off_ms.max(clean_on + 35.0);
    notes.push(PendingNote {
        on_ms: clean_on,
        off_ms: clean_off,
        channel,
        midi,
        velocity: velocity.clamp(1, 127),
    });
}

/// Converts a [`ConcertPiece`] into a musically expressive multi-instrument [`TimedSynthCommand`]
/// timeline honoring BPM, rubato factors, chord arpeggio spread, sustain pedal refreshes, phrase-arc
/// dynamics, category-specific ensemble voicings, and explicit melody channels.
pub fn synthesize_piece_timeline(
    piece: &ConcertPiece,
    snapshot: &PieceExportSnapshot,
    configured_channels: &BTreeSet<u8>,
) -> Result<(Vec<TimedSynthCommand>, f64), ConductorError> {
    if piece.measures.is_empty() && snapshot.extra_measures.is_empty() {
        return Err(ConductorError::InvalidRecording(
            "cannot export piece with zero measures".to_string(),
        ));
    }

    let base_bpm = if piece.base_bpm.is_finite() && piece.base_bpm > 0.0 {
        piece.base_bpm.clamp(30.0, 240.0)
    } else {
        80.0
    };
    let tonic = piece.home_tonic_pc % 12;
    let eff_branch = snapshot.active_branch;
    let piece_has_explicit_channels = piece.source != PieceSource::MidiImport
        && piece.measures.iter().any(|m| {
            m.chords.iter().any(|c| c.channel > 0) || m.melody.iter().any(|n| n.channel > 0)
        });

    let effective_base_blend = if snapshot.cached_branches.is_empty() {
        build_piece_default_blend(piece, configured_channels)
            .unwrap_or_else(|| snapshot.blend.clone())
    } else {
        snapshot.blend.clone()
    };

    // Ensure score-assigned channels omitted from defaultChannelGains remain audible unless
    // defaultChannelGains explicitly assigned them (e.g. intentionally subtle or muted).
    let mut forced_channels = BTreeSet::new();
    if piece.source != PieceSource::MidiImport {
        for m in &piece.measures {
            for c in &m.chords {
                if c.channel > 0 && c.channel <= 15 && !piece.default_channel_gains.contains_key(&c.channel) {
                    forced_channels.insert(resolve_channel(c.channel, configured_channels));
                }
            }
            for n in &m.melody {
                if n.channel > 0 && n.channel <= 15 && !piece.default_channel_gains.contains_key(&n.channel) {
                    forced_channels.insert(resolve_channel(n.channel, configured_channels));
                }
            }
        }
    }

    let mut commands: Vec<TimedSynthCommand> = Vec::new();
    let mut scheduled_notes: Vec<PendingNote> = Vec::new();
    let mut prev_gains: Option<BTreeMap<u8, f32>> = None;
    let mut prev_sustained_channel_notes: BTreeMap<u8, (f64, Vec<usize>)> = BTreeMap::new();
    let mut cursor_ms = 0.0_f64;
    let mut last_chord_midis: Vec<u8> = vec![48 + tonic, 55 + tonic, 60 + tonic];
    let mut prev_chord_sig: Option<Vec<u8>> = None;
    let mut used_sustain_channels: BTreeSet<u8> = BTreeSet::new();

    struct MeasureItem<'a> {
        beats_per_measure: f32,
        rubato_factor: f32,
        raw: Option<&'a MeasureScore>,
        arr: MeasureBranch,
    }

    let mut items: Vec<MeasureItem<'_>> = Vec::with_capacity(
        piece.measures.len() + snapshot.extra_measures.len(),
    );

    for m in &piece.measures {
        let arr = snapshot
            .cached_branches
            .get(&m.measure_index)
            .and_then(|b| {
                b.get(&eff_branch)
                    .or_else(|| b.get(&BranchKind::Standard))
                    .cloned()
            })
            .unwrap_or_else(|| {
                let mut generated =
                    generate_deterministic_branches(m, tonic, piece.is_minor_mode);
                generated
                    .remove(&eff_branch)
                    .or_else(|| generated.remove(&BranchKind::Standard))
                    .expect("deterministic branches always include Standard")
            });
        items.push(MeasureItem {
            beats_per_measure: m.beats_per_measure,
            rubato_factor: m.rubato_factor,
            raw: Some(m),
            arr,
        });
    }

    for extra in &snapshot.extra_measures {
        let Some(arr) = extra
            .branches
            .get(&eff_branch)
            .or_else(|| extra.branches.get(&BranchKind::Standard))
            .cloned()
        else {
            continue;
        };
        items.push(MeasureItem {
            beats_per_measure: extra.beats_per_measure,
            rubato_factor: extra.rubato_factor,
            raw: None,
            arr,
        });
    }

    for (m_pos, item) in items.iter().enumerate() {
        let bpb = if item.beats_per_measure.is_finite() && item.beats_per_measure > 0.0 {
            item.beats_per_measure.clamp(1.0, 16.0)
        } else {
            piece.beats_per_measure.clamp(1.0, 16.0)
        };
        let rubato = if item.rubato_factor.is_finite() && item.rubato_factor > 0.0 {
            item.rubato_factor.clamp(0.4, 2.0)
        } else {
            1.0
        };
        let beat_ms = 60_000.0 / (base_bpm * rubato).max(20.0) as f64;
        let measure_dur_ms = bpb as f64 * beat_ms;

        let measure_gains = compute_measure_gains(
            &effective_base_blend,
            &item.arr,
            configured_channels,
            &forced_channels,
        );
        if prev_gains.as_ref() != Some(&measure_gains) {
            commands.push(TimedSynthCommand {
                timestamp_ms: cursor_ms,
                command: SynthCommand::SetChannelGains(measure_gains.clone()),
            });
            prev_gains = Some(measure_gains.clone());
        }

        // 1. Left-hand chords, arpeggios, pedal refreshes, and ensemble accompaniment.
        for (le_idx, le) in item.arr.left_events.iter().enumerate() {
            let beat = le.beat.clamp(0.0, bpb);
            let ev_ms = cursor_ms + (beat as f64) * beat_ms;
            let mut sorted: Vec<(u8, u8)> = le
                .notes
                .iter()
                .enumerate()
                .filter(|(_, m)| (21..=108).contains(*m))
                .map(|(i, &m)| (m, le.velocities.get(i).copied().unwrap_or(74)))
                .collect();
            sorted.sort_by_key(|p| p.0);
            if sorted.is_empty() {
                continue;
            }

            let chord_midis: Vec<u8> = sorted.iter().map(|p| p.0).collect();
            let chord_changed = prev_chord_sig.as_ref() != Some(&chord_midis);
            prev_chord_sig = Some(chord_midis.clone());
            last_chord_midis = chord_midis.clone();

            let left_ch = resolve_channel(le.channel, configured_channels);
            let raw_pedal_refresh = item
                .raw
                .and_then(|r| r.chords.get(le_idx))
                .map(|c| c.pedal_refresh)
                .unwrap_or(true);
            let target_pedal = le.pedal_depth.clamp(0.0, 1.0);
            if is_sustain_channel(&snapshot.channel_categories, left_ch) {
                if target_pedal > 0.05 {
                    used_sustain_channels.insert(left_ch);
                }
                if (chord_changed || raw_pedal_refresh) && target_pedal > 0.05 && ev_ms > 10.0 {
                    commands.push(TimedSynthCommand {
                        timestamp_ms: (ev_ms - 22.0).max(0.0),
                        command: SynthCommand::ControlChange {
                            channel: left_ch,
                            cc: 64,
                            value: (target_pedal * 0.14).clamp(0.0, 1.0),
                        },
                    });
                    commands.push(TimedSynthCommand {
                        timestamp_ms: ev_ms + 14.0,
                        command: SynthCommand::ControlChange {
                            channel: left_ch,
                            cc: 64,
                            value: target_pedal,
                        },
                    });
                } else {
                    commands.push(TimedSynthCommand {
                        timestamp_ms: ev_ms,
                        command: SynthCommand::ControlChange {
                            channel: left_ch,
                            cc: 64,
                            value: target_pedal,
                        },
                    });
                }
            }

            let phrase_pos = (((m_pos % 4) as f32 * bpb + beat) / (4.0 * bpb)).clamp(0.0, 1.0);
            let spread_ms = if le.arpeggio_spread_ms > 0.0 {
                le.arpeggio_spread_ms.clamp(14.0, 35.0) as f64
            } else {
                24.0
            };
            let dur_ms = (le.duration_beats.clamp(0.25, bpb * 2.0) as f64 * beat_ms).max(100.0);

            if piece_has_explicit_channels || le.channel > 0 {
                let left_gain = measure_gains.get(&left_ch).copied().unwrap_or(0.0);
                if left_gain >= 0.04 {
                    for (i, &(midi, raw_vel)) in sorted.iter().enumerate() {
                        let role = if i == 0 {
                            VoiceRole::BassAnchor
                        } else {
                            VoiceRole::Accompaniment
                        };
                        let shaped = PhraseArcShaper::shape_velocity(
                            &PhraseVelocityContext {
                                base_velocity: raw_vel,
                                phrase_pos,
                                beat_in_measure: beat,
                                finger_count: 2,
                                iki_ms: beat_ms as f32 * 0.5,
                                velocity_proxy: 0.65,
                                role,
                            },
                            &snapshot.phrase_shaping,
                        );
                        let vel = ((shaped as f32 * left_gain.clamp(0.45, 1.15)).round() as i32)
                            .clamp(22, 125) as u8;
                        let on_ms = ev_ms + (i as f64) * spread_ms;
                        let off_ms = (on_ms + dur_ms - 18.0).max(on_ms + 65.0);
                        push_note(&mut scheduled_notes, on_ms, off_ms, left_ch, midi, vel);
                    }
                }
                let strings_gain = measure_gains.get(&1).copied().unwrap_or(0.0);
                if strings_gain > 0.05
                    && le.channel != 1
                    && left_ch != 1
                    && is_channel_configured(configured_channels, 1)
                {
                    let voiced = voice_chord_for_category(
                        &chord_midis,
                        &[],
                        InstrumentCategory::BowedString,
                    );
                    if let Some(&pad_midi) = voiced.last() {
                        let vel = ((64.0 * strings_gain.min(1.1)).round() as i32).clamp(24, 106)
                            as u8;
                        let off_ms = (ev_ms + dur_ms - 25.0).max(ev_ms + 90.0);
                        push_note(&mut scheduled_notes, ev_ms, off_ms, 1, pad_midi, vel);
                    }
                }
            } else {
                for (&ch, &gain) in &measure_gains {
                    if gain < 0.04 {
                        continue;
                    }
                    let cat = category_for_channel(&snapshot.channel_categories, ch);
                    match cat {
                        InstrumentCategory::Keyboard => {
                            for (i, &(midi, raw_vel)) in sorted.iter().enumerate() {
                                let role = if i == 0 {
                                    VoiceRole::BassAnchor
                                } else {
                                    VoiceRole::Accompaniment
                                };
                                let shaped = PhraseArcShaper::shape_velocity(
                                    &PhraseVelocityContext {
                                        base_velocity: raw_vel,
                                        phrase_pos,
                                        beat_in_measure: beat,
                                        finger_count: 2,
                                        iki_ms: beat_ms as f32 * 0.5,
                                        velocity_proxy: 0.65,
                                        role,
                                    },
                                    &snapshot.phrase_shaping,
                                );
                                let vel = ((shaped as f32 * gain.clamp(0.45, 1.15)).round() as i32)
                                    .clamp(22, 125) as u8;
                                let on_ms = ev_ms + (i as f64) * spread_ms;
                                let off_ms = (on_ms + dur_ms - 18.0).max(on_ms + 65.0);
                                push_note(&mut scheduled_notes, on_ms, off_ms, ch, midi, vel);
                            }
                        }
                        InstrumentCategory::Bass => {
                            let bass = voice_chord_for_category(&chord_midis, &[], cat);
                            let vel = ((80.0 * gain.min(1.15)).round() as i32).clamp(26, 118) as u8;
                            for midi in bass {
                                let off_ms = (ev_ms + dur_ms - 20.0).max(ev_ms + 80.0);
                                push_note(&mut scheduled_notes, ev_ms, off_ms, ch, midi, vel);
                            }
                        }
                        InstrumentCategory::BowedString => {
                            let voiced = voice_chord_for_category(&chord_midis, &[], cat);
                            if let Some(&pad_midi) = voiced.last() {
                                let vel = ((64.0 * gain.min(1.1)).round() as i32).clamp(24, 106) as u8;
                                let off_ms = (ev_ms + dur_ms - 25.0).max(ev_ms + 90.0);
                                push_note(&mut scheduled_notes, ev_ms, off_ms, ch, pad_midi, vel);
                            }
                        }
                        InstrumentCategory::PluckedString => {
                            let voiced = voice_chord_for_category(&chord_midis, &[], cat);
                            let vel = ((74.0 * gain.min(1.15)).round() as i32).clamp(28, 115) as u8;
                            for (i, midi) in voiced.into_iter().enumerate() {
                                let on_ms = ev_ms + i as f64 * 18.0;
                                let off_ms = (on_ms + dur_ms - 18.0).max(on_ms + 70.0);
                                push_note(
                                    &mut scheduled_notes,
                                    on_ms,
                                    off_ms,
                                    ch,
                                    midi,
                                    vel.saturating_sub(4),
                                );
                            }
                        }
                        InstrumentCategory::Brass | InstrumentCategory::Synth => {
                            let voiced = voice_chord_for_category(&chord_midis, &[], cat);
                            let vel = ((64.0 * gain.min(1.1)).round() as i32).clamp(24, 108) as u8;
                            for midi in voiced {
                                let off_ms = (ev_ms + dur_ms - 22.0).max(ev_ms + 80.0);
                                push_note(&mut scheduled_notes, ev_ms, off_ms, ch, midi, vel);
                            }
                        }
                        InstrumentCategory::Woodwind | InstrumentCategory::Percussion => {}
                    }
                }
            }
        }

        // 2. Right-hand melody + ensemble lead voices.
        let use_explicit_right_channels = piece_has_explicit_channels
            || item.arr.right_events.iter().any(|r| r.channel > 0);

        if use_explicit_right_channels {
            for re in &item.arr.right_events {
                let beat = re.beat.clamp(0.0, bpb);
                let base_ms = cursor_ms + (beat as f64) * beat_ms;
                let art_scale = articulation_duration_scale(&re.articulation);
                let dur_ms = (re.duration_beats.clamp(0.125, bpb * 2.0) as f64
                    * beat_ms
                    * art_scale)
                    .max(55.0);
                let phrase_pos = (((m_pos % 4) as f32 * bpb + beat) / (4.0 * bpb)).clamp(0.0, 1.0);

                let notes: Vec<u8> = re
                    .notes
                    .iter()
                    .copied()
                    .filter(|&m| (21..=108).contains(&m))
                    .collect();
                if notes.is_empty() {
                    continue;
                }
                let right_ch = resolve_channel(re.channel, configured_channels);
                let gain = measure_gains.get(&right_ch).copied().unwrap_or(0.0);
                if gain < 0.04 {
                    continue;
                }
                let top_midi = *notes.iter().max().unwrap_or(&notes[0]);

                if let Some(&orn_midi) = re.ornament_notes.first()
                    && (21..=108).contains(&orn_midi)
                {
                    let orn_on = (base_ms - 42.0).max(cursor_ms);
                    if orn_on + 24.0 <= base_ms {
                        let orn_vel = (re.velocities.first().copied().unwrap_or(78))
                            .saturating_sub(10);
                        push_note(
                            &mut scheduled_notes,
                            orn_on,
                            base_ms - 2.0,
                            right_ch,
                            orn_midi,
                            orn_vel,
                        );
                    }
                }

                let cat = category_for_channel(&snapshot.channel_categories, right_ch);
                match cat {
                    InstrumentCategory::BowedString
                    | InstrumentCategory::Woodwind
                    | InstrumentCategory::Brass => {
                        let expr = (0.68 + 0.30 * PhraseArcShaper::arc_curve_sample(phrase_pos))
                            .clamp(0.35, 1.0);
                        commands.push(TimedSynthCommand {
                            timestamp_ms: base_ms,
                            command: SynthCommand::ControlChange {
                                channel: right_ch,
                                cc: 11,
                                value: expr,
                            },
                        });
                        if let Some((prev_on, prev_indices)) =
                            prev_sustained_channel_notes.get(&right_ch)
                        {
                            let cutoff = (base_ms - 6.0).max(*prev_on + 35.0);
                            for &prev_idx in prev_indices {
                                if scheduled_notes[prev_idx].off_ms > base_ms {
                                    scheduled_notes[prev_idx].off_ms = cutoff;
                                }
                            }
                        }
                        let mut new_indices = Vec::with_capacity(notes.len());
                        for (i, &midi) in notes.iter().enumerate() {
                            let base_vel = re.velocities.get(i).copied().unwrap_or(84);
                            let role = if midi == top_midi {
                                VoiceRole::MelodyTop
                            } else {
                                VoiceRole::MelodyInner
                            };
                            let shaped = PhraseArcShaper::shape_velocity(
                                &PhraseVelocityContext {
                                    base_velocity: base_vel,
                                    phrase_pos,
                                    beat_in_measure: beat,
                                    finger_count: 1,
                                    iki_ms: beat_ms as f32 * 0.5,
                                    velocity_proxy: 0.72,
                                    role,
                                },
                                &snapshot.phrase_shaping,
                            );
                            let vel = ((shaped as f32 * gain.clamp(0.45, 1.15)).round() as i32)
                                .clamp(26, 127) as u8;
                            let idx = scheduled_notes.len();
                            push_note(
                                &mut scheduled_notes,
                                base_ms,
                                base_ms + dur_ms * 1.02,
                                right_ch,
                                midi,
                                vel,
                            );
                            if idx < scheduled_notes.len() {
                                new_indices.push(idx);
                            }
                        }
                        if !new_indices.is_empty() {
                            prev_sustained_channel_notes
                                .insert(right_ch, (base_ms, new_indices));
                        }
                    }
                    _ => {
                        for (i, &midi) in notes.iter().enumerate() {
                            let base_vel = re.velocities.get(i).copied().unwrap_or(84);
                            let role = if midi == top_midi {
                                VoiceRole::MelodyTop
                            } else {
                                VoiceRole::MelodyInner
                            };
                            let shaped = PhraseArcShaper::shape_velocity(
                                &PhraseVelocityContext {
                                    base_velocity: base_vel,
                                    phrase_pos,
                                    beat_in_measure: beat,
                                    finger_count: 1,
                                    iki_ms: beat_ms as f32 * 0.5,
                                    velocity_proxy: 0.72,
                                    role,
                                },
                                &snapshot.phrase_shaping,
                            );
                            let vel = ((shaped as f32 * gain.clamp(0.45, 1.15)).round() as i32)
                                .clamp(24, 127) as u8;
                            push_note(
                                &mut scheduled_notes,
                                base_ms,
                                base_ms + dur_ms,
                                right_ch,
                                midi,
                                vel,
                            );
                        }
                    }
                }
            }
        } else {
            for re in &item.arr.right_events {
                let beat = re.beat.clamp(0.0, bpb);
                let base_ms = cursor_ms + (beat as f64) * beat_ms;
                let art_scale = articulation_duration_scale(&re.articulation);
                let dur_ms = (re.duration_beats.clamp(0.125, bpb * 2.0) as f64
                    * beat_ms
                    * art_scale)
                    .max(55.0);
                let phrase_pos = (((m_pos % 4) as f32 * bpb + beat) / (4.0 * bpb)).clamp(0.0, 1.0);

                let notes: Vec<u8> = re
                    .notes
                    .iter()
                    .copied()
                    .filter(|&m| (21..=108).contains(&m))
                    .collect();
                if notes.is_empty() {
                    continue;
                }
                let top_midi = *notes.iter().max().unwrap_or(&notes[0]);

                // Optional Baroque mordent grace notes right before main melody onset.
                if let Some(&orn_midi) = re.ornament_notes.first()
                    && (21..=108).contains(&orn_midi)
                {
                    let orn_on = (base_ms - 42.0).max(cursor_ms);
                    if orn_on + 24.0 <= base_ms {
                        let orn_vel = (re.velocities.first().copied().unwrap_or(78)).saturating_sub(10);
                        push_note(&mut scheduled_notes, orn_on, base_ms - 2.0, 0, orn_midi, orn_vel);
                    }
                }

                let lead_vel = PhraseArcShaper::shape_velocity(
                    &PhraseVelocityContext {
                        base_velocity: 88,
                        phrase_pos,
                        beat_in_measure: beat,
                        finger_count: 1,
                        iki_ms: beat_ms as f32 * 0.5,
                        velocity_proxy: 0.72,
                        role: VoiceRole::MelodyTop,
                    },
                    &snapshot.phrase_shaping,
                );

                for (&ch, &gain) in &measure_gains {
                    if gain < 0.04 {
                        continue;
                    }
                    let cat = category_for_channel(&snapshot.channel_categories, ch);
                    match cat {
                        InstrumentCategory::Keyboard => {
                            for (i, &midi) in notes.iter().enumerate() {
                                let base_vel = re.velocities.get(i).copied().unwrap_or(84);
                                let role = if midi == top_midi {
                                    VoiceRole::MelodyTop
                                } else {
                                    VoiceRole::MelodyInner
                                };
                                let shaped = PhraseArcShaper::shape_velocity(
                                    &PhraseVelocityContext {
                                        base_velocity: base_vel,
                                        phrase_pos,
                                        beat_in_measure: beat,
                                        finger_count: 1,
                                        iki_ms: beat_ms as f32 * 0.5,
                                        velocity_proxy: 0.72,
                                        role,
                                    },
                                    &snapshot.phrase_shaping,
                                );
                                let vel = ((shaped as f32 * gain.clamp(0.45, 1.15)).round() as i32)
                                    .clamp(24, 127) as u8;
                                push_note(
                                    &mut scheduled_notes,
                                    base_ms,
                                    base_ms + dur_ms,
                                    ch,
                                    midi,
                                    vel,
                                );
                            }
                        }
                        InstrumentCategory::BowedString
                        | InstrumentCategory::Woodwind
                        | InstrumentCategory::Brass => {
                            let voiced = voice_chord_for_category(&last_chord_midis, &notes, cat);
                            let expr = (0.68 + 0.30 * PhraseArcShaper::arc_curve_sample(phrase_pos))
                                .clamp(0.35, 1.0);
                            commands.push(TimedSynthCommand {
                                timestamp_ms: base_ms,
                                command: SynthCommand::ControlChange {
                                    channel: ch,
                                    cc: 11,
                                    value: expr,
                                },
                            });
                            if let Some((prev_on, prev_indices)) =
                                prev_sustained_channel_notes.get(&ch)
                            {
                                let cutoff = (base_ms - 6.0).max(*prev_on + 35.0);
                                for &prev_idx in prev_indices {
                                    if scheduled_notes[prev_idx].off_ms > base_ms {
                                        scheduled_notes[prev_idx].off_ms = cutoff;
                                    }
                                }
                            }
                            let cat_scale = if cat == InstrumentCategory::BowedString && ch == 1 {
                                0.80
                            } else {
                                1.0
                            };
                            let vel = ((lead_vel as f32 * cat_scale * gain.clamp(0.45, 1.15))
                                .round() as i32)
                                .clamp(26, 127) as u8;
                            let mut new_indices = Vec::with_capacity(voiced.len());
                            for midi in voiced {
                                let idx = scheduled_notes.len();
                                push_note(
                                    &mut scheduled_notes,
                                    base_ms,
                                    base_ms + dur_ms * 1.02,
                                    ch,
                                    midi,
                                    vel,
                                );
                                if idx < scheduled_notes.len() {
                                    new_indices.push(idx);
                                }
                            }
                            if !new_indices.is_empty() {
                                prev_sustained_channel_notes.insert(ch, (base_ms, new_indices));
                            }
                        }
                        InstrumentCategory::PluckedString => {
                            let voiced = voice_chord_for_category(&[], &notes, cat);
                            let vel = ((lead_vel as f32 * gain.clamp(0.45, 1.15)).round() as i32)
                                .clamp(26, 127) as u8;
                            for (i, midi) in voiced.into_iter().enumerate() {
                                let on_ms = base_ms + i as f64 * 12.0;
                                push_note(
                                    &mut scheduled_notes,
                                    on_ms,
                                    on_ms + dur_ms,
                                    ch,
                                    midi,
                                    vel,
                                );
                            }
                        }
                        InstrumentCategory::Synth => {
                            let voiced = voice_chord_for_category(&[], &notes, cat);
                            let vel = ((lead_vel as f32 * 0.85 * gain.min(1.1)).round() as i32)
                                .clamp(24, 116) as u8;
                            for midi in voiced {
                                push_note(
                                    &mut scheduled_notes,
                                    base_ms,
                                    base_ms + dur_ms,
                                    ch,
                                    midi,
                                    vel,
                                );
                            }
                        }
                        InstrumentCategory::Bass | InstrumentCategory::Percussion => {}
                    }
                }
            }
        }

        cursor_ms += measure_dur_ms;
    }

    // Deduplicate overlapping same-(channel, midi) intervals cleanly and emit NoteOn/NoteOff pairs.
    scheduled_notes.sort_by(|a, b| {
        a.on_ms
            .partial_cmp(&b.on_ms)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.channel.cmp(&b.channel))
            .then_with(|| a.midi.cmp(&b.midi))
    });

    let mut per_key_latest_off: BTreeMap<(u8, u8), usize> = BTreeMap::new();
    for i in 0..scheduled_notes.len() {
        let key = (scheduled_notes[i].channel, scheduled_notes[i].midi);
        let new_on = scheduled_notes[i].on_ms;
        if let Some(&prev_idx) = per_key_latest_off.get(&key)
            && scheduled_notes[prev_idx].off_ms > new_on - 4.0
        {
            let prev_on = scheduled_notes[prev_idx].on_ms;
            scheduled_notes[prev_idx].off_ms = (new_on - 4.0).max(prev_on + 20.0);
        }
        per_key_latest_off.insert(key, i);
    }

    let mut max_note_off_ms = cursor_ms;
    for note in scheduled_notes {
        max_note_off_ms = max_note_off_ms.max(note.off_ms);
        commands.push(TimedSynthCommand {
            timestamp_ms: note.on_ms,
            command: SynthCommand::NoteOn {
                channel: note.channel,
                midi: note.midi,
                velocity: note.velocity,
            },
        });
        commands.push(TimedSynthCommand {
            timestamp_ms: note.off_ms,
            command: SynthCommand::NoteOff {
                channel: note.channel,
                midi: note.midi,
            },
        });
    }

    // Natural cadence damper pedal lift so final chords bloom warmly into the 3.5s reverb tail.
    for ch in used_sustain_channels {
        commands.push(TimedSynthCommand {
            timestamp_ms: max_note_off_ms + 180.0,
            command: SynthCommand::ControlChange {
                channel: ch,
                cc: 64,
                value: 0.30,
            },
        });
        commands.push(TimedSynthCommand {
            timestamp_ms: max_note_off_ms + 750.0,
            command: SynthCommand::ControlChange {
                channel: ch,
                cc: 64,
                value: 0.0,
            },
        });
    }

    Ok((commands, max_note_off_ms + 750.0))
}

/// Converts a recorded [`ActionSequence`] into a [`TimedSynthCommand`] timeline ready for
/// offline audio rendering, ensuring every channel with recorded notes is audible and any
/// hanging notes or sustained pedals are released cleanly at sequence end.
pub fn action_sequence_to_synth_timeline(
    seq: &ActionSequence,
    blend: &InstrumentBlend,
) -> Result<(Vec<TimedSynthCommand>, f64), ConductorError> {
    if seq.events.is_empty() {
        return Err(ConductorError::InvalidRecording(
            "recorded ActionSequence contains zero note events".to_string(),
        ));
    }

    let mut commands = Vec::with_capacity(seq.events.len() + seq.controls.len() + 16);
    let mut gains = BTreeMap::new();
    for ch in 0u8..16 {
        let g = blend.gain_for_channel(ch);
        if g > 0.01 {
            gains.insert(ch, g);
        }
    }

    let mut max_ts_ms = seq.duration_ms.max(0.0);
    for ev in &seq.events {
        if ev.timestamp_ms.is_finite() && ev.timestamp_ms > 0.0 {
            max_ts_ms = max_ts_ms.max(ev.timestamp_ms);
        }
        if ev.is_note_on && ev.velocity > 0 && ev.channel <= 15 {
            let entry = gains.entry(ev.channel).or_insert(0.0);
            if *entry < 0.05 {
                *entry = if ev.channel == 0 { 1.0 } else { 0.80 };
            }
        }
    }
    for ctrl in &seq.controls {
        if ctrl.timestamp_ms.is_finite() && ctrl.timestamp_ms > 0.0 {
            max_ts_ms = max_ts_ms.max(ctrl.timestamp_ms);
        }
    }

    commands.push(TimedSynthCommand {
        timestamp_ms: 0.0,
        command: SynthCommand::SetChannelGains(gains),
    });

    let mut open_notes: BTreeSet<(u8, u8)> = BTreeSet::new();
    let mut events_sorted = seq.events.clone();
    events_sorted.sort_by(|a, b| {
        a.timestamp_ms
            .partial_cmp(&b.timestamp_ms)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.is_note_on.cmp(&b.is_note_on))
    });

    for ev in events_sorted {
        let ch = ev.channel.min(15);
        let midi = ev.midi.min(127);
        let ts = if ev.timestamp_ms.is_finite() && ev.timestamp_ms >= 0.0 {
            ev.timestamp_ms
        } else {
            0.0
        };
        if ev.is_note_on && ev.velocity > 0 {
            if open_notes.contains(&(ch, midi)) {
                commands.push(TimedSynthCommand {
                    timestamp_ms: ts,
                    command: SynthCommand::NoteOff { channel: ch, midi },
                });
            }
            open_notes.insert((ch, midi));
            commands.push(TimedSynthCommand {
                timestamp_ms: ts,
                command: SynthCommand::NoteOn {
                    channel: ch,
                    midi,
                    velocity: ev.velocity.min(127),
                },
            });
        } else {
            open_notes.remove(&(ch, midi));
            commands.push(TimedSynthCommand {
                timestamp_ms: ts,
                command: SynthCommand::NoteOff { channel: ch, midi },
            });
        }
    }

    for (ch, midi) in open_notes {
        commands.push(TimedSynthCommand {
            timestamp_ms: max_ts_ms,
            command: SynthCommand::NoteOff { channel: ch, midi },
        });
    }

    let mut last_sustain_by_ch: BTreeMap<u8, f32> = BTreeMap::new();
    for ctrl in &seq.controls {
        let ch = ctrl.channel.min(15);
        let val = if ctrl.value.is_finite() {
            ctrl.value.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let ts = if ctrl.timestamp_ms.is_finite() && ctrl.timestamp_ms >= 0.0 {
            ctrl.timestamp_ms
        } else {
            0.0
        };
        if ctrl.cc == 64 {
            last_sustain_by_ch.insert(ch, val);
        }
        commands.push(TimedSynthCommand {
            timestamp_ms: ts,
            command: SynthCommand::ControlChange {
                channel: ch,
                cc: ctrl.cc,
                value: val,
            },
        });
    }

    let mut end_ms = max_ts_ms;
    for (ch, sus) in last_sustain_by_ch {
        if sus > 0.05 {
            commands.push(TimedSynthCommand {
                timestamp_ms: max_ts_ms + 300.0,
                command: SynthCommand::ControlChange {
                    channel: ch,
                    cc: 64,
                    value: 0.0,
                },
            });
            end_ms = max_ts_ms + 300.0;
        }
    }

    Ok((commands, end_ms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use unstrung_protocol::{ActionEvent, ControlFrame, HandRole};

    #[test]
    fn synthesize_piece_timeline_generates_balanced_note_pairs_for_canon() {
        let json = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../assets/repertoire/canon_variation.unstrung.json"),
        )
        .expect("read canon_variation");
        let piece: ConcertPiece = serde_json::from_str(&json).expect("parse canon_variation");

        let mut snap = PieceExportSnapshot::default();
        snap.blend.set_channel_gain(1, 0.35); // Also test orchestral strings voicing
        let configured = BTreeSet::from([0u8, 1u8]);

        let (cmds, dur_ms) = synthesize_piece_timeline(&piece, &snap, &configured).unwrap();
        assert!(dur_ms > 40_000.0);

        let mut active = BTreeMap::<(u8, u8), i32>::new();
        let mut ch0_on = 0usize;
        let mut ch1_on = 0usize;
        for c in &cmds {
            match c.command {
                SynthCommand::NoteOn { channel, midi, .. } => {
                    *active.entry((channel, midi)).or_insert(0) += 1;
                    if channel == 0 {
                        ch0_on += 1;
                    } else if channel == 1 {
                        ch1_on += 1;
                    }
                }
                SynthCommand::NoteOff { channel, midi } => {
                    *active.entry((channel, midi)).or_insert(0) -= 1;
                }
                _ => {}
            }
        }
        assert!(ch0_on > 30, "expected piano notes, got {ch0_on}");
        assert!(ch1_on > 10, "expected strings notes, got {ch1_on}");
        for ((ch, midi), count) in active {
            assert_eq!(count, 0, "unbalanced NoteOn/NoteOff on ch={ch} midi={midi}");
        }
    }

    #[test]
    fn action_sequence_to_synth_timeline_closes_dangling_notes_and_pedals() {
        let seq = ActionSequence {
            schema_version: 4,
            piece_id: "rec".to_string(),
            title: "Rec".to_string(),
            bpm: 90.0,
            duration_ms: 1000.0,
            events: vec![ActionEvent {
                timestamp_ms: 0.0,
                hand: HandRole::Right,
                channel: 2,
                midi: 69,
                velocity: 88,
                is_note_on: true,
                measure_index: 0,
                branch: BranchKind::Standard,
            }],
            controls: vec![ControlFrame {
                timestamp_ms: 0.0,
                channel: 0,
                cc: 64,
                value: 0.9,
            }],
        };

        let (cmds, end_ms) =
            action_sequence_to_synth_timeline(&seq, &InstrumentBlend::default()).unwrap();
        assert!(end_ms >= 1000.0);
        assert!(cmds.iter().any(|c| matches!(
            c.command,
            SynthCommand::NoteOff { channel: 2, midi: 69 }
        )));
        assert!(cmds.iter().any(|c| matches!(
            c.command,
            SynthCommand::ControlChange { channel: 0, cc: 64, value } if value == 0.0
        )));
        assert!(cmds.iter().any(|c| matches!(
            &c.command,
            SynthCommand::SetChannelGains(g) if g.get(&2).copied().unwrap_or(0.0) > 0.5
        )));
    }

    #[test]
    fn synthesize_piece_timeline_honors_multi_channel_default_gains_and_event_channels() {
        use unstrung_protocol::{ChordEvent, ChordSpec, Difficulty, MelodyNote};

        let make_piece = |with_strings: bool| {
            let mut default_channel_gains = BTreeMap::from([(2, 0.95), (10, 0.65)]);
            if with_strings {
                default_channel_gains.insert(1, 0.42);
            }
            ConcertPiece {
                schema_version: 4,
                id: "erhu_harp_export".to_string(),
                title: "Erhu Harp Export".to_string(),
                title_en: "Erhu Harp Export".to_string(),
                subtitle: String::new(),
                composer: "Test".to_string(),
                composer_en: "Test".to_string(),
                home_tonic_pc: 7,
                is_minor_mode: false,
                base_bpm: 72.0,
                beats_per_measure: 4.0,
                default_arp_style: "lyrical_roll".to_string(),
                difficulty: Difficulty::Intermediate,
                tags: Vec::new(),
                duration_sec: 3.5,
                favorite: false,
                source: PieceSource::Seed,
                description: String::new(),
                default_channel_gains,
                measures: vec![MeasureScore {
                    measure_index: 0,
                    section_name: "A".to_string(),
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
                        dynamics: 0.65,
                        pedal_depth: 0.72,
                        pedal_refresh: true,
                        arp_density: None,
                        channel: 10,
                    }],
                    melody: (0..4)
                        .map(|b| MelodyNote {
                            beat: b as f32,
                            duration: 1.0,
                            rel_semitone: [0, 2, 4, 7][b],
                            velocity: 84,
                            articulation: "legato".to_string(),
                            midi_override: None,
                            channel: 2,
                        })
                        .collect(),
                }],
            }
        };

        let configured = BTreeSet::from([0u8, 1u8, 2u8, 10u8]);
        let (cmds, _) = synthesize_piece_timeline(
            &make_piece(false),
            &PieceExportSnapshot::default(),
            &configured,
        )
        .unwrap();

        let first_gains = cmds
            .iter()
            .find_map(|c| match &c.command {
                SynthCommand::SetChannelGains(g) => Some(g),
                _ => None,
            })
            .expect("SetChannelGains emitted");
        assert!((first_gains.get(&2).copied().unwrap_or(0.0) - 0.95).abs() < 1e-4);
        assert!((first_gains.get(&10).copied().unwrap_or(0.0) - 0.65).abs() < 1e-4);
        assert_eq!(first_gains.get(&0).copied().unwrap_or(-1.0), 0.0);

        let mut active = BTreeMap::<(u8, u8), i32>::new();
        let mut note_on_chs = BTreeSet::new();
        for c in &cmds {
            match c.command {
                SynthCommand::NoteOn { channel, midi, .. } => {
                    *active.entry((channel, midi)).or_insert(0) += 1;
                    note_on_chs.insert(channel);
                }
                SynthCommand::NoteOff { channel, midi } => {
                    *active.entry((channel, midi)).or_insert(0) -= 1;
                }
                _ => {}
            }
        }
        assert!(note_on_chs.contains(&2), "expected NoteOn on Ch 2 Erhu: {note_on_chs:?}");
        assert!(note_on_chs.contains(&10), "expected NoteOn on Ch 10 Harp: {note_on_chs:?}");
        assert!(!note_on_chs.contains(&0), "must NOT emit NoteOn on Ch 0: {note_on_chs:?}");
        assert!(!note_on_chs.contains(&1), "must NOT emit Strings Ch 1 when not in gains: {note_on_chs:?}");
        for ((ch, midi), count) in active {
            assert_eq!(count, 0, "unbalanced NoteOn/NoteOff on ch={ch} midi={midi}");
        }

        // With Strings Ch 1 = 0.42 in defaultChannelGains, Ch 1 pad is included too.
        let (cmds_str, _) = synthesize_piece_timeline(
            &make_piece(true),
            &PieceExportSnapshot::default(),
            &configured,
        )
        .unwrap();
        let str_chs: BTreeSet<u8> = cmds_str
            .iter()
            .filter_map(|c| match c.command {
                SynthCommand::NoteOn { channel, .. } => Some(channel),
                _ => None,
            })
            .collect();
        assert!(str_chs.contains(&1) && str_chs.contains(&2) && str_chs.contains(&10));
        assert!(!str_chs.contains(&0));
    }

    #[test]
    fn synthesize_piece_timeline_handles_all_real_repertoire_assets_cleanly() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/repertoire");
        let configured: BTreeSet<u8> = (0u8..=12).collect();
        let entries: Vec<_> = std::fs::read_dir(&dir)
            .expect("read assets/repertoire")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "json"))
            .collect();
        assert!(entries.len() >= 4);

        for entry in entries {
            let raw = std::fs::read_to_string(entry.path()).unwrap();
            let piece: ConcertPiece = serde_json::from_str(&raw).unwrap();
            let (cmds, dur_ms) =
                synthesize_piece_timeline(&piece, &PieceExportSnapshot::default(), &configured)
                    .unwrap_or_else(|e| panic!("failed {:?}: {e}", entry.path()));
            assert!(dur_ms > 1000.0, "{:?} duration too short", entry.path());

            let mut active = BTreeMap::<(u8, u8), i32>::new();
            let mut note_on_chs = BTreeSet::new();
            for c in &cmds {
                match c.command {
                    SynthCommand::NoteOn { channel, midi, .. } => {
                        *active.entry((channel, midi)).or_insert(0) += 1;
                        note_on_chs.insert(channel);
                    }
                    SynthCommand::NoteOff { channel, midi } => {
                        *active.entry((channel, midi)).or_insert(0) -= 1;
                    }
                    _ => {}
                }
            }
            for ((ch, midi), count) in active {
                assert_eq!(
                    count, 0,
                    "unbalanced NoteOn/NoteOff in {:?} on ch={ch} midi={midi}",
                    entry.path()
                );
            }
            for m in &piece.measures {
                for c in &m.chords {
                    if piece.default_channel_gains.get(&c.channel).copied().unwrap_or(1.0) > 0.05 {
                        assert!(
                            note_on_chs.contains(&c.channel),
                            "{:?} missing chord channel {} in {note_on_chs:?}",
                            entry.path(),
                            c.channel
                        );
                    }
                }
                for n in &m.melody {
                    if piece.default_channel_gains.get(&n.channel).copied().unwrap_or(1.0) > 0.05 {
                        assert!(
                            note_on_chs.contains(&n.channel),
                            "{:?} missing melody channel {} in {note_on_chs:?}",
                            entry.path(),
                            n.channel
                        );
                    }
                }
            }
        }
    }
}
