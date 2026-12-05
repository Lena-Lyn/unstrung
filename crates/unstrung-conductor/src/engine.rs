use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use unstrung_protocol::{
    ActionEvent, AnalogForceSample, BranchKind, BranchLeftEvent, BranchRightEvent, BranchSet,
    BreathTelemetry, ChordSpec, ConcertPiece, ConductorConfig, ConductorTelemetry, ControlFrame,
    ControlMode, HandKeyframe, HandRole, InstrumentBlend, InstrumentCategory, UnstrungActFile,
    MeasureBranch, MeasureScore, RawGamepadState, RawKeyEvent, RawMouseBaton, RecordAction,
    RelativeControlPoint, StepAdvancementMode, TransportAction, MARW_INPUT_DIM, MARW_OUTPUT_DIM,
};
use unstrung_theory::{
    apply_row_chord_color, build_unstrung_act, format_chord_symbol, generate_deterministic_branches,
    unstrung_act_to_action_sequence, scale_pitch_classes, solve_hand_keyframes,
    voice_chord_for_category, GateDecisionReason, PhraseArcShaper, PhraseElasticGate,
    PhraseVelocityContext, VoiceRole,
};

use crate::analog::{
    apply_axis_deadzone, chord_trigger_for_hex, map_pressure_to_cc11, merge_conductor_output,
    pad20_to_midi,
};
use crate::error::ConductorError;
use crate::kinematics::{
    ClusterHand, KeyImpulse, KeyInputOutcome, KinematicsSnapshot, KinematicsTracker,
};
use crate::marw_infer::MarwInferenceEngine;
use crate::recorder::ActionRecorder;
use crate::typing::{CompiledMeasure, TypingState};

/// Synthesizer command emitted deterministically by [`ConductorEngine`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SynthCommand {
    NoteOn {
        channel: u8,
        midi: u8,
        velocity: u8,
    },
    NoteOff {
        channel: u8,
        midi: u8,
    },
    ControlChange {
        channel: u8,
        cc: u8,
        value: f32,
    },
    PitchBend {
        channel: u8,
        value: f32,
    },
    AllNotesOff,
    SetBlend(InstrumentBlend),
    SetChannelGains(BTreeMap<u8, f32>),
}

pub type AudioCommand = SynthCommand;

/// Aggregate output returned synchronously from every [`ConductorEngine`] input or 100 Hz tick.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConductorOutput {
    pub audio_commands: Vec<SynthCommand>,
    pub action_events: Vec<ActionEvent>,
    pub telemetry: Option<ConductorTelemetry>,
    pub hand_keyframes: Vec<HandKeyframe>,
}

pub type ConductorStepOutput = ConductorOutput;

#[derive(Debug, Clone)]
enum PendingKind {
    NoteOn {
        hand: HandRole,
        channel: u8,
        midi: u8,
        velocity: u8,
        measure_index: u32,
        branch: BranchKind,
    },
    NoteOff {
        hand: HandRole,
        channel: u8,
        midi: u8,
        measure_index: u32,
        branch: BranchKind,
        audio_delay_ms: f64,
    },
    RestoreSustain {
        channels: Vec<u8>,
        value: f32,
    },
    BackspaceResolve {
        channels: Vec<u8>,
        retreat_midi: u8,
        target_midi: u8,
        measure_index: u32,
        branch: BranchKind,
        backspace_gen: u64,
    },
}

#[derive(Debug, Clone)]
struct PendingEvent {
    due_ms: f64,
    roll_gen: u64,
    kind: PendingKind,
}

#[derive(Debug, Clone)]
enum FlowPayload {
    Left(BranchLeftEvent),
    Right(BranchRightEvent),
}

#[derive(Debug, Clone)]
struct ScheduledFlowEvent {
    due_ms: f64,
    flow_gen: u64,
    hand: ClusterHand,
    imp: KeyImpulse,
    payload: FlowPayload,
}

#[derive(Debug, Clone)]
struct DelayedAudioCommand {
    due_ms: f64,
    roll_gen: u64,
    cmd: SynthCommand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ActiveNoteKey {
    channel: u8,
    midi: u8,
}

/// Real-time causal conductor engine — single source of truth for UNSTRUNG v4.1 performance state.
pub struct ConductorEngine {
    config: ConductorConfig,
    user_blend: InstrumentBlend,
    target_blend: InstrumentBlend,
    channel_categories: BTreeMap<u8, InstrumentCategory>,
    configured_channels: BTreeSet<u8>,
    piece_default_channels: BTreeMap<u8, f32>,
    piece_has_explicit_channels: bool,
    global_hid_active: bool,

    piece_id: String,
    piece_title: String,
    score_checksum: String,
    home_tonic_pc: u8,
    piece_is_minor: bool,
    base_bpm: f32,
    measures: Vec<CompiledMeasure>,

    measure_index: usize,
    left_index: usize,
    right_index: usize,
    active_branch: BranchKind,
    vamp_hold: bool,
    last_chord_symbol: String,
    harmonic_change_pulse: f32,
    live_chord: Option<ChordSpec>,
    last_chord_midis: Vec<u8>,
    active_pad_notes: Vec<(u8, u8)>,
    active_analog_pad_notes: BTreeMap<u8, Vec<(u8, u8)>>,
    active_analog_hex: Option<u8>,
    analog_hold_active: bool,
    analog_last_active_ms: f64,
    last_analog_pressure: f32,
    last_analog_expr: f32,
    last_analog_bend: f32,

    kinematics: KinematicsTracker,
    left_elastic_gate: PhraseElasticGate,
    right_elastic_gate: PhraseElasticGate,
    marw: MarwInferenceEngine,
    recorder: ActionRecorder,
    typing: TypingState,

    breath: BreathTelemetry,
    last_residual: [f32; MARW_OUTPUT_DIM],
    last_marw_sample: Option<([f32; MARW_INPUT_DIM], [f32; MARW_OUTPUT_DIM])>,
    last_sustain: f32,
    last_now_ms: f64,
    was_gate_open: bool,
    was_telemetry_active: bool,
    telemetry_counter: u8,
    last_trajectory_record_ms: f64,

    active_notes: BTreeSet<ActiveNoteKey>,
    pending_events: Vec<PendingEvent>,
    pending_flow_events: Vec<ScheduledFlowEvent>,
    delayed_audio_queue: VecDeque<DelayedAudioCommand>,
    roll_generation: u64,
    flow_generation: u64,

    // Right-hand 85% duration rapid-tap-to-accompaniment state.
    current_melody_dur_ms: f64,
    last_melody_onset_ms: Option<f64>,
    last_right_strike_advanced_melody: bool,
    rapid_accompaniment_count: u32,
    rapid_arp_cursor: usize,

    // Continuous 3D Phase Wheel state.
    phase_wheel_pos: f32,
    phase_wheel_slot: i64,
    phase_wheel_engaged: bool,

    // Showcase autonomous playback cursor (only active when mode == ShowcaseReplay && showcase_playing).
    showcase_playing: bool,
    showcase_last_tick_ms: Option<f64>,
    showcase_beat_in_measure: f32,
    showcase_left_cursor: usize,
    showcase_right_cursor: usize,
}

impl Default for ConductorEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ConductorEngine {
    pub fn new() -> Self {
        let cfg = ConductorConfig::default();
        let kinematics = KinematicsTracker::new(
            cfg.anti_mispress_ms,
            cfg.anti_mispress_mm,
            cfg.mouse_baton_enabled,
        );
        let channel_categories = default_channel_categories();

        Self {
            config: cfg,
            user_blend: InstrumentBlend::default(),
            target_blend: InstrumentBlend::default(),
            channel_categories,
            configured_channels: BTreeSet::new(),
            piece_default_channels: BTreeMap::new(),
            piece_has_explicit_channels: false,
            global_hid_active: false,
            piece_id: String::new(),
            piece_title: String::new(),
            score_checksum: String::new(),
            home_tonic_pc: 0,
            piece_is_minor: false,
            base_bpm: 80.0,
            measures: Vec::new(),
            measure_index: 0,
            left_index: 0,
            right_index: 0,
            active_branch: BranchKind::Standard,
            vamp_hold: false,
            last_chord_symbol: String::new(),
            harmonic_change_pulse: 0.0,
            live_chord: None,
            last_chord_midis: vec![48, 55, 60, 64, 67],
            active_pad_notes: Vec::new(),
            active_analog_pad_notes: BTreeMap::new(),
            active_analog_hex: None,
            analog_hold_active: false,
            analog_last_active_ms: -10_000.0,
            last_analog_pressure: 0.0,
            last_analog_expr: 0.82,
            last_analog_bend: 0.0,
            kinematics,
            left_elastic_gate: PhraseElasticGate::new(),
            right_elastic_gate: PhraseElasticGate::new(),
            marw: MarwInferenceEngine::neutral(),
            recorder: ActionRecorder::new(),
            typing: TypingState::default(),
            breath: BreathTelemetry::default(),
            last_residual: [0.0; MARW_OUTPUT_DIM],
            last_marw_sample: None,
            last_sustain: 0.0,
            last_now_ms: 0.0,
            was_gate_open: false,
            was_telemetry_active: false,
            telemetry_counter: 0,
            last_trajectory_record_ms: -1000.0,
            active_notes: BTreeSet::new(),
            pending_events: Vec::new(),
            pending_flow_events: Vec::new(),
            delayed_audio_queue: VecDeque::new(),
            roll_generation: 0,
            flow_generation: 0,
            current_melody_dur_ms: 0.0,
            last_melody_onset_ms: None,
            last_right_strike_advanced_melody: true,
            rapid_accompaniment_count: 0,
            rapid_arp_cursor: 0,
            phase_wheel_pos: 0.0,
            phase_wheel_slot: 0,
            phase_wheel_engaged: false,
            showcase_playing: false,
            showcase_last_tick_ms: None,
            showcase_beat_in_measure: 0.0,
            showcase_left_cursor: 0,
            showcase_right_cursor: 0,
        }
    }

    pub fn piece_id(&self) -> &str {
        &self.piece_id
    }

    pub fn config(&self) -> &ConductorConfig {
        &self.config
    }

    pub fn measure_index(&self) -> usize {
        self.measure_index
    }

    pub fn right_index(&self) -> usize {
        self.right_index
    }

    pub fn active_branch(&self) -> BranchKind {
        self.active_branch
    }

    pub fn active_note_count(&self) -> usize {
        self.active_notes.len()
    }

    pub fn rapid_accompaniment_count(&self) -> u32 {
        self.rapid_accompaniment_count
    }

    pub fn recorder(&self) -> &ActionRecorder {
        &self.recorder
    }

    pub fn recorder_mut(&mut self) -> &mut ActionRecorder {
        &mut self.recorder
    }

    pub fn user_blend(&self) -> InstrumentBlend {
        self.user_blend.clone()
    }

    /// Captures a lightweight snapshot of the active blend, category map, phrase shaping, and
    /// cached branches for lock-free offline audio export.
    pub fn export_snapshot(&self, target_piece_id: &str, persisted_measure_count: usize) -> crate::export::PieceExportSnapshot {
        let same_piece = !target_piece_id.is_empty() && self.piece_id == target_piece_id;
        let mut cached_branches = BTreeMap::new();
        let mut extra_measures = Vec::new();
        if same_piece {
            for (idx, m) in self.measures.iter().enumerate() {
                cached_branches.insert(m.measure_index, m.branches.clone());
                if idx >= persisted_measure_count {
                    extra_measures.push(crate::export::ExtraCompiledMeasure {
                        measure_index: m.measure_index,
                        beats_per_measure: m.beats_per_measure,
                        rubato_factor: m.rubato_factor,
                        pedal_refresh: true,
                        branches: m.branches.clone(),
                    });
                }
            }
        }
        crate::export::PieceExportSnapshot {
            active_branch: if same_piece {
                self.active_branch
            } else {
                BranchKind::Standard
            },
            blend: if same_piece {
                self.user_blend.clone()
            } else {
                InstrumentBlend::default()
            },
            channel_categories: self.channel_categories.clone(),
            phrase_shaping: self.config.phrase_shaping.clone(),
            cached_branches,
            extra_measures,
        }
    }

    pub fn set_marw_weights(&mut self, weights: unstrung_protocol::MarwWeights) {
        self.marw.set_weights(weights);
    }

    /// Returns the most recent active `(frame_48, ref_residual_8)` pair built directly from
    /// [`Self::build_marw_input`] and score-derived [`Self::compute_reference_residual`].
    pub fn last_marw_sample(&self) -> Option<([f32; MARW_INPUT_DIM], [f32; MARW_OUTPUT_DIM])> {
        self.last_marw_sample
    }

    pub fn set_channel_categories(&mut self, categories: BTreeMap<u8, InstrumentCategory>) {
        if categories.is_empty() {
            self.configured_channels.clear();
        } else {
            self.configured_channels = categories.keys().copied().filter(|&c| c <= 15).collect();
            self.channel_categories = categories;
        }
    }

    pub fn piece_default_channels(&self) -> &BTreeMap<u8, f32> {
        &self.piece_default_channels
    }

    fn is_channel_configured(&self, channel: u8) -> bool {
        channel <= 15
            && (self.configured_channels.is_empty() || self.configured_channels.contains(&channel))
    }

    fn resolve_channel(&self, raw_channel: u8) -> u8 {
        let ch = raw_channel.min(15);
        if self.is_channel_configured(ch) {
            ch
        } else {
            0
        }
    }

    fn is_sustain_channel(&self, channel: u8) -> bool {
        channel == 0
            || matches!(
                self.category_for_channel(channel),
                InstrumentCategory::Keyboard | InstrumentCategory::PluckedString
            )
    }

    fn emit_sustain_with_primary(
        &mut self,
        primary_ch: u8,
        value: f32,
        now_ms: f64,
        out: &mut ConductorOutput,
    ) {
        self.emit_sustain(0, value, now_ms, out);
        if primary_ch != 0 && self.is_sustain_channel(primary_ch) {
            self.emit_cc(primary_ch, 64, value, now_ms, out);
        }
    }

    pub fn set_global_hid_active(&mut self, active: bool) {
        self.global_hid_active = active;
    }

    pub fn set_channel_gains(&mut self, gains: BTreeMap<u8, f32>) -> ConductorOutput {
        let mut sanitized = BTreeMap::new();
        for (ch, raw_gain) in gains {
            if ch <= 15 && raw_gain.is_finite() {
                let clamped = raw_gain.clamp(0.0, 1.5);
                self.user_blend.set_channel_gain(ch, clamped);
                self.target_blend.set_channel_gain(ch, clamped);
                sanitized.insert(ch, clamped);
            }
        }
        let kin = self.kinematics.tick(self.last_now_ms);
        let gate_open = self.was_gate_open;
        ConductorOutput {
            audio_commands: vec![SynthCommand::SetChannelGains(sanitized)],
            telemetry: Some(self.build_telemetry(&kin, gate_open)),
            ..Default::default()
        }
    }

    /// Loads a [`ConcertPiece`] onto the stage, compiles deterministic 7-branch voicings,
    /// stops any prior ringing voices, and emits an immediate fresh telemetry frame.
    pub fn load_piece(&mut self, piece: ConcertPiece) -> ConductorOutput {
        let mut out = ConductorOutput::default();
        self.release_all_notes(true, self.last_now_ms, &mut out);
        out.audio_commands.push(SynthCommand::AllNotesOff);

        self.piece_id = piece.id.clone();
        self.piece_title = piece.title.clone();
        self.score_checksum = compute_piece_checksum(&piece);
        self.home_tonic_pc = piece.home_tonic_pc % 12;
        self.piece_is_minor = piece.is_minor_mode;
        self.base_bpm = if piece.base_bpm.is_finite() && piece.base_bpm > 0.0 {
            piece.base_bpm.clamp(30.0, 240.0)
        } else {
            80.0
        };
        self.measures =
            Self::compile_measures(&piece.measures, self.home_tonic_pc, self.piece_is_minor, 0);
        self.piece_has_explicit_channels =
            piece.source != unstrung_protocol::PieceSource::MidiImport
                && piece.measures.iter().any(|m| {
                    m.chords.iter().any(|c| c.channel > 0)
                        || m.melody.iter().any(|n| n.channel > 0)
                });

        let mut resolved_gains = BTreeMap::new();
        if !piece.default_channel_gains.is_empty() {
            for (&raw_ch, &raw_gain) in &piece.default_channel_gains {
                if raw_ch <= 15 && raw_gain.is_finite() {
                    let clamped = raw_gain.clamp(0.0, 1.5);
                    let target_ch = self.resolve_channel(raw_ch);
                    resolved_gains
                        .entry(target_ch)
                        .and_modify(|cur: &mut f32| *cur = cur.max(clamped))
                        .or_insert(clamped);
                }
            }
            if resolved_gains.is_empty() {
                resolved_gains.insert(0, 1.0);
            }
        } else if piece.source != unstrung_protocol::PieceSource::MidiImport {
            let mut has_non_zero = false;
            let mut accomp_chs = BTreeSet::new();
            let mut lead_chs = BTreeSet::new();
            for m in &piece.measures {
                for c in &m.chords {
                    if c.channel > 0 {
                        has_non_zero = true;
                    }
                    if c.channel <= 15 {
                        accomp_chs.insert(self.resolve_channel(c.channel));
                    }
                }
                for n in &m.melody {
                    if n.channel > 0 {
                        has_non_zero = true;
                    }
                    if n.channel <= 15 {
                        lead_chs.insert(self.resolve_channel(n.channel));
                    }
                }
            }
            if has_non_zero {
                for ch in accomp_chs {
                    resolved_gains.insert(ch, 0.70);
                }
                for ch in lead_chs {
                    resolved_gains.insert(ch, 0.90);
                }
            } else {
                resolved_gains.insert(0, 1.0);
            }
        } else {
            resolved_gains.insert(0, 1.0);
        }

        self.piece_default_channels = resolved_gains.clone();
        let mut sanitized_gains = BTreeMap::new();
        for ch in 0u8..16 {
            let g = resolved_gains.get(&ch).copied().unwrap_or(0.0).clamp(0.0, 1.5);
            self.user_blend.set_channel_gain(ch, g);
            self.target_blend.set_channel_gain(ch, g);
            sanitized_gains.insert(ch, g);
        }
        out.audio_commands
            .push(SynthCommand::SetChannelGains(sanitized_gains));

        self.reset_performance_cursors();
        self.typing.rebuild_steps(&self.measures);

        let root_pc = (self.home_tonic_pc
            + self
                .measures
                .first()
                .map(|m| m.chord_spec.root_rel_pc)
                .unwrap_or(0))
            % 12;
        let quality = self
            .measures
            .first()
            .map(|m| m.chord_spec.quality.as_str())
            .unwrap_or(if self.piece_is_minor { "min" } else { "maj" });
        self.last_chord_midis = apply_row_chord_color(48 + root_pc, quality, 0);
        if let Some(m0) = self.measures.first() {
            self.last_chord_symbol = m0.chord_symbol.clone();
        }

        let kin = self.kinematics.tick(self.last_now_ms);
        out.telemetry = Some(self.build_telemetry(&kin, false));
        out
    }

    fn reset_performance_cursors(&mut self) {
        self.measure_index = 0;
        self.left_index = 0;
        self.right_index = 0;
        self.typing.reset_cursor();
        self.last_chord_symbol.clear();
        self.live_chord = None;
        self.active_pad_notes.clear();
        self.active_analog_pad_notes.clear();
        self.active_analog_hex = None;
        self.analog_hold_active = false;
        self.analog_last_active_ms = -10_000.0;
        self.last_analog_pressure = 0.0;
        self.last_analog_expr = 0.82;
        self.last_analog_bend = 0.0;
        self.current_melody_dur_ms = 0.0;
        self.last_melody_onset_ms = None;
        self.last_right_strike_advanced_melody = true;
        self.rapid_accompaniment_count = 0;
        self.rapid_arp_cursor = 0;
        self.phase_wheel_pos = 0.0;
        self.phase_wheel_slot = 0;
        self.phase_wheel_engaged = false;
        self.showcase_beat_in_measure = 0.0;
        self.showcase_left_cursor = 0;
        self.showcase_right_cursor = 0;
        self.showcase_last_tick_ms = None;
        self.left_elastic_gate.reset();
        self.right_elastic_gate.reset();
        self.roll_generation = self.roll_generation.wrapping_add(1);
        self.pending_events.clear();
        self.pending_flow_events.clear();
        self.delayed_audio_queue.clear();
    }

    pub fn set_config(&mut self, mut config: ConductorConfig, now_ms: f64) -> ConductorOutput {
        self.last_now_ms = now_ms;
        let prev_mode = self.config.mode;
        config.typing_sustain_hold_sec = config.typing_sustain_hold_sec.clamp(0.15, 10.0);
        config.typing_fade_out_sec = config.typing_fade_out_sec.clamp(0.25, 15.0);
        config.broadcast_delay_ms = if config.broadcast_delay_ms.is_finite() {
            config.broadcast_delay_ms.clamp(0.0, 2000.0)
        } else {
            240.0
        };
        self.kinematics.update_config(
            config.anti_mispress_ms,
            config.anti_mispress_mm,
            config.mouse_baton_enabled,
        );
        self.config = config;

        let mut out = ConductorOutput::default();
        if self.config.mode != prev_mode {
            self.kinematics.clear_held_keys();
            self.left_elastic_gate.reset();
            self.right_elastic_gate.reset();
            self.typing
                .reset_for_mode_switch(self.config.mode == ControlMode::TypingMusic);
            self.showcase_playing = self.config.mode == ControlMode::ShowcaseReplay;
            self.showcase_last_tick_ms = None;
            self.release_all_notes(true, now_ms, &mut out);
        }
        out
    }

    pub fn set_instrument_blend(&mut self, mut blend: InstrumentBlend) -> ConductorOutput {
        Self::sync_blend_channels(&mut blend);
        self.user_blend = blend.clone();
        self.target_blend = blend;
        let boost = if self.config.mode == ControlMode::TypingMusic {
            self.typing.strings_boost()
        } else {
            0.0
        };
        let eff = TypingState::effective_blend(&self.user_blend, boost);
        let kin = self.kinematics.tick(self.last_now_ms);
        ConductorOutput {
            audio_commands: vec![SynthCommand::SetBlend(eff)],
            telemetry: Some(self.build_telemetry(&kin, self.was_gate_open)),
            ..Default::default()
        }
    }

    fn sync_blend_channels(blend: &mut InstrumentBlend) {
        let legacy = [
            (0u8, blend.piano),
            (1u8, blend.strings),
            (2u8, blend.erhu),
            (3u8, blend.guzheng),
            (4u8, blend.clarinet),
        ];
        for (ch, val) in legacy {
            let clamped = val.clamp(0.0, 1.5);
            if ch == 0 {
                if (blend.piano - 1.0).abs() > 1e-4
                    && blend.channel_gains.get(&0).copied() == Some(1.0)
                {
                    blend.channel_gains.insert(0, clamped);
                } else {
                    blend.piano = blend.gain_for_channel(0);
                }
            } else if !blend.channel_gains.contains_key(&ch) && clamped > 0.001 {
                blend.channel_gains.insert(ch, clamped);
            } else if let Some(&g) = blend.channel_gains.get(&ch) {
                match ch {
                    1 => blend.strings = g.clamp(0.0, 1.5),
                    2 => blend.erhu = g.clamp(0.0, 1.5),
                    3 => blend.guzheng = g.clamp(0.0, 1.5),
                    4 => blend.clarinet = g.clamp(0.0, 1.5),
                    _ => {}
                }
            }
        }
    }

    pub fn set_active_branch(&mut self, branch: BranchKind, vamp_hold: Option<bool>) {
        self.active_branch = branch;
        if let Some(vh) = vamp_hold {
            self.vamp_hold = vh;
        }
    }

    pub fn update_branch_cache(
        &mut self,
        piece_id: &str,
        measure_index: u32,
        branches: BranchSet,
    ) -> bool {
        if !self.piece_id.is_empty() && piece_id != self.piece_id {
            return false;
        }
        let target = self
            .measures
            .iter_mut()
            .find(|m| m.measure_index == measure_index);
        let Some(m) = target else {
            return false;
        };
        for (k, br) in branches {
            m.branches.insert(k, br);
        }
        self.typing.rebuild_steps(&self.measures);
        true
    }

    pub fn append_composed_measures(
        &mut self,
        piece_id: &str,
        measures: Vec<MeasureScore>,
        recommended_branch: BranchKind,
        mut instrument_blend: InstrumentBlend,
        _mood_label: &str,
    ) -> bool {
        if !piece_id.is_empty() && !self.piece_id.is_empty() && piece_id != self.piece_id {
            return false;
        }
        if self.piece_id.is_empty() && !piece_id.is_empty() {
            self.piece_id = piece_id.to_string();
        }
        if !measures.is_empty() {
            let offset = self.measures.len() as u32;
            let compiled = Self::compile_measures(
                &measures,
                self.home_tonic_pc,
                self.piece_is_minor,
                offset,
            );
            const MAX_MEASURES: usize = 2000;
            if self.measures.len() + compiled.len() > MAX_MEASURES {
                let drop_n = (self.measures.len() + compiled.len()) - MAX_MEASURES;
                let actual_drop = drop_n.min(self.measures.len());
                self.measures.drain(0..actual_drop);
                self.measure_index = self.measure_index.saturating_sub(actual_drop);
            }
            self.measures.extend(compiled);
            self.typing.rebuild_steps(&self.measures);
        }
        self.active_branch = recommended_branch;
        self.typing
            .on_llm_branch_hint(self.config.typing_sub_mode, recommended_branch);
        Self::sync_blend_channels(&mut instrument_blend);
        for ch in 0u8..16 {
            let cur = self.user_blend.gain_for_channel(ch);
            let tgt = instrument_blend.gain_for_channel(ch);
            if (cur - tgt).abs() > 0.001 || instrument_blend.channel_gains.contains_key(&ch) {
                self.user_blend.set_channel_gain(ch, cur + (tgt - cur) * 0.45);
            }
        }
        self.target_blend = instrument_blend;
        true
    }

    pub fn transport(
        &mut self,
        action: TransportAction,
        measure_index: Option<u32>,
        now_ms: f64,
    ) -> ConductorOutput {
        self.last_now_ms = now_ms;
        let mut out = ConductorOutput::default();
        match action {
            TransportAction::Play => {
                if self.config.mode != ControlMode::ShowcaseReplay {
                    self.config.mode = ControlMode::ShowcaseReplay;
                    self.kinematics.clear_held_keys();
                    self.left_elastic_gate.reset();
                    self.right_elastic_gate.reset();
                    self.typing.reset_for_mode_switch(false);
                    self.release_all_notes(true, now_ms, &mut out);
                }
                self.showcase_playing = true;
                self.showcase_last_tick_ms = Some(now_ms);
                let kin = self.kinematics.tick(now_ms);
                out.telemetry = Some(self.build_telemetry(&kin, true));
            }
            TransportAction::Pause => {
                self.showcase_playing = false;
                self.showcase_last_tick_ms = None;
                self.release_all_notes(true, now_ms, &mut out);
                let kin = self.kinematics.tick(now_ms);
                out.telemetry = Some(self.build_telemetry(&kin, false));
            }
            TransportAction::Reset => {
                self.showcase_playing = false;
                self.reset_performance_cursors();
                self.release_all_notes(true, now_ms, &mut out);
                let kin = self.kinematics.tick(now_ms);
                out.telemetry = Some(self.build_telemetry(&kin, false));
            }
            TransportAction::SeekMeasure => {
                if let Some(idx) = measure_index
                    && !self.measures.is_empty()
                {
                    let clamped = (idx as usize).min(self.measures.len() - 1);
                    self.measure_index = clamped;
                    self.left_index = 0;
                    self.right_index = 0;
                    self.live_chord = None;
                    self.showcase_beat_in_measure = 0.0;
                    self.showcase_left_cursor = 0;
                    self.showcase_right_cursor = 0;
                    self.typing.seek_measure(idx);
                    self.release_all_notes(true, now_ms, &mut out);
                }
            }
        }
        out
    }

    pub fn handle_record_action(
        &mut self,
        action: RecordAction,
        now_ms: f64,
    ) -> Result<ConductorOutput, ConductorError> {
        self.last_now_ms = now_ms;
        let mut out = ConductorOutput::default();
        match action {
            RecordAction::Start => {
                self.recorder
                    .start_recording(now_ms, &self.piece_id, &self.piece_title, self.base_bpm);
            }
            RecordAction::Stop => {
                self.recorder.stop_recording(now_ms);
            }
            RecordAction::Clear => {
                self.recorder.clear();
                self.release_all_notes(true, now_ms, &mut out);
            }
            RecordAction::Replay => {
                self.release_all_notes(true, now_ms, &mut out);
                self.showcase_playing = false;
                self.recorder.start_replay(now_ms)?;
            }
        }
        Ok(out)
    }

    /// Exports a 4-layer `.unstrung-act` file (info, relative gesture trajectory, sound events,
    /// and biomechanically solved 10-finger `HandKeyframe`s).
    pub fn export_unstrung_act(&self) -> UnstrungActFile {
        let seq = self.recorder.snapshot(self.last_now_ms);
        build_unstrung_act(
            &seq,
            self.recorder.trajectory(),
            &self.score_checksum,
            self.config.broadcast_delay_ms,
        )
    }

    /// Imports a 4-layer `.unstrung-act` recording into the recorder for deterministic replay.
    pub fn import_unstrung_act(&mut self, act: UnstrungActFile) {
        let seq = unstrung_act_to_action_sequence(&act);
        if let Err(err) = self.recorder.load_sequence(seq) {
            tracing::warn!("ignoring invalid .unstrung-act import: {err}");
            return;
        }
        self.recorder.set_trajectory(act.relative_trajectory);
        if !act.score_checksum.is_empty() {
            self.score_checksum = act.score_checksum;
        }
        if act.broadcast_delay_ms.is_finite() && act.broadcast_delay_ms >= 0.0 {
            self.config.broadcast_delay_ms = act.broadcast_delay_ms.clamp(0.0, 2000.0);
        }
    }

    pub fn update_breath(&mut self, active: bool, rms: f32, rel_pitch_semi: f32, vibrato: f32) {
        self.breath = BreathTelemetry {
            active,
            rms: if rms.is_finite() { rms.clamp(0.0, 1.0) } else { 0.0 },
            rel_pitch_semi: if rel_pitch_semi.is_finite() {
                rel_pitch_semi.clamp(-24.0, 24.0)
            } else {
                0.0
            },
            vibrato: if vibrato.is_finite() {
                vibrato.clamp(0.0, 1.0)
            } else {
                0.0
            },
        };
    }

    pub fn handle_mouse_baton(&mut self, baton: &RawMouseBaton, now_ms: f64) -> ConductorOutput {
        self.last_now_ms = now_ms;
        let mut out = ConductorOutput::default();
        let (sus_opt, vamp_opt) = self.kinematics.handle_mouse_baton(baton, now_ms);
        if self.config.mode != ControlMode::TypingMusic {
            if let Some(sus) = sus_opt {
                self.emit_sustain(0, sus, now_ms, &mut out);
            }
            if let Some(vamp) = vamp_opt {
                self.vamp_hold = vamp;
            }
        }
        out
    }

    pub fn handle_gamepad(&mut self, state: &RawGamepadState, now_ms: f64) {
        self.last_now_ms = now_ms;
        self.kinematics.handle_gamepad(state, now_ms);
    }

    pub fn handle_direct_note(
        &mut self,
        channel: u8,
        midi: u8,
        velocity: u8,
        is_note_on: bool,
        now_ms: f64,
    ) -> Result<ConductorOutput, ConductorError> {
        self.last_now_ms = now_ms;
        if channel > 15 {
            return Err(ConductorError::InvalidChannel(channel));
        }
        if midi > 127 {
            return Err(ConductorError::InvalidNote(midi));
        }
        let mut out = ConductorOutput::default();
        let m_idx = self.current_measure_u32();
        let br = self.active_branch;
        if is_note_on && velocity > 0 {
            self.emit_note_on(
                HandRole::Direct,
                channel,
                midi,
                velocity.min(127),
                m_idx,
                br,
                now_ms,
                &mut out,
            );
        } else {
            self.emit_note_off(HandRole::Direct, channel, midi, m_idx, br, now_ms, &mut out);
        }
        Ok(out)
    }

    /// Triggers a harmonic chord pad across all active instrument channels using idiomatic
    /// category voicings and updates live chord telemetry immediately.
    pub fn trigger_chord_pad(
        &mut self,
        root_rel_pc: u8,
        quality: &str,
        velocity: u8,
        is_note_on: bool,
        now_ms: f64,
    ) -> ConductorOutput {
        self.last_now_ms = now_ms;
        let mut out = ConductorOutput::default();
        let m_idx = self.current_measure_u32();
        let br = self.active_branch;

        let prev_pad = std::mem::take(&mut self.active_pad_notes);
        for (ch, midi) in prev_pad {
            let role = if ch == 0 {
                HandRole::Left
            } else {
                HandRole::Ensemble
            };
            self.emit_note_off(role, ch, midi, m_idx, br, now_ms, &mut out);
        }

        if !is_note_on || velocity == 0 {
            let kin = self.kinematics.tick(now_ms);
            out.telemetry = Some(self.build_telemetry(&kin, !self.active_notes.is_empty()));
            return out;
        }

        let rel_pc = root_rel_pc % 12;
        let clean_quality = if quality.trim().is_empty() {
            "maj"
        } else {
            quality.trim()
        };
        let abs_root_pc = (self.home_tonic_pc + rel_pc) % 12;
        let scale = scale_pitch_classes(self.home_tonic_pc, self.piece_is_minor);
        let is_borrowed = !scale.contains(&abs_root_pc)
            || unstrung_theory::chord_pc_intervals(clean_quality)
                .iter()
                .any(|&iv| !scale.contains(&((abs_root_pc + iv) % 12)));

        let tension = match clean_quality.to_ascii_lowercase().as_str() {
            "dom7" | "dim7" | "m7b5" => 0.72,
            "maj7" | "min7" | "m7" | "add9" | "sus4" | "sus2" => 0.36,
            _ if rel_pc == 7 => 0.62,
            _ if rel_pc == 0 => 0.16,
            _ => 0.44,
        };
        let tension_phase = if rel_pc == 0 {
            "home"
        } else if rel_pc == 7 {
            "critical"
        } else {
            "departing"
        }
        .to_string();

        let mut spec = ChordSpec {
            root_rel_pc: rel_pc,
            quality: clean_quality.to_string(),
            bass_rel_pc: None,
            roman: roman_for_degree(rel_pc, clean_quality, self.piece_is_minor),
            is_borrowed,
            tension,
            tension_phase,
        };
        let chord_symbol = format_chord_symbol(self.home_tonic_pc, &spec);
        if spec.roman.is_empty() {
            spec.roman = chord_symbol.clone();
        }
        self.live_chord = Some(spec);
        self.last_chord_symbol = chord_symbol;
        self.harmonic_change_pulse = 1.0;

        let row_color = if self.config.row_chord_color_shift {
            self.kinematics.left_row_color()
        } else {
            0
        };
        let base_midis = apply_row_chord_color(48 + abs_root_pc, clean_quality, row_color);
        self.last_chord_midis = base_midis.clone();

        let base_vel = velocity.clamp(16, 127) as f32;
        for (ch, gain) in self.active_channels_with_hints(None) {
            let cat = self.category_for_channel(ch);
            let voiced = voice_chord_for_category(&base_midis, &[], cat);
            let role = if ch == 0 {
                HandRole::Left
            } else {
                HandRole::Ensemble
            };
            let cat_scale = match cat {
                InstrumentCategory::Percussion => 0.62,
                InstrumentCategory::BowedString => 0.78,
                InstrumentCategory::Bass => 0.92,
                _ => 0.88,
            };
            let ch_vel = ((base_vel * cat_scale * gain.clamp(0.35, 1.15)).round() as i32)
                .clamp(18, 127) as u8;
            for midi in voiced {
                self.emit_note_on(role, ch, midi, ch_vel, m_idx, br, now_ms, &mut out);
                self.active_pad_notes.push((ch, midi));
            }
        }

        let kin = self.kinematics.tick(now_ms);
        let u = self.build_marw_input(&kin);
        self.last_marw_sample = Some((u, self.compute_reference_residual()));
        if self.recorder.is_recording() {
            self.record_trajectory_snapshot(&kin, now_ms);
        }
        out.telemetry = Some(self.build_telemetry(&kin, true));
        out
    }

    /// Advances the continuous 3D phase wheel cursor across the active chord's arpeggio pool
    /// and emits crisp multi-channel plucked/keyboard arpeggio triggers.
    pub fn handle_phase_wheel(
        &mut self,
        delta: f32,
        velocity: u8,
        now_ms: f64,
    ) -> ConductorOutput {
        self.last_now_ms = now_ms;
        let mut out = ConductorOutput::default();
        if !delta.is_finite() || delta.abs() < 1e-6 {
            return out;
        }

        let pool = self.active_chord_pool();
        if pool.is_empty() {
            return out;
        }

        const SLOTS_PER_REV: f32 = 8.0;
        self.phase_wheel_pos += delta;
        let target_slot = (self.phase_wheel_pos * SLOTS_PER_REV).floor() as i64;
        let dir: i64 = if delta >= 0.0 { 1 } else { -1 };

        let prev_slot = if !self.phase_wheel_engaged {
            self.phase_wheel_engaged = true;
            if delta.abs() >= 0.04 {
                target_slot - dir
            } else {
                self.phase_wheel_slot = target_slot;
                return out;
            }
        } else {
            self.phase_wheel_slot
        };

        if target_slot == prev_slot {
            return out;
        }

        let steps = (target_slot - prev_slot).abs().min(3);
        let m_idx = self.current_measure_u32();
        let br = self.active_branch;
        self.roll_generation = self.roll_generation.wrapping_add(1);
        let roll_gen = self.roll_generation;

        let active = self.active_channels_with_hints(None);
        let mut arp_targets: Vec<(u8, f32)> = active
            .iter()
            .copied()
            .filter(|&(ch, _)| {
                matches!(
                    self.category_for_channel(ch),
                    InstrumentCategory::Keyboard
                        | InstrumentCategory::PluckedString
                        | InstrumentCategory::Synth
                )
            })
            .collect();
        if arp_targets.is_empty() {
            arp_targets = active;
        }

        let vel_base = velocity.clamp(24, 127) as f32;
        for step_i in 1..=steps {
            let slot = prev_slot + dir * step_i;
            self.phase_wheel_slot = slot;
            let tone = pool[slot.rem_euclid(pool.len() as i64) as usize];

            for &(ch, gain) in &arp_targets {
                let cat = self.category_for_channel(ch);
                let notes = voice_chord_for_category(&[tone], &[tone], cat);
                let midi = notes.first().copied().unwrap_or(tone);
                let role = if ch == 0 { HandRole::Direct } else { HandRole::Ensemble };
                if self.active_notes.contains(&ActiveNoteKey { channel: ch, midi }) {
                    self.emit_note_off(role, ch, midi, m_idx, br, now_ms, &mut out);
                }
                let vel = ((vel_base * (0.78 + 0.14 * (step_i as f32)) * gain.min(1.15)).round() as i32).clamp(28, 124) as u8;
                self.emit_timed_note(role, ch, midi, vel, 260.0, m_idx, br, roll_gen, now_ms, &mut out);
            }
        }

        let kin = self.kinematics.tick(now_ms);
        let u = self.build_marw_input(&kin);
        self.last_marw_sample = Some((u, self.compute_reference_residual()));
        if self.recorder.is_recording() {
            self.record_trajectory_snapshot(&kin, now_ms);
        }
        out.telemetry = Some(self.build_telemetry(&kin, true));
        out
    }

    /// Alias for [`Self::handle_phase_wheel`] advancing the continuous phase wheel.
    pub fn trigger_phase_wheel(
        &mut self,
        delta: f32,
        velocity: u8,
        now_ms: f64,
    ) -> ConductorStepOutput {
        self.handle_phase_wheel(delta, velocity, now_ms)
    }

    /// Maps a continuous analog force sample (`0..1` pressure, `x` pitch bend, `pedal`,
    /// `wheel_delta`, optional `hex_index` or `pad_index`) into expressive synthesizer commands.
    pub fn handle_analog_force(&mut self, sample: &AnalogForceSample) -> ConductorStepOutput {
        let now_ms = if sample.timestamp_ms.is_finite() && sample.timestamp_ms > 0.0 {
            sample.timestamp_ms
        } else {
            self.last_now_ms
        };
        self.handle_analog_force_at(sample, now_ms)
    }

    /// Same as [`Self::handle_analog_force`], using an explicit monotonic `now_ms`.
    pub fn handle_analog_force_at(
        &mut self,
        sample: &AnalogForceSample,
        now_ms: f64,
    ) -> ConductorStepOutput {
        self.last_now_ms = now_ms;
        let mut out = ConductorOutput::default();

        let pressure = if sample.pressure.is_finite() {
            sample.pressure.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let contact_area = if sample.contact_area.is_finite() {
            sample.contact_area.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let expr = map_pressure_to_cc11(pressure, contact_area);
        let bend = apply_axis_deadzone(sample.x);
        let timbre_y = if sample.y.is_finite() && sample.y.abs() > 0.02 {
            Some((sample.y.clamp(-1.0, 1.0) * 0.5 + 0.5).clamp(0.0, 1.0))
        } else {
            None
        };
        let pedal = sample
            .pedal
            .filter(|p| p.is_finite())
            .map(|p| p.clamp(0.0, 1.0));

        if let Some(hex_idx) = sample.hex_index
            && usize::from(hex_idx) < crate::analog::TONNETZ_HEX_COUNT
        {
            if pressure >= 0.05 {
                if self.active_analog_hex != Some(hex_idx) {
                    let vel = ((24.0 + pressure * 103.0).round() as i32).clamp(24, 127) as u8;
                    let sub = self.trigger_tonnetz_hex(hex_idx, vel, true, now_ms);
                    merge_conductor_output(&mut out, sub);
                    self.active_analog_hex = Some(hex_idx);
                }
            } else if self.active_analog_hex == Some(hex_idx) {
                let sub = self.trigger_tonnetz_hex(hex_idx, 0, false, now_ms);
                merge_conductor_output(&mut out, sub);
                self.active_analog_hex = None;
            }
        }

        if let Some(pad_idx) = sample.pad_index
            && usize::from(pad_idx) < crate::analog::MELODY_PAD_COUNT
        {
            if pressure >= 0.05 {
                if !self.active_analog_pad_notes.contains_key(&pad_idx) {
                    let vel = ((24.0 + pressure * 103.0).round() as i32).clamp(24, 127) as u8;
                    let sub = self.trigger_melodic_pad(pad_idx, vel, true, now_ms);
                    merge_conductor_output(&mut out, sub);
                }
            } else if self.active_analog_pad_notes.contains_key(&pad_idx) {
                let sub = self.trigger_melodic_pad(pad_idx, 0, false, now_ms);
                merge_conductor_output(&mut out, sub);
            }
        }

        let active_hold = pressure > 0.05
            || pedal.is_some_and(|p| p > 0.05)
            || !self.active_pad_notes.is_empty()
            || !self.active_analog_pad_notes.is_empty();

        self.apply_continuous_analog_axes(
            expr,
            bend,
            timbre_y,
            pedal,
            pressure,
            active_hold,
            now_ms,
            &mut out,
        );

        if sample.wheel_delta.is_finite() && sample.wheel_delta.abs() > 0.0005 {
            let wheel_vel =
                ((38.0 + pressure.max(0.35) * 86.0).round() as i32).clamp(24, 124) as u8;
            let sub = self.handle_phase_wheel(sample.wheel_delta, wheel_vel, now_ms);
            merge_conductor_output(&mut out, sub);
        }

        let gate_open = active_hold || !self.active_notes.is_empty();
        out.telemetry = Some(self.snapshot_telemetry(gate_open, now_ms));
        out
    }

    /// Triggers or releases one of the 30 symmetric Tonnetz chord hex pads.
    pub fn trigger_tonnetz_hex(
        &mut self,
        hex_index: u8,
        velocity: u8,
        is_note_on: bool,
        now_ms: f64,
    ) -> ConductorStepOutput {
        let Some((root_rel_pc, quality, _is_borrowed)) = chord_trigger_for_hex(hex_index) else {
            return ConductorOutput::default();
        };
        if !is_note_on {
            self.active_analog_hex = None;
        } else {
            self.active_analog_hex = Some(hex_index);
        }
        self.trigger_chord_pad(root_rel_pc, quality, velocity, is_note_on, now_ms)
    }

    /// Triggers or releases one of the 20 right-hand melodic pads (`pad20ToMidi` mapping).
    pub fn trigger_melodic_pad(
        &mut self,
        pad_index: u8,
        velocity: u8,
        is_note_on: bool,
        now_ms: f64,
    ) -> ConductorStepOutput {
        self.last_now_ms = now_ms;
        let mut out = ConductorOutput::default();
        let m_idx = self.current_measure_u32();
        let br = self.active_branch;

        if let Some(prev_notes) = self.active_analog_pad_notes.remove(&pad_index) {
            for (ch, midi) in prev_notes {
                let role = if ch == 0 {
                    HandRole::Right
                } else {
                    HandRole::Ensemble
                };
                self.emit_note_off(role, ch, midi, m_idx, br, now_ms, &mut out);
            }
        }

        if !is_note_on || velocity == 0 {
            let kin = self.kinematics.tick(now_ms);
            out.telemetry = Some(self.build_telemetry(&kin, !self.active_notes.is_empty()));
            return out;
        }

        let oct_shift = if self.config.right_hand_octave_drift {
            self.kinematics.right_octave_shift()
        } else {
            0
        };
        let Some(midi) = pad20_to_midi(pad_index, self.home_tonic_pc, oct_shift) else {
            return out;
        };

        let mut active_channels = self.active_channels_with_hints(None);
        if active_channels.is_empty() {
            active_channels.push((0, 1.0));
        }

        let base_vel = velocity.clamp(16, 127) as f32;
        let mut emitted = Vec::new();
        for (ch, gain) in active_channels {
            let cat = self.category_for_channel(ch);
            if matches!(cat, InstrumentCategory::Bass | InstrumentCategory::Percussion) {
                continue;
            }
            let voiced = voice_chord_for_category(&[], &[midi], cat);
            let ch_vel = ((base_vel * gain.clamp(0.4, 1.15)).round() as i32).clamp(20, 127) as u8;
            let role = if ch == 0 {
                HandRole::Right
            } else {
                HandRole::Direct
            };
            for note_midi in voiced {
                self.emit_note_on(role, ch, note_midi, ch_vel, m_idx, br, now_ms, &mut out);
                emitted.push((ch, note_midi));
            }
        }

        if emitted.is_empty() {
            let vel = velocity.clamp(20, 127);
            self.emit_note_on(HandRole::Right, 0, midi, vel, m_idx, br, now_ms, &mut out);
            emitted.push((0, midi));
        }

        self.active_analog_pad_notes.insert(pad_index, emitted);
        self.analog_hold_active = true;
        self.analog_last_active_ms = now_ms;

        let kin = self.kinematics.tick(now_ms);
        let u = self.build_marw_input(&kin);
        self.last_marw_sample = Some((u, self.compute_reference_residual()));
        if self.recorder.is_recording() {
            self.record_trajectory_snapshot(&kin, now_ms);
        }
        out.telemetry = Some(self.build_telemetry(&kin, true));
        out
    }

    pub(crate) fn last_now_ms(&self) -> f64 {
        self.last_now_ms
    }

    pub(crate) fn snapshot_telemetry(&self, gate_open: bool, now_ms: f64) -> ConductorTelemetry {
        let kin = self.kinematics.snapshot(now_ms);
        self.build_telemetry(&kin, gate_open)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_continuous_analog_axes(
        &mut self,
        expr: f32,
        bend: f32,
        timbre_y: Option<f32>,
        pedal: Option<f32>,
        pressure: f32,
        active_hold: bool,
        now_ms: f64,
        out: &mut ConductorOutput,
    ) {
        let expr_clamped = expr.clamp(0.18, 1.0);
        let bend_clamped = bend.clamp(-1.0, 1.0);
        let mut active_channels = self.active_channels_with_hints(None);
        if active_channels.is_empty() {
            active_channels.push((0, 1.0));
        }

        let should_emit_bend =
            bend_clamped.abs() > 0.0 || self.last_analog_bend.abs() > 0.0;

        for &(ch, _) in &active_channels {
            self.emit_cc(ch, 11, expr_clamped, now_ms, out);
            if let Some(y_val) = timbre_y {
                self.emit_cc(ch, 74, y_val, now_ms, out);
            }
            if should_emit_bend {
                out.audio_commands.push(SynthCommand::PitchBend {
                    channel: ch,
                    value: bend_clamped,
                });
            }
        }
        self.last_analog_bend = bend_clamped;

        if let Some(depth) = pedal {
            let sus = depth.clamp(0.0, 1.0);
            self.emit_sustain(0, sus, now_ms, out);
            for &(ch, _) in &active_channels {
                if ch != 0
                    && matches!(
                        self.category_for_channel(ch),
                        InstrumentCategory::Keyboard | InstrumentCategory::PluckedString
                    )
                {
                    self.emit_cc(ch, 64, sus, now_ms, out);
                }
            }
        }

        self.analog_hold_active = active_hold;
        self.last_analog_pressure = pressure.clamp(0.0, 1.0);
        self.last_analog_expr = expr_clamped;
        if active_hold {
            self.analog_last_active_ms = now_ms;
        }
    }

    pub(crate) fn close_analog_damper(&mut self, now_ms: f64, out: &mut ConductorOutput) {
        self.emit_sustain(0, 0.0, now_ms, out);
        for (ch, _) in self.active_channels_with_hints(None) {
            if ch != 0
                && matches!(
                    self.category_for_channel(ch),
                    InstrumentCategory::Keyboard | InstrumentCategory::PluckedString
                )
            {
                self.emit_cc(ch, 64, 0.0, now_ms, out);
            }
        }
        self.analog_hold_active = false;
        self.last_analog_pressure = 0.0;
    }

    pub fn handle_pitch_bend(
        &mut self,
        channel: u8,
        value: f32,
        _now_ms: f64,
    ) -> Result<ConductorOutput, ConductorError> {
        if channel > 15 {
            return Err(ConductorError::InvalidChannel(channel));
        }
        if !value.is_finite() {
            return Err(ConductorError::InvalidValue("non-finite pitch bend".to_string()));
        }
        Ok(ConductorOutput {
            audio_commands: vec![SynthCommand::PitchBend {
                channel,
                value: value.clamp(-1.0, 1.0),
            }],
            ..Default::default()
        })
    }

    pub fn handle_control_change(
        &mut self,
        channel: u8,
        cc: u8,
        value: f32,
        now_ms: f64,
    ) -> Result<ConductorOutput, ConductorError> {
        self.last_now_ms = now_ms;
        if channel > 15 {
            return Err(ConductorError::InvalidChannel(channel));
        }
        if !value.is_finite() {
            return Err(ConductorError::InvalidValue("non-finite CC value".to_string()));
        }
        let mut out = ConductorOutput::default();
        self.emit_cc(channel, cc.min(127), value.clamp(0.0, 1.0), now_ms, &mut out);
        Ok(out)
    }

    /// Processes a physical keyboard event in either [`ControlMode::FreeConductor`] or
    /// [`ControlMode::TypingMusic`].
    pub fn handle_key_event(&mut self, ev: &RawKeyEvent, now_ms: f64) -> ConductorOutput {
        self.last_now_ms = now_ms;
        match self.config.mode {
            ControlMode::TypingMusic => self.dispatch_typing_key(ev, now_ms),
            ControlMode::FreeConductor => self.handle_conductor_key(ev, now_ms),
            ControlMode::DirectPlay | ControlMode::ShowcaseReplay => ConductorOutput::default(),
        }
    }

    fn typing_active_channels(&self) -> Vec<(u8, f32)> {
        let eff = TypingState::effective_blend(&self.user_blend, self.typing.strings_boost());
        let mut out = Vec::new();
        for ch in eff.active_channels() {
            let gain = eff.gain_for_channel(ch);
            if gain >= 0.05 {
                out.push((ch, gain.clamp(0.05, 1.5)));
            }
        }
        if out.is_empty() {
            out.push((0, 1.0));
        }
        out
    }

    fn dispatch_typing_key(&mut self, ev: &RawKeyEvent, now_ms: f64) -> ConductorOutput {
        let mut out = ConductorOutput::default();
        let plan = self.typing.handle_key(
            ev,
            now_ms,
            &self.measures,
            self.home_tonic_pc,
            self.piece_is_minor,
            self.config.typing_sub_mode,
            self.active_branch,
            &self.last_chord_symbol,
            &self.config.phrase_shaping,
            &mut self.right_elastic_gate,
        );

        if plan.release_all_drop_pedal {
            self.release_all_notes(true, now_ms, &mut out);
            return out;
        }
        if let Some(m_num) = plan.new_measure_index
            && let Some(pos) = self.measures.iter().position(|m| m.measure_index == m_num)
        {
            self.measure_index = pos;
            self.live_chord = None;
        }
        if let Some(sym) = plan.chord_symbol_changed {
            self.last_chord_symbol = sym;
            self.harmonic_change_pulse = 1.0;
        }

        let m_idx = self.current_measure_u32();
        let br = plan.active_branch;
        self.active_branch = br;
        let has_new_trigger = !plan.notes.is_empty()
            || plan.release_left
            || plan.release_right
            || plan.sustain_restore_45ms.is_some();
        if has_new_trigger {
            self.roll_generation = self.roll_generation.wrapping_add(1);
        }
        let roll_gen = self.roll_generation;

        let active_channels = self.typing_active_channels();
        let use_explicit = self.piece_has_explicit_channels
            || plan.notes.iter().any(|r| r.channel > 0);
        let mut sustain_channels: Vec<u8> = active_channels
            .iter()
            .filter_map(|&(ch, _)| self.is_sustain_channel(ch).then_some(ch))
            .collect();
        for r in &plan.notes {
            let ch = self.resolve_channel(r.channel);
            if self.is_sustain_channel(ch) && !sustain_channels.contains(&ch) {
                sustain_channels.push(ch);
            }
        }

        if let Some(sus) = plan.sustain_immediate {
            self.emit_sustain(0, sus, now_ms, &mut out);
            for &ch in &sustain_channels {
                if ch != 0 {
                    self.emit_cc(ch, 64, sus, now_ms, &mut out);
                }
            }
        }
        if let Some(restore) = plan.sustain_restore_45ms {
            self.pending_events.push(PendingEvent {
                due_ms: now_ms + 45.0,
                roll_gen,
                kind: PendingKind::RestoreSustain {
                    channels: sustain_channels,
                    value: restore,
                },
            });
        }

        let mut left_reqs = Vec::new();
        let mut right_reqs = Vec::new();
        for req in plan.notes {
            match req.hand {
                HandRole::Left => left_reqs.push(req),
                _ => right_reqs.push(req),
            }
        }

        let left_midis: Vec<u8> = left_reqs.iter().map(|r| r.midi).collect();
        if !left_midis.is_empty() {
            self.last_chord_midis = left_midis.clone();
        }
        let right_midis: Vec<u8> = right_reqs.iter().map(|r| r.midi).collect();
        let chord_ctx = self.last_chord_midis.clone();

        if use_explicit {
            if plan.release_left {
                let mut left_chs: BTreeSet<u8> = left_reqs
                    .iter()
                    .map(|r| self.resolve_channel(r.channel))
                    .collect();
                if left_chs.is_empty() {
                    for &ch in self.piece_default_channels.keys() {
                        if self.is_sustain_channel(ch) {
                            left_chs.insert(ch);
                        }
                    }
                }
                for ch in left_chs {
                    if self.is_sustain_channel(ch) {
                        self.release_channel_matching(
                            ch,
                            |m| m < 64,
                            if ch == 0 { HandRole::Left } else { HandRole::Ensemble },
                            m_idx,
                            br,
                            now_ms,
                            &mut out,
                        );
                    } else {
                        self.release_channel_matching(
                            ch,
                            |_| true,
                            HandRole::Ensemble,
                            m_idx,
                            br,
                            now_ms,
                            &mut out,
                        );
                    }
                }
            }

            if plan.release_right {
                let right_chs: BTreeSet<u8> = right_reqs
                    .iter()
                    .map(|r| self.resolve_channel(r.channel))
                    .collect();
                for &ch in &right_chs {
                    match self.category_for_channel(ch) {
                        InstrumentCategory::Keyboard => {
                            self.release_channel_matching(
                                ch,
                                |m| m >= 64,
                                if ch == 0 { HandRole::Right } else { HandRole::Ensemble },
                                m_idx,
                                br,
                                now_ms,
                                &mut out,
                            );
                        }
                        InstrumentCategory::PluckedString => {
                            self.release_channel_matching(
                                ch,
                                |m| m >= 60,
                                HandRole::Ensemble,
                                m_idx,
                                br,
                                now_ms,
                                &mut out,
                            );
                        }
                        _ => {
                            self.release_channel_matching(
                                ch,
                                |_| true,
                                HandRole::Ensemble,
                                m_idx,
                                br,
                                now_ms,
                                &mut out,
                            );
                        }
                    }
                }
                if !right_midis.is_empty() {
                    let extra_melody_chs: Vec<u8> = self
                        .piece_default_channels
                        .keys()
                        .copied()
                        .filter(|ch| {
                            !right_chs.contains(ch)
                                && *ch != 1
                                && matches!(
                                    self.category_for_channel(*ch),
                                    InstrumentCategory::BowedString
                                        | InstrumentCategory::Woodwind
                                        | InstrumentCategory::Brass
                                )
                        })
                        .collect();
                    for ch in extra_melody_chs {
                        self.release_channel_matching(
                            ch,
                            |_| true,
                            HandRole::Ensemble,
                            m_idx,
                            br,
                            now_ms,
                            &mut out,
                        );
                    }
                }
            }

            if !left_reqs.is_empty() {
                let mut left_chs_used = BTreeSet::new();
                let avg_left_vel = (left_reqs.iter().map(|r| r.velocity as u32).sum::<u32>()
                    / left_reqs.len().max(1) as u32) as f32;
                for req in &left_reqs {
                    let ch = self.resolve_channel(req.channel);
                    left_chs_used.insert(ch);
                    let gain = self.user_blend.gain_for_channel(ch);
                    if gain < 0.04 {
                        continue;
                    }
                    let role = if ch == 0 { HandRole::Left } else { HandRole::Ensemble };
                    let vel = ((req.velocity as f32 * gain.clamp(0.4, 1.15)).round() as i32)
                        .clamp(24, 127) as u8;
                    if req.delay_ms <= 0.5 {
                        self.emit_note_on(role, ch, req.midi, vel, m_idx, br, now_ms, &mut out);
                    } else {
                        self.pending_events.push(PendingEvent {
                            due_ms: now_ms + req.delay_ms,
                            roll_gen,
                            kind: PendingKind::NoteOn {
                                hand: role,
                                channel: ch,
                                midi: req.midi,
                                velocity: vel,
                                measure_index: m_idx,
                                branch: br,
                            },
                        });
                    }
                }
                let strings_gain = self.user_blend.gain_for_channel(1);
                if strings_gain > 0.05 && !left_chs_used.contains(&1) && self.is_channel_configured(1)
                {
                    self.release_channel_matching(
                        1,
                        |_| true,
                        HandRole::Ensemble,
                        m_idx,
                        br,
                        now_ms,
                        &mut out,
                    );
                    let voiced = voice_chord_for_category(
                        &left_midis,
                        &[],
                        InstrumentCategory::BowedString,
                    );
                    if let Some(&pad_midi) = voiced.last() {
                        let vel = ((avg_left_vel * 0.80 * strings_gain.clamp(0.4, 1.1)).round()
                            as i32)
                            .clamp(24, 108) as u8;
                        self.emit_note_on(
                            HandRole::Ensemble,
                            1,
                            pad_midi,
                            vel,
                            m_idx,
                            br,
                            now_ms,
                            &mut out,
                        );
                    }
                }
            }

            if !right_reqs.is_empty() {
                for req in &right_reqs {
                    let ch = self.resolve_channel(req.channel);
                    let gain = self.user_blend.gain_for_channel(ch);
                    if gain < 0.04 {
                        continue;
                    }
                    let role = if ch == 0 { HandRole::Right } else { HandRole::Ensemble };
                    let vel = ((req.velocity as f32 * gain.clamp(0.4, 1.15)).round() as i32)
                        .clamp(26, 127) as u8;
                    if req.delay_ms <= 0.5 {
                        self.emit_note_on(role, ch, req.midi, vel, m_idx, br, now_ms, &mut out);
                    } else {
                        self.pending_events.push(PendingEvent {
                            due_ms: now_ms + req.delay_ms,
                            roll_gen,
                            kind: PendingKind::NoteOn {
                                hand: role,
                                channel: ch,
                                midi: req.midi,
                                velocity: vel,
                                measure_index: m_idx,
                                branch: br,
                            },
                        });
                    }
                }
            }

            if let Some((retreat_midi, target_midi, backspace_gen)) = plan.backspace_resolve {
                let mut resolve_channels: Vec<u8> = right_reqs
                    .iter()
                    .map(|r| self.resolve_channel(r.channel))
                    .collect();
                resolve_channels.sort_unstable();
                resolve_channels.dedup();
                if resolve_channels.is_empty() {
                    resolve_channels.push(0);
                }
                self.pending_events.push(PendingEvent {
                    due_ms: now_ms + 75.0,
                    roll_gen,
                    kind: PendingKind::BackspaceResolve {
                        channels: resolve_channels,
                        retreat_midi,
                        target_midi,
                        measure_index: m_idx,
                        branch: br,
                        backspace_gen,
                    },
                });
            }
        } else {
        if plan.release_left {
            for &(ch, _) in &active_channels {
                match self.category_for_channel(ch) {
                    InstrumentCategory::Keyboard | InstrumentCategory::PluckedString => {
                        self.release_channel_matching(
                            ch,
                            |m| m < 64,
                            if ch == 0 { HandRole::Left } else { HandRole::Ensemble },
                            m_idx,
                            br,
                            now_ms,
                            &mut out,
                        );
                    }
                    InstrumentCategory::Bass => {
                        self.release_channel_matching(
                            ch,
                            |_| true,
                            HandRole::Ensemble,
                            m_idx,
                            br,
                            now_ms,
                            &mut out,
                        );
                    }
                    InstrumentCategory::BowedString
                    | InstrumentCategory::Brass
                    | InstrumentCategory::Synth
                        if !left_midis.is_empty() && right_midis.is_empty() =>
                    {
                        self.release_channel_matching(
                            ch,
                            |_| true,
                            HandRole::Ensemble,
                            m_idx,
                            br,
                            now_ms,
                            &mut out,
                        );
                    }
                    _ => {}
                }
            }
        }

        if plan.release_right {
            for &(ch, _) in &active_channels {
                match self.category_for_channel(ch) {
                    InstrumentCategory::Keyboard | InstrumentCategory::PluckedString => {
                        self.release_channel_matching(
                            ch,
                            |m| m >= 64,
                            if ch == 0 { HandRole::Right } else { HandRole::Ensemble },
                            m_idx,
                            br,
                            now_ms,
                            &mut out,
                        );
                    }
                    InstrumentCategory::BowedString
                    | InstrumentCategory::Woodwind
                    | InstrumentCategory::Brass
                    | InstrumentCategory::Synth
                        if !right_midis.is_empty() =>
                    {
                        self.release_channel_matching(
                            ch,
                            |_| true,
                            HandRole::Ensemble,
                            m_idx,
                            br,
                            now_ms,
                            &mut out,
                        );
                    }
                    _ => {}
                }
            }
        }

        if !left_reqs.is_empty() {
            let avg_left_vel = (left_reqs.iter().map(|r| r.velocity as u32).sum::<u32>()
                / left_reqs.len().max(1) as u32) as f32;
            for &(ch, gain) in &active_channels {
                let cat = self.category_for_channel(ch);
                match cat {
                    InstrumentCategory::Keyboard => {
                        let role = if ch == 0 { HandRole::Left } else { HandRole::Ensemble };
                        for req in &left_reqs {
                            let vel = ((req.velocity as f32 * gain.clamp(0.4, 1.15)).round() as i32)
                                .clamp(24, 127) as u8;
                            if req.delay_ms <= 0.5 {
                                self.emit_note_on(
                                    role, ch, req.midi, vel, m_idx, br, now_ms, &mut out,
                                );
                            } else {
                                self.pending_events.push(PendingEvent {
                                    due_ms: now_ms + req.delay_ms,
                                    roll_gen,
                                    kind: PendingKind::NoteOn {
                                        hand: role,
                                        channel: ch,
                                        midi: req.midi,
                                        velocity: vel,
                                        measure_index: m_idx,
                                        branch: br,
                                    },
                                });
                            }
                        }
                    }
                    InstrumentCategory::Bass => {
                        let voiced = voice_chord_for_category(&left_midis, &[], cat);
                        let vel = ((avg_left_vel * 0.95 * gain.min(1.15)).round() as i32)
                            .clamp(26, 120) as u8;
                        for midi in voiced {
                            self.emit_note_on(
                                HandRole::Ensemble,
                                ch,
                                midi,
                                vel,
                                m_idx,
                                br,
                                now_ms,
                                &mut out,
                            );
                        }
                    }
                    InstrumentCategory::BowedString if right_midis.is_empty() => {
                        let voiced = voice_chord_for_category(&left_midis, &[], cat);
                        if let Some(&pad_midi) = voiced.last() {
                            let vel = ((avg_left_vel * 0.85 * gain.min(1.1)).round() as i32)
                                .clamp(26, 112) as u8;
                            self.emit_note_on(
                                HandRole::Ensemble,
                                ch,
                                pad_midi,
                                vel,
                                m_idx,
                                br,
                                now_ms,
                                &mut out,
                            );
                        }
                    }
                    InstrumentCategory::PluckedString => {
                        let voiced = voice_chord_for_category(&left_midis, &[], cat);
                        let vel = ((avg_left_vel * 0.92 * gain.min(1.15)).round() as i32)
                            .clamp(28, 118) as u8;
                        for (i, midi) in voiced.into_iter().enumerate() {
                            if i == 0 {
                                self.emit_note_on(
                                    HandRole::Ensemble,
                                    ch,
                                    midi,
                                    vel,
                                    m_idx,
                                    br,
                                    now_ms,
                                    &mut out,
                                );
                            } else {
                                self.pending_events.push(PendingEvent {
                                    due_ms: now_ms + i as f64 * 18.0,
                                    roll_gen,
                                    kind: PendingKind::NoteOn {
                                        hand: HandRole::Ensemble,
                                        channel: ch,
                                        midi,
                                        velocity: vel.saturating_sub(4),
                                        measure_index: m_idx,
                                        branch: br,
                                    },
                                });
                            }
                        }
                    }
                    InstrumentCategory::Brass | InstrumentCategory::Synth
                        if right_midis.is_empty() =>
                    {
                        let voiced = voice_chord_for_category(&left_midis, &[], cat);
                        let vel = ((avg_left_vel * 0.85 * gain.min(1.1)).round() as i32)
                            .clamp(24, 110) as u8;
                        for midi in voiced {
                            self.emit_note_on(
                                HandRole::Ensemble,
                                ch,
                                midi,
                                vel,
                                m_idx,
                                br,
                                now_ms,
                                &mut out,
                            );
                        }
                    }
                    InstrumentCategory::Percussion => {
                        let voiced = voice_chord_for_category(&left_midis, &[], cat);
                        let vel = ((avg_left_vel * 0.72 * gain.min(1.1)).round() as i32)
                            .clamp(22, 98) as u8;
                        for midi in voiced {
                            self.emit_timed_note(
                                HandRole::Ensemble,
                                ch,
                                midi,
                                vel,
                                140.0,
                                m_idx,
                                br,
                                roll_gen,
                                now_ms,
                                &mut out,
                            );
                        }
                    }
                    _ => {}
                }
            }
        }

        if !right_reqs.is_empty() {
            let avg_right_vel = (right_reqs.iter().map(|r| r.velocity as u32).sum::<u32>()
                / right_reqs.len().max(1) as u32) as f32;
            let top_right_vel = right_reqs.iter().map(|r| r.velocity).max().unwrap_or(76);
            for &(ch, gain) in &active_channels {
                let cat = self.category_for_channel(ch);
                match cat {
                    InstrumentCategory::Keyboard => {
                        let role = if ch == 0 { HandRole::Right } else { HandRole::Ensemble };
                        for req in &right_reqs {
                            let vel = ((req.velocity as f32 * gain.clamp(0.4, 1.15)).round() as i32)
                                .clamp(26, 127) as u8;
                            if req.delay_ms <= 0.5 {
                                self.emit_note_on(
                                    role, ch, req.midi, vel, m_idx, br, now_ms, &mut out,
                                );
                            } else {
                                self.pending_events.push(PendingEvent {
                                    due_ms: now_ms + req.delay_ms,
                                    roll_gen,
                                    kind: PendingKind::NoteOn {
                                        hand: role,
                                        channel: ch,
                                        midi: req.midi,
                                        velocity: vel,
                                        measure_index: m_idx,
                                        branch: br,
                                    },
                                });
                            }
                        }
                    }
                    InstrumentCategory::BowedString
                    | InstrumentCategory::Woodwind
                    | InstrumentCategory::Brass => {
                        let voiced = voice_chord_for_category(&chord_ctx, &right_midis, cat);
                        let cat_scale = if cat == InstrumentCategory::BowedString && ch == 1 {
                            0.82
                        } else {
                            1.0
                        };
                        let vel = ((avg_right_vel * cat_scale * gain.clamp(0.45, 1.15)).round()
                            as i32)
                            .clamp(28, 127) as u8;
                        for midi in voiced {
                            self.emit_note_on(
                                HandRole::Ensemble,
                                ch,
                                midi,
                                vel,
                                m_idx,
                                br,
                                now_ms,
                                &mut out,
                            );
                        }
                    }
                    InstrumentCategory::PluckedString | InstrumentCategory::Synth => {
                        let voiced = voice_chord_for_category(&[], &right_midis, cat);
                        let vel = ((avg_right_vel * gain.clamp(0.45, 1.15)).round() as i32)
                            .clamp(26, 122) as u8;
                        for midi in voiced {
                            self.emit_note_on(
                                HandRole::Ensemble,
                                ch,
                                midi,
                                vel,
                                m_idx,
                                br,
                                now_ms,
                                &mut out,
                            );
                        }
                    }
                    InstrumentCategory::Percussion if top_right_vel >= 95 => {
                        let voiced = voice_chord_for_category(&chord_ctx, &right_midis, cat);
                        let vel = ((avg_right_vel * 0.65 * gain.min(1.1)).round() as i32)
                            .clamp(24, 100) as u8;
                        for midi in voiced {
                            self.emit_timed_note(
                                HandRole::Ensemble,
                                ch,
                                midi,
                                vel,
                                140.0,
                                m_idx,
                                br,
                                roll_gen,
                                now_ms,
                                &mut out,
                            );
                        }
                    }
                    InstrumentCategory::Bass | InstrumentCategory::Percussion => {}
                }
            }
        }

        if let Some((retreat_midi, target_midi, backspace_gen)) = plan.backspace_resolve {
            let resolve_channels: Vec<u8> = active_channels
                .iter()
                .filter_map(|&(ch, _)| {
                    (!matches!(
                        self.category_for_channel(ch),
                        InstrumentCategory::Bass | InstrumentCategory::Percussion
                    ))
                    .then_some(ch)
                })
                .collect();
            self.pending_events.push(PendingEvent {
                due_ms: now_ms + 75.0,
                roll_gen,
                kind: PendingKind::BackspaceResolve {
                    channels: resolve_channels,
                    retreat_midi,
                    target_midi,
                    measure_index: m_idx,
                    branch: br,
                    backspace_gen,
                },
            });
        }
        }

        if self.typing.is_active() {
            let kin = self.kinematics.tick(now_ms);
            let u = self.build_marw_input(&kin);
            self.last_marw_sample = Some((u, self.compute_reference_residual()));
        }

        out
    }

    fn handle_conductor_key(&mut self, ev: &RawKeyEvent, now_ms: f64) -> ConductorOutput {
        let mut out = ConductorOutput::default();
        match self.kinematics.handle_key_event(ev, now_ms) {
            KeyInputOutcome::SustainChanged(s) => {
                self.emit_sustain(0, s, now_ms, &mut out);
            }
            KeyInputOutcome::VampChanged(v) => {
                self.vamp_hold = v;
            }
            KeyInputOutcome::BranchSelected(br) => {
                self.active_branch = br;
            }
            KeyInputOutcome::AllKeysReleased => {
                if self.config.zero_input_hard_gate
                    && !(self.config.mic_breath_enabled && self.breath.active)
                {
                    self.release_all_notes(true, now_ms, &mut out);
                }
            }
            KeyInputOutcome::PlayableImpulse(imp) => {
                self.execute_conductor_impulse(&imp, now_ms, &mut out);
                let kin = self.kinematics.tick(now_ms);
                if self.recorder.is_recording() {
                    self.record_trajectory_snapshot(&kin, now_ms);
                }
                if kin.key_active || !self.active_notes.is_empty() {
                    let u = self.build_marw_input(&kin);
                    self.last_marw_sample = Some((u, self.compute_reference_residual()));
                }
            }
            KeyInputOutcome::DensityNudged(_)
            | KeyInputOutcome::MergedMispress
            | KeyInputOutcome::Ignored => {}
        }
        out
    }

    fn execute_conductor_impulse(
        &mut self,
        imp: &KeyImpulse,
        now_ms: f64,
        out: &mut ConductorOutput,
    ) {
        if self.measures.is_empty() {
            return;
        }
        let m_idx = self.measure_index.min(self.measures.len() - 1);
        let eff_branch = self.effective_measure_branch(m_idx);

        let (arr_left_len, arr_right_len, current_step_beats, chord_sym, beat_ms) = {
            let m = &self.measures[m_idx];
            let rubato = m.rubato_factor.clamp(0.4, 2.0);
            let beat_ms = 60_000.0 / (self.base_bpm * rubato).max(20.0) as f64;
            let arr = m
                .branches
                .get(&eff_branch)
                .or_else(|| m.branches.get(&BranchKind::Standard))
                .or_else(|| m.branches.values().next());
            let Some(arr) = arr else { return };
            let step_beats = match imp.hand {
                ClusterHand::Left if !arr.left_events.is_empty() => {
                    arr.left_events[self.left_index % arr.left_events.len()].duration_beats
                }
                ClusterHand::Right if !arr.right_events.is_empty() => {
                    arr.right_events[self.right_index % arr.right_events.len()].duration_beats
                }
                _ => 0.5,
            };
            (
                arr.left_events.len(),
                arr.right_events.len(),
                step_beats,
                arr.chord_symbol.clone(),
                beat_ms,
            )
        };

        // Right-hand 85%-duration rapid-tap-to-accompaniment protection.
        let force_advance_from_two_finger =
            imp.hand == ClusterHand::Right && imp.finger_count >= 2 && !self.last_right_strike_advanced_melody;

        if imp.hand == ClusterHand::Right
            && self.config.advancement == StepAdvancementMode::PhraseFlow
            && self.config.rapid_tap_to_accompaniment
            && imp.finger_count == 1
            && !imp.is_chord_bloom_only
        {
            let elapsed_since_melody = self
                .last_melody_onset_ms
                .map(|t| (now_ms - t).max(0.0))
                .unwrap_or(f64::INFINITY);
            if elapsed_since_melody < 200.0
                && elapsed_since_melody < 0.85 * self.current_melody_dur_ms
            {
                let bounce_floor = (self.config.anti_mispress_ms.max(20.0)) as f64;
                if elapsed_since_melody < bounce_floor {
                    return;
                }
                self.last_right_strike_advanced_melody = false;
                self.rapid_accompaniment_count = self.rapid_accompaniment_count.saturating_add(1);
                let arr_opt = self.measures[m_idx]
                    .branches
                    .get(&eff_branch)
                    .or_else(|| self.measures[m_idx].branches.get(&BranchKind::Standard))
                    .cloned();
                self.emit_rapid_accompaniment_note(
                    imp,
                    arr_opt.as_ref(),
                    self.measures[m_idx].measure_index,
                    eff_branch,
                    now_ms,
                    out,
                );
                return;
            }
        }

        // Apply real PhraseElasticGate protection to BOTH hands (never bypassed on rapid_tap_to_accompaniment).
        if !imp.is_chord_bloom_only && !force_advance_from_two_finger {
            match imp.hand {
                ClusterHand::Left => {
                    let decision = self.left_elastic_gate.evaluate(
                        now_ms,
                        current_step_beats,
                        2.0,
                        &self.config.phrase_shaping,
                    );
                    if !decision.should_advance {
                        if decision.reason == GateDecisionReason::ElasticRhythmicHold
                            && self.config.advancement == StepAdvancementMode::PhraseFlow
                            && self.config.rapid_tap_to_accompaniment
                        {
                            self.rapid_accompaniment_count =
                                self.rapid_accompaniment_count.saturating_add(1);
                            let arr_opt = self.measures[m_idx]
                                .branches
                                .get(&eff_branch)
                                .or_else(|| self.measures[m_idx].branches.get(&BranchKind::Standard))
                                .cloned();
                            self.emit_rapid_accompaniment_note(
                                imp,
                                arr_opt.as_ref(),
                                self.measures[m_idx].measure_index,
                                eff_branch,
                                now_ms,
                                out,
                            );
                        }
                        return;
                    }
                }
                ClusterHand::Right => {
                    let decision = self.right_elastic_gate.evaluate(
                        now_ms,
                        current_step_beats,
                        0.5,
                        &self.config.phrase_shaping,
                    );
                    if !decision.should_advance {
                        return;
                    }
                }
            }
        }

        let m = self.measures[m_idx].clone();
        let arr = m
            .branches
            .get(&eff_branch)
            .or_else(|| m.branches.get(&BranchKind::Standard))
            .or_else(|| m.branches.values().next())
            .cloned();
        let Some(arr) = arr else { return };

        let chord_changed = imp.hand == ClusterHand::Left
            && !chord_sym.is_empty()
            && chord_sym != self.last_chord_symbol;
        if chord_changed {
            self.last_chord_symbol = chord_sym;
            self.harmonic_change_pulse = 1.0;
            self.live_chord = None;
        }

        let advance_melody_step = !imp.is_chord_bloom_only || force_advance_from_two_finger;
        let mut left_ev: Option<(usize, BranchLeftEvent)> = None;
        let mut right_group: Vec<(usize, BranchRightEvent)> = Vec::new();

        match imp.hand {
            ClusterHand::Left if arr_left_len > 0 => {
                let idx = self.left_index % arr_left_len;
                left_ev = Some((idx, arr.left_events[idx].clone()));
                self.advance_cursor_for_hand(
                    ClusterHand::Left,
                    usize::from(!imp.is_chord_bloom_only),
                    m_idx,
                    arr_left_len,
                    arr_right_len,
                );
                self.live_chord = None;
            }
            ClusterHand::Right if arr_right_len > 0 => {
                let idx = self.right_index % arr_right_len;
                let group_beat = arr.right_events[idx].beat;
                right_group.push((idx, arr.right_events[idx].clone()));
                while idx + right_group.len() < arr_right_len
                    && (arr.right_events[idx + right_group.len()].beat - group_beat).abs() <= 0.02
                {
                    let next_i = idx + right_group.len();
                    right_group.push((next_i, arr.right_events[next_i].clone()));
                }
                let advance_n = if advance_melody_step {
                    right_group.len()
                } else {
                    0
                };
                self.advance_cursor_for_hand(
                    ClusterHand::Right,
                    advance_n,
                    m_idx,
                    arr_left_len,
                    arr_right_len,
                );
            }
            _ => {}
        }

        self.roll_generation = self.roll_generation.wrapping_add(1);
        let roll_gen = self.roll_generation;
        let bpb = m.beats_per_measure.max(1.0);

        if let Some((triggered_idx, le)) = left_ev {
            self.execute_left_event(
                &le,
                imp,
                chord_changed,
                &arr,
                &m,
                bpb,
                eff_branch,
                roll_gen,
                now_ms,
                out,
            );
            if self.config.advancement == StepAdvancementMode::PhraseFlow
                && !imp.is_chord_bloom_only
            {
                self.schedule_phrase_flow_window(
                    ClusterHand::Left,
                    imp,
                    m_idx,
                    triggered_idx,
                    le.beat,
                    beat_ms,
                    now_ms,
                );
            }
        }
        if !right_group.is_empty() {
            let group_beat = right_group[0].1.beat;
            let last_triggered_idx = right_group.last().map(|p| p.0).unwrap_or(0);
            let max_dur_beats = right_group
                .iter()
                .map(|(_, r)| r.duration_beats)
                .fold(0.125_f32, f32::max);
            if advance_melody_step {
                self.last_melody_onset_ms = Some(now_ms);
                self.current_melody_dur_ms = (max_dur_beats as f64) * beat_ms;
                self.last_right_strike_advanced_melody = true;
            }
            if self.piece_has_explicit_channels {
                let keep_chs: BTreeSet<u8> = right_group
                    .iter()
                    .map(|(_, r)| self.resolve_channel(r.channel))
                    .collect();
                let to_cut: Vec<u8> = self
                    .piece_default_channels
                    .keys()
                    .copied()
                    .filter(|ch| {
                        !keep_chs.contains(ch)
                            && *ch != 1
                            && matches!(
                                self.category_for_channel(*ch),
                                InstrumentCategory::BowedString
                                    | InstrumentCategory::Woodwind
                                    | InstrumentCategory::Brass
                            )
                    })
                    .collect();
                for ch in to_cut {
                    self.release_channel_matching(
                        ch,
                        |_| true,
                        HandRole::Ensemble,
                        m.measure_index,
                        eff_branch,
                        now_ms,
                        out,
                    );
                }
            }
            for (_, re) in &right_group {
                self.execute_right_event(re, imp, &arr, m.measure_index, bpb, eff_branch, now_ms, out);
            }
            if self.config.advancement == StepAdvancementMode::PhraseFlow
                && !imp.is_chord_bloom_only
            {
                self.schedule_phrase_flow_window(
                    ClusterHand::Right,
                    imp,
                    m_idx,
                    last_triggered_idx,
                    group_beat,
                    beat_ms,
                    now_ms,
                );
            }
        }
    }

    fn effective_measure_branch(&self, m_idx: usize) -> BranchKind {
        let Some(m) = self.measures.get(m_idx) else {
            return self.active_branch;
        };
        if self.vamp_hold && m.branches.contains_key(&BranchKind::VampImprov) {
            BranchKind::VampImprov
        } else {
            self.active_branch
        }
    }

    fn advance_cursor_for_hand(
        &mut self,
        hand: ClusterHand,
        advance_count: usize,
        m_idx: usize,
        arr_left_len: usize,
        arr_right_len: usize,
    ) {
        if advance_count > 0 {
            match hand {
                ClusterHand::Left => self.left_index += advance_count,
                ClusterHand::Right => self.right_index += advance_count,
            }
        }
        let l_done = arr_left_len == 0 || self.left_index >= arr_left_len;
        let r_done = arr_right_len == 0 || self.right_index >= arr_right_len;
        let single_hand_done =
            hand == ClusterHand::Right && self.right_index >= arr_right_len && self.left_index == 0;
        if (l_done && r_done) || single_hand_done {
            if !self.vamp_hold && !self.measures.is_empty() {
                self.measure_index = (m_idx + 1) % self.measures.len();
            }
            self.left_index = 0;
            self.right_index = 0;
            self.live_chord = None;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_phrase_flow_window(
        &mut self,
        hand: ClusterHand,
        imp: &KeyImpulse,
        start_m_idx: usize,
        triggered_idx: usize,
        start_beat: f32,
        beat_ms: f64,
        now_ms: f64,
    ) {
        self.pending_flow_events.retain(|e| e.hand != hand);
        let window_beats = self
            .config
            .phrase_shaping
            .phrase_flow_beats_per_trigger
            .clamp(0.25, 4.0);
        if window_beats <= 0.25 || self.measures.is_empty() {
            return;
        }

        let mut scan_m = start_m_idx;
        let mut scan_idx = triggered_idx + 1;
        let mut bar_beat_offset = 0.0_f32;
        let mut scheduled = 0usize;

        while scheduled < 16 {
            let m = &self.measures[scan_m];
            let branch = self.effective_measure_branch(scan_m);
            let Some(arr) = m
                .branches
                .get(&branch)
                .or_else(|| m.branches.get(&BranchKind::Standard))
                .or_else(|| m.branches.values().next())
            else {
                break;
            };

            let ev_len = match hand {
                ClusterHand::Left => arr.left_events.len(),
                ClusterHand::Right => arr.right_events.len(),
            };

            if scan_idx < ev_len {
                let (ev_beat, payload) = match hand {
                    ClusterHand::Left => {
                        let le = arr.left_events[scan_idx].clone();
                        (le.beat, FlowPayload::Left(le))
                    }
                    ClusterHand::Right => {
                        let re = arr.right_events[scan_idx].clone();
                        (re.beat, FlowPayload::Right(re))
                    }
                };
                let delta_beats = bar_beat_offset + ev_beat - start_beat;
                if delta_beats >= window_beats {
                    break;
                }
                if delta_beats > 0.0 {
                    let due_ms = now_ms + (delta_beats as f64) * beat_ms;
                    self.pending_flow_events.push(ScheduledFlowEvent {
                        due_ms,
                        flow_gen: self.flow_generation,
                        hand,
                        imp: imp.clone(),
                        payload,
                    });
                    scheduled += 1;
                }
                scan_idx += 1;
            } else {
                if self.vamp_hold || self.measures.len() <= 1 {
                    break;
                }
                bar_beat_offset += m.beats_per_measure.max(1.0);
                if bar_beat_offset - start_beat >= window_beats {
                    break;
                }
                scan_m = (scan_m + 1) % self.measures.len();
                scan_idx = 0;
            }
        }
    }

    fn drain_pending_flow_events(&mut self, now_ms: f64, out: &mut ConductorOutput) {
        if self.pending_flow_events.is_empty() || self.measures.is_empty() {
            return;
        }
        let mut remaining = Vec::new();
        let queued = std::mem::take(&mut self.pending_flow_events);
        for ev in queued {
            if ev.due_ms > now_ms {
                remaining.push(ev);
                continue;
            }
            if ev.flow_gen != self.flow_generation {
                continue;
            }
            let m_idx = self.measure_index.min(self.measures.len() - 1);
            let eff_branch = self.effective_measure_branch(m_idx);
            let m = self.measures[m_idx].clone();
            let Some(arr) = m
                .branches
                .get(&eff_branch)
                .or_else(|| m.branches.get(&BranchKind::Standard))
                .or_else(|| m.branches.values().next())
                .cloned()
            else {
                continue;
            };
            let arr_left_len = arr.left_events.len();
            let arr_right_len = arr.right_events.len();
            let rubato = m.rubato_factor.clamp(0.4, 2.0);
            let beat_ms = 60_000.0 / (self.base_bpm * rubato).max(20.0) as f64;
            let bpb = m.beats_per_measure.max(1.0);

            self.roll_generation = self.roll_generation.wrapping_add(1);
            let roll_gen = self.roll_generation;

            match ev.payload {
                FlowPayload::Left(le) => {
                    let chord_changed =
                        !arr.chord_symbol.is_empty() && arr.chord_symbol != self.last_chord_symbol;
                    if chord_changed {
                        self.last_chord_symbol = arr.chord_symbol.clone();
                        self.harmonic_change_pulse = 1.0;
                    }
                    self.live_chord = None;
                    self.advance_cursor_for_hand(
                        ClusterHand::Left,
                        1,
                        m_idx,
                        arr_left_len,
                        arr_right_len,
                    );
                    self.execute_left_event(
                        &le,
                        &ev.imp,
                        chord_changed,
                        &arr,
                        &m,
                        bpb,
                        eff_branch,
                        roll_gen,
                        now_ms,
                        out,
                    );
                }
                FlowPayload::Right(re) => {
                    self.advance_cursor_for_hand(
                        ClusterHand::Right,
                        1,
                        m_idx,
                        arr_left_len,
                        arr_right_len,
                    );
                    self.last_melody_onset_ms = Some(now_ms);
                    self.current_melody_dur_ms = (re.duration_beats.max(0.125) as f64) * beat_ms;
                    self.last_right_strike_advanced_melody = true;
                    self.execute_right_event(
                        &re,
                        &ev.imp,
                        &arr,
                        m.measure_index,
                        bpb,
                        eff_branch,
                        now_ms,
                        out,
                    );
                }
            }
        }
        self.pending_flow_events = remaining;
    }

    fn emit_rapid_accompaniment_note(
        &mut self,
        imp: &KeyImpulse,
        arr: Option<&MeasureBranch>,
        measure_idx: u32,
        branch: BranchKind,
        now_ms: f64,
        out: &mut ConductorOutput,
    ) {
        let pool = self.active_chord_pool();
        let mid_pool: Vec<u8> = pool
            .iter()
            .copied()
            .filter(|&m| (44..=74).contains(&m))
            .collect();
        let choose_from = if mid_pool.is_empty() { &pool } else { &mid_pool };
        if choose_from.is_empty() {
            return;
        }
        let idx = self.rapid_arp_cursor % choose_from.len();
        self.rapid_arp_cursor = self.rapid_arp_cursor.wrapping_add(1);
        let chord_note = choose_from[idx];

        let vel_base = (56.0 + imp.velocity_proxy * 26.0 + self.last_residual[1] * 8.0)
            .clamp(32.0, 96.0) as u8;
        self.roll_generation = self.roll_generation.wrapping_add(1);
        let roll_gen = self.roll_generation;

        let explicit_left_ch = if self.piece_has_explicit_channels {
            arr.and_then(|a| a.left_events.first())
                .map(|l| self.resolve_channel(l.channel))
        } else {
            None
        };

        for (ch, gain) in self.active_channels_with_hints(arr) {
            if let Some(target_ch) = explicit_left_ch
                && ch != target_ch
                && self.category_for_channel(ch) != InstrumentCategory::Bass
            {
                continue;
            }
            let cat = self.category_for_channel(ch);
            match cat {
                InstrumentCategory::Keyboard
                | InstrumentCategory::PluckedString
                | InstrumentCategory::Synth => {
                    let voiced = voice_chord_for_category(choose_from, &[chord_note], cat);
                    let midi = voiced
                        .iter()
                        .copied()
                        .min_by_key(|&m| (m as i16 - chord_note as i16).abs())
                        .unwrap_or(chord_note);
                    let role = if ch == 0 { HandRole::Right } else { HandRole::Ensemble };
                    if self.active_notes.contains(&ActiveNoteKey { channel: ch, midi }) {
                        self.emit_note_off(role, ch, midi, measure_idx, branch, now_ms, out);
                    }
                    let vel = ((vel_base as f32 * gain.clamp(0.45, 1.15)).round() as i32).clamp(24, 110) as u8;
                    self.emit_timed_note(role, ch, midi, vel, 220.0, measure_idx, branch, roll_gen, now_ms, out);
                }
                InstrumentCategory::Bass if self.rapid_arp_cursor.is_multiple_of(2) => {
                    let bass = voice_chord_for_category(choose_from, &[], cat);
                    if let Some(&midi) = bass.first() {
                        let vel = ((vel_base as f32 * 0.85 * gain.min(1.1)).round() as i32).clamp(24, 100) as u8;
                        self.emit_timed_note(HandRole::Ensemble, ch, midi, vel, 220.0, measure_idx, branch, roll_gen, now_ms, out);
                    }
                }
                _ => {}
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_left_event(
        &mut self,
        le: &BranchLeftEvent,
        imp: &KeyImpulse,
        chord_changed: bool,
        arr: &MeasureBranch,
        measure: &CompiledMeasure,
        bpb: f32,
        branch: BranchKind,
        roll_gen: u64,
        now_ms: f64,
        out: &mut ConductorOutput,
    ) {
        let measure_idx = measure.measure_index;
        let mut sorted: Vec<(u8, u8)> = le
            .notes
            .iter()
            .enumerate()
            .filter(|(_, m)| (21..=108).contains(*m))
            .map(|(i, &m)| (m, le.velocities.get(i).copied().unwrap_or(76)))
            .collect();
        sorted.sort_by_key(|p| p.0);
        if sorted.is_empty() {
            return;
        }

        if self.config.row_chord_color_shift {
            let row_color = self.kinematics.left_row_color();
            if row_color != 0 {
                let chord_spec = self.chord_for_beat(measure, le.beat);
                let root_pc = (self.home_tonic_pc + chord_spec.root_rel_pc) % 12;
                let base_root = if sorted.len() > 1 && sorted[0].0 < 40 {
                    36 + root_pc
                } else {
                    48 + root_pc
                };
                let colored = apply_row_chord_color(base_root, &chord_spec.quality, row_color);
                if !colored.is_empty() {
                    let avg_vel = (sorted.iter().map(|p| p.1 as u32).sum::<u32>()
                        / sorted.len() as u32) as u8;
                    sorted = colored
                        .into_iter()
                        .enumerate()
                        .map(|(i, m)| {
                            let v = sorted.get(i).map(|p| p.1).unwrap_or(avg_vel);
                            (m, v)
                        })
                        .collect();
                }
            }
        }

        let chord_midis: Vec<u8> = sorted.iter().map(|p| p.0).collect();
        self.last_chord_midis = chord_midis.clone();

        let primary_ch = self.resolve_channel(le.channel);
        let target_pedal = (le.pedal_depth + self.last_residual[4] * 0.25).clamp(0.0, 1.0);
        let mut sus_chs = vec![0u8];
        if primary_ch != 0 && self.is_sustain_channel(primary_ch) {
            sus_chs.push(primary_ch);
        }
        if chord_changed {
            self.emit_sustain_with_primary(
                primary_ch,
                (target_pedal * 0.18).max(0.0),
                now_ms,
                out,
            );
            self.pending_events.push(PendingEvent {
                due_ms: now_ms + 45.0,
                roll_gen,
                kind: PendingKind::RestoreSustain {
                    channels: sus_chs,
                    value: target_pedal,
                },
            });
        } else {
            self.emit_sustain_with_primary(primary_ch, target_pedal, now_ms, out);
        }

        let phrase_pos = self.phrase_position(measure_idx, le.beat, bpb);
        let spread_ms = if le.arpeggio_spread_ms > 0.0 {
            le.arpeggio_spread_ms.clamp(16.0, 35.0)
        } else if branch == BranchKind::Virtuoso {
            20.0
        } else {
            28.0
        };

        if self.piece_has_explicit_channels || le.channel > 0 {
            let gain = self.user_blend.gain_for_channel(primary_ch);
            if gain >= 0.04 {
                if self.is_sustain_channel(primary_ch) {
                    self.release_channel_matching(
                        primary_ch,
                        |m| m < 64,
                        if primary_ch == 0 { HandRole::Left } else { HandRole::Ensemble },
                        measure_idx,
                        branch,
                        now_ms,
                        out,
                    );
                } else {
                    self.release_channel_matching(
                        primary_ch,
                        |_| true,
                        HandRole::Ensemble,
                        measure_idx,
                        branch,
                        now_ms,
                        out,
                    );
                }
                let hand_role = if primary_ch == 0 {
                    HandRole::Left
                } else {
                    HandRole::Ensemble
                };
                for (i, (midi, raw_vel)) in sorted.iter().enumerate() {
                    let role = if i == 0 {
                        VoiceRole::BassAnchor
                    } else {
                        VoiceRole::Accompaniment
                    };
                    let vel_shaped = PhraseArcShaper::shape_velocity(
                        &PhraseVelocityContext {
                            base_velocity: *raw_vel,
                            phrase_pos,
                            beat_in_measure: le.beat,
                            finger_count: imp.finger_count,
                            iki_ms: imp.iki_ms,
                            velocity_proxy: imp.velocity_proxy,
                            role,
                        },
                        &self.config.phrase_shaping,
                    );
                    let res_gain = (1.0 + self.last_residual[1] * 0.20).clamp(0.7, 1.3);
                    let vel = ((vel_shaped as f32 * res_gain * gain.clamp(0.4, 1.15)).round()
                        as i32)
                        .clamp(24, 127) as u8;

                    if i == 0 {
                        self.emit_note_on(
                            hand_role,
                            primary_ch,
                            *midi,
                            vel,
                            measure_idx,
                            branch,
                            now_ms,
                            out,
                        );
                    } else {
                        self.pending_events.push(PendingEvent {
                            due_ms: now_ms + i as f64 * spread_ms as f64,
                            roll_gen,
                            kind: PendingKind::NoteOn {
                                hand: hand_role,
                                channel: primary_ch,
                                midi: *midi,
                                velocity: vel,
                                measure_index: measure_idx,
                                branch,
                            },
                        });
                    }
                }
            }

            let strings_gain = self.user_blend.gain_for_channel(1);
            if strings_gain > 0.05
                && primary_ch != 1
                && le.channel != 1
                && self.is_channel_configured(1)
            {
                self.release_channel_matching(
                    1,
                    |_| true,
                    HandRole::Ensemble,
                    measure_idx,
                    branch,
                    now_ms,
                    out,
                );
                let voiced = voice_chord_for_category(
                    &chord_midis,
                    &[],
                    InstrumentCategory::BowedString,
                );
                if let Some(&pad_midi) = voiced.last() {
                    let vel = ((68.0 * strings_gain.clamp(0.4, 1.1)).round() as i32)
                        .clamp(28, 110) as u8;
                    self.emit_note_on(
                        HandRole::Ensemble,
                        1,
                        pad_midi,
                        vel,
                        measure_idx,
                        branch,
                        now_ms,
                        out,
                    );
                }
            }
            return;
        }

        for (ch, gain) in self.active_channels_with_hints(Some(arr)) {
            let cat = self.category_for_channel(ch);
            match cat {
                InstrumentCategory::Keyboard => {
                    self.release_channel_matching(
                        ch,
                        |m| m < 64,
                        HandRole::Left,
                        measure_idx,
                        branch,
                        now_ms,
                        out,
                    );
                    for (i, (midi, raw_vel)) in sorted.iter().enumerate() {
                        let role = if i == 0 {
                            VoiceRole::BassAnchor
                        } else {
                            VoiceRole::Accompaniment
                        };
                        let vel_shaped = PhraseArcShaper::shape_velocity(
                            &PhraseVelocityContext {
                                base_velocity: *raw_vel,
                                phrase_pos,
                                beat_in_measure: le.beat,
                                finger_count: imp.finger_count,
                                iki_ms: imp.iki_ms,
                                velocity_proxy: imp.velocity_proxy,
                                role,
                            },
                            &self.config.phrase_shaping,
                        );
                        let res_gain = (1.0 + self.last_residual[1] * 0.20).clamp(0.7, 1.3);
                        let vel = ((vel_shaped as f32 * res_gain * gain.clamp(0.4, 1.15)).round()
                            as i32)
                            .clamp(24, 127) as u8;
                        let hand_role = if ch == 0 {
                            HandRole::Left
                        } else {
                            HandRole::Ensemble
                        };

                        if i == 0 {
                            self.emit_note_on(
                                hand_role,
                                ch,
                                *midi,
                                vel,
                                measure_idx,
                                branch,
                                now_ms,
                                out,
                            );
                        } else {
                            self.pending_events.push(PendingEvent {
                                due_ms: now_ms + i as f64 * spread_ms as f64,
                                roll_gen,
                                kind: PendingKind::NoteOn {
                                    hand: hand_role,
                                    channel: ch,
                                    midi: *midi,
                                    velocity: vel,
                                    measure_index: measure_idx,
                                    branch,
                                },
                            });
                        }
                    }
                }
                InstrumentCategory::Bass => {
                    self.release_channel_matching(
                        ch,
                        |_| true,
                        HandRole::Ensemble,
                        measure_idx,
                        branch,
                        now_ms,
                        out,
                    );
                    let bass_notes = voice_chord_for_category(&chord_midis, &[], cat);
                    let vel = ((82.0 * gain.min(1.15)).round() as i32).clamp(28, 120) as u8;
                    for midi in bass_notes {
                        self.emit_note_on(
                            HandRole::Ensemble,
                            ch,
                            midi,
                            vel,
                            measure_idx,
                            branch,
                            now_ms,
                            out,
                        );
                    }
                }
                InstrumentCategory::BowedString => {
                    if ch == 1 || self.user_blend.gain_for_channel(ch) > 0.02 {
                        self.release_channel_matching(
                            ch,
                            |_| true,
                            HandRole::Ensemble,
                            measure_idx,
                            branch,
                            now_ms,
                            out,
                        );
                        let voiced = voice_chord_for_category(&chord_midis, &[], cat);
                        if let Some(&pad_midi) = voiced.last() {
                            let vel =
                                ((68.0 * gain.min(1.1)).round() as i32).clamp(28, 110) as u8;
                            self.emit_note_on(
                                HandRole::Ensemble,
                                ch,
                                pad_midi,
                                vel,
                                measure_idx,
                                branch,
                                now_ms,
                                out,
                            );
                        }
                    }
                }
                InstrumentCategory::PluckedString => {
                    self.release_channel_matching(
                        ch,
                        |m| m < 64,
                        HandRole::Ensemble,
                        measure_idx,
                        branch,
                        now_ms,
                        out,
                    );
                    let voiced = voice_chord_for_category(&chord_midis, &[], cat);
                    let vel = ((78.0 * gain.min(1.15)).round() as i32).clamp(30, 118) as u8;
                    for (i, midi) in voiced.into_iter().enumerate() {
                        if i == 0 {
                            self.emit_note_on(
                                HandRole::Ensemble,
                                ch,
                                midi,
                                vel,
                                measure_idx,
                                branch,
                                now_ms,
                                out,
                            );
                        } else {
                            self.pending_events.push(PendingEvent {
                                due_ms: now_ms + i as f64 * 18.0,
                                roll_gen,
                                kind: PendingKind::NoteOn {
                                    hand: HandRole::Ensemble,
                                    channel: ch,
                                    midi,
                                    velocity: vel.saturating_sub(4),
                                    measure_index: measure_idx,
                                    branch,
                                },
                            });
                        }
                    }
                }
                InstrumentCategory::Brass | InstrumentCategory::Synth => {
                    self.release_channel_matching(
                        ch,
                        |_| true,
                        HandRole::Ensemble,
                        measure_idx,
                        branch,
                        now_ms,
                        out,
                    );
                    let voiced = voice_chord_for_category(&chord_midis, &[], cat);
                    let vel = ((66.0 * gain.min(1.1)).round() as i32).clamp(26, 108) as u8;
                    for midi in voiced {
                        self.emit_note_on(
                            HandRole::Ensemble,
                            ch,
                            midi,
                            vel,
                            measure_idx,
                            branch,
                            now_ms,
                            out,
                        );
                    }
                }
                InstrumentCategory::Percussion => {
                    let voiced = voice_chord_for_category(&chord_midis, &[], cat);
                    let vel = ((62.0 * imp.velocity_proxy * gain.min(1.1)).round() as i32).clamp(22, 96) as u8;
                    for midi in voiced {
                        self.emit_timed_note(HandRole::Ensemble, ch, midi, vel, 140.0, measure_idx, branch, roll_gen, now_ms, out);
                    }
                }
                InstrumentCategory::Woodwind => {}
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_right_event(
        &mut self,
        re: &BranchRightEvent,
        imp: &KeyImpulse,
        arr: &MeasureBranch,
        measure_idx: u32,
        bpb: f32,
        branch: BranchKind,
        now_ms: f64,
        out: &mut ConductorOutput,
    ) {
        let mut notes: Vec<u8> = re
            .notes
            .iter()
            .copied()
            .filter(|&m| (21..=108).contains(&m))
            .collect();
        if notes.is_empty() {
            return;
        }

        let primary_ch = self.resolve_channel(re.channel);
        let primary_cat = self.category_for_channel(primary_ch);
        let explicit_mode = self.piece_has_explicit_channels || re.channel > 0;

        if self.config.right_hand_octave_drift
            && (!explicit_mode || primary_cat != InstrumentCategory::Bass)
        {
            let oct_shift = self.kinematics.right_octave_shift();
            if oct_shift != 0 {
                let delta = (oct_shift as i16) * 12;
                for m in &mut notes {
                    *m = (*m as i16 + delta).clamp(48, 104) as u8;
                }
                notes.sort_unstable();
                notes.dedup();
            }
        }

        let bloom_requested = imp.finger_count >= 2
            || imp.is_chord_bloom_only
            || branch == BranchKind::Virtuoso
            || self.last_residual[3] > 0.35;
        if bloom_requested
            && (!explicit_mode
                || matches!(
                    primary_cat,
                    InstrumentCategory::Keyboard | InstrumentCategory::PluckedString
                ))
            && let Some(&top) = notes.iter().max()
        {
            if top + 12 <= 108 && !notes.contains(&(top + 12)) {
                notes.push(top + 12);
            } else if top >= 60 && !notes.contains(&(top - 12)) {
                notes.push(top - 12);
            }
            for &o in re.ornament_notes.iter().take(2) {
                if (21..=108).contains(&o) && !notes.contains(&o) {
                    notes.push(o);
                }
            }
        }

        let top_midi = *notes.iter().max().unwrap_or(&notes[0]);
        let phrase_pos = self.phrase_position(measure_idx, re.beat, bpb);
        let res_gain =
            (1.0 + self.last_residual[1] * 0.18 + self.last_residual[2].max(0.0) * 0.16)
                .clamp(0.75, 1.35);

        let lead_vel = PhraseArcShaper::shape_velocity(
            &PhraseVelocityContext {
                base_velocity: 88,
                phrase_pos,
                beat_in_measure: re.beat,
                finger_count: imp.finger_count,
                iki_ms: imp.iki_ms,
                velocity_proxy: imp.velocity_proxy,
                role: VoiceRole::MelodyTop,
            },
            &self.config.phrase_shaping,
        );

        let chord_ctx = self.last_chord_midis.clone();
        self.roll_generation = self.roll_generation.wrapping_add(1);
        let roll_gen = self.roll_generation;

        if explicit_mode {
            let gain = self.user_blend.gain_for_channel(primary_ch);
            if gain >= 0.04 {
                match primary_cat {
                    InstrumentCategory::Keyboard => {
                        self.release_channel_matching(
                            primary_ch,
                            |m| m >= 64,
                            if primary_ch == 0 { HandRole::Right } else { HandRole::Ensemble },
                            measure_idx,
                            branch,
                            now_ms,
                            out,
                        );
                    }
                    InstrumentCategory::PluckedString => {
                        self.release_channel_matching(
                            primary_ch,
                            |m| m >= 60,
                            HandRole::Ensemble,
                            measure_idx,
                            branch,
                            now_ms,
                            out,
                        );
                    }
                    _ => {
                        self.release_channel_matching(
                            primary_ch,
                            |_| true,
                            HandRole::Ensemble,
                            measure_idx,
                            branch,
                            now_ms,
                            out,
                        );
                    }
                }
                let hand_role = if primary_ch == 0 {
                    HandRole::Right
                } else {
                    HandRole::Ensemble
                };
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
                            beat_in_measure: re.beat,
                            finger_count: imp.finger_count,
                            iki_ms: imp.iki_ms,
                            velocity_proxy: imp.velocity_proxy,
                            role,
                        },
                        &self.config.phrase_shaping,
                    );
                    let vel = ((shaped as f32 * res_gain * gain.clamp(0.4, 1.15)).round()
                        as i32)
                        .clamp(28, 127) as u8;
                    self.emit_note_on(
                        hand_role,
                        primary_ch,
                        midi,
                        vel,
                        measure_idx,
                        branch,
                        now_ms,
                        out,
                    );
                }
            }
            return;
        }

        for (ch, gain) in self.active_channels_with_hints(Some(arr)) {
            let cat = self.category_for_channel(ch);
            match cat {
                InstrumentCategory::Keyboard => {
                    self.release_channel_matching(
                        ch,
                        |m| m >= 64,
                        HandRole::Right,
                        measure_idx,
                        branch,
                        now_ms,
                        out,
                    );
                    let hand_role = if ch == 0 {
                        HandRole::Right
                    } else {
                        HandRole::Ensemble
                    };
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
                                beat_in_measure: re.beat,
                                finger_count: imp.finger_count,
                                iki_ms: imp.iki_ms,
                                velocity_proxy: imp.velocity_proxy,
                                role,
                            },
                            &self.config.phrase_shaping,
                        );
                        let vel = ((shaped as f32 * res_gain * gain.clamp(0.4, 1.15)).round()
                            as i32)
                            .clamp(28, 127) as u8;
                        self.emit_note_on(
                            hand_role,
                            ch,
                            midi,
                            vel,
                            measure_idx,
                            branch,
                            now_ms,
                            out,
                        );
                    }
                }
                InstrumentCategory::BowedString
                | InstrumentCategory::Woodwind
                | InstrumentCategory::Brass => {
                    self.release_channel_matching(
                        ch,
                        |_| true,
                        HandRole::Ensemble,
                        measure_idx,
                        branch,
                        now_ms,
                        out,
                    );
                    let voiced = voice_chord_for_category(&chord_ctx, &notes, cat);
                    let cat_scale = if cat == InstrumentCategory::BowedString && ch == 1 {
                        0.82
                    } else {
                        1.0
                    };
                    let vel = ((lead_vel as f32 * cat_scale * gain.clamp(0.4, 1.15)).round()
                        as i32)
                        .clamp(28, 127) as u8;
                    for midi in voiced {
                        self.emit_note_on(
                            HandRole::Ensemble,
                            ch,
                            midi,
                            vel,
                            measure_idx,
                            branch,
                            now_ms,
                            out,
                        );
                    }
                }
                InstrumentCategory::PluckedString => {
                    self.release_channel_matching(
                        ch,
                        |m| m >= 60,
                        HandRole::Ensemble,
                        measure_idx,
                        branch,
                        now_ms,
                        out,
                    );
                    let voiced = voice_chord_for_category(&[], &notes, cat);
                    let vel =
                        ((lead_vel as f32 * gain.clamp(0.4, 1.15)).round() as i32).clamp(28, 127)
                            as u8;
                    for midi in voiced {
                        self.emit_note_on(
                            HandRole::Ensemble,
                            ch,
                            midi,
                            vel,
                            measure_idx,
                            branch,
                            now_ms,
                            out,
                        );
                    }
                }
                InstrumentCategory::Synth => {
                    let voiced = voice_chord_for_category(&[], &notes, cat);
                    let vel = ((lead_vel as f32 * 0.85 * gain.min(1.1)).round() as i32)
                        .clamp(24, 116) as u8;
                    for midi in voiced {
                        self.emit_note_on(
                            HandRole::Ensemble,
                            ch,
                            midi,
                            vel,
                            measure_idx,
                            branch,
                            now_ms,
                            out,
                        );
                    }
                }
                InstrumentCategory::Percussion if imp.finger_count >= 2 => {
                    let voiced = voice_chord_for_category(&chord_ctx, &notes, cat);
                    let vel = ((lead_vel as f32 * 0.65 * gain.min(1.1)).round() as i32).clamp(24, 100) as u8;
                    for midi in voiced {
                        self.emit_timed_note(HandRole::Ensemble, ch, midi, vel, 140.0, measure_idx, branch, roll_gen, now_ms, out);
                    }
                }
                InstrumentCategory::Bass | InstrumentCategory::Percussion => {}
            }
        }
    }

    /// Runs one deterministic 100 Hz control frame (`now_ms` monotonic milliseconds).
    pub fn tick(&mut self, now_ms: f64) -> ConductorOutput {
        self.last_now_ms = now_ms;
        let mut out = ConductorOutput::default();

        self.drain_delayed_audio_queue(now_ms, &mut out);
        self.drain_pending_events(now_ms, &mut out);

        if self.recorder.is_replaying() {
            let step = self.recorder.advance_replay(now_ms);
            let delay_ms = self.active_broadcast_delay_ms();
            if !step.events.is_empty() {
                out.hand_keyframes = solve_hand_keyframes(&step.events, &step.controls);
            }
            for ctrl in step.controls {
                let v = ctrl.value.clamp(0.0, 1.0);
                if delay_ms > 0.0 {
                    if ctrl.cc == 64 && ctrl.channel == 0 {
                        self.last_sustain = v;
                    }
                    self.delayed_audio_queue.push_back(DelayedAudioCommand {
                        due_ms: now_ms + delay_ms,
                        roll_gen: self.roll_generation,
                        cmd: SynthCommand::ControlChange {
                            channel: ctrl.channel,
                            cc: ctrl.cc,
                            value: v,
                        },
                    });
                } else {
                    self.emit_cc(ctrl.channel, ctrl.cc, v, now_ms, &mut out);
                }
            }
            for ev in step.events {
                let cmd = if ev.is_note_on && ev.velocity > 0 {
                    SynthCommand::NoteOn {
                        channel: ev.channel,
                        midi: ev.midi,
                        velocity: ev.velocity,
                    }
                } else {
                    SynthCommand::NoteOff {
                        channel: ev.channel,
                        midi: ev.midi,
                    }
                };
                if delay_ms > 0.0 {
                    self.delayed_audio_queue.push_back(DelayedAudioCommand {
                        due_ms: now_ms + delay_ms,
                        roll_gen: self.roll_generation,
                        cmd,
                    });
                } else {
                    match &cmd {
                        SynthCommand::NoteOn { channel, midi, .. } => {
                            self.active_notes.insert(ActiveNoteKey {
                                channel: *channel,
                                midi: *midi,
                            });
                        }
                        SynthCommand::NoteOff { channel, midi } => {
                            self.active_notes.remove(&ActiveNoteKey {
                                channel: *channel,
                                midi: *midi,
                            });
                        }
                        _ => {}
                    }
                    out.audio_commands.push(cmd);
                }
                out.action_events.push(ev);
            }
        } else if self.config.mode == ControlMode::ShowcaseReplay && self.showcase_playing {
            self.tick_showcase_score(now_ms, &mut out);
        }

        let kin = self.kinematics.tick(now_ms);
        let analog_active = self.is_analog_active(now_ms);
        if self.config.mode == ControlMode::FreeConductor {
            let breath_active = self.config.mic_breath_enabled && self.breath.active;
            let pre_gate_open = kin.key_active
                || breath_active
                || kin.baton_active
                || kin.gamepad_active
                || analog_active;
            if self.config.zero_input_hard_gate && !pre_gate_open {
                self.pending_flow_events.clear();
            } else {
                self.drain_pending_flow_events(now_ms, &mut out);
            }
        } else if !self.pending_flow_events.is_empty() {
            self.pending_flow_events.clear();
        }
        self.harmonic_change_pulse *= 0.80;
        if self.harmonic_change_pulse < 0.02 {
            self.harmonic_change_pulse = 0.0;
        }

        let u = self.build_marw_input(&kin);
        let activity_gate = if self.config.mode == ControlMode::TypingMusic {
            if self.typing.is_active() {
                1.0
            } else {
                MarwInferenceEngine::compute_activity_gate(&u)
            }
        } else {
            MarwInferenceEngine::compute_activity_gate(&u)
        };
        let residual = self.marw.infer_step(&u, activity_gate);
        self.last_residual = residual;

        let gate_open = if self.config.mode == ControlMode::TypingMusic {
            let env_plan = self.typing.tick_envelope(
                now_ms,
                self.config.typing_sustain_hold_sec,
                self.config.typing_fade_out_sec,
                &mut self.user_blend,
                &self.target_blend,
            );
            if let Some(drop_ped) = env_plan.release_notes_drop_pedal {
                self.release_all_notes(drop_ped, now_ms, &mut out);
            } else if let Some(sus) = env_plan.sustain_cc64 {
                self.emit_sustain(0, sus, now_ms, &mut out);
                for ch in 1u8..16 {
                    if self.is_sustain_channel(ch)
                        && (self.user_blend.gain_for_channel(ch) > 0.02
                            || self.piece_default_channels.contains_key(&ch))
                    {
                        self.emit_cc(ch, 64, sus, now_ms, &mut out);
                    }
                }
            }
            if let Some(blend) = env_plan.blend_override {
                out.audio_commands.push(SynthCommand::SetBlend(blend));
            }
            self.typing.is_active()
        } else {
            let breath_active = self.config.mic_breath_enabled && self.breath.active;
            let open = kin.key_active
                || breath_active
                || kin.baton_active
                || kin.gamepad_active
                || analog_active;

            if self.config.mode == ControlMode::FreeConductor
                && self.config.zero_input_hard_gate
                && !open
                && (self.was_gate_open
                    || (!self.active_notes.is_empty() && self.kinematics.held_keys_count() == 0))
            {
                self.release_all_notes(true, now_ms, &mut out);
            }
            self.was_gate_open = open;

            if open {
                self.emit_continuous_expression(&kin, &residual, now_ms, &mut out);
            }
            open
        };

        self.last_marw_sample = if gate_open {
            Some((u, self.compute_reference_residual()))
        } else {
            None
        };

        if self.recorder.is_recording() && (gate_open || !self.active_notes.is_empty()) {
            self.recorder.record_control(
                ControlFrame {
                    timestamp_ms: 0.0,
                    channel: 0,
                    cc: 64,
                    value: self.last_sustain,
                },
                now_ms,
            );
            if (now_ms - self.last_trajectory_record_ms) >= 30.0 {
                self.record_trajectory_snapshot(&kin, now_ms);
            }
        }

        self.telemetry_counter = self.telemetry_counter.wrapping_add(1);
        if self.telemetry_counter >= 3 {
            self.telemetry_counter = 0;
            let active_now = gate_open
                || !self.active_notes.is_empty()
                || !self.delayed_audio_queue.is_empty()
                || self.recorder.is_replaying()
                || (self.config.mode == ControlMode::ShowcaseReplay && self.showcase_playing);
            if active_now {
                self.was_telemetry_active = true;
                out.telemetry = Some(self.build_telemetry(&kin, gate_open));
            } else if self.was_telemetry_active {
                self.was_telemetry_active = false;
                out.telemetry = Some(self.build_telemetry(&kin, false));
            }
        }

        out
    }

    fn active_broadcast_delay_ms(&self) -> f64 {
        if self.config.broadcast_delay_ms.is_finite() && self.config.broadcast_delay_ms > 0.0 {
            self.config.broadcast_delay_ms.clamp(0.0, 2000.0) as f64
        } else {
            0.0
        }
    }

    fn drain_delayed_audio_queue(&mut self, now_ms: f64, out: &mut ConductorOutput) {
        if self.delayed_audio_queue.is_empty() {
            return;
        }
        let mut remaining = VecDeque::with_capacity(self.delayed_audio_queue.len());
        while let Some(item) = self.delayed_audio_queue.pop_front() {
            if item.due_ms > now_ms {
                remaining.push_back(item);
                continue;
            }
            if item.roll_gen != self.roll_generation {
                continue;
            }
            match &item.cmd {
                SynthCommand::NoteOn { channel, midi, .. } => {
                    self.active_notes.insert(ActiveNoteKey {
                        channel: *channel,
                        midi: *midi,
                    });
                }
                SynthCommand::NoteOff { channel, midi } => {
                    self.active_notes.remove(&ActiveNoteKey {
                        channel: *channel,
                        midi: *midi,
                    });
                }
                _ => {}
            }
            out.audio_commands.push(item.cmd);
        }
        self.delayed_audio_queue = remaining;
    }

    fn drain_pending_events(&mut self, now_ms: f64, out: &mut ConductorOutput) {
        if self.pending_events.is_empty() {
            return;
        }
        let mut remaining = Vec::new();
        let due_list = std::mem::take(&mut self.pending_events);
        for ev in due_list {
            if ev.due_ms > now_ms {
                remaining.push(ev);
                continue;
            }
            if ev.roll_gen != self.roll_generation {
                continue;
            }
            match ev.kind {
                PendingKind::NoteOn {
                    hand,
                    channel,
                    midi,
                    velocity,
                    measure_index,
                    branch,
                } => {
                    self.emit_note_on(hand, channel, midi, velocity, measure_index, branch, now_ms, out);
                }
                PendingKind::NoteOff {
                    hand,
                    channel,
                    midi,
                    measure_index,
                    branch,
                    audio_delay_ms,
                } => {
                    if audio_delay_ms > 0.0 {
                        let action_ev = ActionEvent {
                            timestamp_ms: now_ms,
                            hand,
                            channel,
                            midi,
                            velocity: 0,
                            is_note_on: false,
                            measure_index,
                            branch,
                        };
                        if self.recorder.is_recording() {
                            self.recorder.record_action(action_ev.clone(), now_ms);
                        }
                        out.action_events.push(action_ev);
                        self.delayed_audio_queue.push_back(DelayedAudioCommand {
                            due_ms: now_ms + audio_delay_ms,
                            roll_gen: ev.roll_gen,
                            cmd: SynthCommand::NoteOff { channel, midi },
                        });
                    } else {
                        self.emit_note_off(hand, channel, midi, measure_index, branch, now_ms, out);
                    }
                }
                PendingKind::RestoreSustain { channels, value } => {
                    if self.config.mode == ControlMode::TypingMusic && self.typing.is_active() {
                        self.typing.set_current_sustain(value);
                    }
                    self.emit_sustain(0, value, now_ms, out);
                    for ch in channels {
                        if ch != 0 {
                            self.emit_cc(ch, 64, value, now_ms, out);
                        }
                    }
                }
                PendingKind::BackspaceResolve {
                    channels,
                    retreat_midi,
                    target_midi,
                    measure_index,
                    branch,
                    backspace_gen,
                } => {
                    if self.config.mode == ControlMode::TypingMusic
                        && self.typing.backspace_gen == backspace_gen
                        && self.typing.is_active()
                        && !self.typing.voices_released()
                    {
                        for ch in channels {
                            let role = if ch == 0 {
                                HandRole::Right
                            } else {
                                HandRole::Ensemble
                            };
                            self.emit_note_off(
                                role,
                                ch,
                                retreat_midi,
                                measure_index,
                                branch,
                                now_ms,
                                out,
                            );
                            self.emit_note_on(
                                role,
                                ch,
                                target_midi,
                                60,
                                measure_index,
                                branch,
                                now_ms,
                                out,
                            );
                        }
                    }
                }
            }
        }
        self.pending_events = remaining;
    }

    fn tick_showcase_score(&mut self, now_ms: f64, out: &mut ConductorOutput) {
        if self.measures.is_empty() {
            return;
        }
        let dt_ms = self
            .showcase_last_tick_ms
            .map(|prev| (now_ms - prev).clamp(0.0, 100.0))
            .unwrap_or(0.0);
        self.showcase_last_tick_ms = Some(now_ms);

        let m_idx = self.measure_index.min(self.measures.len() - 1);
        let rubato = self.measures[m_idx].rubato_factor.clamp(0.5, 1.5);
        let bpb = self.measures[m_idx].beats_per_measure.max(1.0);
        let beat_ms = 60_000.0 / (self.base_bpm * rubato).max(20.0) as f64;
        self.showcase_beat_in_measure += (dt_ms / beat_ms) as f32;

        let eff_branch = self.active_branch;
        let arr = self.measures[m_idx]
            .branches
            .get(&eff_branch)
            .or_else(|| self.measures[m_idx].branches.get(&BranchKind::Standard))
            .cloned();

        let delay_ms = self.active_broadcast_delay_ms();
        let mut slice_events = Vec::new();
        let mut slice_controls = Vec::new();

        if let Some(arr) = arr {
            let roll_gen = self.roll_generation;
            while let Some(le) = arr.left_events.get(self.showcase_left_cursor) {
                if le.beat <= self.showcase_beat_in_measure {
                    let left_ch = self.resolve_channel(le.channel);
                    let sus_val = le.pedal_depth.clamp(0.0, 1.0);
                    self.last_sustain = sus_val;
                    slice_controls.push(ControlFrame {
                        timestamp_ms: now_ms,
                        channel: 0,
                        cc: 64,
                        value: sus_val,
                    });
                    if delay_ms > 0.0 {
                        self.delayed_audio_queue.push_back(DelayedAudioCommand {
                            due_ms: now_ms + delay_ms,
                            roll_gen,
                            cmd: SynthCommand::ControlChange {
                                channel: 0,
                                cc: 64,
                                value: sus_val,
                            },
                        });
                        if left_ch != 0 && self.is_sustain_channel(left_ch) {
                            self.delayed_audio_queue.push_back(DelayedAudioCommand {
                                due_ms: now_ms + delay_ms,
                                roll_gen,
                                cmd: SynthCommand::ControlChange {
                                    channel: left_ch,
                                    cc: 64,
                                    value: sus_val,
                                },
                            });
                        }
                    } else {
                        self.emit_sustain_with_primary(left_ch, sus_val, now_ms, out);
                    }
                    let dur_ms = le.duration_beats.max(0.25) as f64 * beat_ms;
                    for (i, &midi) in le.notes.iter().enumerate() {
                        let vel = le.velocities.get(i).copied().unwrap_or(72);
                        let ev = self.schedule_showcase_note(
                            HandRole::Left,
                            left_ch,
                            midi,
                            vel,
                            dur_ms,
                            m_idx as u32,
                            eff_branch,
                            roll_gen,
                            delay_ms,
                            now_ms,
                            out,
                        );
                        slice_events.push(ev);
                    }
                    // Tasteful Strings (Ch 1) pad layer ONLY when user_blend.channel_gain(1) > 0.05 and le.channel != 1.
                    let strings_gain = self.user_blend.gain_for_channel(1);
                    if strings_gain > 0.05
                        && le.channel != 1
                        && left_ch != 1
                        && self.is_channel_configured(1)
                    {
                        let chord_midis: Vec<u8> = le
                            .notes
                            .iter()
                            .copied()
                            .filter(|&m| (21..=108).contains(&m))
                            .collect();
                        let voiced = voice_chord_for_category(
                            &chord_midis,
                            &[],
                            InstrumentCategory::BowedString,
                        );
                        if let Some(&pad_midi) = voiced.last() {
                            let base_vel = le.velocities.first().copied().unwrap_or(68) as f32;
                            let pad_vel = ((base_vel * 0.78 * strings_gain.clamp(0.4, 1.1))
                                .round() as i32)
                                .clamp(24, 102) as u8;
                            let pad_dur_ms = (dur_ms * 0.95).max(80.0);
                            let ev = self.schedule_showcase_note(
                                HandRole::Ensemble,
                                1,
                                pad_midi,
                                pad_vel,
                                pad_dur_ms,
                                m_idx as u32,
                                eff_branch,
                                roll_gen,
                                delay_ms,
                                now_ms,
                                out,
                            );
                            slice_events.push(ev);
                        }
                    }
                    self.showcase_left_cursor += 1;
                } else {
                    break;
                }
            }
            while let Some(re) = arr.right_events.get(self.showcase_right_cursor) {
                if re.beat <= self.showcase_beat_in_measure {
                    let right_ch = self.resolve_channel(re.channel);
                    let dur_ms = re.duration_beats.max(0.2) as f64 * beat_ms;
                    for (i, &midi) in re.notes.iter().enumerate() {
                        let vel = re.velocities.get(i).copied().unwrap_or(84);
                        let ev = self.schedule_showcase_note(
                            HandRole::Right,
                            right_ch,
                            midi,
                            vel,
                            dur_ms,
                            m_idx as u32,
                            eff_branch,
                            roll_gen,
                            delay_ms,
                            now_ms,
                            out,
                        );
                        slice_events.push(ev);
                    }
                    self.showcase_right_cursor += 1;
                } else {
                    break;
                }
            }
        }

        if !slice_events.is_empty() {
            out.hand_keyframes = solve_hand_keyframes(&slice_events, &slice_controls);
        }

        if self.showcase_beat_in_measure >= bpb {
            self.showcase_beat_in_measure -= bpb;
            self.showcase_left_cursor = 0;
            self.showcase_right_cursor = 0;
            if !self.vamp_hold {
                self.measure_index = (m_idx + 1) % self.measures.len();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn schedule_showcase_note(
        &mut self,
        hand: HandRole,
        channel: u8,
        midi: u8,
        velocity: u8,
        duration_ms: f64,
        measure_index: u32,
        branch: BranchKind,
        roll_gen: u64,
        delay_ms: f64,
        now_ms: f64,
        out: &mut ConductorOutput,
    ) -> ActionEvent {
        let ev = ActionEvent {
            timestamp_ms: now_ms,
            hand,
            channel,
            midi,
            velocity,
            is_note_on: true,
            measure_index,
            branch,
        };
        if delay_ms > 0.0 {
            if self.recorder.is_recording() {
                self.recorder.record_action(ev.clone(), now_ms);
            }
            out.action_events.push(ev.clone());
            self.delayed_audio_queue.push_back(DelayedAudioCommand {
                due_ms: now_ms + delay_ms,
                roll_gen,
                cmd: SynthCommand::NoteOn {
                    channel,
                    midi,
                    velocity,
                },
            });
        } else {
            self.emit_note_on(hand, channel, midi, velocity, measure_index, branch, now_ms, out);
        }
        self.pending_events.push(PendingEvent {
            due_ms: now_ms + duration_ms,
            roll_gen,
            kind: PendingKind::NoteOff {
                hand,
                channel,
                midi,
                measure_index,
                branch,
                audio_delay_ms: delay_ms,
            },
        });
        ev
    }

    fn emit_continuous_expression(
        &mut self,
        kin: &KinematicsSnapshot,
        residual: &[f32; MARW_OUTPUT_DIM],
        now_ms: f64,
        out: &mut ConductorOutput,
    ) {
        let breath_active = self.config.mic_breath_enabled && self.breath.active;
        let expr = if breath_active {
            (0.35 + self.breath.rms * 0.65).clamp(0.25, 1.0)
        } else if kin.baton_active {
            (0.35 + kin.baton_y * 0.65 + residual[1] * 0.15).clamp(0.30, 1.0)
        } else if kin.gamepad_active && kin.gamepad_rt > 0.05 {
            (0.35 + kin.gamepad_rt * 0.65).clamp(0.30, 1.0)
        } else if self.is_analog_active(now_ms) {
            self.last_analog_expr.clamp(0.18, 1.0)
        } else {
            (0.82 + residual[1] * 0.18).clamp(0.40, 1.0)
        };

        self.emit_cc(0, 11, expr, now_ms, out);
        for (ch, _) in self.active_channels_with_hints(None) {
            if ch != 0
                && matches!(
                    self.category_for_channel(ch),
                    InstrumentCategory::BowedString
                        | InstrumentCategory::Woodwind
                        | InstrumentCategory::Brass
                        | InstrumentCategory::Synth
                )
            {
                self.emit_cc(ch, 11, expr, now_ms, out);
            }
        }

        if breath_active {
            let bend = (self.breath.rel_pitch_semi / 2.0).clamp(-1.0, 1.0);
            let mut bent = [false; 16];
            for (ch, _) in self.active_channels_with_hints(None) {
                let scale = match self.category_for_channel(ch) {
                    InstrumentCategory::BowedString => 1.0,
                    InstrumentCategory::Woodwind => 0.65,
                    InstrumentCategory::Brass => 0.55,
                    InstrumentCategory::PluckedString => 0.25,
                    InstrumentCategory::Synth => 0.50,
                    _ => 0.0,
                };
                if scale > 0.0 {
                    out.audio_commands.push(SynthCommand::PitchBend {
                        channel: ch,
                        value: (bend * scale).clamp(-1.0, 1.0),
                    });
                    bent[ch as usize] = true;
                }
            }
            for (ch, scale) in [(2u8, 1.0f32), (4, 0.65), (1, 0.35)] {
                if !bent[ch as usize] {
                    out.audio_commands.push(SynthCommand::PitchBend {
                        channel: ch,
                        value: (bend * scale).clamp(-1.0, 1.0),
                    });
                }
            }
        } else if kin.gamepad_active && kin.gamepad_rsx.abs() > 0.08 {
            let bend = kin.gamepad_rsx.clamp(-1.0, 1.0);
            for (ch, _) in self.active_channels_with_hints(None) {
                let scale = match self.category_for_channel(ch) {
                    InstrumentCategory::BowedString => 1.0,
                    InstrumentCategory::Woodwind | InstrumentCategory::Brass => 0.65,
                    _ => 0.0,
                };
                if scale > 0.0 {
                    out.audio_commands.push(SynthCommand::PitchBend {
                        channel: ch,
                        value: (bend * scale).clamp(-1.0, 1.0),
                    });
                }
            }
        }

        if kin.gamepad_active && kin.gamepad_lt > 0.06 {
            self.emit_sustain(0, kin.gamepad_lt.min(1.0), now_ms, out);
        }

        if self.config.mouse_baton_enabled && kin.baton_active && (kin.baton_x - 0.5).abs() > 0.06 {
            let idx = ((kin.baton_x * 6.0).floor() as usize).min(5);
            self.active_branch = [
                BranchKind::Sparse,
                BranchKind::Standard,
                BranchKind::Virtuoso,
                BranchKind::DarkMinor,
                BranchKind::Jazz,
                BranchKind::Baroque,
            ][idx];
        }
    }

    /// Builds the exact 48-dimensional MARW input vector (`u[0..36]` human features,
    /// `u[36..48]` 12-dim song state `s(phi)`) used identically by both inference and training.
    pub fn build_marw_input(&self, kin: &KinematicsSnapshot) -> [f32; MARW_INPUT_DIM] {
        let mut u = [0.0f32; MARW_INPUT_DIM];

        if kin.key_active {
            u[0] = kin.left_impulse;
            u[1] = kin.right_impulse;
            u[2] = (kin.hold_duration_sec / 2.0).min(1.0);
            u[3] = (kin.inter_onset_rate_hz / 12.0).min(1.0);
            u[4] = kin.key_accel;
            u[5] = kin.finger_count as f32 / 5.0;
            u[6] = (kin.hand_spread_mm / 150.0).min(1.0);
            u[7] = (kin.lr_offset_ms / 150.0).clamp(-1.0, 1.0);
            u[8] = kin.anti_mispress_confidence;
            u[9] = kin.cluster_velocity_proxy;
            u[10] = kin.sustain_pedal;
            u[11] = if kin.vamp_hold { 1.0 } else { 0.0 };
            u[12] = ((kin.left_centroid_x - 100.0) / 100.0).clamp(-1.0, 1.0);
            u[13] = ((kin.right_centroid_x - 200.0) / 100.0).clamp(-1.0, 1.0);
            u[14] = (kin.keys_held_count as f32 / 5.0).min(1.0);
            u[15] = 1.0;
        } else if self.config.mode == ControlMode::TypingMusic && self.typing.is_active() {
            let typing_telem = self.typing.to_telemetry(self.config.typing_sub_mode);
            u[3] = (typing_telem.wpm / 120.0).clamp(0.0, 1.0);
            u[9] = 0.65;
            u[10] = self.typing.current_sustain().clamp(0.0, 1.0);
            u[15] = 1.0;
        }

        if self.config.mic_breath_enabled && self.breath.active {
            u[16] = self.breath.rms;
            u[18] = (self.breath.rel_pitch_semi / 12.0).clamp(-1.0, 1.0);
            u[19] = self.breath.vibrato;
            u[21] = 1.0;
        }

        if self.is_analog_active(self.last_now_ms) {
            u[22] = self.last_analog_pressure;
            u[23] = self.last_analog_bend;
            u[24] = self.last_sustain;
            u[25] = 1.0;
        }

        if kin.baton_active || kin.gamepad_active {
            if kin.baton_active {
                u[28] = (kin.baton_x - 0.5) * 2.0;
                u[29] = (kin.baton_y - 0.5) * 2.0;
                u[30] = (kin.baton_density - 0.5) * 2.0;
            }
            if kin.gamepad_active {
                u[31] = kin.gamepad_lt;
                u[32] = kin.gamepad_rt;
                u[33] = kin.gamepad_lsx;
                u[34] = kin.gamepad_rsy;
            }
            u[35] = 1.0;
        }

        let m_count = self.measures.len().max(1);
        let m_idx = self.measure_index.min(m_count - 1);
        let phrase_pos = m_idx as f32 / m_count as f32;
        u[36] = phrase_pos;
        u[44] = (std::f32::consts::PI * phrase_pos).sin();
        u[45] = self.harmonic_change_pulse;
        let br_idx = BranchKind::ALL
            .iter()
            .position(|&b| b == self.active_branch)
            .unwrap_or(1);
        u[46] = br_idx as f32 / 6.0;
        u[47] = if self.vamp_hold { 1.0 } else { 0.0 };

        if let Some(m) = self.measures.get(m_idx) {
            let arr = m
                .branches
                .get(&self.active_branch)
                .or_else(|| m.branches.get(&BranchKind::Standard));
            let r_steps = arr.map(|a| a.right_events.len().max(1)).unwrap_or(4);
            let l_steps = arr.map(|a| a.left_events.len()).unwrap_or(4);
            let beat_phase = (self.right_index % r_steps) as f32 / r_steps as f32;
            u[37] = (2.0 * std::f32::consts::PI * beat_phase).sin();
            u[38] = (2.0 * std::f32::consts::PI * beat_phase).cos();
            u[39] = ((l_steps + r_steps) as f32 / 16.0).min(1.0);
            u[40] = m.tension;
            u[41] = m.root_rel_pc as f32 / 11.0;
            u[42] = if m.is_minor { 1.0 } else { 0.0 };
            u[43] = 0.5 + 0.1 * (m.root_rel_pc % 5) as f32;
        }

        u
    }

    /// Computes the true musical reference residual `Δy_ref(φ) = Y_expr(φ) - Y_neutral(φ)`
    /// directly from the active score measure's `rubatoFactor`, `dynamics`, `pedalDepth`,
    /// `tension`, `melodyLift`, and `articulation` (never self-referential to model output).
    pub fn compute_reference_residual(&self) -> [f32; MARW_OUTPUT_DIM] {
        let m_count = self.measures.len().max(1);
        let m_idx = self.measure_index.min(m_count - 1);
        let (rubato, dynamics, pedal_depth, tension, articulation, bpb) =
            if let Some(m) = self.measures.get(m_idx) {
                (
                    m.rubato_factor,
                    m.dynamics,
                    m.pedal_depth,
                    m.tension,
                    m.articulation.as_str(),
                    m.beats_per_measure,
                )
            } else {
                (1.0, 0.55, 0.72, 0.25, "legato", 4.0)
            };
        let beat = self
            .measures
            .get(m_idx)
            .and_then(|m| {
                m.branches
                    .get(&self.active_branch)
                    .and_then(|b| b.right_events.get(self.right_index))
                    .map(|r| r.beat)
            })
            .unwrap_or(0.0);
        let phrase_pos = self.phrase_position(self.current_measure_u32(), beat, bpb);
        let arc_wave = (std::f32::consts::PI * phrase_pos).sin();
        let melody_lift = self.config.phrase_shaping.melody_lift.clamp(0.0, 1.0);
        let arc_depth = self.config.phrase_shaping.phrase_arc_depth.clamp(0.0, 1.0);

        let art_delta = match articulation.to_ascii_lowercase().as_str() {
            "espressivo" | "tenuto" => 0.52,
            "legato" => 0.38,
            "bell" | "martellato" => -0.22,
            "staccato" | "spiccato" => -0.45,
            _ => 0.20,
        };

        [
            ((rubato - 1.0) * 1.5 + (tension - 0.25) * 0.18).clamp(-1.0, 1.0),
            ((dynamics - 0.50) * 1.35 + 0.14 * arc_depth * arc_wave).clamp(-1.0, 1.0),
            (melody_lift * (0.65 + 0.35 * tension)).clamp(-1.0, 1.0),
            ((tension - 0.25) * 0.70 + (dynamics - 0.52) * 0.45).clamp(-1.0, 1.0),
            ((pedal_depth - 0.50) * 1.35).clamp(-1.0, 1.0),
            art_delta,
            ((tension - 0.20) * 1.15).clamp(-1.0, 1.0),
            ((tension * 0.45 + dynamics * 0.35 + melody_lift * 0.25) - 0.30).clamp(-1.0, 1.0),
        ]
    }

    fn build_telemetry(&self, kin: &KinematicsSnapshot, gate_open: bool) -> ConductorTelemetry {
        let total_measures = self.measures.len() as u32;
        let cur_m = self.measures.get(self.measure_index);
        let bpb = cur_m.map(|m| m.beats_per_measure).unwrap_or(4.0);
        let beat_in_measure = if self.config.mode == ControlMode::ShowcaseReplay && self.showcase_playing {
            self.showcase_beat_in_measure
        } else {
            cur_m
                .and_then(|m| {
                    m.branches
                        .get(&self.active_branch)
                        .and_then(|b| b.right_events.get(self.right_index))
                        .map(|r| r.beat)
                })
                .unwrap_or(0.0)
        };
        let eff_branch = if self.config.mode == ControlMode::TypingMusic {
            self.typing
                .effective_branch(self.config.typing_sub_mode, self.active_branch)
        } else {
            self.active_branch
        };

        let active_chord = self.resolve_active_chord_spec(cur_m, beat_in_measure);
        let chord_symbol = if !self.last_chord_symbol.is_empty() && self.live_chord.is_some() {
            self.last_chord_symbol.clone()
        } else {
            format_chord_symbol(self.home_tonic_pc, &active_chord)
        };
        let roman_numeral = if !active_chord.roman.is_empty() {
            active_chord.roman.clone()
        } else {
            roman_for_degree(
                active_chord.root_rel_pc,
                &active_chord.quality,
                self.piece_is_minor,
            )
        };
        let (next_chord_root_rel_pc, next_chord_quality) =
            self.resolve_next_chord(beat_in_measure);

        let left_row_color = if self.config.row_chord_color_shift {
            kin.left_row_color
        } else {
            0
        };
        let right_octave_shift = if self.config.right_hand_octave_drift {
            kin.right_octave_shift
        } else {
            0
        };

        ConductorTelemetry {
            mode: self.config.mode,
            advancement: self.config.advancement,
            piece_id: self.piece_id.clone(),
            measure_index: self.current_measure_u32(),
            total_measures,
            beat_in_measure,
            phrase_progress: self.phrase_position(self.current_measure_u32(), beat_in_measure, bpb),
            active_branch: eff_branch,
            vamp_hold: self.vamp_hold || kin.vamp_hold,
            zero_gate_open: gate_open,
            is_recording: self.recorder.is_recording(),
            is_replaying: self.recorder.is_replaying(),
            sustain_pedal: if self.config.mode == ControlMode::TypingMusic {
                self.typing.current_sustain()
            } else {
                self.last_sustain
            },
            current_bpm: self.base_bpm * cur_m.map(|m| m.rubato_factor).unwrap_or(1.0),
            hand_clusters: kin.to_telemetry(),
            breath: self.breath.clone(),
            residual: if gate_open { self.last_residual } else { [0.0; 8] },
            instrument_blend: TypingState::effective_blend(
                &self.user_blend,
                if self.config.mode == ControlMode::TypingMusic {
                    self.typing.strings_boost()
                } else {
                    0.0
                },
            ),
            inference_latency_us: self.marw.last_latency_us(),
            active_midi_notes: self.active_notes.iter().map(|k| k.midi).collect(),
            typing: self.typing.to_telemetry(self.config.typing_sub_mode),
            chord_symbol,
            roman_numeral,
            chord_root_rel_pc: active_chord.root_rel_pc,
            chord_quality: active_chord.quality,
            chord_is_borrowed: active_chord.is_borrowed,
            chord_tension: active_chord.tension,
            tension_phase: active_chord.tension_phase,
            causal_note: cur_m.map(|m| m.causal_note.clone()).unwrap_or_default(),
            section_name: cur_m.map(|m| m.section_name.clone()).unwrap_or_default(),
            next_chord_root_rel_pc,
            next_chord_quality,
            left_row_color,
            right_octave_shift,
            global_hid_active: self.global_hid_active,
            rapid_accompaniment_count: self.rapid_accompaniment_count,
            active_instrument_channels: self.user_blend.active_channels(),
        }
    }

    fn resolve_active_chord_spec(
        &self,
        cur_m: Option<&CompiledMeasure>,
        beat_in_measure: f32,
    ) -> ChordSpec {
        if let Some(live) = &self.live_chord {
            return live.clone();
        }
        if let Some(m) = cur_m {
            return self.chord_for_beat(m, beat_in_measure);
        }
        ChordSpec {
            root_rel_pc: 0,
            quality: if self.piece_is_minor { "min" } else { "maj" }.to_string(),
            bass_rel_pc: None,
            roman: if self.piece_is_minor { "i" } else { "I" }.to_string(),
            is_borrowed: false,
            tension: 0.16,
            tension_phase: "home".to_string(),
        }
    }

    fn chord_for_beat(&self, measure: &CompiledMeasure, beat: f32) -> ChordSpec {
        measure
            .chords
            .iter()
            .rev()
            .find(|(b, _)| *b <= beat + 0.05)
            .map(|(_, c)| c.clone())
            .unwrap_or_else(|| measure.chord_spec.clone())
    }

    fn resolve_next_chord(&self, beat_in_measure: f32) -> (Option<u8>, Option<String>) {
        let Some(cur_m) = self.measures.get(self.measure_index) else {
            return (None, None);
        };
        if let Some((_, next_in_bar)) = cur_m
            .chords
            .iter()
            .find(|(b, _)| *b > beat_in_measure + 0.05)
        {
            return (
                Some(next_in_bar.root_rel_pc),
                Some(next_in_bar.quality.clone()),
            );
        }
        if self.measures.len() > 1 {
            let next_idx = (self.measure_index + 1) % self.measures.len();
            if let Some(next_m) = self.measures.get(next_idx) {
                return (
                    Some(next_m.chord_spec.root_rel_pc),
                    Some(next_m.chord_spec.quality.clone()),
                );
            }
        }
        (None, None)
    }

    fn active_chord_pool(&self) -> Vec<u8> {
        let mut pool = if !self.last_chord_midis.is_empty() {
            self.last_chord_midis.clone()
        } else {
            let spec = self.resolve_active_chord_spec(
                self.measures.get(self.measure_index),
                0.0,
            );
            let root = 48 + ((self.home_tonic_pc + spec.root_rel_pc) % 12);
            apply_row_chord_color(root, &spec.quality, 0)
        };
        let base_len = pool.len();
        for i in 0..base_len {
            let hi = pool[i].saturating_add(12);
            if (36..=96).contains(&hi) && !pool.contains(&hi) {
                pool.push(hi);
            }
        }
        pool.sort_unstable();
        pool.dedup();
        pool
    }

    fn category_for_channel(&self, channel: u8) -> InstrumentCategory {
        if let Some(&cat) = self.channel_categories.get(&channel) {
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

    fn active_channels_with_hints(&self, arr: Option<&MeasureBranch>) -> Vec<(u8, f32)> {
        let mut out = Vec::new();
        let residual_tail = (0.28 + self.last_residual[7]).max(0.0);
        for ch in 0u8..16 {
            let mut gain = self.user_blend.gain_for_channel(ch);
            if let Some(a) = arr {
                let hint = match ch {
                    1 => a.orchestra_hints.strings_gain,
                    2 => a.orchestra_hints.erhu_gain,
                    3 => a.orchestra_hints.guzheng_gain,
                    4 => a.orchestra_hints.clarinet_gain,
                    _ => 0.0,
                };
                if hint > 0.0 {
                    gain += hint * residual_tail;
                }
            }
            if gain >= 0.05 {
                out.push((ch, gain.clamp(0.05, 1.5)));
            }
        }
        out
    }

    fn record_trajectory_snapshot(&mut self, kin: &KinematicsSnapshot, now_ms: f64) {
        self.last_trajectory_record_ms = now_ms;
        let cur_m = self.measures.get(self.measure_index);
        let beat_in_measure = cur_m
            .and_then(|m| {
                m.branches
                    .get(&self.active_branch)
                    .and_then(|b| b.right_events.get(self.right_index))
                    .map(|r| r.beat)
            })
            .unwrap_or(0.0);
        let left_row_color = if self.config.row_chord_color_shift {
            kin.left_row_color
        } else {
            0
        };
        let right_octave_shift = if self.config.right_hand_octave_drift {
            kin.right_octave_shift
        } else {
            0
        };
        self.recorder.record_trajectory_point(
            RelativeControlPoint {
                timestamp_ms: 0.0,
                measure_index: self.current_measure_u32(),
                beat_in_measure,
                density: (kin.inter_onset_rate_hz / 12.0)
                    .max(kin.baton_density)
                    .clamp(0.0, 1.0),
                dynamics: kin.cluster_velocity_proxy.clamp(0.0, 1.0),
                sustain: self.last_sustain.clamp(0.0, 1.0),
                left_row_color,
                right_octave_shift,
                finger_count: kin.finger_count,
            },
            now_ms,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_timed_note(
        &mut self,
        hand: HandRole,
        channel: u8,
        midi: u8,
        velocity: u8,
        duration_ms: f64,
        measure_index: u32,
        branch: BranchKind,
        roll_gen: u64,
        now_ms: f64,
        out: &mut ConductorOutput,
    ) {
        self.emit_note_on(hand, channel, midi, velocity, measure_index, branch, now_ms, out);
        self.pending_events.push(PendingEvent {
            due_ms: now_ms + duration_ms,
            roll_gen,
            kind: PendingKind::NoteOff {
                hand,
                channel,
                midi,
                measure_index,
                branch,
                audio_delay_ms: 0.0,
            },
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_note_on(
        &mut self,
        hand: HandRole,
        channel: u8,
        midi: u8,
        velocity: u8,
        measure_index: u32,
        branch: BranchKind,
        now_ms: f64,
        out: &mut ConductorOutput,
    ) {
        self.active_notes.insert(ActiveNoteKey { channel, midi });
        out.audio_commands.push(SynthCommand::NoteOn {
            channel,
            midi,
            velocity,
        });
        let ev = ActionEvent {
            timestamp_ms: now_ms,
            hand,
            channel,
            midi,
            velocity,
            is_note_on: true,
            measure_index,
            branch,
        };
        if self.recorder.is_recording() {
            self.recorder.record_action(ev.clone(), now_ms);
        }
        out.action_events.push(ev);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_note_off(
        &mut self,
        hand: HandRole,
        channel: u8,
        midi: u8,
        measure_index: u32,
        branch: BranchKind,
        now_ms: f64,
        out: &mut ConductorOutput,
    ) {
        self.active_notes.remove(&ActiveNoteKey { channel, midi });
        out.audio_commands.push(SynthCommand::NoteOff { channel, midi });
        let ev = ActionEvent {
            timestamp_ms: now_ms,
            hand,
            channel,
            midi,
            velocity: 0,
            is_note_on: false,
            measure_index,
            branch,
        };
        if self.recorder.is_recording() {
            self.recorder.record_action(ev.clone(), now_ms);
        }
        out.action_events.push(ev);
    }

    fn emit_sustain(&mut self, channel: u8, value: f32, now_ms: f64, out: &mut ConductorOutput) {
        let v = value.clamp(0.0, 1.0);
        self.last_sustain = v;
        self.emit_cc(channel, 64, v, now_ms, out);
    }

    fn emit_cc(&mut self, channel: u8, cc: u8, value: f32, now_ms: f64, out: &mut ConductorOutput) {
        let v = value.clamp(0.0, 1.0);
        out.audio_commands.push(SynthCommand::ControlChange {
            channel,
            cc,
            value: v,
        });
        if self.recorder.is_recording() {
            self.recorder.record_control(
                ControlFrame {
                    timestamp_ms: now_ms,
                    channel,
                    cc,
                    value: v,
                },
                now_ms,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn release_channel_matching<F>(
        &mut self,
        channel: u8,
        pred: F,
        hand: HandRole,
        measure_idx: u32,
        branch: BranchKind,
        now_ms: f64,
        out: &mut ConductorOutput,
    ) where
        F: Fn(u8) -> bool,
    {
        let to_release: Vec<u8> = self
            .active_notes
            .iter()
            .filter(|k| k.channel == channel && pred(k.midi))
            .map(|k| k.midi)
            .collect();
        for midi in to_release {
            self.emit_note_off(hand, channel, midi, measure_idx, branch, now_ms, out);
        }
    }

    fn is_analog_active(&self, now_ms: f64) -> bool {
        !self.active_pad_notes.is_empty()
            || !self.active_analog_pad_notes.is_empty()
            || (self.analog_hold_active && (now_ms - self.analog_last_active_ms) < 350.0)
    }

    fn release_all_notes(&mut self, drop_pedal: bool, now_ms: f64, out: &mut ConductorOutput) {
        self.roll_generation = self.roll_generation.wrapping_add(1);
        self.flow_generation = self.flow_generation.wrapping_add(1);
        self.pending_events.clear();
        self.pending_flow_events.clear();
        self.delayed_audio_queue.clear();
        self.active_pad_notes.clear();
        self.active_analog_pad_notes.clear();
        self.active_analog_hex = None;
        self.analog_hold_active = false;
        self.last_analog_pressure = 0.0;
        self.last_analog_bend = 0.0;
        self.last_marw_sample = None;
        let keys: Vec<ActiveNoteKey> = self.active_notes.iter().copied().collect();
        let m_idx = self.current_measure_u32();
        let br = self.active_branch;
        for k in keys {
            let hand = if k.midi < 64 {
                HandRole::Left
            } else {
                HandRole::Right
            };
            self.emit_note_off(hand, k.channel, k.midi, m_idx, br, now_ms, out);
        }
        if drop_pedal {
            self.emit_sustain(0, 0.0, now_ms, out);
            for ch in 1u8..16 {
                if self.is_sustain_channel(ch)
                    && (self.user_blend.gain_for_channel(ch) > 0.02
                        || self.piece_default_channels.contains_key(&ch))
                {
                    self.emit_cc(ch, 64, 0.0, now_ms, out);
                }
            }
        }
    }

    fn current_measure_u32(&self) -> u32 {
        self.measures
            .get(self.measure_index)
            .map(|m| m.measure_index)
            .unwrap_or(0)
    }

    fn phrase_position(&self, measure_idx: u32, beat_in_measure: f32, bpb: f32) -> f32 {
        let phrase_bars = 4.0f32;
        let bar_in_phrase = (measure_idx % 4) as f32;
        let pos = (bar_in_phrase * bpb + beat_in_measure.max(0.0)) / (phrase_bars * bpb.max(1.0));
        pos.clamp(0.0, 1.0)
    }

    fn compile_measures(
        raw: &[MeasureScore],
        home_tonic_pc: u8,
        default_minor: bool,
        index_offset: u32,
    ) -> Vec<CompiledMeasure> {
        raw.iter()
            .enumerate()
            .map(|(i, m)| {
                let first_chord = m.chords.first();
                let root_rel_pc = first_chord.map(|c| c.chord.root_rel_pc).unwrap_or(0);
                let tension = first_chord.map(|c| c.chord.tension).unwrap_or(0.25);
                let dynamics = first_chord
                    .map(|c| c.dynamics.clamp(0.1, 1.0))
                    .unwrap_or(0.55);
                let pedal_depth = first_chord
                    .map(|c| c.pedal_depth.clamp(0.0, 1.0))
                    .unwrap_or(0.72);
                let articulation = m
                    .melody
                    .first()
                    .map(|n| n.articulation.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "legato".to_string());
                let chord_spec = first_chord
                    .map(|c| c.chord.clone())
                    .unwrap_or_else(|| ChordSpec {
                        root_rel_pc: 0,
                        quality: if default_minor { "min" } else { "maj" }.to_string(),
                        bass_rel_pc: None,
                        roman: if default_minor { "i" } else { "I" }.to_string(),
                        is_borrowed: false,
                        tension: 0.25,
                        tension_phase: "home".to_string(),
                    });
                let chords: Vec<(f32, ChordSpec)> =
                    m.chords.iter().map(|c| (c.beat, c.chord.clone())).collect();
                let branches = generate_deterministic_branches(m, home_tonic_pc, default_minor);
                let chord_symbol = branches
                    .get(&BranchKind::Standard)
                    .map(|b| b.chord_symbol.clone())
                    .unwrap_or_default();
                let measure_index = if index_offset > 0 {
                    index_offset + i as u32
                } else {
                    m.measure_index
                };
                CompiledMeasure {
                    measure_index,
                    section_name: m.section_name.clone(),
                    causal_note: m.causal_note.clone(),
                    beats_per_measure: m.beats_per_measure.max(1.0),
                    rubato_factor: if m.rubato_factor > 0.0 {
                        m.rubato_factor.clamp(0.4, 2.0)
                    } else {
                        1.0
                    },
                    dynamics,
                    pedal_depth,
                    articulation,
                    root_rel_pc,
                    is_minor: default_minor,
                    tension,
                    chord_symbol,
                    chord_spec,
                    chords,
                    branches,
                }
            })
            .collect()
    }
}

fn default_channel_categories() -> BTreeMap<u8, InstrumentCategory> {
    let mut map = BTreeMap::new();
    map.insert(0, InstrumentCategory::Keyboard);
    map.insert(1, InstrumentCategory::BowedString);
    map.insert(2, InstrumentCategory::BowedString);
    map.insert(3, InstrumentCategory::PluckedString);
    map.insert(4, InstrumentCategory::Woodwind);
    map.insert(5, InstrumentCategory::PluckedString);
    map.insert(6, InstrumentCategory::PluckedString);
    map.insert(7, InstrumentCategory::Bass);
    map.insert(8, InstrumentCategory::Woodwind);
    map.insert(9, InstrumentCategory::Brass);
    map.insert(10, InstrumentCategory::PluckedString);
    map.insert(11, InstrumentCategory::PluckedString);
    map.insert(12, InstrumentCategory::PluckedString);
    map
}

fn roman_for_degree(rel_pc: u8, quality: &str, is_minor_key: bool) -> String {
    let is_min_chord = quality.starts_with("min")
        || quality == "m"
        || quality.starts_with("m7")
        || quality.starts_with("m6")
        || quality.starts_with("m9")
        || quality.starts_with("dim");
    let base = match (rel_pc % 12, is_minor_key, is_min_chord) {
        (0, _, true) => "i",
        (0, _, false) => "I",
        (1, _, true) => "bii",
        (1, _, false) => "bII",
        (2, _, true) => "ii",
        (2, _, false) => "II",
        (3, true, true) => "iii",
        (3, true, false) => "III",
        (3, false, true) => "biii",
        (3, false, false) => "bIII",
        (4, _, true) => "iii",
        (4, _, false) => "III",
        (5, _, true) => "iv",
        (5, _, false) => "IV",
        (6, _, true) => "#iv",
        (6, _, false) => "#IV",
        (7, _, true) => "v",
        (7, _, false) => "V",
        (8, true, true) => "vi",
        (8, true, false) => "VI",
        (8, false, true) => "bvi",
        (8, false, false) => "bVI",
        (9, _, true) => "vi",
        (9, _, false) => "VI",
        (10, true, true) => "vii",
        (10, true, false) => "VII",
        (10, false, true) => "bvii",
        (10, false, false) => "bVII",
        (11, _, true) => "vii",
        (11, _, false) => "VII",
        _ => "I",
    };
    match quality {
        "maj" | "min" | "m" | "" => base.to_string(),
        "dom7" | "7" => format!("{base}7"),
        "maj7" => format!("{base}maj7"),
        "min7" | "m7" => format!("{base}7"),
        other => format!("{base}{other}"),
    }
}

fn compute_piece_checksum(piece: &ConcertPiece) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    };
    mix(piece.id.as_bytes());
    mix(&[
        piece.home_tonic_pc,
        u8::from(piece.is_minor_mode),
        piece.measures.len() as u8,
    ]);
    for m in &piece.measures {
        mix(&m.measure_index.to_le_bytes());
        for c in &m.chords {
            mix(&[c.chord.root_rel_pc]);
            mix(c.chord.quality.as_bytes());
        }
        for n in &m.melody {
            mix(&n.rel_semitone.to_le_bytes());
            mix(&[n.velocity, n.channel]);
        }
    }
    format!("{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use unstrung_protocol::{ChordEvent, ChordSpec, Difficulty, KeyAction, KeyKind, MelodyNote, PieceSource};
    use std::collections::BTreeMap;

    fn sample_piece() -> ConcertPiece {
        ConcertPiece {
            schema_version: 4,
            id: "test_piece".to_string(),
            title: "Test Piece".to_string(),
            title_en: "Test Piece".to_string(),
            subtitle: String::new(),
            composer: "Test".to_string(),
            composer_en: "Test".to_string(),
            home_tonic_pc: 0,
            is_minor_mode: false,
            base_bpm: 80.0,
            beats_per_measure: 4.0,
            default_arp_style: "lyrical_roll".to_string(),
            difficulty: Difficulty::Beginner,
            tags: Vec::new(),
            duration_sec: 6.0,
            favorite: false,
            source: PieceSource::Seed,
            description: String::new(),
            default_channel_gains: BTreeMap::new(),
            measures: vec![
                MeasureScore {
                    measure_index: 0,
                    section_name: "A".to_string(),
                    beats_per_measure: 4.0,
                    rubato_factor: 1.0,
                    causal_note: "Tonic arrival".to_string(),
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
                        channel: 0,
                    }],
                    melody: (0..4)
                        .map(|b| MelodyNote {
                            beat: b as f32,
                            duration: 1.0,
                            rel_semitone: [0, 4, 7, 12][b],
                            velocity: 75,
                            articulation: "legato".to_string(),
                            midi_override: None,
                            channel: 0,
                        })
                        .collect(),
                },
                MeasureScore {
                    measure_index: 1,
                    section_name: "B".to_string(),
                    beats_per_measure: 4.0,
                    rubato_factor: 1.0,
                    causal_note: "Dominant tension".to_string(),
                    chords: vec![ChordEvent {
                        beat: 0.0,
                        duration: 4.0,
                        chord: ChordSpec {
                            root_rel_pc: 7,
                            quality: "dom7".to_string(),
                            bass_rel_pc: None,
                            roman: "V7".to_string(),
                            is_borrowed: false,
                            tension: 0.7,
                            tension_phase: "critical".to_string(),
                        },
                        arp_style: "lyrical_roll".to_string(),
                        dynamics: 0.65,
                        pedal_depth: 0.75,
                        pedal_refresh: true,
                        arp_density: None,
                        channel: 0,
                    }],
                    melody: (0..4)
                        .map(|b| MelodyNote {
                            beat: b as f32,
                            duration: 1.0,
                            rel_semitone: [7, 5, 4, 2][b],
                            velocity: 75,
                            articulation: "legato".to_string(),
                            midi_override: None,
                            channel: 0,
                        })
                        .collect(),
                },
            ],
        }
    }

    fn key_down(code: &str, ts: f64) -> RawKeyEvent {
        RawKeyEvent {
            action: KeyAction::Down,
            code: code.to_string(),
            timestamp_ms: ts,
            key_kind: KeyKind::Char,
            dwell_ms: 0.0,
        }
    }

    fn key_up(code: &str, ts: f64, dwell: f32) -> RawKeyEvent {
        RawKeyEvent {
            action: KeyAction::Up,
            code: code.to_string(),
            timestamp_ms: ts,
            key_kind: KeyKind::Char,
            dwell_ms: dwell,
        }
    }

    #[test]
    fn zero_input_hard_gate_never_auto_advances_and_closes_dampers() {
        let mut engine = ConductorEngine::new();
        let load_out = engine.load_piece(sample_piece());
        assert!(load_out.audio_commands.contains(&SynthCommand::AllNotesOff));
        assert_eq!(
            load_out.telemetry.as_ref().map(|t| t.piece_id.as_str()),
            Some("test_piece")
        );

        for i in 0..200 {
            let out = engine.tick(i as f64 * 10.0);
            assert!(out.action_events.is_empty());
            assert_eq!(engine.measure_index(), 0);
        }

        let out_down = engine.handle_key_event(&key_down("KeyA", 2010.0), 2010.0);
        assert!(!out_down.action_events.is_empty());
        assert!(engine.active_note_count() >= 1);

        let out_up = engine.handle_key_event(&key_up("KeyA", 2100.0, 90.0), 2100.0);
        assert_eq!(engine.active_note_count(), 0);
        assert!(out_up
            .audio_commands
            .iter()
            .any(|c| matches!(c, SynthCommand::ControlChange { cc: 64, value, .. } if *value == 0.0)));
    }

    #[test]
    fn elastic_step_prevents_machine_gun_bursts_and_phrase_arc_varies_velocity() {
        let mut engine = ConductorEngine::new();
        let _ = engine.load_piece(sample_piece());
        let mut cfg = ConductorConfig {
            advancement: StepAdvancementMode::ElasticStep,
            ..Default::default()
        };
        cfg.phrase_shaping.min_step_guard_ms = 85.0;
        cfg.phrase_shaping.phrase_arc_depth = 0.85;
        let _ = engine.set_config(cfg, 0.0);

        let mut note_on_velocities = Vec::new();
        for i in 0..8 {
            let t = i as f64 * 25.0;
            let out = engine.handle_key_event(&key_down("KeyJ", t), t);
            for ev in out.action_events {
                if ev.is_note_on {
                    note_on_velocities.push(ev.velocity);
                }
            }
            let _ = engine.handle_key_event(&key_up("KeyJ", t + 10.0, 10.0), t + 10.0);
        }
        assert!(
            note_on_velocities.len() <= 2,
            "expected elastic gate to suppress rapid burst, got {} note-ons",
            note_on_velocities.len()
        );

        let mut phrase_vels = Vec::new();
        for step in 0..8 {
            let t = 500.0 + step as f64 * 260.0;
            let out = engine.handle_key_event(&key_down("KeyJ", t), t);
            for ev in out.action_events {
                if ev.is_note_on && ev.channel == 0 {
                    phrase_vels.push(ev.velocity);
                }
            }
            let _ = engine.handle_key_event(&key_up("KeyJ", t + 80.0, 80.0), t + 80.0);
        }
        let vmin = *phrase_vels.iter().min().unwrap();
        let vmax = *phrase_vels.iter().max().unwrap();
        assert!(
            vmax - vmin >= 10,
            "expected phrase arc velocity variance >= 10, got {phrase_vels:?}"
        );
    }

    #[test]
    fn rapid_single_finger_taps_emit_accompaniment_while_two_fingers_advance_melody() {
        let mut engine = ConductorEngine::new();
        let _ = engine.load_piece(sample_piece());
        assert_eq!(engine.right_index(), 0);

        // 1. First right-hand tap advances melody index 0 -> 1 (note duration = 1 beat @ 80 BPM = 750ms).
        let first = engine.handle_key_event(&key_down("KeyJ", 100.0), 100.0);
        assert!(first.action_events.iter().any(|e| e.is_note_on && e.midi == 72));
        assert_eq!(engine.right_index(), 1);
        assert_eq!(engine.rapid_accompaniment_count(), 0);
        let _ = engine.handle_key_event(&key_up("KeyJ", 130.0, 30.0), 130.0);

        // 2. Rapid single-finger tap at t=170ms (dt=70ms < 200ms and < 0.85*750ms):
        // must emit chord accompaniment WITHOUT fast-forwarding right_index!
        let rapid1 = engine.handle_key_event(&key_down("KeyK", 170.0), 170.0);
        assert!(
            rapid1.action_events.iter().any(|e| e.is_note_on),
            "rapid tap must NOT drop to silence"
        );
        assert_eq!(engine.right_index(), 1);
        assert_eq!(engine.rapid_accompaniment_count(), 1);
        let _ = engine.handle_key_event(&key_up("KeyK", 190.0, 20.0), 190.0);

        // 3. Another rapid single-finger tap at t=230ms (elapsed=130ms < 200ms):
        let rapid2 = engine.handle_key_event(&key_down("KeyJ", 230.0), 230.0);
        assert!(rapid2.action_events.iter().any(|e| e.is_note_on));
        assert_eq!(engine.right_index(), 1);
        assert_eq!(engine.rapid_accompaniment_count(), 2);

        // 4. Simultaneous 2-finger strike (KeyL spread 38.1mm within 12ms of KeyJ at t=242ms):
        // must immediately advance melody index 1 -> 2 (note MIDI 76)!
        let two_finger = engine.handle_key_event(&key_down("KeyL", 242.0), 242.0);
        assert!(
            two_finger.action_events.iter().any(|e| e.is_note_on && e.midi == 76),
            "two-finger simultaneous strike must advance immediately to next melody note (MIDI 76)"
        );
        assert_eq!(engine.right_index(), 2);
    }

    #[test]
    fn left_row_color_and_right_octave_drift_alter_emitted_pitches() {
        let mut engine = ConductorEngine::new();
        let _ = engine.load_piece(sample_piece());

        // Forward row (KeyQ, row 1 -> +1 open suspended voicing without 3rd E=64)
        let fwd = engine.handle_key_event(&key_down("KeyQ", 100.0), 100.0);
        let mut fwd_midis: Vec<u8> = fwd
            .action_events
            .iter()
            .filter(|e| e.is_note_on)
            .map(|e| e.midi)
            .collect();
        for ev in engine.tick(160.0).action_events {
            if ev.is_note_on {
                fwd_midis.push(ev.midi);
            }
        }
        assert!(
            fwd_midis.iter().all(|&m| m % 12 != 4),
            "forward row (+1) must strip the major 3rd E: {fwd_midis:?}"
        );
        let _ = engine.handle_key_event(&key_up("KeyQ", 200.0, 100.0), 200.0);

        // Back row (KeyZ, row 3 -> -1 rich 7th/9th voicing with Bb=58 & D=62)
        let back = engine.handle_key_event(&key_down("KeyZ", 300.0), 300.0);
        let mut back_midis: Vec<u8> = back
            .action_events
            .iter()
            .filter(|e| e.is_note_on)
            .map(|e| e.midi)
            .collect();
        for t in (310..=420).step_by(10) {
            for ev in engine.tick(t as f64).action_events {
                if ev.is_note_on {
                    back_midis.push(ev.midi);
                }
            }
        }
        assert!(
            back_midis.iter().any(|&m| m % 12 == 10),
            "back row (-1) must add minor 7th extension: {back_midis:?}"
        );
        let _ = engine.handle_key_event(&key_up("KeyZ", 430.0, 130.0), 430.0);

        // Right-hand octave drift: anchor on KeyJ (normal register -> MIDI 72),
        // then drift right to Quote (x=233.4mm -> +12 -> MIDI 88 for melody note 76).
        let rh_home = engine.handle_key_event(&key_down("KeyJ", 500.0), 500.0);
        assert!(rh_home.action_events.iter().any(|e| e.is_note_on && e.midi == 72));
        let _ = engine.handle_key_event(&key_up("KeyJ", 550.0, 50.0), 550.0);

        let rh_drift = engine.handle_key_event(&key_down("Quote", 800.0), 800.0);
        let rh_midis: Vec<u8> = rh_drift
            .action_events
            .iter()
            .filter(|e| e.is_note_on)
            .map(|e| e.midi)
            .collect();
        assert!(
            rh_midis.contains(&88),
            "expected right-hand +1 octave drift (76 + 12 = 88), got {rh_midis:?}"
        );
    }

    #[test]
    fn dynamic_n_channel_routing_emits_on_channels_above_four() {
        let mut engine = ConductorEngine::new();
        let _ = engine.load_piece(sample_piece());

        let mut cats = BTreeMap::new();
        cats.insert(0, InstrumentCategory::Keyboard);
        cats.insert(5, InstrumentCategory::PluckedString); // e.g. Pipa
        cats.insert(7, InstrumentCategory::Bass); // e.g. Acoustic Bass
        engine.set_channel_categories(cats);

        let mut gains = BTreeMap::new();
        gains.insert(0, 1.0);
        gains.insert(5, 0.9);
        gains.insert(7, 0.95);
        let gain_out = engine.set_channel_gains(gains);
        assert!(gain_out
            .audio_commands
            .iter()
            .any(|c| matches!(c, SynthCommand::SetChannelGains(_))));
        assert_eq!(
            gain_out.telemetry.unwrap().active_instrument_channels,
            vec![0, 5, 7]
        );

        let left_out = engine.handle_key_event(&key_down("KeyA", 100.0), 100.0);
        assert!(
            left_out.action_events.iter().any(|e| e.is_note_on && e.channel == 5),
            "expected Pipa on channel 5"
        );
        assert!(
            left_out.action_events.iter().any(|e| e.is_note_on && e.channel == 7 && e.midi <= 47),
            "expected Bass on channel 7 in bass register"
        );
    }

    #[test]
    fn trigger_chord_pad_and_phase_wheel_emit_notes_and_telemetry() {
        let mut engine = ConductorEngine::new();
        let _ = engine.load_piece(sample_piece());

        let mut cats = BTreeMap::new();
        cats.insert(0, InstrumentCategory::Keyboard);
        cats.insert(5, InstrumentCategory::PluckedString);
        engine.set_channel_categories(cats);
        let mut gains = BTreeMap::new();
        gains.insert(0, 1.0);
        gains.insert(5, 0.85);
        let _ = engine.set_channel_gains(gains);

        let pad_on = engine.trigger_chord_pad(5, "maj7", 88, true, 100.0);
        assert!(pad_on.action_events.iter().any(|e| e.is_note_on && e.channel == 0));
        assert!(pad_on.action_events.iter().any(|e| e.is_note_on && e.channel == 5));
        let tel = pad_on.telemetry.expect("telemetry on pad");
        assert_eq!(tel.chord_root_rel_pc, 5);
        assert_eq!(tel.chord_quality, "maj7");
        assert!(tel.chord_symbol.starts_with("F"));

        let wheel_out = engine.handle_phase_wheel(0.25, 84, 150.0);
        assert!(wheel_out.action_events.iter().any(|e| e.is_note_on));
        assert!(wheel_out.telemetry.is_some());

        let pad_off = engine.trigger_chord_pad(5, "maj7", 0, false, 220.0);
        assert!(pad_off.action_events.iter().any(|e| !e.is_note_on));
    }

    #[test]
    fn four_layer_unstrung_act_export_import_has_biomechanical_keyframes() {
        let mut engine = ConductorEngine::new();
        let _ = engine.load_piece(sample_piece());
        engine.set_global_hid_active(true);

        let _ = engine.handle_record_action(RecordAction::Start, 1000.0).unwrap();
        let _ = engine.handle_key_event(&key_down("KeyA", 1020.0), 1020.0);
        let _ = engine.handle_key_event(&key_down("KeyJ", 1040.0), 1040.0);
        let _ = engine.tick(1070.0);
        let _ = engine.handle_key_event(&key_up("KeyJ", 1200.0, 160.0), 1200.0);
        let _ = engine.handle_key_event(&key_up("KeyA", 1210.0, 190.0), 1210.0);
        let _ = engine.handle_record_action(RecordAction::Stop, 1250.0).unwrap();

        let act = engine.export_unstrung_act();
        assert_eq!(act.piece_id, "test_piece");
        assert!(!act.score_checksum.is_empty());
        assert!(!act.relative_trajectory.is_empty());
        assert!(!act.sound_events.is_empty());
        assert!(!act.hand_keyframes.is_empty());
        for kf in &act.hand_keyframes {
            assert!(kf.left_wrist_x_mm > 150.0 && kf.left_wrist_x_mm < 1100.0);
            assert!(kf.right_wrist_x_mm > 150.0 && kf.right_wrist_x_mm < 1200.0);
            for f in &kf.fingers {
                assert!((1..=5).contains(&f.finger));
                assert!(f.key_depth_mm > 0.0);
            }
        }

        let mut engine2 = ConductorEngine::new();
        engine2.import_unstrung_act(act);
        let _ = engine2.handle_record_action(RecordAction::Replay, 5000.0).unwrap();
        let replay_step = engine2.tick(5250.0);
        assert!(!replay_step.action_events.is_empty());
    }

    #[test]
    fn typing_music_and_showcase_and_recording_export_work_cleanly() {
        let mut engine = ConductorEngine::new();
        let _ = engine.load_piece(sample_piece());
        let cfg = ConductorConfig {
            mode: ControlMode::TypingMusic,
            typing_sustain_hold_sec: 0.4,
            typing_fade_out_sec: 0.8,
            ..Default::default()
        };
        let _ = engine.set_config(cfg, 0.0);

        let _ = engine.handle_record_action(RecordAction::Start, 0.0).unwrap();

        let keys = [
            ("KeyH", KeyKind::Char, 100.0),
            ("Space", KeyKind::Space, 250.0),
            ("Period", KeyKind::PunctPeriod, 400.0),
        ];
        for (code, kind, t) in keys {
            let out = engine.handle_key_event(
                &RawKeyEvent {
                    action: KeyAction::Down,
                    code: code.to_string(),
                    timestamp_ms: t,
                    key_kind: kind,
                    dwell_ms: 0.0,
                },
                t,
            );
            assert!(!out.action_events.is_empty());
        }

        let mut reached_idle = false;
        for step in 1..=100 {
            let t = 400.0 + step as f64 * 20.0;
            let out = engine.tick(t);
            if let Some(tel) = out.telemetry
                && tel.typing.pause_phase == "idle"
            {
                reached_idle = true;
                assert_eq!(tel.sustain_pedal, 0.0);
                break;
            }
        }
        assert!(reached_idle, "typing envelope should fade cleanly to idle");

        let _ = engine.handle_record_action(RecordAction::Stop, 2500.0).unwrap();
        let midi = engine
            .recorder()
            .export_midi(2500.0)
            .expect("export recorded midi");
        assert!(midi.starts_with(b"MThd"));
    }

    #[test]
    fn breath_modulation_showcase_replay_direct_play_and_branch_updates() {
        let mut engine = ConductorEngine::new();
        let _ = engine.load_piece(sample_piece());

        let cfg = ConductorConfig {
            mic_breath_enabled: true,
            ..Default::default()
        };
        let _ = engine.set_config(cfg, 0.0);
        engine.update_breath(true, 0.72, 1.0, 0.4);
        let breath_out = engine.tick(10.0);
        assert!(breath_out.action_events.is_empty());
        assert!(breath_out
            .audio_commands
            .iter()
            .any(|c| matches!(c, SynthCommand::ControlChange { cc: 11, .. })));
        assert!(breath_out
            .audio_commands
            .iter()
            .any(|c| matches!(c, SynthCommand::PitchBend { channel: 2, .. })));
        engine.update_breath(false, 0.0, 0.0, 0.0);

        assert!(engine.handle_direct_note(16, 60, 80, true, 20.0).is_err());
        assert!(engine.handle_direct_note(0, 128, 80, true, 20.0).is_err());
        let direct_on = engine
            .handle_direct_note(0, 64, 90, true, 20.0)
            .expect("valid direct note");
        assert_eq!(direct_on.action_events.len(), 1);
        let direct_off = engine
            .handle_direct_note(0, 64, 0, false, 30.0)
            .expect("valid direct note off");
        assert!(!direct_off.action_events[0].is_note_on);

        let custom_branch = MeasureBranch {
            chord_symbol: "Cmaj9".to_string(),
            harmony_note: "Custom branch".to_string(),
            left_events: vec![BranchLeftEvent {
                beat: 0.0,
                notes: vec![48, 55, 59, 62],
                velocities: vec![70; 4],
                duration_beats: 4.0,
                arpeggio_spread_ms: 22.0,
                pedal_depth: 0.7,
                channel: 0,
            }],
            right_events: vec![BranchRightEvent {
                beat: 0.0,
                notes: vec![76],
                velocities: vec![88],
                duration_beats: 2.0,
                articulation: "bell".to_string(),
                ornament_notes: Vec::new(),
                channel: 0,
            }],
            orchestra_hints: Default::default(),
        };
        let mut bset = BTreeMap::new();
        bset.insert(BranchKind::Jazz, custom_branch);
        assert!(engine.update_branch_cache("test_piece", 0, bset));
        assert!(engine.append_composed_measures(
            "test_piece",
            sample_piece().measures,
            BranchKind::Virtuoso,
            InstrumentBlend {
                piano: 0.9,
                strings: 0.3,
                ..Default::default()
            },
            "climax"
        ));

        let sc_cfg = ConductorConfig {
            mode: ControlMode::ShowcaseReplay,
            ..Default::default()
        };
        let _ = engine.set_config(sc_cfg, 100.0);
        let _ = engine.transport(TransportAction::Play, None, 100.0);
        let mut emitted_notes = 0usize;
        for step in 1..=200 {
            let out = engine.tick(100.0 + step as f64 * 25.0);
            emitted_notes += out.action_events.iter().filter(|e| e.is_note_on).count();
        }
        assert!(emitted_notes >= 4, "showcase should play score autonomously");
        let pause_out = engine.transport(TransportAction::Pause, None, 6000.0);
        assert!(pause_out
            .audio_commands
            .iter()
            .any(|c| matches!(c, SynthCommand::ControlChange { cc: 64, value, .. } if *value == 0.0)));
    }

    #[test]
    fn phrase_flow_beats_per_trigger_schedules_multiple_notes_on_hold_and_cancels_on_release() {
        let mut engine = ConductorEngine::new();
        let _ = engine.load_piece(sample_piece());
        let mut cfg = ConductorConfig {
            advancement: StepAdvancementMode::PhraseFlow,
            zero_input_hard_gate: true,
            ..Default::default()
        };
        cfg.phrase_shaping.phrase_flow_beats_per_trigger = 2.0;
        let _ = engine.set_config(cfg, 0.0);

        // Press and hold KeyJ at t=100ms -> beat 0.0 (MIDI 72) plays immediately;
        // beat 1.0 (MIDI 76) is scheduled at t = 100 + 750 = 850ms inside 2.0-beat window.
        let down_out = engine.handle_key_event(&key_down("KeyJ", 100.0), 100.0);
        assert!(down_out.action_events.iter().any(|e| e.is_note_on && e.midi == 72));
        assert!(!down_out.action_events.iter().any(|e| e.is_note_on && e.midi == 76));
        assert_eq!(engine.right_index(), 1);

        let mut auto_triggered_midis = Vec::new();
        for step in 1..=160 {
            let t = 100.0 + step as f64 * 10.0;
            let out = engine.tick(t);
            for ev in out.action_events {
                if ev.is_note_on {
                    auto_triggered_midis.push(ev.midi);
                }
            }
        }
        assert!(
            auto_triggered_midis.contains(&76),
            "holding key with phrase_flow_beats_per_trigger=2.0 must emit beat 1.0 note 76: {auto_triggered_midis:?}"
        );
        assert!(
            !auto_triggered_midis.contains(&79),
            "beat 2.0 (MIDI 79) must stay outside < 2.0 window until next trigger: {auto_triggered_midis:?}"
        );
        assert_eq!(engine.right_index(), 2);

        let _ = engine.handle_key_event(&key_up("KeyJ", 1800.0, 1700.0), 1800.0);

        // Now trigger again at t=3000ms (beat 2.0 MIDI 79 fires, beat 3.0 MIDI 84 queued for 3750ms)
        // and release EARLY at t=3150ms -> pending flow event MUST cancel immediately!
        let down2 = engine.handle_key_event(&key_down("KeyJ", 3000.0), 3000.0);
        assert!(down2.action_events.iter().any(|e| e.is_note_on && e.midi == 79));
        let up2 = engine.handle_key_event(&key_up("KeyJ", 3150.0, 150.0), 3150.0);
        assert_eq!(engine.active_note_count(), 0);
        assert!(up2
            .audio_commands
            .iter()
            .any(|c| matches!(c, SynthCommand::ControlChange { cc: 64, value, .. } if *value == 0.0)));

        for step in 1..=100 {
            let t = 3150.0 + step as f64 * 10.0;
            let out = engine.tick(t);
            assert!(
                !out.action_events.iter().any(|e| e.is_note_on),
                "released key must never emit queued PhraseFlow notes"
            );
        }
        assert_eq!(engine.right_index(), 3);
    }

    #[test]
    fn left_hand_rapid_bursts_honor_elastic_gate_with_rapid_tap_to_accompaniment_enabled() {
        let mut engine = ConductorEngine::new();
        let _ = engine.load_piece(sample_piece());
        let mut cfg = ConductorConfig {
            advancement: StepAdvancementMode::PhraseFlow,
            rapid_tap_to_accompaniment: true,
            ..Default::default()
        };
        cfg.phrase_shaping.min_step_guard_ms = 85.0;
        let _ = engine.set_config(cfg, 0.0);

        let mut left_note_ons = 0usize;
        for (i, code) in ["KeyA", "KeyS", "KeyD", "KeyF"].iter().enumerate() {
            let t = 100.0 + i as f64 * 25.0;
            let out = engine.handle_key_event(&key_down(code, t), t);
            left_note_ons += out.action_events.iter().filter(|e| e.is_note_on).count();
            let _ = engine.handle_key_event(&key_up(code, t + 10.0, 10.0), t + 10.0);
        }
        assert_eq!(
            left_note_ons, 1,
            "rapid 25ms left-hand bursts must be suppressed by PhraseElasticGate"
        );
        assert_eq!(
            engine.measure_index(),
            0,
            "rapid left-hand bursts must not skip through measures"
        );
    }

    #[test]
    fn typing_music_routes_to_active_channels_honors_dwell_elastic_guard_and_semantic_variation() {
        use unstrung_protocol::TypingSubMode;

        let mut engine = ConductorEngine::new();
        let _ = engine.load_piece(sample_piece());

        let mut cats = BTreeMap::new();
        cats.insert(0, InstrumentCategory::Keyboard);
        cats.insert(1, InstrumentCategory::BowedString);
        cats.insert(2, InstrumentCategory::BowedString); // Erhu
        cats.insert(5, InstrumentCategory::PluckedString); // Pipa
        engine.set_channel_categories(cats);

        let mut gains = BTreeMap::new();
        gains.insert(0, 1.0);
        gains.insert(1, 0.75);
        gains.insert(2, 0.85);
        gains.insert(5, 0.90);
        let _ = engine.set_channel_gains(gains);

        let mut cfg = ConductorConfig {
            mode: ControlMode::TypingMusic,
            typing_sub_mode: TypingSubMode::SemanticVariation,
            ..Default::default()
        };
        cfg.phrase_shaping.min_step_guard_ms = 85.0;
        let _ = engine.set_config(cfg, 0.0);

        // 1. Multi-channel routing across ch 0, ch 1/2, ch 5 + SemanticVariation '?' -> DarkMinor
        let q_out = engine.handle_key_event(
            &RawKeyEvent {
                action: KeyAction::Down,
                code: "Slash".to_string(),
                timestamp_ms: 100.0,
                key_kind: KeyKind::PunctQuestion,
                dwell_ms: 0.0,
            },
            100.0,
        );
        assert!(q_out.action_events.iter().any(|e| e.is_note_on && e.channel == 0));
        assert!(
            q_out
                .action_events
                .iter()
                .any(|e| e.is_note_on && (e.channel == 1 || e.channel == 2)),
            "TypingMusic must route to BowedString channels: {:?}",
            q_out.action_events
        );
        assert!(
            q_out.action_events.iter().any(|e| e.is_note_on && e.channel == 5),
            "TypingMusic must route to PluckedString Pipa channel 5"
        );
        assert_eq!(engine.active_branch(), BranchKind::DarkMinor);

        // 2. SemanticVariation '!' -> Virtuoso, ',' -> Sparse, '.' -> cadence Standard
        let ex_out = engine.handle_key_event(
            &RawKeyEvent {
                action: KeyAction::Down,
                code: "Digit1".to_string(),
                timestamp_ms: 300.0,
                key_kind: KeyKind::PunctExclaim,
                dwell_ms: 0.0,
            },
            300.0,
        );
        assert_eq!(ex_out.action_events[0].branch, BranchKind::Virtuoso);

        let comma_out = engine.handle_key_event(
            &RawKeyEvent {
                action: KeyAction::Down,
                code: "Comma".to_string(),
                timestamp_ms: 500.0,
                key_kind: KeyKind::PunctComma,
                dwell_ms: 0.0,
            },
            500.0,
        );
        assert_eq!(comma_out.action_events[0].branch, BranchKind::Sparse);

        let period_out = engine.handle_key_event(
            &RawKeyEvent {
                action: KeyAction::Down,
                code: "Period".to_string(),
                timestamp_ms: 700.0,
                key_kind: KeyKind::PunctPeriod,
                dwell_ms: 0.0,
            },
            700.0,
        );
        assert_eq!(period_out.action_events[0].branch, BranchKind::Standard);

        // 3. Elastic guard suppresses 25ms burst (< min_step_guard_ms 85ms)
        let normal = engine.handle_key_event(
            &RawKeyEvent {
                action: KeyAction::Down,
                code: "KeyA".to_string(),
                timestamp_ms: 1000.0,
                key_kind: KeyKind::Char,
                dwell_ms: 0.0,
            },
            1000.0,
        );
        assert!(!normal.action_events.is_empty());
        let burst = engine.handle_key_event(
            &RawKeyEvent {
                action: KeyAction::Down,
                code: "KeyS".to_string(),
                timestamp_ms: 1025.0,
                key_kind: KeyKind::Char,
                dwell_ms: 0.0,
            },
            1025.0,
        );
        assert!(
            burst.action_events.is_empty(),
            "TypingMusic PhraseElasticGate must suppress rapid 25ms burst"
        );

        // 4. dwell_ms >= 130.0 applies +14 velocity boost and warmer pedal depth
        let mut e_plain = ConductorEngine::new();
        let _ = e_plain.load_piece(sample_piece());
        let _ = e_plain.set_config(
            ConductorConfig {
                mode: ControlMode::TypingMusic,
                ..Default::default()
            },
            0.0,
        );
        let plain_out = e_plain.handle_key_event(
            &RawKeyEvent {
                action: KeyAction::Down,
                code: "KeyH".to_string(),
                timestamp_ms: 100.0,
                key_kind: KeyKind::Char,
                dwell_ms: 40.0,
            },
            100.0,
        );

        let mut e_dwell = ConductorEngine::new();
        let _ = e_dwell.load_piece(sample_piece());
        let _ = e_dwell.set_config(
            ConductorConfig {
                mode: ControlMode::TypingMusic,
                ..Default::default()
            },
            0.0,
        );
        let dwell_out = e_dwell.handle_key_event(
            &RawKeyEvent {
                action: KeyAction::Down,
                code: "KeyH".to_string(),
                timestamp_ms: 100.0,
                key_kind: KeyKind::Char,
                dwell_ms: 145.0,
            },
            100.0,
        );

        let plain_vel = plain_out
            .action_events
            .iter()
            .filter(|e| e.is_note_on)
            .map(|e| e.velocity)
            .max()
            .unwrap();
        let dwell_vel = dwell_out
            .action_events
            .iter()
            .filter(|e| e.is_note_on)
            .map(|e| e.velocity)
            .max()
            .unwrap();
        assert!(
            dwell_vel >= plain_vel + 12,
            "expected dwell_ms >= 130.0 accent boost (+14 vel), got plain={plain_vel}, dwell={dwell_vel}"
        );
        let plain_tick = e_plain.tick(150.0);
        let dwell_tick = e_dwell.tick(150.0);
        let plain_sus = plain_out
            .audio_commands
            .iter()
            .chain(plain_tick.audio_commands.iter())
            .rev()
            .find_map(|c| match c {
                SynthCommand::ControlChange { cc: 64, value, .. } => Some(*value),
                _ => None,
            })
            .unwrap();
        let dwell_sus = dwell_out
            .audio_commands
            .iter()
            .chain(dwell_tick.audio_commands.iter())
            .rev()
            .find_map(|c| match c {
                SynthCommand::ControlChange { cc: 64, value, .. } => Some(*value),
                _ => None,
            })
            .unwrap();
        assert!(
            dwell_sus > plain_sus + 0.05,
            "expected warmer sustain pedal depth for dwell_ms >= 130, got plain={plain_sus}, dwell={dwell_sus}"
        );

        // 5. append_composed_measures seamlessly applies recommended branch in SemanticVariation
        assert!(engine.append_composed_measures(
            "test_piece",
            sample_piece().measures,
            BranchKind::Jazz,
            InstrumentBlend {
                piano: 0.85,
                strings: 0.4,
                ..Default::default()
            },
            "warm_jazz"
        ));
        let post_compose = engine.handle_key_event(
            &RawKeyEvent {
                action: KeyAction::Down,
                code: "KeyD".to_string(),
                timestamp_ms: 1500.0,
                key_kind: KeyKind::Char,
                dwell_ms: 0.0,
            },
            1500.0,
        );
        assert_eq!(post_compose.action_events[0].branch, BranchKind::Jazz);
    }

    #[test]
    fn broadcast_delay_emits_immediate_lookahead_and_delays_audio_commands() {
        let mut engine = ConductorEngine::new();
        let _ = engine.load_piece(sample_piece());
        let sc_cfg = ConductorConfig {
            mode: ControlMode::ShowcaseReplay,
            broadcast_delay_ms: 240.0,
            ..Default::default()
        };
        let _ = engine.set_config(sc_cfg, 100.0);
        let _ = engine.transport(TransportAction::Play, None, 100.0);

        // First tick at t=110ms -> visual lookahead ActionEvent + HandKeyframe emit IMMEDIATELY,
        // while audio_commands remain silent until t >= 350ms (110 + 240ms)!
        let out_immediate = engine.tick(110.0);
        assert!(
            out_immediate.action_events.iter().any(|e| e.is_note_on),
            "expected immediate lookahead ActionEvent"
        );
        assert!(
            !out_immediate.hand_keyframes.is_empty(),
            "expected immediate HandKeyframe lookahead"
        );
        assert!(
            !out_immediate
                .audio_commands
                .iter()
                .any(|c| matches!(c, SynthCommand::NoteOn { .. })),
            "audio NoteOn must be delayed by +240ms"
        );

        let out_mid = engine.tick(260.0);
        assert!(
            !out_mid
                .audio_commands
                .iter()
                .any(|c| matches!(c, SynthCommand::NoteOn { .. })),
            "audio NoteOn must still be held before 240ms elapses"
        );

        let out_due = engine.tick(360.0);
        assert!(
            out_due
                .audio_commands
                .iter()
                .any(|c| matches!(c, SynthCommand::NoteOn { .. })),
            "delayed audio NoteOn must drain cleanly once broadcast_delay_ms elapses"
        );
    }

    #[test]
    fn last_marw_sample_matches_build_marw_input_identically_and_uses_score_residual() {
        let mut engine = ConductorEngine::new();
        let _ = engine.load_piece(sample_piece());
        assert!(engine.last_marw_sample().is_none());

        let _ = engine.handle_key_event(&key_down("KeyJ", 1000.0), 1000.0);
        let _ = engine.tick(1020.0);

        let (sample_u, sample_res) = engine
            .last_marw_sample()
            .expect("last_marw_sample must be populated when gate is open");
        let kin = engine.kinematics.snapshot(1020.0);
        let direct_u = engine.build_marw_input(&kin);

        assert_eq!(
            sample_u, direct_u,
            "last_marw_sample 48-dim vector must match build_marw_input() bit-for-bit"
        );
        assert_eq!(sample_u[15], 1.0);
        assert!(sample_res.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
        assert!(
            sample_res.iter().any(|&v| v.abs() > 0.05),
            "reference residual must be non-zero score-derived delta, got {sample_res:?}"
        );
    }

    fn erhu_harp_piece(with_strings: bool) -> ConcertPiece {
        let mut default_channel_gains = BTreeMap::new();
        default_channel_gains.insert(2, 0.95);
        default_channel_gains.insert(10, 0.65);
        if with_strings {
            default_channel_gains.insert(1, 0.42);
        }
        ConcertPiece {
            schema_version: 4,
            id: "erhu_harp_test".to_string(),
            title: "Erhu Harp Test".to_string(),
            title_en: "Erhu Harp Test".to_string(),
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
            duration_sec: 6.7,
            favorite: false,
            source: PieceSource::Seed,
            description: String::new(),
            default_channel_gains,
            measures: vec![MeasureScore {
                measure_index: 0,
                section_name: "A".to_string(),
                beats_per_measure: 4.0,
                rubato_factor: 1.0,
                causal_note: "Erhu over Harp".to_string(),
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
    }

    #[test]
    fn multi_channel_piece_routes_showcase_free_conductor_typing_and_fallback_cleanly() {
        // 1. Showcase Play without Strings: Ch 2 (Erhu) + Ch 10 (Harp), zero Ch 0 or Ch 1
        let mut engine = ConductorEngine::new();
        let load_out = engine.load_piece(erhu_harp_piece(false));
        let gains_cmd = load_out
            .audio_commands
            .iter()
            .find_map(|c| match c {
                SynthCommand::SetChannelGains(g) => Some(g),
                _ => None,
            })
            .expect("load_piece must emit SetChannelGains");
        assert!((gains_cmd.get(&2).copied().unwrap_or(0.0) - 0.95).abs() < 1e-4);
        assert!((gains_cmd.get(&10).copied().unwrap_or(0.0) - 0.65).abs() < 1e-4);
        assert_eq!(gains_cmd.get(&0).copied().unwrap_or(-1.0), 0.0);
        assert_eq!(gains_cmd.get(&1).copied().unwrap_or(-1.0), 0.0);
        assert_eq!(engine.user_blend().gain_for_channel(0), 0.0);

        let _ = engine.set_config(
            ConductorConfig {
                mode: ControlMode::ShowcaseReplay,
                broadcast_delay_ms: 0.0,
                ..Default::default()
            },
            0.0,
        );
        let _ = engine.transport(TransportAction::Play, None, 0.0);
        let mut showcase_chs = BTreeSet::new();
        for step in 1..=80 {
            let out = engine.tick(step as f64 * 25.0);
            for cmd in out.audio_commands {
                if let SynthCommand::NoteOn { channel, .. } = cmd {
                    showcase_chs.insert(channel);
                }
            }
        }
        assert!(showcase_chs.contains(&2), "Showcase must emit NoteOn on Ch 2 Erhu: {showcase_chs:?}");
        assert!(showcase_chs.contains(&10), "Showcase must emit NoteOn on Ch 10 Harp: {showcase_chs:?}");
        assert!(!showcase_chs.contains(&0), "Showcase must NOT emit NoteOn on Ch 0: {showcase_chs:?}");
        assert!(!showcase_chs.contains(&1), "Showcase must NOT emit Strings Ch 1 when gain <= 0.05: {showcase_chs:?}");

        // 2. Showcase Play WITH Strings (gain 0.42 > 0.05): adds Strings Ch 1 pad cleanly
        let _ = engine.load_piece(erhu_harp_piece(true));
        let _ = engine.transport(TransportAction::Play, None, 3000.0);
        let mut with_str_chs = BTreeSet::new();
        for step in 1..=40 {
            let out = engine.tick(3000.0 + step as f64 * 25.0);
            for cmd in out.audio_commands {
                if let SynthCommand::NoteOn { channel, .. } = cmd {
                    with_str_chs.insert(channel);
                }
            }
        }
        assert!(with_str_chs.contains(&1), "expected Strings Ch 1 pad when gain > 0.05: {with_str_chs:?}");
        assert!(with_str_chs.contains(&2));
        assert!(with_str_chs.contains(&10));
        assert!(!with_str_chs.contains(&0));

        // 3. FreeConductor respects le.channel (Ch 10) and re.channel (Ch 2) directly
        let mut free = ConductorEngine::new();
        let _ = free.load_piece(erhu_harp_piece(false));
        let lh = free.handle_key_event(&key_down("KeyA", 100.0), 100.0);
        assert!(lh.audio_commands.iter().any(|c| matches!(c, SynthCommand::NoteOn { channel: 10, .. })));
        assert!(!lh.audio_commands.iter().any(|c| matches!(c, SynthCommand::NoteOn { channel: 0, .. })));
        let _ = free.handle_key_event(&key_up("KeyA", 140.0, 40.0), 140.0);

        let rh = free.handle_key_event(&key_down("KeyJ", 200.0), 200.0);
        assert!(rh.audio_commands.iter().any(|c| matches!(c, SynthCommand::NoteOn { channel: 2, .. })));
        assert!(!rh.audio_commands.iter().any(|c| matches!(c, SynthCommand::NoteOn { channel: 0, .. })));

        // 4. TypingMusic respects le.channel (Ch 10) and re.channel (Ch 2) directly
        let mut typing_eng = ConductorEngine::new();
        let _ = typing_eng.load_piece(erhu_harp_piece(false));
        let _ = typing_eng.set_config(
            ConductorConfig {
                mode: ControlMode::TypingMusic,
                ..Default::default()
            },
            0.0,
        );
        let typed = typing_eng.handle_key_event(&key_down("KeyH", 100.0), 100.0);
        assert!(typed.audio_commands.iter().any(|c| matches!(c, SynthCommand::NoteOn { channel: 10, .. })));
        assert!(typed.audio_commands.iter().any(|c| matches!(c, SynthCommand::NoteOn { channel: 2, .. })));
        assert!(!typed.audio_commands.iter().any(|c| matches!(c, SynthCommand::NoteOn { channel: 0, .. })));

        // 5. Fallback to Ch 0 when channel 10 is NOT configured, and scan/restore on empty default_channel_gains
        let mut partial = ConductorEngine::new();
        partial.set_channel_categories(BTreeMap::from([
            (0, InstrumentCategory::Keyboard),
            (2, InstrumentCategory::BowedString),
        ]));
        let _ = partial.load_piece(erhu_harp_piece(false));
        let _ = partial.set_config(
            ConductorConfig {
                mode: ControlMode::ShowcaseReplay,
                broadcast_delay_ms: 0.0,
                ..Default::default()
            },
            0.0,
        );
        let _ = partial.transport(TransportAction::Play, None, 0.0);
        let mut partial_chs = BTreeSet::new();
        for step in 1..=20 {
            let out = partial.tick(step as f64 * 25.0);
            for cmd in out.audio_commands {
                if let SynthCommand::NoteOn { channel, .. } = cmd {
                    partial_chs.insert(channel);
                }
            }
        }
        assert!(partial_chs.contains(&2));
        assert!(partial_chs.contains(&0), "unconfigured Ch 10 must fall back to Ch 0: {partial_chs:?}");
        assert!(!partial_chs.contains(&10));

        // 6. Empty default_channel_gains scans measures, and pure-piano piece restores Ch 0 = 1.0
        let mut scan_piece = erhu_harp_piece(false);
        scan_piece.default_channel_gains.clear();
        let scan_load = engine.load_piece(scan_piece);
        let scan_gains = scan_load
            .audio_commands
            .iter()
            .find_map(|c| match c {
                SynthCommand::SetChannelGains(g) => Some(g),
                _ => None,
            })
            .unwrap();
        assert!((scan_gains.get(&2).copied().unwrap_or(0.0) - 0.90).abs() < 1e-4);
        assert!((scan_gains.get(&10).copied().unwrap_or(0.0) - 0.70).abs() < 1e-4);

        let piano_load = engine.load_piece(sample_piece());
        let piano_gains = piano_load
            .audio_commands
            .iter()
            .find_map(|c| match c {
                SynthCommand::SetChannelGains(g) => Some(g),
                _ => None,
            })
            .unwrap();
        assert!((piano_gains.get(&0).copied().unwrap_or(0.0) - 1.0).abs() < 1e-4);
        assert_eq!(piano_gains.get(&2).copied().unwrap_or(-1.0), 0.0);
        assert_eq!(piano_gains.get(&10).copied().unwrap_or(-1.0), 0.0);
    }

    #[test]
    fn simultaneous_multi_channel_melody_voices_fire_together_in_free_and_typing_modes() {
        let mut jazz = sample_piece();
        jazz.id = "jazz_trio".to_string();
        jazz.default_channel_gains = BTreeMap::from([(4, 0.94), (0, 0.74), (7, 0.85)]);
        jazz.measures[0].melody = vec![
            MelodyNote {
                beat: 0.0,
                duration: 1.0,
                rel_semitone: 0,
                velocity: 84,
                articulation: "legato".to_string(),
                midi_override: Some(70),
                channel: 4, // Clarinet
            },
            MelodyNote {
                beat: 0.0,
                duration: 1.0,
                rel_semitone: 0,
                velocity: 80,
                articulation: "tenuto".to_string(),
                midi_override: Some(43),
                channel: 7, // Upright Jazz Bass
            },
        ];

        let mut free = ConductorEngine::new();
        let _ = free.load_piece(jazz.clone());
        let rh = free.handle_key_event(&key_down("KeyJ", 100.0), 100.0);
        assert!(rh.audio_commands.iter().any(|c| matches!(c, SynthCommand::NoteOn { channel: 4, midi: 70, .. })));
        assert!(rh.audio_commands.iter().any(|c| matches!(c, SynthCommand::NoteOn { channel: 7, midi: 43, .. })));

        let mut typing_eng = ConductorEngine::new();
        let _ = typing_eng.load_piece(jazz);
        let _ = typing_eng.set_config(
            ConductorConfig {
                mode: ControlMode::TypingMusic,
                ..Default::default()
            },
            0.0,
        );
        let typed = typing_eng.handle_key_event(&key_down("KeyH", 100.0), 100.0);
        assert!(typed.audio_commands.iter().any(|c| matches!(c, SynthCommand::NoteOn { channel: 0, .. })));
        assert!(typed.audio_commands.iter().any(|c| matches!(c, SynthCommand::NoteOn { channel: 4, midi: 70, .. })));
        assert!(typed.audio_commands.iter().any(|c| matches!(c, SynthCommand::NoteOn { channel: 7, midi: 43, .. })));
    }
}
