use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;
use crate::music::BranchKind;

/// Deserializes a JSON object with stringified or integer channel keys (`"0".."15"`) into
/// `BTreeMap<u8, f32>`, required inside `#[serde(tag = "type")]` internally-tagged enums.
pub fn deserialize_u8_f32_map<'de, D>(deserializer: D) -> Result<BTreeMap<u8, f32>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw: BTreeMap<String, f32> = BTreeMap::deserialize(deserializer)?;
    let mut out = BTreeMap::new();
    for (k, v) in raw {
        let ch: u8 = k
            .parse()
            .map_err(|_| serde::de::Error::custom(format!("invalid channel key '{k}': expected 0..=255")))?;
        out.insert(ch, v);
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ControlMode {
    /// Phrase-guided expressive conducting: zero key memorization, elastic phrase gate, zero-input stop.
    #[default]
    FreeConductor,
    /// Typing-to-music: natural sentence typing drives score / semantic variation / LLM composition.
    TypingMusic,
    /// Direct manual piano/Tonnetz key triggers without step advancement.
    DirectPlay,
    /// Faithfully replays a recorded or reference score without human stepping.
    ShowcaseReplay,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum StepAdvancementMode {
    /// Each strike advances a coherent rhythmic/phrase unit cleanly; hold sustains, release stops.
    #[default]
    PhraseFlow,
    /// Elastic note-by-note advancement with relative rhythmic protection against rapid typing jitter.
    ElasticStep,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum TypingSubMode {
    #[default]
    ScoreFollow,
    SemanticVariation,
    LlmCompose,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct InstrumentBlend {
    pub piano: f32,
    pub strings: f32,
    pub erhu: f32,
    pub guzheng: f32,
    pub clarinet: f32,
    /// Dynamic N-instrument mixer map keyed by channel (0..=15) for full orchestral/folk/band racks.
    #[serde(default, deserialize_with = "deserialize_u8_f32_map")]
    pub channel_gains: BTreeMap<u8, f32>,
}

impl Default for InstrumentBlend {
    fn default() -> Self {
        let mut channel_gains = BTreeMap::new();
        channel_gains.insert(0, 1.0);
        Self {
            piano: 1.0,
            strings: 0.0,
            erhu: 0.0,
            guzheng: 0.0,
            clarinet: 0.0,
            channel_gains,
        }
    }
}

impl InstrumentBlend {
    pub fn gain_for_channel(&self, channel: u8) -> f32 {
        if let Some(&g) = self.channel_gains.get(&channel) {
            return g.clamp(0.0, 1.5);
        }
        match channel {
            0 => self.piano.clamp(0.0, 1.5),
            1 => self.strings.clamp(0.0, 1.5),
            2 => self.erhu.clamp(0.0, 1.5),
            3 => self.guzheng.clamp(0.0, 1.5),
            4 => self.clarinet.clamp(0.0, 1.5),
            _ => 0.0,
        }
    }

    pub fn set_channel_gain(&mut self, channel: u8, gain: f32) {
        let clamped = gain.clamp(0.0, 1.5);
        self.channel_gains.insert(channel, clamped);
        match channel {
            0 => self.piano = clamped,
            1 => self.strings = clamped,
            2 => self.erhu = clamped,
            3 => self.guzheng = clamped,
            4 => self.clarinet = clamped,
            _ => {}
        }
    }

    pub fn active_channels(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for ch in 0u8..16 {
            if self.gain_for_channel(ch) > 0.02 {
                out.push(ch);
            }
        }
        out
    }
}

/// Real-time feel & expression parameters (tunable live in UI for immediate physical calibration).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct PhraseShapingConfig {
    /// Minimum rhythmic step protection window (ms) preventing rapid keystroke "machine-gun" bursts.
    pub min_step_guard_ms: f32,
    /// Adaptive elastic ratio strength (0.0 = strict raw trigger, 1.0 = full score rhythmic ratio mapping).
    pub elastic_quantize_strength: f32,
    /// Automatic phrase-arc dynamics depth (soft entry -> climax swell -> natural phrase tail tapering).
    pub phrase_arc_depth: f32,
    /// Melody voice projection boost over accompaniment (0.0..=1.0).
    pub melody_lift: f32,
    /// Base expressive velocity floor/ceiling to eliminate flat mechanical keyboard volume.
    pub velocity_min: u8,
    pub velocity_max: u8,
    /// Phrase Flow sustain window before natural decay when a key is held.
    pub phrase_flow_beats_per_trigger: f32,
}

impl Default for PhraseShapingConfig {
    fn default() -> Self {
        Self {
            min_step_guard_ms: 85.0,
            elastic_quantize_strength: 0.72,
            phrase_arc_depth: 0.65,
            melody_lift: 0.35,
            velocity_min: 44,
            velocity_max: 112,
            phrase_flow_beats_per_trigger: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct ConductorConfig {
    pub mode: ControlMode,
    pub advancement: StepAdvancementMode,
    pub typing_sub_mode: TypingSubMode,
    /// Microphone continuous breath & pitch-bend expression (NEVER used as 10ms piano onset trigger).
    pub mic_breath_enabled: bool,
    pub mouse_baton_enabled: bool,
    pub anti_mispress_ms: f32,
    pub anti_mispress_mm: f32,
    /// Architectural hard gate: hand stop -> advance speed = 0 & dampers engage.
    pub zero_input_hard_gate: bool,
    /// When true, rapid single-finger right-hand taps within 85% of the active melody note duration
    /// convert into real chord accompaniment tones instead of fast-forwarding or muting.
    pub rapid_tap_to_accompaniment: bool,
    /// When true, shifting left hand 1 row forward/back alters chord voicing color (open / score / 7th-9th).
    pub row_chord_color_shift: bool,
    /// When true, drifting right hand horizontally shifts melody octave (-1 / 0 / +1).
    pub right_hand_octave_drift: bool,
    /// Optional OS-level background keyboard capture for cross-app Typing-to-Music.
    pub global_keyboard_capture: bool,
    /// Lookahead delay (ms) used in broadcast/replay mode for non-teleporting hand/key animation (default 240ms).
    pub broadcast_delay_ms: f32,
    pub typing_sustain_hold_sec: f32,
    pub typing_fade_out_sec: f32,
    pub phrase_shaping: PhraseShapingConfig,
}

impl Default for ConductorConfig {
    fn default() -> Self {
        Self {
            mode: ControlMode::FreeConductor,
            advancement: StepAdvancementMode::PhraseFlow,
            typing_sub_mode: TypingSubMode::ScoreFollow,
            mic_breath_enabled: false,
            mouse_baton_enabled: true,
            anti_mispress_ms: 14.0,
            anti_mispress_mm: 24.0,
            zero_input_hard_gate: true,
            rapid_tap_to_accompaniment: true,
            row_chord_color_shift: true,
            right_hand_octave_drift: true,
            global_keyboard_capture: false,
            broadcast_delay_ms: 240.0,
            typing_sustain_hold_sec: 1.6,
            typing_fade_out_sec: 2.2,
            phrase_shaping: PhraseShapingConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum KeyAction {
    Down,
    Up,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum KeyKind {
    #[default]
    Char,
    Space,
    Enter,
    Backspace,
    PunctComma,
    PunctPeriod,
    PunctQuestion,
    PunctExclaim,
    Control,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RawKeyEvent {
    pub action: KeyAction,
    pub code: String,
    pub timestamp_ms: f64,
    #[serde(default)]
    pub key_kind: KeyKind,
    #[serde(default)]
    pub dwell_ms: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct RawMouseBaton {
    pub dx: f32,
    pub dy: f32,
    pub x_norm: f32,
    pub y_norm: f32,
    pub wheel_delta: f32,
    pub left_down: bool,
    pub right_down: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct RawGamepadState {
    pub lt: f32,
    pub rt: f32,
    pub lsx: f32,
    pub lsy: f32,
    pub rsx: f32,
    pub rsy: f32,
    pub buttons: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct BreathTelemetry {
    pub active: bool,
    pub rms: f32,
    pub rel_pitch_semi: f32,
    pub vibrato: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct HandClusterTelemetry {
    pub left_centroid_x: f32,
    pub right_centroid_x: f32,
    pub finger_count: u8,
    pub mispress_merged: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct TypingTelemetry {
    pub sub_mode: TypingSubMode,
    pub wpm: f32,
    pub pause_phase: String,
    pub step_index: usize,
    pub total_steps: usize,
    pub sustain_tail: f32,
    pub auto_branch: BranchKind,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ConductorTelemetry {
    pub mode: ControlMode,
    pub advancement: StepAdvancementMode,
    pub piece_id: String,
    pub measure_index: u32,
    pub total_measures: u32,
    pub beat_in_measure: f32,
    pub phrase_progress: f32,
    pub active_branch: BranchKind,
    pub vamp_hold: bool,
    pub zero_gate_open: bool,
    pub is_recording: bool,
    pub is_replaying: bool,
    pub sustain_pedal: f32,
    pub current_bpm: f32,
    pub hand_clusters: HandClusterTelemetry,
    pub breath: BreathTelemetry,
    pub residual: [f32; 8],
    pub instrument_blend: InstrumentBlend,
    pub inference_latency_us: f32,
    pub active_midi_notes: Vec<u8>,
    pub typing: TypingTelemetry,
    #[serde(default)]
    pub chord_symbol: String,
    #[serde(default)]
    pub roman_numeral: String,
    #[serde(default)]
    pub chord_root_rel_pc: u8,
    #[serde(default)]
    pub chord_quality: String,
    #[serde(default)]
    pub chord_is_borrowed: bool,
    #[serde(default)]
    pub chord_tension: f32,
    #[serde(default)]
    pub tension_phase: String,
    #[serde(default)]
    pub causal_note: String,
    #[serde(default)]
    pub section_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_chord_root_rel_pc: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_chord_quality: Option<String>,
    #[serde(default)]
    pub left_row_color: i8,
    #[serde(default)]
    pub right_octave_shift: i8,
    #[serde(default)]
    pub global_hid_active: bool,
    #[serde(default)]
    pub rapid_accompaniment_count: u32,
    #[serde(default)]
    pub active_instrument_channels: Vec<u8>,
}
