use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
#[serde(rename_all = "snake_case")]
pub enum BranchKind {
    Sparse,
    #[default]
    Standard,
    Virtuoso,
    DarkMinor,
    Jazz,
    Baroque,
    VampImprov,
}

impl BranchKind {
    pub const ALL: [BranchKind; 7] = [
        BranchKind::Sparse,
        BranchKind::Standard,
        BranchKind::Virtuoso,
        BranchKind::DarkMinor,
        BranchKind::Jazz,
        BranchKind::Baroque,
        BranchKind::VampImprov,
    ];
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Difficulty {
    Beginner,
    #[default]
    Intermediate,
    Advanced,
    Concert,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum PieceSource {
    #[default]
    Seed,
    MidiImport,
    AudioSeparation,
    HummingStoryboard,
    LlmComposed,
    UserEdited,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ChordSpec {
    pub root_rel_pc: u8,
    pub quality: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bass_rel_pc: Option<u8>,
    #[serde(default)]
    pub roman: String,
    #[serde(default)]
    pub is_borrowed: bool,
    #[serde(default = "default_tension")]
    pub tension: f32,
    #[serde(default = "default_tension_phase")]
    pub tension_phase: String,
}

fn default_tension() -> f32 {
    0.2
}

fn default_tension_phase() -> String {
    "home".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ChordEvent {
    pub beat: f32,
    pub duration: f32,
    pub chord: ChordSpec,
    #[serde(default = "default_arp_style")]
    pub arp_style: String,
    #[serde(default = "default_dynamics")]
    pub dynamics: f32,
    #[serde(default = "default_pedal_depth")]
    pub pedal_depth: f32,
    #[serde(default = "default_true")]
    pub pedal_refresh: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arp_density: Option<u8>,
    #[serde(default)]
    pub channel: u8,
}

fn default_arp_style() -> String {
    "lyrical_roll".to_string()
}
fn default_dynamics() -> f32 {
    0.55
}
fn default_pedal_depth() -> f32 {
    0.75
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MelodyNote {
    pub beat: f32,
    pub duration: f32,
    pub rel_semitone: i16,
    #[serde(default = "default_velocity")]
    pub velocity: u8,
    #[serde(default = "default_articulation")]
    pub articulation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub midi_override: Option<u8>,
    #[serde(default)]
    pub channel: u8,
}

fn default_velocity() -> u8 {
    72
}
fn default_articulation() -> String {
    "legato".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MeasureScore {
    pub measure_index: u32,
    #[serde(default)]
    pub section_name: String,
    #[serde(default = "default_beats_per_measure")]
    pub beats_per_measure: f32,
    #[serde(default = "default_one")]
    pub rubato_factor: f32,
    #[serde(default)]
    pub causal_note: String,
    #[serde(default)]
    pub chords: Vec<ChordEvent>,
    #[serde(default)]
    pub melody: Vec<MelodyNote>,
}

fn default_beats_per_measure() -> f32 {
    4.0
}
fn default_one() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ConcertPiece {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub title_en: String,
    #[serde(default)]
    pub subtitle: String,
    #[serde(default)]
    pub composer: String,
    #[serde(default)]
    pub composer_en: String,
    pub home_tonic_pc: u8,
    #[serde(default)]
    pub is_minor_mode: bool,
    #[serde(default = "default_bpm")]
    pub base_bpm: f32,
    #[serde(default = "default_beats_per_measure")]
    pub beats_per_measure: f32,
    #[serde(default = "default_arp_style")]
    pub default_arp_style: String,
    #[serde(default)]
    pub difficulty: Difficulty,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub duration_sec: f32,
    #[serde(default)]
    pub favorite: bool,
    #[serde(default)]
    pub source: PieceSource,
    #[serde(default)]
    pub description: String,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        deserialize_with = "crate::conductor::deserialize_u8_f32_map"
    )]
    pub default_channel_gains: BTreeMap<u8, f32>,
    pub measures: Vec<MeasureScore>,
}

fn default_schema_version() -> u32 {
    4
}
fn default_bpm() -> f32 {
    80.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PieceSummary {
    pub id: String,
    pub title: String,
    pub title_en: String,
    pub composer: String,
    pub composer_en: String,
    pub home_tonic_pc: u8,
    pub is_minor_mode: bool,
    pub base_bpm: f32,
    pub measure_count: usize,
    pub duration_sec: f32,
    pub difficulty: Difficulty,
    pub tags: Vec<String>,
    pub favorite: bool,
    pub source: PieceSource,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct BranchLeftEvent {
    pub beat: f32,
    pub notes: Vec<u8>,
    pub velocities: Vec<u8>,
    pub duration_beats: f32,
    #[serde(default)]
    pub arpeggio_spread_ms: f32,
    #[serde(default = "default_pedal_depth")]
    pub pedal_depth: f32,
    #[serde(default)]
    pub channel: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct BranchRightEvent {
    pub beat: f32,
    pub notes: Vec<u8>,
    pub velocities: Vec<u8>,
    pub duration_beats: f32,
    #[serde(default = "default_articulation")]
    pub articulation: String,
    #[serde(default)]
    pub ornament_notes: Vec<u8>,
    #[serde(default)]
    pub channel: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct OrchestraHints {
    pub strings_gain: f32,
    pub erhu_gain: f32,
    pub guzheng_gain: f32,
    pub clarinet_gain: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MeasureBranch {
    pub chord_symbol: String,
    #[serde(default)]
    pub harmony_note: String,
    pub left_events: Vec<BranchLeftEvent>,
    pub right_events: Vec<BranchRightEvent>,
    #[serde(default)]
    pub orchestra_hints: OrchestraHints,
}

pub type BranchSet = BTreeMap<BranchKind, MeasureBranch>;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HandRole {
    Left,
    Right,
    Ensemble,
    Direct,
}

/// Lossless physical action event (the portable core artifact shared across users/performances).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ActionEvent {
    pub timestamp_ms: f64,
    pub hand: HandRole,
    pub channel: u8,
    pub midi: u8,
    pub velocity: u8,
    pub is_note_on: bool,
    pub measure_index: u32,
    pub branch: BranchKind,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ControlFrame {
    pub timestamp_ms: f64,
    pub channel: u8,
    pub cc: u8,
    pub value: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct ActionSequence {
    pub schema_version: u32,
    pub piece_id: String,
    pub title: String,
    pub bpm: f32,
    pub duration_ms: f64,
    pub events: Vec<ActionEvent>,
    pub controls: Vec<ControlFrame>,
}

/// Layer 2 of `.unstrung-act`: device-independent relative gesture trajectory (no letter binding).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RelativeControlPoint {
    pub timestamp_ms: f64,
    pub measure_index: u32,
    pub beat_in_measure: f32,
    pub density: f32,
    pub dynamics: f32,
    pub sustain: f32,
    pub left_row_color: i8,
    pub right_octave_shift: i8,
    pub finger_count: u8,
}

/// Layer 4 of `.unstrung-act`: biomechanical 10-finger assignment and physical mm wrist anchors
/// for smooth `+240ms` broadcast lookahead animation or robotic hand playback.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FingerAssignment {
    pub hand: HandRole,
    /// 1 = thumb .. 5 = pinky
    pub finger: u8,
    pub midi: u8,
    pub key_x_mm: f32,
    pub key_depth_mm: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HandKeyframe {
    pub timestamp_ms: f64,
    pub left_wrist_x_mm: f32,
    pub right_wrist_x_mm: f32,
    pub sustain_pedal: f32,
    pub fingers: Vec<FingerAssignment>,
}

/// Compact 4-layer `.unstrung-act` portable action recording (~20-30 KB per piece).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct UnstrungActFile {
    pub schema_version: u32,
    pub piece_id: String,
    pub title: String,
    pub bpm: f32,
    pub duration_ms: f64,
    pub score_checksum: String,
    pub broadcast_delay_ms: f32,
    pub relative_trajectory: Vec<RelativeControlPoint>,
    pub sound_events: Vec<ActionEvent>,
    pub controls: Vec<ControlFrame>,
    pub hand_keyframes: Vec<HandKeyframe>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_channel_fields_default_cleanly_and_round_trip() {
        let legacy_json = r#"{
            "id": "legacy",
            "title": "Legacy",
            "homeTonicPc": 0,
            "measures": [{
                "measureIndex": 0,
                "chords": [{
                    "beat": 0.0,
                    "duration": 4.0,
                    "chord": { "rootRelPc": 0, "quality": "maj" }
                }],
                "melody": [{
                    "beat": 0.0,
                    "duration": 1.0,
                    "relSemitone": 4
                }]
            }]
        }"#;
        let legacy: ConcertPiece = serde_json::from_str(legacy_json).expect("legacy piece");
        assert!(legacy.default_channel_gains.is_empty());
        assert_eq!(legacy.measures[0].chords[0].channel, 0);
        assert_eq!(legacy.measures[0].melody[0].channel, 0);

        let multi_json = r#"{
            "id": "erhu_harp",
            "title": "Erhu & Harp",
            "homeTonicPc": 7,
            "defaultChannelGains": { "2": 0.95, "10": 0.65, "1": 0.42 },
            "measures": [{
                "measureIndex": 0,
                "chords": [{
                    "beat": 0.0,
                    "duration": 4.0,
                    "chord": { "rootRelPc": 0, "quality": "maj" },
                    "channel": 10
                }],
                "melody": [{
                    "beat": 0.0,
                    "duration": 1.0,
                    "relSemitone": 0,
                    "channel": 2
                }]
            }]
        }"#;
        let multi: ConcertPiece = serde_json::from_str(multi_json).expect("multi-channel piece");
        assert_eq!(multi.default_channel_gains.get(&2), Some(&0.95));
        assert_eq!(multi.default_channel_gains.get(&10), Some(&0.65));
        assert_eq!(multi.default_channel_gains.get(&1), Some(&0.42));
        assert_eq!(multi.measures[0].chords[0].channel, 10);
        assert_eq!(multi.measures[0].melody[0].channel, 2);

        let encoded = serde_json::to_string(&multi).expect("serialize");
        assert!(encoded.contains("defaultChannelGains"));
        let decoded: ConcertPiece = serde_json::from_str(&encoded).expect("round-trip");
        assert_eq!(decoded, multi);
    }
}
