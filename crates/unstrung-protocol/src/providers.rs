use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use crate::music::{BranchKind, ConcertPiece, MeasureBranch};

/// Deep per-song structural analysis & interactive coaching returned by LLM and cached in SQLite.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SongSectionAnalysis {
    pub name: String,
    pub start_measure: u32,
    pub end_measure: u32,
    pub role: String,
    pub harmonic_summary: String,
    pub rhythm_difficulty: String,
    pub expression_tips: String,
    pub target_energy: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SongAnalysis {
    pub piece_id: String,
    pub locale: String,
    pub overview: String,
    pub key_and_harmony: String,
    pub technical_focus: Vec<String>,
    pub practice_steps: Vec<String>,
    pub sections: Vec<SongSectionAnalysis>,
    pub generated_by_model: String,
    pub created_at: String,
}

/// Symbolic MIDI Style Fingerprint extracted from a user's reference MIDI library.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct StyleFingerprint {
    pub id: String,
    pub name: String,
    pub source_files: Vec<String>,
    pub created_at: String,
    /// Relative pitch-class chord transition probabilities: e.g. "0->7" -> 0.42.
    pub harmonic_transitions: BTreeMap<String, f32>,
    /// Normalized 16-slot beat onset histogram capturing syncopation & groove.
    pub onset_subdivision_hist: [f32; 16],
    /// Left-hand accompaniment spacing patterns (intervals in semitones from chord root).
    pub accompaniment_voicings: Vec<Vec<i8>>,
    /// Typical voice register ranges (left min/max, right min/max MIDI).
    pub left_register: [u8; 2],
    pub right_register: [u8; 2],
    /// 8-point normalized phrase velocity curve (0.0..=1.0).
    pub phrase_velocity_curve: [f32; 8],
    pub avg_bpm: f32,
    pub polyphony_density: f32,
    pub syncopation_index: f32,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TranscribedNote {
    pub start_sec: f32,
    pub end_sec: f32,
    pub midi: u8,
    pub velocity: u8,
    pub confidence: f32,
    #[serde(default)]
    pub pitch_bend_cents: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HummingTranscription {
    pub backend: String,
    pub duration_sec: f32,
    pub estimated_bpm: f32,
    pub key_tonic_pc: u8,
    pub is_minor: bool,
    pub notes: Vec<TranscribedNote>,
    pub tempo_curve: Vec<[f32; 2]>,
    pub pitch_contour: Vec<[f32; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct StoryboardSection {
    pub name: String,
    pub role: String,
    pub bars: u32,
    pub energy: f32,
    pub branch: BranchKind,
    pub instruments: Vec<String>,
    pub chord_progression: Vec<String>,
    pub arrangement_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct StoryboardPlan {
    pub title: String,
    pub style_label: String,
    pub bpm: f32,
    pub time_signature: String,
    pub key_tonic_pc: u8,
    pub is_minor: bool,
    pub sections: Vec<StoryboardSection>,
    pub generated_by_model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct StoryboardResult {
    pub plan: StoryboardPlan,
    pub piece: ConcertPiece,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LlmProbeResult {
    pub reachable: bool,
    pub endpoint: String,
    pub models: Vec<String>,
    pub latency_ms: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct BranchGenerationResult {
    pub model: String,
    pub latency_ms: f32,
    pub illegal_notes_repaired: u32,
    pub branches: BTreeMap<BranchKind, MeasureBranch>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VocalSynthMode {
    /// Symbolic MIDI + lyrics aligned singing synthesis (DiffSinger / OpenUtau).
    Svs,
    /// Zero-shot singing voice conversion preserving timing/vibrato (Seed-VC / RVC).
    Svc,
    /// Mixed neural audio generation reference (explicitly NOT a symbolic stem).
    AudioReference,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct VocalSynthRequest {
    pub mode: VocalSynthMode,
    #[serde(default)]
    pub lyrics: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub notes: Vec<TranscribedNote>,
    #[serde(default)]
    pub bpm: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_audio_base64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_voice_base64: Option<String>,
    #[serde(default)]
    pub voice_bank: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct VocalSynthResponse {
    pub mode: VocalSynthMode,
    pub backend: String,
    pub sample_rate: u32,
    pub audio_base64: String,
    pub format: String,
    pub is_symbolic_aligned: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct GpuBackendCapability {
    pub available: bool,
    pub backend_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install_hint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct GpuWorkerCapabilities {
    pub reachable: bool,
    pub endpoint: String,
    pub device: String,
    pub device_name: String,
    pub backends: BTreeMap<String, GpuBackendCapability>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct WeightSnapshotMeta {
    pub profile_id: String,
    pub version: u32,
    pub created_at: String,
    pub train_sec: f32,
    pub loss: f32,
    pub validator_passed: bool,
    pub is_active: bool,
}
