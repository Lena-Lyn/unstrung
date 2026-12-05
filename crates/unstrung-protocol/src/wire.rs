use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use crate::audio::{AudioEngineStatus, HummingCaptureStatus};
use crate::conductor::{
    deserialize_u8_f32_map, ConductorConfig, ConductorTelemetry, InstrumentBlend, RawGamepadState,
    RawKeyEvent, RawMouseBaton,
};
use crate::config::Locale;
use crate::error::ApiErrorPayload;
use crate::hardware::{AnalogForceSample, HardwareInputStatus};
use crate::music::{ActionEvent, BranchKind, BranchSet, MeasureScore};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TransportAction {
    Play,
    Pause,
    Reset,
    SeekMeasure,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RecordAction {
    Start,
    Stop,
    Replay,
    Clear,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HummingAction {
    Start,
    Stop,
    Discard,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsClientMessage {
    Ping,
    RawKeyEvent(RawKeyEvent),
    RawMouseBaton(RawMouseBaton),
    RawGamepadState(RawGamepadState),
    AnalogForce(AnalogForceSample),
    DirectNote {
        channel: u8,
        midi: u8,
        velocity: u8,
        #[serde(rename = "isNoteOn")]
        is_note_on: bool,
    },
    PitchBend {
        channel: u8,
        value: f32,
    },
    SetConductorConfig {
        config: ConductorConfig,
    },
    SetInstrumentBlend {
        blend: InstrumentBlend,
    },
    SetChannelGains {
        #[serde(deserialize_with = "deserialize_u8_f32_map")]
        gains: BTreeMap<u8, f32>,
    },
    TriggerChordPad {
        #[serde(rename = "rootRelPc")]
        root_rel_pc: u8,
        quality: String,
        velocity: u8,
        #[serde(rename = "isNoteOn")]
        is_note_on: bool,
    },
    PhaseWheel {
        delta: f32,
        velocity: u8,
    },
    SetActiveBranch {
        branch: BranchKind,
        #[serde(default, rename = "vampHold")]
        vamp_hold: bool,
    },
    SelectPiece {
        #[serde(rename = "pieceId")]
        piece_id: String,
    },
    Transport {
        action: TransportAction,
        #[serde(default, rename = "measureIndex")]
        measure_index: Option<u32>,
    },
    ActionRecord {
        action: RecordAction,
    },
    HummingCapture {
        action: HummingAction,
    },
    UpdateBranchCache {
        #[serde(rename = "pieceId")]
        piece_id: String,
        #[serde(rename = "measureIndex")]
        measure_index: u32,
        branches: BranchSet,
    },
    AppendComposedMeasures {
        #[serde(rename = "pieceId")]
        piece_id: String,
        measures: Vec<MeasureScore>,
        #[serde(rename = "recommendedBranch")]
        recommended_branch: BranchKind,
        #[serde(rename = "instrumentBlend")]
        instrument_blend: InstrumentBlend,
        #[serde(rename = "moodLabel")]
        mood_label: String,
    },
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsServerMessage {
    Pong,
    Hello {
        version: String,
        locale: Locale,
        #[serde(rename = "activePieceId")]
        active_piece_id: Option<String>,
    },
    Status {
        audio: AudioEngineStatus,
        #[serde(rename = "llmConfigured")]
        llm_configured: bool,
        #[serde(rename = "gpuWorkerConfigured")]
        gpu_worker_configured: bool,
    },
    Telemetry(ConductorTelemetry),
    ActionEvent(ActionEvent),
    HummingStatus(HummingCaptureStatus),
    HardwareStatus(HardwareInputStatus),
    Error(ApiErrorPayload),
}
