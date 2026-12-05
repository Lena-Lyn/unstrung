use serde::{Deserialize, Serialize};
use crate::config::{InstrumentCategory, SoundBankFormat};
use crate::error::ApiErrorPayload;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
    pub is_bluetooth_suspect: bool,
    pub sample_rate: u32,
    pub channels: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AudioDevicesResponse {
    pub output_devices: Vec<AudioDeviceInfo>,
    pub input_devices: Vec<AudioDeviceInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SoundBankStatus {
    pub channel: u8,
    pub instrument: String,
    pub name: String,
    #[serde(default)]
    pub category: InstrumentCategory,
    pub format: SoundBankFormat,
    pub path: String,
    pub loaded: bool,
    pub zone_count: usize,
    pub memory_bytes: u64,
    pub mlocked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ApiErrorPayload>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AudioEngineStatus {
    pub running: bool,
    pub output_device_name: String,
    pub output_is_bluetooth_suspect: bool,
    pub input_device_name: String,
    pub sample_rate: u32,
    pub buffer_frames: u32,
    pub estimated_output_latency_ms: f32,
    pub active_voices: u32,
    pub peak_level_db: f32,
    pub xrun_count: u64,
    pub soundbanks: Vec<SoundBankStatus>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HummingCaptureStatus {
    pub recording: bool,
    pub duration_sec: f32,
    pub rms: f32,
    pub pitch_hz: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_id: Option<String>,
}
