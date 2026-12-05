pub mod devices;
pub mod engine;
pub mod error;
pub mod global_hid;
pub mod mic;
pub mod mixer;
pub mod offline_export;
pub mod reverb;
pub mod soundbank;

#[cfg(test)]
mod tests;

pub use devices::{is_bluetooth_suspect_name, list_audio_devices, try_list_audio_devices};
pub use engine::AudioEngine;
pub use error::AudioError;
pub use global_hid::GlobalHidMonitor;
pub use mic::{BreathState, BreathTracker, HummingRecorder};
pub use mixer::{AudioAtomicTelemetry, AudioControlCommand, AudioRenderGraph, soft_limit_sample};
pub use offline_export::{
    DEFAULT_EXPORT_REVERB_MIX, DEFAULT_EXPORT_SAMPLE_RATE, DEFAULT_EXPORT_TAIL_SECS,
    EncodedAudioOutput, ExportAudioFormat, TimedAudioCommand, encode_audio_output,
    parse_export_format, render_timed_events_to_audio, render_timed_events_to_wav,
};
pub use reverb::StereoHallReverb;
pub use soundbank::{InstrumentBank, load_soundbank};
