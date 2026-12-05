use std::collections::BTreeSet;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use hound::{SampleFormat as HoundSampleFormat, WavSpec, WavWriter};
use unstrung_protocol::SoundBankEntry;
use tracing::warn;

use crate::error::AudioError;
use crate::mixer::{AudioAtomicTelemetry, AudioControlCommand, AudioRenderGraph, MAX_CHANNELS};
use crate::soundbank::load_soundbank;

pub const DEFAULT_EXPORT_SAMPLE_RATE: u32 = 48_000;
pub const DEFAULT_EXPORT_TAIL_SECS: f32 = 3.5;
pub const DEFAULT_EXPORT_REVERB_MIX: f32 = 0.28;

const OFFLINE_CHUNK_FRAMES: usize = 256;
const TARGET_PEAK_LINEAR: f32 = 0.891_250_94; // -1.0 dBFS ceiling
const MAX_QUIET_BOOST_GAIN: f32 = 4.0;
const MAX_EXPORT_DURATION_MS: f64 = 1_800_000.0; // 30 minutes hard safety cap
const AFCONVERT_BIN: &str = "/usr/bin/afconvert";

static TEMP_EXPORT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Output audio format supported by the offline studio renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExportAudioFormat {
    #[default]
    M4a,
    Wav,
}

impl ExportAudioFormat {
    pub fn content_type(self) -> &'static str {
        match self {
            Self::M4a => "audio/mp4",
            Self::Wav => "audio/wav",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::M4a => "m4a",
            Self::Wav => "wav",
        }
    }
}

/// Parses `"m4a"` or `"wav"` query strings into [`ExportAudioFormat`].
pub fn parse_export_format(raw: Option<&str>) -> Result<ExportAudioFormat, AudioError> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(ExportAudioFormat::M4a),
        Some(s) if s.eq_ignore_ascii_case("m4a") => Ok(ExportAudioFormat::M4a),
        Some(s) if s.eq_ignore_ascii_case("wav") => Ok(ExportAudioFormat::Wav),
        Some(other) => Err(AudioError::OfflineExportError {
            reason: format!("unsupported audio export format '{other}'"),
            detail: Some("Expected 'm4a' or 'wav'.".to_string()),
            action_hint: Some("Use ?format=m4a or ?format=wav.".to_string()),
        }),
    }
}

/// Timestamped control command consumed by [`render_timed_events_to_wav`].
#[derive(Debug, Clone, PartialEq)]
pub struct TimedAudioCommand {
    pub timestamp_ms: f64,
    pub command: AudioControlCommand,
}

/// Final encoded studio audio artifact ready for HTTP download.
#[derive(Debug, Clone)]
pub struct EncodedAudioOutput {
    pub bytes: Vec<u8>,
    pub format: ExportAudioFormat,
    pub content_type: &'static str,
    pub extension: &'static str,
}

struct TempExportPair {
    wav_path: PathBuf,
    m4a_path: PathBuf,
}

impl TempExportPair {
    fn new() -> Self {
        let seq = TEMP_EXPORT_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let dir = std::env::temp_dir();
        Self {
            wav_path: dir.join(format!("unstrung-export-{pid}-{seq}.wav")),
            m4a_path: dir.join(format!("unstrung-export-{pid}-{seq}.m4a")),
        }
    }
}

impl Drop for TempExportPair {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.wav_path);
        let _ = fs::remove_file(&self.m4a_path);
    }
}

#[derive(Clone)]
struct ScheduledEvent {
    frame: usize,
    priority: u8,
    seq: usize,
    command: AudioControlCommand,
}

fn command_priority(cmd: &AudioControlCommand) -> u8 {
    match cmd {
        AudioControlCommand::SetReverbMix(_)
        | AudioControlCommand::SetChannelCategory { .. }
        | AudioControlCommand::SetBlend(_)
        | AudioControlCommand::SetChannelGains(_)
        | AudioControlCommand::SetChannelGainsFlat(_)
        | AudioControlCommand::SetChannelGain { .. }
        | AudioControlCommand::SetMasterGain(_) => 0,
        AudioControlCommand::ControlChange { .. }
        | AudioControlCommand::ControlChangeMidi { .. }
        | AudioControlCommand::BroadcastControlChange { .. }
        | AudioControlCommand::PitchBend { .. } => 1,
        AudioControlCommand::AllNotesOff
        | AudioControlCommand::AllNotesOffChannel { .. }
        | AudioControlCommand::NoteOff { .. } => 2,
        AudioControlCommand::NoteOn { .. } => 3,
    }
}

fn collect_used_note_channels(events: &[TimedAudioCommand]) -> BTreeSet<u8> {
    let mut used = BTreeSet::new();
    for ev in events {
        if let AudioControlCommand::NoteOn { channel, .. } = ev.command
            && (channel as usize) < MAX_CHANNELS
        {
            used.insert(channel);
        }
    }
    used
}

#[inline(always)]
fn soft_clip_to_ceiling(x: f32, ceiling: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let knee = ceiling * 0.90;
    let ax = x.abs();
    if ax <= knee {
        return x;
    }
    let headroom = (ceiling - knee).max(1e-4);
    let excess = (ax - knee) / headroom;
    let shaped = (knee + headroom * excess.tanh()).clamp(0.0, ceiling);
    if x >= 0.0 { shaped } else { -shaped }
}

/// Renders a list of timestamped [`AudioControlCommand`] events offline through a standalone
/// [`AudioRenderGraph`] loaded only with the soundbanks actually used by the events.
///
/// Steps sample-accurately in 256-frame chunks, preserves concert hall stereo reverb (`0.28`
/// default wet mix unless overridden by `SetReverbMix`), applies `-1.0 dBFS` soft-clip peak
/// normalization, and returns standard 16-bit stereo RIFF PCM `.wav` bytes.
pub fn render_timed_events_to_wav(
    events: &[TimedAudioCommand],
    soundbanks: &[SoundBankEntry],
    total_duration_ms: f64,
    sample_rate: u32,
    tail_secs: f32,
) -> Result<Vec<u8>, AudioError> {
    let sr = if sample_rate == 0 {
        DEFAULT_EXPORT_SAMPLE_RATE
    } else {
        sample_rate.clamp(8_000, 192_000)
    };
    let tail = if tail_secs.is_finite() && tail_secs >= 0.0 {
        tail_secs.clamp(0.0, 15.0)
    } else {
        DEFAULT_EXPORT_TAIL_SECS
    };

    let telemetry = Arc::new(AudioAtomicTelemetry::default());
    telemetry.set_stream_params(sr, OFFLINE_CHUNK_FRAMES as u32);
    let mut graph = AudioRenderGraph::new(sr, telemetry);
    graph.set_reverb_mix(DEFAULT_EXPORT_REVERB_MIX);

    let used_channels = collect_used_note_channels(events);
    let mut attempted_loads = 0usize;
    let mut successful_loads = 0usize;
    let mut first_load_err: Option<AudioError> = None;

    for entry in soundbanks {
        if (entry.channel as usize) >= MAX_CHANNELS || !used_channels.contains(&entry.channel) {
            continue;
        }
        attempted_loads += 1;
        // Never mlock transient export banks so offline export remains lightweight and leak-free.
        match load_soundbank(entry, sr, false) {
            Ok(bank) => {
                graph.set_channel_category(entry.channel, entry.category);
                let _ = graph.set_bank(entry.channel, Some(bank));
                successful_loads += 1;
            }
            Err(err) => {
                warn!(
                    channel = entry.channel,
                    instrument = %entry.instrument,
                    path = %entry.path,
                    error = %err,
                    "offline audio export failed to load soundbank"
                );
                if first_load_err.is_none() {
                    first_load_err = Some(err);
                }
            }
        }
    }

    if attempted_loads > 0
        && successful_loads == 0
        && let Some(err) = first_load_err
    {
        return Err(err);
    }

    let mut max_event_ms = 0.0_f64;
    let mut scheduled = Vec::with_capacity(events.len());
    for (seq, ev) in events.iter().enumerate() {
        let ts_ms = if ev.timestamp_ms.is_finite() {
            ev.timestamp_ms.clamp(0.0, MAX_EXPORT_DURATION_MS)
        } else {
            0.0
        };
        max_event_ms = max_event_ms.max(ts_ms);
        let frame = ((ts_ms / 1000.0) * (sr as f64)).round() as usize;
        scheduled.push(ScheduledEvent {
            frame,
            priority: command_priority(&ev.command),
            seq,
            command: ev.command.clone(),
        });
    }
    scheduled.sort_by_key(|e| (e.frame, e.priority, e.seq));

    let content_ms = if total_duration_ms.is_finite() && total_duration_ms > 0.0 {
        total_duration_ms.max(max_event_ms).min(MAX_EXPORT_DURATION_MS)
    } else {
        max_event_ms.min(MAX_EXPORT_DURATION_MS)
    };
    let total_frames = (((content_ms / 1000.0) + tail as f64) * (sr as f64))
        .ceil()
        .max(OFFLINE_CHUNK_FRAMES as f64) as usize;

    let mut ev_idx = 0usize;
    while let Some(ev) = scheduled.get(ev_idx) {
        if ev.frame == 0 {
            if let AudioControlCommand::SetReverbMix(mix) = ev.command {
                graph.set_reverb_mix(mix);
            } else {
                graph.handle_command(ev.command.clone());
            }
            ev_idx += 1;
        } else {
            break;
        }
    }
    graph.snap_gains_to_targets();

    let mut pcm_left = Vec::with_capacity(total_frames);
    let mut pcm_right = Vec::with_capacity(total_frames);
    let mut chunk_l = [0.0_f32; OFFLINE_CHUNK_FRAMES];
    let mut chunk_r = [0.0_f32; OFFLINE_CHUNK_FRAMES];

    let mut chunk_start = 0usize;
    while chunk_start < total_frames {
        let chunk_end = (chunk_start + OFFLINE_CHUNK_FRAMES).min(total_frames);
        let chunk_len = chunk_end - chunk_start;
        let mut cursor = chunk_start;

        while let Some(ev) = scheduled.get(ev_idx) {
            if ev.frame >= chunk_end {
                break;
            }
            let target_frame = ev.frame.max(cursor);
            if target_frame > cursor {
                let sub = target_frame - cursor;
                let off = cursor - chunk_start;
                graph.render_planar(&mut chunk_l[off..off + sub], &mut chunk_r[off..off + sub]);
                cursor = target_frame;
            }
            graph.handle_command(ev.command.clone());
            ev_idx += 1;
        }

        if cursor < chunk_end {
            let rem = chunk_end - cursor;
            let off = cursor - chunk_start;
            graph.render_planar(&mut chunk_l[off..off + rem], &mut chunk_r[off..off + rem]);
        }

        pcm_left.extend_from_slice(&chunk_l[..chunk_len]);
        pcm_right.extend_from_slice(&chunk_r[..chunk_len]);
        chunk_start = chunk_end;
    }

    // Gentle soft-clip peak normalization to -1.0 dBFS ceiling with zero digital clipping.
    let mut peak = 0.0_f32;
    for (&l, &r) in pcm_left.iter().zip(pcm_right.iter()) {
        if l.is_finite() {
            peak = peak.max(l.abs());
        }
        if r.is_finite() {
            peak = peak.max(r.abs());
        }
    }

    let norm_gain = if peak > 1e-6 {
        (TARGET_PEAK_LINEAR / peak).min(MAX_QUIET_BOOST_GAIN)
    } else {
        0.0
    };

    let spec = WavSpec {
        channels: 2,
        sample_rate: sr,
        bits_per_sample: 16,
        sample_format: HoundSampleFormat::Int,
    };
    let mut wav_bytes = Vec::with_capacity(44 + total_frames * 4);
    {
        let mut writer = WavWriter::new(Cursor::new(&mut wav_bytes), spec).map_err(|e| {
            AudioError::OfflineExportError {
                reason: "failed initializing WAV encoder".to_string(),
                detail: Some(e.to_string()),
                action_hint: None,
            }
        })?;
        for (&raw_l, &raw_r) in pcm_left.iter().zip(pcm_right.iter()) {
            let l = soft_clip_to_ceiling(raw_l * norm_gain, TARGET_PEAK_LINEAR);
            let r = soft_clip_to_ceiling(raw_r * norm_gain, TARGET_PEAK_LINEAR);
            let il = (l * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
            let ir = (r * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
            writer.write_sample(il).map_err(|e| {
                AudioError::OfflineExportError {
                    reason: "failed writing WAV left PCM sample".to_string(),
                    detail: Some(e.to_string()),
                    action_hint: None,
                }
            })?;
            writer.write_sample(ir).map_err(|e| {
                AudioError::OfflineExportError {
                    reason: "failed writing WAV right PCM sample".to_string(),
                    detail: Some(e.to_string()),
                    action_hint: None,
                }
            })?;
        }
        writer.finalize().map_err(|e| AudioError::OfflineExportError {
            reason: "failed finalizing WAV RIFF header".to_string(),
            detail: Some(e.to_string()),
            action_hint: None,
        })?;
    }

    Ok(wav_bytes)
}

/// Encodes rendered WAV bytes into the requested downloadable studio format (`.m4a` via macOS
/// `/usr/bin/afconvert` 256 kbps AAC with RAII temp cleanup, falling back cleanly to `.wav` if
/// `afconvert` is unavailable).
pub fn encode_audio_output(
    wav_bytes: Vec<u8>,
    requested: ExportAudioFormat,
) -> Result<EncodedAudioOutput, AudioError> {
    if requested == ExportAudioFormat::Wav {
        return Ok(EncodedAudioOutput {
            bytes: wav_bytes,
            format: ExportAudioFormat::Wav,
            content_type: ExportAudioFormat::Wav.content_type(),
            extension: ExportAudioFormat::Wav.extension(),
        });
    }

    let afconvert = Path::new(AFCONVERT_BIN);
    if !afconvert.is_file() {
        warn!("afconvert not found at {AFCONVERT_BIN}; returning WAV fallback");
        return Ok(EncodedAudioOutput {
            bytes: wav_bytes,
            format: ExportAudioFormat::Wav,
            content_type: ExportAudioFormat::Wav.content_type(),
            extension: ExportAudioFormat::Wav.extension(),
        });
    }

    let temp_files = TempExportPair::new();
    if let Err(err) = fs::write(&temp_files.wav_path, &wav_bytes) {
        warn!(error = %err, "failed writing temp WAV for afconvert; returning WAV fallback");
        return Ok(EncodedAudioOutput {
            bytes: wav_bytes,
            format: ExportAudioFormat::Wav,
            content_type: ExportAudioFormat::Wav.content_type(),
            extension: ExportAudioFormat::Wav.extension(),
        });
    }

    match Command::new(afconvert)
        .args(["-f", "m4af", "-d", "aac", "-b", "256000"])
        .arg(&temp_files.wav_path)
        .arg(&temp_files.m4a_path)
        .output()
    {
        Ok(out) if out.status.success() => match fs::read(&temp_files.m4a_path) {
            Ok(m4a_bytes) if !m4a_bytes.is_empty() => Ok(EncodedAudioOutput {
                bytes: m4a_bytes,
                format: ExportAudioFormat::M4a,
                content_type: ExportAudioFormat::M4a.content_type(),
                extension: ExportAudioFormat::M4a.extension(),
            }),
            Ok(_) => {
                warn!("afconvert produced empty M4A file; returning WAV fallback");
                Ok(EncodedAudioOutput {
                    bytes: wav_bytes,
                    format: ExportAudioFormat::Wav,
                    content_type: ExportAudioFormat::Wav.content_type(),
                    extension: ExportAudioFormat::Wav.extension(),
                })
            }
            Err(err) => {
                warn!(error = %err, "failed reading afconvert M4A output; returning WAV fallback");
                Ok(EncodedAudioOutput {
                    bytes: wav_bytes,
                    format: ExportAudioFormat::Wav,
                    content_type: ExportAudioFormat::Wav.content_type(),
                    extension: ExportAudioFormat::Wav.extension(),
                })
            }
        },
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            warn!(status = ?out.status.code(), stderr = %stderr.trim(), "afconvert failed; returning WAV fallback");
            Ok(EncodedAudioOutput {
                bytes: wav_bytes,
                format: ExportAudioFormat::Wav,
                content_type: ExportAudioFormat::Wav.content_type(),
                extension: ExportAudioFormat::Wav.extension(),
            })
        }
        Err(err) => {
            warn!(error = %err, "failed spawning afconvert; returning WAV fallback");
            Ok(EncodedAudioOutput {
                bytes: wav_bytes,
                format: ExportAudioFormat::Wav,
                content_type: ExportAudioFormat::Wav.content_type(),
                extension: ExportAudioFormat::Wav.extension(),
            })
        }
    }
}

/// Convenience helper rendering timed audio events directly into `.m4a` or `.wav` output.
pub fn render_timed_events_to_audio(
    events: &[TimedAudioCommand],
    soundbanks: &[SoundBankEntry],
    total_duration_ms: f64,
    sample_rate: u32,
    tail_secs: f32,
    format: ExportAudioFormat,
) -> Result<EncodedAudioOutput, AudioError> {
    let wav = render_timed_events_to_wav(events, soundbanks, total_duration_ms, sample_rate, tail_secs)?;
    encode_audio_output(wav, format)
}
