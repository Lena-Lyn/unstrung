use unstrung_protocol::ApiErrorPayload;
use thiserror::Error;

/// Structured errors surfaced by `unstrung-audio` (fail-fast, never masked by silent fallbacks).
#[derive(Debug, Error)]
pub enum AudioError {
    #[error("soundbank missing at {path}: {reason}")]
    SoundBankMissing {
        path: String,
        reason: String,
        action_hint: Option<String>,
    },

    #[error("failed to parse {format} soundbank at {path}: {reason}")]
    SoundBankParseError {
        path: String,
        format: String,
        reason: String,
        action_hint: Option<String>,
    },

    #[error("audio device error: {reason}")]
    AudioDeviceError {
        reason: String,
        detail: Option<String>,
        action_hint: Option<String>,
    },

    #[error("microphone unavailable: {reason}")]
    MicUnavailable {
        reason: String,
        detail: Option<String>,
        action_hint: Option<String>,
    },

    #[error("offline audio export failed: {reason}")]
    OfflineExportError {
        reason: String,
        detail: Option<String>,
        action_hint: Option<String>,
    },
}

impl AudioError {
    /// Stable machine-readable error code aligned with UNSTRUNG v4 protocol.
    pub fn code(&self) -> &'static str {
        match self {
            Self::SoundBankMissing { .. } => "SOUNDBANK_MISSING",
            Self::SoundBankParseError { .. } => "SOUNDBANK_PARSE_ERROR",
            Self::AudioDeviceError { .. } => "AUDIO_DEVICE_ERROR",
            Self::MicUnavailable { .. } => "MIC_UNAVAILABLE",
            Self::OfflineExportError { .. } => "OFFLINE_AUDIO_EXPORT_ERROR",
        }
    }

    /// Converts this error into a serialized `ApiErrorPayload` for HTTP/WS/status responses.
    pub fn to_api_payload(&self) -> ApiErrorPayload {
        match self {
            Self::SoundBankMissing {
                path,
                reason,
                action_hint,
            } => {
                let mut payload = ApiErrorPayload::new(
                    self.code(),
                    format!("Soundbank file not found or unreadable: {path}"),
                )
                .with_detail(reason.clone());
                payload = payload.with_hint(action_hint.clone().unwrap_or_else(|| {
                    "Configure a valid SF2, SFZ, or EXS24 path in config.toml or download an open-license soundbank listed in assets/soundbanks/manifest.json.".to_string()
                }));
                payload
            }
            Self::SoundBankParseError {
                path,
                format,
                reason,
                action_hint,
            } => {
                let mut payload = ApiErrorPayload::new(
                    self.code(),
                    format!("Invalid or unsupported {format} soundbank: {path}"),
                )
                .with_detail(reason.clone());
                payload = payload.with_hint(action_hint.clone().unwrap_or_else(|| {
                    "Verify the soundbank file integrity and sample references.".to_string()
                }));
                payload
            }
            Self::AudioDeviceError {
                reason,
                detail,
                action_hint,
            } => {
                let mut payload = ApiErrorPayload::new(self.code(), reason.clone());
                if let Some(d) = detail {
                    payload = payload.with_detail(d.clone());
                }
                payload = payload.with_hint(action_hint.clone().unwrap_or_else(|| {
                    "Check audio output connections and select a valid wired output device."
                        .to_string()
                }));
                payload
            }
            Self::MicUnavailable {
                reason,
                detail,
                action_hint,
            } => {
                let mut payload = ApiErrorPayload::new(self.code(), reason.clone());
                if let Some(d) = detail {
                    payload = payload.with_detail(d.clone());
                }
                payload = payload.with_hint(action_hint.clone().unwrap_or_else(|| {
                    "Connect a microphone and grant audio input permission in OS settings."
                        .to_string()
                }));
                payload
            }
            Self::OfflineExportError {
                reason,
                detail,
                action_hint,
            } => {
                let mut payload = ApiErrorPayload::new(self.code(), reason.clone());
                if let Some(d) = detail {
                    payload = payload.with_detail(d.clone());
                }
                payload = payload.with_hint(action_hint.clone().unwrap_or_else(|| {
                    "Verify configured soundbanks and retry audio export.".to_string()
                }));
                payload
            }
        }
    }
}

impl From<&AudioError> for ApiErrorPayload {
    fn from(err: &AudioError) -> Self {
        err.to_api_payload()
    }
}

impl From<AudioError> for ApiErrorPayload {
    fn from(err: AudioError) -> Self {
        err.to_api_payload()
    }
}
