use unstrung_protocol::ApiErrorPayload;
use thiserror::Error;

/// Typed errors emitted by `unstrung-conductor` (fail-fast, never hidden).
#[derive(Debug, Error)]
pub enum ConductorError {
    #[error("invalid MIDI note {0}: expected 0..=127")]
    InvalidNote(u8),

    #[error("invalid MIDI channel {0}: expected 0..=15")]
    InvalidChannel(u8),

    #[error("invalid conductor value: {0}")]
    InvalidValue(String),

    #[error("recording error: {0}")]
    InvalidRecording(String),

    #[error(transparent)]
    Theory(#[from] unstrung_theory::TheoryError),
}

impl From<&ConductorError> for ApiErrorPayload {
    fn from(err: &ConductorError) -> Self {
        match err {
            ConductorError::InvalidNote(_) => {
                ApiErrorPayload::new("INVALID_MIDI_NOTE", err.to_string())
            }
            ConductorError::InvalidChannel(_) => {
                ApiErrorPayload::new("INVALID_MIDI_CHANNEL", err.to_string())
            }
            ConductorError::InvalidValue(msg) => {
                ApiErrorPayload::new("CONDUCTOR_INVALID_VALUE", msg.clone())
            }
            ConductorError::InvalidRecording(msg) => {
                ApiErrorPayload::new("RECORDING_ERROR", msg.clone())
            }
            ConductorError::Theory(te) => ApiErrorPayload::from(te),
        }
    }
}

impl From<ConductorError> for ApiErrorPayload {
    fn from(err: ConductorError) -> Self {
        ApiErrorPayload::from(&err)
    }
}
