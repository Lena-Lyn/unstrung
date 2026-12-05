use unstrung_protocol::ApiErrorPayload;
use thiserror::Error;

/// Typed errors emitted by `unstrung-theory` (fail-fast, never hidden).
#[derive(Debug, Error)]
pub enum TheoryError {
    #[error("invalid MIDI data: {0}")]
    InvalidMidi(String),

    #[error("MIDI contains no playable tonal notes: {0}")]
    EmptyMidi(String),

    #[error("failed to export MIDI: {0}")]
    MidiExportError(String),

    #[error("invalid harmony specification: {0}")]
    InvalidHarmony(String),

    #[error("invalid style fingerprint input: {0}")]
    InvalidStyleInput(String),

    #[error("invalid theory parameter: {0}")]
    InvalidParameter(String),
}

impl From<&TheoryError> for ApiErrorPayload {
    fn from(err: &TheoryError) -> Self {
        match err {
            TheoryError::InvalidMidi(msg) => ApiErrorPayload::new("MIDI_PARSE_ERROR", msg.clone())
                .with_hint("Provide a valid Standard MIDI File (.mid)."),
            TheoryError::EmptyMidi(msg) => ApiErrorPayload::new("MIDI_EMPTY_ERROR", msg.clone())
                .with_hint("Ensure the MIDI file has pitched notes outside percussion channel 10."),
            TheoryError::MidiExportError(msg) => {
                ApiErrorPayload::new("MIDI_EXPORT_ERROR", msg.clone())
            }
            TheoryError::InvalidHarmony(msg) => {
                ApiErrorPayload::new("INVALID_HARMONY", msg.clone())
            }
            TheoryError::InvalidStyleInput(msg) => {
                ApiErrorPayload::new("STYLE_EXTRACTION_ERROR", msg.clone())
                    .with_hint("Provide at least one valid non-empty .mid file.")
            }
            TheoryError::InvalidParameter(msg) => {
                ApiErrorPayload::new("THEORY_PARAMETER_ERROR", msg.clone())
            }
        }
    }
}

impl From<TheoryError> for ApiErrorPayload {
    fn from(err: TheoryError) -> Self {
        ApiErrorPayload::from(&err)
    }
}
