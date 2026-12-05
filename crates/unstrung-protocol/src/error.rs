use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Structured API / WebSocket error payload surfaced directly to UI (fail-fast, never hidden).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ApiErrorPayload {
    pub code: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_hint: Option<String>,
}

impl ApiErrorPayload {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            detail: None,
            action_hint: None,
        }
    }

    pub fn with_detail(mut self, detail: impl Into<String>) -> Self {
        self.detail = Some(detail.into());
        self
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.action_hint = Some(hint.into());
        self
    }
}

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("invalid MIDI note {0}: expected 0..=127")]
    InvalidMidiNote(u8),
    #[error("invalid channel {0}: expected 0..=15")]
    InvalidChannel(u8),
    #[error("invalid MARW header: {0}")]
    InvalidMarwHeader(String),
    #[error("invalid MARW payload length: expected {expected} floats, got {actual}")]
    InvalidMarwLength { expected: usize, actual: usize },
}
