use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use unstrung_audio::AudioError;
use unstrung_conductor::ConductorError;
use unstrung_protocol::ApiErrorPayload;
use unstrung_providers::ProviderError;
use unstrung_theory::TheoryError;
use thiserror::Error;

/// Unified fail-fast error type for `unstrung-server`, serialized verbatim as
/// `ApiErrorPayload` over HTTP and WebSocket responses.
#[derive(Debug, Error)]
pub enum ServerError {
    #[error(transparent)]
    Provider(#[from] ProviderError),

    #[error(transparent)]
    Audio(#[from] AudioError),

    #[error(transparent)]
    Conductor(#[from] ConductorError),

    #[error(transparent)]
    Theory(#[from] TheoryError),

    #[error("bad request: {message}")]
    BadRequest {
        code: String,
        message: String,
        detail: Option<String>,
        action_hint: Option<String>,
    },

    #[error("server I/O error: {message}")]
    Io {
        message: String,
        detail: Option<String>,
    },
}

impl ServerError {
    pub fn bad_request(
        code: impl Into<String>,
        message: impl Into<String>,
        detail: Option<String>,
        action_hint: Option<String>,
    ) -> Self {
        Self::BadRequest {
            code: code.into(),
            message: message.into(),
            detail,
            action_hint,
        }
    }

    pub fn io(message: impl Into<String>, detail: Option<String>) -> Self {
        Self::Io {
            message: message.into(),
            detail,
        }
    }

    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::Provider(err) => {
                StatusCode::from_u16(err.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
            }
            Self::Audio(err) => match err {
                AudioError::SoundBankMissing { .. }
                | AudioError::SoundBankParseError { .. }
                | AudioError::OfflineExportError { .. } => StatusCode::BAD_REQUEST,
                AudioError::AudioDeviceError { .. } | AudioError::MicUnavailable { .. } => {
                    StatusCode::SERVICE_UNAVAILABLE
                }
            },
            Self::Conductor(_) | Self::Theory(_) | Self::BadRequest { .. } => {
                StatusCode::BAD_REQUEST
            }
            Self::Io { .. } => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    pub fn to_api_payload(&self) -> ApiErrorPayload {
        match self {
            Self::Provider(err) => ApiErrorPayload::from(err),
            Self::Audio(err) => err.to_api_payload(),
            Self::Conductor(err) => ApiErrorPayload::from(err),
            Self::Theory(err) => ApiErrorPayload::from(err),
            Self::BadRequest {
                code,
                message,
                detail,
                action_hint,
            } => {
                let mut payload = ApiErrorPayload::new(code.clone(), message.clone());
                if let Some(d) = detail {
                    payload = payload.with_detail(d.clone());
                }
                if let Some(h) = action_hint {
                    payload = payload.with_hint(h.clone());
                }
                payload
            }
            Self::Io { message, detail } => {
                let mut payload = ApiErrorPayload::new("SERVER_IO_ERROR", message.clone());
                if let Some(d) = detail {
                    payload = payload.with_detail(d.clone());
                }
                payload
            }
        }
    }
}

impl IntoResponse for ServerError {
    fn into_response(self) -> Response {
        let status = self.status_code();
        let payload = self.to_api_payload();
        (status, Json(payload)).into_response()
    }
}
