use unstrung_protocol::ApiErrorPayload;
use thiserror::Error;

/// Typed, fail-fast error returned by configuration, SQLite persistence,
/// OpenAI-compatible LLM providers, and GPU compute worker clients.
#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("configuration error: {message}")]
    Config {
        message: String,
        detail: Option<String>,
        action_hint: Option<String>,
    },

    #[error("storage error: {message}")]
    Storage {
        message: String,
        detail: Option<String>,
    },

    #[error("{provider} is not configured: {message}")]
    NotConfigured {
        provider: String,
        message: String,
        action_hint: Option<String>,
    },

    #[error("{provider} unavailable: {message}")]
    Unavailable {
        provider: String,
        message: String,
        status_code: Option<u16>,
        detail: Option<String>,
        action_hint: Option<String>,
    },

    #[error("{provider} returned invalid response: {message}")]
    InvalidResponse {
        provider: String,
        message: String,
        detail: Option<String>,
        action_hint: Option<String>,
    },

    #[error("capability '{capability}' is not installed: {message}")]
    CapabilityMissing {
        capability: String,
        message: String,
        install_hint: Option<String>,
        detail: Option<String>,
    },

    #[error("{resource} not found: {id}")]
    NotFound { resource: String, id: String },
}

impl ProviderError {
    pub fn config(message: impl Into<String>) -> Self {
        Self::Config {
            message: message.into(),
            detail: None,
            action_hint: None,
        }
    }

    pub fn config_with_detail(
        message: impl Into<String>,
        detail: impl Into<String>,
        action_hint: Option<String>,
    ) -> Self {
        Self::Config {
            message: message.into(),
            detail: Some(detail.into()),
            action_hint,
        }
    }

    pub fn storage(message: impl Into<String>, detail: Option<String>) -> Self {
        Self::Storage {
            message: message.into(),
            detail,
        }
    }

    pub fn not_configured(
        provider: impl Into<String>,
        message: impl Into<String>,
        action_hint: impl Into<String>,
    ) -> Self {
        Self::NotConfigured {
            provider: provider.into(),
            message: message.into(),
            action_hint: Some(action_hint.into()),
        }
    }

    pub fn unavailable(
        provider: impl Into<String>,
        message: impl Into<String>,
        status_code: Option<u16>,
        detail: Option<String>,
        action_hint: Option<String>,
    ) -> Self {
        Self::Unavailable {
            provider: provider.into(),
            message: message.into(),
            status_code,
            detail,
            action_hint,
        }
    }

    pub fn invalid_response(
        provider: impl Into<String>,
        message: impl Into<String>,
        detail: Option<String>,
        action_hint: Option<String>,
    ) -> Self {
        Self::InvalidResponse {
            provider: provider.into(),
            message: message.into(),
            detail,
            action_hint,
        }
    }

    pub fn capability_missing(
        capability: impl Into<String>,
        message: impl Into<String>,
        install_hint: Option<String>,
        detail: Option<String>,
    ) -> Self {
        Self::CapabilityMissing {
            capability: capability.into(),
            message: message.into(),
            install_hint,
            detail,
        }
    }

    pub fn not_found(resource: impl Into<String>, id: impl Into<String>) -> Self {
        Self::NotFound {
            resource: resource.into(),
            id: id.into(),
        }
    }

    pub fn error_code(&self) -> &'static str {
        match self {
            Self::Config { .. } => "CONFIG_ERROR",
            Self::Storage { .. } => "STORAGE_ERROR",
            Self::NotConfigured { .. } => "PROVIDER_NOT_CONFIGURED",
            Self::Unavailable { .. } => "PROVIDER_UNAVAILABLE",
            Self::InvalidResponse { .. } => "PROVIDER_INVALID_RESPONSE",
            Self::CapabilityMissing { .. } => "CAPABILITY_NOT_INSTALLED",
            Self::NotFound { .. } => "NOT_FOUND",
        }
    }

    pub fn http_status(&self) -> u16 {
        match self {
            Self::Config { .. } => 400,
            Self::Storage { .. } => 500,
            Self::NotConfigured { .. } => 503,
            Self::Unavailable { .. } => 503,
            Self::InvalidResponse { .. } => 502,
            Self::CapabilityMissing { .. } => 501,
            Self::NotFound { .. } => 404,
        }
    }
}

impl From<&ProviderError> for ApiErrorPayload {
    fn from(err: &ProviderError) -> Self {
        let mut payload = ApiErrorPayload::new(err.error_code(), err.to_string());
        match err {
            ProviderError::Config {
                detail,
                action_hint,
                ..
            }
            | ProviderError::Unavailable {
                detail,
                action_hint,
                ..
            }
            | ProviderError::InvalidResponse {
                detail,
                action_hint,
                ..
            } => {
                if let Some(d) = detail {
                    payload = payload.with_detail(d.clone());
                }
                if let Some(h) = action_hint {
                    payload = payload.with_hint(h.clone());
                }
            }
            ProviderError::Storage { detail, .. } => {
                if let Some(d) = detail {
                    payload = payload.with_detail(d.clone());
                }
            }
            ProviderError::NotConfigured { action_hint, .. } => {
                if let Some(h) = action_hint {
                    payload = payload.with_hint(h.clone());
                }
            }
            ProviderError::CapabilityMissing {
                install_hint,
                detail,
                ..
            } => {
                if let Some(d) = detail {
                    payload = payload.with_detail(d.clone());
                }
                if let Some(h) = install_hint {
                    payload = payload.with_hint(h.clone());
                }
            }
            ProviderError::NotFound { .. } => {}
        }
        payload
    }
}

impl From<ProviderError> for ApiErrorPayload {
    fn from(err: ProviderError) -> Self {
        ApiErrorPayload::from(&err)
    }
}

impl From<rusqlite::Error> for ProviderError {
    fn from(err: rusqlite::Error) -> Self {
        match err {
            rusqlite::Error::QueryReturnedNoRows => Self::NotFound {
                resource: "record".to_string(),
                id: "unknown".to_string(),
            },
            other => Self::Storage {
                message: "SQLite operation failed".to_string(),
                detail: Some(other.to_string()),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_all_variants_to_expected_api_error_codes() {
        let cases = [
            (ProviderError::config("bad toml"), "CONFIG_ERROR", 400),
            (
                ProviderError::storage("disk full", Some("sqlite io".to_string())),
                "STORAGE_ERROR",
                500,
            ),
            (
                ProviderError::not_configured("llm", "empty endpoint", "Configure [llm].endpoint"),
                "PROVIDER_NOT_CONFIGURED",
                503,
            ),
            (
                ProviderError::unavailable("llm", "connection refused", Some(503), None, None),
                "PROVIDER_UNAVAILABLE",
                503,
            ),
            (
                ProviderError::invalid_response("llm", "not json", Some("raw".to_string()), None),
                "PROVIDER_INVALID_RESPONSE",
                502,
            ),
            (
                ProviderError::capability_missing(
                    "separator",
                    "demucs missing",
                    Some("uv pip install demucs".to_string()),
                    None,
                ),
                "CAPABILITY_NOT_INSTALLED",
                501,
            ),
            (ProviderError::not_found("piece", "missing_id"), "NOT_FOUND", 404),
        ];

        for (err, expected_code, expected_status) in cases {
            assert_eq!(err.error_code(), expected_code);
            assert_eq!(err.http_status(), expected_status);
            let payload: ApiErrorPayload = (&err).into();
            assert_eq!(payload.code, expected_code);
        }
    }
}
