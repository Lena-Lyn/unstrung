use std::net::IpAddr;
use std::time::Duration;

use reqwest::{Client, Url};

use crate::error::ProviderError;

pub(crate) struct PreparedEndpoint {
    pub client: Client,
    pub base_url: String,
}

/// Validates an HTTP/HTTPS endpoint URL and builds a reqwest Client that bypasses
/// system proxies automatically for loopback addresses (`127.0.0.1`, `localhost`, `::1`)
/// while honoring system/environment proxies for remote hosts.
pub(crate) fn prepare_endpoint(
    raw_endpoint: &str,
    timeout_ms: u64,
    provider: &str,
    configure_hint: &str,
) -> Result<PreparedEndpoint, ProviderError> {
    let trimmed = raw_endpoint.trim();
    if trimmed.is_empty() {
        return Err(ProviderError::not_configured(
            provider,
            "endpoint is empty",
            configure_hint,
        ));
    }

    let url = Url::parse(trimmed).map_err(|e| {
        ProviderError::config_with_detail(
            format!("invalid {provider} endpoint URL '{trimmed}'"),
            e.to_string(),
            Some(configure_hint.to_string()),
        )
    })?;

    if !matches!(url.scheme(), "http" | "https") {
        return Err(ProviderError::config_with_detail(
            format!("unsupported URL scheme '{}' for {provider}", url.scheme()),
            format!("endpoint: {trimmed}"),
            Some("Use http:// or https:// endpoint URL.".to_string()),
        ));
    }

    let timeout = Duration::from_millis(timeout_ms.max(1_000));
    let mut builder = Client::builder().timeout(timeout);
    if is_loopback_url(&url) {
        builder = builder.no_proxy();
    }

    let client = builder.build().map_err(|e| {
        ProviderError::unavailable(
            provider,
            "failed to construct HTTP client",
            None,
            Some(e.to_string()),
            None,
        )
    })?;

    let base_url = trimmed.trim_end_matches('/').to_string();
    Ok(PreparedEndpoint { client, base_url })
}

pub(crate) fn is_loopback_url(url: &Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    let unbracketed = host.trim_start_matches('[').trim_end_matches(']');
    if unbracketed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(ip) = unbracketed.parse::<IpAddr>() {
        return ip.is_loopback();
    }
    false
}

pub(crate) fn map_transport_error(
    err: reqwest::Error,
    provider: &str,
    url: &str,
    hint: &str,
) -> ProviderError {
    if err.is_timeout() {
        ProviderError::unavailable(
            provider,
            format!("request timed out calling {url}"),
            None,
            Some(err.to_string()),
            Some("Verify the service is running or increase timeout_ms in config.".to_string()),
        )
    } else if err.is_connect() {
        ProviderError::unavailable(
            provider,
            format!("could not connect to {url}"),
            None,
            Some(err.to_string()),
            Some(hint.to_string()),
        )
    } else {
        ProviderError::unavailable(
            provider,
            format!("HTTP transport error calling {url}"),
            err.status().map(|s| s.as_u16()),
            Some(err.to_string()),
            Some(hint.to_string()),
        )
    }
}

pub(crate) fn truncate_snippet(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(max_chars).collect();
        out.push_str("...");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_detection_covers_ipv4_ipv6_and_localhost() {
        for raw in [
            "http://127.0.0.1:11434/v1",
            "http://127.0.0.2:9000",
            "http://localhost:17891",
            "http://LOCALHOST/v1",
            "http://[::1]:8080/v1",
        ] {
            let url = Url::parse(raw).unwrap();
            assert!(is_loopback_url(&url), "expected loopback for {raw}");
        }

        for raw in [
            "https://api.openai.com/v1",
            "http://192.168.1.50:17891",
            "https://example.org/v1",
        ] {
            let url = Url::parse(raw).unwrap();
            assert!(!is_loopback_url(&url), "expected non-loopback for {raw}");
        }
    }
}
