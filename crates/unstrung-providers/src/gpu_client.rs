use std::collections::BTreeMap;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use unstrung_protocol::{
    ActionSequence, ConcertPiece, GpuBackendCapability, GpuWorkerCapabilities, GpuWorkerConfig,
    HummingTranscription, MARW_INPUT_DIM, MarwWeights, TranscribedNote, VocalSynthMode,
    VocalSynthRequest, VocalSynthResponse,
};
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use reqwest::multipart::{Form, Part};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::config_loader::resolve_gpu_api_key;
use crate::error::ProviderError;
use crate::http_util::{PreparedEndpoint, map_transport_error, prepare_endpoint, truncate_snippet};

const PROVIDER_NAME: &str = "gpu_worker";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SeparatedStemInfo {
    pub name: String,
    pub role: String,
    #[serde(default, alias = "note_count")]
    pub note_count: usize,
    #[serde(default, alias = "audio_base64", skip_serializing_if = "Option::is_none")]
    pub audio_base64: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AudioSeparationResult {
    pub backend: String,
    #[serde(alias = "duration_sec")]
    pub duration_sec: f32,
    #[serde(alias = "estimated_bpm")]
    pub estimated_bpm: f32,
    #[serde(default)]
    pub stems: Vec<SeparatedStemInfo>,
    #[serde(alias = "action_sequence")]
    pub action_sequence: ActionSequence,
    pub piece: ConcertPiece,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CalibrateRequest {
    pub profile_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub piece_id: Option<String>,
    /// Input feature frames (each frame length == 48 = MARW_INPUT_DIM).
    pub frames: Vec<Vec<f32>>,
    /// Reference 8-dim residual targets matching `frames`.
    pub ref_residual: Vec<[f32; 8]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub song_states: Vec<[f32; 12]>,
    #[serde(default = "default_calibrate_steps")]
    pub steps: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_marw_base64: Option<String>,
}

fn default_calibrate_steps() -> u32 {
    60
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct TrainingMetrics {
    #[serde(alias = "final_loss")]
    pub final_loss: f32,
    #[serde(default, alias = "alignment_loss")]
    pub alignment_loss: f32,
    #[serde(default, alias = "infonce_loss")]
    pub infonce_loss: f32,
    #[serde(default, alias = "jacobian_min")]
    pub jacobian_min: f32,
    #[serde(alias = "validator_passed")]
    pub validator_passed: bool,
    #[serde(default, alias = "zero_gate_max_abs")]
    pub zero_gate_max_abs: f32,
    #[serde(default, alias = "steps_run")]
    pub steps_run: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CalibrateResponse {
    pub backend: String,
    #[serde(alias = "train_sec")]
    pub train_sec: f32,
    #[serde(alias = "snapshot_version")]
    pub snapshot_version: u32,
    #[serde(alias = "marw_base64")]
    pub marw_base64: String,
    pub metrics: TrainingMetrics,
}

impl CalibrateResponse {
    pub fn decode_marw_bytes(&self) -> Result<Vec<u8>, ProviderError> {
        decode_and_validate_marw_base64(&self.marw_base64)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DpoTrajectory {
    pub frames: Vec<Vec<f32>>,
    pub output: Vec<[f32; 8]>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DpoRequest {
    pub profile_id: String,
    pub preferred: DpoTrajectory,
    pub rejected: DpoTrajectory,
    pub base_marw_base64: String,
    #[serde(default = "default_dpo_steps")]
    pub steps: u32,
}

fn default_dpo_steps() -> u32 {
    25
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DpoResponse {
    pub backend: String,
    #[serde(alias = "update_sec")]
    pub update_sec: f32,
    #[serde(alias = "snapshot_version")]
    pub snapshot_version: u32,
    #[serde(alias = "marw_base64")]
    pub marw_base64: String,
    pub metrics: TrainingMetrics,
}

impl DpoResponse {
    pub fn decode_marw_bytes(&self) -> Result<Vec<u8>, ProviderError> {
        decode_and_validate_marw_base64(&self.marw_base64)
    }
}

/// Async HTTP client for the optional Python GPU compute worker (`services/gpu-worker`).
/// Bypasses system proxy automatically for loopback hosts while honoring proxies for remote hosts.
pub struct GpuWorkerClient {
    config: GpuWorkerConfig,
    prepared: Result<PreparedEndpoint, ProviderError>,
}

impl GpuWorkerClient {
    pub fn new(config: GpuWorkerConfig) -> Self {
        let prepared = prepare_endpoint(
            &config.endpoint,
            config.timeout_ms,
            PROVIDER_NAME,
            "Configure [gpu_worker].endpoint or set UNSTRUNG_GPU_WORKER_ENDPOINT.",
        );
        Self { config, prepared }
    }

    pub fn config(&self) -> &GpuWorkerConfig {
        &self.config
    }

    pub fn is_configured(&self) -> bool {
        self.prepared.is_ok()
    }

    fn require_endpoint(&self) -> Result<&PreparedEndpoint, ProviderError> {
        match &self.prepared {
            Ok(ep) => Ok(ep),
            Err(ProviderError::NotConfigured {
                provider,
                message,
                action_hint,
            }) => Err(ProviderError::NotConfigured {
                provider: provider.clone(),
                message: message.clone(),
                action_hint: action_hint.clone(),
            }),
            Err(ProviderError::Config {
                message,
                detail,
                action_hint,
            }) => Err(ProviderError::Config {
                message: message.clone(),
                detail: detail.clone(),
                action_hint: action_hint.clone(),
            }),
            Err(other) => Err(ProviderError::unavailable(
                PROVIDER_NAME,
                other.to_string(),
                None,
                None,
                None,
            )),
        }
    }

    fn endpoint_v1_url(base_url: &str, v1_path: &str) -> String {
        let clean_base = base_url.trim_end_matches('/');
        if let Some(stripped) = clean_base.strip_suffix("/v1") {
            format!("{stripped}{v1_path}")
        } else {
            format!("{clean_base}{v1_path}")
        }
    }

    fn auth_headers(&self) -> Result<HeaderMap, ProviderError> {
        let mut headers = HeaderMap::new();
        if let Some(key) = resolve_gpu_api_key(&self.config) {
            let val = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|e| {
                ProviderError::config_with_detail(
                    "invalid characters in GPU worker API key",
                    e.to_string(),
                    None,
                )
            })?;
            headers.insert(AUTHORIZATION, val);
        }
        Ok(headers)
    }

    /// Probes `GET /v1/capabilities`.
    pub async fn capabilities(&self) -> Result<GpuWorkerCapabilities, ProviderError> {
        let ep = self.require_endpoint()?;
        let url = Self::endpoint_v1_url(&ep.base_url, "/v1/capabilities");
        let headers = self.auth_headers()?;

        let resp = ep.client.get(&url).headers(headers).send().await.map_err(|e| {
            map_transport_error(
                e,
                PROVIDER_NAME,
                &url,
                "Verify the GPU worker service is running at gpu_worker.endpoint.",
            )
        })?;

        let body = read_checked_body(resp, &url, "capabilities").await?;
        parse_capabilities_json(&body, &ep.base_url)
    }

    /// Uploads WAV bytes to `POST /v1/humming/transcribe`.
    pub async fn transcribe_humming(
        &self,
        wav_bytes: Vec<u8>,
        filename: &str,
    ) -> Result<HummingTranscription, ProviderError> {
        if wav_bytes.is_empty() {
            return Err(ProviderError::config("humming audio bytes must not be empty"));
        }
        let ep = self.require_endpoint()?;
        let url = Self::endpoint_v1_url(&ep.base_url, "/v1/humming/transcribe");
        let headers = self.auth_headers()?;

        let clean_name = if filename.trim().is_empty() {
            "humming.wav".to_string()
        } else {
            filename.trim().to_string()
        };
        let part = Part::bytes(wav_bytes)
            .file_name(clean_name)
            .mime_str("audio/wav")
            .map_err(|e| ProviderError::config(e.to_string()))?;
        let form = Form::new().part("file", part);

        let resp = ep
            .client
            .post(&url)
            .headers(headers)
            .multipart(form)
            .send()
            .await
            .map_err(|e| {
                map_transport_error(
                    e,
                    PROVIDER_NAME,
                    &url,
                    "Verify the GPU worker service is running and accepts /v1/humming/transcribe.",
                )
            })?;

        let body = read_checked_body(resp, &url, "humming").await?;
        parse_humming_json(&body)
    }

    /// Uploads mixed audio (MP3/FLAC/WAV) to `POST /v1/audio/separate-and-transcribe`.
    pub async fn separate_and_transcribe(
        &self,
        audio_bytes: Vec<u8>,
        filename: &str,
    ) -> Result<AudioSeparationResult, ProviderError> {
        if audio_bytes.is_empty() {
            return Err(ProviderError::config("audio bytes must not be empty"));
        }
        let ep = self.require_endpoint()?;
        let url = Self::endpoint_v1_url(&ep.base_url, "/v1/audio/separate-and-transcribe");
        let headers = self.auth_headers()?;

        let clean_name = if filename.trim().is_empty() {
            "audio.wav".to_string()
        } else {
            filename.trim().to_string()
        };
        let part = Part::bytes(audio_bytes)
            .file_name(clean_name)
            .mime_str("application/octet-stream")
            .map_err(|e| ProviderError::config(e.to_string()))?;
        let form = Form::new().part("file", part);

        let resp = ep
            .client
            .post(&url)
            .headers(headers)
            .multipart(form)
            .send()
            .await
            .map_err(|e| {
                map_transport_error(
                    e,
                    PROVIDER_NAME,
                    &url,
                    "Verify the GPU worker service is running and accepts /v1/audio/separate-and-transcribe.",
                )
            })?;

        let body = read_checked_body(resp, &url, "separator").await?;
        parse_separation_json(&body)
    }

    /// Calls `POST /v1/vocal/synthesize` (`svs` | `svc` | `audio_reference`).
    pub async fn synthesize_vocal(
        &self,
        req: &VocalSynthRequest,
    ) -> Result<VocalSynthResponse, ProviderError> {
        let ep = self.require_endpoint()?;
        let url = Self::endpoint_v1_url(&ep.base_url, "/v1/vocal/synthesize");
        let capability = match req.mode {
            VocalSynthMode::Svs => "vocal_svs",
            VocalSynthMode::Svc => "vocal_svc",
            VocalSynthMode::AudioReference => "audio_reference",
        };
        let body = self.post_json(ep, &url, req, capability).await?;
        parse_vocal_json(&body)
    }

    /// Calls `POST /v1/personal/calibrate` and validates returned `MARW` v1 weights.
    pub async fn calibrate_personal_weights(
        &self,
        req: &CalibrateRequest,
    ) -> Result<CalibrateResponse, ProviderError> {
        validate_calibrate_request(req)?;
        let ep = self.require_endpoint()?;
        let url = Self::endpoint_v1_url(&ep.base_url, "/v1/personal/calibrate");
        let body = self.post_json(ep, &url, req, "marw_trainer").await?;
        let parsed: CalibrateResponse = parse_checked_json(&body, "calibrate")?;
        parsed.decode_marw_bytes()?;
        Ok(parsed)
    }

    /// Calls `POST /v1/personal/dpo` and validates returned `MARW` v1 weights.
    pub async fn dpo_update_weights(
        &self,
        req: &DpoRequest,
    ) -> Result<DpoResponse, ProviderError> {
        validate_dpo_request(req)?;
        let ep = self.require_endpoint()?;
        let url = Self::endpoint_v1_url(&ep.base_url, "/v1/personal/dpo");
        let body = self.post_json(ep, &url, req, "marw_trainer").await?;
        let parsed: DpoResponse = parse_checked_json(&body, "dpo")?;
        parsed.decode_marw_bytes()?;
        Ok(parsed)
    }

    async fn post_json<T: Serialize>(
        &self,
        ep: &PreparedEndpoint,
        url: &str,
        payload: &T,
        capability: &str,
    ) -> Result<String, ProviderError> {
        let headers = self.auth_headers()?;
        let resp = ep
            .client
            .post(url)
            .headers(headers)
            .json(payload)
            .send()
            .await
            .map_err(|e| {
                map_transport_error(
                    e,
                    PROVIDER_NAME,
                    url,
                    "Verify the GPU worker service is running and reachable.",
                )
            })?;
        read_checked_body(resp, url, capability).await
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct WorkerErrorBody {
    code: Option<String>,
    message: Option<String>,
    detail: Option<serde_json::Value>,
    capability: Option<String>,
    #[serde(alias = "install_hint")]
    install_hint: Option<String>,
    #[serde(alias = "action_hint")]
    action_hint: Option<String>,
}

impl WorkerErrorBody {
    fn from_raw(body: &str) -> Option<Self> {
        let mut top = serde_json::from_str::<Self>(body).ok()?;
        if top.message.is_none()
            && top.install_hint.is_none()
            && top.action_hint.is_none()
            && let Some(serde_json::Value::Object(ref map)) = top.detail
            && let Ok(nested) = serde_json::from_value::<Self>(serde_json::Value::Object(map.clone()))
        {
            return Some(nested);
        }
        top.detail = top.detail.map(|v| match v {
            serde_json::Value::String(s) => serde_json::Value::String(s),
            other => serde_json::Value::String(other.to_string()),
        });
        Some(top)
    }

    fn resolved_hint(self) -> (Option<String>, Option<String>) {
        let detail = self.detail_string();
        let hint = self.action_hint.or(self.install_hint);
        (detail, hint)
    }

    fn detail_string(&self) -> Option<String> {
        match (&self.code, &self.detail) {
            (Some(code), Some(serde_json::Value::String(d))) => Some(format!("{code}: {d}")),
            (None, Some(serde_json::Value::String(d))) => Some(d.clone()),
            (Some(code), None) => Some(code.clone()),
            (_, Some(other)) => Some(other.to_string()),
            (None, None) => None,
        }
    }
}

async fn read_checked_body(
    resp: reqwest::Response,
    url: &str,
    default_capability: &str,
) -> Result<String, ProviderError> {
    let status = resp.status();
    let code_u16 = status.as_u16();
    let body = resp.text().await.map_err(|e| {
        map_transport_error(
            e,
            PROVIDER_NAME,
            url,
            "Verify GPU worker completed response before timeout_ms elapsed.",
        )
    })?;

    if status.is_success() {
        return Ok(body);
    }

    let parsed_err = WorkerErrorBody::from_raw(&body);

    if code_u16 == 501 {
        let (cap, msg, hint, detail) = match parsed_err {
            Some(err) => {
                let cap = err
                    .capability
                    .clone()
                    .unwrap_or_else(|| default_capability.to_string());
                let msg = err
                    .message
                    .clone()
                    .unwrap_or_else(|| "requested backend is not installed".to_string());
                let (detail, hint) = err.resolved_hint();
                (cap, msg, hint, detail)
            }
            None => (
                default_capability.to_string(),
                truncate_snippet(&body, 300),
                None,
                None,
            ),
        };
        return Err(ProviderError::capability_missing(cap, msg, hint, detail));
    }

    if code_u16 == 400 || code_u16 == 422 {
        let msg = parsed_err
            .as_ref()
            .and_then(|e| e.message.clone())
            .unwrap_or_else(|| format!("GPU worker rejected request with HTTP {code_u16}"));
        let detail = parsed_err
            .as_ref()
            .and_then(|e| e.detail_string())
            .or_else(|| Some(truncate_snippet(&body, 300)));
        return Err(ProviderError::invalid_response(PROVIDER_NAME, msg, detail, None));
    }

    let msg = parsed_err
        .as_ref()
        .and_then(|e| e.message.clone())
        .unwrap_or_else(|| format!("GPU worker returned HTTP {code_u16} from {url}"));
    let detail = parsed_err
        .as_ref()
        .and_then(|e| e.detail_string())
        .or_else(|| Some(truncate_snippet(&body, 300)));
    let hint = parsed_err
        .and_then(|e| e.resolved_hint().1)
        .or_else(|| Some("Check GPU worker logs and authentication configuration.".to_string()));
    Err(ProviderError::unavailable(
        PROVIDER_NAME,
        msg,
        Some(code_u16),
        detail,
        hint,
    ))
}

#[derive(Deserialize)]
struct OkProbe {
    #[serde(default)]
    ok: Option<bool>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    code: Option<String>,
    #[serde(default, alias = "install_hint")]
    install_hint: Option<String>,
}

fn check_ok_flag(raw: &str, context: &str) -> Result<(), ProviderError> {
    let probe: OkProbe = serde_json::from_str(raw).map_err(|e| {
        ProviderError::invalid_response(
            PROVIDER_NAME,
            format!("invalid JSON in GPU worker {context} response"),
            Some(format!("{e}: {}", truncate_snippet(raw, 240))),
            None,
        )
    })?;

    if probe.ok == Some(false) {
        if probe.code.as_deref() == Some("CAPABILITY_NOT_INSTALLED") {
            return Err(ProviderError::capability_missing(
                context,
                probe
                    .message
                    .unwrap_or_else(|| "capability not installed".to_string()),
                probe.install_hint,
                None,
            ));
        }
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            probe
                .message
                .unwrap_or_else(|| format!("GPU worker {context} returned ok=false")),
            None,
            probe.install_hint,
        ));
    }
    Ok(())
}

fn parse_checked_json<T: DeserializeOwned>(raw: &str, context: &str) -> Result<T, ProviderError> {
    check_ok_flag(raw, context)?;
    serde_json::from_str::<T>(raw).map_err(|e| {
        ProviderError::invalid_response(
            PROVIDER_NAME,
            format!("GPU worker {context} response did not match expected schema"),
            Some(format!("{e}: {}", truncate_snippet(raw, 240))),
            None,
        )
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawBackendCap {
    available: bool,
    #[serde(alias = "backend_name")]
    backend_name: String,
    #[serde(default, alias = "install_hint")]
    install_hint: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawCapabilities {
    device: String,
    #[serde(default, alias = "device_name")]
    device_name: String,
    #[serde(default)]
    backends: BTreeMap<String, RawBackendCap>,
}

pub fn parse_capabilities_json(
    raw: &str,
    endpoint: &str,
) -> Result<GpuWorkerCapabilities, ProviderError> {
    let parsed: RawCapabilities = parse_checked_json(raw, "capabilities")?;
    let backends = parsed
        .backends
        .into_iter()
        .map(|(k, v)| {
            (
                k,
                GpuBackendCapability {
                    available: v.available,
                    backend_name: v.backend_name,
                    install_hint: v.install_hint,
                },
            )
        })
        .collect();

    Ok(GpuWorkerCapabilities {
        reachable: true,
        endpoint: endpoint.to_string(),
        device: parsed.device,
        device_name: parsed.device_name,
        backends,
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawTranscribedNote {
    #[serde(alias = "start_sec")]
    start_sec: f32,
    #[serde(alias = "end_sec")]
    end_sec: f32,
    midi: u8,
    velocity: u8,
    confidence: f32,
    #[serde(default, alias = "pitch_bend_cents")]
    pitch_bend_cents: f32,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawHumming {
    backend: String,
    #[serde(alias = "duration_sec")]
    duration_sec: f32,
    #[serde(alias = "estimated_bpm")]
    estimated_bpm: f32,
    #[serde(alias = "key_tonic_pc")]
    key_tonic_pc: u8,
    #[serde(alias = "is_minor")]
    is_minor: bool,
    #[serde(default)]
    notes: Vec<RawTranscribedNote>,
    #[serde(default, alias = "tempo_curve")]
    tempo_curve: Vec<[f32; 2]>,
    #[serde(default, alias = "pitch_contour")]
    pitch_contour: Vec<[f32; 2]>,
}

pub fn parse_humming_json(raw: &str) -> Result<HummingTranscription, ProviderError> {
    let parsed: RawHumming = parse_checked_json(raw, "humming")?;
    if !parsed.duration_sec.is_finite() || parsed.duration_sec < 0.0 || parsed.key_tonic_pc >= 12 {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            "invalid durationSec or keyTonicPc in humming transcription",
            None,
            None,
        ));
    }
    let notes = parsed
        .notes
        .into_iter()
        .map(|n| TranscribedNote {
            start_sec: n.start_sec,
            end_sec: n.end_sec,
            midi: n.midi,
            velocity: n.velocity,
            confidence: n.confidence,
            pitch_bend_cents: n.pitch_bend_cents,
        })
        .collect();

    Ok(HummingTranscription {
        backend: parsed.backend,
        duration_sec: parsed.duration_sec,
        estimated_bpm: parsed.estimated_bpm,
        key_tonic_pc: parsed.key_tonic_pc,
        is_minor: parsed.is_minor,
        notes,
        tempo_curve: parsed.tempo_curve,
        pitch_contour: parsed.pitch_contour,
    })
}

pub fn parse_separation_json(raw: &str) -> Result<AudioSeparationResult, ProviderError> {
    let parsed: AudioSeparationResult = parse_checked_json(raw, "separate_and_transcribe")?;
    if !parsed.duration_sec.is_finite() || parsed.duration_sec <= 0.0 {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            "invalid durationSec in audio separation result",
            None,
            None,
        ));
    }
    Ok(parsed)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawVocalResponse {
    mode: VocalSynthMode,
    backend: String,
    #[serde(alias = "sample_rate")]
    sample_rate: u32,
    #[serde(alias = "audio_base64")]
    audio_base64: String,
    format: String,
    #[serde(alias = "is_symbolic_aligned")]
    is_symbolic_aligned: bool,
}

pub fn parse_vocal_json(raw: &str) -> Result<VocalSynthResponse, ProviderError> {
    let parsed: RawVocalResponse = parse_checked_json(raw, "vocal")?;
    if parsed.audio_base64.trim().is_empty() || parsed.sample_rate == 0 {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            "vocal synthesis response missing audioBase64 or valid sampleRate",
            None,
            None,
        ));
    }
    Ok(VocalSynthResponse {
        mode: parsed.mode,
        backend: parsed.backend,
        sample_rate: parsed.sample_rate,
        audio_base64: parsed.audio_base64,
        format: parsed.format,
        is_symbolic_aligned: parsed.is_symbolic_aligned,
    })
}

pub fn decode_and_validate_marw_base64(encoded: &str) -> Result<Vec<u8>, ProviderError> {
    let bytes = BASE64.decode(encoded.trim()).map_err(|e| {
        ProviderError::invalid_response(
            PROVIDER_NAME,
            "invalid base64 in MARW weight payload",
            Some(e.to_string()),
            None,
        )
    })?;
    MarwWeights::from_bytes(&bytes).map_err(|e| {
        ProviderError::invalid_response(
            PROVIDER_NAME,
            "GPU worker returned invalid MARW v1 binary weights",
            Some(e.to_string()),
            None,
        )
    })?;
    Ok(bytes)
}

fn validate_calibrate_request(req: &CalibrateRequest) -> Result<(), ProviderError> {
    if req.profile_id.trim().is_empty() {
        return Err(ProviderError::config("calibrate profile_id must not be empty"));
    }
    if req.frames.is_empty() || req.frames.len() != req.ref_residual.len() {
        return Err(ProviderError::config(
            "calibrate frames and ref_residual must be non-empty and equal length",
        ));
    }
    for (idx, frame) in req.frames.iter().enumerate() {
        if frame.len() != MARW_INPUT_DIM {
            return Err(ProviderError::config(format!(
                "calibrate frame[{idx}] has length {}, expected {MARW_INPUT_DIM}",
                frame.len()
            )));
        }
        if frame.iter().any(|v| !v.is_finite()) {
            return Err(ProviderError::config(format!(
                "calibrate frame[{idx}] contains non-finite value"
            )));
        }
    }
    if !req.song_states.is_empty()
        && req.song_states.len() != 1
        && req.song_states.len() != req.frames.len()
    {
        return Err(ProviderError::config(
            "song_states must be empty, length 1, or match frames.len()",
        ));
    }
    Ok(())
}

fn validate_dpo_request(req: &DpoRequest) -> Result<(), ProviderError> {
    if req.profile_id.trim().is_empty() {
        return Err(ProviderError::config("DPO profile_id must not be empty"));
    }
    if req.base_marw_base64.trim().is_empty() {
        return Err(ProviderError::config("DPO base_marw_base64 must not be empty"));
    }
    for (label, traj) in [("preferred", &req.preferred), ("rejected", &req.rejected)] {
        if traj.frames.is_empty() || traj.frames.len() != traj.output.len() {
            return Err(ProviderError::config(format!(
                "DPO {label} trajectory frames/output must be non-empty and equal length"
            )));
        }
        for (idx, frame) in traj.frames.iter().enumerate() {
            if frame.len() != MARW_INPUT_DIM {
                return Err(ProviderError::config(format!(
                    "DPO {label}.frames[{idx}] has length {}, expected {MARW_INPUT_DIM}",
                    frame.len()
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn empty_gpu_endpoint_fails_fast_with_not_configured() {
        let client = GpuWorkerClient::new(GpuWorkerConfig::default());
        assert!(!client.is_configured());
        assert_eq!(
            client.capabilities().await.unwrap_err().error_code(),
            "PROVIDER_NOT_CONFIGURED"
        );
        assert_eq!(
            client
                .transcribe_humming(vec![1, 2, 3], "hum.wav")
                .await
                .unwrap_err()
                .error_code(),
            "PROVIDER_NOT_CONFIGURED"
        );
    }

    #[tokio::test]
    async fn propagates_501_install_hint_and_validates_marw_calibrate_roundtrip() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let marw_b64 = BASE64.encode(MarwWeights::neutral(3).to_bytes());

        let server = tokio::spawn(async move {
            // Request 1: 501 CAPABILITY_NOT_INSTALLED on /v1/audio/separate-and-transcribe
            let (mut s1, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = s1.read(&mut buf).await;
            let body1 = r#"{"code":"CAPABILITY_NOT_INSTALLED","capability":"separator","message":"demucs not installed","installHint":"uv pip install demucs"}"#;
            let resp1 = format!(
                "HTTP/1.1 501 Not Implemented\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body1.len(),
                body1
            );
            s1.write_all(resp1.as_bytes()).await.unwrap();

            // Request 2: 200 OK on /v1/personal/calibrate returning valid MARW v1 bytes
            let (mut s2, _) = listener.accept().await.unwrap();
            let _ = s2.read(&mut buf).await;
            let body2 = serde_json::json!({
                "ok": true,
                "backend": "numpy_cpu",
                "trainSec": 0.42,
                "snapshotVersion": 3,
                "marwBase64": marw_b64,
                "metrics": {
                    "finalLoss": 0.015,
                    "alignmentLoss": 0.01,
                    "infonceLoss": 0.005,
                    "jacobianMin": 0.25,
                    "validatorPassed": true,
                    "zeroGateMaxAbs": 0.0,
                    "stepsRun": 20
                }
            })
            .to_string();
            let resp2 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body2.len(),
                body2
            );
            s2.write_all(resp2.as_bytes()).await.unwrap();
        });

        let client = GpuWorkerClient::new(GpuWorkerConfig {
            endpoint: format!("http://{addr}"),
            timeout_ms: 5000,
            ..Default::default()
        });

        let err = client
            .separate_and_transcribe(vec![b'R', b'I', b'F', b'F'], "mix.wav")
            .await
            .unwrap_err();
        assert_eq!(err.error_code(), "CAPABILITY_NOT_INSTALLED");
        match err {
            ProviderError::CapabilityMissing {
                capability,
                install_hint,
                ..
            } => {
                assert_eq!(capability, "separator");
                assert_eq!(install_hint.as_deref(), Some("uv pip install demucs"));
            }
            other => panic!("unexpected error variant: {other:?}"),
        }

        let cal = client
            .calibrate_personal_weights(&CalibrateRequest {
                profile_id: "default".to_string(),
                piece_id: None,
                frames: vec![vec![0.1; MARW_INPUT_DIM]; 4],
                ref_residual: vec![[0.0; 8]; 4],
                song_states: vec![],
                steps: 20,
                base_marw_base64: None,
            })
            .await
            .unwrap();
        assert_eq!(cal.snapshot_version, 3);
        let decoded = cal.decode_marw_bytes().unwrap();
        assert_eq!(MarwWeights::from_bytes(&decoded).unwrap().header.snapshot_version, 3);

        server.await.unwrap();
    }

    #[test]
    fn parses_capabilities_humming_and_vocal_snake_or_camel_json() {
        let cap_raw = r#"{
            "ok": true,
            "device": "cpu",
            "device_name": "Generic CPU",
            "backends": {
                "humming": { "available": true, "backend_name": "dsp_yin" },
                "separator": { "available": false, "backend_name": "none", "install_hint": "uv pip install demucs" }
            }
        }"#;
        let caps = parse_capabilities_json(cap_raw, "http://127.0.0.1:17891").unwrap();
        assert!(caps.reachable);
        assert_eq!(caps.device_name, "Generic CPU");
        assert_eq!(caps.backends["humming"].backend_name, "dsp_yin");
        assert_eq!(
            caps.backends["separator"].install_hint.as_deref(),
            Some("uv pip install demucs")
        );

        let hum_raw = r#"{
            "ok": true,
            "backend": "dsp_yin",
            "duration_sec": 4.2,
            "estimated_bpm": 88.0,
            "key_tonic_pc": 0,
            "is_minor": false,
            "notes": [{
                "start_sec": 0.1,
                "end_sec": 0.6,
                "midi": 60,
                "velocity": 80,
                "confidence": 0.94
            }],
            "tempo_curve": [[0.0, 88.0]],
            "pitch_contour": [[0.1, 261.63]]
        }"#;
        let hum = parse_humming_json(hum_raw).unwrap();
        assert_eq!(hum.notes.len(), 1);
        assert_eq!(hum.notes[0].midi, 60);

        let vocal_raw = r#"{
            "ok": true,
            "mode": "svs",
            "backend": "diffsinger",
            "sampleRate": 44100,
            "audioBase64": "UklGRg==",
            "format": "wav",
            "isSymbolicAligned": true
        }"#;
        let vocal = parse_vocal_json(vocal_raw).unwrap();
        assert_eq!(vocal.mode, VocalSynthMode::Svs);
        assert!(vocal.is_symbolic_aligned);
    }

    #[tokio::test]
    async fn humming_multipart_dpo_and_nested_501_detail_work_cleanly() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let base_b64 = BASE64.encode(MarwWeights::neutral(1).to_bytes());
        let next_b64 = BASE64.encode(MarwWeights::neutral(2).to_bytes());

        let server = tokio::spawn(async move {
            // 1: multipart humming upload
            let (mut s1, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let n = s1.read(&mut buf).await.unwrap();
            let req1 = String::from_utf8_lossy(&buf[..n]).to_string();
            assert!(req1.contains("name=\"file\""));
            let b1 = r#"{"ok":true,"backend":"dsp_yin","durationSec":2.0,"estimatedBpm":100.0,"keyTonicPc":0,"isMinor":false,"notes":[{"startSec":0.0,"endSec":0.5,"midi":60,"velocity":82,"confidence":0.9}],"tempoCurve":[],"pitchContour":[]}"#;
            let r1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                b1.len(),
                b1
            );
            s1.write_all(r1.as_bytes()).await.unwrap();

            // 2: DPO update
            let (mut s2, _) = listener.accept().await.unwrap();
            let _ = s2.read(&mut buf).await;
            let b2 = serde_json::json!({
                "ok": true,
                "backend": "numpy_cpu",
                "updateSec": 0.18,
                "snapshotVersion": 2,
                "marwBase64": next_b64,
                "metrics": { "finalLoss": 0.01, "validatorPassed": true }
            })
            .to_string();
            let r2 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                b2.len(),
                b2
            );
            s2.write_all(r2.as_bytes()).await.unwrap();

            // 3: FastAPI-wrapped 501 {"detail": {...}}
            let (mut s3, _) = listener.accept().await.unwrap();
            let _ = s3.read(&mut buf).await;
            let b3 = r#"{"detail":{"code":"CAPABILITY_NOT_INSTALLED","capability":"vocal_svc","message":"seed_vc missing","installHint":"uv pip install seed-vc"}}"#;
            let r3 = format!(
                "HTTP/1.1 501 Not Implemented\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                b3.len(),
                b3
            );
            s3.write_all(r3.as_bytes()).await.unwrap();
        });

        let client = GpuWorkerClient::new(GpuWorkerConfig {
            endpoint: format!("http://{addr}/v1"),
            timeout_ms: 5000,
            ..Default::default()
        });

        let hum = client
            .transcribe_humming(vec![0u8; 64], "phrase.wav")
            .await
            .unwrap();
        assert_eq!(hum.backend, "dsp_yin");
        assert_eq!(hum.notes[0].midi, 60);

        let dpo = client
            .dpo_update_weights(&DpoRequest {
                profile_id: "default".to_string(),
                preferred: DpoTrajectory {
                    frames: vec![vec![0.2; MARW_INPUT_DIM]],
                    output: vec![[0.1; 8]],
                },
                rejected: DpoTrajectory {
                    frames: vec![vec![0.1; MARW_INPUT_DIM]],
                    output: vec![[0.0; 8]],
                },
                base_marw_base64: base_b64,
                steps: 10,
            })
            .await
            .unwrap();
        assert_eq!(dpo.snapshot_version, 2);
        assert_eq!(
            MarwWeights::from_bytes(&dpo.decode_marw_bytes().unwrap())
                .unwrap()
                .header
                .snapshot_version,
            2
        );

        let err = client
            .synthesize_vocal(&VocalSynthRequest {
                mode: VocalSynthMode::Svc,
                lyrics: String::new(),
                prompt: String::new(),
                notes: vec![],
                bpm: 80.0,
                source_audio_base64: Some("AA==".to_string()),
                reference_voice_base64: Some("AA==".to_string()),
                voice_bank: String::new(),
            })
            .await
            .unwrap_err();
        assert_eq!(err.error_code(), "CAPABILITY_NOT_INSTALLED");
        match err {
            ProviderError::CapabilityMissing {
                capability,
                install_hint,
                ..
            } => {
                assert_eq!(capability, "vocal_svc");
                assert_eq!(install_hint.as_deref(), Some("uv pip install seed-vc"));
            }
            other => panic!("unexpected error: {other:?}"),
        }

        server.await.unwrap();
    }

    #[tokio::test]
    async fn handles_both_install_hint_and_action_hint_without_duplicate_field_collision() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let responses = [
                r#"{"code":"CAPABILITY_NOT_INSTALLED","capability":"separator","message":"demucs missing","installHint":"uv pip install demucs","actionHint":"uv pip install demucs --extra"}"#,
                r#"{"code":"CAPABILITY_NOT_INSTALLED","capability":"vocal_svs","message":"diffsinger missing","actionHint":"uv pip install diffsinger"}"#,
            ];
            for body in responses {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let resp = format!(
                    "HTTP/1.1 501 Not Implemented\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let client = GpuWorkerClient::new(GpuWorkerConfig {
            endpoint: format!("http://{addr}"),
            timeout_ms: 5000,
            ..Default::default()
        });

        let err1 = client
            .separate_and_transcribe(vec![1, 2, 3], "a.wav")
            .await
            .unwrap_err();
        match err1 {
            ProviderError::CapabilityMissing {
                capability,
                message,
                install_hint,
                ..
            } => {
                assert_eq!(capability, "separator");
                assert_eq!(message, "demucs missing");
                assert_eq!(
                    install_hint.as_deref(),
                    Some("uv pip install demucs --extra")
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }

        let err2 = client
            .synthesize_vocal(&VocalSynthRequest {
                mode: VocalSynthMode::Svs,
                lyrics: "la".to_string(),
                prompt: String::new(),
                notes: vec![],
                bpm: 80.0,
                source_audio_base64: None,
                reference_voice_base64: None,
                voice_bank: String::new(),
            })
            .await
            .unwrap_err();
        match err2 {
            ProviderError::CapabilityMissing {
                capability,
                message,
                install_hint,
                ..
            } => {
                assert_eq!(capability, "vocal_svs");
                assert_eq!(message, "diffsinger missing");
                assert_eq!(install_hint.as_deref(), Some("uv pip install diffsinger"));
            }
            other => panic!("unexpected error: {other:?}"),
        }

        server.await.unwrap();
    }
}
