use std::collections::BTreeMap;
use std::time::Instant;

use chrono::Utc;
use unstrung_protocol::{
    BranchGenerationResult, BranchKind, BranchLeftEvent, BranchRightEvent, ConcertPiece,
    HummingTranscription, InstrumentBlend, LlmConfig, LlmMode, LlmProbeResult, Locale,
    MeasureBranch, MeasureScore, OrchestraHints, SongAnalysis, SongSectionAnalysis, StoryboardPlan,
    StoryboardSection, StyleFingerprint,
};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config_loader::{locale_tag, resolve_llm_api_key};
use crate::error::ProviderError;
use crate::http_util::{PreparedEndpoint, map_transport_error, prepare_endpoint, truncate_snippet};

const PROVIDER_NAME: &str = "llm";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct BranchRequest {
    pub piece_id: String,
    pub piece_title: String,
    pub home_tonic_pc: u8,
    pub is_minor_mode: bool,
    pub base_bpm: f32,
    pub current_measure: MeasureScore,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_measure: Option<MeasureScore>,
    #[serde(default)]
    pub locale: Locale,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style_hint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TextComposeRequest {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub piece_id: Option<String>,
    #[serde(default)]
    pub home_tonic_pc: u8,
    #[serde(default)]
    pub is_minor_mode: bool,
    #[serde(default = "default_bpm")]
    pub base_bpm: f32,
    #[serde(default = "default_measure_count")]
    pub measure_count: u32,
    #[serde(default)]
    pub starting_measure_index: u32,
    #[serde(default)]
    pub recent_measures: Vec<MeasureScore>,
    #[serde(default)]
    pub locale: Locale,
}

fn default_bpm() -> f32 {
    80.0
}

fn default_measure_count() -> u32 {
    2
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct TextComposeResult {
    pub measures: Vec<MeasureScore>,
    pub recommended_branch: BranchKind,
    pub instrument_blend: InstrumentBlend,
    pub mood_label: String,
    pub model: String,
    pub latency_ms: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct StoryboardRequest {
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub humming: Option<HummingTranscription>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<StyleFingerprint>,
    #[serde(default)]
    pub locale: Locale,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_bars: Option<u32>,
}

/// Async client for any OpenAI-compatible `/v1` API (local, LAN, or cloud).
/// Automatically bypasses system proxies for loopback hosts while honoring proxies for remote APIs.
pub struct OpenAiLlmProvider {
    config: LlmConfig,
    prepared: Result<PreparedEndpoint, ProviderError>,
}

impl OpenAiLlmProvider {
    pub fn new(config: LlmConfig) -> Self {
        let prepared = match config.mode {
            LlmMode::Disabled => Err(ProviderError::not_configured(
                PROVIDER_NAME,
                "LLM mode is disabled",
                "Set llm.mode = \"openai_compatible\" and configure llm.endpoint in Settings.",
            )),
            LlmMode::OpenaiCompatible => prepare_endpoint(
                &config.endpoint,
                config.timeout_ms,
                PROVIDER_NAME,
                "Configure [llm].endpoint or set UNSTRUNG_LLM_ENDPOINT.",
            ),
        };
        Self { config, prepared }
    }

    pub fn config(&self) -> &LlmConfig {
        &self.config
    }

    pub fn is_configured(&self) -> bool {
        self.prepared.is_ok() && !self.config.model.trim().is_empty()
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

    fn require_model(&self) -> Result<&str, ProviderError> {
        let model = self.config.model.trim();
        if model.is_empty() {
            return Err(ProviderError::not_configured(
                PROVIDER_NAME,
                "llm.model is empty",
                "Set [llm].model (or probe /models and choose a model ID).",
            ));
        }
        Ok(model)
    }

    fn auth_headers(&self) -> Result<HeaderMap, ProviderError> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(key) = resolve_llm_api_key(&self.config) {
            let val = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|e| {
                ProviderError::config_with_detail(
                    "invalid characters in LLM API key",
                    e.to_string(),
                    None,
                )
            })?;
            headers.insert(AUTHORIZATION, val);
        }
        Ok(headers)
    }

    /// Probes `{endpoint}/models` and returns available model identifiers.
    pub async fn probe(&self) -> Result<LlmProbeResult, ProviderError> {
        let ep = self.require_endpoint()?;
        let url = format!("{}/models", ep.base_url);
        let headers = self.auth_headers()?;

        let start = Instant::now();
        let resp = ep
            .client
            .get(&url)
            .headers(headers)
            .send()
            .await
            .map_err(|e| {
                map_transport_error(
                    e,
                    PROVIDER_NAME,
                    &url,
                    "Verify the LLM server is running and reachable at llm.endpoint.",
                )
            })?;

        let status = resp.status();
        let body = resp.text().await.map_err(|e| {
            map_transport_error(
                e,
                PROVIDER_NAME,
                &url,
                "Verify the LLM server completed /models before timeout_ms elapsed.",
            )
        })?;

        if !status.is_success() {
            return Err(ProviderError::unavailable(
                PROVIDER_NAME,
                format!("HTTP {} from {url}", status.as_u16()),
                Some(status.as_u16()),
                Some(truncate_snippet(&body, 320)),
                Some(http_error_hint(status.as_u16())),
            ));
        }

        let latency_ms = start.elapsed().as_secs_f32() * 1000.0;
        parse_models_response(&body, &ep.base_url, latency_ms)
    }

    /// Generates all 7 harmonic/textural arrangement branches for a target measure.
    pub async fn generate_measure_branches(
        &self,
        req: &BranchRequest,
    ) -> Result<BranchGenerationResult, ProviderError> {
        let model = self.require_model()?.to_string();
        let lang = locale_instruction(req.locale);
        let cur_summary = summarize_measure_compact(&req.current_measure);
        let next_summary = req
            .next_measure
            .as_ref()
            .map(summarize_measure_compact)
            .unwrap_or_else(|| "none".to_string());

        let system = format!(
            "Output ONLY compact JSON with 7 arrangement branches for 1 measure ({lang} for `c`).\n\
             Schema: {{\"branches\":{{\"sparse\":B,\"standard\":B,\"virtuoso\":B,\"dark_minor\":B,\"jazz\":B,\"baroque\":B,\"vamp_improv\":B}}}}\n\
             Each B is {{\"c\":\"Cmaj7\",\"L\":[48,55,64],\"R\":[72,76,79],\"o\":[0.2,0.0,0.0,0.0]}} where L is 2-4 left MIDI ints (28..76), R is 2-6 right MIDI ints (52..96), and o is 4 numeric gains 0.0..1.0 for [strings,erhu,guzheng,clarinet]. No prose."
        );

        let user = format!(
            "Piece: \"{}\" tonic={} minor={} bpm={:.0} style={}\nCurrent: {}\nNext: {}",
            req.piece_title,
            req.home_tonic_pc,
            req.is_minor_mode,
            req.base_bpm,
            req.style_hint.as_deref().unwrap_or("standard"),
            cur_summary,
            next_summary,
        );

        let (raw, latency_ms) = self.chat_json(&model, &system, &user, 0.25, 960).await?;
        parse_branch_generation_json(&raw, &model, latency_ms)
    }

    /// Generates playable musical measures and orchestration hints from natural text input.
    pub async fn compose_from_text(
        &self,
        req: &TextComposeRequest,
    ) -> Result<TextComposeResult, ProviderError> {
        if req.text.trim().is_empty() {
            return Err(ProviderError::config("compose_from_text text must not be empty"));
        }
        let model = self.require_model()?.to_string();
        let lang = locale_instruction(req.locale);
        let measure_count = req.measure_count.clamp(1, 8);
        let recent_json = serde_json::to_string(&req.recent_measures).unwrap_or_else(|_| "[]".to_string());

        let system = format!(
            "You compose structured piano+ensemble measures from text prompts. \
             Output ONLY a valid JSON object matching:\n\
             {{\"moodLabel\": string, \
             \"recommendedBranch\": \"sparse\"|\"standard\"|\"virtuoso\"|\"dark_minor\"|\"jazz\"|\"baroque\"|\"vamp_improv\", \
             \"instrumentBlend\": {{\"piano\": number, \"strings\": number, \"erhu\": number, \"guzheng\": number, \"clarinet\": number}}, \
             \"measures\": [MeasureScore]}}\n\
             Each MeasureScore has: {{\"measureIndex\": int, \"sectionName\": string, \"beatsPerMeasure\": number, \"rubatoFactor\": number, \"causalNote\": string, \
             \"chords\": [{{\"beat\": number, \"duration\": number, \"chord\": {{\"rootRelPc\": int 0..11, \"quality\": string, \"roman\": string, \"isBorrowed\": bool, \"tension\": number, \"tensionPhase\": string}}, \"arpStyle\": string, \"dynamics\": number, \"pedalDepth\": number, \"pedalRefresh\": bool}}], \
             \"melody\": [{{\"beat\": number, \"duration\": number, \"relSemitone\": int, \"velocity\": int 1..127, \"articulation\": string, \"channel\": int}}]}}.\n\
             Write text labels (`moodLabel`, `sectionName`, `causalNote`) in {lang} using direct technical terms."
        );

        let user = format!(
            "Prompt text: \"{}\"\n\
             Generate {} measures starting at measureIndex {}.\n\
             Key tonic pc: {}, minor: {}, base BPM: {:.1}.\n\
             Recent measures context: {}",
            req.text,
            measure_count,
            req.starting_measure_index,
            req.home_tonic_pc,
            req.is_minor_mode,
            req.base_bpm,
            recent_json,
        );

        let (raw, latency_ms) = self.chat_json(&model, &system, &user, 0.55, 1200).await?;
        parse_text_compose_json(&raw, req.starting_measure_index, &model, latency_ms)
    }

    /// Produces a deep structural breakdown and concrete technical practice plan for a song.
    pub async fn analyze_song(
        &self,
        piece: &ConcertPiece,
        locale: Locale,
    ) -> Result<SongAnalysis, ProviderError> {
        let model = self.require_model()?.to_string();
        let lang = locale_instruction(locale);
        let compact_score = summarize_piece_for_analysis(piece);

        let system = format!(
            "You are a conservatory piano and ensemble music theorist analyzing a score for a performer. \
             Respond in {lang} using direct, plain, concrete technical language (no poetic metaphors, no vague hype). \
             Output ONLY a valid JSON object matching:\n\
             {{\"overview\": string, \"keyAndHarmony\": string, \"technicalFocus\": [string], \"practiceSteps\": [string], \
             \"sections\": [{{\"name\": string, \"startMeasure\": int, \"endMeasure\": int, \"role\": \"intro\"|\"verse\"|\"chorus\"|\"bridge\"|\"climax\"|\"outro\", \
             \"harmonicSummary\": string, \"rhythmDifficulty\": string, \"expressionTips\": string, \"targetEnergy\": number 0..1}}]}}\n\
             Cover all measures from 0 to {} accurately in `sections`.",
            piece.measures.len().saturating_sub(1)
        );

        let user = format!(
            "Analyze this piece:\nTitle: {} ({})\nComposer: {}\nTonic PC: {}, Minor: {}, Base BPM: {:.1}, Time signature beats/bar: {:.1}\nDescription: {}\nMeasure summary:\n{}",
            piece.title,
            piece.title_en,
            piece.composer,
            piece.home_tonic_pc,
            piece.is_minor_mode,
            piece.base_bpm,
            piece.beats_per_measure,
            piece.description,
            compact_score
        );

        let (raw, _latency_ms) = self.chat_json(&model, &system, &user, 0.25, 2400).await?;
        parse_song_analysis_json(&raw, &piece.id, locale, &model)
    }

    /// Directs a multi-section multi-instrument arrangement storyboard from humming notes,
    /// user prompt, and optional symbolic MIDI style fingerprint.
    pub async fn direct_storyboard(
        &self,
        req: &StoryboardRequest,
    ) -> Result<StoryboardPlan, ProviderError> {
        if req.prompt.trim().is_empty() && req.humming.is_none() {
            return Err(ProviderError::config(
                "storyboard requires either a prompt or a humming transcription",
            ));
        }
        let model = self.require_model()?.to_string();
        let lang = locale_instruction(req.locale);

        let humming_summary = req
            .humming
            .as_ref()
            .map(summarize_humming)
            .unwrap_or_else(|| "None provided".to_string());
        let style_summary = req
            .style
            .as_ref()
            .map(summarize_style)
            .unwrap_or_else(|| "None provided".to_string());
        let bars_hint = req
            .target_bars
            .map(|b| format!("{b} total bars"))
            .unwrap_or_else(|| "16 to 32 total bars".to_string());

        let system = format!(
            "You are a musical arrangement director creating a multi-section multi-instrument storyboard plan. \
             Output ONLY a valid JSON object matching:\n\
             {{\"title\": string, \"styleLabel\": string, \"bpm\": number, \"timeSignature\": string, \
             \"keyTonicPc\": int 0..11, \"isMinor\": bool, \
             \"sections\": [{{\"name\": string, \"role\": \"intro\"|\"verse\"|\"chorus\"|\"climax\"|\"outro\", \
             \"bars\": int >= 1, \"energy\": number 0..1, \
             \"branch\": \"sparse\"|\"standard\"|\"virtuoso\"|\"dark_minor\"|\"jazz\"|\"baroque\"|\"vamp_improv\", \
             \"instruments\": [\"piano\"|\"strings\"|\"erhu\"|\"guzheng\"|\"clarinet\"], \
             \"chordProgression\": [string], \"arrangementNote\": string}}]}}\n\
             Write `title`, `styleLabel`, section `name`, and `arrangementNote` in {lang} using direct technical descriptions."
        );

        let user = format!(
            "User request: \"{}\"\nTarget length: {}\nHumming transcription:\n{}\nStyle fingerprint:\n{}",
            req.prompt, bars_hint, humming_summary, style_summary
        );

        let (raw, _latency_ms) = self.chat_json(&model, &system, &user, 0.4, 2400).await?;
        parse_storyboard_plan_json(&raw, &model)
    }

    async fn chat_json(
        &self,
        model: &str,
        system_prompt: &str,
        user_prompt: &str,
        temperature: f32,
        max_tokens: u32,
    ) -> Result<(String, f32), ProviderError> {
        let ep = self.require_endpoint()?;
        let url = format!("{}/chat/completions", ep.base_url);
        let headers = self.auth_headers()?;

        let mut payload = serde_json::json!({
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": user_prompt }
            ],
            "response_format": { "type": "json_object" }
        });

        if self.config.disable_thinking
            && let Some(obj) = payload.as_object_mut()
        {
            obj.insert(
                "chat_template_kwargs".to_string(),
                serde_json::json!({ "enable_thinking": false }),
            );
            obj.insert("tool_choice".to_string(), serde_json::json!("none"));
        }

        let start = Instant::now();
        let mut resp = ep
            .client
            .post(&url)
            .headers(headers.clone())
            .json(&payload)
            .send()
            .await
            .map_err(|e| {
                map_transport_error(
                    e,
                    PROVIDER_NAME,
                    &url,
                    "Verify llm.endpoint is running and reachable.",
                )
            })?;

        // Some OpenAI-compatible servers reject optional parameters like `response_format`
        // or `chat_template_kwargs` with HTTP 400; strip only the rejected extra field once.
        if resp.status().as_u16() == 400 {
            let err_body = resp.text().await.map_err(|e| {
                map_transport_error(
                    e,
                    PROVIDER_NAME,
                    &url,
                    "Verify llm.endpoint completed response before timeout_ms.",
                )
            })?;
            let lower = err_body.to_ascii_lowercase();
            let mut stripped = false;
            if let Some(obj) = payload.as_object_mut() {
                if lower.contains("response_format") {
                    obj.remove("response_format");
                    stripped = true;
                }
                if lower.contains("chat_template_kwargs") {
                    obj.remove("chat_template_kwargs");
                    obj.remove("tool_choice");
                    stripped = true;
                }
            }
            if stripped {
                resp = ep
                    .client
                    .post(&url)
                    .headers(headers)
                    .json(&payload)
                    .send()
                    .await
                    .map_err(|e| {
                        map_transport_error(
                            e,
                            PROVIDER_NAME,
                            &url,
                            "Verify llm.endpoint is running and reachable.",
                        )
                    })?;
            } else {
                return Err(ProviderError::unavailable(
                    PROVIDER_NAME,
                    format!("HTTP 400 from {url}"),
                    Some(400),
                    Some(truncate_snippet(&err_body, 320)),
                    Some("Check model name and prompt payload.".to_string()),
                ));
            }
        }

        let status = resp.status();
        let body = resp.text().await.map_err(|e| {
            map_transport_error(
                e,
                PROVIDER_NAME,
                &url,
                "Verify llm.endpoint completed streaming response within timeout_ms.",
            )
        })?;

        if !status.is_success() {
            return Err(ProviderError::unavailable(
                PROVIDER_NAME,
                format!("HTTP {} from {url}", status.as_u16()),
                Some(status.as_u16()),
                Some(truncate_snippet(&body, 320)),
                Some(http_error_hint(status.as_u16())),
            ));
        }

        let latency_ms = start.elapsed().as_secs_f32() * 1000.0;
        let content = extract_chat_content(&body)?;
        Ok((content, latency_ms))
    }
}

fn locale_instruction(locale: Locale) -> &'static str {
    match locale {
        Locale::ZhCn => "Simplified Chinese (zh-CN)",
        Locale::EnUs => "English (en-US)",
    }
}

fn http_error_hint(status: u16) -> String {
    match status {
        401 | 403 => "Check your LLM API key or api_key_env environment variable.".to_string(),
        404 => "Verify llm.endpoint includes the /v1 base path and llm.model exists.".to_string(),
        429 => "LLM provider rate limit exceeded; retry shortly.".to_string(),
        _ => "Check LLM server logs and configuration.".to_string(),
    }
}

#[derive(Deserialize)]
struct ChatCompletionEnvelope {
    choices: Option<Vec<ChatChoice>>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: Option<ChatMessage>,
}

#[derive(Deserialize)]
struct ChatMessage {
    content: Option<Value>,
}

fn extract_chat_content(raw_http_body: &str) -> Result<String, ProviderError> {
    let envelope: ChatCompletionEnvelope = serde_json::from_str(raw_http_body).map_err(|e| {
        ProviderError::invalid_response(
            PROVIDER_NAME,
            "LLM endpoint returned non-JSON HTTP response",
            Some(format!("{e}: {}", truncate_snippet(raw_http_body, 240))),
            Some("Verify llm.endpoint points to an OpenAI-compatible /v1 API.".to_string()),
        )
    })?;

    let content_val = envelope
        .choices
        .and_then(|mut c| if c.is_empty() { None } else { Some(c.remove(0)) })
        .and_then(|c| c.message)
        .and_then(|m| m.content)
        .ok_or_else(|| {
            ProviderError::invalid_response(
                PROVIDER_NAME,
                "chat completion response missing choices[0].message.content",
                Some(truncate_snippet(raw_http_body, 240)),
                None,
            )
        })?;

    match content_val {
        Value::String(s) if !s.trim().is_empty() => Ok(s),
        Value::Array(parts) => {
            let joined: String = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("");
            if joined.trim().is_empty() {
                Err(ProviderError::invalid_response(
                    PROVIDER_NAME,
                    "empty multimodal content in LLM response",
                    None,
                    None,
                ))
            } else {
                Ok(joined)
            }
        }
        other => Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            "LLM message.content was empty or unexpected type",
            Some(truncate_snippet(&other.to_string(), 200)),
            None,
        )),
    }
}

/// Extracts a clean JSON object string from raw LLM output (stripping optional `<think>` blocks
/// and markdown code fences, failing fast if no valid JSON object exists).
pub fn extract_json_object(raw: &str) -> Result<String, ProviderError> {
    let mut text = raw.trim();

    if let Some(after_think) = strip_think_prefix(text) {
        text = after_think.trim();
    }

    if let Some(stripped) = strip_markdown_fence(text) {
        text = stripped.trim();
    }

    if text.starts_with('{') && serde_json::from_str::<Value>(text).is_ok() {
        return Ok(text.to_string());
    }

    // Locate the first balanced JSON object slice if surrounded by non-JSON prose.
    if let Some(slice) = find_balanced_json_object(text)
        && serde_json::from_str::<Value>(slice).is_ok()
    {
        return Ok(slice.to_string());
    }

    Err(ProviderError::invalid_response(
        PROVIDER_NAME,
        "LLM response did not contain a valid JSON object",
        Some(truncate_snippet(raw, 280)),
        Some("Try a stronger JSON-capable model or inspect model output.".to_string()),
    ))
}

fn strip_think_prefix(text: &str) -> Option<&str> {
    if let Some(end_idx) = text.find("</think>") {
        return Some(&text[end_idx + "</think>".len()..]);
    }
    None
}

fn strip_markdown_fence(text: &str) -> Option<&str> {
    let rest = text.strip_prefix("```")?;
    let after_lang = if let Some(nl) = rest.find('\n') {
        &rest[nl + 1..]
    } else {
        rest
    };
    let end = after_lang.rfind("```")?;
    Some(&after_lang[..end])
}

fn find_balanced_json_object(text: &str) -> Option<&str> {
    let start = text.find('{')?;
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;

    for (rel_idx, ch) in text[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[start..=start + rel_idx]);
                }
            }
            _ => {}
        }
    }
    None
}

pub fn parse_models_response(
    raw: &str,
    endpoint: &str,
    latency_ms: f32,
) -> Result<LlmProbeResult, ProviderError> {
    let val: Value = serde_json::from_str(raw).map_err(|e| {
        ProviderError::invalid_response(
            PROVIDER_NAME,
            "invalid JSON from /models endpoint",
            Some(format!("{e}: {}", truncate_snippet(raw, 200))),
            None,
        )
    })?;

    let arr = val
        .get("data")
        .or_else(|| val.get("models"))
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            ProviderError::invalid_response(
                PROVIDER_NAME,
                "/models response missing 'data' array",
                Some(truncate_snippet(raw, 200)),
                None,
            )
        })?;

    let models: Vec<String> = arr
        .iter()
        .filter_map(|item| {
            item.get("id")
                .or_else(|| item.get("name"))
                .and_then(|s| s.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .collect();

    Ok(LlmProbeResult {
        reachable: true,
        endpoint: endpoint.to_string(),
        models,
        latency_ms,
    })
}

#[derive(Deserialize)]
struct CompactBranchInput {
    #[serde(alias = "chordSymbol", alias = "chord_symbol")]
    c: String,
    #[serde(alias = "harmonyNote", alias = "harmony_note", default)]
    h: String,
    #[serde(rename = "L", alias = "l", alias = "left", default)]
    left: Vec<u8>,
    #[serde(rename = "R", alias = "r", alias = "right", default)]
    right: Vec<u8>,
    #[serde(default)]
    o: Option<Value>,
}

fn parse_compact_orchestra_gains(kind: BranchKind, raw: Option<Value>) -> Result<[f32; 4], ProviderError> {
    let mut gains = [0.0f32; 4];
    let Some(val) = raw else {
        return Ok(gains);
    };
    match val {
        Value::Null => Ok(gains),
        Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                if let Some(num) = item.as_f64() {
                    let g = num as f32;
                    if !g.is_finite() {
                        return Err(ProviderError::invalid_response(
                            PROVIDER_NAME,
                            format!("compact branch '{kind:?}' contains non-finite orchestra gain"),
                            None,
                            None,
                        ));
                    }
                    if idx < 4 {
                        gains[idx] = g;
                    }
                } else if let Some(label) = item.as_str() {
                    let low = label.trim().to_ascii_lowercase();
                    if low.contains("string") || low.contains("violin") || low.contains("cello") {
                        gains[0] = 0.35;
                    } else if low.contains("erhu") {
                        gains[1] = 0.35;
                    } else if low.contains("guzheng") || low.contains("koto") || low.contains("pipa") {
                        gains[2] = 0.35;
                    } else if low.contains("clarinet") || low.contains("flute") || low.contains("wind") {
                        gains[3] = 0.35;
                    }
                } else {
                    return Err(ProviderError::invalid_response(
                        PROVIDER_NAME,
                        format!("compact branch '{kind:?}' has unsupported 'o' element type"),
                        None,
                        None,
                    ));
                }
            }
            Ok(gains)
        }
        Value::Object(map) => {
            let pick = |keys: &[&str]| -> f32 {
                for k in keys {
                    if let Some(v) = map.get(*k).and_then(|x| x.as_f64()) {
                        return v as f32;
                    }
                }
                0.0
            };
            gains[0] = pick(&["stringsGain", "strings_gain", "strings"]);
            gains[1] = pick(&["erhuGain", "erhu_gain", "erhu"]);
            gains[2] = pick(&["guzhengGain", "guzheng_gain", "guzheng"]);
            gains[3] = pick(&["clarinetGain", "clarinet_gain", "clarinet"]);
            Ok(gains)
        }
        _ => Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            format!("compact branch '{kind:?}' field 'o' must be an array or object"),
            None,
            None,
        )),
    }
}

fn expand_compact_branch(
    kind: BranchKind,
    compact: CompactBranchInput,
) -> Result<MeasureBranch, ProviderError> {
    if compact.c.trim().is_empty() {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            format!("compact branch '{kind:?}' missing chord symbol 'c'"),
            None,
            None,
        ));
    }
    if compact.left.is_empty() && compact.right.is_empty() {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            format!("compact branch '{kind:?}' has empty L and R note arrays"),
            None,
            None,
        ));
    }
    if compact.left.iter().any(|&n| n > 127) || compact.right.iter().any(|&n| n > 127) {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            format!("compact branch '{kind:?}' contains MIDI note > 127"),
            None,
            None,
        ));
    }

    let gains = parse_compact_orchestra_gains(kind, compact.o)?;

    let (base_l_vel, base_r_vel, spread_ms, pedal_depth, articulation) = match kind {
        BranchKind::Sparse => (56u8, 68u8, 30.0, 0.72, "tenuto"),
        BranchKind::Standard => (64, 78, 24.0, 0.75, "legato"),
        BranchKind::Virtuoso => (72, 92, 18.0, 0.80, "marcato"),
        BranchKind::DarkMinor => (62, 74, 28.0, 0.82, "legato"),
        BranchKind::Jazz => (66, 80, 22.0, 0.55, "portato"),
        BranchKind::Baroque => (60, 76, 16.0, 0.35, "non_legato"),
        BranchKind::VampImprov => (68, 84, 20.0, 0.65, "staccato"),
    };

    let left_events = if compact.left.is_empty() {
        Vec::new()
    } else {
        let velocities: Vec<u8> = compact
            .left
            .iter()
            .enumerate()
            .map(|(i, _)| if i == 0 { base_l_vel + 4 } else { base_l_vel })
            .collect();
        vec![BranchLeftEvent {
            beat: 0.0,
            notes: compact.left,
            velocities,
            duration_beats: 4.0,
            arpeggio_spread_ms: spread_ms,
            pedal_depth,
            channel: 0,
        }]
    };

    let right_events = if compact.right.is_empty() {
        Vec::new()
    } else {
        let count = compact.right.len() as f32;
        let step = 4.0 / count;
        compact
            .right
            .into_iter()
            .enumerate()
            .map(|(i, midi)| BranchRightEvent {
                beat: i as f32 * step,
                notes: vec![midi],
                velocities: vec![base_r_vel],
                duration_beats: step,
                articulation: articulation.to_string(),
                ornament_notes: Vec::new(),
                channel: 0,
            })
            .collect()
    };

    Ok(MeasureBranch {
        chord_symbol: compact.c.trim().to_string(),
        harmony_note: compact.h.trim().to_string(),
        left_events,
        right_events,
        orchestra_hints: OrchestraHints {
            strings_gain: gains[0].clamp(0.0, 1.0),
            erhu_gain: gains[1].clamp(0.0, 1.0),
            guzheng_gain: gains[2].clamp(0.0, 1.0),
            clarinet_gain: gains[3].clamp(0.0, 1.0),
        },
    })
}

fn parse_single_branch_value(
    kind: BranchKind,
    val: &Value,
) -> Result<MeasureBranch, ProviderError> {
    let is_verbose = val.get("leftEvents").is_some()
        || val.get("rightEvents").is_some()
        || val.get("chordSymbol").is_some();

    if is_verbose {
        serde_json::from_value::<MeasureBranch>(val.clone()).map_err(|e| {
            ProviderError::invalid_response(
                PROVIDER_NAME,
                format!("branch '{kind:?}' did not match MeasureBranch schema"),
                Some(e.to_string()),
                None,
            )
        })
    } else {
        let compact: CompactBranchInput = serde_json::from_value(val.clone()).map_err(|e| {
            ProviderError::invalid_response(
                PROVIDER_NAME,
                format!("branch '{kind:?}' did not match compact or MeasureBranch schema"),
                Some(e.to_string()),
                None,
            )
        })?;
        expand_compact_branch(kind, compact)
    }
}

pub fn parse_branch_generation_json(
    raw: &str,
    model: &str,
    latency_ms: f32,
) -> Result<BranchGenerationResult, ProviderError> {
    let json_str = extract_json_object(raw)?;
    let root: Value = serde_json::from_str(&json_str).map_err(|e| {
        ProviderError::invalid_response(
            PROVIDER_NAME,
            "failed to parse branch JSON",
            Some(e.to_string()),
            None,
        )
    })?;

    let map_obj = root
        .get("branches")
        .unwrap_or(&root)
        .as_object()
        .ok_or_else(|| {
            ProviderError::invalid_response(
                PROVIDER_NAME,
                "branch JSON missing branches object",
                None,
                None,
            )
        })?;

    let mut branches = BTreeMap::new();
    for kind in BranchKind::ALL {
        let key_val = serde_json::to_value(kind).unwrap_or(Value::Null);
        let key_str = key_val.as_str().unwrap_or("");
        let branch_val = map_obj.get(key_str).ok_or_else(|| {
            ProviderError::invalid_response(
                PROVIDER_NAME,
                format!("LLM response missing required branch '{key_str}'"),
                None,
                Some("Ensure all 7 branches are returned.".to_string()),
            )
        })?;
        let branch = parse_single_branch_value(kind, branch_val)?;
        validate_measure_branch(kind, &branch)?;
        branches.insert(kind, branch);
    }

    Ok(BranchGenerationResult {
        model: model.to_string(),
        latency_ms,
        illegal_notes_repaired: 0,
        branches,
    })
}

fn validate_measure_branch(kind: BranchKind, branch: &MeasureBranch) -> Result<(), ProviderError> {
    if branch.chord_symbol.trim().is_empty() {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            format!("branch '{kind:?}' has empty chordSymbol"),
            None,
            None,
        ));
    }
    if branch.left_events.is_empty() && branch.right_events.is_empty() {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            format!("branch '{kind:?}' has no note events"),
            None,
            None,
        ));
    }
    for ev in &branch.left_events {
        validate_branch_note_event(kind, ev.beat, ev.duration_beats, &ev.notes, &ev.velocities)?;
    }
    for ev in &branch.right_events {
        validate_branch_note_event(kind, ev.beat, ev.duration_beats, &ev.notes, &ev.velocities)?;
        for &orn in &ev.ornament_notes {
            if orn > 127 {
                return Err(ProviderError::invalid_response(
                    PROVIDER_NAME,
                    format!("branch '{kind:?}' has out-of-range MIDI ornament {orn}"),
                    None,
                    None,
                ));
            }
        }
    }
    Ok(())
}

fn validate_branch_note_event(
    kind: BranchKind,
    beat: f32,
    duration_beats: f32,
    notes: &[u8],
    velocities: &[u8],
) -> Result<(), ProviderError> {
    if !beat.is_finite() || beat < 0.0 || !duration_beats.is_finite() || duration_beats <= 0.0 {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            format!("branch '{kind:?}' contains invalid beat/duration"),
            None,
            None,
        ));
    }
    if notes.len() != velocities.len() {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            format!(
                "branch '{kind:?}' notes/velocities length mismatch ({} vs {})",
                notes.len(),
                velocities.len()
            ),
            None,
            None,
        ));
    }
    if notes.iter().any(|&n| n > 127) || velocities.iter().any(|&v| v > 127) {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            format!("branch '{kind:?}' contains MIDI note or velocity > 127"),
            None,
            None,
        ));
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawTextComposePayload {
    measures: Vec<MeasureScore>,
    recommended_branch: BranchKind,
    #[serde(default)]
    instrument_blend: InstrumentBlend,
    mood_label: String,
}

pub fn parse_text_compose_json(
    raw: &str,
    starting_measure_index: u32,
    model: &str,
    latency_ms: f32,
) -> Result<TextComposeResult, ProviderError> {
    let json_str = extract_json_object(raw)?;
    let mut parsed: RawTextComposePayload = serde_json::from_str(&json_str).map_err(|e| {
        ProviderError::invalid_response(
            PROVIDER_NAME,
            "text-compose response did not match expected JSON schema",
            Some(e.to_string()),
            None,
        )
    })?;

    if parsed.mood_label.trim().is_empty() {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            "text-compose response missing moodLabel",
            None,
            None,
        ));
    }
    if parsed.measures.is_empty() {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            "text-compose returned 0 measures",
            None,
            None,
        ));
    }

    for (offset, m) in parsed.measures.iter_mut().enumerate() {
        if !m.beats_per_measure.is_finite() || m.beats_per_measure <= 0.0 {
            return Err(ProviderError::invalid_response(
                PROVIDER_NAME,
                "text-compose returned invalid beatsPerMeasure",
                None,
                None,
            ));
        }
        if m.chords.is_empty() && m.melody.is_empty() {
            return Err(ProviderError::invalid_response(
                PROVIDER_NAME,
                "text-compose returned an empty measure without chords or melody",
                None,
                None,
            ));
        }
        for c in &m.chords {
            if c.chord.root_rel_pc >= 12 || !c.beat.is_finite() || !c.duration.is_finite() || c.duration <= 0.0 {
                return Err(ProviderError::invalid_response(
                    PROVIDER_NAME,
                    "text-compose returned invalid chord event",
                    None,
                    None,
                ));
            }
        }
        for n in &m.melody {
            if n.velocity > 127 || !n.beat.is_finite() || !n.duration.is_finite() || n.duration <= 0.0 {
                return Err(ProviderError::invalid_response(
                    PROVIDER_NAME,
                    "text-compose returned invalid melody note",
                    None,
                    None,
                ));
            }
        }
        m.measure_index = starting_measure_index + offset as u32;
    }

    let b = &mut parsed.instrument_blend;
    for g in [b.piano, b.strings, b.erhu, b.guzheng, b.clarinet] {
        if !g.is_finite() {
            return Err(ProviderError::invalid_response(
                PROVIDER_NAME,
                "text-compose returned non-finite instrumentBlend gain",
                None,
                None,
            ));
        }
    }
    b.piano = b.piano.clamp(0.0, 1.0);
    b.strings = b.strings.clamp(0.0, 1.0);
    b.erhu = b.erhu.clamp(0.0, 1.0);
    b.guzheng = b.guzheng.clamp(0.0, 1.0);
    b.clarinet = b.clarinet.clamp(0.0, 1.0);

    Ok(TextComposeResult {
        measures: parsed.measures,
        recommended_branch: parsed.recommended_branch,
        instrument_blend: parsed.instrument_blend,
        mood_label: parsed.mood_label.trim().to_string(),
        model: model.to_string(),
        latency_ms,
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawSongAnalysisPayload {
    overview: String,
    key_and_harmony: String,
    technical_focus: Vec<String>,
    practice_steps: Vec<String>,
    sections: Vec<SongSectionAnalysis>,
}

pub fn parse_song_analysis_json(
    raw: &str,
    piece_id: &str,
    locale: Locale,
    model: &str,
) -> Result<SongAnalysis, ProviderError> {
    let json_str = extract_json_object(raw)?;
    let mut parsed: RawSongAnalysisPayload = serde_json::from_str(&json_str).map_err(|e| {
        ProviderError::invalid_response(
            PROVIDER_NAME,
            "song analysis response did not match expected JSON schema",
            Some(e.to_string()),
            None,
        )
    })?;

    if parsed.overview.trim().is_empty()
        || parsed.key_and_harmony.trim().is_empty()
        || parsed.sections.is_empty()
        || parsed.technical_focus.is_empty()
        || parsed.practice_steps.is_empty()
    {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            "song analysis response contained empty required sections",
            None,
            None,
        ));
    }

    for sec in &mut parsed.sections {
        if sec.name.trim().is_empty() || sec.role.trim().is_empty() {
            return Err(ProviderError::invalid_response(
                PROVIDER_NAME,
                "song analysis section missing name or role",
                None,
                None,
            ));
        }
        if sec.start_measure > sec.end_measure {
            return Err(ProviderError::invalid_response(
                PROVIDER_NAME,
                format!(
                    "invalid section measure span {}..={} in '{}'",
                    sec.start_measure, sec.end_measure, sec.name
                ),
                None,
                None,
            ));
        }
        if !sec.target_energy.is_finite() {
            return Err(ProviderError::invalid_response(
                PROVIDER_NAME,
                "non-finite targetEnergy in song analysis section",
                None,
                None,
            ));
        }
        sec.target_energy = sec.target_energy.clamp(0.0, 1.0);
    }

    Ok(SongAnalysis {
        piece_id: piece_id.to_string(),
        locale: locale_tag(locale).to_string(),
        overview: parsed.overview.trim().to_string(),
        key_and_harmony: parsed.key_and_harmony.trim().to_string(),
        technical_focus: parsed.technical_focus,
        practice_steps: parsed.practice_steps,
        sections: parsed.sections,
        generated_by_model: model.to_string(),
        created_at: Utc::now().to_rfc3339(),
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawStoryboardPayload {
    title: String,
    style_label: String,
    bpm: f32,
    time_signature: String,
    key_tonic_pc: u8,
    is_minor: bool,
    sections: Vec<StoryboardSection>,
}

pub fn parse_storyboard_plan_json(raw: &str, model: &str) -> Result<StoryboardPlan, ProviderError> {
    let json_str = extract_json_object(raw)?;
    let mut parsed: RawStoryboardPayload = serde_json::from_str(&json_str).map_err(|e| {
        ProviderError::invalid_response(
            PROVIDER_NAME,
            "storyboard response did not match StoryboardPlan JSON schema",
            Some(e.to_string()),
            None,
        )
    })?;

    if parsed.title.trim().is_empty()
        || parsed.style_label.trim().is_empty()
        || parsed.time_signature.trim().is_empty()
        || parsed.sections.is_empty()
    {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            "storyboard missing title, styleLabel, timeSignature, or sections",
            None,
            None,
        ));
    }
    if !parsed.bpm.is_finite() || parsed.bpm < 20.0 || parsed.bpm > 300.0 {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            format!("storyboard BPM {} out of valid range 20..=300", parsed.bpm),
            None,
            None,
        ));
    }
    if parsed.key_tonic_pc >= 12 {
        return Err(ProviderError::invalid_response(
            PROVIDER_NAME,
            format!("storyboard keyTonicPc {} out of range 0..12", parsed.key_tonic_pc),
            None,
            None,
        ));
    }
    for sec in &mut parsed.sections {
        if sec.name.trim().is_empty()
            || sec.bars == 0
            || sec.instruments.is_empty()
            || sec.chord_progression.is_empty()
        {
            return Err(ProviderError::invalid_response(
                PROVIDER_NAME,
                format!("storyboard section '{}' is incomplete", sec.name),
                None,
                None,
            ));
        }
        if !sec.energy.is_finite() {
            return Err(ProviderError::invalid_response(
                PROVIDER_NAME,
                "storyboard section has non-finite energy",
                None,
                None,
            ));
        }
        sec.energy = sec.energy.clamp(0.0, 1.0);
    }

    Ok(StoryboardPlan {
        title: parsed.title.trim().to_string(),
        style_label: parsed.style_label.trim().to_string(),
        bpm: parsed.bpm,
        time_signature: parsed.time_signature.trim().to_string(),
        key_tonic_pc: parsed.key_tonic_pc,
        is_minor: parsed.is_minor,
        sections: parsed.sections,
        generated_by_model: model.to_string(),
    })
}

fn summarize_measure_compact(m: &MeasureScore) -> String {
    let chords: Vec<String> = m
        .chords
        .iter()
        .map(|c| {
            format!(
                "@b{:.1}:{}(pc{},{})",
                c.beat, c.chord.roman, c.chord.root_rel_pc, c.chord.quality
            )
        })
        .collect();
    let melody: Vec<String> = m
        .melody
        .iter()
        .take(12)
        .map(|n| {
            if let Some(ov) = n.midi_override {
                format!("@b{:.1}:m{}", n.beat, ov)
            } else {
                format!("@b{:.1}:r{}", n.beat, n.rel_semitone)
            }
        })
        .collect();
    format!(
        "m{} [{}] bpb={:.1} chords=[{}] melody=[{}]",
        m.measure_index,
        m.section_name,
        m.beats_per_measure,
        chords.join(" "),
        melody.join(" ")
    )
}

fn summarize_piece_for_analysis(piece: &ConcertPiece) -> String {
    let mut lines = Vec::with_capacity(piece.measures.len().min(64));
    for m in piece.measures.iter().take(64) {
        let chords: Vec<String> = m
            .chords
            .iter()
            .map(|c| {
                if c.chord.roman.is_empty() {
                    format!("pc{}:{}", c.chord.root_rel_pc, c.chord.quality)
                } else {
                    format!("{}({})", c.chord.roman, c.chord.quality)
                }
            })
            .collect();
        lines.push(format!(
            "m{} [{}]: chords=[{}], melody_notes={}, rubato={:.2}",
            m.measure_index,
            m.section_name,
            chords.join(", "),
            m.melody.len(),
            m.rubato_factor
        ));
    }
    if piece.measures.len() > 64 {
        lines.push(format!("... ({} total measures)", piece.measures.len()));
    }
    lines.join("\n")
}

fn summarize_humming(h: &HummingTranscription) -> String {
    let notes_preview: Vec<String> = h
        .notes
        .iter()
        .take(48)
        .map(|n| {
            format!(
                "({:.2}s..{:.2}s midi={} vel={})",
                n.start_sec, n.end_sec, n.midi, n.velocity
            )
        })
        .collect();
    format!(
        "duration={:.2}s, bpm={:.1}, tonic_pc={}, minor={}, total_notes={}, notes=[{}]",
        h.duration_sec,
        h.estimated_bpm,
        h.key_tonic_pc,
        h.is_minor,
        h.notes.len(),
        notes_preview.join(", ")
    )
}

fn summarize_style(s: &StyleFingerprint) -> String {
    let transitions: Vec<String> = s
        .harmonic_transitions
        .iter()
        .take(12)
        .map(|(k, v)| format!("{k}:{v:.2}"))
        .collect();
    format!(
        "name='{}', avg_bpm={:.1}, polyphony={:.2}, syncopation={:.2}, left_reg={:?}, right_reg={:?}, transitions=[{}], summary='{}'",
        s.name,
        s.avg_bpm,
        s.polyphony_density,
        s.syncopation_index,
        s.left_register,
        s.right_register,
        transitions.join(", "),
        s.summary
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn sample_measure() -> MeasureScore {
        MeasureScore {
            measure_index: 0,
            section_name: "Verse".to_string(),
            beats_per_measure: 4.0,
            rubato_factor: 1.0,
            causal_note: String::new(),
            chords: vec![],
            melody: vec![],
        }
    }

    #[tokio::test]
    async fn disabled_or_empty_endpoint_fails_fast_with_not_configured() {
        let disabled = OpenAiLlmProvider::new(LlmConfig {
            mode: LlmMode::Disabled,
            endpoint: "http://127.0.0.1:11434/v1".to_string(),
            model: "m".to_string(),
            ..Default::default()
        });
        assert_eq!(disabled.probe().await.unwrap_err().error_code(), "PROVIDER_NOT_CONFIGURED");

        let empty = OpenAiLlmProvider::new(LlmConfig::default());
        assert_eq!(empty.probe().await.unwrap_err().error_code(), "PROVIDER_NOT_CONFIGURED");

        let no_model = OpenAiLlmProvider::new(LlmConfig {
            mode: LlmMode::OpenaiCompatible,
            endpoint: "http://127.0.0.1:11434/v1".to_string(),
            model: String::new(),
            ..Default::default()
        });
        let err = no_model
            .generate_measure_branches(&BranchRequest {
                piece_id: "p1".to_string(),
                piece_title: "Test".to_string(),
                home_tonic_pc: 0,
                is_minor_mode: false,
                base_bpm: 80.0,
                current_measure: sample_measure(),
                next_measure: None,
                locale: Locale::EnUs,
                style_hint: None,
            })
            .await
            .unwrap_err();
        assert_eq!(err.error_code(), "PROVIDER_NOT_CONFIGURED");
    }

    #[test]
    fn parses_7_branch_json_and_rejects_incomplete_branches() {
        let mut branches_obj = serde_json::Map::new();
        for kind in [
            "sparse",
            "standard",
            "virtuoso",
            "dark_minor",
            "jazz",
            "baroque",
            "vamp_improv",
        ] {
            branches_obj.insert(
                kind.to_string(),
                serde_json::json!({
                    "chordSymbol": "Cmaj7",
                    "harmonyNote": "tonic anchor",
                    "leftEvents": [{
                        "beat": 0.0,
                        "notes": [48, 55],
                        "velocities": [62, 64],
                        "durationBeats": 2.0,
                        "arpeggioSpreadMs": 20.0,
                        "pedalDepth": 0.75
                    }],
                    "rightEvents": [{
                        "beat": 0.0,
                        "notes": [64, 67],
                        "velocities": [78, 80],
                        "durationBeats": 1.0,
                        "articulation": "legato",
                        "ornamentNotes": []
                    }],
                    "orchestraHints": {
                        "stringsGain": 0.2,
                        "erhuGain": 0.0,
                        "guzhengGain": 0.0,
                        "clarinetGain": 0.1
                    }
                }),
            );
        }
        let wrapped = format!(
            "<think>checking harmony</think>\n```json\n{}\n```",
            serde_json::json!({ "branches": branches_obj })
        );
        let parsed = parse_branch_generation_json(&wrapped, "test-model", 42.5).unwrap();
        assert_eq!(parsed.branches.len(), 7);
        assert_eq!(parsed.model, "test-model");

        // Removing one branch must fail fast with PROVIDER_INVALID_RESPONSE.
        branches_obj.remove("jazz");
        let incomplete = serde_json::json!({ "branches": branches_obj }).to_string();
        let err = parse_branch_generation_json(&incomplete, "test-model", 10.0).unwrap_err();
        assert_eq!(err.error_code(), "PROVIDER_INVALID_RESPONSE");
    }

    #[test]
    fn parses_text_compose_song_analysis_and_storyboard_json() {
        let compose_raw = r#"{
            "moodLabel": "focused_lyrical",
            "recommendedBranch": "standard",
            "instrumentBlend": { "piano": 0.9, "strings": 0.3, "erhu": 0.0, "guzheng": 0.0, "clarinet": 0.2 },
            "measures": [{
                "measureIndex": 0,
                "sectionName": "Phrase A",
                "beatsPerMeasure": 4.0,
                "rubatoFactor": 1.0,
                "causalNote": "I -> V",
                "chords": [{
                    "beat": 0.0,
                    "duration": 4.0,
                    "chord": { "rootRelPc": 0, "quality": "maj7", "roman": "Imaj7", "isBorrowed": false, "tension": 0.2, "tensionPhase": "home" }
                }],
                "melody": [{ "beat": 0.0, "duration": 1.0, "relSemitone": 4, "velocity": 76 }]
            }]
        }"#;
        let composed = parse_text_compose_json(compose_raw, 12, "m1", 25.0).unwrap();
        assert_eq!(composed.measures[0].measure_index, 12);
        assert_eq!(composed.recommended_branch, BranchKind::Standard);

        let analysis_raw = r#"{
            "overview": "A minor 4/4 binary form",
            "keyAndHarmony": "A natural minor with V7 cadence",
            "technicalFocus": ["Even 16th-note finger independence"],
            "practiceSteps": ["Hands separate at 60 BPM"],
            "sections": [{
                "name": "Intro",
                "startMeasure": 0,
                "endMeasure": 3,
                "role": "intro",
                "harmonicSummary": "i - iv - V",
                "rhythmDifficulty": "moderate",
                "expressionTips": "half-pedal on beat 1",
                "targetEnergy": 0.4
            }]
        }"#;
        let analysis = parse_song_analysis_json(analysis_raw, "p1", Locale::EnUs, "m1").unwrap();
        assert_eq!(analysis.locale, "en-US");
        assert_eq!(analysis.sections.len(), 1);

        let storyboard_raw = r#"{
            "title": "Rainy Nocturne",
            "styleLabel": "chamber_ballad",
            "bpm": 86.0,
            "timeSignature": "4/4",
            "keyTonicPc": 2,
            "isMinor": true,
            "sections": [{
                "name": "Opening",
                "role": "intro",
                "bars": 4,
                "energy": 0.35,
                "branch": "sparse",
                "instruments": ["piano", "clarinet"],
                "chordProgression": ["Dm9", "Gm7"],
                "arrangementNote": "Light open 5ths in bass"
            }]
        }"#;
        let sb = parse_storyboard_plan_json(storyboard_raw, "m1").unwrap();
        assert_eq!(sb.sections.len(), 1);
        assert_eq!(sb.key_tonic_pc, 2);
    }

    #[tokio::test]
    async fn probe_hits_local_http_server_and_fails_on_invalid_json() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // Serve 1 valid /models response, then 1 invalid non-JSON response.
            for idx in 0..2 {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let body = if idx == 0 {
                    r#"{"object":"list","data":[{"id":"test-model-a"},{"id":"test-model-b"}]}"#
                } else {
                    "<html>not json</html>"
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                sock.write_all(resp.as_bytes()).await.unwrap();
            }
        });

        let provider = OpenAiLlmProvider::new(LlmConfig {
            mode: LlmMode::OpenaiCompatible,
            endpoint: format!("http://{addr}/v1"),
            model: "test-model-a".to_string(),
            timeout_ms: 5000,
            ..Default::default()
        });

        let ok_res = provider.probe().await.unwrap();
        assert!(ok_res.reachable);
        assert_eq!(ok_res.models, vec!["test-model-a", "test-model-b"]);

        let bad_res = provider.probe().await.unwrap_err();
        assert_eq!(bad_res.error_code(), "PROVIDER_INVALID_RESPONSE");

        server.await.unwrap();
    }

    #[tokio::test]
    async fn chat_completion_endpoints_validate_auth_and_fail_fast_when_unreachable() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let n = sock.read(&mut buf).await.unwrap();
            let req_text = String::from_utf8_lossy(&buf[..n]).to_string();
            assert!(req_text.to_ascii_lowercase().contains("authorization: bearer unit-secret"));

            let content = serde_json::json!({
                "moodLabel": "steady_pulse",
                "recommendedBranch": "baroque",
                "instrumentBlend": { "piano": 1.0, "strings": 0.15, "erhu": 0.0, "guzheng": 0.0, "clarinet": 0.0 },
                "measures": [{
                    "measureIndex": 0,
                    "sectionName": "Motif",
                    "beatsPerMeasure": 4.0,
                    "rubatoFactor": 1.0,
                    "causalNote": "I -> IV",
                    "chords": [{
                        "beat": 0.0,
                        "duration": 4.0,
                        "chord": { "rootRelPc": 0, "quality": "maj", "roman": "I", "isBorrowed": false, "tension": 0.1, "tensionPhase": "home" }
                    }],
                    "melody": [{ "beat": 0.0, "duration": 1.0, "relSemitone": 0, "velocity": 72 }]
                }]
            })
            .to_string();
            let envelope = serde_json::json!({
                "choices": [{
                    "message": { "role": "assistant", "content": content }
                }]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                envelope.len(),
                envelope
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        });

        let provider = OpenAiLlmProvider::new(LlmConfig {
            mode: LlmMode::OpenaiCompatible,
            endpoint: format!("http://{addr}/v1"),
            model: "test-model-a".to_string(),
            api_key: "unit-secret".to_string(),
            timeout_ms: 5000,
            ..Default::default()
        });

        let composed = provider
            .compose_from_text(&TextComposeRequest {
                text: "flowing baroque motif".to_string(),
                piece_id: None,
                home_tonic_pc: 0,
                is_minor_mode: false,
                base_bpm: 90.0,
                measure_count: 1,
                starting_measure_index: 4,
                recent_measures: vec![],
                locale: Locale::EnUs,
            })
            .await
            .unwrap();
        assert_eq!(composed.recommended_branch, BranchKind::Baroque);
        assert_eq!(composed.measures[0].measure_index, 4);

        server.await.unwrap();

        // Server is now closed -> calling again must fail fast with PROVIDER_UNAVAILABLE.
        let unreachable_err = provider.probe().await.unwrap_err();
        assert_eq!(unreachable_err.error_code(), "PROVIDER_UNAVAILABLE");
    }

    #[tokio::test]
    async fn compact_branch_expansion_disable_thinking_and_body_timeout() {
        // 1. Verify compact branch format parses and expands cleanly to 7 MeasureBranches.
        let compact_raw = serde_json::json!({
            "branches": {
                "sparse":      { "c": "C",     "L": [48, 55],         "R": [64, 67],             "o": [0.1, 0.0, 0.0, 0.0] },
                "standard":    { "c": "Cmaj7", "L": [48, 55, 59],     "R": [64, 67, 71],         "o": [0.2, 0.0, 0.0, 0.0] },
                "virtuoso":    { "c": "Cmaj9", "L": [36, 48, 55, 62], "R": [64, 67, 72, 74, 79], "o": [0.4, 0.0, 0.2, 0.0] },
                "dark_minor":  { "c": "Cm6",   "L": [48, 55, 57],     "R": [63, 67, 72],         "o": [0.3, 0.2, 0.0, 0.0] },
                "jazz":        { "c": "Cmaj13","L": [48, 52, 59, 64], "R": [69, 71, 74, 76],     "o": [0.0, 0.0, 0.0, 0.3] },
                "baroque":     { "c": "C",     "L": [48, 52, 55],     "R": [64, 62, 60, 64],     "o": [0.1, 0.0, 0.0, 0.0] },
                "vamp_improv": { "c": "Csus2", "L": [48, 55, 62],     "R": [67, 69, 72],         "o": [0.0, 0.0, 0.3] }
            }
        })
        .to_string();
        let parsed = parse_branch_generation_json(&compact_raw, "compact-model", 18.0).unwrap();
        assert_eq!(parsed.branches.len(), 7);
        assert_eq!(parsed.branches[&BranchKind::Jazz].chord_symbol, "Cmaj13");
        assert_eq!(parsed.branches[&BranchKind::Virtuoso].right_events.len(), 5);
        assert!((parsed.branches[&BranchKind::Jazz].orchestra_hints.clarinet_gain - 0.3).abs() < 1e-6);
        assert!((parsed.branches[&BranchKind::VampImprov].orchestra_hints.guzheng_gain - 0.3).abs() < 1e-6);
        assert_eq!(parsed.branches[&BranchKind::VampImprov].orchestra_hints.clarinet_gain, 0.0);

        // 2. Verify disable_thinking sends chat_template_kwargs + tool_choice + max_tokens=960,
        //    and verify body-read timeout maps cleanly to timeout message.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // Req 1: capture outgoing JSON payload and return compact branches
            let (mut s1, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let n = s1.read(&mut buf).await.unwrap();
            let req_text = String::from_utf8_lossy(&buf[..n]).to_string();
            let body_pos = req_text.find("\r\n\r\n").unwrap() + 4;
            let req_json: Value = serde_json::from_str(&req_text[body_pos..]).unwrap();
            assert_eq!(req_json["max_tokens"], 960);
            assert_eq!(req_json["tool_choice"], "none");
            assert_eq!(req_json["chat_template_kwargs"]["enable_thinking"], false);

            let envelope = serde_json::json!({
                "choices": [{ "message": { "role": "assistant", "content": compact_raw } }]
            })
            .to_string();
            let resp1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                envelope.len(),
                envelope
            );
            s1.write_all(resp1.as_bytes()).await.unwrap();

            // Req 2: send partial HTTP headers with Content-Length > delivered bytes and stall to trigger body-read timeout.
            let (mut s2, _) = listener.accept().await.unwrap();
            let _ = s2.read(&mut buf).await;
            let partial = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 5000\r\n\r\n{\"choices\":";
            s2.write_all(partial.as_bytes()).await.unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
        });

        let provider = OpenAiLlmProvider::new(LlmConfig {
            mode: LlmMode::OpenaiCompatible,
            endpoint: format!("http://{addr}/v1"),
            model: "test-model-a".to_string(),
            timeout_ms: 1000,
            disable_thinking: true,
            ..Default::default()
        });

        let branch_res = provider
            .generate_measure_branches(&BranchRequest {
                piece_id: "p1".to_string(),
                piece_title: "Test".to_string(),
                home_tonic_pc: 0,
                is_minor_mode: false,
                base_bpm: 80.0,
                current_measure: sample_measure(),
                next_measure: None,
                locale: Locale::EnUs,
                style_hint: None,
            })
            .await
            .unwrap();
        assert_eq!(branch_res.branches.len(), 7);

        let timeout_err = provider.probe().await.unwrap_err();
        assert_eq!(timeout_err.error_code(), "PROVIDER_UNAVAILABLE");
        assert!(
            timeout_err.to_string().contains("timed out"),
            "expected timeout message, got: {timeout_err}"
        );

        server.await.unwrap();
    }
}
