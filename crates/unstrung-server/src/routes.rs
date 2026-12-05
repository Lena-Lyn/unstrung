use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Path, Query, Request, State};
use axum::http::header::{CONTENT_DISPOSITION, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use unstrung_audio::{
    AudioControlCommand, DEFAULT_EXPORT_SAMPLE_RATE, DEFAULT_EXPORT_TAIL_SECS, EncodedAudioOutput,
    TimedAudioCommand, parse_export_format, render_timed_events_to_audio,
};
use unstrung_conductor::{
    TimedSynthCommand, action_sequence_to_synth_timeline, synthesize_piece_timeline,
};
use unstrung_protocol::{
    ActionSequence, AudioDevicesResponse, AudioEngineStatus, BranchGenerationResult, ConcertPiece,
    Difficulty, GpuWorkerCapabilities, HardwareInputStatus, HummingTranscription, LlmMode,
    LlmProbeResult, Locale, UnstrungActFile, UnstrungConfig, MarwWeights, PieceSource, PieceSummary,
    SongAnalysis, SoundBankStatus, StoryboardResult, StyleFingerprint, VocalSynthRequest,
    VocalSynthResponse, WeightSnapshotMeta,
};
use unstrung_providers::{
    AudioSeparationResult, BranchRequest, CalibrateRequest, DpoRequest, DpoTrajectory,
    OpenAiLlmProvider, PieceMetaPatch, PieceVersionInfo, ProviderError, RepertoireFilter,
    StoryboardRequest, TextComposeRequest, TextComposeResult, parse_locale_str,
    preserve_redacted_secrets,
};
use unstrung_theory::{
    apply_style_to_storyboard, export_action_sequence_to_midi, extract_style_fingerprint,
    parse_midi_to_piece, project_to_legal_harmony,
};
use serde::{Deserialize, Serialize};
use tower_http::cors::CorsLayer;
use tower_http::services::{ServeDir, ServeFile};
use tower_http::trace::TraceLayer;
use uuid::Uuid;

use crate::error::ServerError;
use crate::runtime::{UnstrungRuntime, monotonic_ms, synth_to_audio_command};
use crate::ws::ws_handler;

const MAX_UPLOAD_BYTES: usize = 128 * 1024 * 1024;

pub(crate) fn build_router(runtime: UnstrungRuntime, web_dist_dir: Option<PathBuf>) -> Router {
    let api_router = Router::new()
        .route("/ws", get(ws_handler))
        // System & Config
        .route("/api/v1/health", get(get_health))
        .route("/api/v1/config", get(get_config).put(put_config))
        .route("/api/v1/audio/devices", get(get_audio_devices))
        .route("/api/v1/audio/device", post(post_audio_device))
        .route("/api/v1/soundbanks", get(get_soundbanks))
        .route("/api/v1/soundbanks/reload", post(post_reload_soundbanks))
        // Hardware Analog Input Bus
        .route("/api/v1/hardware/inputs", get(get_hardware_inputs))
        .route("/api/v1/hardware/rescan", post(post_hardware_rescan))
        // Repertoire & Versions & Song Analysis
        .route(
            "/api/v1/repertoire",
            get(list_repertoire).post(import_piece_json),
        )
        .route(
            "/api/v1/repertoire/import-midi",
            post(import_midi).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route(
            "/api/v1/repertoire/{id}",
            get(get_piece).patch(patch_piece_meta).delete(delete_piece),
        )
        .route(
            "/api/v1/repertoire/{id}/export-audio",
            get(export_repertoire_audio),
        )
        .route(
            "/api/v1/repertoire/{id}/versions",
            get(list_piece_versions).post(handle_piece_version_action),
        )
        .route(
            "/api/v1/repertoire/{id}/analysis",
            get(get_song_analysis).post(generate_song_analysis),
        )
        // Action Sequence Recording
        .route("/api/v1/recording", get(get_recording))
        .route("/api/v1/recording/export-midi", get(export_recording_midi))
        .route("/api/v1/recording/export-audio", get(export_recording_audio))
        .route("/api/v1/recording/import", post(import_recording))
        .route(
            "/api/v1/recording/unstrung-act",
            get(get_recording_unstrung_act).post(import_recording_unstrung_act),
        )
        // System 1 LLM, Humming & Storyboard
        .route("/api/v1/llm/probe", post(probe_llm))
        .route("/api/v1/llm/branches", post(generate_branches))
        .route("/api/v1/llm/text-compose", post(compose_from_text))
        .route(
            "/api/v1/humming/transcribe",
            post(transcribe_humming).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route("/api/v1/storyboard/generate", post(generate_storyboard))
        // GPU Worker, Audio Separation, Styles & Vocal
        .route("/api/v1/gpu-worker/capabilities", get(get_gpu_capabilities))
        .route(
            "/api/v1/audio/import-separate",
            post(import_separate_audio).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route("/api/v1/styles", get(list_styles))
        .route(
            "/api/v1/styles/learn-midi",
            post(learn_midi_style).layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES)),
        )
        .route("/api/v1/styles/{id}", delete(delete_style))
        .route("/api/v1/vocal/synthesize", post(synthesize_vocal))
        // Personal MARW Weights
        .route("/api/v1/profiles", get(list_profiles))
        .route("/api/v1/profiles/calibrate", post(calibrate_profile))
        .route("/api/v1/profiles/dpo", post(dpo_update_profile))
        .route("/api/v1/profiles/rollback", post(rollback_profile))
        .with_state(runtime);

    let router = if let Some(dist) = web_dist_dir.filter(|p| p.exists() && p.is_dir()) {
        let index_file = dist.join("index.html");
        let service = ServeDir::new(&dist).not_found_service(ServeFile::new(index_file));
        api_router.fallback_service(service)
    } else {
        api_router
    };

    router
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
}

/* ===========================
 * System & Config Handlers
 * =========================== */

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct HealthResponse {
    ok: bool,
    version: String,
    locale: Locale,
    active_piece_id: Option<String>,
    llm_configured: bool,
    gpu_worker_configured: bool,
    audio: AudioEngineStatus,
}

async fn get_health(State(runtime): State<UnstrungRuntime>) -> Json<HealthResponse> {
    let active_piece_id = {
        let pid = runtime.conductor().lock().piece_id().trim().to_string();
        if pid.is_empty() { None } else { Some(pid) }
    };
    Json(HealthResponse {
        ok: true,
        version: runtime.version().to_string(),
        locale: runtime.locale(),
        active_piece_id,
        llm_configured: runtime.llm_provider().is_configured(),
        gpu_worker_configured: runtime.gpu_client().is_configured(),
        audio: runtime.audio().status(),
    })
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ConfigEnvelope {
    config: UnstrungConfig,
    loaded_paths: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    user_config_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    save_target_path: Option<String>,
}

fn build_config_envelope(runtime: &UnstrungRuntime, config: &UnstrungConfig) -> ConfigEnvelope {
    ConfigEnvelope {
        config: config.redacted(),
        loaded_paths: runtime
            .loaded_paths()
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect(),
        user_config_path: runtime
            .user_config_path()
            .map(|p| p.to_string_lossy().into_owned()),
        save_target_path: runtime
            .save_target_path()
            .map(|p| p.to_string_lossy().into_owned()),
    }
}

async fn get_config(State(runtime): State<UnstrungRuntime>) -> Json<ConfigEnvelope> {
    let cfg = runtime.config_snapshot();
    Json(build_config_envelope(&runtime, &cfg))
}

async fn put_config(
    State(runtime): State<UnstrungRuntime>,
    Json(next): Json<UnstrungConfig>,
) -> Result<Json<ConfigEnvelope>, ServerError> {
    let applied = runtime.apply_updated_config(next)?;
    Ok(Json(build_config_envelope(&runtime, &applied)))
}

async fn get_audio_devices(State(runtime): State<UnstrungRuntime>) -> Json<AudioDevicesResponse> {
    Json(runtime.audio().list_devices())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SelectAudioDeviceRequest {
    output_device: Option<String>,
    input_device: Option<String>,
    sample_rate: Option<u32>,
    buffer_frames: Option<u32>,
}

async fn post_audio_device(
    State(runtime): State<UnstrungRuntime>,
    Json(req): Json<SelectAudioDeviceRequest>,
) -> Result<Json<AudioEngineStatus>, ServerError> {
    let status = runtime.audio().switch_devices(
        req.output_device.clone(),
        req.input_device.clone(),
        req.sample_rate,
        req.buffer_frames,
    )?;
    runtime.sync_live_audio_config(
        req.output_device,
        req.input_device,
        status.sample_rate,
        status.buffer_frames,
    );
    Ok(Json(status))
}

async fn get_soundbanks(State(runtime): State<UnstrungRuntime>) -> Json<Vec<SoundBankStatus>> {
    Json(runtime.audio().status().soundbanks)
}

async fn post_reload_soundbanks(State(runtime): State<UnstrungRuntime>) -> Json<Vec<SoundBankStatus>> {
    let cfg = runtime.config_snapshot();
    let statuses = runtime
        .audio()
        .reload_soundbanks(&cfg.soundbanks, cfg.audio.mlock_samples);
    let categories = runtime.audio().channel_categories();
    runtime.conductor().lock().set_channel_categories(categories);
    runtime.broadcast_status();
    Json(statuses)
}

async fn get_hardware_inputs(State(runtime): State<UnstrungRuntime>) -> Json<HardwareInputStatus> {
    Json(runtime.hardware().snapshot_status())
}

async fn post_hardware_rescan(State(runtime): State<UnstrungRuntime>) -> Json<HardwareInputStatus> {
    let status = runtime.hardware().rescan();
    runtime
        .hardware()
        .maybe_broadcast_status(runtime.ws_sender(), monotonic_ms(), true);
    Json(status)
}

/* ===========================
 * Repertoire, Versions & Analysis
 * =========================== */

#[derive(Deserialize, Default)]
#[serde(default)]
struct RepertoireQuery {
    q: Option<String>,
    tag: Option<String>,
    difficulty: Option<String>,
    #[serde(alias = "tonicPc", alias = "tonic_pc")]
    key: Option<String>,
    favorite: Option<String>,
    source: Option<String>,
}

fn parse_repertoire_query(q: RepertoireQuery) -> Result<RepertoireFilter, ServerError> {
    let clean = |v: Option<String>| -> Option<String> {
        v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
    };
    let difficulty = match clean(q.difficulty) {
        Some(raw) => Some(
            serde_json::from_value::<Difficulty>(serde_json::Value::String(raw.clone())).map_err(
                |_| {
                    ServerError::bad_request(
                        "INVALID_FILTER",
                        format!("invalid difficulty filter '{raw}'"),
                        None,
                        None,
                    )
                },
            )?,
        ),
        None => None,
    };
    let source = match clean(q.source) {
        Some(raw) => Some(
            serde_json::from_value::<PieceSource>(serde_json::Value::String(raw.clone())).map_err(
                |_| {
                    ServerError::bad_request(
                        "INVALID_FILTER",
                        format!("invalid source filter '{raw}'"),
                        None,
                        None,
                    )
                },
            )?,
        ),
        None => None,
    };
    let tonic_pc = match clean(q.key) {
        Some(raw) => {
            let pc = raw.parse::<u8>().map_err(|_| {
                ServerError::bad_request(
                    "INVALID_FILTER",
                    format!("invalid key tonic_pc '{raw}'"),
                    None,
                    None,
                )
            })?;
            if pc >= 12 {
                return Err(ServerError::bad_request(
                    "INVALID_FILTER",
                    "key tonic_pc must be within 0..=11",
                    None,
                    None,
                ));
            }
            Some(pc)
        }
        None => None,
    };
    let favorite = match clean(q.favorite) {
        Some(raw) => match raw.to_ascii_lowercase().as_str() {
            "true" | "1" => Some(true),
            "false" | "0" => Some(false),
            _ => {
                return Err(ServerError::bad_request(
                    "INVALID_FILTER",
                    format!("invalid favorite boolean '{raw}'"),
                    None,
                    None,
                ));
            }
        },
        None => None,
    };

    Ok(RepertoireFilter {
        q: clean(q.q),
        tag: clean(q.tag),
        difficulty,
        tonic_pc,
        favorite,
        source,
    })
}

async fn list_repertoire(
    State(runtime): State<UnstrungRuntime>,
    Query(query): Query<RepertoireQuery>,
) -> Result<Json<Vec<PieceSummary>>, ServerError> {
    let filter = parse_repertoire_query(query)?;
    let list = runtime.store().list_pieces(&filter)?;
    Ok(Json(list))
}

async fn get_piece(
    State(runtime): State<UnstrungRuntime>,
    Path(id): Path<String>,
) -> Result<Json<ConcertPiece>, ServerError> {
    let piece = runtime.store().get_piece(&id)?;
    Ok(Json(piece))
}

async fn import_piece_json(
    State(runtime): State<UnstrungRuntime>,
    Json(mut piece): Json<ConcertPiece>,
) -> Result<(StatusCode, Json<ConcertPiece>), ServerError> {
    if piece.id.trim().is_empty() {
        piece.id = format!("piece-{}", short_uuid());
    }
    runtime.store().upsert_piece(&piece)?;
    Ok((StatusCode::CREATED, Json(piece)))
}

async fn import_midi(
    State(runtime): State<UnstrungRuntime>,
    mut multipart: Multipart,
) -> Result<(StatusCode, Json<ConcertPiece>), ServerError> {
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut filename: Option<String> = None;
    let mut title_override: Option<String> = None;

    while let Some(field) = multipart.next_field().await.map_err(|e| {
        ServerError::bad_request("MULTIPART_ERROR", "invalid multipart form", Some(e.to_string()), None)
    })? {
        match field.name() {
            Some("file") => {
                filename = field.file_name().map(str::to_string);
                let data = field.bytes().await.map_err(|e| {
                    ServerError::bad_request("MULTIPART_ERROR", "failed reading MIDI file bytes", Some(e.to_string()), None)
                })?;
                file_bytes = Some(data.to_vec());
            }
            Some("title") => {
                let text = field.text().await.unwrap_or_default();
                let trimmed = text.trim().to_string();
                if !trimmed.is_empty() {
                    title_override = Some(trimmed);
                }
            }
            _ => {}
        }
    }

    let bytes = file_bytes.filter(|b| !b.is_empty()).ok_or_else(|| {
        ServerError::bad_request(
            "MISSING_FILE",
            "MIDI upload requires a non-empty 'file' field",
            None,
            Some("Attach a valid .mid Standard MIDI File.".to_string()),
        )
    })?;

    let derived_title = title_override.unwrap_or_else(|| {
        filename
            .as_deref()
            .and_then(|n| std::path::Path::new(n).file_stem().and_then(|s| s.to_str()))
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("Imported MIDI")
            .to_string()
    });
    let id = format!("midi-{}", short_uuid());
    let mut piece = parse_midi_to_piece(&bytes, &id, &derived_title)?;
    piece.source = PieceSource::MidiImport;
    runtime.store().upsert_piece(&piece)?;
    Ok((StatusCode::CREATED, Json(piece)))
}

async fn patch_piece_meta(
    State(runtime): State<UnstrungRuntime>,
    Path(id): Path<String>,
    Json(patch): Json<PieceMetaPatch>,
) -> Result<Json<ConcertPiece>, ServerError> {
    let updated = runtime.store().update_piece_meta(&id, &patch)?;
    Ok(Json(updated))
}

async fn delete_piece(
    State(runtime): State<UnstrungRuntime>,
    Path(id): Path<String>,
) -> Result<StatusCode, ServerError> {
    runtime.store().delete_piece(&id)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn list_piece_versions(
    State(runtime): State<UnstrungRuntime>,
    Path(id): Path<String>,
) -> Result<Json<Vec<PieceVersionInfo>>, ServerError> {
    let versions = runtime.store().list_piece_versions(&id)?;
    Ok(Json(versions))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PieceVersionActionRequest {
    action: String,
    label: Option<String>,
    #[serde(alias = "version_id")]
    version_id: Option<String>,
}

async fn handle_piece_version_action(
    State(runtime): State<UnstrungRuntime>,
    Path(id): Path<String>,
    Json(req): Json<PieceVersionActionRequest>,
) -> Result<Response, ServerError> {
    match req.action.trim().to_ascii_lowercase().as_str() {
        "save" => {
            let piece = runtime.store().get_piece(&id)?;
            let label = req.label.unwrap_or_else(|| "Snapshot".to_string());
            let info = runtime.store().save_piece_version(&id, &label, &piece)?;
            Ok(Json(info).into_response())
        }
        "restore" => {
            let vid = req
                .version_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ServerError::bad_request(
                        "MISSING_VERSION_ID",
                        "restore action requires versionId",
                        None,
                        None,
                    )
                })?;
            let restored = runtime.store().restore_piece_version(&id, vid)?;
            let output = {
                let mut cond = runtime.conductor().lock();
                if cond.piece_id() == restored.id {
                    Some(cond.load_piece(restored.clone()))
                } else {
                    None
                }
            };
            if let Some(out) = output {
                runtime.apply_conductor_output(out);
            }
            Ok(Json(restored).into_response())
        }
        other => Err(ServerError::bad_request(
            "INVALID_VERSION_ACTION",
            format!("unsupported version action '{other}'"),
            None,
            Some("Expected 'save' or 'restore'.".to_string()),
        )),
    }
}

#[derive(Deserialize, Default)]
struct AnalysisQuery {
    locale: Option<String>,
}

async fn get_song_analysis(
    State(runtime): State<UnstrungRuntime>,
    Path(id): Path<String>,
    Query(query): Query<AnalysisQuery>,
) -> Result<Json<SongAnalysis>, ServerError> {
    let locale = match query.locale.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => parse_locale_str(raw)?,
        None => runtime.locale(),
    };
    let cached = runtime.store().get_song_analysis(&id, locale)?;
    match cached {
        Some(analysis) => Ok(Json(analysis)),
        None => Err(ServerError::Provider(ProviderError::not_found(
            "song_analysis",
            id,
        ))),
    }
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct GenerateAnalysisRequest {
    locale: Option<Locale>,
    force: bool,
}

async fn generate_song_analysis(
    State(runtime): State<UnstrungRuntime>,
    Path(id): Path<String>,
    Json(req): Json<GenerateAnalysisRequest>,
) -> Result<Json<SongAnalysis>, ServerError> {
    let locale = req.locale.unwrap_or_else(|| runtime.locale());
    if !req.force
        && let Some(cached) = runtime.store().get_song_analysis(&id, locale)?
    {
        return Ok(Json(cached));
    }
    let piece = runtime.store().get_piece(&id)?;
    let llm = runtime.llm_provider();
    let analysis = llm.analyze_song(&piece, locale).await?;
    runtime.store().save_song_analysis(&analysis)?;
    Ok(Json(analysis))
}

/* ===========================
 * Recording Handlers
 * =========================== */

#[derive(Deserialize, Default)]
#[serde(default)]
struct ExportAudioQuery {
    format: Option<String>,
}

fn synth_timeline_to_audio_commands(
    timeline: Vec<TimedSynthCommand>,
    reverb_mix: f32,
) -> Vec<TimedAudioCommand> {
    let mut audio_cmds = Vec::with_capacity(timeline.len() + 1);
    // Preserve custom user reverb mix when explicitly changed from the default (0.24);
    // otherwise keep the studio offline renderer's concert hall default (0.28).
    if reverb_mix.is_finite() && (reverb_mix - 0.24).abs() > 0.01 {
        audio_cmds.push(TimedAudioCommand {
            timestamp_ms: 0.0,
            command: AudioControlCommand::SetReverbMix(reverb_mix.clamp(0.0, 1.0)),
        });
    }
    for item in timeline {
        audio_cmds.push(TimedAudioCommand {
            timestamp_ms: item.timestamp_ms,
            command: synth_to_audio_command(item.command),
        });
    }
    audio_cmds
}

fn build_safe_ascii_stem(raw: &str, fallback: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches(|c| c == '-' || c == '_');
    if trimmed.is_empty() {
        let fb: String = fallback
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        if fb.is_empty() {
            "unstrung-audio".to_string()
        } else {
            fb
        }
    } else {
        trimmed.chars().take(64).collect()
    }
}

fn sanitize_utf8_stem(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|&c| !c.is_control() && !matches!(c, '/' | '\\' | '"' | ';'))
        .collect();
    let trimmed = cleaned.trim().trim_matches('.');
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.chars().take(80).collect()
    }
}

fn percent_encode_rfc5987(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for &b in input.as_bytes() {
        let is_attr_char = b.is_ascii_alphanumeric()
            || matches!(
                b,
                b'!' | b'#' | b'$' | b'&' | b'+' | b'-' | b'.' | b'^' | b'_' | b'`' | b'|' | b'~'
            );
        if is_attr_char {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn build_audio_download_response(
    output: EncodedAudioOutput,
    title: &str,
    fallback_stem: &str,
) -> Result<Response, ServerError> {
    let ascii_stem = build_safe_ascii_stem(title, fallback_stem);
    let utf8_stem = sanitize_utf8_stem(title, &ascii_stem);
    let ext = output.extension;
    let disposition_raw = if utf8_stem == ascii_stem {
        format!("attachment; filename=\"{ascii_stem}.{ext}\"")
    } else {
        format!(
            "attachment; filename=\"{ascii_stem}.{ext}\"; filename*=UTF-8''{}.{ext}",
            percent_encode_rfc5987(&utf8_stem)
        )
    };
    let disposition = HeaderValue::from_str(&disposition_raw).unwrap_or_else(|_| {
        HeaderValue::from_str(&format!("attachment; filename=\"{ascii_stem}.{ext}\""))
            .expect("pure ASCII filename header must be valid")
    });

    Ok((
        StatusCode::OK,
        [
            (CONTENT_TYPE, HeaderValue::from_static(output.content_type)),
            (CONTENT_DISPOSITION, disposition),
        ],
        output.bytes,
    )
        .into_response())
}

async fn export_repertoire_audio(
    State(runtime): State<UnstrungRuntime>,
    Path(id): Path<String>,
    Query(query): Query<ExportAudioQuery>,
) -> Result<Response, ServerError> {
    let format = parse_export_format(query.format.as_deref())?;
    let piece = runtime.store().get_piece(&id)?;
    let snapshot = runtime
        .conductor()
        .lock()
        .export_snapshot(&piece.id, piece.measures.len());
    let soundbanks = runtime.audio().configured_entries();
    let reverb_mix = runtime.audio().reverb_mix();
    let configured_channels: BTreeSet<u8> = soundbanks
        .iter()
        .filter(|entry| entry.channel <= 15)
        .map(|entry| entry.channel)
        .collect();

    let (synth_cmds, total_ms) =
        synthesize_piece_timeline(&piece, &snapshot, &configured_channels)?;
    let audio_cmds = synth_timeline_to_audio_commands(synth_cmds, reverb_mix);

    let rendered = tokio::task::spawn_blocking(move || {
        render_timed_events_to_audio(
            &audio_cmds,
            &soundbanks,
            total_ms,
            DEFAULT_EXPORT_SAMPLE_RATE,
            DEFAULT_EXPORT_TAIL_SECS,
            format,
        )
    })
    .await
    .map_err(|e| ServerError::io("offline repertoire audio export panicked", Some(e.to_string())))??;

    build_audio_download_response(rendered, &piece.title, &piece.id)
}

async fn export_recording_audio(
    State(runtime): State<UnstrungRuntime>,
    Query(query): Query<ExportAudioQuery>,
) -> Result<Response, ServerError> {
    let format = parse_export_format(query.format.as_deref())?;
    let (seq, blend) = {
        let cond = runtime.conductor().lock();
        (cond.recorder().snapshot(monotonic_ms()), cond.user_blend())
    };
    if seq.events.is_empty() {
        return Err(ServerError::bad_request(
            "NO_RECORDING_EVENTS",
            "当前没有可导出的演奏录音事件，请先录制或导入演奏后再试。 (No recorded performance events available for audio export.)",
            None,
            Some("请先点击录制一段演奏或导入 .unstrung-act 录音文件，再导出音频。 (Record a performance or import a .unstrung-act file first.)".to_string()),
        ));
    }

    let (synth_cmds, total_ms) = action_sequence_to_synth_timeline(&seq, &blend)?;
    let soundbanks = runtime.audio().configured_entries();
    let reverb_mix = runtime.audio().reverb_mix();
    let audio_cmds = synth_timeline_to_audio_commands(synth_cmds, reverb_mix);

    let rendered = tokio::task::spawn_blocking(move || {
        render_timed_events_to_audio(
            &audio_cmds,
            &soundbanks,
            total_ms,
            DEFAULT_EXPORT_SAMPLE_RATE,
            DEFAULT_EXPORT_TAIL_SECS,
            format,
        )
    })
    .await
    .map_err(|e| ServerError::io("offline recording audio export panicked", Some(e.to_string())))??;

    let title = if seq.title.trim().is_empty() {
        "unstrung-recording"
    } else {
        seq.title.as_str()
    };
    build_audio_download_response(rendered, title, "unstrung-recording")
}

async fn get_recording(State(runtime): State<UnstrungRuntime>) -> Json<ActionSequence> {
    let seq = runtime.conductor().lock().recorder().snapshot(monotonic_ms());
    Json(seq)
}

async fn export_recording_midi(
    State(runtime): State<UnstrungRuntime>,
) -> Result<impl IntoResponse, ServerError> {
    let seq = runtime.conductor().lock().recorder().snapshot(monotonic_ms());
    let midi_bytes = export_action_sequence_to_midi(&seq)?;
    Ok((
        StatusCode::OK,
        [
            (CONTENT_TYPE, "audio/midi"),
            (
                CONTENT_DISPOSITION,
                "attachment; filename=\"unstrung-recording.mid\"",
            ),
        ],
        midi_bytes,
    ))
}

async fn import_recording(
    State(runtime): State<UnstrungRuntime>,
    Json(seq): Json<ActionSequence>,
) -> Result<Json<ActionSequence>, ServerError> {
    runtime
        .conductor()
        .lock()
        .recorder_mut()
        .load_sequence(seq.clone())?;
    let rec_id = format!("rec-{}", short_uuid());
    let _ = runtime.store().save_recording(&rec_id, &seq);
    Ok(Json(seq))
}

async fn get_recording_unstrung_act(State(runtime): State<UnstrungRuntime>) -> Json<UnstrungActFile> {
    let act = runtime.conductor().lock().export_unstrung_act();
    Json(act)
}

async fn import_recording_unstrung_act(
    State(runtime): State<UnstrungRuntime>,
    Json(act): Json<UnstrungActFile>,
) -> Result<Json<UnstrungActFile>, ServerError> {
    if !act.bpm.is_finite() || act.bpm <= 0.0 {
        return Err(ServerError::bad_request(
            "INVALID_UNSTRUNG_ACT",
            format!("invalid UnstrungActFile bpm {}", act.bpm),
            None,
            None,
        ));
    }
    for ev in &act.sound_events {
        if !ev.timestamp_ms.is_finite() || ev.timestamp_ms < 0.0 {
            return Err(ServerError::bad_request(
                "INVALID_UNSTRUNG_ACT",
                "soundEvents contains invalid timestamp",
                None,
                None,
            ));
        }
        if ev.channel > 15 || ev.midi > 127 {
            return Err(ServerError::bad_request(
                "INVALID_UNSTRUNG_ACT",
                "soundEvents contains out-of-range channel or MIDI note",
                None,
                None,
            ));
        }
    }
    for ctrl in &act.controls {
        if !ctrl.timestamp_ms.is_finite() || ctrl.timestamp_ms < 0.0 {
            return Err(ServerError::bad_request(
                "INVALID_UNSTRUNG_ACT",
                "controls contains invalid timestamp",
                None,
                None,
            ));
        }
        if ctrl.channel > 15 {
            return Err(ServerError::bad_request(
                "INVALID_UNSTRUNG_ACT",
                "controls contains out-of-range channel",
                None,
                None,
            ));
        }
    }

    runtime.conductor().lock().import_unstrung_act(act.clone());
    Ok(Json(act))
}

/* ===========================
 * LLM, Humming & Storyboard
 * =========================== */

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct ProbeLlmRequest {
    endpoint: Option<String>,
    api_key: Option<String>,
    model: Option<String>,
}

async fn probe_llm(
    State(runtime): State<UnstrungRuntime>,
    body: Option<Json<ProbeLlmRequest>>,
) -> Result<Json<LlmProbeResult>, ServerError> {
    let provider: Arc<OpenAiLlmProvider> = match body.map(|b| b.0) {
        Some(ov)
            if ov.endpoint.as_deref().is_some_and(|s| !s.trim().is_empty())
                || ov.api_key.as_deref().is_some_and(|s| !s.trim().is_empty())
                || ov.model.as_deref().is_some_and(|s| !s.trim().is_empty()) =>
        {
            let mut cfg = runtime.config_snapshot();
            let prev_cfg = cfg.clone();
            if let Some(ep) = ov.endpoint.filter(|s| !s.trim().is_empty()) {
                cfg.llm.mode = LlmMode::OpenaiCompatible;
                cfg.llm.endpoint = ep.trim().to_string();
            }
            if let Some(key) = ov.api_key.filter(|s| !s.trim().is_empty()) {
                cfg.llm.api_key = key.trim().to_string();
            }
            if let Some(m) = ov.model.filter(|s| !s.trim().is_empty()) {
                cfg.llm.model = m.trim().to_string();
            }
            preserve_redacted_secrets(&mut cfg, &prev_cfg);
            Arc::new(OpenAiLlmProvider::new(cfg.llm))
        }
        _ => runtime.llm_provider(),
    };

    let result = provider.probe().await?;
    Ok(Json(result))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GenerateBranchesRequest {
    piece_id: String,
    measure_index: u32,
}

async fn generate_branches(
    State(runtime): State<UnstrungRuntime>,
    Json(req): Json<GenerateBranchesRequest>,
) -> Result<Json<BranchGenerationResult>, ServerError> {
    let piece = runtime.store().get_piece(&req.piece_id)?;
    let pos = piece
        .measures
        .iter()
        .position(|m| m.measure_index == req.measure_index)
        .or_else(|| {
            let idx = req.measure_index as usize;
            (idx < piece.measures.len()).then_some(idx)
        })
        .ok_or_else(|| {
            ServerError::Provider(ProviderError::not_found(
                "measure",
                format!("{}:{}", req.piece_id, req.measure_index),
            ))
        })?;

    let current_measure = piece.measures[pos].clone();
    let next_measure = piece.measures.get(pos + 1).cloned();
    let primary_chord = current_measure.chords.first().map(|c| &c.chord);

    let llm = runtime.llm_provider();
    let mut result = llm
        .generate_measure_branches(&BranchRequest {
            piece_id: piece.id.clone(),
            piece_title: piece.title.clone(),
            home_tonic_pc: piece.home_tonic_pc,
            is_minor_mode: piece.is_minor_mode,
            base_bpm: piece.base_bpm,
            current_measure: current_measure.clone(),
            next_measure,
            locale: runtime.locale(),
            style_hint: Some(piece.default_arp_style.clone()),
        })
        .await?;

    let mut repaired = 0u32;
    for branch in result.branches.values_mut() {
        repaired += project_to_legal_harmony(
            branch,
            piece.home_tonic_pc,
            piece.is_minor_mode,
            primary_chord,
        );
    }
    result.illegal_notes_repaired += repaired;

    let _ = runtime.conductor().lock().update_branch_cache(
        &piece.id,
        current_measure.measure_index,
        result.branches.clone(),
    );

    Ok(Json(result))
}

async fn compose_from_text(
    State(runtime): State<UnstrungRuntime>,
    Json(req): Json<TextComposeRequest>,
) -> Result<Json<TextComposeResult>, ServerError> {
    let llm = runtime.llm_provider();
    let res = llm.compose_from_text(&req).await?;
    Ok(Json(res))
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase", default)]
struct TranscribeCaptureJson {
    capture_id: Option<String>,
}

async fn transcribe_humming(
    State(runtime): State<UnstrungRuntime>,
    headers: HeaderMap,
    request: Request,
) -> Result<Json<HummingTranscription>, ServerError> {
    let gpu = runtime.gpu_client();
    if !gpu.is_configured() {
        return Err(ServerError::Provider(ProviderError::not_configured(
            "gpu_worker",
            "GPU worker endpoint is empty",
            "Configure [gpu_worker].endpoint in Settings.",
        )));
    }

    let is_multipart = headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("multipart/form-data"));

    let (wav_bytes, filename) = if is_multipart {
        let mut multipart = Multipart::from_request(request, &runtime).await.map_err(|e| {
            ServerError::bad_request("MULTIPART_ERROR", "invalid multipart upload", Some(e.to_string()), None)
        })?;
        let mut bytes: Option<Vec<u8>> = None;
        let mut fname = "humming.wav".to_string();
        while let Some(field) = multipart.next_field().await.map_err(|e| {
            ServerError::bad_request("MULTIPART_ERROR", "failed reading multipart field", Some(e.to_string()), None)
        })? {
            if field.name() == Some("file") {
                if let Some(name) = field.file_name().filter(|s| !s.trim().is_empty()) {
                    fname = name.to_string();
                }
                let data = field.bytes().await.map_err(|e| {
                    ServerError::bad_request("MULTIPART_ERROR", "failed reading WAV file", Some(e.to_string()), None)
                })?;
                bytes = Some(data.to_vec());
            }
        }
        let raw = bytes.filter(|b| !b.is_empty()).ok_or_else(|| {
            ServerError::bad_request(
                "MISSING_FILE",
                "humming upload requires a non-empty 'file' WAV part",
                None,
                None,
            )
        })?;
        (raw, fname)
    } else {
        let raw_body = Bytes::from_request(request, &runtime).await.map_err(|e| {
            ServerError::bad_request("INVALID_BODY", "failed reading request body", Some(e.to_string()), None)
        })?;
        let req_json: TranscribeCaptureJson = if raw_body.is_empty() {
            TranscribeCaptureJson::default()
        } else {
            serde_json::from_slice(&raw_body).map_err(|e| {
                ServerError::bad_request("INVALID_JSON", "invalid JSON body", Some(e.to_string()), None)
            })?
        };
        let (_id, wav) = runtime
            .get_humming_wav(req_json.capture_id.as_deref())
            .ok_or_else(|| {
                ServerError::bad_request(
                    "HUMMING_CAPTURE_MISSING",
                    "No captured humming recording found for transcription.",
                    None,
                    Some("Record a 4-16s humming phrase or upload a WAV file.".to_string()),
                )
            })?;
        (wav, "humming.wav".to_string())
    };

    let result = gpu.transcribe_humming(wav_bytes, &filename).await?;
    Ok(Json(result))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GenerateStoryboardBody {
    #[serde(default, alias = "humming")]
    transcription: Option<HummingTranscription>,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    style_id: Option<String>,
    #[serde(default)]
    locale: Locale,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    target_bars: Option<u32>,
}

async fn generate_storyboard(
    State(runtime): State<UnstrungRuntime>,
    Json(req): Json<GenerateStoryboardBody>,
) -> Result<Json<StoryboardResult>, ServerError> {
    let style = match req.style_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(sid) => Some(runtime.store().get_style(sid)?),
        None => None,
    };

    let llm = runtime.llm_provider();
    let mut plan = llm
        .direct_storyboard(&StoryboardRequest {
            prompt: req.prompt,
            humming: req.transcription.clone(),
            style: style.clone(),
            locale: req.locale,
            target_bars: req.target_bars,
        })
        .await?;

    if let Some(custom_title) = req.title.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        plan.title = custom_title.to_string();
    }

    let piece_id = format!("sb-{}", short_uuid());
    let mut piece = apply_style_to_storyboard(
        &plan,
        req.transcription.as_ref(),
        style.as_ref(),
        &piece_id,
    );
    piece.source = PieceSource::HummingStoryboard;
    runtime.store().upsert_piece(&piece)?;

    Ok(Json(StoryboardResult { plan, piece }))
}

/* ===========================
 * GPU Worker, Audio Separation, Styles & Vocal
 * =========================== */

async fn get_gpu_capabilities(
    State(runtime): State<UnstrungRuntime>,
) -> Result<Json<GpuWorkerCapabilities>, ServerError> {
    let caps = runtime.gpu_client().capabilities().await?;
    Ok(Json(caps))
}

async fn import_separate_audio(
    State(runtime): State<UnstrungRuntime>,
    mut multipart: Multipart,
) -> Result<Json<AudioSeparationResult>, ServerError> {
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut filename = "audio.wav".to_string();
    let mut title_override: Option<String> = None;

    while let Some(field) = multipart.next_field().await.map_err(|e| {
        ServerError::bad_request("MULTIPART_ERROR", "invalid multipart form", Some(e.to_string()), None)
    })? {
        match field.name() {
            Some("file") => {
                if let Some(name) = field.file_name().filter(|s| !s.trim().is_empty()) {
                    filename = name.to_string();
                }
                let data = field.bytes().await.map_err(|e| {
                    ServerError::bad_request("MULTIPART_ERROR", "failed reading audio bytes", Some(e.to_string()), None)
                })?;
                audio_bytes = Some(data.to_vec());
            }
            Some("title") => {
                let text = field.text().await.unwrap_or_default();
                let trimmed = text.trim().to_string();
                if !trimmed.is_empty() {
                    title_override = Some(trimmed);
                }
            }
            _ => {}
        }
    }

    let bytes = audio_bytes.filter(|b| !b.is_empty()).ok_or_else(|| {
        ServerError::bad_request(
            "MISSING_FILE",
            "audio separation requires a non-empty 'file' field",
            None,
            None,
        )
    })?;

    let mut result = runtime
        .gpu_client()
        .separate_and_transcribe(bytes, &filename)
        .await?;

    if result.piece.id.trim().is_empty() {
        result.piece.id = format!("sep-{}", short_uuid());
    }
    if let Some(title) = title_override {
        result.piece.title = title.clone();
        if result.piece.title_en.trim().is_empty() {
            result.piece.title_en = title;
        }
    } else if result.piece.title.trim().is_empty() {
        result.piece.title = filename;
    }
    result.piece.source = PieceSource::AudioSeparation;
    runtime.store().upsert_piece(&result.piece)?;

    Ok(Json(result))
}

async fn list_styles(State(runtime): State<UnstrungRuntime>) -> Result<Json<Vec<StyleFingerprint>>, ServerError> {
    let styles = runtime.store().list_styles()?;
    Ok(Json(styles))
}

async fn learn_midi_style(
    State(runtime): State<UnstrungRuntime>,
    mut multipart: Multipart,
) -> Result<(StatusCode, Json<StyleFingerprint>), ServerError> {
    let mut name: Option<String> = None;
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();

    while let Some(field) = multipart.next_field().await.map_err(|e| {
        ServerError::bad_request("MULTIPART_ERROR", "invalid multipart form", Some(e.to_string()), None)
    })? {
        match field.name() {
            Some("name") => {
                let text = field.text().await.unwrap_or_default();
                let trimmed = text.trim().to_string();
                if !trimmed.is_empty() {
                    name = Some(trimmed);
                }
            }
            Some("files") | Some("file") => {
                let fname = field
                    .file_name()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("reference.mid")
                    .to_string();
                let data = field.bytes().await.map_err(|e| {
                    ServerError::bad_request("MULTIPART_ERROR", "failed reading MIDI file", Some(e.to_string()), None)
                })?;
                if !data.is_empty() {
                    files.push((fname, data.to_vec()));
                }
            }
            _ => {}
        }
    }

    if files.is_empty() {
        return Err(ServerError::bad_request(
            "MISSING_MIDI_FILES",
            "style learning requires at least one non-empty .mid file",
            None,
            Some("Upload one or more Standard MIDI Files (.mid) in the 'files' field.".to_string()),
        ));
    }

    let style_name = name.unwrap_or_else(|| "Learned Style".to_string());
    let style_id = format!("style-{}", short_uuid());
    let borrowed: Vec<(&str, &[u8])> = files
        .iter()
        .map(|(fname, bytes)| (fname.as_str(), bytes.as_slice()))
        .collect();

    let style = extract_style_fingerprint(&style_id, &style_name, &borrowed)?;
    runtime.store().save_style(&style)?;
    Ok((StatusCode::CREATED, Json(style)))
}

async fn delete_style(
    State(runtime): State<UnstrungRuntime>,
    Path(id): Path<String>,
) -> Result<StatusCode, ServerError> {
    runtime.store().delete_style(&id)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn synthesize_vocal(
    State(runtime): State<UnstrungRuntime>,
    Json(req): Json<VocalSynthRequest>,
) -> Result<Json<VocalSynthResponse>, ServerError> {
    let resp = runtime.gpu_client().synthesize_vocal(&req).await?;
    Ok(Json(resp))
}

/* ===========================
 * Personal MARW Weight Profiles
 * =========================== */

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ProfileListResponse {
    active_profile_id: String,
    profiles: Vec<String>,
    snapshots: Vec<WeightSnapshotMeta>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ProfileActionResult {
    ok: bool,
    profile_id: String,
    snapshot_version: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    train_sec: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    loss: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    validator_passed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    snapshot: Option<WeightSnapshotMeta>,
}

async fn list_profiles(
    State(runtime): State<UnstrungRuntime>,
) -> Result<Json<ProfileListResponse>, ServerError> {
    let active_profile_id = runtime.active_profile_id();
    let mut profile_set: BTreeSet<String> = runtime.store().list_profiles()?.into_iter().collect();
    profile_set.insert("default".to_string());
    profile_set.insert(active_profile_id.clone());

    let mut snapshots = Vec::new();
    for pid in &profile_set {
        snapshots.extend(runtime.store().list_weight_snapshots(pid)?);
    }

    Ok(Json(ProfileListResponse {
        active_profile_id,
        profiles: profile_set.into_iter().collect(),
        snapshots,
    }))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CalibrateProfileBody {
    profile_id: String,
    piece_id: Option<String>,
    steps: Option<u32>,
    frames: Option<Vec<Vec<f32>>>,
    ref_residual: Option<Vec<[f32; 8]>>,
    #[serde(default)]
    song_states: Vec<[f32; 12]>,
}

async fn calibrate_profile(
    State(runtime): State<UnstrungRuntime>,
    Json(body): Json<CalibrateProfileBody>,
) -> Result<Json<ProfileActionResult>, ServerError> {
    let gpu = runtime.gpu_client();
    if !gpu.is_configured() {
        return Err(ServerError::Provider(ProviderError::not_configured(
            "gpu_worker",
            "GPU worker endpoint is empty",
            "Configure [gpu_worker].endpoint in Settings before MARW calibration.",
        )));
    }

    let profile_id = normalize_profile_id(&body.profile_id)?;
    let (frames, ref_residual) = match (body.frames, body.ref_residual) {
        (Some(f), Some(r)) => (f, r),
        (None, None) => runtime.collect_training_frames()?,
        _ => {
            return Err(ServerError::bad_request(
                "INVALID_CALIBRATE_PAYLOAD",
                "frames and refResidual must both be provided or both omitted",
                None,
                None,
            ));
        }
    };

    let base_marw_base64 = runtime
        .store()
        .get_active_weight_bytes(&profile_id)?
        .map(|b| BASE64.encode(b));

    let resp = gpu
        .calibrate_personal_weights(&CalibrateRequest {
            profile_id: profile_id.clone(),
            piece_id: body.piece_id,
            frames,
            ref_residual,
            song_states: body.song_states,
            steps: body.steps.unwrap_or(60),
            base_marw_base64,
        })
        .await?;

    let marw_bytes = resp.decode_marw_bytes()?;
    let meta = runtime.store().save_weight_snapshot(
        &profile_id,
        &marw_bytes,
        resp.train_sec,
        resp.metrics.final_loss,
        resp.metrics.validator_passed,
    )?;

    if meta.is_active {
        let weights = MarwWeights::from_bytes(&marw_bytes).map_err(|e| {
            ServerError::Provider(ProviderError::invalid_response(
                "marw",
                "failed decoding validated MARW weights",
                Some(e.to_string()),
                None,
            ))
        })?;
        runtime.conductor().lock().set_marw_weights(weights);
        runtime.set_active_profile_id(profile_id.clone());
    }

    Ok(Json(ProfileActionResult {
        ok: true,
        profile_id,
        snapshot_version: meta.version,
        train_sec: Some(meta.train_sec),
        loss: Some(meta.loss),
        validator_passed: Some(meta.validator_passed),
        snapshot: Some(meta),
    }))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DpoProfileBody {
    profile_id: String,
    steps: Option<u32>,
    preferred: Option<DpoTrajectory>,
    rejected: Option<DpoTrajectory>,
}

async fn dpo_update_profile(
    State(runtime): State<UnstrungRuntime>,
    Json(body): Json<DpoProfileBody>,
) -> Result<Json<ProfileActionResult>, ServerError> {
    let gpu = runtime.gpu_client();
    if !gpu.is_configured() {
        return Err(ServerError::Provider(ProviderError::not_configured(
            "gpu_worker",
            "GPU worker endpoint is empty",
            "Configure [gpu_worker].endpoint in Settings before MARW DPO update.",
        )));
    }

    let profile_id = normalize_profile_id(&body.profile_id)?;
    let (preferred, rejected) = match (body.preferred, body.rejected) {
        (Some(p), Some(r)) => (p, r),
        (None, None) => runtime.collect_dpo_pair()?,
        _ => {
            return Err(ServerError::bad_request(
                "INVALID_DPO_PAYLOAD",
                "preferred and rejected trajectories must both be provided or both omitted",
                None,
                None,
            ));
        }
    };

    let base_bytes = runtime
        .store()
        .get_active_weight_bytes(&profile_id)?
        .unwrap_or_else(|| MarwWeights::neutral(0).to_bytes());
    let base_marw_base64 = BASE64.encode(base_bytes);

    let resp = gpu
        .dpo_update_weights(&DpoRequest {
            profile_id: profile_id.clone(),
            preferred,
            rejected,
            base_marw_base64,
            steps: body.steps.unwrap_or(25),
        })
        .await?;

    let marw_bytes = resp.decode_marw_bytes()?;
    let meta = runtime.store().save_weight_snapshot(
        &profile_id,
        &marw_bytes,
        resp.update_sec,
        resp.metrics.final_loss,
        resp.metrics.validator_passed,
    )?;

    if meta.is_active {
        let weights = MarwWeights::from_bytes(&marw_bytes).map_err(|e| {
            ServerError::Provider(ProviderError::invalid_response(
                "marw",
                "failed decoding validated MARW weights",
                Some(e.to_string()),
                None,
            ))
        })?;
        runtime.conductor().lock().set_marw_weights(weights);
        runtime.set_active_profile_id(profile_id.clone());
    }

    Ok(Json(ProfileActionResult {
        ok: true,
        profile_id,
        snapshot_version: meta.version,
        train_sec: Some(meta.train_sec),
        loss: Some(meta.loss),
        validator_passed: Some(meta.validator_passed),
        snapshot: Some(meta),
    }))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RollbackProfileBody {
    profile_id: String,
    version: u32,
}

async fn rollback_profile(
    State(runtime): State<UnstrungRuntime>,
    Json(body): Json<RollbackProfileBody>,
) -> Result<Json<ProfileActionResult>, ServerError> {
    let profile_id = normalize_profile_id(&body.profile_id)?;
    let meta = runtime
        .store()
        .rollback_weight_snapshot(&profile_id, body.version)?;

    if let Some(bytes) = runtime.store().get_active_weight_bytes(&profile_id)? {
        let weights = MarwWeights::from_bytes(&bytes).map_err(|e| {
            ServerError::Provider(ProviderError::storage(
                "corrupted MARW snapshot bytes",
                Some(e.to_string()),
            ))
        })?;
        runtime.conductor().lock().set_marw_weights(weights);
        runtime.set_active_profile_id(profile_id.clone());
    }

    Ok(Json(ProfileActionResult {
        ok: true,
        profile_id,
        snapshot_version: meta.version,
        train_sec: Some(meta.train_sec),
        loss: Some(meta.loss),
        validator_passed: Some(meta.validator_passed),
        snapshot: Some(meta),
    }))
}

fn normalize_profile_id(raw: &str) -> Result<String, ServerError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ServerError::bad_request(
            "INVALID_PROFILE_ID",
            "profileId must not be empty",
            None,
            None,
        ));
    }
    Ok(trimmed.to_string())
}

fn short_uuid() -> String {
    Uuid::new_v4().to_string().chars().take(8).collect()
}

// Keep unused-import-free compilation regardless of helper grouping.
#[allow(dead_code)]
fn _assert_types_match(_: HashMap<String, String>) {}
