use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use axum::Router;
use unstrung_audio::{AudioControlCommand, AudioEngine, GlobalHidMonitor};
use unstrung_conductor::{
    AnalogHardwareProcessor, ConductorEngine, ConductorOutput, SynthCommand,
};
use unstrung_protocol::{
    ActionSequence, AnalogForceSample, Locale, MARW_INPUT_DIM, UnstrungConfig, MarwWeights,
    RawGamepadState, RawKeyEvent, WsServerMessage,
};
use unstrung_providers::{
    DpoTrajectory, GpuWorkerClient, LoadedConfig, OpenAiLlmProvider, RepertoireFilter,
    RepertoireStore, default_user_config_path, preserve_redacted_secrets, save_user_config,
    validate_config,
};
use parking_lot::{Mutex, RwLock};
use tokio::net::TcpListener;
use tokio::sync::{broadcast, oneshot, watch};
use tracing::{info, warn};
use uuid::Uuid;

use crate::error::ServerError;
use crate::hardware_bus::{HardwareBus, HardwareEventSink};
use crate::osc::spawn_osc_listener;
use crate::routes::build_router;

const MARW_TRAINING_BUFFER_CAP: usize = 512;
const RECENT_PHRASE_TAKES_CAP: usize = 16;
const HUMMING_CAPTURE_CAP: usize = 16;
const WS_BROADCAST_CAP: usize = 1024;
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

pub(crate) type TrainingFrameBatch = (Vec<Vec<f32>>, Vec<[f32; 8]>);

#[derive(Default)]
pub(crate) struct ActivePhraseTake {
    pub frames: Vec<Vec<f32>>,
    pub outputs: Vec<[f32; 8]>,
}

static START_INSTANT: OnceLock<Instant> = OnceLock::new();

pub fn monotonic_ms() -> f64 {
    START_INSTANT
        .get_or_init(Instant::now)
        .elapsed()
        .as_secs_f64()
        * 1000.0
}

#[derive(Default)]
pub(crate) struct HummingCaptureStore {
    captures: HashMap<String, Vec<u8>>,
    order: VecDeque<String>,
}

impl HummingCaptureStore {
    pub fn insert(&mut self, wav_bytes: Vec<u8>) -> String {
        let id = Uuid::new_v4().to_string();
        self.captures.insert(id.clone(), wav_bytes);
        self.order.push_back(id.clone());
        while self.order.len() > HUMMING_CAPTURE_CAP {
            if let Some(evicted) = self.order.pop_front() {
                self.captures.remove(&evicted);
            }
        }
        id
    }

    pub fn get(&self, capture_id: Option<&str>) -> Option<(String, Vec<u8>)> {
        let id = match capture_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(id) => id.to_string(),
            None => self.order.back()?.clone(),
        };
        self.captures.get(&id).cloned().map(|bytes| (id, bytes))
    }
}

pub(crate) struct RuntimeInner {
    pub config: RwLock<UnstrungConfig>,
    pub loaded_paths: RwLock<Vec<PathBuf>>,
    pub user_config_path: RwLock<Option<PathBuf>>,
    pub save_target_path: RwLock<Option<PathBuf>>,
    pub active_profile_id: RwLock<String>,
    pub store: Arc<RepertoireStore>,
    pub audio: Arc<AudioEngine>,
    pub global_hid: GlobalHidMonitor,
    pub hardware: HardwareBus,
    pub hardware_processor: Mutex<AnalogHardwareProcessor>,
    pub conductor: Mutex<ConductorEngine>,
    pub llm: RwLock<Arc<OpenAiLlmProvider>>,
    pub gpu: RwLock<Arc<GpuWorkerClient>>,
    pub ws_tx: broadcast::Sender<WsServerMessage>,
    pub humming_captures: Mutex<HummingCaptureStore>,
    pub marw_training_buffer: Mutex<VecDeque<([f32; MARW_INPUT_DIM], [f32; 8])>>,
    pub active_phrase_take: Mutex<Option<ActivePhraseTake>>,
    pub recent_phrase_takes: Mutex<VecDeque<DpoTrajectory>>,
    shutdown_tx: watch::Sender<bool>,
}

impl Drop for RuntimeInner {
    fn drop(&mut self) {
        self.global_hid.stop();
        self.hardware.stop();
    }
}

/// Embeddable UNSTRUNG v4 backend runtime managing audio synthesis, causal conductor loop,
/// SQLite repertoire persistence, LLM/GPU providers, WebSocket streaming, and OSC UDP input.
#[derive(Clone)]
pub struct UnstrungRuntime {
    pub(crate) inner: Arc<RuntimeInner>,
}

/// Handle returned by [`UnstrungRuntime::spawn_bound`] for embedded desktop / integration tests.
pub struct RunningServer {
    pub addr: SocketAddr,
    pub runtime: UnstrungRuntime,
    http_shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<tokio::task::JoinHandle<()>>,
}

impl RunningServer {
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn runtime(&self) -> &UnstrungRuntime {
        &self.runtime
    }

    pub async fn shutdown(mut self) {
        self.trigger_shutdown();
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.await;
        }
    }

    fn trigger_shutdown(&mut self) {
        self.runtime.shutdown();
        if let Some(tx) = self.http_shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        self.trigger_shutdown();
    }
}

impl UnstrungRuntime {
    /// Initializes SQLite storage, seeds initial repertoire, starts the real-time audio engine
    /// and 100 Hz causal conductor loop, and binds the optional OSC UDP hardware listener.
    pub async fn start(loaded: LoadedConfig) -> Result<Self, ServerError> {
        let data_dir = PathBuf::from(&loaded.config.storage.data_dir);
        if let Err(err) = std::fs::create_dir_all(&data_dir) {
            return Err(ServerError::io(
                format!("failed to create data_dir {}", data_dir.display()),
                Some(err.to_string()),
            ));
        }

        let db_path = data_dir.join("unstrung.sqlite");
        let store = Arc::new(RepertoireStore::open(&db_path)?);

        let seed_dir = Path::new(&loaded.config.storage.repertoire_seed_dir);
        if seed_dir.exists() && seed_dir.is_dir() {
            let report = store.seed_repertoire_from_dir(seed_dir)?;
            info!(
                inserted = report.inserted_ids.len(),
                skipped = report.skipped_ids.len(),
                dir = %seed_dir.display(),
                "repertoire seeded"
            );
        } else {
            warn!(
                dir = %seed_dir.display(),
                "repertoire_seed_dir not found; skipping initial seed"
            );
        }

        let audio = Arc::new(AudioEngine::new(
            &loaded.config.audio,
            &loaded.config.soundbanks,
        ));
        let mut conductor = ConductorEngine::new();
        conductor.set_channel_categories(audio.channel_categories());

        // Select first available piece into the conductor at startup.
        let pieces = store.list_pieces(&RepertoireFilter::default())?;
        if let Some(first) = pieces.first()
            && let Ok(piece) = store.get_piece(&first.id)
        {
            info!(piece_id = %piece.id, title = %piece.title, "selected initial piece");
            let _ = conductor.load_piece(piece);
        }

        // Load active MARW personal weights for the default profile if saved.
        let default_profile = "default".to_string();
        if let Some(marw_bytes) = store.get_active_weight_bytes(&default_profile)? {
            match MarwWeights::from_bytes(&marw_bytes) {
                Ok(weights) => {
                    info!(
                        profile = %default_profile,
                        version = weights.header.snapshot_version,
                        "loaded active MARW weights"
                    );
                    conductor.set_marw_weights(weights);
                }
                Err(err) => {
                    warn!(profile = %default_profile, error = %err, "ignoring invalid stored MARW bytes");
                }
            }
        }

        let llm = Arc::new(OpenAiLlmProvider::new(loaded.config.llm.clone()));
        let gpu = Arc::new(GpuWorkerClient::new(loaded.config.gpu_worker.clone()));
        let (ws_tx, _ws_rx) = broadcast::channel(WS_BROADCAST_CAP);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let runtime = Self {
            inner: Arc::new(RuntimeInner {
                config: RwLock::new(loaded.config.clone()),
                loaded_paths: RwLock::new(loaded.loaded_paths),
                user_config_path: RwLock::new(loaded.user_config_path),
                save_target_path: RwLock::new(loaded.save_target_path),
                active_profile_id: RwLock::new(default_profile),
                store,
                audio,
                global_hid: GlobalHidMonitor::new(),
                hardware: HardwareBus::new(),
                hardware_processor: Mutex::new(AnalogHardwareProcessor::new()),
                conductor: Mutex::new(conductor),
                llm: RwLock::new(llm),
                gpu: RwLock::new(gpu),
                ws_tx,
                humming_captures: Mutex::new(HummingCaptureStore::default()),
                marw_training_buffer: Mutex::new(VecDeque::with_capacity(MARW_TRAINING_BUFFER_CAP)),
                active_phrase_take: Mutex::new(None),
                recent_phrase_takes: Mutex::new(VecDeque::with_capacity(RECENT_PHRASE_TAKES_CAP)),
                shutdown_tx,
            }),
        };

        runtime
            .inner
            .hardware
            .start(Arc::new(RuntimeHardwareSink(Arc::downgrade(&runtime.inner))));
        runtime.spawn_conductor_tick_loop(shutdown_rx.clone());

        if !loaded.config.server.osc_bind_addr.trim().is_empty() {
            let _ = spawn_osc_listener(
                &loaded.config.server.osc_bind_addr,
                runtime.clone(),
                shutdown_rx,
            )
            .await;
        }

        Ok(runtime)
    }

    pub fn version(&self) -> &'static str {
        SERVER_VERSION
    }

    pub fn locale(&self) -> Locale {
        self.inner.config.read().locale
    }

    pub fn config_snapshot(&self) -> UnstrungConfig {
        self.inner.config.read().clone()
    }

    pub fn loaded_paths(&self) -> Vec<PathBuf> {
        self.inner.loaded_paths.read().clone()
    }

    pub fn user_config_path(&self) -> Option<PathBuf> {
        self.inner.user_config_path.read().clone()
    }

    pub fn save_target_path(&self) -> Option<PathBuf> {
        self.inner.save_target_path.read().clone()
    }

    pub fn active_profile_id(&self) -> String {
        self.inner.active_profile_id.read().clone()
    }

    pub fn set_active_profile_id(&self, profile_id: String) {
        *self.inner.active_profile_id.write() = profile_id;
    }

    pub fn llm_provider(&self) -> Arc<OpenAiLlmProvider> {
        Arc::clone(&self.inner.llm.read())
    }

    pub fn gpu_client(&self) -> Arc<GpuWorkerClient> {
        Arc::clone(&self.inner.gpu.read())
    }

    pub fn store(&self) -> &Arc<RepertoireStore> {
        &self.inner.store
    }

    pub fn audio(&self) -> &Arc<AudioEngine> {
        &self.inner.audio
    }

    pub fn conductor(&self) -> &Mutex<ConductorEngine> {
        &self.inner.conductor
    }

    pub fn hardware(&self) -> &HardwareBus {
        &self.inner.hardware
    }

    pub fn hardware_processor(&self) -> &Mutex<AnalogHardwareProcessor> {
        &self.inner.hardware_processor
    }

    pub fn handle_analog_force(&self, sample: AnalogForceSample) {
        let now_ms = monotonic_ms();
        let output = {
            let mut cond = self.inner.conductor.lock();
            cond.handle_analog_force_at(&sample, now_ms)
        };
        self.apply_conductor_output(output);
        let force_bcast = self.inner.hardware.record_analog_activity(
            sample.source,
            sample.pressure,
            sample.x,
            sample.pedal,
        );
        self.inner
            .hardware
            .maybe_broadcast_status(&self.inner.ws_tx, now_ms, force_bcast);
    }

    pub fn ws_sender(&self) -> &broadcast::Sender<WsServerMessage> {
        &self.inner.ws_tx
    }

    pub(crate) fn apply_conductor_output(&self, output: ConductorOutput) {
        let has_action_events = !output.action_events.is_empty();
        for cmd in output.audio_commands {
            let audio_cmd = synth_to_audio_command(cmd);
            self.inner.audio.send_command(audio_cmd);
        }
        for ev in output.action_events {
            let _ = self.inner.ws_tx.send(WsServerMessage::ActionEvent(ev));
        }
        if let Some(telem) = output.telemetry {
            if telem.zero_gate_open {
                let sample = self.inner.conductor.lock().last_marw_sample();
                if let Some((frame, ref_res)) = sample {
                    self.push_marw_sample(frame, ref_res);
                }
            } else {
                self.finalize_active_phrase_take();
            }
            let _ = self.inner.ws_tx.send(WsServerMessage::Telemetry(telem));
        } else if has_action_events {
            let sample = self.inner.conductor.lock().last_marw_sample();
            if let Some((frame, ref_res)) = sample {
                self.push_marw_sample(frame, ref_res);
            } else {
                self.finalize_active_phrase_take();
            }
        }
    }

    fn push_marw_sample(&self, frame: [f32; MARW_INPUT_DIM], ref_res: [f32; 8]) {
        {
            let mut buf = self.inner.marw_training_buffer.lock();
            if buf.len() >= MARW_TRAINING_BUFFER_CAP {
                buf.pop_front();
            }
            buf.push_back((frame, ref_res));
        }
        {
            let mut active = self.inner.active_phrase_take.lock();
            let take = active.get_or_insert_with(ActivePhraseTake::default);
            if take.frames.len() < MARW_TRAINING_BUFFER_CAP {
                take.frames.push(frame.to_vec());
                take.outputs.push(ref_res);
            }
        }
    }

    pub(crate) fn finalize_active_phrase_take(&self) {
        let completed = self.inner.active_phrase_take.lock().take();
        if let Some(take) = completed
            && !take.frames.is_empty()
        {
            let mut takes = self.inner.recent_phrase_takes.lock();
            if takes.len() >= RECENT_PHRASE_TAKES_CAP {
                takes.pop_front();
            }
            takes.push_back(DpoTrajectory {
                frames: take.frames,
                output: take.outputs,
            });
        }
    }

    pub(crate) fn record_humming_wav(&self, wav_bytes: Vec<u8>) -> String {
        self.inner.humming_captures.lock().insert(wav_bytes)
    }

    pub(crate) fn get_humming_wav(&self, capture_id: Option<&str>) -> Option<(String, Vec<u8>)> {
        self.inner.humming_captures.lock().get(capture_id)
    }

    pub(crate) fn broadcast_status(&self) {
        let status = WsServerMessage::Status {
            audio: self.inner.audio.status(),
            llm_configured: self.llm_provider().is_configured(),
            gpu_worker_configured: self.gpu_client().is_configured(),
        };
        let _ = self.inner.ws_tx.send(status);
    }

    pub(crate) fn sync_live_audio_config(
        &self,
        output_device: Option<String>,
        input_device: Option<String>,
        sample_rate: u32,
        buffer_frames: u32,
    ) {
        let mut cfg = self.inner.config.write();
        if let Some(out) = output_device {
            cfg.audio.output_device = out;
        }
        if let Some(inp) = input_device {
            cfg.audio.input_device = inp;
        }
        cfg.audio.sample_rate = sample_rate;
        cfg.audio.buffer_frames = buffer_frames;
        drop(cfg);
        self.broadcast_status();
    }

    /// Validates, atomically persists, and hot-reloads updated configuration across
    /// LLM/GPU providers, soundbanks, and audio devices without restarting the server.
    pub fn apply_updated_config(&self, mut next: UnstrungConfig) -> Result<UnstrungConfig, ServerError> {
        let prev = self.config_snapshot();
        preserve_redacted_secrets(&mut next, &prev);
        validate_config(&next)?;

        let local_loaded_path = self.loaded_paths().into_iter().rev().find(|p| {
            p.file_name().and_then(|n| n.to_str()) == Some("config.local.toml")
                && is_writable_path(p)
        });
        let save_path = local_loaded_path
            .or_else(|| self.save_target_path().filter(|p| is_writable_path(p)))
            .or_else(|| self.user_config_path())
            .or_else(default_user_config_path)
            .unwrap_or_else(|| PathBuf::from(&next.storage.data_dir).join("config.toml"));

        save_user_config(&save_path, &next)?;
        // Also keep an existing user_config_path in sync when config.local.toml was the active
        // override target so launching outside the repository retains the user's Settings.
        if let Some(user_path) = self.user_config_path()
            && user_path != save_path
            && user_path.exists()
            && is_writable_path(&user_path)
        {
            save_user_config(&user_path, &next)?;
        }

        if next.audio != prev.audio {
            let out_opt = (next.audio.output_device != prev.audio.output_device)
                .then(|| next.audio.output_device.clone());
            let in_opt = (next.audio.input_device != prev.audio.input_device)
                .then(|| next.audio.input_device.clone());
            let sr_opt = (next.audio.sample_rate != prev.audio.sample_rate)
                .then_some(next.audio.sample_rate);
            let buf_opt = (next.audio.buffer_frames != prev.audio.buffer_frames)
                .then_some(next.audio.buffer_frames);
            if (out_opt.is_some() || in_opt.is_some() || sr_opt.is_some() || buf_opt.is_some())
                && let Ok(applied_audio) =
                    self.inner
                        .audio
                        .switch_devices(out_opt, in_opt, sr_opt, buf_opt)
            {
                next.audio.sample_rate = applied_audio.sample_rate;
                next.audio.buffer_frames = applied_audio.buffer_frames;
            }
            if (next.audio.reverb_mix - prev.audio.reverb_mix).abs() > 1e-5 {
                self.inner.audio.set_reverb_mix(next.audio.reverb_mix);
            }
        }

        if next.soundbanks != prev.soundbanks || next.audio.mlock_samples != prev.audio.mlock_samples
        {
            let _ = self
                .inner
                .audio
                .reload_soundbanks(&next.soundbanks, next.audio.mlock_samples);
            let categories = self.inner.audio.channel_categories();
            self.inner.conductor.lock().set_channel_categories(categories);
        }

        *self.inner.llm.write() = Arc::new(OpenAiLlmProvider::new(next.llm.clone()));
        *self.inner.gpu.write() = Arc::new(GpuWorkerClient::new(next.gpu_worker.clone()));
        *self.inner.config.write() = next.clone();
        *self.inner.save_target_path.write() = Some(save_path);

        self.broadcast_status();
        Ok(next)
    }

    /// Collects real MARW training feature frames (`[f32; 48]` aligned bit-for-bit with
    /// `ConductorEngine::build_marw_input`) and score-derived musical reference residuals
    /// (`Δy_ref`) from recent live play or recorded `ActionSequence` events.
    pub(crate) fn collect_training_frames(&self) -> Result<TrainingFrameBatch, ServerError> {
        let buffered: Vec<([f32; MARW_INPUT_DIM], [f32; 8])> = {
            let guard = self.inner.marw_training_buffer.lock();
            guard.iter().copied().collect()
        };
        if !buffered.is_empty() {
            let frames = buffered.iter().map(|(f, _)| f.to_vec()).collect();
            let residuals = buffered.iter().map(|(_, r)| *r).collect();
            return Ok((frames, residuals));
        }

        let (seq, ref_res): (ActionSequence, [f32; 8]) = {
            let guard = self.inner.conductor.lock();
            (
                guard.recorder().snapshot(monotonic_ms()),
                guard.compute_reference_residual(),
            )
        };
        if !seq.events.is_empty() {
            let mut frames = Vec::with_capacity(seq.events.len());
            let mut residuals = Vec::with_capacity(seq.events.len());
            for (idx, ev) in seq.events.iter().enumerate() {
                let mut f = vec![0.0f32; MARW_INPUT_DIM];
                let vel_norm = (ev.velocity as f32 / 127.0).clamp(0.0, 1.0);
                let dt_norm = if idx > 0 {
                    ((ev.timestamp_ms - seq.events[idx - 1].timestamp_ms) / 1000.0).clamp(0.0, 1.0)
                        as f32
                } else {
                    0.0
                };
                // Align strictly to ConductorEngine::build_marw_input():
                // u[0..36] human action features, u[36..48] song state.
                f[0] = if ev.is_note_on { vel_norm } else { 0.0 };
                f[1] = if ev.is_note_on { vel_norm } else { 0.0 };
                f[2] = dt_norm;
                f[9] = vel_norm;
                f[15] = if ev.is_note_on { 1.0 } else { 0.2 };
                let phase = (idx as f32 / seq.events.len().max(1) as f32).clamp(0.0, 1.0);
                f[36] = phase;
                f[37] = (2.0 * std::f32::consts::PI * phase).sin();
                f[38] = (2.0 * std::f32::consts::PI * phase).cos();
                f[44] = (std::f32::consts::PI * phase).sin();
                frames.push(f);
                residuals.push(ref_res);
            }
            return Ok((frames, residuals));
        }

        Err(ServerError::bad_request(
            "NO_PERFORMANCE_DATA",
            "No live performance telemetry or recorded ActionSequence available for calibration.",
            None,
            Some("Play a few phrases or record/import an ActionSequence first, or pass explicit training frames.".to_string()),
        ))
    }

    /// Returns `(preferred, rejected)` real completed phrase takes for DPO preference learning.
    /// Fails fast with `400 INSUFFICIENT_PREFERENCE_DATA` if fewer than 2 real takes exist.
    pub(crate) fn collect_dpo_pair(&self) -> Result<(DpoTrajectory, DpoTrajectory), ServerError> {
        let takes = self.inner.recent_phrase_takes.lock();
        if takes.len() < 2 {
            return Err(ServerError::bad_request(
                "INSUFFICIENT_PREFERENCE_DATA",
                "At least 2 completed phrase takes are required for DPO preference update.",
                Some(format!("Only {} completed phrase take(s) recorded.", takes.len())),
                Some(
                    "Play and release at least 2 distinct phrase takes (or rewind and replay a phrase) before triggering DPO."
                        .to_string(),
                ),
            ));
        }
        let preferred = takes[takes.len() - 1].clone();
        let rejected = takes[takes.len() - 2].clone();
        Ok((preferred, rejected))
    }

    pub fn router(&self) -> Router {
        build_router(self.clone(), None)
    }

    pub fn router_with_static(&self, web_dist_dir: Option<PathBuf>) -> Router {
        build_router(self.clone(), web_dist_dir)
    }

    /// Runs the HTTP/WS server until shutdown signal (Ctrl+C / SIGTERM or `shutdown()`).
    pub async fn serve(self, web_dist_dir: Option<PathBuf>) -> Result<SocketAddr, ServerError> {
        let bind_addr = self.inner.config.read().server.bind_addr.clone();
        let listener = TcpListener::bind(&bind_addr).await.map_err(|e| {
            ServerError::io(
                format!("failed to bind HTTP/WS server on {bind_addr}"),
                Some(e.to_string()),
            )
        })?;
        let local_addr = listener.local_addr().map_err(|e| {
            ServerError::io("failed to query bound local address", Some(e.to_string()))
        })?;

        info!(addr = %local_addr, "UNSTRUNG HTTP/WS server listening");
        let app = self.router_with_static(web_dist_dir);

        let mut shutdown_rx = self.inner.shutdown_tx.subscribe();
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                tokio::select! {
                    _ = shutdown_signal() => {}
                    _ = shutdown_rx.changed() => {}
                }
            })
            .await
            .map_err(|e| ServerError::io("HTTP server exited with error", Some(e.to_string())))?;

        self.shutdown();
        Ok(local_addr)
    }

    /// Spawns the server on `bind_addr_override` (e.g. `"127.0.0.1:0"`) or configured `bind_addr`
    /// and returns immediately with the bound `SocketAddr` and shutdown handle.
    pub async fn spawn_bound(
        loaded: LoadedConfig,
        bind_addr_override: Option<&str>,
        web_dist_dir: Option<PathBuf>,
    ) -> Result<RunningServer, ServerError> {
        let runtime = Self::start(loaded).await?;
        let bind_addr = bind_addr_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| runtime.inner.config.read().server.bind_addr.clone());

        let listener = TcpListener::bind(&bind_addr).await.map_err(|e| {
            ServerError::io(
                format!("failed to bind HTTP/WS server on {bind_addr}"),
                Some(e.to_string()),
            )
        })?;
        let addr = listener.local_addr().map_err(|e| {
            ServerError::io("failed to inspect bound SocketAddr", Some(e.to_string()))
        })?;

        let app = runtime.router_with_static(web_dist_dir);
        let (http_shutdown_tx, http_shutdown_rx) = oneshot::channel::<()>();

        let join_handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = http_shutdown_rx.await;
                })
                .await;
        });

        Ok(RunningServer {
            addr,
            runtime,
            http_shutdown_tx: Some(http_shutdown_tx),
            join_handle: Some(join_handle),
        })
    }

    pub(crate) fn sync_global_keyboard_capture(&self, enabled: bool) -> bool {
        let currently_active = self.inner.global_hid.is_active();
        let active = if enabled == currently_active {
            currently_active
        } else if enabled {
            let weak = Arc::downgrade(&self.inner);
            let cb: Arc<dyn Fn(RawKeyEvent) + Send + Sync> = Arc::new(move |ev: RawKeyEvent| {
                if let Some(inner) = weak.upgrade() {
                    let now_ms = monotonic_ms();
                    let output = {
                        let mut cond = inner.conductor.lock();
                        cond.handle_key_event(&ev, now_ms)
                    };
                    let rt = UnstrungRuntime { inner };
                    rt.apply_conductor_output(output);
                }
            });
            self.inner.global_hid.set_enabled(true, cb)
        } else {
            let noop: Arc<dyn Fn(RawKeyEvent) + Send + Sync> = Arc::new(|_| {});
            self.inner.global_hid.set_enabled(false, noop)
        };
        self.inner.conductor.lock().set_global_hid_active(active);
        active
    }

    pub fn shutdown(&self) {
        self.inner.global_hid.stop();
        self.inner.hardware.stop();
        self.inner.conductor.lock().set_global_hid_active(false);
        let _ = self.inner.shutdown_tx.send(true);
    }

    fn spawn_conductor_tick_loop(&self, mut shutdown_rx: watch::Receiver<bool>) {
        let rt = self.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(10));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            let mut humming_div = 0u8;
            let mut status_div = 0u8;
            let mut last_active_voices = u32::MAX;

            loop {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    _ = interval.tick() => {
                        let now_ms = monotonic_ms();
                        let breath = rt.inner.audio.latest_breath();
                        let output = {
                            let mut cond = rt.inner.conductor.lock();
                            cond.update_breath(
                                breath.active,
                                breath.rms,
                                breath.rel_pitch_semi,
                                breath.vibrato,
                            );
                            cond.tick(now_ms)
                        };
                        rt.apply_conductor_output(output);

                        humming_div = humming_div.wrapping_add(1);
                        if humming_div >= 10 {
                            humming_div = 0;
                            let h_status = rt.inner.audio.humming_status();
                            if h_status.recording {
                                let _ = rt.inner.ws_tx.send(WsServerMessage::HummingStatus(h_status));
                            }
                        }

                        status_div = status_div.wrapping_add(1);
                        if status_div >= 20 {
                            status_div = 0;
                            let audio_status = rt.inner.audio.status();
                            if audio_status.active_voices != last_active_voices
                                || audio_status.active_voices > 0
                            {
                                last_active_voices = audio_status.active_voices;
                                let cfg = rt.config_snapshot();
                                let _ = rt.inner.ws_tx.send(WsServerMessage::Status {
                                    audio: audio_status,
                                    llm_configured: cfg.llm.mode != unstrung_protocol::LlmMode::Disabled
                                        && !cfg.llm.endpoint.trim().is_empty(),
                                    gpu_worker_configured: !cfg.gpu_worker.endpoint.trim().is_empty(),
                                });
                            }
                        }
                    }
                }
            }
        });
    }
}

fn is_writable_path(path: &Path) -> bool {
    if path.exists() {
        return std::fs::metadata(path)
            .map(|m| !m.permissions().readonly())
            .unwrap_or(false);
    }
    for ancestor in path.ancestors().skip(1) {
        if ancestor.exists() {
            return std::fs::metadata(ancestor)
                .map(|m| m.is_dir() && !m.permissions().readonly())
                .unwrap_or(false);
        }
    }
    false
}

pub(crate) fn synth_to_audio_command(cmd: SynthCommand) -> AudioControlCommand {
    match cmd {
        SynthCommand::NoteOn {
            channel,
            midi,
            velocity,
        } => AudioControlCommand::NoteOn {
            channel,
            midi,
            velocity,
        },
        SynthCommand::NoteOff { channel, midi } => AudioControlCommand::NoteOff {
            channel,
            midi,
            release_velocity: 64,
        },
        SynthCommand::ControlChange { channel, cc, value } => {
            AudioControlCommand::ControlChange { channel, cc, value }
        }
        SynthCommand::PitchBend { channel, value } => {
            AudioControlCommand::PitchBend { channel, value }
        }
        SynthCommand::AllNotesOff => AudioControlCommand::AllNotesOff,
        SynthCommand::SetBlend(blend) => AudioControlCommand::SetBlend(blend),
        SynthCommand::SetChannelGains(gains) => AudioControlCommand::SetChannelGains(gains),
    }
}

struct RuntimeHardwareSink(Weak<RuntimeInner>);

impl HardwareEventSink for RuntimeHardwareSink {
    fn on_midi_note(&self, channel: u8, midi: u8, velocity: u8, is_note_on: bool, now_ms: f64) {
        let Some(inner) = self.0.upgrade() else { return };
        let res = inner
            .conductor
            .lock()
            .handle_direct_note(channel, midi, velocity, is_note_on, now_ms);
        if let Ok(out) = res {
            UnstrungRuntime { inner }.apply_conductor_output(out);
        }
    }

    fn on_midi_cc(&self, channel: u8, cc: u8, value: f32, now_ms: f64) {
        let Some(inner) = self.0.upgrade() else { return };
        let res = inner
            .conductor
            .lock()
            .handle_control_change(channel, cc, value, now_ms);
        if let Ok(out) = res {
            UnstrungRuntime { inner }.apply_conductor_output(out);
        }
    }

    fn on_midi_pitch_bend(&self, channel: u8, value: f32, now_ms: f64) {
        let Some(inner) = self.0.upgrade() else { return };
        let res = inner
            .conductor
            .lock()
            .handle_pitch_bend(channel, value, now_ms);
        if let Ok(out) = res {
            UnstrungRuntime { inner }.apply_conductor_output(out);
        }
    }

    fn on_gamepad(&self, state: &RawGamepadState, analog: &AnalogForceSample, now_ms: f64) {
        let Some(inner) = self.0.upgrade() else { return };
        let out = {
            let mut cond = inner.conductor.lock();
            cond.handle_gamepad(state, now_ms);
            cond.handle_analog_force_at(analog, now_ms)
        };
        UnstrungRuntime { inner }.apply_conductor_output(out);
    }

    fn on_analog_force(&self, sample: &AnalogForceSample, now_ms: f64) {
        let Some(inner) = self.0.upgrade() else { return };
        let out = inner.conductor.lock().handle_analog_force_at(sample, now_ms);
        UnstrungRuntime { inner }.apply_conductor_output(out);
    }

    fn on_key_event(&self, event: &RawKeyEvent, now_ms: f64) {
        let Some(inner) = self.0.upgrade() else { return };
        let out = inner.conductor.lock().handle_key_event(event, now_ms);
        UnstrungRuntime { inner }.apply_conductor_output(out);
    }

    fn on_status_dirty(&self, force: bool) {
        let Some(inner) = self.0.upgrade() else { return };
        inner
            .hardware
            .maybe_broadcast_status(&inner.ws_tx, monotonic_ms(), force);
    }

    fn now_ms(&self) -> f64 {
        monotonic_ms()
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
