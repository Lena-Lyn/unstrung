use std::collections::BTreeMap;
use std::sync::Arc;

use unstrung_protocol::{
    AudioConfig, AudioDevicesResponse, AudioEngineStatus, BreathTelemetry, HummingCaptureStatus,
    InstrumentCategory, SoundBankEntry, SoundBankStatus,
};
use parking_lot::Mutex;
use rtrb::{Consumer, Producer, RingBuffer};
use tracing::{info, warn};

use crate::devices::{
    AudioStreamHost, MicCaptureCore, StreamStatusSnapshot, list_audio_devices,
};
use crate::error::AudioError;
use crate::mixer::{
    AudioAtomicTelemetry, AudioControlCommand, AudioRenderGraph, BankSwapMessage, MAX_CHANNELS,
    sanitize_gain,
};
use crate::soundbank::{
    InstrumentBank, failed_soundbank_status, load_soundbank, loaded_soundbank_status,
};

const CMD_RING_CAPACITY: usize = 4096;
const SWAP_RING_CAPACITY: usize = 64;

struct EngineState {
    config: AudioConfig,
    configured_entries: Vec<SoundBankEntry>,
    soundbank_statuses: Vec<SoundBankStatus>,
    active_channels: [bool; MAX_CHANNELS],
    channel_categories: [InstrumentCategory; MAX_CHANNELS],
    fallback_status: StreamStatusSnapshot,
    selected_output: Option<String>,
    selected_input: Option<String>,
}

/// Thread-safe (`Send + Sync`) public audio engine facade used by `unstrung-server`.
pub struct AudioEngine {
    host: AudioStreamHost,
    telemetry: Arc<AudioAtomicTelemetry>,
    mic_core: Arc<Mutex<MicCaptureCore>>,
    cmd_tx: Mutex<Producer<AudioControlCommand>>,
    swap_tx: Mutex<Producer<BankSwapMessage>>,
    ret_rx: Mutex<Consumer<Box<dyn InstrumentBank>>>,
    state: Mutex<EngineState>,
}

impl AudioEngine {
    /// Initializes `AudioEngine`, attempts to start the low-latency `cpal` output stream,
    /// and loads all configured soundbanks fail-fast (reporting per-bank errors without silent fallback).
    pub fn new(config: &AudioConfig, soundbanks: &[SoundBankEntry]) -> Self {
        let preferred_sr = config.sample_rate.max(16_000);
        let buffer_frames = config.buffer_frames.clamp(32, 2048);

        let telemetry = Arc::new(AudioAtomicTelemetry::default());
        telemetry.set_stream_params(preferred_sr, buffer_frames);

        let (cmd_tx, cmd_rx) = RingBuffer::<AudioControlCommand>::new(CMD_RING_CAPACITY);
        let (swap_tx, swap_rx) = RingBuffer::<BankSwapMessage>::new(SWAP_RING_CAPACITY);
        let (ret_tx, ret_rx) = RingBuffer::<Box<dyn InstrumentBank>>::new(SWAP_RING_CAPACITY);

        let mut graph = AudioRenderGraph::new(preferred_sr, Arc::clone(&telemetry));
        graph.set_reverb_mix(config.reverb_mix);
        graph.attach_queues(cmd_rx, swap_rx, ret_tx);

        let mic_core = Arc::new(Mutex::new(MicCaptureCore::new(preferred_sr)));

        let default_input_name = list_audio_devices()
            .input_devices
            .into_iter()
            .find(|d| d.is_default)
            .map(|d| d.name)
            .unwrap_or_default();

        let initial_snapshot = StreamStatusSnapshot {
            running: false,
            output_device_name: "Headless (No Audio Device)".to_string(),
            output_is_bluetooth_suspect: false,
            input_device_name: default_input_name,
            sample_rate: preferred_sr,
            buffer_frames,
            estimated_output_latency_ms: (buffer_frames as f32 / preferred_sr as f32) * 1000.0,
        };

        let host = AudioStreamHost::spawn(
            graph,
            Arc::clone(&telemetry),
            Arc::clone(&mic_core),
            initial_snapshot.clone(),
        );

        let out_query = if config.output_device.trim().is_empty() {
            None
        } else {
            Some(config.output_device.clone())
        };

        let active_snapshot = match host.start_or_switch_output(
            out_query.clone(),
            preferred_sr,
            buffer_frames,
        ) {
            Ok(snap) => snap,
            Err(err) => {
                warn!("audio output stream unavailable at startup (continuing headless): {err}");
                initial_snapshot
            }
        };

        let in_query = if config.input_device.trim().is_empty() {
            None
        } else {
            Some(config.input_device.clone())
        };
        if in_query.is_some()
            && let Err(err) = host.ensure_input_stream(in_query.clone())
        {
            warn!("configured audio input stream unavailable at startup: {err}");
        }

        let engine = Self {
            host,
            telemetry,
            mic_core,
            cmd_tx: Mutex::new(cmd_tx),
            swap_tx: Mutex::new(swap_tx),
            ret_rx: Mutex::new(ret_rx),
            state: Mutex::new(EngineState {
                config: config.clone(),
                configured_entries: soundbanks.to_vec(),
                soundbank_statuses: Vec::new(),
                active_channels: [false; MAX_CHANNELS],
                channel_categories: [InstrumentCategory::Keyboard; MAX_CHANNELS],
                fallback_status: active_snapshot,
                selected_output: out_query,
                selected_input: in_query,
            }),
        };

        let _statuses = engine.reload_soundbanks(soundbanks, config.mlock_samples);
        engine
    }

    /// Lock-free command push into the real-time audio render graph (`rtrb` SPSC producer).
    pub fn send_command(&self, cmd: AudioControlCommand) {
        self.drain_returned_banks();
        // Convert heap-backed gain maps to flat stack arrays on the control thread so the
        // audio thread never allocates or frees a BTreeMap.
        let rt_cmd = match cmd {
            AudioControlCommand::SetBlend(blend) => {
                let gains = std::array::from_fn(|ch| sanitize_gain(blend.gain_for_channel(ch as u8)));
                AudioControlCommand::SetChannelGainsFlat(gains)
            }
            AudioControlCommand::SetChannelGains(gains_map) => {
                let gains = std::array::from_fn(|ch| {
                    sanitize_gain(gains_map.get(&(ch as u8)).copied().unwrap_or(0.0))
                });
                AudioControlCommand::SetChannelGainsFlat(gains)
            }
            other => other,
        };
        let mut tx = self.cmd_tx.lock();
        if let Err(err) = tx.push(rt_cmd) {
            warn!("audio command ring buffer full; dropping command: {err}");
        }
    }

    /// Updates concert hall stereo reverb wet mix (`0.0..=1.0`) lock-free on the render graph.
    pub fn set_reverb_mix(&self, mix: f32) {
        let clamped = if mix.is_finite() {
            mix.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.state.lock().config.reverb_mix = clamped;
        self.send_command(AudioControlCommand::SetReverbMix(clamped));
    }

    /// Reloads configured soundbanks off the audio thread and swaps them lock-free into `AudioRenderGraph`.
    pub fn reload_soundbanks(
        &self,
        entries: &[SoundBankEntry],
        mlock: bool,
    ) -> Vec<SoundBankStatus> {
        self.drain_returned_banks();

        let (sample_rate, prev_active) = {
            let mut st = self.state.lock();
            st.config.mlock_samples = mlock;
            st.configured_entries = entries.to_vec();
            let snap = self.host.status_snapshot(&st.fallback_status);
            (snap.sample_rate.max(16_000), st.active_channels)
        };

        type PendingBankSwap = (InstrumentCategory, Option<Box<dyn InstrumentBank>>);
        let mut new_active = [false; MAX_CHANNELS];
        let mut new_categories = [InstrumentCategory::Keyboard; MAX_CHANNELS];
        let mut statuses = Vec::with_capacity(entries.len());
        let mut channel_swaps: [Option<PendingBankSwap>; MAX_CHANNELS] =
            std::array::from_fn(|_| None);

        for entry in entries {
            let ch = entry.channel as usize;
            if ch >= MAX_CHANNELS {
                let err = AudioError::SoundBankParseError {
                    path: entry.path.clone(),
                    format: format!("{:?}", entry.format),
                    reason: format!("channel {} exceeds maximum {}", entry.channel, MAX_CHANNELS - 1),
                    action_hint: Some("Assign soundbank channels within 0..=15.".to_string()),
                };
                statuses.push(failed_soundbank_status(entry, &err));
                continue;
            }

            match load_soundbank(entry, sample_rate, mlock) {
                Ok(bank) => {
                    let status = loaded_soundbank_status(entry, bank.as_ref());
                    info!(
                        channel = entry.channel,
                        instrument = %entry.instrument,
                        category = ?entry.category,
                        zones = status.zone_count,
                        memory_bytes = status.memory_bytes,
                        mlocked = status.mlocked,
                        "loaded soundbank"
                    );
                    new_active[ch] = true;
                    new_categories[ch] = entry.category;
                    channel_swaps[ch] = Some((entry.category, Some(bank)));
                    statuses.push(status);
                }
                Err(err) => {
                    warn!(
                        channel = entry.channel,
                        instrument = %entry.instrument,
                        path = %entry.path,
                        error = %err,
                        "soundbank load failed (leaving channel silent; zero fallback)"
                    );
                    new_active[ch] = false;
                    new_categories[ch] = InstrumentCategory::Keyboard;
                    channel_swaps[ch] = Some((InstrumentCategory::Keyboard, None));
                    statuses.push(failed_soundbank_status(entry, &err));
                }
            }
        }

        // Clear any previously active channel omitted from the new entry list.
        for ch in 0..MAX_CHANNELS {
            if prev_active[ch] && !new_active[ch] && channel_swaps[ch].is_none() {
                channel_swaps[ch] = Some((InstrumentCategory::Keyboard, None));
            }
        }

        // Apply directly if offline/headless, otherwise push into the lock-free swap ring.
        let handled_offline = self
            .host
            .with_offline_graph(|graph| {
                for (ch, maybe_swap) in channel_swaps.iter_mut().enumerate() {
                    if let Some((category, new_bank)) = maybe_swap.take() {
                        graph.set_channel_category(ch as u8, category);
                        let _ = graph.set_bank(ch as u8, new_bank);
                    }
                }
            })
            .is_some();

        if !handled_offline {
            let mut swap_tx = self.swap_tx.lock();
            for (ch, maybe_swap) in channel_swaps.into_iter().enumerate() {
                if let Some((category, bank)) = maybe_swap {
                    let _ = swap_tx.push(BankSwapMessage {
                        channel: ch as u8,
                        category,
                        bank,
                    });
                }
            }
        }

        let mut st = self.state.lock();
        st.active_channels = new_active;
        st.channel_categories = new_categories;
        st.soundbank_statuses = statuses.clone();
        statuses
    }

    /// Returns the active `InstrumentCategory` per loaded channel (`0..=15`).
    pub fn channel_categories(&self) -> BTreeMap<u8, InstrumentCategory> {
        let st = self.state.lock();
        let mut map = BTreeMap::new();
        for ch in 0..MAX_CHANNELS {
            if st.active_channels[ch] {
                map.insert(ch as u8, st.channel_categories[ch]);
            }
        }
        map
    }

    /// Returns a snapshot of configured soundbank entries.
    pub fn configured_entries(&self) -> Vec<SoundBankEntry> {
        self.state.lock().configured_entries.clone()
    }

    /// Returns the currently configured concert hall reverb wet mix (`0.0..=1.0`).
    pub fn reverb_mix(&self) -> f32 {
        self.state.lock().config.reverb_mix
    }

    /// Returns the currently configured engine sample rate (Hz).
    pub fn sample_rate(&self) -> u32 {
        let st = self.state.lock();
        self.host.status_snapshot(&st.fallback_status).sample_rate
    }

    /// Hot-switches output/input audio devices, sample rate, and buffer size safely without losing loaded banks.
    pub fn switch_devices(
        &self,
        output_device: Option<String>,
        input_device: Option<String>,
        sample_rate: Option<u32>,
        buffer_frames: Option<u32>,
    ) -> Result<AudioEngineStatus, AudioError> {
        let (prev_sr, req_sr, req_frames, out_query, entries, mlock) = {
            let mut st = self.state.lock();
            if let Some(ref out) = output_device {
                let trimmed = out.trim();
                st.config.output_device = trimmed.to_string();
                st.selected_output = if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                };
            }
            if let Some(ref inp) = input_device {
                let trimmed = inp.trim();
                st.config.input_device = trimmed.to_string();
                st.selected_input = if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                };
            }
            if let Some(sr) = sample_rate {
                st.config.sample_rate = sr.clamp(16_000, 192_000);
            }
            if let Some(bf) = buffer_frames {
                st.config.buffer_frames = bf.clamp(32, 2048);
            }
            let prev_sr = self.host.status_snapshot(&st.fallback_status).sample_rate;
            (
                prev_sr,
                st.config.sample_rate.clamp(16_000, 192_000),
                st.config.buffer_frames.clamp(32, 2048),
                st.selected_output.clone(),
                st.configured_entries.clone(),
                st.config.mlock_samples,
            )
        };

        let switch_output =
            output_device.is_some() || sample_rate.is_some() || buffer_frames.is_some();
        if switch_output {
            let snap = self
                .host
                .start_or_switch_output(out_query, req_sr, req_frames)?;
            {
                let mut st = self.state.lock();
                st.fallback_status = snap.clone();
                st.config.sample_rate = snap.sample_rate;
                st.config.buffer_frames = snap.buffer_frames;
            }
            if snap.sample_rate != prev_sr && !entries.is_empty() {
                let _ = self.reload_soundbanks(&entries, mlock);
            }
        }

        if let Some(inp) = input_device {
            let query = if inp.trim().is_empty() {
                None
            } else {
                Some(inp)
            };
            let _ = self.host.ensure_input_stream(query)?;
        }

        Ok(self.status())
    }

    /// Returns current audio device, latency, xrun, and per-soundbank status.
    pub fn status(&self) -> AudioEngineStatus {
        self.drain_returned_banks();
        let st = self.state.lock();
        let snap = self.host.status_snapshot(&st.fallback_status);
        AudioEngineStatus {
            running: snap.running,
            output_device_name: snap.output_device_name,
            output_is_bluetooth_suspect: snap.output_is_bluetooth_suspect,
            input_device_name: snap.input_device_name,
            sample_rate: snap.sample_rate,
            buffer_frames: snap.buffer_frames,
            estimated_output_latency_ms: snap.estimated_output_latency_ms,
            active_voices: self.telemetry.active_voices(),
            peak_level_db: self.telemetry.peak_level_db(),
            xrun_count: self.telemetry.xrun_count(),
            soundbanks: st.soundbank_statuses.clone(),
        }
    }

    pub fn list_devices(&self) -> AudioDevicesResponse {
        list_audio_devices()
    }

    pub fn set_mic_breath_enabled(&self, enabled: bool) -> Result<(), AudioError> {
        if enabled {
            let query = self.state.lock().selected_input.clone();
            self.host.ensure_input_stream(query)?;
            let mut core = self.mic_core.lock();
            core.breath_enabled = true;
            Ok(())
        } else {
            let should_stop_stream = {
                let mut core = self.mic_core.lock();
                core.breath_enabled = false;
                core.latest_breath = Default::default();
                core.breath_tracker.reset();
                !core.humming_recorder.status().recording
            };
            if should_stop_stream {
                self.host.stop_input_stream();
            }
            Ok(())
        }
    }

    pub fn start_humming_capture(&self) -> Result<HummingCaptureStatus, AudioError> {
        let query = self.state.lock().selected_input.clone();
        self.host.ensure_input_stream(query)?;
        let mut core = self.mic_core.lock();
        Ok(core.humming_recorder.start())
    }

    pub fn stop_humming_capture(&self) -> Result<(HummingCaptureStatus, Vec<u8>), AudioError> {
        let (res, should_stop_stream) = {
            let mut core = self.mic_core.lock();
            let res = core.humming_recorder.stop_and_export_wav();
            (res, !core.breath_enabled)
        };
        if should_stop_stream {
            self.host.stop_input_stream();
        }
        res
    }

    pub fn discard_humming_capture(&self) {
        let should_stop_stream = {
            let mut core = self.mic_core.lock();
            core.humming_recorder.discard();
            !core.breath_enabled
        };
        if should_stop_stream {
            self.host.stop_input_stream();
        }
    }

    pub fn humming_status(&self) -> HummingCaptureStatus {
        self.mic_core.lock().humming_recorder.status()
    }

    pub fn latest_breath(&self) -> BreathTelemetry {
        self.mic_core.lock().latest_breath.to_telemetry()
    }

    /// Deterministic offline rendering when running in headless mode without an active output hardware stream.
    pub fn render_offline(&self, frames: usize) -> Option<Vec<f32>> {
        self.host
            .with_offline_graph(|graph| graph.render_offline(frames))
    }

    fn drain_returned_banks(&self) {
        let mut rx = self.ret_rx.lock();
        while let Ok(old_bank) = rx.pop() {
            drop(old_bank);
        }
    }
}
