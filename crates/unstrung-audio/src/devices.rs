use std::collections::HashSet;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, SampleFormat, Stream, StreamConfig, SupportedBufferSize};
use unstrung_protocol::{AudioDeviceInfo, AudioDevicesResponse};
use parking_lot::{Condvar, Mutex};
use tracing::{debug, warn};

use crate::error::AudioError;
use crate::mic::{BreathState, HummingRecorder, downmix_interleaved_to_mono};
use crate::mixer::{AudioAtomicTelemetry, AudioRenderGraph};

/// Heuristic name matching for high-latency Bluetooth audio devices across all OS platforms.
pub fn is_bluetooth_suspect_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    const KEYWORDS: &[&str] = &[
        "bluetooth",
        "airpods",
        "beats",
        "sony wh-",
        "sony wf-",
        "bose qc",
        "bose quietcomfort",
        "jbl ",
        "buds",
        "a2dp",
        "hands-free",
        "hfp",
        "le audio",
        "headset",
        "bt-",
        "wireless earbuds",
    ];
    KEYWORDS.iter().any(|k| lower.contains(k))
}

#[cfg(target_os = "macos")]
fn macos_bluetooth_device_names() -> HashSet<String> {
    use std::ffi::{CStr, c_void};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AudioObjectPropertyAddress {
        m_selector: u32,
        m_scope: u32,
        m_element: u32,
    }

    const K_AUDIO_OBJECT_SYSTEM_OBJECT: u32 = 1;
    const K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL: u32 = u32::from_be_bytes(*b"glob");
    const K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN: u32 = 0;
    const K_AUDIO_HARDWARE_PROPERTY_DEVICES: u32 = u32::from_be_bytes(*b"dev#");
    const K_AUDIO_DEVICE_PROPERTY_TRANSPORT_TYPE: u32 = u32::from_be_bytes(*b"tran");
    const K_AUDIO_OBJECT_PROPERTY_NAME: u32 = u32::from_be_bytes(*b"lnam");
    const K_AUDIO_DEVICE_TRANSPORT_BLUETOOTH: u32 = u32::from_be_bytes(*b"blue");
    const K_AUDIO_DEVICE_TRANSPORT_BLUETOOTH_LE: u32 = u32::from_be_bytes(*b"blea");
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

    #[link(name = "CoreAudio", kind = "framework")]
    unsafe extern "C" {
        fn AudioObjectGetPropertyDataSize(
            in_object_id: u32,
            in_address: *const AudioObjectPropertyAddress,
            in_qualifier_data_size: u32,
            in_qualifier_data: *const c_void,
            out_data_size: *mut u32,
        ) -> i32;
        fn AudioObjectGetPropertyData(
            in_object_id: u32,
            in_address: *const AudioObjectPropertyAddress,
            in_qualifier_data_size: u32,
            in_qualifier_data: *const c_void,
            io_data_size: *mut u32,
            out_data: *mut c_void,
        ) -> i32;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringGetCString(
            the_string: *const c_void,
            buffer: *mut i8,
            buffer_size: isize,
            encoding: u32,
        ) -> u8;
        fn CFRelease(cf: *const c_void);
    }

    let mut result = HashSet::new();
    let devices_addr = AudioObjectPropertyAddress {
        m_selector: K_AUDIO_HARDWARE_PROPERTY_DEVICES,
        m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
        m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
    };

    unsafe {
        let mut size: u32 = 0;
        if AudioObjectGetPropertyDataSize(
            K_AUDIO_OBJECT_SYSTEM_OBJECT,
            &devices_addr,
            0,
            std::ptr::null(),
            &mut size,
        ) != 0
            || size == 0
        {
            return result;
        }
        let count = size as usize / std::mem::size_of::<u32>();
        let mut devs = vec![0u32; count];
        if AudioObjectGetPropertyData(
            K_AUDIO_OBJECT_SYSTEM_OBJECT,
            &devices_addr,
            0,
            std::ptr::null(),
            &mut size,
            devs.as_mut_ptr().cast(),
        ) != 0
        {
            return result;
        }

        let tran_addr = AudioObjectPropertyAddress {
            m_selector: K_AUDIO_DEVICE_PROPERTY_TRANSPORT_TYPE,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };
        let name_addr = AudioObjectPropertyAddress {
            m_selector: K_AUDIO_OBJECT_PROPERTY_NAME,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };

        for dev_id in devs {
            let mut transport: u32 = 0;
            let mut t_sz = std::mem::size_of::<u32>() as u32;
            if AudioObjectGetPropertyData(
                dev_id,
                &tran_addr,
                0,
                std::ptr::null(),
                &mut t_sz,
                (&mut transport as *mut u32).cast(),
            ) != 0
            {
                continue;
            }
            if transport != K_AUDIO_DEVICE_TRANSPORT_BLUETOOTH
                && transport != K_AUDIO_DEVICE_TRANSPORT_BLUETOOTH_LE
            {
                continue;
            }

            let mut cf_name: *const c_void = std::ptr::null();
            let mut n_sz = std::mem::size_of::<*const c_void>() as u32;
            if AudioObjectGetPropertyData(
                dev_id,
                &name_addr,
                0,
                std::ptr::null(),
                &mut n_sz,
                (&mut cf_name as *mut *const c_void).cast(),
            ) == 0
                && !cf_name.is_null()
            {
                let mut buf = [0i8; 256];
                if CFStringGetCString(
                    cf_name,
                    buf.as_mut_ptr(),
                    buf.len() as isize,
                    K_CF_STRING_ENCODING_UTF8,
                ) != 0
                {
                    let name = CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned();
                    result.insert(name);
                }
                CFRelease(cf_name);
            }
        }
    }
    result
}

#[cfg(not(target_os = "macos"))]
fn macos_bluetooth_device_names() -> HashSet<String> {
    HashSet::new()
}

#[cfg(target_os = "macos")]
pub(crate) fn macos_query_output_latency_ms(
    device_name: &str,
    sample_rate: u32,
    fallback_buffer_frames: u32,
) -> Option<(u32, f32)> {
    use coreaudio_sys::{
        AudioDeviceID, AudioObjectGetPropertyData, AudioObjectGetPropertyDataSize, AudioObjectID,
        AudioObjectPropertyAddress, AudioObjectPropertyElement, AudioObjectPropertyScope,
        AudioObjectPropertySelector, AudioStreamID, kAudioDevicePropertyBufferFrameSize,
        kAudioDevicePropertyLatency, kAudioDevicePropertyNominalSampleRate,
        kAudioDevicePropertySafetyOffset, kAudioDevicePropertyScopeOutput,
        kAudioDevicePropertyStreams, kAudioHardwarePropertyDefaultOutputDevice,
        kAudioHardwarePropertyDevices, kAudioObjectPropertyElementMaster,
        kAudioObjectPropertyName, kAudioObjectPropertyScopeGlobal, kAudioObjectSystemObject,
        kAudioStreamPropertyLatency,
    };
    use std::ffi::{CStr, c_void};
    use std::mem::size_of;

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringGetCString(
            the_string: *const c_void,
            buffer: *mut i8,
            buffer_size: isize,
            encoding: u32,
        ) -> u8;
        fn CFRelease(cf: *const c_void);
    }

    unsafe fn prop_u32(
        obj: AudioObjectID,
        selector: AudioObjectPropertySelector,
        scope: AudioObjectPropertyScope,
        element: AudioObjectPropertyElement,
    ) -> Option<u32> {
        let addr = AudioObjectPropertyAddress {
            mSelector: selector,
            mScope: scope,
            mElement: element,
        };
        let mut val: u32 = 0;
        let mut size = size_of::<u32>() as u32;
        let status = unsafe {
            AudioObjectGetPropertyData(
                obj,
                &addr,
                0,
                std::ptr::null(),
                &mut size,
                (&mut val as *mut u32).cast(),
            )
        };
        (status == 0).then_some(val)
    }

    unsafe fn prop_f64(
        obj: AudioObjectID,
        selector: AudioObjectPropertySelector,
        scope: AudioObjectPropertyScope,
        element: AudioObjectPropertyElement,
    ) -> Option<f64> {
        let addr = AudioObjectPropertyAddress {
            mSelector: selector,
            mScope: scope,
            mElement: element,
        };
        let mut val: f64 = 0.0;
        let mut size = size_of::<f64>() as u32;
        let status = unsafe {
            AudioObjectGetPropertyData(
                obj,
                &addr,
                0,
                std::ptr::null(),
                &mut size,
                (&mut val as *mut f64).cast(),
            )
        };
        (status == 0 && val.is_finite() && val > 0.0).then_some(val)
    }

    unsafe fn device_output_streams(dev_id: AudioDeviceID) -> Vec<AudioStreamID> {
        let addr = AudioObjectPropertyAddress {
            mSelector: kAudioDevicePropertyStreams,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMaster,
        };
        let mut size: u32 = 0;
        if unsafe {
            AudioObjectGetPropertyDataSize(dev_id, &addr, 0, std::ptr::null(), &mut size)
        } != 0
            || size == 0
        {
            return Vec::new();
        }
        let count = size as usize / size_of::<AudioStreamID>();
        let mut streams: Vec<AudioStreamID> = vec![0; count];
        if unsafe {
            AudioObjectGetPropertyData(
                dev_id,
                &addr,
                0,
                std::ptr::null(),
                &mut size,
                streams.as_mut_ptr().cast(),
            )
        } != 0
        {
            return Vec::new();
        }
        streams
    }

    unsafe fn device_name_string(dev_id: AudioDeviceID) -> Option<String> {
        let addr = AudioObjectPropertyAddress {
            mSelector: kAudioObjectPropertyName,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMaster,
        };
        let mut cf_name: *const c_void = std::ptr::null();
        let mut size = size_of::<*const c_void>() as u32;
        let status = unsafe {
            AudioObjectGetPropertyData(
                dev_id,
                &addr,
                0,
                std::ptr::null(),
                &mut size,
                (&mut cf_name as *mut *const c_void).cast(),
            )
        };
        if status != 0 || cf_name.is_null() {
            return None;
        }
        let mut buf = [0i8; 256];
        let ok = unsafe {
            CFStringGetCString(
                cf_name,
                buf.as_mut_ptr(),
                buf.len() as isize,
                K_CF_STRING_ENCODING_UTF8,
            )
        };
        unsafe { CFRelease(cf_name) };
        if ok != 0 {
            Some(
                unsafe { CStr::from_ptr(buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned(),
            )
        } else {
            None
        }
    }

    unsafe {
        let trimmed = device_name.trim();
        let target_dev_id: Option<AudioDeviceID> = if trimmed.is_empty() {
            prop_u32(
                kAudioObjectSystemObject,
                kAudioHardwarePropertyDefaultOutputDevice,
                kAudioObjectPropertyScopeGlobal,
                kAudioObjectPropertyElementMaster,
            )
        } else {
            let devs_addr = AudioObjectPropertyAddress {
                mSelector: kAudioHardwarePropertyDevices,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMaster,
            };
            let mut size: u32 = 0;
            let mut matched = None;
            if AudioObjectGetPropertyDataSize(
                kAudioObjectSystemObject,
                &devs_addr,
                0,
                std::ptr::null(),
                &mut size,
            ) == 0
                && size > 0
            {
                let count = size as usize / size_of::<AudioDeviceID>();
                let mut devs: Vec<AudioDeviceID> = vec![0; count];
                if AudioObjectGetPropertyData(
                    kAudioObjectSystemObject,
                    &devs_addr,
                    0,
                    std::ptr::null(),
                    &mut size,
                    devs.as_mut_ptr().cast(),
                ) == 0
                {
                    for dev_id in devs {
                        if device_output_streams(dev_id).is_empty() {
                            continue;
                        }
                        if let Some(name) = device_name_string(dev_id)
                            && name == trimmed
                        {
                            matched = Some(dev_id);
                            break;
                        }
                    }
                }
            }
            matched
        };

        let dev_id = target_dev_id?;
        let streams = device_output_streams(dev_id);

        let hw_buf_opt = prop_u32(
            dev_id,
            kAudioDevicePropertyBufferFrameSize,
            kAudioDevicePropertyScopeOutput,
            kAudioObjectPropertyElementMaster,
        )
        .or_else(|| {
            prop_u32(
                dev_id,
                kAudioDevicePropertyBufferFrameSize,
                kAudioObjectPropertyScopeGlobal,
                kAudioObjectPropertyElementMaster,
            )
        })
        .filter(|&f| f > 0);

        let dev_lat_opt = prop_u32(
            dev_id,
            kAudioDevicePropertyLatency,
            kAudioDevicePropertyScopeOutput,
            kAudioObjectPropertyElementMaster,
        );
        let safety_opt = prop_u32(
            dev_id,
            kAudioDevicePropertySafetyOffset,
            kAudioDevicePropertyScopeOutput,
            kAudioObjectPropertyElementMaster,
        );
        let stream_lat_opt = streams.first().and_then(|&sid| {
            prop_u32(
                sid,
                kAudioStreamPropertyLatency,
                kAudioObjectPropertyScopeGlobal,
                kAudioObjectPropertyElementMaster,
            )
        });

        if hw_buf_opt.is_none()
            && dev_lat_opt.is_none()
            && safety_opt.is_none()
            && stream_lat_opt.is_none()
        {
            return None;
        }

        let buf_frames = hw_buf_opt.unwrap_or(fallback_buffer_frames.max(1));
        let dev_lat = dev_lat_opt.unwrap_or(0);
        let safety_offset = safety_opt.unwrap_or(0);
        let stream_lat = stream_lat_opt.unwrap_or(0);

        let sr_hz = prop_f64(
            dev_id,
            kAudioDevicePropertyNominalSampleRate,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMaster,
        )
        .unwrap_or(sample_rate.max(1) as f64);

        let total_frames = buf_frames
            .saturating_add(dev_lat)
            .saturating_add(safety_offset)
            .saturating_add(stream_lat);
        let latency_ms = (total_frames as f64 / sr_hz) * 1000.0;
        let rounded_ms = ((latency_ms * 100.0).round() / 100.0) as f32;
        Some((buf_frames, rounded_ms))
    }
}

fn query_real_output_latency_ms(
    device_name: &str,
    sample_rate: u32,
    fallback_buffer_frames: u32,
) -> (u32, f32) {
    #[cfg(target_os = "macos")]
    {
        if let Some(res) = macos_query_output_latency_ms(device_name, sample_rate, fallback_buffer_frames) {
            return res;
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = device_name;

    let latency_ms = (fallback_buffer_frames as f32 / sample_rate.max(1) as f32) * 1000.0;
    (fallback_buffer_frames, (latency_ms * 100.0).round() / 100.0)
}

fn is_bluetooth_device(name: &str, bt_hardware_names: &HashSet<String>) -> bool {
    bt_hardware_names.contains(name) || is_bluetooth_suspect_name(name)
}

/// Enumerates system audio output and input devices using `cpal`, returning explicit errors on host failure.
pub fn try_list_audio_devices() -> Result<AudioDevicesResponse, AudioError> {
    let host = cpal::default_host();
    let bt_names = macos_bluetooth_device_names();

    let default_out_name = host
        .default_output_device()
        .and_then(|d| d.name().ok());
    let default_in_name = host
        .default_input_device()
        .and_then(|d| d.name().ok());

    let mut output_devices = Vec::new();
    let out_iter = host.output_devices().map_err(|e| AudioError::AudioDeviceError {
        reason: format!("failed to enumerate audio output devices: {e}"),
        detail: None,
        action_hint: None,
    })?;

    for dev in out_iter {
        let name = dev.name().unwrap_or_else(|_| "Unknown Output Device".to_string());
        let (sample_rate, channels) = dev
            .default_output_config()
            .map(|c| (c.sample_rate().0, c.channels()))
            .unwrap_or((48_000, 2));
        let is_default = default_out_name.as_deref() == Some(name.as_str());
        let is_bluetooth_suspect = is_bluetooth_device(&name, &bt_names);
        output_devices.push(AudioDeviceInfo {
            id: name.clone(),
            name,
            is_default,
            is_bluetooth_suspect,
            sample_rate,
            channels,
        });
    }

    let mut input_devices = Vec::new();
    let in_iter = host.input_devices().map_err(|e| AudioError::MicUnavailable {
        reason: format!("failed to enumerate audio input devices: {e}"),
        detail: None,
        action_hint: None,
    })?;

    for dev in in_iter {
        let name = dev.name().unwrap_or_else(|_| "Unknown Input Device".to_string());
        let (sample_rate, channels) = dev
            .default_input_config()
            .map(|c| (c.sample_rate().0, c.channels()))
            .unwrap_or((48_000, 1));
        let is_default = default_in_name.as_deref() == Some(name.as_str());
        let is_bluetooth_suspect = is_bluetooth_device(&name, &bt_names);
        input_devices.push(AudioDeviceInfo {
            id: name.clone(),
            name,
            is_default,
            is_bluetooth_suspect,
            sample_rate,
            channels,
        });
    }

    Ok(AudioDevicesResponse {
        output_devices,
        input_devices,
    })
}

/// Lists system audio devices gracefully (returning empty lists in headless CI environments).
pub fn list_audio_devices() -> AudioDevicesResponse {
    try_list_audio_devices().unwrap_or(AudioDevicesResponse {
        output_devices: Vec::new(),
        input_devices: Vec::new(),
    })
}

#[derive(Debug, Clone)]
pub struct StreamStatusSnapshot {
    pub running: bool,
    pub output_device_name: String,
    pub output_is_bluetooth_suspect: bool,
    pub input_device_name: String,
    pub sample_rate: u32,
    pub buffer_frames: u32,
    pub estimated_output_latency_ms: f32,
}

/// Shared microphone DSP core accessed non-blockingly (`try_lock`) from the input stream callback.
pub(crate) struct MicCaptureCore {
    pub breath_tracker: crate::mic::BreathTracker,
    pub humming_recorder: HummingRecorder,
    pub breath_enabled: bool,
    pub latest_breath: BreathState,
    mono_scratch: Vec<f32>,
}

impl MicCaptureCore {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            breath_tracker: crate::mic::BreathTracker::new(sample_rate),
            humming_recorder: HummingRecorder::new(sample_rate),
            breath_enabled: false,
            latest_breath: BreathState::default(),
            mono_scratch: Vec::with_capacity(4096),
        }
    }

    pub fn reconfigure_sample_rate(&mut self, sample_rate: u32) {
        let sr = sample_rate.max(8_000);
        if self.breath_tracker.sample_rate() != sr {
            self.breath_tracker = crate::mic::BreathTracker::new(sr);
        }
        self.humming_recorder.reconfigure_sample_rate(sr);
    }

    pub fn process_input_interleaved(&mut self, input: &[f32], channels: usize) {
        downmix_interleaved_to_mono(input, channels, &mut self.mono_scratch);
        if self.mono_scratch.is_empty() {
            return;
        }
        if self.breath_enabled {
            self.latest_breath = self.breath_tracker.process_samples(&self.mono_scratch);
        }
        self.humming_recorder.push_samples(&self.mono_scratch);
    }
}

enum HostCommand {
    StartOrSwitchOutput {
        device_query: Option<String>,
        preferred_sr: u32,
        buffer_frames: u32,
        reply: SyncSender<Result<StreamStatusSnapshot, AudioError>>,
    },
    EnsureInputStream {
        device_query: Option<String>,
        reply: SyncSender<Result<String, AudioError>>,
    },
    StopInputStream {
        reply: SyncSender<()>,
    },
    Snapshot {
        reply: SyncSender<StreamStatusSnapshot>,
    },
    Shutdown,
}

/// Manages `!Send` `cpal::Stream` instances on a dedicated audio host thread so `AudioEngine` is `Send + Sync`.
pub(crate) struct AudioStreamHost {
    cmd_tx: Sender<HostCommand>,
    graph_slot: Arc<(Mutex<Option<AudioRenderGraph>>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl AudioStreamHost {
    pub fn spawn(
        initial_graph: AudioRenderGraph,
        telemetry: Arc<AudioAtomicTelemetry>,
        mic_core: Arc<Mutex<MicCaptureCore>>,
        initial_status: StreamStatusSnapshot,
    ) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<HostCommand>();
        let graph_slot = Arc::new((Mutex::new(Some(initial_graph)), Condvar::new()));
        let graph_slot_bg = Arc::clone(&graph_slot);

        let worker = thread::Builder::new()
            .name("unstrung-audio-host".to_string())
            .spawn(move || {
                host_thread_loop(cmd_rx, graph_slot_bg, telemetry, mic_core, initial_status);
            })
            .expect("failed to spawn unstrung-audio-host thread");

        Self {
            cmd_tx,
            graph_slot,
            worker: Some(worker),
        }
    }

    pub fn start_or_switch_output(
        &self,
        device_query: Option<String>,
        preferred_sr: u32,
        buffer_frames: u32,
    ) -> Result<StreamStatusSnapshot, AudioError> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(HostCommand::StartOrSwitchOutput {
                device_query,
                preferred_sr,
                buffer_frames,
                reply: tx,
            })
            .map_err(|_| AudioError::AudioDeviceError {
                reason: "audio host thread stopped unexpectedly".to_string(),
                detail: None,
                action_hint: None,
            })?;
        rx.recv().map_err(|_| AudioError::AudioDeviceError {
            reason: "audio host thread failed to respond".to_string(),
            detail: None,
            action_hint: None,
        })?
    }

    pub fn ensure_input_stream(&self, device_query: Option<String>) -> Result<String, AudioError> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(HostCommand::EnsureInputStream {
                device_query,
                reply: tx,
            })
            .map_err(|_| AudioError::MicUnavailable {
                reason: "audio host thread stopped unexpectedly".to_string(),
                detail: None,
                action_hint: None,
            })?;
        rx.recv().map_err(|_| AudioError::MicUnavailable {
            reason: "audio host thread failed to respond".to_string(),
            detail: None,
            action_hint: None,
        })?
    }

    pub fn stop_input_stream(&self) {
        let (tx, rx) = mpsc::sync_channel(1);
        if self.cmd_tx.send(HostCommand::StopInputStream { reply: tx }).is_ok() {
            let _ = rx.recv();
        }
    }

    pub fn status_snapshot(&self, fallback: &StreamStatusSnapshot) -> StreamStatusSnapshot {
        let (tx, rx) = mpsc::sync_channel(1);
        if self.cmd_tx.send(HostCommand::Snapshot { reply: tx }).is_ok()
            && let Ok(snap) = rx.recv()
        {
            return snap;
        }
        fallback.clone()
    }

    /// Accesses the `AudioRenderGraph` directly ONLY when no live stream owns it (e.g. headless CI offline render).
    pub fn with_offline_graph<R>(&self, f: impl FnOnce(&mut AudioRenderGraph) -> R) -> Option<R> {
        let mut guard = self.graph_slot.0.lock();
        guard.as_mut().map(f)
    }
}

impl Drop for AudioStreamHost {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(HostCommand::Shutdown);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

struct GraphStreamGuard {
    graph: Option<AudioRenderGraph>,
    slot: Arc<(Mutex<Option<AudioRenderGraph>>, Condvar)>,
}

impl Drop for GraphStreamGuard {
    fn drop(&mut self) {
        if let Some(graph) = self.graph.take() {
            let mut lock = self.slot.0.lock();
            *lock = Some(graph);
            self.slot.1.notify_all();
        }
    }
}

fn host_thread_loop(
    cmd_rx: Receiver<HostCommand>,
    graph_slot: Arc<(Mutex<Option<AudioRenderGraph>>, Condvar)>,
    telemetry: Arc<AudioAtomicTelemetry>,
    mic_core: Arc<Mutex<MicCaptureCore>>,
    mut status: StreamStatusSnapshot,
) {
    let mut output_stream: Option<Stream> = None;
    let mut input_stream: Option<Stream> = None;

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            HostCommand::StartOrSwitchOutput {
                device_query,
                preferred_sr,
                buffer_frames,
                reply,
            } => {
                // Drop existing stream first so callback cleanly returns AudioRenderGraph via GraphStreamGuard.
                if let Some(old_stream) = output_stream.take() {
                    drop(old_stream);
                }

                // Wait briefly for driver teardown to return the graph.
                let graph = {
                    let mut lock = graph_slot.0.lock();
                    if lock.is_none() {
                        let _ = graph_slot
                            .1
                            .wait_for(&mut lock, Duration::from_millis(500));
                    }
                    lock.take()
                };

                let Some(render_graph) = graph else {
                    let _ = reply.send(Err(AudioError::AudioDeviceError {
                        reason: "render graph unavailable during output stream switch".to_string(),
                        detail: None,
                        action_hint: None,
                    }));
                    continue;
                };

                match build_and_start_output_stream(
                    device_query.as_deref(),
                    preferred_sr,
                    buffer_frames,
                    render_graph,
                    Arc::clone(&graph_slot),
                    Arc::clone(&telemetry),
                ) {
                    Ok((stream, new_out_status)) => {
                        output_stream = Some(stream);
                        status.running = true;
                        status.output_device_name = new_out_status.output_device_name;
                        status.output_is_bluetooth_suspect = new_out_status.output_is_bluetooth_suspect;
                        status.sample_rate = new_out_status.sample_rate;
                        status.buffer_frames = new_out_status.buffer_frames;
                        status.estimated_output_latency_ms = new_out_status.estimated_output_latency_ms;
                        telemetry.set_stream_params(status.sample_rate, status.buffer_frames);
                        let _ = reply.send(Ok(status.clone()));
                    }
                    Err(err_box) => {
                        let (returned_graph, err) = *err_box;
                        {
                            let mut lock = graph_slot.0.lock();
                            *lock = Some(returned_graph);
                            graph_slot.1.notify_all();
                        }
                        status.running = false;
                        let _ = reply.send(Err(err));
                    }
                }
            }
            HostCommand::EnsureInputStream {
                device_query,
                reply,
            } => {
                if input_stream.is_some() && device_query.is_none() {
                    let _ = reply.send(Ok(status.input_device_name.clone()));
                    continue;
                }
                input_stream = None;
                match build_and_start_input_stream(device_query.as_deref(), Arc::clone(&mic_core)) {
                    Ok((stream, dev_name)) => {
                        input_stream = Some(stream);
                        status.input_device_name = dev_name.clone();
                        let _ = reply.send(Ok(dev_name));
                    }
                    Err(e) => {
                        let _ = reply.send(Err(e));
                    }
                }
            }
            HostCommand::StopInputStream { reply } => {
                input_stream = None;
                let _ = reply.send(());
            }
            HostCommand::Snapshot { reply } => {
                let _ = reply.send(status.clone());
            }
            HostCommand::Shutdown => {
                drop(output_stream);
                drop(input_stream);
                break;
            }
        }
    }
}

fn find_output_device(query: Option<&str>) -> Result<cpal::Device, AudioError> {
    let host = cpal::default_host();
    let trimmed = query.map(str::trim).filter(|s| !s.is_empty());
    if let Some(target) = trimmed {
        let devices = host
            .output_devices()
            .map_err(|e| AudioError::AudioDeviceError {
                reason: format!("failed to list output devices: {e}"),
                detail: None,
                action_hint: None,
            })?;
        let mut all = Vec::new();
        for dev in devices {
            if let Ok(name) = dev.name() {
                if name == target {
                    return Ok(dev);
                }
                all.push((name, dev));
            }
        }
        if let Some((_, dev)) = all
            .into_iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(target))
        {
            return Ok(dev);
        }
        return Err(AudioError::AudioDeviceError {
            reason: format!("requested output audio device '{target}' not found"),
            detail: None,
            action_hint: Some("Call GET /api/v1/audio/devices to inspect available device names.".to_string()),
        });
    }

    host.default_output_device()
        .ok_or_else(|| AudioError::AudioDeviceError {
            reason: "no default audio output device available".to_string(),
            detail: None,
            action_hint: Some("Connect headphones, speakers, or an audio interface.".to_string()),
        })
}

fn find_input_device(query: Option<&str>) -> Result<cpal::Device, AudioError> {
    let host = cpal::default_host();
    let trimmed = query.map(str::trim).filter(|s| !s.is_empty());
    if let Some(target) = trimmed {
        let devices = host
            .input_devices()
            .map_err(|e| AudioError::MicUnavailable {
                reason: format!("failed to list input devices: {e}"),
                detail: None,
                action_hint: None,
            })?;
        let mut all = Vec::new();
        for dev in devices {
            if let Ok(name) = dev.name() {
                if name == target {
                    return Ok(dev);
                }
                all.push((name, dev));
            }
        }
        if let Some((_, dev)) = all
            .into_iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(target))
        {
            return Ok(dev);
        }
        return Err(AudioError::MicUnavailable {
            reason: format!("requested microphone input device '{target}' not found"),
            detail: None,
            action_hint: Some("Select an available input device from GET /api/v1/audio/devices.".to_string()),
        });
    }

    host.default_input_device()
        .ok_or_else(|| AudioError::MicUnavailable {
            reason: "no default microphone input device available".to_string(),
            detail: None,
            action_hint: Some("Connect a microphone to record humming or breath control.".to_string()),
        })
}

fn build_and_start_output_stream(
    device_query: Option<&str>,
    preferred_sr: u32,
    requested_buffer_frames: u32,
    graph: AudioRenderGraph,
    graph_slot: Arc<(Mutex<Option<AudioRenderGraph>>, Condvar)>,
    telemetry: Arc<AudioAtomicTelemetry>,
) -> Result<(Stream, StreamStatusSnapshot), Box<(AudioRenderGraph, AudioError)>> {
    let device = match find_output_device(device_query) {
        Ok(d) => d,
        Err(e) => return Err(Box::new((graph, e))),
    };

    let dev_name = device
        .name()
        .unwrap_or_else(|_| "Audio Output".to_string());
    let bt_names = macos_bluetooth_device_names();
    let is_bt = is_bluetooth_device(&dev_name, &bt_names);

    let default_cfg = match device.default_output_config() {
        Ok(c) => c,
        Err(e) => {
            return Err(Box::new((
                graph,
                AudioError::AudioDeviceError {
                    reason: format!("failed to query output config for '{dev_name}': {e}"),
                    detail: None,
                    action_hint: None,
                },
            )));
        }
    };

    let (mut target_sr, target_channels, supports_fixed) = select_output_params(
        &device,
        &default_cfg,
        preferred_sr.clamp(16_000, 192_000),
        requested_buffer_frames.clamp(32, 2048),
    );
    let default_sr = default_cfg.sample_rate().0;
    let desired_frames = requested_buffer_frames.clamp(32, 2048);

    let mut attempts: Vec<(u32, BufferSize, u32)> = Vec::with_capacity(3);
    if supports_fixed {
        attempts.push((target_sr, BufferSize::Fixed(desired_frames), desired_frames));
    }
    attempts.push((target_sr, BufferSize::Default, 512));
    if target_sr != default_sr {
        attempts.push((default_sr, BufferSize::Default, 512));
    }

    let mut actual_buffer_frames = 512u32;
    let mut current_graph = Some(graph);
    let mut active_stream: Option<Stream> = None;
    let mut errors: Vec<String> = Vec::new();

    for (cand_sr, cand_buf, est_frames) in attempts {
        let mut g = current_graph
            .take()
            .expect("render graph must exist for next stream attempt");
        g.set_sample_rate(cand_sr);
        let cfg = StreamConfig {
            channels: target_channels,
            sample_rate: cpal::SampleRate(cand_sr),
            buffer_size: cand_buf,
        };
        match try_build_output_stream_f32(
            &device,
            &cfg,
            cand_sr,
            target_channels as usize,
            g,
            Arc::clone(&graph_slot),
            Arc::clone(&telemetry),
        ) {
            Ok(s) => {
                target_sr = cand_sr;
                actual_buffer_frames = est_frames;
                active_stream = Some(s);
                break;
            }
            Err(err_box) => {
                let (recovered, err) = *err_box;
                current_graph = Some(recovered);
                errors.push(err.to_string());
            }
        }
    }

    let Some(stream) = active_stream else {
        let recovered = current_graph
            .take()
            .unwrap_or_else(|| AudioRenderGraph::new(target_sr, Arc::clone(&telemetry)));
        return Err(Box::new((
            recovered,
            AudioError::AudioDeviceError {
                reason: format!("failed opening output stream on '{dev_name}'"),
                detail: Some(errors.join("; ")),
                action_hint: None,
            },
        )));
    };

    if let Err(e) = stream.play() {
        drop(stream);
        let mut lock = graph_slot.0.lock();
        if lock.is_none() {
            let _ = graph_slot.1.wait_for(&mut lock, Duration::from_millis(500));
        }
        let recovered = lock
            .take()
            .unwrap_or_else(|| AudioRenderGraph::new(target_sr, Arc::clone(&telemetry)));
        return Err(Box::new((
            recovered,
            AudioError::AudioDeviceError {
                reason: format!("failed starting output stream on '{dev_name}': {e}"),
                detail: None,
                action_hint: None,
            },
        )));
    }

    let (actual_buffer_frames, estimated_output_latency_ms) =
        query_real_output_latency_ms(&dev_name, target_sr, actual_buffer_frames);
    debug!(
        device = %dev_name,
        sample_rate = target_sr,
        buffer_frames = actual_buffer_frames,
        estimated_output_latency_ms,
        is_bt,
        "UNSTRUNG audio output stream active"
    );

    Ok((
        stream,
        StreamStatusSnapshot {
            running: true,
            output_device_name: dev_name,
            output_is_bluetooth_suspect: is_bt,
            input_device_name: String::new(),
            sample_rate: target_sr,
            buffer_frames: actual_buffer_frames,
            estimated_output_latency_ms,
        },
    ))
}

fn select_output_params(
    device: &cpal::Device,
    default_cfg: &cpal::SupportedStreamConfig,
    preferred_sr: u32,
    desired_frames: u32,
) -> (u32, u16, bool) {
    let default_sr = default_cfg.sample_rate().0;
    let default_ch = default_cfg.channels().clamp(1, 2);

    let Ok(ranges) = device.supported_output_configs() else {
        return (default_sr, default_ch, false);
    };

    let mut chosen_sr = default_sr;
    let mut chosen_ch = default_ch;
    let mut supports_fixed = false;
    let mut best_score = -1i32;

    for r in ranges {
        if r.sample_format() != SampleFormat::F32 {
            continue;
        }
        let sr_ok = preferred_sr >= r.min_sample_rate().0 && preferred_sr <= r.max_sample_rate().0;
        let cand_sr = if sr_ok { preferred_sr } else { default_sr };
        let cand_ch = r.channels().clamp(1, 2);
        let fixed_ok = match r.buffer_size() {
            SupportedBufferSize::Range { min, max } => {
                desired_frames >= *min && desired_frames <= *max
            }
            SupportedBufferSize::Unknown => false,
        };

        let score = (if cand_ch == 2 { 4 } else { 0 })
            + (if sr_ok { 2 } else { 0 })
            + (if fixed_ok { 1 } else { 0 });
        if score > best_score {
            best_score = score;
            chosen_sr = cand_sr;
            chosen_ch = cand_ch;
            supports_fixed = fixed_ok;
        }
    }

    (chosen_sr, chosen_ch, supports_fixed)
}

fn try_build_output_stream_f32(
    device: &cpal::Device,
    config: &StreamConfig,
    sample_rate: u32,
    channels: usize,
    graph: AudioRenderGraph,
    graph_slot: Arc<(Mutex<Option<AudioRenderGraph>>, Condvar)>,
    telemetry: Arc<AudioAtomicTelemetry>,
) -> Result<Stream, Box<(AudioRenderGraph, cpal::BuildStreamError)>> {
    let mut guard = GraphStreamGuard {
        graph: Some(graph),
        slot: Arc::clone(&graph_slot),
    };
    let telem_err = Arc::clone(&telemetry);
    let telem_cb = Arc::clone(&telemetry);

    let res = device.build_output_stream(
        config,
        move |data: &mut [f32], _info: &cpal::OutputCallbackInfo| {
            let t0 = Instant::now();
            if let Some(graph) = guard.graph.as_mut() {
                graph.render_interleaved(data, channels);
            } else {
                data.fill(0.0);
            }
            let frames = data.len() / channels.max(1);
            let quantum_ns = (frames as f64 / sample_rate.max(1) as f64) * 1_000_000_000.0;
            if t0.elapsed().as_nanos() as f64 > quantum_ns * 1.5 && quantum_ns > 0.0 {
                telem_cb.record_xrun();
            }
        },
        move |err| {
            warn!("audio output stream error: {err}");
            telem_err.record_xrun();
        },
        None,
    );

    match res {
        Ok(stream) => Ok(stream),
        Err(e) => {
            let mut lock = graph_slot.0.lock();
            if lock.is_none() {
                let _ = graph_slot.1.wait_for(&mut lock, Duration::from_millis(200));
            }
            let recovered = lock
                .take()
                .unwrap_or_else(|| AudioRenderGraph::new(sample_rate, telemetry));
            Err(Box::new((recovered, e)))
        }
    }
}

fn build_and_start_input_stream(
    device_query: Option<&str>,
    mic_core: Arc<Mutex<MicCaptureCore>>,
) -> Result<(Stream, String), AudioError> {
    let device = find_input_device(device_query)?;
    let dev_name = device
        .name()
        .unwrap_or_else(|_| "Microphone Input".to_string());
    let default_cfg = device
        .default_input_config()
        .map_err(|e| AudioError::MicUnavailable {
            reason: format!("failed to query input format for '{dev_name}': {e}"),
            detail: None,
            action_hint: None,
        })?;

    let sample_rate = default_cfg.sample_rate().0;
    let channels = default_cfg.channels().max(1);
    let config = StreamConfig {
        channels,
        sample_rate: cpal::SampleRate(sample_rate),
        buffer_size: BufferSize::Default,
    };

    mic_core.lock().reconfigure_sample_rate(sample_rate);

    let mic_cb = Arc::clone(&mic_core);
    let ch_usize = channels as usize;
    let stream = device
        .build_input_stream(
            &config,
            move |data: &[f32], _info: &cpal::InputCallbackInfo| {
                if let Some(mut core) = mic_cb.try_lock() {
                    core.process_input_interleaved(data, ch_usize);
                }
            },
            move |err| {
                warn!("audio input stream error: {err}");
            },
            None,
        )
        .map_err(|e| AudioError::MicUnavailable {
            reason: format!("failed to build microphone input stream on '{dev_name}': {e}"),
            detail: None,
            action_hint: None,
        })?;

    stream.play().map_err(|e| AudioError::MicUnavailable {
        reason: format!("failed to start microphone stream on '{dev_name}': {e}"),
        detail: None,
        action_hint: None,
    })?;

    Ok((stream, dev_name))
}
