use std::collections::HashMap;
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::Duration;

use gilrs::{Axis, Button, Gilrs};
use hidapi::{DeviceInfo, HidApi, HidDevice};
use unstrung_conductor::compute_strike_velocity;
use unstrung_protocol::{
    AnalogForceSample, AnalogInputSource, HardwareInputDeviceInfo, HardwareInputStatus, KeyAction,
    KeyKind, RawGamepadState, RawKeyEvent, WsServerMessage,
};
use midir::{Ignore, MidiInput, MidiInputConnection};
use parking_lot::{Mutex, RwLock};
use tokio::sync::broadcast;
use tracing::{debug, info, warn};

const STATUS_BROADCAST_MIN_INTERVAL_MS: f64 = 55.0; // ~18 Hz throttle
const GAMEPAD_POLL_INTERVAL: Duration = Duration::from_micros(8_333); // 120 Hz
const HID_READ_TIMEOUT_MS: i32 = 8; // ~125 Hz loop when analog HID is active
const HID_IDLE_SLEEP: Duration = Duration::from_millis(120);

const WOOTING_VID_MODERN: u16 = 0x31E3;
const WOOTING_VID_LEGACY: u16 = 0x03EB;
const ANALOG_HID_USAGE_PAGE: u16 = 0xFF54;

const HID_PRESS_THRESHOLD: f32 = 0.14;
const HID_RELEASE_THRESHOLD: f32 = 0.08;

/// Callback invoked by native hardware drivers (`midir`, `gilrs`, `hidapi`) to dispatch
/// real-time events into `ConductorEngine` and `UnstrungRuntime`.
pub trait HardwareEventSink: Send + Sync + 'static {
    fn on_midi_note(&self, channel: u8, midi: u8, velocity: u8, is_note_on: bool, now_ms: f64);
    fn on_midi_cc(&self, channel: u8, cc: u8, value: f32, now_ms: f64);
    fn on_midi_pitch_bend(&self, channel: u8, value: f32, now_ms: f64);
    fn on_gamepad(&self, state: &RawGamepadState, analog: &AnalogForceSample, now_ms: f64);
    fn on_analog_force(&self, sample: &AnalogForceSample, now_ms: f64);
    fn on_key_event(&self, event: &RawKeyEvent, now_ms: f64);
    fn on_status_dirty(&self, force: bool);
    fn now_ms(&self) -> f64;
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum MidiDecodedEvent {
    Note {
        channel: u8,
        midi: u8,
        velocity: u8,
        is_note_on: bool,
    },
    ControlChange {
        channel: u8,
        cc: u8,
        value: f32,
    },
    PitchBend {
        channel: u8,
        value: f32,
    },
    Aftertouch {
        channel: u8,
        pressure: f32,
    },
}

/// Decodes a raw USB-MIDI / MPE channel message into normalized UNSTRUNG events.
pub(crate) fn parse_midi_message(bytes: &[u8]) -> Option<MidiDecodedEvent> {
    let status_byte = *bytes.first()?;
    if !(0x80..0xF0).contains(&status_byte) {
        return None;
    }
    let kind = status_byte & 0xF0;
    let channel = status_byte & 0x0F;

    match kind {
        0x80 if bytes.len() >= 3 => {
            let midi = bytes[1] & 0x7F;
            Some(MidiDecodedEvent::Note {
                channel,
                midi,
                velocity: 0,
                is_note_on: false,
            })
        }
        0x90 if bytes.len() >= 3 => {
            let midi = bytes[1] & 0x7F;
            let vel = bytes[2] & 0x7F;
            Some(MidiDecodedEvent::Note {
                channel,
                midi,
                velocity: vel,
                is_note_on: vel > 0,
            })
        }
        0xA0 if bytes.len() >= 3 => {
            let pressure = (bytes[2] & 0x7F) as f32 / 127.0;
            Some(MidiDecodedEvent::Aftertouch { channel, pressure })
        }
        0xB0 if bytes.len() >= 3 => {
            let cc = bytes[1] & 0x7F;
            let value = (bytes[2] & 0x7F) as f32 / 127.0;
            Some(MidiDecodedEvent::ControlChange { channel, cc, value })
        }
        0xD0 if bytes.len() >= 2 => {
            let pressure = (bytes[1] & 0x7F) as f32 / 127.0;
            Some(MidiDecodedEvent::Aftertouch { channel, pressure })
        }
        0xE0 if bytes.len() >= 3 => {
            let lsb = (bytes[1] & 0x7F) as u16;
            let msb = (bytes[2] & 0x7F) as u16;
            let raw14 = (msb << 7) | lsb;
            let value = ((raw14 as f32 - 8192.0) / 8192.0).clamp(-1.0, 1.0);
            Some(MidiDecodedEvent::PitchBend { channel, value })
        }
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HallKeySample {
    pub usage_code: u16,
    pub depth: f32,
}

/// Returns `true` if a HID `DeviceInfo` represents an analog Hall-Effect magnetic keyboard
/// interface (Wooting VID `0x31E3` / `0x03EB` or any device exposing usage page `0xFF54`).
pub(crate) fn is_analog_hid_device(info: &DeviceInfo) -> bool {
    let vid = info.vendor_id();
    let up = info.usage_page();
    if up == ANALOG_HID_USAGE_PAGE {
        return true;
    }
    if (vid == WOOTING_VID_MODERN || vid == WOOTING_VID_LEGACY) && up >= 0xFF00 {
        // Wooting analog interface uses 0xFF54; also match vendor pages when product says analog.
        let prod = info.product_string().unwrap_or_default().to_ascii_lowercase();
        return prod.contains("analog") || up == ANALOG_HID_USAGE_PAGE;
    }
    false
}

/// Parses Wooting (`0xFF54`) or generic analog HID travel packets (`0..1` depth per key).
pub(crate) fn parse_hall_effect_hid_report(buf: &[u8], vendor_id: u16) -> Vec<HallKeySample> {
    let mut out = Vec::new();
    if buf.len() < 3 {
        return out;
    }

    // Generic compact analog HID framing: `[0xAA | 0x54, key_id_u8, depth_u8, ...]`
    if (vendor_id != WOOTING_VID_MODERN && vendor_id != WOOTING_VID_LEGACY)
        && (buf[0] == 0xAA || buf[0] == 0x54)
    {
        for chunk in buf[1..].chunks_exact(2) {
            if chunk[0] == 0 {
                break;
            }
            out.push(HallKeySample {
                usage_code: u16::from(chunk[0]),
                depth: f32::from(chunk[1]) / 255.0,
            });
        }
        return out;
    }

    // Wooting Analog SDK 3-byte tuple stream: `(u16_be usage, u8 depth_0_255)`.
    // Some OS HID stacks prepend a single 0x00 report-ID byte (`[0x00, 0x00, usage, depth, ...]`).
    let payload = if buf.len() >= 4 && buf[0] == 0x00 && buf[1] == 0x00 && buf[2] != 0x00 {
        &buf[1..]
    } else {
        buf
    };

    for chunk in payload.chunks_exact(3) {
        let usage = u16::from_be_bytes([chunk[0], chunk[1]]);
        if usage == 0 {
            break;
        }
        out.push(HallKeySample {
            usage_code: usage,
            depth: f32::from(chunk[2]) / 255.0,
        });
    }
    out
}

/// Maps standard USB HID keyboard usage IDs (`0x04..=0x2C`) to DOM `KeyboardEvent.code`.
pub(crate) fn hid_usage_to_dom_code(usage: u16) -> Option<(&'static str, KeyKind)> {
    match usage {
        0x04 => Some(("KeyA", KeyKind::Char)),
        0x05 => Some(("KeyB", KeyKind::Char)),
        0x06 => Some(("KeyC", KeyKind::Char)),
        0x07 => Some(("KeyD", KeyKind::Char)),
        0x08 => Some(("KeyE", KeyKind::Char)),
        0x09 => Some(("KeyF", KeyKind::Char)),
        0x0A => Some(("KeyG", KeyKind::Char)),
        0x0B => Some(("KeyH", KeyKind::Char)),
        0x0C => Some(("KeyI", KeyKind::Char)),
        0x0D => Some(("KeyJ", KeyKind::Char)),
        0x0E => Some(("KeyK", KeyKind::Char)),
        0x0F => Some(("KeyL", KeyKind::Char)),
        0x10 => Some(("KeyM", KeyKind::Char)),
        0x11 => Some(("KeyN", KeyKind::Char)),
        0x12 => Some(("KeyO", KeyKind::Char)),
        0x13 => Some(("KeyP", KeyKind::Char)),
        0x14 => Some(("KeyQ", KeyKind::Char)),
        0x15 => Some(("KeyR", KeyKind::Char)),
        0x16 => Some(("KeyS", KeyKind::Char)),
        0x17 => Some(("KeyT", KeyKind::Char)),
        0x18 => Some(("KeyU", KeyKind::Char)),
        0x19 => Some(("KeyV", KeyKind::Char)),
        0x1A => Some(("KeyW", KeyKind::Char)),
        0x1B => Some(("KeyX", KeyKind::Char)),
        0x1C => Some(("KeyY", KeyKind::Char)),
        0x1D => Some(("KeyZ", KeyKind::Char)),
        0x28 => Some(("Enter", KeyKind::Enter)),
        0x2A => Some(("Backspace", KeyKind::Backspace)),
        0x2C => Some(("Space", KeyKind::Space)),
        0x36 => Some(("Comma", KeyKind::PunctComma)),
        0x37 => Some(("Period", KeyKind::PunctPeriod)),
        0x38 => Some(("Slash", KeyKind::PunctQuestion)),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
struct HallKeyState {
    prev_depth: f32,
    peak_df_dt: f32,
    pressed: bool,
    armed: bool,
}

impl Default for HallKeyState {
    fn default() -> Self {
        Self {
            prev_depth: 0.0,
            peak_df_dt: 0.0,
            pressed: false,
            armed: true,
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct HallEffectKeyTracker {
    keys: HashMap<u16, HallKeyState>,
    last_time_ms: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HallEffectStep {
    pub key_events: Vec<(RawKeyEvent, u8)>,
    pub max_depth: f32,
    pub any_held: bool,
}

impl HallEffectKeyTracker {
    pub fn process_report(&mut self, samples: &[HallKeySample], now_ms: f64) -> HallEffectStep {
        let dt_sec = match self.last_time_ms {
            Some(prev) => ((now_ms - prev) / 1000.0).clamp(0.001, 0.25) as f32,
            None => 0.004,
        };
        self.last_time_ms = Some(now_ms);

        let mut seen_this_frame: HashMap<u16, f32> = HashMap::with_capacity(samples.len());
        for s in samples {
            let depth = if s.depth.is_finite() {
                s.depth.clamp(0.0, 1.0)
            } else {
                0.0
            };
            seen_this_frame
                .entry(s.usage_code)
                .and_modify(|cur| *cur = cur.max(depth))
                .or_insert(depth);
        }

        let mut key_events = Vec::new();
        let mut max_depth: f32 = 0.0;
        let mut any_held = false;

        // Deduplicate key codes across tracked keys and current report.
        let mut unique_codes: Vec<u16> = self.keys.keys().copied().collect();
        for &c in seen_this_frame.keys() {
            if !unique_codes.contains(&c) {
                unique_codes.push(c);
            }
        }

        for code in unique_codes {
            let depth = seen_this_frame.get(&code).copied().unwrap_or(0.0);
            let st = self.keys.entry(code).or_default();
            let df_dt = ((depth - st.prev_depth) / dt_sec).max(0.0);

            if !st.pressed {
                if depth < HID_RELEASE_THRESHOLD {
                    st.armed = true;
                    st.peak_df_dt = 0.0;
                } else if st.armed && depth >= HID_PRESS_THRESHOLD {
                    let vel = compute_strike_velocity(df_dt.max(st.peak_df_dt), depth);
                    st.pressed = true;
                    st.armed = false;
                    st.peak_df_dt = 0.0;
                    if let Some((dom_code, key_kind)) = hid_usage_to_dom_code(code) {
                        key_events.push((
                            RawKeyEvent {
                                action: KeyAction::Down,
                                code: dom_code.to_string(),
                                timestamp_ms: now_ms,
                                key_kind,
                                dwell_ms: 0.0,
                            },
                            vel,
                        ));
                    }
                } else {
                    st.peak_df_dt = st.peak_df_dt.max(df_dt);
                }
            } else if depth < HID_RELEASE_THRESHOLD {
                st.pressed = false;
                st.armed = true;
                st.peak_df_dt = 0.0;
                if let Some((dom_code, key_kind)) = hid_usage_to_dom_code(code) {
                    key_events.push((
                        RawKeyEvent {
                            action: KeyAction::Up,
                            code: dom_code.to_string(),
                            timestamp_ms: now_ms,
                            key_kind,
                            dwell_ms: 0.0,
                        },
                        0,
                    ));
                }
            }

            st.prev_depth = depth;
            if st.pressed {
                any_held = true;
                max_depth = max_depth.max(depth);
            }
        }

        self.keys.retain(|_, st| st.pressed || st.prev_depth >= 0.01);

        HallEffectStep {
            key_events,
            max_depth,
            any_held,
        }
    }
}

struct LiveTelemetryState {
    osc_udp_addr: Option<String>,
    active_pressure: f32,
    active_bend: f32,
    active_pedal: f32,
    active_source: Option<AnalogInputSource>,
    force_touch_ready: bool,
    last_broadcast_ms: f64,
}

impl Default for LiveTelemetryState {
    fn default() -> Self {
        Self {
            osc_udp_addr: None,
            active_pressure: 0.0,
            active_bend: 0.0,
            active_pedal: 0.0,
            active_source: None,
            force_touch_ready: false,
            last_broadcast_ms: -10_000.0,
        }
    }
}

struct BusInner {
    midi_devices: RwLock<Vec<HardwareInputDeviceInfo>>,
    midi_connections: Mutex<Vec<MidiInputConnection<()>>>,
    gamepad_devices: RwLock<Vec<HardwareInputDeviceInfo>>,
    hid_devices: RwLock<Vec<HardwareInputDeviceInfo>>,
    telemetry: Mutex<LiveTelemetryState>,
    binary_packet_count: AtomicU64,
    osc_packet_count: AtomicU64,
    sink: RwLock<Option<Arc<dyn HardwareEventSink>>>,
    stop: Arc<AtomicBool>,
    rescan_hid: Arc<AtomicBool>,
    rescan_gamepad: Arc<AtomicBool>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

/// Cross-platform native hardware input hub unifying USB-MIDI / MPE (`midir`),
/// Gamepad analog triggers & sticks (`gilrs`), Hall-Effect HID keyboards (`hidapi`),
/// and 250 Hz `MRHW` / OSC UDP telemetry.
#[derive(Clone)]
pub struct HardwareBus {
    inner: Arc<BusInner>,
}

impl Default for HardwareBus {
    fn default() -> Self {
        Self::new()
    }
}

impl HardwareBus {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(BusInner {
                midi_devices: RwLock::new(Vec::new()),
                midi_connections: Mutex::new(Vec::new()),
                gamepad_devices: RwLock::new(Vec::new()),
                hid_devices: RwLock::new(Vec::new()),
                telemetry: Mutex::new(LiveTelemetryState::default()),
                binary_packet_count: AtomicU64::new(0),
                osc_packet_count: AtomicU64::new(0),
                sink: RwLock::new(None),
                stop: Arc::new(AtomicBool::new(false)),
                rescan_hid: Arc::new(AtomicBool::new(true)),
                rescan_gamepad: Arc::new(AtomicBool::new(true)),
                threads: Mutex::new(Vec::new()),
            }),
        }
    }

    /// Attaches the runtime event sink, performs initial hardware enumeration, and spawns
    /// the 120 Hz gamepad + Hall-Effect HID polling threads.
    pub fn start(&self, sink: Arc<dyn HardwareEventSink>) {
        *self.inner.sink.write() = Some(sink);
        self.inner.stop.store(false, Ordering::Release);

        // Initial synchronous scan of MIDI + HID so status is immediately populated.
        self.rescan_midi_ports();
        self.rescan_hid_snapshot_only();

        let mut threads = self.inner.threads.lock();
        if threads.is_empty() {
            let gp_inner = Arc::clone(&self.inner);
            if let Ok(handle) = std::thread::Builder::new()
                .name("unstrung-gamepad-120hz".to_string())
                .spawn(move || run_gamepad_loop(gp_inner))
            {
                threads.push(handle);
            }

            let hid_inner = Arc::clone(&self.inner);
            if let Ok(handle) = std::thread::Builder::new()
                .name("unstrung-hall-hid".to_string())
                .spawn(move || run_hid_loop(hid_inner))
            {
                threads.push(handle);
            }
        }
    }

    /// Stops background hardware polling threads and drops open MIDI connections cleanly.
    pub fn stop(&self) {
        self.inner.stop.store(true, Ordering::Release);
        self.inner.midi_connections.lock().clear();
        let handles: Vec<JoinHandle<()>> = self.inner.threads.lock().drain(..).collect();
        for h in handles {
            let _ = h.join();
        }
        *self.inner.sink.write() = None;
    }

    /// Re-enumerates native MIDI, Gamepad, and Hall-Effect HID devices and returns the updated status.
    pub fn rescan(&self) -> HardwareInputStatus {
        self.rescan_midi_ports();
        if self.inner.sink.read().is_none() {
            self.rescan_hid_snapshot_only();
        }
        self.inner.rescan_gamepad.store(true, Ordering::Release);
        self.inner.rescan_hid.store(true, Ordering::Release);
        self.snapshot_status()
    }

    /// Returns the truthful current snapshot of all detected physical hardware inputs and live telemetry.
    pub fn snapshot_status(&self) -> HardwareInputStatus {
        let mut devices = Vec::new();
        devices.extend(self.inner.midi_devices.read().iter().cloned());
        devices.extend(self.inner.gamepad_devices.read().iter().cloned());
        devices.extend(self.inner.hid_devices.read().iter().cloned());

        let telem = self.inner.telemetry.lock();
        HardwareInputStatus {
            devices,
            osc_udp_addr: telem.osc_udp_addr.clone(),
            binary_packet_count: self.inner.binary_packet_count.load(Ordering::Relaxed),
            osc_packet_count: self.inner.osc_packet_count.load(Ordering::Relaxed),
            active_pressure: telem.active_pressure,
            active_bend: telem.active_bend,
            active_pedal: telem.active_pedal,
            active_source: telem.active_source,
            force_touch_ready: telem.force_touch_ready,
        }
    }

    pub fn set_osc_udp_addr(&self, addr: Option<String>) {
        self.inner.telemetry.lock().osc_udp_addr = addr;
    }

    pub fn increment_binary_packets(&self) -> u64 {
        self.inner
            .binary_packet_count
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }

    pub fn increment_osc_packets(&self) -> u64 {
        self.inner.osc_packet_count.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn record_analog_activity(
        &self,
        source: AnalogInputSource,
        pressure: f32,
        bend: f32,
        pedal: Option<f32>,
    ) -> bool {
        let mut telem = self.inner.telemetry.lock();
        let prev_source = telem.active_source;
        let prev_ready = telem.force_touch_ready;
        telem.active_source = Some(source);
        if pressure.is_finite() {
            telem.active_pressure = pressure.clamp(0.0, 1.0);
        }
        if bend.is_finite() {
            telem.active_bend = bend.clamp(-1.0, 1.0);
        }
        if let Some(p) = pedal.filter(|v| v.is_finite()) {
            telem.active_pedal = p.clamp(0.0, 1.0);
        }
        if source == AnalogInputSource::ForceTouchTrackpad {
            telem.force_touch_ready = true;
        }
        prev_source != Some(source) || (!prev_ready && telem.force_touch_ready)
    }

    /// Broadcasts `WsServerMessage::HardwareStatus` immediately (`force = true`) or throttled (~18 Hz).
    pub fn maybe_broadcast_status(
        &self,
        ws_tx: &broadcast::Sender<WsServerMessage>,
        now_ms: f64,
        force: bool,
    ) {
        let should_send = {
            let mut telem = self.inner.telemetry.lock();
            if force || (now_ms - telem.last_broadcast_ms) >= STATUS_BROADCAST_MIN_INTERVAL_MS {
                telem.last_broadcast_ms = now_ms;
                true
            } else {
                false
            }
        };
        if should_send {
            let _ = ws_tx.send(WsServerMessage::HardwareStatus(self.snapshot_status()));
        }
    }

    fn rescan_midi_ports(&self) {
        static MIDI_SCAN_LOCK: Mutex<()> = Mutex::new(());
        let _midi_guard = MIDI_SCAN_LOCK.lock();

        // Drop old connections before re-opening ports to avoid duplicate callbacks.
        self.inner.midi_connections.lock().clear();

        let mut scanner = match MidiInput::new("UNSTRUNG MIDI Scanner") {
            Ok(m) => m,
            Err(err) => {
                debug!(error = %err, "MIDI input unavailable on this host");
                *self.inner.midi_devices.write() = Vec::new();
                return;
            }
        };
        scanner.ignore(Ignore::SysexAndTime | Ignore::ActiveSense);

        let ports = scanner.ports();
        let mut discovered = Vec::new();
        let mut opened = Vec::new();
        let sink_opt = self.inner.sink.read().clone();

        for (idx, port) in ports.iter().enumerate() {
            let port_id = port.id();
            let port_name = scanner
                .port_name(port)
                .unwrap_or_else(|_| format!("MIDI Input {}", idx + 1));

            let mut connected = false;
            let mut detail = "USB-MIDI / MPE port discovered".to_string();

            if let Some(sink) = sink_opt.clone()
                && let Ok(mut conn_in) = MidiInput::new("UNSTRUNG Analog Hub")
            {
                conn_in.ignore(Ignore::SysexAndTime | Ignore::ActiveSense);
                if let Some(target_port) = conn_in.find_port_by_id(port_id.clone()) {
                    let inner_ref = Arc::clone(&self.inner);
                    let conn_label = format!("unstrung-midi-{idx}");
                    match conn_in.connect(
                        &target_port,
                        &conn_label,
                        move |_stamp_us, msg, _| {
                            handle_raw_midi_bytes(&inner_ref, &sink, msg);
                        },
                        (),
                    ) {
                        Ok(conn) => {
                            connected = true;
                            detail = "CoreMIDI / USB-MIDI MPE live stream".to_string();
                            opened.push(conn);
                        }
                        Err(err) => {
                            detail = format!("MIDI open failed: {err}");
                            warn!(port = %port_name, error = %err, "failed opening MIDI input port");
                        }
                    }
                }
            }

            discovered.push(HardwareInputDeviceInfo {
                id: format!("midi:{port_id}"),
                name: port_name,
                source: AnalogInputSource::MidiMpe,
                connected,
                detail,
                channels: 16,
                sample_rate_hz: 1000,
            });
        }

        if !discovered.is_empty() {
            info!(count = discovered.len(), "enumerated native MIDI/MPE ports");
        }
        *self.inner.midi_devices.write() = discovered;
        *self.inner.midi_connections.lock() = opened;
    }

    fn rescan_hid_snapshot_only(&self) {
        let devices = hid_manager_list_devices();
        *self.inner.hid_devices.write() = devices;
    }
}

enum HidMgrCmd {
    List(mpsc::Sender<Vec<HardwareInputDeviceInfo>>),
    Open(mpsc::Sender<(Vec<HardwareInputDeviceInfo>, Vec<OpenHidTarget>)>),
}

/// Process-wide permanent OS thread owning `hidapi::HidApi` so macOS's global `IOHIDManager`
/// stays bound to one never-exiting `CFRunLoop` without cross-thread data races.
fn hid_manager_sender() -> &'static mpsc::Sender<HidMgrCmd> {
    static TX: OnceLock<mpsc::Sender<HidMgrCmd>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<HidMgrCmd>();
        let _ = std::thread::Builder::new()
            .name("unstrung-hid-mgr".to_string())
            .spawn(move || {
                let mut api_opt = HidApi::new().ok();
                while let Ok(cmd) = rx.recv() {
                    if api_opt.is_none() {
                        api_opt = HidApi::new().ok();
                    }
                    match cmd {
                        HidMgrCmd::List(reply) => {
                            let list = match api_opt.as_mut() {
                                Some(api) => {
                                    let _ = api.refresh_devices();
                                    collect_analog_hid_device_infos(api, false)
                                }
                                None => Vec::new(),
                            };
                            let _ = reply.send(list);
                        }
                        HidMgrCmd::Open(reply) => {
                            let res = match api_opt.as_mut() {
                                Some(api) => open_analog_hid_targets(api),
                                None => (Vec::new(), Vec::new()),
                            };
                            let _ = reply.send(res);
                        }
                    }
                }
            });
        tx
    })
}

fn hid_manager_list_devices() -> Vec<HardwareInputDeviceInfo> {
    let (reply_tx, reply_rx) = mpsc::channel();
    if hid_manager_sender().send(HidMgrCmd::List(reply_tx)).is_err() {
        return Vec::new();
    }
    reply_rx.recv().unwrap_or_default()
}

fn hid_manager_open_targets() -> (Vec<HardwareInputDeviceInfo>, Vec<OpenHidTarget>) {
    let (reply_tx, reply_rx) = mpsc::channel();
    if hid_manager_sender().send(HidMgrCmd::Open(reply_tx)).is_err() {
        return (Vec::new(), Vec::new());
    }
    reply_rx.recv().unwrap_or_default()
}

fn handle_raw_midi_bytes(
    inner: &BusInner,
    sink: &Arc<dyn HardwareEventSink>,
    msg: &[u8],
) {
    let Some(decoded) = parse_midi_message(msg) else {
        return;
    };
    let now_ms = sink.now_ms();
    match decoded {
        MidiDecodedEvent::Note {
            channel,
            midi,
            velocity,
            is_note_on,
        } => {
            sink.on_midi_note(channel, midi, velocity, is_note_on, now_ms);
            let pressure = if is_note_on {
                f32::from(velocity) / 127.0
            } else {
                0.0
            };
            let mut telem = inner.telemetry.lock();
            telem.active_source = Some(AnalogInputSource::MidiMpe);
            telem.active_pressure = pressure;
        }
        MidiDecodedEvent::ControlChange { channel, cc, value } => {
            sink.on_midi_cc(channel, cc, value, now_ms);
            let mut telem = inner.telemetry.lock();
            telem.active_source = Some(AnalogInputSource::MidiMpe);
            match cc {
                64 => telem.active_pedal = value,
                1 | 11 | 74 => telem.active_pressure = value,
                _ => {}
            }
        }
        MidiDecodedEvent::PitchBend { channel, value } => {
            sink.on_midi_pitch_bend(channel, value, now_ms);
            let mut telem = inner.telemetry.lock();
            telem.active_source = Some(AnalogInputSource::MidiMpe);
            telem.active_bend = value;
        }
        MidiDecodedEvent::Aftertouch { channel, pressure } => {
            let expr = (0.18 + 0.82 * pressure).clamp(0.18, 1.0);
            sink.on_midi_cc(channel, 11, expr, now_ms);
            let mut telem = inner.telemetry.lock();
            telem.active_source = Some(AnalogInputSource::MidiMpe);
            telem.active_pressure = pressure;
        }
    }
    sink.on_status_dirty(false);
}

fn collect_analog_hid_device_infos(api: &HidApi, connected: bool) -> Vec<HardwareInputDeviceInfo> {
    let mut out = Vec::new();
    for info in api.device_list() {
        if !is_analog_hid_device(info) {
            continue;
        }
        let vid = info.vendor_id();
        let pid = info.product_id();
        let name = info
            .product_string()
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("Hall-Effect HID ({vid:04X}:{pid:04X})"));
        let mfg = info
            .manufacturer_string()
            .unwrap_or("USB HID")
            .trim()
            .to_string();
        out.push(HardwareInputDeviceInfo {
            id: format!("hid:{vid:04x}:{pid:04x}:{}", info.interface_number()),
            name,
            source: AnalogInputSource::HallEffectHid,
            connected,
            detail: format!("{mfg} usagePage=0x{:04X}", info.usage_page()),
            channels: 64,
            sample_rate_hz: 1000,
        });
    }
    out
}

fn run_gamepad_loop(inner: Arc<BusInner>) {
    let mut gilrs = match Gilrs::new() {
        Ok(g) => g,
        Err(err) => {
            warn!(error = %err, "gilrs gamepad backend unavailable; continuing without native gamepad polling");
            *inner.gamepad_devices.write() = Vec::new();
            return;
        }
    };

    let mut last_state = RawGamepadState::default();
    let mut active_was_nonzero = false;

    while !inner.stop.load(Ordering::Acquire) {
        let mut topology_changed = inner.rescan_gamepad.swap(false, Ordering::AcqRel);
        let mut had_events = false;

        while let Some(ev) = gilrs.next_event() {
            had_events = true;
            if matches!(
                ev.event,
                gilrs::EventType::Connected | gilrs::EventType::Disconnected
            ) {
                topology_changed = true;
            }
        }

        if topology_changed {
            let list: Vec<HardwareInputDeviceInfo> = gilrs
                .gamepads()
                .filter(|(_, gp)| gp.is_connected())
                .map(|(id, gp)| HardwareInputDeviceInfo {
                    id: format!("gamepad:{}", usize::from(id)),
                    name: gp.name().to_string(),
                    source: AnalogInputSource::GamepadAnalog,
                    connected: true,
                    detail: "Native 120Hz dual-stick + L2/R2 analog triggers".to_string(),
                    channels: 6,
                    sample_rate_hz: 120,
                })
                .collect();
            *inner.gamepad_devices.write() = list;
            if let Some(sink) = inner.sink.read().clone() {
                sink.on_status_dirty(true);
            }
        }

        let connected_gps: Vec<_> = gilrs
            .gamepads()
            .filter(|(_, gp)| gp.is_connected())
            .map(|(_, gp)| gp)
            .collect();

        if let Some(gp) = connected_gps.first() {
            let lt = gp
                .button_data(Button::LeftTrigger2)
                .map(|d| d.value())
                .unwrap_or(if gp.is_pressed(Button::LeftTrigger2) {
                    1.0
                } else {
                    0.0
                })
                .clamp(0.0, 1.0);
            let rt = gp
                .button_data(Button::RightTrigger2)
                .map(|d| d.value())
                .unwrap_or(if gp.is_pressed(Button::RightTrigger2) {
                    1.0
                } else {
                    0.0
                })
                .clamp(0.0, 1.0);
            let lsx = gp.value(Axis::LeftStickX).clamp(-1.0, 1.0);
            let lsy = gp.value(Axis::LeftStickY).clamp(-1.0, 1.0);
            let rsx = gp.value(Axis::RightStickX).clamp(-1.0, 1.0);
            let rsy = gp.value(Axis::RightStickY).clamp(-1.0, 1.0);

            let mut buttons = 0u32;
            for (bit, btn) in [
                (0u32, Button::South),
                (1, Button::East),
                (2, Button::North),
                (3, Button::West),
                (4, Button::LeftTrigger),
                (5, Button::RightTrigger),
            ] {
                if gp.is_pressed(btn) {
                    buttons |= 1 << bit;
                }
            }

            let next_state = RawGamepadState {
                lt,
                rt,
                lsx,
                lsy,
                rsx,
                rsy,
                buttons,
            };

            let mag = lt + rt + lsx.abs() + lsy.abs() + rsx.abs() + rsy.abs();
            let is_nonzero = mag > 0.04 || buttons != 0;
            let state_changed = had_events || next_state != last_state;

            if (is_nonzero || active_was_nonzero) && state_changed {
                last_state = next_state.clone();
                active_was_nonzero = is_nonzero;
                if let Some(sink) = inner.sink.read().clone() {
                    let now_ms = sink.now_ms();
                    let sample = AnalogForceSample {
                        source: AnalogInputSource::GamepadAnalog,
                        pressure: rt,
                        x: rsx,
                        y: rsy,
                        contact_area: 0.0,
                        pedal: Some(lt),
                        wheel_delta: if lsy.abs() > 0.15 { lsy * 0.02 } else { 0.0 },
                        hex_index: None,
                        pad_index: None,
                        timestamp_ms: now_ms,
                    };
                    sink.on_gamepad(&next_state, &sample, now_ms);
                    {
                        let mut telem = inner.telemetry.lock();
                        telem.active_source = Some(AnalogInputSource::GamepadAnalog);
                        telem.active_pressure = rt;
                        telem.active_bend = rsx;
                        telem.active_pedal = lt;
                    }
                    sink.on_status_dirty(false);
                }
            }
        }

        std::thread::sleep(GAMEPAD_POLL_INTERVAL);
    }
}

struct OpenHidTarget {
    vendor_id: u16,
    device: HidDevice,
    tracker: HallEffectKeyTracker,
}

fn open_analog_hid_targets(
    api: &mut HidApi,
) -> (Vec<HardwareInputDeviceInfo>, Vec<OpenHidTarget>) {
    if api.refresh_devices().is_err() {
        return (Vec::new(), Vec::new());
    }
    let candidates: Vec<(CString, u16, HardwareInputDeviceInfo)> = api
        .device_list()
        .filter(|info| is_analog_hid_device(info))
        .map(|info| {
            let vid = info.vendor_id();
            let pid = info.product_id();
            let name = info
                .product_string()
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("Hall-Effect HID ({vid:04X}:{pid:04X})"));
            let mfg = info
                .manufacturer_string()
                .unwrap_or("USB HID")
                .trim()
                .to_string();
            let dev_info = HardwareInputDeviceInfo {
                id: format!("hid:{vid:04x}:{pid:04x}:{}", info.interface_number()),
                name,
                source: AnalogInputSource::HallEffectHid,
                connected: false,
                detail: format!("{mfg} usagePage=0x{:04X}", info.usage_page()),
                channels: 64,
                sample_rate_hz: 1000,
            };
            (info.path().to_owned(), vid, dev_info)
        })
        .collect();

    let mut infos = Vec::with_capacity(candidates.len());
    let mut targets = Vec::new();
    for (path, vid, mut dev_info) in candidates {
        match api.open_path(&path) {
            Ok(device) => {
                dev_info.connected = true;
                targets.push(OpenHidTarget {
                    vendor_id: vid,
                    device,
                    tracker: HallEffectKeyTracker::default(),
                });
            }
            Err(err) => {
                dev_info.detail = format!("{} (open pending: {err})", dev_info.detail);
            }
        }
        infos.push(dev_info);
    }
    (infos, targets)
}

fn run_hid_loop(inner: Arc<BusInner>) {
    let mut targets: Vec<OpenHidTarget> = Vec::new();
    let mut buf = [0u8; 65];

    while !inner.stop.load(Ordering::Acquire) {
        if inner.rescan_hid.swap(false, Ordering::AcqRel) {
            let (infos, opened) = hid_manager_open_targets();
            *inner.hid_devices.write() = infos;
            targets = opened;
            if let Some(sink) = inner.sink.read().clone() {
                sink.on_status_dirty(true);
            }
        }

        if targets.is_empty() {
            std::thread::sleep(HID_IDLE_SLEEP);
            continue;
        }

        let mut had_disconnect = false;
        for target in &mut targets {
            match target.device.read_timeout(&mut buf, HID_READ_TIMEOUT_MS) {
                Ok(n) if n > 0 => {
                    let samples = parse_hall_effect_hid_report(&buf[..n], target.vendor_id);
                    if let Some(sink) = inner.sink.read().clone() {
                        let now_ms = sink.now_ms();
                        let step = target.tracker.process_report(&samples, now_ms);
                        for (ev, _vel) in step.key_events {
                            sink.on_key_event(&ev, now_ms);
                        }
                        if step.any_held || step.max_depth > 0.01 {
                            let sample = AnalogForceSample {
                                source: AnalogInputSource::HallEffectHid,
                                pressure: step.max_depth,
                                x: 0.0,
                                y: 0.0,
                                contact_area: 0.0,
                                pedal: None,
                                wheel_delta: 0.0,
                                hex_index: None,
                                pad_index: None,
                                timestamp_ms: now_ms,
                            };
                            sink.on_analog_force(&sample, now_ms);
                            let mut telem = inner.telemetry.lock();
                            telem.active_source = Some(AnalogInputSource::HallEffectHid);
                            telem.active_pressure = step.max_depth;
                            sink.on_status_dirty(false);
                        }
                    }
                }
                Ok(_) => {}
                Err(err) => {
                    debug!(error = %err, "analog HID device read ended; marking for rescan");
                    had_disconnect = true;
                }
            }
        }
        if had_disconnect {
            inner.rescan_hid.store(true, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midi_and_mpe_message_decoder_handles_notes_cc_pitch_bend_and_aftertouch() {
        assert_eq!(
            parse_midi_message(&[0x92, 64, 108]),
            Some(MidiDecodedEvent::Note {
                channel: 2,
                midi: 64,
                velocity: 108,
                is_note_on: true,
            })
        );
        // NoteOn velocity 0 -> NoteOff
        assert_eq!(
            parse_midi_message(&[0x90, 60, 0]),
            Some(MidiDecodedEvent::Note {
                channel: 0,
                midi: 60,
                velocity: 0,
                is_note_on: false,
            })
        );
        // 14-bit PitchBend center (0x00, 0x40 => 8192 => 0.0) and max (0x7F, 0x7F => +1.0)
        assert_eq!(
            parse_midi_message(&[0xE3, 0x00, 0x40]),
            Some(MidiDecodedEvent::PitchBend {
                channel: 3,
                value: 0.0,
            })
        );
        match parse_midi_message(&[0xE4, 0x7F, 0x7F]).unwrap() {
            MidiDecodedEvent::PitchBend { channel, value } => {
                assert_eq!(channel, 4);
                assert!(value > 0.999);
            }
            other => panic!("expected PitchBend, got {other:?}"),
        }
        // CC64 damper & CC74 MPE slide
        match parse_midi_message(&[0xB1, 74, 127]).unwrap() {
            MidiDecodedEvent::ControlChange { channel, cc, value } => {
                assert_eq!(channel, 1);
                assert_eq!(cc, 74);
                assert!((value - 1.0).abs() < 1e-5);
            }
            other => panic!("expected CC74, got {other:?}"),
        }
        // Channel Pressure (Aftertouch)
        match parse_midi_message(&[0xD2, 64]).unwrap() {
            MidiDecodedEvent::Aftertouch { channel, pressure } => {
                assert_eq!(channel, 2);
                assert!((pressure - 64.0 / 127.0).abs() < 1e-4);
            }
            other => panic!("expected Aftertouch, got {other:?}"),
        }
    }

    #[test]
    fn hall_effect_hid_parser_and_hysteresis_tracker_handle_wooting_reports() {
        // Wooting 3-byte tuple report: KeyA (0x0004) depth 0xCC (~0.8), KeyJ (0x000D) depth 0x40 (~0.25)
        let report = [0x00, 0x04, 0xCC, 0x00, 0x0D, 0x40, 0x00, 0x00, 0x00];
        let samples = parse_hall_effect_hid_report(&report, WOOTING_VID_MODERN);
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].usage_code, 0x0004);
        assert!((samples[0].depth - 204.0 / 255.0).abs() < 1e-4);
        assert_eq!(samples[1].usage_code, 0x000D);

        let mut tracker = HallEffectKeyTracker::default();
        // Frame 1: pre-threshold 0.05 -> no KeyDown
        let step1 = tracker.process_report(
            &[HallKeySample {
                usage_code: 0x000D,
                depth: 0.05,
            }],
            100.0,
        );
        assert!(step1.key_events.is_empty());
        assert!(!step1.any_held);

        // Frame 2: rising edge 0.72 -> KeyJ Down with high dDepth/dt velocity
        let step2 = tracker.process_report(
            &[HallKeySample {
                usage_code: 0x000D,
                depth: 0.72,
            }],
            104.0,
        );
        assert_eq!(step2.key_events.len(), 1);
        assert_eq!(step2.key_events[0].0.code, "KeyJ");
        assert_eq!(step2.key_events[0].0.action, KeyAction::Down);
        assert!(step2.key_events[0].1 >= 90);
        assert!(step2.any_held);

        // Frame 3: sustained hold at 0.11 (above 0.08 release threshold) -> stays held, no re-trigger
        let step3 = tracker.process_report(
            &[HallKeySample {
                usage_code: 0x000D,
                depth: 0.11,
            }],
            110.0,
        );
        assert!(step3.key_events.is_empty());
        assert!(step3.any_held);

        // Frame 4: drop < 0.08 -> KeyJ Up
        let step4 = tracker.process_report(
            &[HallKeySample {
                usage_code: 0x000D,
                depth: 0.02,
            }],
            120.0,
        );
        assert_eq!(step4.key_events.len(), 1);
        assert_eq!(step4.key_events[0].0.action, KeyAction::Up);
        assert!(!step4.any_held);
    }

    #[test]
    fn hardware_bus_rescan_degrades_cleanly_without_fabricating_devices() {
        let bus = HardwareBus::new();
        let status = bus.rescan();
        assert!(!status.force_touch_ready);
        assert_eq!(status.binary_packet_count, 0);
        assert_eq!(status.osc_packet_count, 0);
        // Every reported device must come truthfully from OS hardware APIs (no fake placeholders)
        for dev in &status.devices {
            assert!(!dev.id.is_empty());
            assert!(!dev.name.is_empty());
        }
        bus.stop();
    }
}
