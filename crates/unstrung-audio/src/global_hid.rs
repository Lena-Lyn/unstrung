use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use unstrung_protocol::{KeyKind, RawKeyEvent};
use parking_lot::Mutex;

/// Cross-platform optional global OS keyboard capture monitor.
///
/// On macOS, uses a passive listen-only CoreGraphics `CGEventTap` (`kCGEventTapOptionListenOnly`)
/// running on a dedicated `CFRunLoop` background thread. Never panics and never blocks callers
/// if OS Input Monitoring permission is absent (`set_enabled(true, ...)` cleanly returns `false`).
pub struct GlobalHidMonitor {
    active: Arc<AtomicBool>,
    inner: Mutex<MonitorInner>,
}

impl Default for GlobalHidMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl GlobalHidMonitor {
    pub fn new() -> Self {
        Self {
            active: Arc::new(AtomicBool::new(false)),
            inner: Mutex::new(MonitorInner::default()),
        }
    }

    /// Enables or disables global OS keyboard capture.
    ///
    /// Returns `true` if capture is actively running, or `false` if disabled or OS permissions
    /// prevent event tap creation.
    pub fn set_enabled(
        &self,
        enabled: bool,
        callback: Arc<dyn Fn(RawKeyEvent) + Send + Sync>,
    ) -> bool {
        self.stop();
        if !enabled {
            return false;
        }
        self.start_platform(callback)
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub fn stop(&self) {
        self.stop_platform();
    }
}

impl Drop for GlobalHidMonitor {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Maps a macOS virtual keycode (`HIToolbox/Events.h`) to standard DOM `KeyboardEvent.code` and `KeyKind`.
pub fn map_macos_virtual_keycode(keycode: i64, shift_down: bool) -> Option<(&'static str, KeyKind)> {
    match keycode {
        // Letters (ANSI layout physical key positions)
        0x00 => Some(("KeyA", KeyKind::Char)),
        0x0B => Some(("KeyB", KeyKind::Char)),
        0x08 => Some(("KeyC", KeyKind::Char)),
        0x02 => Some(("KeyD", KeyKind::Char)),
        0x0E => Some(("KeyE", KeyKind::Char)),
        0x03 => Some(("KeyF", KeyKind::Char)),
        0x05 => Some(("KeyG", KeyKind::Char)),
        0x04 => Some(("KeyH", KeyKind::Char)),
        0x22 => Some(("KeyI", KeyKind::Char)),
        0x26 => Some(("KeyJ", KeyKind::Char)),
        0x28 => Some(("KeyK", KeyKind::Char)),
        0x25 => Some(("KeyL", KeyKind::Char)),
        0x2E => Some(("KeyM", KeyKind::Char)),
        0x2D => Some(("KeyN", KeyKind::Char)),
        0x1F => Some(("KeyO", KeyKind::Char)),
        0x23 => Some(("KeyP", KeyKind::Char)),
        0x0C => Some(("KeyQ", KeyKind::Char)),
        0x0F => Some(("KeyR", KeyKind::Char)),
        0x01 => Some(("KeyS", KeyKind::Char)),
        0x11 => Some(("KeyT", KeyKind::Char)),
        0x20 => Some(("KeyU", KeyKind::Char)),
        0x09 => Some(("KeyV", KeyKind::Char)),
        0x0D => Some(("KeyW", KeyKind::Char)),
        0x07 => Some(("KeyX", KeyKind::Char)),
        0x10 => Some(("KeyY", KeyKind::Char)),
        0x06 => Some(("KeyZ", KeyKind::Char)),

        // Top number row
        0x1D => Some(("Digit0", KeyKind::Char)),
        0x12 => Some((
            "Digit1",
            if shift_down {
                KeyKind::PunctExclaim
            } else {
                KeyKind::Char
            },
        )),
        0x13 => Some(("Digit2", KeyKind::Char)),
        0x14 => Some(("Digit3", KeyKind::Char)),
        0x15 => Some(("Digit4", KeyKind::Char)),
        0x17 => Some(("Digit5", KeyKind::Char)),
        0x16 => Some(("Digit6", KeyKind::Char)),
        0x1A => Some(("Digit7", KeyKind::Char)),
        0x1C => Some(("Digit8", KeyKind::Char)),
        0x19 => Some(("Digit9", KeyKind::Char)),

        // Primary control & whitespace keys
        0x31 => Some(("Space", KeyKind::Space)),
        0x24 | 0x4C => Some(("Enter", KeyKind::Enter)),
        0x33 => Some(("Backspace", KeyKind::Backspace)),
        0x35 => Some(("Escape", KeyKind::Control)),
        0x30 => Some(("Tab", KeyKind::Control)),

        // Punctuation & symbols
        0x2B => Some(("Comma", KeyKind::PunctComma)),
        0x2F => Some(("Period", KeyKind::PunctPeriod)),
        0x2C => Some((
            "Slash",
            if shift_down {
                KeyKind::PunctQuestion
            } else {
                KeyKind::Char
            },
        )),
        0x32 => Some(("Backquote", KeyKind::Char)),
        0x1B => Some(("Minus", KeyKind::Char)),
        0x18 => Some(("Equal", KeyKind::Char)),
        0x21 => Some(("BracketLeft", KeyKind::Char)),
        0x1E => Some(("BracketRight", KeyKind::Char)),
        0x2A => Some(("Backslash", KeyKind::Char)),
        0x29 => Some(("Semicolon", KeyKind::Char)),
        0x27 => Some(("Quote", KeyKind::Char)),
        0x0A => Some(("IntlBackslash", KeyKind::Char)),

        // Navigation & function keys
        0x7B => Some(("ArrowLeft", KeyKind::Control)),
        0x7C => Some(("ArrowRight", KeyKind::Control)),
        0x7D => Some(("ArrowDown", KeyKind::Control)),
        0x7E => Some(("ArrowUp", KeyKind::Control)),
        0x7A => Some(("F1", KeyKind::Control)),
        0x78 => Some(("F2", KeyKind::Control)),
        0x63 => Some(("F3", KeyKind::Control)),
        0x76 => Some(("F4", KeyKind::Control)),
        0x60 => Some(("F5", KeyKind::Control)),
        0x61 => Some(("F6", KeyKind::Control)),
        0x62 => Some(("F7", KeyKind::Control)),
        0x64 => Some(("F8", KeyKind::Control)),
        0x65 => Some(("F9", KeyKind::Control)),
        0x6D => Some(("F10", KeyKind::Control)),
        0x67 => Some(("F11", KeyKind::Control)),
        0x6F => Some(("F12", KeyKind::Control)),

        _ => None,
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, OnceLock, mpsc};
    use std::thread::{self, JoinHandle};
    use std::time::Instant;

    use unstrung_protocol::{KeyAction, RawKeyEvent};
    use parking_lot::Mutex;
    use tracing::{debug, warn};

    use super::{GlobalHidMonitor, map_macos_virtual_keycode};

    type CFAllocatorRef = *const c_void;
    type CFMachPortRef = *mut c_void;
    type CFRunLoopSourceRef = *mut c_void;
    type CFRunLoopRef = *mut c_void;
    type CFRunLoopMode = *const c_void;
    type CGEventTapProxy = *mut c_void;
    type CGEventRef = *mut c_void;

    const K_CG_SESSION_EVENT_TAP: u32 = 1;
    const K_CG_HEAD_INSERT_EVENT_TAP: u32 = 0;
    const K_CG_EVENT_TAP_OPTION_LISTEN_ONLY: u32 = 0x0000_0001;
    const K_CG_EVENT_KEY_DOWN: u32 = 10;
    const K_CG_EVENT_KEY_UP: u32 = 11;
    const K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT: u32 = 0xFFFF_FFFE;
    const K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT: u32 = 0xFFFF_FFFF;
    const K_CG_KEYBOARD_EVENT_AUTOREPEAT: u32 = 8;
    const K_CG_KEYBOARD_EVENT_KEYCODE: u32 = 9;
    const K_CG_EVENT_FLAG_MASK_SHIFT: u64 = 0x0002_0000;

    type CGEventTapCallBack = unsafe extern "C" fn(
        proxy: CGEventTapProxy,
        event_type: u32,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef;

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFRunLoopCommonModes: CFRunLoopMode;
        fn CFMachPortCreateRunLoopSource(
            allocator: CFAllocatorRef,
            port: CFMachPortRef,
            order: isize,
        ) -> CFRunLoopSourceRef;
        fn CFMachPortInvalidate(port: CFMachPortRef);
        fn CFRunLoopGetCurrent() -> CFRunLoopRef;
        fn CFRunLoopAddSource(rl: CFRunLoopRef, source: CFRunLoopSourceRef, mode: CFRunLoopMode);
        fn CFRunLoopRemoveSource(rl: CFRunLoopRef, source: CFRunLoopSourceRef, mode: CFRunLoopMode);
        fn CFRunLoopRun();
        fn CFRunLoopStop(rl: CFRunLoopRef);
        fn CFRunLoopWakeUp(rl: CFRunLoopRef);
        fn CFRetain(cf: *const c_void) -> *const c_void;
        fn CFRelease(cf: *const c_void);
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGEventTapCreate(
            tap: u32,
            place: u32,
            options: u32,
            events_of_interest: u64,
            callback: CGEventTapCallBack,
            user_info: *mut c_void,
        ) -> CFMachPortRef;
        fn CGEventTapEnable(tap: CFMachPortRef, enable: bool);
        fn CGEventGetFlags(event: CGEventRef) -> u64;
        fn CGEventGetIntegerValueField(event: CGEventRef, field: u32) -> i64;
    }

    #[derive(Clone, Copy)]
    struct SendRunLoop(CFRunLoopRef);
    unsafe impl Send for SendRunLoop {}

    #[derive(Default)]
    pub(super) struct MonitorInner {
        stop_requested: Option<Arc<AtomicBool>>,
        run_loop: Option<Arc<Mutex<Option<SendRunLoop>>>>,
        thread: Option<JoinHandle<()>>,
    }

    struct TapContext {
        tap: CFMachPortRef,
        stop_requested: Arc<AtomicBool>,
        callback: Arc<dyn Fn(RawKeyEvent) + Send + Sync>,
        key_down_ms: [Option<f64>; 256],
    }

    fn monotonic_hid_ms() -> f64 {
        static HID_EPOCH: OnceLock<Instant> = OnceLock::new();
        HID_EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
    }

    unsafe extern "C" fn event_tap_callback(
        _proxy: CGEventTapProxy,
        event_type: u32,
        event: CGEventRef,
        user_info: *mut c_void,
    ) -> CGEventRef {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if user_info.is_null() {
                return;
            }
            let ctx = unsafe { &mut *(user_info as *mut TapContext) };

            if event_type == K_CG_EVENT_TAP_DISABLED_BY_TIMEOUT
                || event_type == K_CG_EVENT_TAP_DISABLED_BY_USER_INPUT
            {
                if !ctx.stop_requested.load(Ordering::Acquire) && !ctx.tap.is_null() {
                    unsafe { CGEventTapEnable(ctx.tap, true) };
                }
                return;
            }

            if (event_type != K_CG_EVENT_KEY_DOWN && event_type != K_CG_EVENT_KEY_UP)
                || event.is_null()
            {
                return;
            }

            let action = if event_type == K_CG_EVENT_KEY_DOWN {
                KeyAction::Down
            } else {
                KeyAction::Up
            };

            if action == KeyAction::Down
                && unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_AUTOREPEAT) } != 0
            {
                return;
            }

            let keycode = unsafe { CGEventGetIntegerValueField(event, K_CG_KEYBOARD_EVENT_KEYCODE) };
            let flags = unsafe { CGEventGetFlags(event) };
            let shift_down = (flags & K_CG_EVENT_FLAG_MASK_SHIFT) != 0;

            let Some((code, key_kind)) = map_macos_virtual_keycode(keycode, shift_down) else {
                return;
            };

            let timestamp_ms = monotonic_hid_ms();
            let dwell_ms = if (0..256).contains(&keycode) {
                let idx = keycode as usize;
                match action {
                    KeyAction::Down => {
                        ctx.key_down_ms[idx] = Some(timestamp_ms);
                        0.0
                    }
                    KeyAction::Up => ctx.key_down_ms[idx]
                        .take()
                        .map(|down_ts| (timestamp_ms - down_ts).max(0.0) as f32)
                        .unwrap_or(0.0),
                }
            } else {
                0.0
            };

            let ev = RawKeyEvent {
                action,
                code: code.to_string(),
                timestamp_ms,
                key_kind,
                dwell_ms,
            };
            (ctx.callback)(ev);
        }));

        event
    }

    impl GlobalHidMonitor {
        pub(super) fn start_platform(
            &self,
            callback: Arc<dyn Fn(RawKeyEvent) + Send + Sync>,
        ) -> bool {
            let stop_requested = Arc::new(AtomicBool::new(false));
            let run_loop_slot: Arc<Mutex<Option<SendRunLoop>>> = Arc::new(Mutex::new(None));
            let (ready_tx, ready_rx) = mpsc::sync_channel::<bool>(1);

            let active_bg = Arc::clone(&self.active);
            let stop_bg = Arc::clone(&stop_requested);
            let rl_bg = Arc::clone(&run_loop_slot);

            let Ok(handle) = thread::Builder::new()
                .name("unstrung-global-hid".to_string())
                .spawn(move || {
                    let event_mask: u64 =
                        (1u64 << K_CG_EVENT_KEY_DOWN) | (1u64 << K_CG_EVENT_KEY_UP);

                    let ctx_box = Box::new(TapContext {
                        tap: std::ptr::null_mut(),
                        stop_requested: Arc::clone(&stop_bg),
                        callback,
                        key_down_ms: [None; 256],
                    });
                    let ctx_ptr = Box::into_raw(ctx_box);

                    unsafe {
                        let tap = CGEventTapCreate(
                            K_CG_SESSION_EVENT_TAP,
                            K_CG_HEAD_INSERT_EVENT_TAP,
                            K_CG_EVENT_TAP_OPTION_LISTEN_ONLY,
                            event_mask,
                            event_tap_callback,
                            ctx_ptr.cast(),
                        );

                        if tap.is_null() {
                            drop(Box::from_raw(ctx_ptr));
                            active_bg.store(false, Ordering::Release);
                            let _ = ready_tx.send(false);
                            return;
                        }

                        (*ctx_ptr).tap = tap;

                        let source = CFMachPortCreateRunLoopSource(std::ptr::null(), tap, 0);
                        if source.is_null() {
                            CFMachPortInvalidate(tap);
                            CFRelease(tap.cast());
                            drop(Box::from_raw(ctx_ptr));
                            active_bg.store(false, Ordering::Release);
                            let _ = ready_tx.send(false);
                            return;
                        }

                        let rl = CFRunLoopGetCurrent();
                        CFRetain(rl.cast());
                        CFRunLoopAddSource(rl, source, kCFRunLoopCommonModes);
                        CGEventTapEnable(tap, true);

                        let already_stopped = {
                            let mut guard = rl_bg.lock();
                            if stop_bg.load(Ordering::Acquire) {
                                true
                            } else {
                                *guard = Some(SendRunLoop(rl));
                                false
                            }
                        };

                        if !already_stopped {
                            active_bg.store(true, Ordering::Release);
                            let _ = ready_tx.send(true);
                            debug!("macOS global CGEventTap keyboard monitor started");
                            CFRunLoopRun();
                        } else {
                            let _ = ready_tx.send(false);
                        }

                        active_bg.store(false, Ordering::Release);
                        {
                            let mut guard = rl_bg.lock();
                            *guard = None;
                        }

                        CGEventTapEnable(tap, false);
                        CFRunLoopRemoveSource(rl, source, kCFRunLoopCommonModes);
                        CFMachPortInvalidate(tap);
                        CFRelease(source.cast());
                        CFRelease(tap.cast());
                        CFRelease(rl.cast());
                        drop(Box::from_raw(ctx_ptr));
                        debug!("macOS global CGEventTap keyboard monitor stopped");
                    }
                })
            else {
                warn!("failed to spawn unstrung-global-hid thread");
                return false;
            };

            let started = ready_rx.recv().unwrap_or(false);
            if !started {
                stop_requested.store(true, Ordering::Release);
                let _ = handle.join();
                self.active.store(false, Ordering::Release);
                return false;
            }

            let mut guard = self.inner.lock();
            guard.stop_requested = Some(stop_requested);
            guard.run_loop = Some(run_loop_slot);
            guard.thread = Some(handle);
            true
        }

        pub(super) fn stop_platform(&self) {
            let (stop_flag, rl_slot, handle) = {
                let mut guard = self.inner.lock();
                (
                    guard.stop_requested.take(),
                    guard.run_loop.take(),
                    guard.thread.take(),
                )
            };

            if let Some(flag) = stop_flag {
                flag.store(true, Ordering::Release);
            }
            if let Some(slot) = rl_slot {
                let guard = slot.lock();
                if let Some(SendRunLoop(rl)) = *guard
                    && !rl.is_null()
                {
                    unsafe {
                        CFRunLoopStop(rl);
                        CFRunLoopWakeUp(rl);
                    }
                }
            }
            if let Some(t) = handle {
                let _ = t.join();
            }
            self.active.store(false, Ordering::Release);
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod platform {
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    use unstrung_protocol::RawKeyEvent;

    use super::GlobalHidMonitor;

    #[derive(Default)]
    pub(super) struct MonitorInner;

    impl GlobalHidMonitor {
        pub(super) fn start_platform(
            &self,
            _callback: Arc<dyn Fn(RawKeyEvent) + Send + Sync>,
        ) -> bool {
            self.active.store(false, Ordering::Release);
            false
        }

        pub(super) fn stop_platform(&self) {
            self.active.store(false, Ordering::Release);
        }
    }
}

use platform::MonitorInner;
