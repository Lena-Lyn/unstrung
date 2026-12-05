use std::collections::HashSet;

use unstrung_protocol::{
    BranchKind, HandClusterTelemetry, KeyAction, RawGamepadState, RawKeyEvent, RawMouseBaton,
};

/// Physical ANSI/ISO key coordinate in millimeters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeyCoord {
    pub x_mm: f32,
    pub y_mm: f32,
    pub playable_surface: bool,
}

/// Maps physical ANSI/ISO Web/HID key codes (`"KeyA"`, `"IntlBackslash"`, etc.) to physical
/// coordinates in millimeters (`pitch = 19.05 mm`).
pub fn key_coord(code: &str) -> Option<KeyCoord> {
    const PITCH: f32 = 19.05;
    let c = code.trim();
    match c {
        // Row 0: Function row (utility)
        "Escape" => Some(KeyCoord { x_mm: 9.5, y_mm: 0.0, playable_surface: false }),
        "F1" => Some(KeyCoord { x_mm: 47.6, y_mm: 0.0, playable_surface: false }),
        "F2" => Some(KeyCoord { x_mm: 47.6 + PITCH, y_mm: 0.0, playable_surface: false }),
        "F3" => Some(KeyCoord { x_mm: 47.6 + 2.0 * PITCH, y_mm: 0.0, playable_surface: false }),
        "F4" => Some(KeyCoord { x_mm: 47.6 + 3.0 * PITCH, y_mm: 0.0, playable_surface: false }),
        "F5" => Some(KeyCoord { x_mm: 133.4, y_mm: 0.0, playable_surface: false }),
        "F6" => Some(KeyCoord { x_mm: 133.4 + PITCH, y_mm: 0.0, playable_surface: false }),
        "F7" => Some(KeyCoord { x_mm: 133.4 + 2.0 * PITCH, y_mm: 0.0, playable_surface: false }),
        "F8" => Some(KeyCoord { x_mm: 133.4 + 3.0 * PITCH, y_mm: 0.0, playable_surface: false }),
        "F9" => Some(KeyCoord { x_mm: 219.1, y_mm: 0.0, playable_surface: false }),
        "F10" => Some(KeyCoord { x_mm: 219.1 + PITCH, y_mm: 0.0, playable_surface: false }),
        "F11" => Some(KeyCoord { x_mm: 219.1 + 2.0 * PITCH, y_mm: 0.0, playable_surface: false }),
        "F12" => Some(KeyCoord { x_mm: 219.1 + 3.0 * PITCH, y_mm: 0.0, playable_surface: false }),

        // Row 1: Number row (y = 22.0)
        "Backquote" => Some(KeyCoord { x_mm: 9.5, y_mm: 22.0, playable_surface: true }),
        "Digit1" => Some(KeyCoord { x_mm: 9.5 + PITCH, y_mm: 22.0, playable_surface: false }),
        "Digit2" => Some(KeyCoord { x_mm: 9.5 + 2.0 * PITCH, y_mm: 22.0, playable_surface: false }),
        "Digit3" => Some(KeyCoord { x_mm: 9.5 + 3.0 * PITCH, y_mm: 22.0, playable_surface: false }),
        "Digit4" => Some(KeyCoord { x_mm: 9.5 + 4.0 * PITCH, y_mm: 22.0, playable_surface: false }),
        "Digit5" => Some(KeyCoord { x_mm: 9.5 + 5.0 * PITCH, y_mm: 22.0, playable_surface: false }),
        "Digit6" => Some(KeyCoord { x_mm: 9.5 + 6.0 * PITCH, y_mm: 22.0, playable_surface: false }),
        "Digit7" => Some(KeyCoord { x_mm: 9.5 + 7.0 * PITCH, y_mm: 22.0, playable_surface: true }),
        "Digit8" => Some(KeyCoord { x_mm: 9.5 + 8.0 * PITCH, y_mm: 22.0, playable_surface: true }),
        "Digit9" => Some(KeyCoord { x_mm: 9.5 + 9.0 * PITCH, y_mm: 22.0, playable_surface: true }),
        "Digit0" => Some(KeyCoord { x_mm: 9.5 + 10.0 * PITCH, y_mm: 22.0, playable_surface: true }),
        "Minus" => Some(KeyCoord { x_mm: 9.5 + 11.0 * PITCH, y_mm: 22.0, playable_surface: true }),
        "Equal" => Some(KeyCoord { x_mm: 9.5 + 12.0 * PITCH, y_mm: 22.0, playable_surface: true }),
        "Backspace" => Some(KeyCoord { x_mm: 266.7, y_mm: 22.0, playable_surface: false }),

        // Row 2: QWERTY row (y = 41.05)
        "Tab" => Some(KeyCoord { x_mm: 14.3, y_mm: 41.05, playable_surface: true }),
        "KeyQ" => Some(KeyCoord { x_mm: 38.1, y_mm: 41.05, playable_surface: true }),
        "KeyW" => Some(KeyCoord { x_mm: 38.1 + PITCH, y_mm: 41.05, playable_surface: true }),
        "KeyE" => Some(KeyCoord { x_mm: 38.1 + 2.0 * PITCH, y_mm: 41.05, playable_surface: true }),
        "KeyR" => Some(KeyCoord { x_mm: 38.1 + 3.0 * PITCH, y_mm: 41.05, playable_surface: true }),
        "KeyT" => Some(KeyCoord { x_mm: 38.1 + 4.0 * PITCH, y_mm: 41.05, playable_surface: true }),
        "KeyY" => Some(KeyCoord { x_mm: 38.1 + 5.0 * PITCH, y_mm: 41.05, playable_surface: true }),
        "KeyU" => Some(KeyCoord { x_mm: 38.1 + 6.0 * PITCH, y_mm: 41.05, playable_surface: true }),
        "KeyI" => Some(KeyCoord { x_mm: 38.1 + 7.0 * PITCH, y_mm: 41.05, playable_surface: true }),
        "KeyO" => Some(KeyCoord { x_mm: 38.1 + 8.0 * PITCH, y_mm: 41.05, playable_surface: true }),
        "KeyP" => Some(KeyCoord { x_mm: 38.1 + 9.0 * PITCH, y_mm: 41.05, playable_surface: true }),
        "BracketLeft" => Some(KeyCoord { x_mm: 38.1 + 10.0 * PITCH, y_mm: 41.05, playable_surface: false }),
        "BracketRight" => Some(KeyCoord { x_mm: 38.1 + 11.0 * PITCH, y_mm: 41.05, playable_surface: false }),
        "Backslash" => Some(KeyCoord { x_mm: 271.5, y_mm: 41.05, playable_surface: true }),

        // Row 3: Home row (y = 60.1)
        "CapsLock" => Some(KeyCoord { x_mm: 16.7, y_mm: 60.1, playable_surface: true }),
        "KeyA" => Some(KeyCoord { x_mm: 42.9, y_mm: 60.1, playable_surface: true }),
        "KeyS" => Some(KeyCoord { x_mm: 42.9 + PITCH, y_mm: 60.1, playable_surface: true }),
        "KeyD" => Some(KeyCoord { x_mm: 42.9 + 2.0 * PITCH, y_mm: 60.1, playable_surface: true }),
        "KeyF" => Some(KeyCoord { x_mm: 42.9 + 3.0 * PITCH, y_mm: 60.1, playable_surface: true }),
        "KeyG" => Some(KeyCoord { x_mm: 42.9 + 4.0 * PITCH, y_mm: 60.1, playable_surface: true }),
        "KeyH" => Some(KeyCoord { x_mm: 42.9 + 5.0 * PITCH, y_mm: 60.1, playable_surface: true }),
        "KeyJ" => Some(KeyCoord { x_mm: 42.9 + 6.0 * PITCH, y_mm: 60.1, playable_surface: true }),
        "KeyK" => Some(KeyCoord { x_mm: 42.9 + 7.0 * PITCH, y_mm: 60.1, playable_surface: true }),
        "KeyL" => Some(KeyCoord { x_mm: 42.9 + 8.0 * PITCH, y_mm: 60.1, playable_surface: true }),
        "Semicolon" => Some(KeyCoord { x_mm: 42.9 + 9.0 * PITCH, y_mm: 60.1, playable_surface: true }),
        "Quote" => Some(KeyCoord { x_mm: 42.9 + 10.0 * PITCH, y_mm: 60.1, playable_surface: true }),
        "Enter" => Some(KeyCoord { x_mm: 264.3, y_mm: 60.1, playable_surface: true }),

        // Row 4: Bottom row (y = 79.15, including ISO IntlBackslash)
        "ShiftLeft" => Some(KeyCoord { x_mm: 21.4, y_mm: 79.15, playable_surface: false }),
        "IntlBackslash" => Some(KeyCoord { x_mm: 33.3, y_mm: 79.15, playable_surface: true }),
        "KeyZ" => Some(KeyCoord { x_mm: 52.4, y_mm: 79.15, playable_surface: true }),
        "KeyX" => Some(KeyCoord { x_mm: 52.4 + PITCH, y_mm: 79.15, playable_surface: true }),
        "KeyC" => Some(KeyCoord { x_mm: 52.4 + 2.0 * PITCH, y_mm: 79.15, playable_surface: true }),
        "KeyV" => Some(KeyCoord { x_mm: 52.4 + 3.0 * PITCH, y_mm: 79.15, playable_surface: true }),
        "KeyB" => Some(KeyCoord { x_mm: 52.4 + 4.0 * PITCH, y_mm: 79.15, playable_surface: true }),
        "KeyN" => Some(KeyCoord { x_mm: 52.4 + 5.0 * PITCH, y_mm: 79.15, playable_surface: true }),
        "KeyM" => Some(KeyCoord { x_mm: 52.4 + 6.0 * PITCH, y_mm: 79.15, playable_surface: true }),
        "Comma" => Some(KeyCoord { x_mm: 52.4 + 7.0 * PITCH, y_mm: 79.15, playable_surface: true }),
        "Period" => Some(KeyCoord { x_mm: 52.4 + 8.0 * PITCH, y_mm: 79.15, playable_surface: true }),
        "Slash" => Some(KeyCoord { x_mm: 52.4 + 9.0 * PITCH, y_mm: 79.15, playable_surface: true }),
        "ShiftRight" => Some(KeyCoord { x_mm: 259.5, y_mm: 79.15, playable_surface: false }),

        // Row 5: Modifiers + Space + Arrows (y = 98.2)
        "ControlLeft" => Some(KeyCoord { x_mm: 11.9, y_mm: 98.2, playable_surface: false }),
        "AltLeft" => Some(KeyCoord { x_mm: 35.7, y_mm: 98.2, playable_surface: false }),
        "MetaLeft" => Some(KeyCoord { x_mm: 59.5, y_mm: 98.2, playable_surface: false }),
        "Space" => Some(KeyCoord { x_mm: 131.0, y_mm: 98.2, playable_surface: false }),
        "MetaRight" => Some(KeyCoord { x_mm: 202.4, y_mm: 98.2, playable_surface: false }),
        "AltRight" => Some(KeyCoord { x_mm: 226.2, y_mm: 98.2, playable_surface: false }),
        "ControlRight" => Some(KeyCoord { x_mm: 266.7, y_mm: 98.2, playable_surface: false }),
        "ArrowLeft" => Some(KeyCoord { x_mm: 295.0, y_mm: 98.2, playable_surface: false }),
        "ArrowDown" => Some(KeyCoord { x_mm: 314.0, y_mm: 98.2, playable_surface: false }),
        "ArrowUp" => Some(KeyCoord { x_mm: 314.0, y_mm: 79.15, playable_surface: false }),
        "ArrowRight" => Some(KeyCoord { x_mm: 333.0, y_mm: 98.2, playable_surface: false }),
        _ => None,
    }
}

/// Hand side resolved dynamically from physical cluster centroids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterHand {
    Left,
    Right,
}

/// Playable impulse generated after anti-mispress filtering and multi-finger clustering.
#[derive(Debug, Clone, PartialEq)]
pub struct KeyImpulse {
    pub hand: ClusterHand,
    pub finger_count: u8,
    pub velocity_proxy: f32,
    pub iki_ms: f32,
    pub x_mm: f32,
    pub y_mm: f32,
    pub code: String,
    pub is_chord_bloom_only: bool,
    pub timestamp_ms: f64,
}

/// Result of processing a single [`RawKeyEvent`] in conductor kinematics mode.
#[derive(Debug, Clone, PartialEq)]
pub enum KeyInputOutcome {
    PlayableImpulse(KeyImpulse),
    AllKeysReleased,
    SustainChanged(f32),
    VampChanged(bool),
    BranchSelected(BranchKind),
    DensityNudged(f32),
    MergedMispress,
    Ignored,
}

/// Real-time snapshot of keyboard, mouse baton, and gamepad kinematics for the 100 Hz control loop.
#[derive(Debug, Clone, PartialEq)]
pub struct KinematicsSnapshot {
    pub key_active: bool,
    pub keys_held_count: usize,
    pub left_centroid_x: f32,
    pub right_centroid_x: f32,
    pub left_row_color: i8,
    pub right_octave_shift: i8,
    pub last_hand: ClusterHand,
    pub finger_count: u8,
    pub mispress_merged: u32,
    pub left_impulse: f32,
    pub right_impulse: f32,
    pub hold_duration_sec: f32,
    pub inter_onset_rate_hz: f32,
    pub key_accel: f32,
    pub hand_spread_mm: f32,
    pub lr_offset_ms: f32,
    pub anti_mispress_confidence: f32,
    pub cluster_velocity_proxy: f32,
    pub sustain_pedal: f32,
    pub vamp_hold: bool,
    pub baton_x: f32,
    pub baton_y: f32,
    pub baton_density: f32,
    pub baton_active: bool,
    pub baton_left_down: bool,
    pub baton_right_down: bool,
    pub gamepad_lt: f32,
    pub gamepad_rt: f32,
    pub gamepad_lsx: f32,
    pub gamepad_lsy: f32,
    pub gamepad_rsx: f32,
    pub gamepad_rsy: f32,
    pub gamepad_buttons: u32,
    pub gamepad_active: bool,
}

impl KinematicsSnapshot {
    pub fn to_telemetry(&self) -> HandClusterTelemetry {
        HandClusterTelemetry {
            left_centroid_x: self.left_centroid_x,
            right_centroid_x: self.right_centroid_x,
            finger_count: self.finger_count,
            mispress_merged: self.mispress_merged,
        }
    }
}

#[derive(Debug, Clone)]
struct RecentPress {
    x_mm: f32,
    y_mm: f32,
    time_ms: f64,
    hand: ClusterHand,
}

fn y_mm_to_row(y_mm: f32) -> f32 {
    ((y_mm - 22.0) / 19.05).clamp(0.0, 3.0)
}

/// Dynamic two-hand keyboard kinematics & spatial-temporal anti-mispress clusterer.
#[derive(Debug, Clone)]
pub struct KinematicsTracker {
    anti_mispress_ms: f32,
    anti_mispress_mm: f32,
    multi_finger_window_ms: f32,
    multi_finger_min_dist_mm: f32,

    left_centroid_x: f32,
    right_centroid_x: f32,
    left_home_row: f32,
    left_row_ema: f32,
    right_home_row: f32,
    right_row_ema: f32,
    left_home_x: f32,
    right_home_x: f32,
    right_drift_ema_x: f32,
    right_home_initialized: bool,
    last_hand: ClusterHand,
    last_left_press_ms: f64,
    last_right_press_ms: f64,
    last_trigger_ms: f64,
    hold_start_ms: f64,

    held_playable_keys: HashSet<String>,
    held_utility_keys: HashSet<String>,
    merged_to_cluster_keys: HashSet<String>,
    recent_presses: Vec<RecentPress>,

    finger_count: u8,
    mispress_merged: u32,
    left_impulse: f32,
    right_impulse: f32,
    inter_onset_rate_hz: f32,
    prev_inter_onset_rate_hz: f32,
    key_accel: f32,
    hand_spread_mm: f32,
    lr_offset_ms: f32,
    anti_mispress_confidence: f32,
    cluster_velocity_proxy: f32,

    keyboard_sustain: f32,
    keyboard_vamp_hold: bool,

    baton_enabled: bool,
    baton_x: f32,
    baton_y: f32,
    baton_density: f32,
    baton_left_down: bool,
    baton_right_down: bool,
    baton_last_active_ms: f64,

    gamepad_lt: f32,
    gamepad_rt: f32,
    gamepad_lsx: f32,
    gamepad_lsy: f32,
    gamepad_rsx: f32,
    gamepad_rsy: f32,
    gamepad_buttons: u32,
    gamepad_last_active_ms: f64,
}

impl Default for KinematicsTracker {
    fn default() -> Self {
        Self::new(14.0, 24.0, true)
    }
}

impl KinematicsTracker {
    pub fn new(anti_mispress_ms: f32, anti_mispress_mm: f32, baton_enabled: bool) -> Self {
        Self {
            anti_mispress_ms: anti_mispress_ms.clamp(2.0, 45.0),
            anti_mispress_mm: anti_mispress_mm.clamp(10.0, 45.0),
            multi_finger_window_ms: 28.0,
            multi_finger_min_dist_mm: 36.0,
            left_centroid_x: 82.0,
            right_centroid_x: 200.0,
            left_home_row: 2.0,
            left_row_ema: 2.0,
            right_home_row: 2.0,
            right_row_ema: 2.0,
            left_home_x: 82.0,
            right_home_x: 185.0,
            right_drift_ema_x: 185.0,
            right_home_initialized: false,
            last_hand: ClusterHand::Right,
            last_left_press_ms: -10_000.0,
            last_right_press_ms: -10_000.0,
            last_trigger_ms: -10_000.0,
            hold_start_ms: 0.0,
            held_playable_keys: HashSet::new(),
            held_utility_keys: HashSet::new(),
            merged_to_cluster_keys: HashSet::new(),
            recent_presses: Vec::with_capacity(16),
            finger_count: 1,
            mispress_merged: 0,
            left_impulse: 0.0,
            right_impulse: 0.0,
            inter_onset_rate_hz: 0.0,
            prev_inter_onset_rate_hz: 0.0,
            key_accel: 0.0,
            hand_spread_mm: 0.0,
            lr_offset_ms: 0.0,
            anti_mispress_confidence: 1.0,
            cluster_velocity_proxy: 0.65,
            keyboard_sustain: 0.0,
            keyboard_vamp_hold: false,
            baton_enabled,
            baton_x: 0.5,
            baton_y: 0.5,
            baton_density: 0.5,
            baton_left_down: false,
            baton_right_down: false,
            baton_last_active_ms: -10_000.0,
            gamepad_lt: 0.0,
            gamepad_rt: 0.0,
            gamepad_lsx: 0.0,
            gamepad_lsy: 0.0,
            gamepad_rsx: 0.0,
            gamepad_rsy: 0.0,
            gamepad_buttons: 0,
            gamepad_last_active_ms: -10_000.0,
        }
    }

    pub fn update_config(
        &mut self,
        anti_mispress_ms: f32,
        anti_mispress_mm: f32,
        baton_enabled: bool,
    ) {
        self.anti_mispress_ms = anti_mispress_ms.clamp(2.0, 45.0);
        self.anti_mispress_mm = anti_mispress_mm.clamp(10.0, 45.0);
        self.baton_enabled = baton_enabled;
    }

    pub fn clear_held_keys(&mut self) {
        self.held_playable_keys.clear();
        self.held_utility_keys.clear();
        self.merged_to_cluster_keys.clear();
        self.left_impulse = 0.0;
        self.right_impulse = 0.0;
        self.hold_start_ms = 0.0;
        self.keyboard_sustain = 0.0;
        self.keyboard_vamp_hold = false;
    }

    pub fn held_keys_count(&self) -> usize {
        self.held_playable_keys.len()
    }

    /// Left-hand adaptive row offset relative to natural home row (`+1` forward, `0` home, `-1` back).
    pub fn left_row_color(&self) -> i8 {
        let diff = self.left_home_row - self.left_row_ema;
        if diff >= 0.45 {
            1
        } else if diff <= -0.45 {
            -1
        } else {
            0
        }
    }

    /// Right-hand horizontal drift octave offset (`-1`, `0`, `+1`) relative to adaptive home X.
    pub fn right_octave_shift(&self) -> i8 {
        let drift = self.right_drift_ema_x - self.right_home_x;
        if drift >= 34.0 {
            1
        } else if drift <= -34.0 {
            -1
        } else {
            0
        }
    }

    pub fn left_home_row(&self) -> f32 {
        self.left_home_row
    }

    pub fn right_home_row(&self) -> f32 {
        self.right_home_row
    }

    pub fn left_home_x(&self) -> f32 {
        self.left_home_x
    }

    pub fn right_home_x(&self) -> f32 {
        self.right_home_x
    }

    /// Processes a physical key event in FreeConductor mode (zero key memorization).
    pub fn handle_key_event(&mut self, ev: &RawKeyEvent, now_ms: f64) -> KeyInputOutcome {
        let is_down = ev.action == KeyAction::Down;
        let ts = if ev.timestamp_ms.is_finite() {
            ev.timestamp_ms
        } else {
            now_ms
        };

        if ev.code == "Space" {
            if is_down && self.held_utility_keys.insert(ev.code.clone()) {
                self.keyboard_sustain = 0.88;
                return KeyInputOutcome::SustainChanged(0.88);
            } else if !is_down && self.held_utility_keys.remove(&ev.code) {
                self.keyboard_sustain = 0.0;
                return KeyInputOutcome::SustainChanged(0.0);
            }
            return KeyInputOutcome::Ignored;
        }

        if ev.code == "ShiftLeft" || ev.code == "ShiftRight" {
            if is_down {
                self.held_utility_keys.insert(ev.code.clone());
                if !self.keyboard_vamp_hold {
                    self.keyboard_vamp_hold = true;
                    return KeyInputOutcome::VampChanged(true);
                }
            } else {
                self.held_utility_keys.remove(&ev.code);
                if !self.held_utility_keys.contains("ShiftLeft")
                    && !self.held_utility_keys.contains("ShiftRight")
                    && self.keyboard_vamp_hold
                {
                    self.keyboard_vamp_hold = false;
                    return KeyInputOutcome::VampChanged(false);
                }
            }
            return KeyInputOutcome::Ignored;
        }

        if is_down {
            match ev.code.as_str() {
                "Digit1" => return KeyInputOutcome::BranchSelected(BranchKind::Sparse),
                "Digit2" => return KeyInputOutcome::BranchSelected(BranchKind::Standard),
                "Digit3" => return KeyInputOutcome::BranchSelected(BranchKind::Virtuoso),
                "Digit4" => return KeyInputOutcome::BranchSelected(BranchKind::DarkMinor),
                "Digit5" => return KeyInputOutcome::BranchSelected(BranchKind::Jazz),
                "Digit6" => return KeyInputOutcome::BranchSelected(BranchKind::Baroque),
                "BracketLeft" => {
                    self.baton_density = (self.baton_density - 0.2).clamp(0.0, 1.0);
                    return KeyInputOutcome::DensityNudged(self.baton_density);
                }
                "BracketRight" => {
                    self.baton_density = (self.baton_density + 0.2).clamp(0.0, 1.0);
                    return KeyInputOutcome::DensityNudged(self.baton_density);
                }
                _ => {}
            }
        }

        let Some(coord) = key_coord(&ev.code) else {
            return KeyInputOutcome::Ignored;
        };
        if !coord.playable_surface {
            return KeyInputOutcome::Ignored;
        }

        if !is_down {
            self.held_playable_keys.remove(&ev.code);
            self.merged_to_cluster_keys.remove(&ev.code);
            if self.held_playable_keys.is_empty() {
                self.left_impulse = 0.0;
                self.right_impulse = 0.0;
                self.hold_start_ms = 0.0;
                return KeyInputOutcome::AllKeysReleased;
            }
            return KeyInputOutcome::Ignored;
        }

        // Ignore OS key auto-repeat while key is already physically held.
        if !self.held_playable_keys.insert(ev.code.clone()) {
            return KeyInputOutcome::Ignored;
        }
        if self.hold_start_ms <= 0.0 {
            self.hold_start_ms = now_ms;
        }

        self.recent_presses.retain(|p| (ts - p.time_ms) <= 350.0);

        let x = coord.x_mm;
        let y = coord.y_mm;

        // 1. Dynamic Two-Hand Centroid Classification (NO fixed G/H fence).
        let left_recent = (now_ms - self.last_left_press_ms) < 900.0;
        let right_recent = (now_ms - self.last_right_press_ms) < 900.0;
        let assigned_hand = if left_recent && !right_recent && (x - self.left_centroid_x).abs() < 64.0 {
            ClusterHand::Left
        } else if right_recent && !left_recent && (x - self.right_centroid_x).abs() < 64.0 {
            ClusterHand::Right
        } else if (x - self.left_centroid_x).abs() <= (x - self.right_centroid_x).abs() {
            ClusterHand::Left
        } else {
            ClusterHand::Right
        };

        // 2. Anti-Mispress Spatial-Temporal Clusterer.
        for prev in &self.recent_presses {
            let dt = (ts - prev.time_ms).abs() as f32;
            let dist = (x - prev.x_mm).hypot(y - prev.y_mm);
            if dt <= self.anti_mispress_ms && dist <= self.anti_mispress_mm {
                self.mispress_merged += 1;
                self.merged_to_cluster_keys.insert(ev.code.clone());
                self.anti_mispress_confidence = (self.anti_mispress_confidence * 0.85).max(0.35);
                return KeyInputOutcome::MergedMispress;
            }
        }

        // 3. Smooth dynamic hand centroid, adaptive home row Y, and home X tracking while preserving L < R separation >= 42mm.
        let row = y_mm_to_row(y);
        match assigned_hand {
            ClusterHand::Left => {
                self.left_centroid_x = (self.left_centroid_x * 0.72 + x * 0.28)
                    .clamp(25.0, self.right_centroid_x - 42.0);
                self.left_home_x = (self.left_home_x * 0.94 + x * 0.06)
                    .clamp(30.0, self.right_centroid_x - 42.0);
                self.left_row_ema = self.left_row_ema * 0.15 + row * 0.85;
                self.left_home_row = (self.left_home_row * 0.94 + row * 0.06).clamp(0.0, 3.0);
                self.last_left_press_ms = now_ms;
                self.left_impulse = 1.0;
            }
            ClusterHand::Right => {
                self.right_centroid_x = (self.right_centroid_x * 0.72 + x * 0.28)
                    .clamp(self.left_centroid_x + 42.0, 275.0);
                if !self.right_home_initialized {
                    self.right_home_initialized = true;
                    if (145.0..=205.0).contains(&x) {
                        self.right_home_x = x;
                        self.right_drift_ema_x = x;
                    } else {
                        self.right_drift_ema_x = self.right_drift_ema_x * 0.15 + x * 0.85;
                    }
                } else {
                    self.right_drift_ema_x = self.right_drift_ema_x * 0.15 + x * 0.85;
                    self.right_home_x = (self.right_home_x * 0.96 + x * 0.04).clamp(135.0, 235.0);
                }
                self.right_row_ema = self.right_row_ema * 0.15 + row * 0.85;
                self.right_home_row = (self.right_home_row * 0.94 + row * 0.06).clamp(0.0, 3.0);
                self.last_right_press_ms = now_ms;
                self.right_impulse = 1.0;
            }
        }
        self.last_hand = assigned_hand;

        // 4. Multi-finger chord bloom clustering (>= 36mm spread within 28ms on same hand).
        let mut same_hand_recent = 0u8;
        let mut min_x = x;
        let mut max_x = x;
        let mut min_dt = 1000.0f32;
        for prev in self
            .recent_presses
            .iter()
            .filter(|p| p.hand == assigned_hand)
        {
            let dt = (ts - prev.time_ms).abs() as f32;
            let dist = (x - prev.x_mm).hypot(y - prev.y_mm);
            if dt <= self.multi_finger_window_ms && dist >= self.multi_finger_min_dist_mm {
                same_hand_recent = same_hand_recent.saturating_add(1);
                min_x = min_x.min(prev.x_mm);
                max_x = max_x.max(prev.x_mm);
                min_dt = min_dt.min(dt);
            }
        }
        let is_chord_bloom = same_hand_recent >= 1;
        self.finger_count = (1 + same_hand_recent).clamp(1, 5);
        self.hand_spread_mm = (max_x - min_x).max(0.0);

        let dt_since_last = if self.last_trigger_ms > -5_000.0 {
            (now_ms - self.last_trigger_ms).max(8.0) as f32
        } else {
            220.0
        };
        let inst_rate = (1000.0 / dt_since_last).min(20.0);
        self.prev_inter_onset_rate_hz = self.inter_onset_rate_hz;
        self.inter_onset_rate_hz = self.inter_onset_rate_hz * 0.45 + inst_rate * 0.55;
        self.key_accel = ((self.inter_onset_rate_hz - self.prev_inter_onset_rate_hz) / 8.0)
            .clamp(-1.0, 1.0);
        self.last_trigger_ms = now_ms;

        if self.last_left_press_ms > -5_000.0 && self.last_right_press_ms > -5_000.0 {
            self.lr_offset_ms =
                (self.last_right_press_ms - self.last_left_press_ms).clamp(-150.0, 150.0) as f32;
        }

        self.anti_mispress_confidence = (self.anti_mispress_confidence * 0.7 + 0.3).min(1.0);
        let rate_norm = (self.inter_onset_rate_hz / 10.0).min(1.0);
        let finger_boost = (self.finger_count.saturating_sub(1)) as f32 * 0.08;
        let single_penalty = if min_dt < 28.0 { 0.0 } else { 0.04 };
        self.cluster_velocity_proxy =
            (0.48 + 0.35 * rate_norm + finger_boost - single_penalty).clamp(0.30, 1.0);

        self.recent_presses.push(RecentPress {
            x_mm: x,
            y_mm: y,
            time_ms: ts,
            hand: assigned_hand,
        });

        KeyInputOutcome::PlayableImpulse(KeyImpulse {
            hand: assigned_hand,
            finger_count: self.finger_count,
            velocity_proxy: self.cluster_velocity_proxy,
            iki_ms: dt_since_last,
            x_mm: x,
            y_mm: y,
            code: ev.code.clone(),
            is_chord_bloom_only: is_chord_bloom,
            timestamp_ms: now_ms,
        })
    }

    /// Updates mouse baton state and returns `(sustain_changed, vamp_changed)`.
    pub fn handle_mouse_baton(
        &mut self,
        baton: &RawMouseBaton,
        now_ms: f64,
    ) -> (Option<f32>, Option<bool>) {
        if !self.baton_enabled {
            return (None, None);
        }
        let prev_left = self.baton_left_down;
        let prev_right = self.baton_right_down;

        if baton.x_norm.is_finite() {
            self.baton_x = self.baton_x * 0.45 + baton.x_norm.clamp(0.0, 1.0) * 0.55;
        }
        if baton.y_norm.is_finite() {
            self.baton_y = self.baton_y * 0.45 + baton.y_norm.clamp(0.0, 1.0) * 0.55;
        }
        if baton.wheel_delta.is_finite() && baton.wheel_delta.abs() > 0.001 {
            self.baton_density = (self.baton_density - baton.wheel_delta * 0.0025).clamp(0.0, 1.0);
        }
        self.baton_left_down = baton.left_down;
        self.baton_right_down = baton.right_down;

        let motion = baton.dx.abs() + baton.dy.abs() + baton.wheel_delta.abs();
        if motion > 0.4 || baton.left_down || baton.right_down {
            self.baton_last_active_ms = now_ms;
        }

        let sus_change = if baton.left_down != prev_left {
            Some(if baton.left_down { 0.72 } else { 0.0 })
        } else {
            None
        };
        let vamp_change = if baton.right_down != prev_right {
            Some(baton.right_down)
        } else {
            None
        };
        (sus_change, vamp_change)
    }

    pub fn handle_gamepad(&mut self, gp: &RawGamepadState, now_ms: f64) {
        self.gamepad_lt = if gp.lt.is_finite() { gp.lt.clamp(0.0, 1.0) } else { 0.0 };
        self.gamepad_rt = if gp.rt.is_finite() { gp.rt.clamp(0.0, 1.0) } else { 0.0 };
        self.gamepad_lsx = if gp.lsx.is_finite() { gp.lsx.clamp(-1.0, 1.0) } else { 0.0 };
        self.gamepad_lsy = if gp.lsy.is_finite() { gp.lsy.clamp(-1.0, 1.0) } else { 0.0 };
        self.gamepad_rsx = if gp.rsx.is_finite() { gp.rsx.clamp(-1.0, 1.0) } else { 0.0 };
        self.gamepad_rsy = if gp.rsy.is_finite() { gp.rsy.clamp(-1.0, 1.0) } else { 0.0 };
        self.gamepad_buttons = gp.buttons;

        let mag = self.gamepad_lt
            + self.gamepad_rt
            + self.gamepad_lsx.abs()
            + self.gamepad_lsy.abs()
            + self.gamepad_rsx.abs()
            + self.gamepad_rsy.abs()
            + if gp.buttons != 0 { 1.0 } else { 0.0 };
        if mag > 0.06 {
            self.gamepad_last_active_ms = now_ms;
        }
    }

    /// Advances 100 Hz impulse decay and produces a clean [`KinematicsSnapshot`].
    pub fn tick(&mut self, now_ms: f64) -> KinematicsSnapshot {
        let held_count = self.held_playable_keys.len();
        if held_count == 0 {
            self.left_impulse *= 0.65;
            self.right_impulse *= 0.65;
            if self.left_impulse < 0.02 {
                self.left_impulse = 0.0;
            }
            if self.right_impulse < 0.02 {
                self.right_impulse = 0.0;
            }
        } else {
            self.left_impulse *= 0.85;
            self.right_impulse *= 0.85;
        }
        self.snapshot(now_ms)
    }

    /// Reads the current [`KinematicsSnapshot`] without mutating impulse decay state.
    pub fn snapshot(&self, now_ms: f64) -> KinematicsSnapshot {
        let held_count = self.held_playable_keys.len();

        let hold_duration_sec = if held_count > 0 && self.hold_start_ms > 0.0 {
            ((now_ms - self.hold_start_ms) / 1000.0).max(0.0) as f32
        } else {
            0.0
        };
        let key_active = held_count > 0 || self.left_impulse > 0.05 || self.right_impulse > 0.05;

        let baton_active = self.baton_enabled
            && (self.baton_left_down
                || self.baton_right_down
                || (now_ms - self.baton_last_active_ms) < 350.0);

        let gamepad_active = (now_ms - self.gamepad_last_active_ms) < 300.0;

        let effective_sustain = self
            .keyboard_sustain
            .max(if self.baton_left_down { 0.72 } else { 0.0 })
            .max(if gamepad_active && self.gamepad_lt > 0.06 {
                self.gamepad_lt
            } else {
                0.0
            });
        let effective_vamp =
            self.keyboard_vamp_hold || self.baton_right_down || ((self.gamepad_buttons & 32) != 0);

        KinematicsSnapshot {
            key_active,
            keys_held_count: held_count,
            left_centroid_x: self.left_centroid_x,
            right_centroid_x: self.right_centroid_x,
            left_row_color: self.left_row_color(),
            right_octave_shift: self.right_octave_shift(),
            last_hand: self.last_hand,
            finger_count: self.finger_count,
            mispress_merged: self.mispress_merged,
            left_impulse: self.left_impulse,
            right_impulse: self.right_impulse,
            hold_duration_sec,
            inter_onset_rate_hz: if key_active { self.inter_onset_rate_hz } else { 0.0 },
            key_accel: if key_active { self.key_accel } else { 0.0 },
            hand_spread_mm: if key_active { self.hand_spread_mm } else { 0.0 },
            lr_offset_ms: if key_active { self.lr_offset_ms } else { 0.0 },
            anti_mispress_confidence: if key_active {
                self.anti_mispress_confidence
            } else {
                0.0
            },
            cluster_velocity_proxy: if key_active {
                self.cluster_velocity_proxy
            } else {
                0.0
            },
            sustain_pedal: effective_sustain,
            vamp_hold: effective_vamp,
            baton_x: self.baton_x,
            baton_y: self.baton_y,
            baton_density: self.baton_density,
            baton_active,
            baton_left_down: self.baton_left_down,
            baton_right_down: self.baton_right_down,
            gamepad_lt: self.gamepad_lt,
            gamepad_rt: self.gamepad_rt,
            gamepad_lsx: self.gamepad_lsx,
            gamepad_lsy: self.gamepad_lsy,
            gamepad_rsx: self.gamepad_rsx,
            gamepad_rsy: self.gamepad_rsy,
            gamepad_buttons: self.gamepad_buttons,
            gamepad_active,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unstrung_protocol::KeyKind;

    fn down(code: &str, ts: f64) -> RawKeyEvent {
        RawKeyEvent {
            action: KeyAction::Down,
            code: code.to_string(),
            timestamp_ms: ts,
            key_kind: KeyKind::Char,
            dwell_ms: 0.0,
        }
    }

    #[test]
    fn anti_mispress_merges_adjacent_neighbor_keys_within_window() {
        let mut tracker = KinematicsTracker::new(14.0, 24.0, true);
        let first = tracker.handle_key_event(&down("KeyJ", 100.0), 100.0);
        assert!(matches!(first, KeyInputOutcome::PlayableImpulse(_)));

        // KeyK is 19.05 mm from KeyJ (<= 24.0 mm) and 8 ms later (<= 14.0 ms) -> merged!
        let brush = tracker.handle_key_event(&down("KeyK", 108.0), 108.0);
        assert_eq!(brush, KeyInputOutcome::MergedMispress);
        assert_eq!(tracker.tick(110.0).mispress_merged, 1);

        // Wide multi-finger spread: KeySemicolon is 38.1 mm from KeyJ (>= 36 mm) within 20 ms -> chord bloom!
        let spread = tracker.handle_key_event(&down("Semicolon", 120.0), 120.0);
        match spread {
            KeyInputOutcome::PlayableImpulse(imp) => {
                assert!(imp.is_chord_bloom_only);
                assert!(imp.finger_count >= 2);
            }
            other => panic!("expected chord bloom PlayableImpulse, got {other:?}"),
        }
    }

    #[test]
    fn dynamic_centroids_adapt_without_fixed_fence() {
        let mut tracker = KinematicsTracker::default();
        // Press KeyG (x ~ 119mm) right after left hand KeyA -> assigned Left dynamically.
        let _ = tracker.handle_key_event(&down("KeyA", 0.0), 0.0);
        let g_after_left = tracker.handle_key_event(&down("KeyG", 100.0), 100.0);
        match g_after_left {
            KeyInputOutcome::PlayableImpulse(imp) => assert_eq!(imp.hand, ClusterHand::Left),
            other => panic!("expected Left impulse, got {other:?}"),
        }
    }

    fn up(code: &str, ts: f64) -> RawKeyEvent {
        RawKeyEvent {
            action: KeyAction::Up,
            code: code.to_string(),
            timestamp_ms: ts,
            key_kind: KeyKind::Char,
            dwell_ms: 40.0,
        }
    }

    #[test]
    fn adaptive_left_row_color_and_right_octave_shift_track_natural_posture() {
        let mut tracker = KinematicsTracker::default();
        assert_eq!(tracker.left_row_color(), 0);
        assert_eq!(tracker.right_octave_shift(), 0);

        // Home row KeyA -> 0; forward KeyQ -> +1; back KeyZ -> -1.
        let _ = tracker.handle_key_event(&down("KeyA", 10.0), 10.0);
        assert_eq!(tracker.left_row_color(), 0);
        let _ = tracker.handle_key_event(&up("KeyA", 50.0), 50.0);
        let _ = tracker.handle_key_event(&down("KeyQ", 120.0), 120.0);
        assert_eq!(tracker.left_row_color(), 1);
        let _ = tracker.handle_key_event(&up("KeyQ", 160.0), 160.0);
        let _ = tracker.handle_key_event(&down("KeyZ", 240.0), 240.0);
        assert_eq!(tracker.left_row_color(), -1);
        let _ = tracker.handle_key_event(&up("KeyZ", 280.0), 280.0);

        // Right hand anchor on KeyJ -> 0; drift right to Quote -> +1; return to KeyJ -> 0.
        let _ = tracker.handle_key_event(&down("KeyJ", 300.0), 300.0);
        assert_eq!(tracker.right_octave_shift(), 0);
        let _ = tracker.handle_key_event(&up("KeyJ", 340.0), 340.0);
        let _ = tracker.handle_key_event(&down("Quote", 420.0), 420.0);
        assert_eq!(tracker.right_octave_shift(), 1);
        let _ = tracker.handle_key_event(&up("Quote", 460.0), 460.0);
        let _ = tracker.handle_key_event(&down("KeyJ", 540.0), 540.0);
        assert_eq!(tracker.right_octave_shift(), 0);

        // Right hand anchor on KeyL -> drift left to KeyH -> -1.
        let mut left_drift = KinematicsTracker::default();
        let _ = left_drift.handle_key_event(&down("KeyL", 10.0), 10.0);
        assert_eq!(left_drift.right_octave_shift(), 0);
        let _ = left_drift.handle_key_event(&up("KeyL", 50.0), 50.0);
        let _ = left_drift.handle_key_event(&down("KeyH", 140.0), 140.0);
        assert_eq!(left_drift.right_octave_shift(), -1);

        // Settling on forward row over repeated presses adapts home row smoothly back to 0.
        let mut settle_tracker = KinematicsTracker::default();
        for i in 0..25 {
            let t = i as f64 * 120.0;
            let _ = settle_tracker.handle_key_event(&down("KeyQ", t), t);
            let _ = settle_tracker.handle_key_event(&up("KeyQ", t + 40.0), t + 40.0);
        }
        assert_eq!(settle_tracker.left_row_color(), 0);
        assert!(settle_tracker.left_home_row() < 1.3);
    }
}
