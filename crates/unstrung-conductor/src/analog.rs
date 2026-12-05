use unstrung_protocol::AnalogHardwareFrame;

use crate::engine::{ConductorEngine, ConductorOutput, ConductorStepOutput};

pub const TONNETZ_HEX_COUNT: usize = 30;
pub const MELODY_PAD_COUNT: usize = 20;

const PRESS_THRESHOLD: f32 = 0.14;
const RELEASE_THRESHOLD: f32 = 0.08;
const RIBBON_ACTIVE_THRESHOLD: f32 = 0.06;
const AXIS_DEADZONE: f32 = 0.04;
const WHEEL_EPSILON: f32 = 0.0005;

/// Definition of a single hex key in the 30-pad symmetric Euler Tonnetz (`[3, 4, 5, 6, 5, 4, 3]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TonnetzHexDef {
    pub index: u8,
    pub q: i8,
    pub r: i8,
    pub rel_pc: u8,
    pub default_quality: &'static str,
    pub is_borrowed: bool,
}

const fn hex_def(
    index: u8,
    q: i8,
    r: i8,
    default_quality: &'static str,
    is_borrowed: bool,
) -> TonnetzHexDef {
    let rel_pc = ((7 * (q as i32) + 3 * (r as i32)).rem_euclid(12)) as u8;
    TonnetzHexDef {
        index,
        q,
        r,
        rel_pc,
        default_quality,
        is_borrowed,
    }
}

/// Canonical 30-hex Tonnetz layout matching `TonnetzGrid.ts` (`RAW_HEX_GRID`).
pub const TONNETZ_HEX_GRID: [TonnetzHexDef; TONNETZ_HEX_COUNT] = [
    // Row r = -3 (3 pads)
    hex_def(0, 1, -3, "min", false),
    hex_def(1, 2, -3, "maj", false),
    hex_def(2, 3, -3, "min", false),
    // Row r = -2 (4 pads)
    hex_def(3, 0, -2, "dim7", false),
    hex_def(4, 1, -2, "dom7", false),
    hex_def(5, 2, -2, "maj7", false),
    hex_def(6, 3, -2, "maj", false),
    // Row r = -1 (5 pads)
    hex_def(7, -1, -1, "min7", false),
    hex_def(8, 0, -1, "min7", false),
    hex_def(9, 1, -1, "min7", false),
    hex_def(10, 2, -1, "dim7", false),
    hex_def(11, 3, -1, "dom7", false),
    // Row r = 0 (6 pads)
    hex_def(12, -2, 0, "maj", true),
    hex_def(13, -1, 0, "maj7", false),
    hex_def(14, 0, 0, "maj", false),
    hex_def(15, 1, 0, "maj", false),
    hex_def(16, 2, 0, "dom7", false),
    hex_def(17, 3, 0, "dom7", false),
    // Row r = +1 (5 pads)
    hex_def(18, -2, 1, "maj7", true),
    hex_def(19, -1, 1, "m6", true),
    hex_def(20, 0, 1, "min", true),
    hex_def(21, 1, 1, "maj7", true),
    hex_def(22, 2, 1, "dom7sus4", false),
    // Row r = +2 (4 pads)
    hex_def(23, -2, 2, "maj", true),
    hex_def(24, -1, 2, "maj", true),
    hex_def(25, 0, 2, "maj", true),
    hex_def(26, 1, 2, "dom7", false),
    // Row r = +3 (3 pads)
    hex_def(27, -2, 3, "min", true),
    hex_def(28, -1, 3, "min", true),
    hex_def(29, 0, 3, "dim7", true),
];

/// Relative semitones of the 20 right-hand melodic pads (`MELODY_PADS_20` in `TonnetzGrid.ts`).
pub const MELODY_PAD_REL_SEMITONES: [i8; MELODY_PAD_COUNT] = [
    12, 14, 16, 19, 21, // Row 0 (High): 1̇ 2̇ 3̇ 5̇ 6̇
    4, 5, 7, 9, 11, // Row 1 (Upper Home): 3 4 5 6 7
    -5, -3, -1, 0, 2, // Row 2 (Lower Home): 5̣ 6̣ 7̣ 1 2
    1, 3, 6, 8, 10, // Row 3 (Accidentals): ♯1 ♭3 ♯4 ♭6 ♭7
];

/// Looks up a Tonnetz hex definition by pad index (`0..30`).
pub fn tonnetz_hex(index: u8) -> Option<&'static TonnetzHexDef> {
    TONNETZ_HEX_GRID.get(index as usize)
}

/// Resolves `(root_rel_pc, quality, is_borrowed)` for a Tonnetz hex pad (`0..30`),
/// matching `buildChordTriggerFromHex` in `TonnetzGrid.ts`.
pub fn chord_trigger_for_hex(index: u8) -> Option<(u8, &'static str, bool)> {
    let key = tonnetz_hex(index)?;
    match (key.q, key.r) {
        (-1, 1) => Some((5, "m6", true)),
        (0, 1) => Some((0, "min", true)),
        (2, 1) => Some((7, "dom7sus4", false)),
        _ => Some((key.rel_pc, key.default_quality, key.is_borrowed)),
    }
}

/// Maps a right-hand melodic pad index (`0..20`) to a clamped MIDI note (`21..=108`),
/// matching `pad20ToMidi` in `TonnetzGrid.ts`.
pub fn pad20_to_midi(pad_index: u8, tonic_pc: u8, octave_shift: i8) -> Option<u8> {
    let &rel = MELODY_PAD_REL_SEMITONES.get(pad_index as usize)?;
    let raw = 72_i16 + ((tonic_pc % 12) as i16) + ((octave_shift as i16) * 12) + (rel as i16);
    Some(raw.clamp(21, 108) as u8)
}

/// Applies the `0.04` center deadzone to a normalized bipolar axis (`-1.0..=1.0`).
#[inline]
pub(crate) fn apply_axis_deadzone(raw_axis: f32) -> f32 {
    if !raw_axis.is_finite() {
        return 0.0;
    }
    let x = raw_axis.clamp(-1.0, 1.0);
    if x.abs() <= AXIS_DEADZONE {
        0.0
    } else {
        let scaled = ((x.abs() - AXIS_DEADZONE) / (1.0 - AXIS_DEADZONE)).clamp(0.0, 1.0);
        x.signum() * scaled
    }
}

/// Computes continuous `CC11` expression (`0.18..=1.0`) from normalized pressure & contact area.
#[inline]
pub(crate) fn map_pressure_to_cc11(pressure: f32, contact_area: f32) -> f32 {
    let p = if pressure.is_finite() {
        pressure.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let area = if contact_area.is_finite() {
        contact_area.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (0.18 + 0.82 * p + area * 0.08 * (1.0 - p)).clamp(0.18, 1.0)
}

/// Computes strike velocity (`24..=127`) from peak `dForce/dt` (`units/sec`) and force (`0..1`).
#[inline]
pub fn compute_strike_velocity(df_dt_per_sec: f32, force: f32) -> u8 {
    let df = if df_dt_per_sec.is_finite() {
        df_dt_per_sec.max(0.0)
    } else {
        0.0
    };
    let f = if force.is_finite() {
        force.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let rate_norm = (df / 85.0).clamp(0.0, 1.0);
    let drive = (0.62 * rate_norm + 0.38 * f).clamp(0.0, 1.0);
    ((24.0 + drive * 103.0).round() as i32).clamp(24, 127) as u8
}

#[derive(Debug, Clone, Copy)]
struct FsrSensorState {
    prev_force: f32,
    peak_df_dt: f32,
    pressed: bool,
    armed: bool,
}

impl Default for FsrSensorState {
    fn default() -> Self {
        Self {
            prev_force: 0.0,
            peak_df_dt: 0.0,
            pressed: false,
            armed: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum FsrTransition {
    Rising { velocity: u8, force: f32 },
    Sustained { force: f32 },
    Falling,
    Idle,
}

impl FsrSensorState {
    fn update(&mut self, raw_force: f32, dt_sec: f32) -> FsrTransition {
        let force = if raw_force.is_finite() {
            raw_force.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dt = dt_sec.max(0.001);
        let df_dt = ((force - self.prev_force) / dt).max(0.0);

        if !self.pressed {
            if force < RELEASE_THRESHOLD {
                self.armed = true;
                self.peak_df_dt = 0.0;
                self.prev_force = force;
                FsrTransition::Idle
            } else if self.armed && force >= PRESS_THRESHOLD {
                let effective_df_dt = df_dt.max(self.peak_df_dt);
                let velocity = compute_strike_velocity(effective_df_dt, force);
                self.pressed = true;
                self.armed = false;
                self.peak_df_dt = 0.0;
                self.prev_force = force;
                FsrTransition::Rising { velocity, force }
            } else {
                self.peak_df_dt = self.peak_df_dt.max(df_dt);
                self.prev_force = force;
                FsrTransition::Idle
            }
        } else if force < RELEASE_THRESHOLD {
            self.pressed = false;
            self.armed = true;
            self.peak_df_dt = 0.0;
            self.prev_force = force;
            FsrTransition::Falling
        } else {
            self.prev_force = force;
            FsrTransition::Sustained { force }
        }
    }
}

/// Stateful per-sensor hysteresis and `dForce/dt` strike-velocity processor for 250 Hz
/// `AnalogHardwareFrame` streams (`30` Tonnetz hex FSRs + `20` melodic pad FSRs + wheel + ribbon).
#[derive(Debug, Clone)]
pub struct AnalogHardwareProcessor {
    hex_sensors: [FsrSensorState; TONNETZ_HEX_COUNT],
    pad_sensors: [FsrSensorState; MELODY_PAD_COUNT],
    pressed_hex_stack: Vec<u8>,
    active_chord_hex: Option<u8>,
    last_timestamp_us: Option<u32>,
    sim_now_ms: f64,
    was_any_active: bool,
    was_ribbon_active: bool,
    last_active_pressure: f32,
    last_active_bend: f32,
}

impl Default for AnalogHardwareProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl AnalogHardwareProcessor {
    pub fn new() -> Self {
        Self {
            hex_sensors: [FsrSensorState::default(); TONNETZ_HEX_COUNT],
            pad_sensors: [FsrSensorState::default(); MELODY_PAD_COUNT],
            pressed_hex_stack: Vec::with_capacity(TONNETZ_HEX_COUNT),
            active_chord_hex: None,
            last_timestamp_us: None,
            sim_now_ms: 0.0,
            was_any_active: false,
            was_ribbon_active: false,
            last_active_pressure: 0.0,
            last_active_bend: 0.0,
        }
    }

    pub fn active_hex_count(&self) -> usize {
        self.hex_sensors.iter().filter(|s| s.pressed).count()
    }

    pub fn active_pad_count(&self) -> usize {
        self.pad_sensors.iter().filter(|s| s.pressed).count()
    }

    pub fn any_active(&self) -> bool {
        self.was_any_active
    }

    pub fn active_pressure(&self) -> f32 {
        self.last_active_pressure
    }

    pub fn active_bend(&self) -> f32 {
        self.last_active_bend
    }

    /// Processes one decoded 250 Hz `AnalogHardwareFrame` against `ConductorEngine`.
    pub fn process_hardware_frame(
        &mut self,
        engine: &mut ConductorEngine,
        frame: &AnalogHardwareFrame,
    ) -> ConductorStepOutput {
        let dt_sec = match self.last_timestamp_us {
            Some(prev_us) => {
                let dt_us = frame.timestamp_us.wrapping_sub(prev_us);
                let step_ms = if dt_us == 0 {
                    4.0
                } else {
                    (dt_us as f64 / 1000.0).clamp(0.5, 500.0)
                };
                self.sim_now_ms = self.sim_now_ms.max(engine.last_now_ms()) + step_ms;
                (step_ms / 1000.0).clamp(0.001, 0.5) as f32
            }
            None => {
                self.sim_now_ms = engine
                    .last_now_ms()
                    .max((frame.timestamp_us as f64) / 1000.0);
                0.004
            }
        };
        self.last_timestamp_us = Some(frame.timestamp_us);
        let now_ms = self.sim_now_ms;

        let mut out = ConductorOutput::default();
        let mut max_active_force: f32 = 0.0;
        let mut any_sensor_active = false;
        let mut emitted_activity = false;

        // 1. Scan 30 Tonnetz hex FSR channels with hysteresis + dForce/dt velocity.
        for (idx, sensor) in self.hex_sensors.iter_mut().enumerate() {
            let hex_idx = idx as u8;
            match sensor.update(frame.hex_forces[idx], dt_sec) {
                FsrTransition::Rising { velocity, force } => {
                    any_sensor_active = true;
                    max_active_force = max_active_force.max(force);
                    self.pressed_hex_stack.retain(|&h| h != hex_idx);
                    self.pressed_hex_stack.push(hex_idx);
                    let sub = engine.trigger_tonnetz_hex(hex_idx, velocity, true, now_ms);
                    merge_conductor_output(&mut out, sub);
                    self.active_chord_hex = Some(hex_idx);
                    emitted_activity = true;
                }
                FsrTransition::Sustained { force } => {
                    any_sensor_active = true;
                    max_active_force = max_active_force.max(force);
                }
                FsrTransition::Falling => {
                    self.pressed_hex_stack.retain(|&h| h != hex_idx);
                    if self.pressed_hex_stack.is_empty()
                        && let Some(prev_hex) = self.active_chord_hex.take()
                    {
                        let sub = engine.trigger_tonnetz_hex(prev_hex, 0, false, now_ms);
                        merge_conductor_output(&mut out, sub);
                        emitted_activity = true;
                    } else if self.active_chord_hex == Some(hex_idx) {
                        self.active_chord_hex = self.pressed_hex_stack.last().copied();
                    }
                }
                FsrTransition::Idle => {}
            }
        }

        // 2. Scan 20 right-hand melodic pad FSR channels with hysteresis + dForce/dt velocity.
        for (idx, sensor) in self.pad_sensors.iter_mut().enumerate() {
            let pad_idx = idx as u8;
            match sensor.update(frame.pad_forces[idx], dt_sec) {
                FsrTransition::Rising { velocity, force } => {
                    any_sensor_active = true;
                    max_active_force = max_active_force.max(force);
                    let sub = engine.trigger_melodic_pad(pad_idx, velocity, true, now_ms);
                    merge_conductor_output(&mut out, sub);
                    emitted_activity = true;
                }
                FsrTransition::Sustained { force } => {
                    any_sensor_active = true;
                    max_active_force = max_active_force.max(force);
                }
                FsrTransition::Falling => {
                    let sub = engine.trigger_melodic_pad(pad_idx, 0, false, now_ms);
                    merge_conductor_output(&mut out, sub);
                    emitted_activity = true;
                }
                FsrTransition::Idle => {}
            }
        }

        // 3. SoftPot ribbon sensor (continuous pitch bend + expression while ribbon_force > 0.06).
        let ribbon_force = if frame.ribbon_force.is_finite() {
            frame.ribbon_force.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let ribbon_active = ribbon_force > RIBBON_ACTIVE_THRESHOLD;
        let ribbon_bend = if ribbon_active {
            any_sensor_active = true;
            max_active_force = max_active_force.max(ribbon_force);
            let pos = if frame.ribbon_pos.is_finite() {
                frame.ribbon_pos.clamp(0.0, 1.0)
            } else {
                0.5
            };
            apply_axis_deadzone((pos - 0.5) * 2.0)
        } else {
            0.0
        };

        // 4. Phase Wheel continuous rotary encoder.
        let wheel_delta = if frame.wheel_delta.is_finite() {
            frame.wheel_delta
        } else {
            0.0
        };
        if wheel_delta.abs() > WHEEL_EPSILON {
            let wheel_vel =
                ((44.0 + max_active_force.max(0.45) * 80.0).round() as i32).clamp(24, 124) as u8;
            let sub = engine.handle_phase_wheel(wheel_delta, wheel_vel, now_ms);
            merge_conductor_output(&mut out, sub);
            emitted_activity = true;
        }

        // 5. Continuous expression & ribbon pitch-bend modulation during hold; damper close on release.
        if any_sensor_active {
            let expr = map_pressure_to_cc11(max_active_force, 0.0);
            engine.apply_continuous_analog_axes(
                expr,
                ribbon_bend,
                None,
                None,
                max_active_force,
                true,
                now_ms,
                &mut out,
            );
            self.last_active_pressure = max_active_force;
            self.last_active_bend = ribbon_bend;
            emitted_activity = true;
        } else {
            if self.was_ribbon_active {
                engine.apply_continuous_analog_axes(
                    0.18,
                    0.0,
                    None,
                    None,
                    0.0,
                    false,
                    now_ms,
                    &mut out,
                );
                emitted_activity = true;
            }
            if self.was_any_active {
                engine.close_analog_damper(now_ms, &mut out);
                emitted_activity = true;
            }
            self.last_active_pressure = 0.0;
            self.last_active_bend = 0.0;
        }

        self.was_any_active = any_sensor_active;
        self.was_ribbon_active = ribbon_active;

        if emitted_activity && out.telemetry.is_none() {
            out.telemetry = Some(engine.snapshot_telemetry(any_sensor_active, now_ms));
        }

        out
    }
}

pub(crate) fn merge_conductor_output(dst: &mut ConductorOutput, src: ConductorOutput) {
    dst.audio_commands.extend(src.audio_commands);
    dst.action_events.extend(src.action_events);
    dst.hand_keyframes.extend(src.hand_keyframes);
    if src.telemetry.is_some() {
        dst.telemetry = src.telemetry;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use unstrung_protocol::{
        AnalogForceSample, AnalogHardwareFrame, AnalogInputSource, InstrumentCategory,
    };

    use super::*;
    use crate::engine::SynthCommand;

    #[test]
    fn tonnetz_30_hex_and_20_pad_tables_match_euler_geometry_and_pad20_to_midi() {
        assert_eq!(TONNETZ_HEX_GRID.len(), 30);
        // Center tonic hex (index 14: q=0, r=0) -> relPc 0, maj
        assert_eq!(TONNETZ_HEX_GRID[14].q, 0);
        assert_eq!(TONNETZ_HEX_GRID[14].r, 0);
        assert_eq!(chord_trigger_for_hex(14), Some((0, "maj", false)));
        // Dominant V (index 15: q=1, r=0) -> relPc 7, maj
        assert_eq!(chord_trigger_for_hex(15), Some((7, "maj", false)));
        // Parallel minor i override (index 20: q=0, r=1) -> relPc 0, min
        assert_eq!(chord_trigger_for_hex(20), Some((0, "min", true)));
        // Verify Euler formula across all 30 entries
        for (i, hex) in TONNETZ_HEX_GRID.iter().enumerate() {
            assert_eq!(hex.index as usize, i);
            let expected = ((7 * hex.q as i32 + 3 * hex.r as i32).rem_euclid(12)) as u8;
            assert_eq!(hex.rel_pc, expected);
        }

        // Pad 13 is scale degree '1' (relSemitone = 0) -> C5 (72) in C major, D5 (74) in D major
        assert_eq!(pad20_to_midi(13, 0, 0), Some(72));
        assert_eq!(pad20_to_midi(13, 2, 0), Some(74));
        assert_eq!(pad20_to_midi(0, 0, 0), Some(84));
        assert_eq!(pad20_to_midi(19, 0, -1), Some(70));
        assert_eq!(pad20_to_midi(20, 0, 0), None);
    }

    #[test]
    fn handle_analog_force_maps_cc11_pitch_bend_deadzone_pedal_wheel_and_pads() {
        let mut engine = ConductorEngine::new();
        let mut cats = BTreeMap::new();
        cats.insert(0, InstrumentCategory::Keyboard);
        cats.insert(2, InstrumentCategory::BowedString);
        engine.set_channel_categories(cats);
        let mut gains = BTreeMap::new();
        gains.insert(0, 1.0);
        gains.insert(2, 0.85);
        let _ = engine.set_channel_gains(gains);

        // 1. Inside deadzone x = 0.03 -> NO PitchBend emitted; CC11 = 0.18 + 0.82 * 0.5 = 0.59; pedal -> CC64 + sustain_pedal.
        let s1 = AnalogForceSample {
            source: AnalogInputSource::ForceTouchTrackpad,
            pressure: 0.5,
            x: 0.03,
            y: 0.0,
            contact_area: 0.0,
            pedal: Some(0.75),
            wheel_delta: 0.0,
            hex_index: Some(14),
            pad_index: None,
            timestamp_ms: 100.0,
        };
        let out1 = engine.handle_analog_force(&s1);
        assert!(
            !out1
                .audio_commands
                .iter()
                .any(|c| matches!(c, SynthCommand::PitchBend { .. })),
            "x=0.03 within 0.04 deadzone must not emit PitchBend"
        );
        let cc11_ch0 = out1.audio_commands.iter().find_map(|c| match c {
            SynthCommand::ControlChange {
                channel: 0,
                cc: 11,
                value,
            } => Some(*value),
            _ => None,
        });
        assert!((cc11_ch0.unwrap() - 0.59).abs() < 1e-4);
        assert!(out1.audio_commands.iter().any(|c| matches!(
            c,
            SynthCommand::ControlChange {
                channel: 2,
                cc: 11,
                ..
            }
        )));
        assert!(out1.audio_commands.iter().any(|c| matches!(
            c,
            SynthCommand::ControlChange {
                channel: 0,
                cc: 64,
                value
            } if (*value - 0.75).abs() < 1e-4
        )));
        assert!(out1.action_events.iter().any(|e| e.is_note_on && e.channel == 0));
        let tel1 = out1.telemetry.unwrap();
        assert!((tel1.sustain_pedal - 0.75).abs() < 1e-4);

        // 2. Outside deadzone x = 0.52 + wheel_delta + pad_index 13
        let s2 = AnalogForceSample {
            source: AnalogInputSource::ForceTouchTrackpad,
            pressure: 0.8,
            x: 0.52,
            y: 0.3,
            contact_area: 0.25,
            pedal: Some(0.0),
            wheel_delta: 0.25,
            hex_index: None,
            pad_index: Some(13),
            timestamp_ms: 150.0,
        };
        let out2 = engine.handle_analog_force(&s2);
        assert!(out2.audio_commands.iter().any(|c| matches!(
            c,
            SynthCommand::PitchBend { channel: 2, value } if (*value - 0.5).abs() < 1e-4
        )));
        assert!(out2
            .action_events
            .iter()
            .any(|e| e.is_note_on && e.midi == 72));
        // Phase wheel emitted timed notes too
        assert!(
            out2.action_events.iter().filter(|e| e.is_note_on).count() >= 2,
            "expected both pad_index=13 and wheel_delta arpeggio triggers"
        );

        // 3. Explicit release of pad 13 + hex 14
        let s3 = AnalogForceSample {
            source: AnalogInputSource::ForceTouchTrackpad,
            pressure: 0.0,
            x: 0.01,
            y: 0.0,
            contact_area: 0.0,
            pedal: Some(0.0),
            wheel_delta: 0.0,
            hex_index: Some(14),
            pad_index: Some(13),
            timestamp_ms: 250.0,
        };
        let out3 = engine.handle_analog_force(&s3);
        assert!(out3
            .action_events
            .iter()
            .any(|e| !e.is_note_on && e.midi == 72));
        assert!(out3
            .audio_commands
            .iter()
            .any(|c| matches!(c, SynthCommand::PitchBend { value, .. } if *value == 0.0)));
    }

    #[test]
    fn analog_hardware_processor_hysteresis_df_dt_ribbon_wheel_and_damper_release() {
        // Test fast strike vs slow ramp velocity separation via dForce/dt
        let mut fast_proc = AnalogHardwareProcessor::new();
        let mut fast_eng = ConductorEngine::new();
        let mut f_idle = AnalogHardwareFrame {
            timestamp_us: 0,
            ..Default::default()
        };
        let _ = fast_proc.process_hardware_frame(&mut fast_eng, &f_idle);
        f_idle.timestamp_us = 4_000; // 4ms later
        f_idle.pad_forces[13] = 0.25; // dF/dt = 62.5/s
        let fast_out = fast_proc.process_hardware_frame(&mut fast_eng, &f_idle);
        let fast_vel = fast_out
            .action_events
            .iter()
            .find(|e| e.is_note_on && e.midi == 72)
            .map(|e| e.velocity)
            .expect("fast strike note_on");

        let mut slow_proc = AnalogHardwareProcessor::new();
        let mut slow_eng = ConductorEngine::new();
        let mut s_frame = AnalogHardwareFrame {
            timestamp_us: 0,
            ..Default::default()
        };
        let _ = slow_proc.process_hardware_frame(&mut slow_eng, &s_frame);
        s_frame.timestamp_us = 100_000; // 100ms later
        s_frame.pad_forces[13] = 0.25; // same force 0.25, much lower dF/dt = 2.5/s
        let slow_out = slow_proc.process_hardware_frame(&mut slow_eng, &s_frame);
        let slow_vel = slow_out
            .action_events
            .iter()
            .find(|e| e.is_note_on && e.midi == 72)
            .map(|e| e.velocity)
            .expect("slow ramp note_on");

        assert!(
            (24..=127).contains(&slow_vel) && (24..=127).contains(&fast_vel),
            "velocities must stay within 24..=127 (slow={slow_vel}, fast={fast_vel})"
        );
        assert!(
            fast_vel >= slow_vel + 30,
            "dForce/dt strike velocity must distinguish fast ({fast_vel}) vs slow ({slow_vel})"
        );

        // Hysteresis test: below 0.14 does not trigger; once >= 0.14, hovering at 0.10 stays held
        // without re-triggering; dropping < 0.08 releases note & closes damper.
        let mut proc = AnalogHardwareProcessor::new();
        let mut eng = ConductorEngine::new();

        // Pre-threshold 0.11 -> ignored
        let mut frame = AnalogHardwareFrame {
            timestamp_us: 4_000,
            ..Default::default()
        };
        frame.hex_forces[15] = 0.11;
        let out_pre = proc.process_hardware_frame(&mut eng, &frame);
        assert!(out_pre.action_events.is_empty());
        assert_eq!(proc.active_hex_count(), 0);

        // Rising edge >= 0.14 -> triggers V chord (relPc 7) + CC11
        frame.timestamp_us = 8_000;
        frame.hex_forces[15] = 0.65;
        let out_rise = proc.process_hardware_frame(&mut eng, &frame);
        assert!(out_rise.action_events.iter().any(|e| e.is_note_on));
        assert_eq!(proc.active_hex_count(), 1);
        assert_eq!(out_rise.telemetry.as_ref().unwrap().chord_root_rel_pc, 7);

        // Dip to 0.10 (between 0.08 and 0.14) + ribbon active -> stays held, NO re-trigger, modulates CC11 + PitchBend
        frame.timestamp_us = 12_000;
        frame.hex_forces[15] = 0.10;
        frame.ribbon_force = 0.70;
        frame.ribbon_pos = 0.90;
        frame.wheel_delta = 0.25;
        let out_hold = proc.process_hardware_frame(&mut eng, &frame);
        // Should NOT re-trigger hex chord (still 1 hex active), ribbon PitchBend emitted, wheel triggered
        assert_eq!(proc.active_hex_count(), 1);
        assert!(out_hold
            .audio_commands
            .iter()
            .any(|c| matches!(c, SynthCommand::PitchBend { value, .. } if *value > 0.7)));
        assert!(out_hold
            .audio_commands
            .iter()
            .any(|c| matches!(c, SynthCommand::ControlChange { cc: 11, .. })));

        // Release all sensors (< 0.08 and ribbon <= 0.06) -> releases chord + resets pitch bend + closes damper CC64=0
        frame.timestamp_us = 16_000;
        frame.hex_forces[15] = 0.03;
        frame.ribbon_force = 0.01;
        frame.wheel_delta = 0.0;
        let out_rel = proc.process_hardware_frame(&mut eng, &frame);
        assert_eq!(proc.active_hex_count(), 0);
        assert!(out_rel.action_events.iter().any(|e| !e.is_note_on));
        assert!(out_rel.audio_commands.iter().any(|c| matches!(
            c,
            SynthCommand::ControlChange {
                channel: 0,
                cc: 64,
                value
            } if *value == 0.0
        )));
    }
}
