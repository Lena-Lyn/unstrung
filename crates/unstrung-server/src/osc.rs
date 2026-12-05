use std::net::SocketAddr;

use unstrung_protocol::{
    AnalogForceSample, AnalogHardwareFrame, AnalogInputSource, KeyAction, KeyKind, RawKeyEvent,
    MRHW_MAGIC, MRHW_PACKET_LEN,
};
use rosc::{OscMessage, OscPacket, OscType};
use tokio::net::UdpSocket;
use tokio::sync::watch;
use tracing::{debug, info, warn};

use crate::runtime::{UnstrungRuntime, monotonic_ms};

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum OscControlCommand {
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
    Expression {
        rms: f32,
        rel_pitch_semi: f32,
        vibrato: f32,
    },
    TriggerKey {
        action: KeyAction,
        code: String,
        dwell_ms: f32,
    },
    HexForce {
        hex_index: u8,
        force: f32,
    },
    PadForce {
        pad_index: u8,
        force: f32,
    },
    Wheel {
        delta: f32,
        pressure: f32,
    },
    Ribbon {
        pos: f32,
        force: f32,
    },
}

/// Spawns an asynchronous dual-protocol UDP listener for 250 Hz `MRHW` v1 binary hardware
/// frames and OSC hardware controllers.
pub(crate) async fn spawn_osc_listener(
    bind_addr: &str,
    runtime: UnstrungRuntime,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Option<SocketAddr> {
    let trimmed = bind_addr.trim();
    if trimmed.is_empty() {
        return None;
    }

    let socket = match UdpSocket::bind(trimmed).await {
        Ok(sock) => sock,
        Err(err) => {
            warn!(bind_addr = %trimmed, error = %err, "failed to bind OSC/MRHW UDP listener");
            return None;
        }
    };

    let local_addr = socket.local_addr().ok()?;
    runtime
        .hardware()
        .set_osc_udp_addr(Some(local_addr.to_string()));
    info!(addr = %local_addr, "OSC & 250Hz MRHW UDP hardware listener active");

    tokio::spawn(async move {
        let mut buf = vec![0u8; 4096];
        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
                recv = socket.recv_from(&mut buf) => {
                    let Ok((len, _peer)) = recv else {
                        continue;
                    };
                    let pkt = &buf[..len];
                    if len >= MRHW_PACKET_LEN && pkt[..4] == MRHW_MAGIC {
                        match AnalogHardwareFrame::decode_mrhw_v1(pkt) {
                            Ok(frame) => {
                                runtime.hardware().increment_binary_packets();
                                let (output, active_pressure, active_bend) = {
                                    let mut proc_guard = runtime.hardware_processor().lock();
                                    let mut cond = runtime.conductor().lock();
                                    let out = proc_guard.process_hardware_frame(&mut cond, &frame);
                                    (out, proc_guard.active_pressure(), proc_guard.active_bend())
                                };
                                runtime.apply_conductor_output(output);
                                let force_bcast = runtime.hardware().record_analog_activity(
                                    AnalogInputSource::PicoFsrBinary,
                                    active_pressure,
                                    active_bend,
                                    None,
                                );
                                runtime.hardware().maybe_broadcast_status(
                                    runtime.ws_sender(),
                                    monotonic_ms(),
                                    force_bcast,
                                );
                            }
                            Err(err) => {
                                debug!(error = %err, "ignored invalid MRHW binary UDP packet");
                            }
                        }
                        continue;
                    }

                    match rosc::decoder::decode_udp(pkt) {
                        Ok((_rest, packet)) => {
                            runtime.hardware().increment_osc_packets();
                            let mut cmds = Vec::new();
                            collect_osc_commands(&packet, &mut cmds);
                            for cmd in cmds {
                                dispatch_osc_command(&runtime, cmd);
                            }
                            runtime.hardware().maybe_broadcast_status(
                                runtime.ws_sender(),
                                monotonic_ms(),
                                false,
                            );
                        }
                        Err(err) => {
                            debug!(error = %err, "ignored malformed OSC UDP packet");
                        }
                    }
                }
            }
        }
    });

    Some(local_addr)
}

pub(crate) fn collect_osc_commands(packet: &OscPacket, out: &mut Vec<OscControlCommand>) {
    match packet {
        OscPacket::Message(msg) => {
            if let Some(cmd) = parse_osc_message(msg) {
                out.push(cmd);
            }
        }
        OscPacket::Bundle(bundle) => {
            for inner in &bundle.content {
                collect_osc_commands(inner, out);
            }
        }
    }
}

pub(crate) fn parse_osc_message(msg: &OscMessage) -> Option<OscControlCommand> {
    let args = &msg.args;
    match msg.addr.as_str() {
        "/unstrung/note" => match args.as_slice() {
            [a0, a1, a2] => {
                let channel = osc_as_i32(a0)?.clamp(0, 15) as u8;
                let midi = osc_as_i32(a1)?.clamp(0, 127) as u8;
                let velocity = osc_as_velocity(a2)?;
                Some(OscControlCommand::Note {
                    channel,
                    midi,
                    velocity,
                    is_note_on: velocity > 0,
                })
            }
            [a0, a1] => {
                let midi = osc_as_i32(a0)?.clamp(0, 127) as u8;
                let velocity = osc_as_velocity(a1)?;
                Some(OscControlCommand::Note {
                    channel: 0,
                    midi,
                    velocity,
                    is_note_on: velocity > 0,
                })
            }
            _ => None,
        },
        "/unstrung/cc" => match args.as_slice() {
            [a0, a1, a2] => {
                let channel = osc_as_i32(a0)?.clamp(0, 15) as u8;
                let cc = osc_as_i32(a1)?.clamp(0, 127) as u8;
                let value = osc_as_unit_f32(a2)?;
                Some(OscControlCommand::ControlChange { channel, cc, value })
            }
            [a0, a1] => {
                let cc = osc_as_i32(a0)?.clamp(0, 127) as u8;
                let value = osc_as_unit_f32(a1)?;
                Some(OscControlCommand::ControlChange {
                    channel: 0,
                    cc,
                    value,
                })
            }
            _ => None,
        },
        "/unstrung/pitch_bend" => match args.as_slice() {
            [a0, a1] => {
                let channel = osc_as_i32(a0)?.clamp(0, 15) as u8;
                let value = osc_as_f32(a1)?.clamp(-1.0, 1.0);
                Some(OscControlCommand::PitchBend { channel, value })
            }
            [a0] => {
                let value = osc_as_f32(a0)?.clamp(-1.0, 1.0);
                Some(OscControlCommand::PitchBend { channel: 0, value })
            }
            _ => None,
        },
        "/unstrung/expression" => {
            let rms = args.first().and_then(osc_as_f32)?.clamp(0.0, 1.0);
            let rel_pitch_semi = args
                .get(1)
                .and_then(osc_as_f32)
                .unwrap_or(0.0)
                .clamp(-24.0, 24.0);
            let vibrato = args
                .get(2)
                .and_then(osc_as_f32)
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            Some(OscControlCommand::Expression {
                rms,
                rel_pitch_semi,
                vibrato,
            })
        }
        "/unstrung/trigger" => {
            let action = match args.first() {
                Some(OscType::String(s)) => match s.to_ascii_lowercase().as_str() {
                    "down" | "press" | "on" | "1" => KeyAction::Down,
                    "up" | "release" | "off" | "0" => KeyAction::Up,
                    _ => return None,
                },
                Some(other) => {
                    if osc_as_f32(other)? > 0.5 {
                        KeyAction::Down
                    } else {
                        KeyAction::Up
                    }
                }
                None => KeyAction::Down,
            };
            let code = args
                .get(1)
                .and_then(|v| match v {
                    OscType::String(s) if !s.trim().is_empty() => Some(s.clone()),
                    _ => None,
                })
                .unwrap_or_else(|| "Space".to_string());
            let dwell_ms = args
                .get(2)
                .and_then(osc_as_f32)
                .unwrap_or(0.0)
                .max(0.0);
            Some(OscControlCommand::TriggerKey {
                action,
                code,
                dwell_ms,
            })
        }
        "/unstrung/hex" => match args.as_slice() {
            [a0, a1] => {
                let index = osc_as_i32(a0)?;
                if !(0..30).contains(&index) {
                    return None;
                }
                let force = osc_as_f32(a1)?.clamp(0.0, 1.0);
                Some(OscControlCommand::HexForce {
                    hex_index: index as u8,
                    force,
                })
            }
            _ => None,
        },
        "/unstrung/pad" => match args.as_slice() {
            [a0, a1] => {
                let index = osc_as_i32(a0)?;
                if !(0..20).contains(&index) {
                    return None;
                }
                let force = osc_as_f32(a1)?.clamp(0.0, 1.0);
                Some(OscControlCommand::PadForce {
                    pad_index: index as u8,
                    force,
                })
            }
            _ => None,
        },
        "/unstrung/wheel" => match args.as_slice() {
            [a0, a1] => {
                let delta = osc_as_f32(a0)?;
                let pressure = osc_as_f32(a1)?.clamp(0.0, 1.0);
                Some(OscControlCommand::Wheel { delta, pressure })
            }
            [a0] => {
                let delta = osc_as_f32(a0)?;
                Some(OscControlCommand::Wheel {
                    delta,
                    pressure: 0.7,
                })
            }
            _ => None,
        },
        "/unstrung/ribbon" => match args.as_slice() {
            [a0, a1] => {
                let pos = osc_as_f32(a0)?.clamp(0.0, 1.0);
                let force = osc_as_f32(a1)?.clamp(0.0, 1.0);
                Some(OscControlCommand::Ribbon { pos, force })
            }
            _ => None,
        },
        _ => None,
    }
}

fn dispatch_osc_command(runtime: &UnstrungRuntime, cmd: OscControlCommand) {
    let now_ms = monotonic_ms();
    match cmd {
        OscControlCommand::Note {
            channel,
            midi,
            velocity,
            is_note_on,
        } => {
            let res = {
                let mut cond = runtime.conductor().lock();
                cond.handle_direct_note(channel, midi, velocity, is_note_on, now_ms)
            };
            if let Ok(out) = res {
                runtime.apply_conductor_output(out);
            }
        }
        OscControlCommand::ControlChange { channel, cc, value } => {
            let res = {
                let mut cond = runtime.conductor().lock();
                cond.handle_control_change(channel, cc, value, now_ms)
            };
            if let Ok(out) = res {
                runtime.apply_conductor_output(out);
            }
        }
        OscControlCommand::PitchBend { channel, value } => {
            let res = {
                let mut cond = runtime.conductor().lock();
                cond.handle_pitch_bend(channel, value, now_ms)
            };
            if let Ok(out) = res {
                runtime.apply_conductor_output(out);
            }
        }
        OscControlCommand::Expression {
            rms,
            rel_pitch_semi,
            vibrato,
        } => {
            runtime
                .conductor()
                .lock()
                .update_breath(rms > 0.01, rms, rel_pitch_semi, vibrato);
        }
        OscControlCommand::TriggerKey {
            action,
            code,
            dwell_ms,
        } => {
            let key_kind = if code.eq_ignore_ascii_case("space") {
                KeyKind::Space
            } else {
                KeyKind::Char
            };
            let ev = RawKeyEvent {
                action,
                code,
                timestamp_ms: now_ms,
                key_kind,
                dwell_ms,
            };
            let out = {
                let mut cond = runtime.conductor().lock();
                cond.handle_key_event(&ev, now_ms)
            };
            runtime.apply_conductor_output(out);
        }
        OscControlCommand::HexForce { hex_index, force } => {
            let sample = AnalogForceSample {
                source: AnalogInputSource::OscHardware,
                pressure: force,
                x: 0.0,
                y: 0.0,
                contact_area: 0.0,
                pedal: None,
                wheel_delta: 0.0,
                hex_index: Some(hex_index),
                pad_index: None,
                timestamp_ms: now_ms,
            };
            runtime.handle_analog_force(sample);
        }
        OscControlCommand::PadForce { pad_index, force } => {
            let sample = AnalogForceSample {
                source: AnalogInputSource::OscHardware,
                pressure: force,
                x: 0.0,
                y: 0.0,
                contact_area: 0.0,
                pedal: None,
                wheel_delta: 0.0,
                hex_index: None,
                pad_index: Some(pad_index),
                timestamp_ms: now_ms,
            };
            runtime.handle_analog_force(sample);
        }
        OscControlCommand::Wheel { delta, pressure } => {
            let sample = AnalogForceSample {
                source: AnalogInputSource::OscHardware,
                pressure,
                x: 0.0,
                y: 0.0,
                contact_area: 0.0,
                pedal: None,
                wheel_delta: delta,
                hex_index: None,
                pad_index: None,
                timestamp_ms: now_ms,
            };
            runtime.handle_analog_force(sample);
        }
        OscControlCommand::Ribbon { pos, force } => {
            let active = force > 0.06;
            let x = if active {
                ((pos - 0.5) * 2.0).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let sample = AnalogForceSample {
                source: AnalogInputSource::OscHardware,
                pressure: if active { force } else { 0.0 },
                x,
                y: 0.0,
                contact_area: 0.0,
                pedal: None,
                wheel_delta: 0.0,
                hex_index: None,
                pad_index: None,
                timestamp_ms: now_ms,
            };
            runtime.handle_analog_force(sample);
        }
    }
}

fn osc_as_i32(t: &OscType) -> Option<i32> {
    match t {
        OscType::Int(v) => Some(*v),
        OscType::Long(v) => Some(*v as i32),
        OscType::Float(v) if v.is_finite() => Some(v.round() as i32),
        OscType::Double(v) if v.is_finite() => Some(v.round() as i32),
        OscType::Bool(b) => Some(i32::from(*b)),
        _ => None,
    }
}

fn osc_as_f32(t: &OscType) -> Option<f32> {
    match t {
        OscType::Float(v) if v.is_finite() => Some(*v),
        OscType::Double(v) if v.is_finite() => Some(*v as f32),
        OscType::Int(v) => Some(*v as f32),
        OscType::Long(v) => Some(*v as f32),
        OscType::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

fn osc_as_velocity(t: &OscType) -> Option<u8> {
    match t {
        OscType::Float(v) if v.is_finite() => {
            if *v <= 1.0 && *v > 0.0 {
                Some((*v * 127.0).round().clamp(1.0, 127.0) as u8)
            } else {
                Some(v.round().clamp(0.0, 127.0) as u8)
            }
        }
        _ => Some(osc_as_i32(t)?.clamp(0, 127) as u8),
    }
}

fn osc_as_unit_f32(t: &OscType) -> Option<f32> {
    let raw = osc_as_f32(t)?;
    if raw > 1.0 && raw <= 127.0 {
        Some((raw / 127.0).clamp(0.0, 1.0))
    } else {
        Some(raw.clamp(0.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_osc_hardware_controller_routes() {
        let note = parse_osc_message(&OscMessage {
            addr: "/unstrung/note".to_string(),
            args: vec![OscType::Int(0), OscType::Int(64), OscType::Int(96)],
        })
        .unwrap();
        assert_eq!(
            note,
            OscControlCommand::Note {
                channel: 0,
                midi: 64,
                velocity: 96,
                is_note_on: true,
            }
        );

        let cc = parse_osc_message(&OscMessage {
            addr: "/unstrung/cc".to_string(),
            args: vec![OscType::Int(64), OscType::Float(0.75)],
        })
        .unwrap();
        assert_eq!(
            cc,
            OscControlCommand::ControlChange {
                channel: 0,
                cc: 64,
                value: 0.75,
            }
        );

        let pb = parse_osc_message(&OscMessage {
            addr: "/unstrung/pitch_bend".to_string(),
            args: vec![OscType::Float(-0.5)],
        })
        .unwrap();
        assert_eq!(
            pb,
            OscControlCommand::PitchBend {
                channel: 0,
                value: -0.5,
            }
        );

        let expr = parse_osc_message(&OscMessage {
            addr: "/unstrung/expression".to_string(),
            args: vec![OscType::Float(0.6), OscType::Float(1.5), OscType::Float(0.4)],
        })
        .unwrap();
        assert_eq!(
            expr,
            OscControlCommand::Expression {
                rms: 0.6,
                rel_pitch_semi: 1.5,
                vibrato: 0.4,
            }
        );

        let trig = parse_osc_message(&OscMessage {
            addr: "/unstrung/trigger".to_string(),
            args: vec![OscType::String("down".to_string()), OscType::String("KeyJ".to_string())],
        })
        .unwrap();
        assert_eq!(
            trig,
            OscControlCommand::TriggerKey {
                action: KeyAction::Down,
                code: "KeyJ".to_string(),
                dwell_ms: 0.0,
            }
        );

        let hex = parse_osc_message(&OscMessage {
            addr: "/unstrung/hex".to_string(),
            args: vec![OscType::Int(14), OscType::Float(0.82)],
        })
        .unwrap();
        assert_eq!(
            hex,
            OscControlCommand::HexForce {
                hex_index: 14,
                force: 0.82,
            }
        );
        assert!(parse_osc_message(&OscMessage {
            addr: "/unstrung/hex".to_string(),
            args: vec![OscType::Int(30), OscType::Float(0.5)],
        })
        .is_none());

        let pad = parse_osc_message(&OscMessage {
            addr: "/unstrung/pad".to_string(),
            args: vec![OscType::Int(13), OscType::Float(0.65)],
        })
        .unwrap();
        assert_eq!(
            pad,
            OscControlCommand::PadForce {
                pad_index: 13,
                force: 0.65,
            }
        );

        let wheel = parse_osc_message(&OscMessage {
            addr: "/unstrung/wheel".to_string(),
            args: vec![OscType::Float(0.18), OscType::Float(0.75)],
        })
        .unwrap();
        assert_eq!(
            wheel,
            OscControlCommand::Wheel {
                delta: 0.18,
                pressure: 0.75,
            }
        );

        let ribbon = parse_osc_message(&OscMessage {
            addr: "/unstrung/ribbon".to_string(),
            args: vec![OscType::Float(0.85), OscType::Float(0.6)],
        })
        .unwrap();
        assert_eq!(
            ribbon,
            OscControlCommand::Ribbon {
                pos: 0.85,
                force: 0.6,
            }
        );
    }
}
