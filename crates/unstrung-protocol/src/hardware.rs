use serde::{Deserialize, Serialize};

pub const MRHW_MAGIC: [u8; 4] = *b"MRHW";
pub const MRHW_VERSION: u8 = 1;
pub const MRHW_PACKET_LEN: usize = 122;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum AnalogInputSource {
    ForceTouchTrackpad,
    GamepadAnalog,
    MidiMpe,
    HallEffectHid,
    PicoFsrBinary,
    OscHardware,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct AnalogForceSample {
    pub source: AnalogInputSource,
    /// Continuous expression / finger pressure in `0.0..=1.0`.
    pub pressure: f32,
    /// Horizontal micro-slide / vibrato / pitch-bend axis in `-1.0..=1.0`.
    #[serde(default)]
    pub x: f32,
    /// Vertical timbre / brightness axis in `-1.0..=1.0`.
    #[serde(default)]
    pub y: f32,
    /// Contact patch area (Force Touch / FSR pad spread) in `0.0..=1.0`.
    #[serde(default)]
    pub contact_area: f32,
    /// Optional continuous damper pedal depth in `0.0..=1.0`.
    #[serde(default)]
    pub pedal: Option<f32>,
    /// Continuous rotary / phase-wheel delta.
    #[serde(default)]
    pub wheel_delta: f32,
    /// Optional direct hex pad index (`0..30`) if pressure targets a specific Tonnetz hex.
    #[serde(default)]
    pub hex_index: Option<u8>,
    /// Optional direct melodic pad index (`0..20`) if pressure targets a specific right pad.
    #[serde(default)]
    pub pad_index: Option<u8>,
    /// Monotonic client timestamp in milliseconds.
    #[serde(default)]
    pub timestamp_ms: f64,
}

/// Decoded 250Hz UNSTRUNG Alien Hardware Binary Frame (`MRHW` v1, 122 bytes LE + CRC-16).
#[derive(Debug, Clone, PartialEq)]
pub struct AnalogHardwareFrame {
    pub flags: u8,
    pub seq: u32,
    pub timestamp_us: u32,
    pub hex_forces: [f32; 30],
    pub pad_forces: [f32; 20],
    pub wheel_delta: f32,
    pub ribbon_pos: f32,
    pub ribbon_force: f32,
}

impl Default for AnalogHardwareFrame {
    fn default() -> Self {
        Self {
            flags: 0x03,
            seq: 0,
            timestamp_us: 0,
            hex_forces: [0.0; 30],
            pad_forces: [0.0; 20],
            wheel_delta: 0.0,
            ribbon_pos: 0.5,
            ribbon_force: 0.0,
        }
    }
}

/// CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF).
pub fn crc16_ccitt(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &b in data {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            if (crc & 0x8000) != 0 {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

impl AnalogHardwareFrame {
    pub fn encode_mrhw_v1(&self) -> [u8; MRHW_PACKET_LEN] {
        let mut out = [0u8; MRHW_PACKET_LEN];
        out[0..4].copy_from_slice(&MRHW_MAGIC);
        out[4] = MRHW_VERSION;
        out[5] = self.flags;
        out[6..10].copy_from_slice(&self.seq.to_le_bytes());
        out[10..14].copy_from_slice(&self.timestamp_us.to_le_bytes());

        let mut offset = 14;
        for &f in &self.hex_forces {
            let v = (f.clamp(0.0, 1.0) * 65535.0).round() as u16;
            out[offset..offset + 2].copy_from_slice(&v.to_le_bytes());
            offset += 2;
        }
        for &f in &self.pad_forces {
            let v = (f.clamp(0.0, 1.0) * 65535.0).round() as u16;
            out[offset..offset + 2].copy_from_slice(&v.to_le_bytes());
            offset += 2;
        }

        let wheel_i16 = (self.wheel_delta.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out[offset..offset + 2].copy_from_slice(&wheel_i16.to_le_bytes());
        offset += 2;

        let rpos = (self.ribbon_pos.clamp(0.0, 1.0) * 65535.0).round() as u16;
        out[offset..offset + 2].copy_from_slice(&rpos.to_le_bytes());
        offset += 2;

        let rforce = (self.ribbon_force.clamp(0.0, 1.0) * 65535.0).round() as u16;
        out[offset..offset + 2].copy_from_slice(&rforce.to_le_bytes());
        offset += 2;

        debug_assert_eq!(offset, 120);
        let crc = crc16_ccitt(&out[0..120]);
        out[120..122].copy_from_slice(&crc.to_le_bytes());
        out
    }

    pub fn decode_mrhw_v1(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < MRHW_PACKET_LEN {
            return Err("packet shorter than 122 bytes");
        }
        if bytes[0..4] != MRHW_MAGIC {
            return Err("invalid MRHW magic");
        }
        if bytes[4] != MRHW_VERSION {
            return Err("unsupported MRHW protocol version");
        }
        let expected_crc = u16::from_le_bytes([bytes[120], bytes[121]]);
        let actual_crc = crc16_ccitt(&bytes[0..120]);
        if expected_crc != actual_crc {
            return Err("MRHW CRC-16 checksum mismatch");
        }

        let flags = bytes[5];
        let seq = u32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]);
        let timestamp_us = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]);

        let mut hex_forces = [0.0f32; 30];
        let mut offset = 14;
        for slot in &mut hex_forces {
            let raw = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
            *slot = raw as f32 / 65535.0;
            offset += 2;
        }
        let mut pad_forces = [0.0f32; 20];
        for slot in &mut pad_forces {
            let raw = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
            *slot = raw as f32 / 65535.0;
            offset += 2;
        }

        let wheel_i16 = i16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
        let wheel_delta = (wheel_i16 as f32 / 32767.0).clamp(-1.0, 1.0);
        offset += 2;

        let ribbon_pos = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]) as f32 / 65535.0;
        offset += 2;

        let ribbon_force = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]) as f32 / 65535.0;

        Ok(Self {
            flags,
            seq,
            timestamp_us,
            hex_forces,
            pad_forces,
            wheel_delta,
            ribbon_pos,
            ribbon_force,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HardwareInputDeviceInfo {
    pub id: String,
    pub name: String,
    pub source: AnalogInputSource,
    pub connected: bool,
    pub detail: String,
    pub channels: u16,
    pub sample_rate_hz: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HardwareInputStatus {
    pub devices: Vec<HardwareInputDeviceInfo>,
    pub osc_udp_addr: Option<String>,
    pub binary_packet_count: u64,
    pub osc_packet_count: u64,
    pub active_pressure: f32,
    pub active_bend: f32,
    pub active_pedal: f32,
    pub active_source: Option<AnalogInputSource>,
    pub force_touch_ready: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrhw_v1_binary_frame_roundtrips_with_exact_122_bytes_and_crc() {
        let mut frame = AnalogHardwareFrame {
            flags: 0x03,
            seq: 4242,
            timestamp_us: 1_234_567,
            wheel_delta: -0.35,
            ribbon_pos: 0.72,
            ribbon_force: 0.88,
            ..Default::default()
        };
        frame.hex_forces[14] = 0.91;
        frame.pad_forces[7] = 0.64;

        let encoded = frame.encode_mrhw_v1();
        assert_eq!(encoded.len(), MRHW_PACKET_LEN);
        assert_eq!(&encoded[0..4], b"MRHW");

        let decoded = AnalogHardwareFrame::decode_mrhw_v1(&encoded).expect("valid decode");
        assert_eq!(decoded.seq, 4242);
        assert_eq!(decoded.timestamp_us, 1_234_567);
        assert!((decoded.hex_forces[14] - 0.91).abs() < 1e-4);
        assert!((decoded.pad_forces[7] - 0.64).abs() < 1e-4);
        assert!((decoded.wheel_delta - (-0.35)).abs() < 1e-4);
        assert!((decoded.ribbon_pos - 0.72).abs() < 1e-4);
        assert!((decoded.ribbon_force - 0.88).abs() < 1e-4);

        let mut corrupted = encoded;
        corrupted[30] ^= 0xFF;
        assert!(AnalogHardwareFrame::decode_mrhw_v1(&corrupted).is_err());
    }
}
