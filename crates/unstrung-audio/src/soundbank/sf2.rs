use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use unstrung_protocol::SoundBankEntry;
use rustysynth::{SoundFont, Synthesizer, SynthesizerSettings};

use crate::error::AudioError;
use crate::soundbank::InstrumentBank;

/// SoundFont 2 (`.sf2`) backend powered by `rustysynth`.
pub struct Sf2Bank {
    synth: Synthesizer,
    target_channel: u8,
    program: u8,
    sample_rate: u32,
    zone_count: usize,
    memory_bytes: u64,
    // Fixed zero-allocation voice activity tracking (128 MIDI keys).
    key_held: [bool; 128],
    sustained: [bool; 128],
    release_frames_left: [u32; 128],
    sustain_down: bool,
    active_voice_estimate: usize,
}

impl Sf2Bank {
    /// Loads a `.sf2` file from `entry.path` with fail-fast validation.
    pub fn load(entry: &SoundBankEntry, sample_rate: u32) -> Result<Self, AudioError> {
        let path = Path::new(&entry.path);
        let file = File::open(path).map_err(|e| {
            let reason = format!("unable to open SF2 file: {e}");
            if e.kind() == std::io::ErrorKind::NotFound {
                AudioError::SoundBankMissing {
                    path: entry.path.clone(),
                    reason,
                    action_hint: None,
                }
            } else {
                AudioError::SoundBankMissing {
                    path: entry.path.clone(),
                    reason,
                    action_hint: Some("Check file read permissions for the configured SF2 file.".to_string()),
                }
            }
        })?;

        let mut reader = BufReader::new(file);
        let sf = SoundFont::new(&mut reader).map_err(|e| AudioError::SoundBankParseError {
            path: entry.path.clone(),
            format: "SF2".to_string(),
            reason: format!("{e}"),
            action_hint: Some("Ensure the file is a valid uncompressed SoundFont 2 (.sf2) archive.".to_string()),
        })?;

        let zone_count = sf
            .get_instruments()
            .iter()
            .map(|inst| inst.get_regions().len())
            .sum();
        let memory_bytes = std::mem::size_of_val(sf.get_wave_data()) as u64;

        let clamped_sr = sample_rate.clamp(16_000, 192_000);
        let mut settings = SynthesizerSettings::new(clamped_sr as i32);
        settings.block_size = 64;
        settings.maximum_polyphony = 128;
        settings.enable_reverb_and_chorus = true;

        let sf_arc = Arc::new(sf);
        let mut synth = Synthesizer::new(&sf_arc, &settings).map_err(|e| {
            AudioError::SoundBankParseError {
                path: entry.path.clone(),
                format: "SF2".to_string(),
                reason: format!("synthesizer initialization failed: {e}"),
                action_hint: None,
            }
        })?;

        let target_channel = entry.channel.min(15);
        let program = entry.program.min(127);

        // Configure preset on both channel 0 and the entry's channel so callers can address either.
        if target_channel == 9 {
            synth.process_midi_message(9, 0xB0, 0x00, 128);
            synth.process_midi_message(9, 0xC0, program as i32, 0);
        } else {
            synth.process_midi_message(0, 0xB0, 0x00, 0);
            synth.process_midi_message(0, 0xC0, program as i32, 0);
            synth.process_midi_message(target_channel as i32, 0xB0, 0x00, 0);
            synth.process_midi_message(target_channel as i32, 0xC0, program as i32, 0);
        }

        Ok(Self {
            synth,
            target_channel,
            program,
            sample_rate: clamped_sr,
            zone_count,
            memory_bytes,
            key_held: [false; 128],
            sustained: [false; 128],
            release_frames_left: [0; 128],
            sustain_down: false,
            active_voice_estimate: 0,
        })
    }

    #[inline(always)]
    fn resolve_channel(&self, channel: u8) -> i32 {
        if channel == 0 || channel == self.target_channel {
            self.target_channel as i32
        } else {
            channel.min(15) as i32
        }
    }

    fn recompute_active_count(&mut self) {
        let mut count = 0usize;
        for i in 0..128 {
            if self.key_held[i] || self.sustained[i] || self.release_frames_left[i] > 0 {
                count += 1;
            }
        }
        self.active_voice_estimate = count;
    }

    pub fn program(&self) -> u8 {
        self.program
    }
}

impl InstrumentBank for Sf2Bank {
    fn note_on(&mut self, channel: u8, midi: u8, velocity: u8) {
        let key = midi.min(127);
        let vel = velocity.min(127);
        if vel == 0 {
            self.note_off(channel, key, 64);
            return;
        }
        let ch = self.resolve_channel(channel);
        self.synth.note_on(ch, key as i32, vel as i32);

        let idx = key as usize;
        self.key_held[idx] = true;
        self.sustained[idx] = false;
        self.release_frames_left[idx] = 0;
        self.recompute_active_count();
    }

    fn note_off(&mut self, channel: u8, midi: u8, _release_velocity: u8) {
        let key = midi.min(127);
        let ch = self.resolve_channel(channel);
        self.synth.note_off(ch, key as i32);

        let idx = key as usize;
        self.key_held[idx] = false;
        if self.sustain_down {
            self.sustained[idx] = true;
        } else {
            self.release_frames_left[idx] = (self.sample_rate / 4).max(1024);
        }
        self.recompute_active_count();
    }

    fn control_change(&mut self, channel: u8, cc: u8, value: f32) {
        let ch = self.resolve_channel(channel);
        let midi_val = (value.clamp(0.0, 1.0) * 127.0).round() as i32;
        self.synth.process_midi_message(ch, 0xB0, (cc & 0x7F) as i32, midi_val);

        if cc == 64 {
            let down = midi_val >= 64;
            if self.sustain_down && !down {
                let tail = (self.sample_rate / 4).max(1024);
                for idx in 0..128 {
                    if self.sustained[idx] {
                        self.sustained[idx] = false;
                        self.release_frames_left[idx] = tail;
                    }
                }
            }
            self.sustain_down = down;
            self.recompute_active_count();
        }
    }

    fn pitch_bend(&mut self, channel: u8, value: f32) {
        let ch = self.resolve_channel(channel);
        let norm = value.clamp(-1.0, 1.0);
        let raw = ((norm * 0.5 + 0.5) * 16383.0).round() as i32;
        let lsb = raw & 0x7F;
        let msb = (raw >> 7) & 0x7F;
        self.synth.process_midi_message(ch, 0xE0, lsb, msb);
    }

    fn all_notes_off(&mut self) {
        self.sustain_down = false;
        self.synth.reset_all_controllers();
        self.synth.note_off_all(false);
        let tail = (self.sample_rate / 8).max(512);
        for idx in 0..128 {
            if self.key_held[idx] || self.sustained[idx] {
                self.release_frames_left[idx] = tail;
            }
            self.key_held[idx] = false;
            self.sustained[idx] = false;
        }
        self.recompute_active_count();
    }

    fn render(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        if n == 0 {
            return;
        }
        self.synth.render(&mut left[..n], &mut right[..n]);
        for s in &mut left[..n] {
            if !s.is_finite() {
                *s = 0.0;
            }
        }
        for s in &mut right[..n] {
            if !s.is_finite() {
                *s = 0.0;
            }
        }
        if left.len() > n {
            left[n..].fill(0.0);
        }
        if right.len() > n {
            right[n..].fill(0.0);
        }

        let step = n as u32;
        for rem in &mut self.release_frames_left {
            *rem = rem.saturating_sub(step);
        }
        self.recompute_active_count();
    }

    fn active_voices(&self) -> usize {
        self.active_voice_estimate
    }

    fn zone_count(&self) -> usize {
        self.zone_count
    }

    fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    fn mlocked(&self) -> bool {
        false
    }
}
