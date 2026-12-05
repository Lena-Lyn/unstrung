pub mod exs24;
pub mod sampler_core;
pub mod sf2;
pub mod sfz;

use unstrung_protocol::{SoundBankEntry, SoundBankFormat, SoundBankStatus};

use crate::error::AudioError;

/// Unified real-time instrument backend interface implemented by SF2, SFZ, and EXS24 loaders.
///
/// Implementations MUST perform zero heap allocations and zero blocking locks inside
/// `note_on`, `note_off`, `control_change`, `pitch_bend`, `all_notes_off`, and `render`.
pub trait InstrumentBank: Send {
    fn note_on(&mut self, channel: u8, midi: u8, velocity: u8);
    fn note_off(&mut self, channel: u8, midi: u8, release_velocity: u8);
    fn control_change(&mut self, channel: u8, cc: u8, value: f32);
    fn pitch_bend(&mut self, channel: u8, value: f32);
    fn all_notes_off(&mut self);
    fn render(&mut self, left: &mut [f32], right: &mut [f32]);
    fn active_voices(&self) -> usize;
    fn zone_count(&self) -> usize;
    fn memory_bytes(&self) -> u64;
    fn mlocked(&self) -> bool;
}

/// Loads a single configured soundbank fail-fast (never silently falling back to synthetic tones).
pub fn load_soundbank(
    entry: &SoundBankEntry,
    sample_rate: u32,
    mlock_samples: bool,
) -> Result<Box<dyn InstrumentBank>, AudioError> {
    match entry.format {
        SoundBankFormat::Sf2 => {
            let bank = sf2::Sf2Bank::load(entry, sample_rate)?;
            Ok(Box::new(bank))
        }
        SoundBankFormat::Sfz => {
            let bank = sfz::SfzBank::load(entry, sample_rate, mlock_samples)?;
            Ok(Box::new(bank))
        }
        SoundBankFormat::Exs24 => {
            let bank = exs24::Exs24Bank::load(entry, sample_rate, mlock_samples)?;
            Ok(Box::new(bank))
        }
    }
}

/// Helper converting a loaded `InstrumentBank` into a protocol `SoundBankStatus`.
pub fn loaded_soundbank_status(entry: &SoundBankEntry, bank: &dyn InstrumentBank) -> SoundBankStatus {
    SoundBankStatus {
        channel: entry.channel,
        instrument: entry.instrument.clone(),
        name: entry.name.clone(),
        category: entry.category,
        format: entry.format,
        path: entry.path.clone(),
        loaded: true,
        zone_count: bank.zone_count(),
        memory_bytes: bank.memory_bytes(),
        mlocked: bank.mlocked(),
        error: None,
    }
}

/// Helper converting a failed soundbank load into a structured error `SoundBankStatus`.
pub fn failed_soundbank_status(entry: &SoundBankEntry, err: &AudioError) -> SoundBankStatus {
    SoundBankStatus {
        channel: entry.channel,
        instrument: entry.instrument.clone(),
        name: entry.name.clone(),
        category: entry.category,
        format: entry.format,
        path: entry.path.clone(),
        loaded: false,
        zone_count: 0,
        memory_bytes: 0,
        mlocked: false,
        error: Some(err.to_api_payload()),
    }
}
