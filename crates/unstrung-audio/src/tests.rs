use std::collections::BTreeMap;
use std::f32::consts::PI;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use hound::{SampleFormat as HoundSampleFormat, WavReader, WavSpec, WavWriter};
use unstrung_protocol::{
    AudioConfig, InstrumentBlend, InstrumentCategory, KeyKind, RawKeyEvent, SoundBankEntry,
    SoundBankFormat,
};

use crate::{
    AudioAtomicTelemetry, AudioControlCommand, AudioEngine, AudioError, AudioRenderGraph,
    BreathTracker, GlobalHidMonitor, HummingRecorder, InstrumentBank, global_hid::map_macos_virtual_keycode,
    is_bluetooth_suspect_name, list_audio_devices, load_soundbank, soft_limit_sample,
};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "unstrung-audio-{prefix}-{}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_sine_wav(path: &Path, sample_rate: u32, freq_hz: f32, duration_sec: f32, amp: f32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create wav parent dir");
    }
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: HoundSampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec).expect("create test wav");
    let total = (sample_rate as f32 * duration_sec).round() as usize;
    for n in 0..total {
        let t = n as f32 / sample_rate as f32;
        let sample = (2.0 * PI * freq_hz * t).sin() * amp;
        writer
            .write_sample((sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .expect("write wav sample");
    }
    writer.finalize().expect("finalize test wav");
}

fn write_stereo_lpcm_caf(path: &Path, sample_rate: f64, frames: &[i16]) {
    // Stereo interleaved 16-bit little-endian LPCM CAF ('caff' + 'desc' + 'data').
    let mut bytes = Vec::with_capacity(64 + frames.len() * 2);
    // File header: 'caff', version=1 (u16 BE), flags=0 (u16 BE)
    bytes.extend_from_slice(b"caff");
    bytes.extend_from_slice(&1u16.to_be_bytes());
    bytes.extend_from_slice(&0u16.to_be_bytes());

    // 'desc' chunk (32 bytes)
    bytes.extend_from_slice(b"desc");
    bytes.extend_from_slice(&32i64.to_be_bytes());
    bytes.extend_from_slice(&sample_rate.to_be_bytes());
    bytes.extend_from_slice(b"lpcm");
    bytes.extend_from_slice(&0x2u32.to_be_bytes()); // little-endian integer flag
    bytes.extend_from_slice(&4u32.to_be_bytes()); // bytes per packet (2 ch * 2 bytes)
    bytes.extend_from_slice(&1u32.to_be_bytes()); // frames per packet
    bytes.extend_from_slice(&2u32.to_be_bytes()); // channels per frame
    bytes.extend_from_slice(&16u32.to_be_bytes()); // bits per channel

    // 'data' chunk: 4-byte edit_count + PCM payload
    let data_chunk_size = (4 + frames.len() * 2) as i64;
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_chunk_size.to_be_bytes());
    bytes.extend_from_slice(&0u32.to_be_bytes()); // edit_count
    for &s in frames {
        bytes.extend_from_slice(&s.to_le_bytes());
    }

    fs::write(path, bytes).expect("write test caf");
}

fn build_exs_chunk(chunk_type: u32, size: usize, name: &str, size_flag_jbos: bool) -> Vec<u8> {
    let total = 84 + size;
    let mut chunk = vec![0u8; total];
    let sig = (chunk_type << 24) | 0x0000_0101;
    let encoded_size = if size_flag_jbos {
        (size as u32) | 0x8000
    } else {
        size as u32
    };
    chunk[0..4].copy_from_slice(&sig.to_le_bytes());
    chunk[4..8].copy_from_slice(&encoded_size.to_le_bytes());
    chunk[16..20].copy_from_slice(if size_flag_jbos { b"JBOS" } else { b"TBOS" });
    let name_bytes = name.as_bytes();
    let copy_len = name_bytes.len().min(63);
    chunk[20..20 + copy_len].copy_from_slice(&name_bytes[..copy_len]);
    chunk
}

#[test]
fn missing_soundbank_fails_fast_with_structured_error_and_zero_fallback() {
    let dir = TempDirGuard::new("missing");
    let nonexistent = dir.path().join("does_not_exist.sfz");
    let entry = SoundBankEntry {
        channel: 0,
        instrument: "piano".to_string(),
        name: "Missing Piano".to_string(),
        category: InstrumentCategory::Keyboard,
        format: SoundBankFormat::Sfz,
        path: nonexistent.display().to_string(),
        sample_path: None,
        program: 0,
    };

    let err = match load_soundbank(&entry, 48_000, false) {
        Ok(_) => panic!("missing soundbank must fail-fast instead of returning a bank"),
        Err(err) => err,
    };
    assert!(matches!(err, AudioError::SoundBankMissing { .. }));
    assert_eq!(err.code(), "SOUNDBANK_MISSING");

    let payload = err.to_api_payload();
    assert_eq!(payload.code, "SOUNDBANK_MISSING");
    assert!(payload.detail.is_some());
    assert!(payload.action_hint.is_some());

    // Also verify AudioEngine records failure explicitly and leaves channel silent.
    let cfg = AudioConfig {
        output_device: "nonexistent-ci-null-device".to_string(),
        reverb_mix: 0.0,
        ..Default::default()
    };
    let engine = AudioEngine::new(&cfg, &[entry]);
    let status = engine.status();
    assert_eq!(status.soundbanks.len(), 1);
    assert!(!status.soundbanks[0].loaded);
    let sb_err = status.soundbanks[0]
        .error
        .as_ref()
        .expect("missing bank must surface ApiErrorPayload");
    assert_eq!(sb_err.code, "SOUNDBANK_MISSING");

    // Verify graph renders strict silence when channel 0 has no loaded bank (no oscillator fallback!).
    let mut graph = AudioRenderGraph::new(48_000, Arc::new(AudioAtomicTelemetry::default()));
    graph.handle_command(AudioControlCommand::NoteOn {
        channel: 0,
        midi: 60,
        velocity: 100,
    });
    let pcm = graph.render_offline(1024);
    assert!(pcm.iter().all(|&s| s == 0.0), "unloaded channel must stay strictly silent");
}

#[test]
fn malformed_soundbanks_return_parse_error() {
    let dir = TempDirGuard::new("malformed");

    // Malformed SF2
    let bad_sf2 = dir.path().join("corrupt.sf2");
    fs::write(&bad_sf2, b"NOT_A_RIFF_SF2_FILE").expect("write bad sf2");
    let sf2_entry = SoundBankEntry {
        channel: 0,
        instrument: "piano".to_string(),
        name: "Corrupt SF2".to_string(),
        category: InstrumentCategory::Keyboard,
        format: SoundBankFormat::Sf2,
        path: bad_sf2.display().to_string(),
        sample_path: None,
        program: 0,
    };
    let err = match load_soundbank(&sf2_entry, 48_000, false) {
        Ok(_) => panic!("malformed SF2 must return error"),
        Err(err) => err,
    };
    assert_eq!(err.code(), "SOUNDBANK_PARSE_ERROR");

    // Malformed EXS24
    let bad_exs = dir.path().join("corrupt.exs");
    fs::write(&bad_exs, vec![0x11u8; 128]).expect("write bad exs");
    let exs_entry = SoundBankEntry {
        channel: 0,
        instrument: "piano".to_string(),
        name: "Corrupt EXS".to_string(),
        category: InstrumentCategory::Keyboard,
        format: SoundBankFormat::Exs24,
        path: bad_exs.display().to_string(),
        sample_path: None,
        program: 0,
    };
    let err = match load_soundbank(&exs_entry, 48_000, false) {
        Ok(_) => panic!("malformed EXS24 must return error"),
        Err(err) => err,
    };
    assert_eq!(err.code(), "SOUNDBANK_PARSE_ERROR");
}

#[test]
fn sfz_loads_wav_and_renders_non_zero_non_clipping_pcm_via_render_offline() {
    let dir = TempDirGuard::new("sfz-render");
    let sample_wav = dir.path().join("samples/Grand Piano A4.wav");
    write_sine_wav(&sample_wav, 48_000, 440.0, 0.5, 0.8);

    let sfz_path = dir.path().join("test_piano.sfz");
    let sfz_text = r#"
// Synthetic test piano SFZ
<control>
default_path=samples/

<global>
ampeg_attack=0.002
ampeg_release=0.20

<group>
lovel=1
hivel=127

<region>
sample=Grand Piano A4.wav
lokey=c3
hikey=c6
pitch_keycenter=a4
volume=0
"#;
    fs::write(&sfz_path, sfz_text).expect("write test sfz");

    let entry = SoundBankEntry {
        channel: 0,
        instrument: "piano".to_string(),
        name: "Test SFZ Piano".to_string(),
        category: InstrumentCategory::Keyboard,
        format: SoundBankFormat::Sfz,
        path: sfz_path.display().to_string(),
        sample_path: None,
        program: 0,
    };

    let bank = load_soundbank(&entry, 48_000, false).expect("SFZ bank should load cleanly");
    assert_eq!(bank.zone_count(), 1);
    assert!(bank.memory_bytes() > 0);

    let telemetry = Arc::new(AudioAtomicTelemetry::default());
    let mut graph = AudioRenderGraph::new(48_000, Arc::clone(&telemetry));
    graph.set_bank(0, Some(bank));
    graph.handle_command(AudioControlCommand::SetBlend(InstrumentBlend::default()));
    graph.handle_command(AudioControlCommand::NoteOn {
        channel: 0,
        midi: 69,
        velocity: 110,
    });

    let pcm = graph.render_offline(4800);
    assert_eq!(pcm.len(), 4800 * 2);

    let peak = pcm.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
    let rms = (pcm.iter().map(|&s| s * s).sum::<f32>() / pcm.len() as f32).sqrt();
    assert!(peak > 0.01, "expected audible PCM output, got peak={peak}");
    assert!(rms > 0.005, "expected non-trivial RMS, got rms={rms}");
    assert!(
        pcm.iter().all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s)),
        "all rendered samples must lie strictly inside [-1.0, 1.0]"
    );
    assert!(telemetry.active_voices() >= 1);
}

#[test]
fn sfz_round_robin_and_blend_channel_routing() {
    let dir = TempDirGuard::new("sfz-rr");
    write_sine_wav(&dir.path().join("rr1.wav"), 48_000, 330.0, 0.25, 0.7);
    write_sine_wav(&dir.path().join("rr2.wav"), 48_000, 660.0, 0.25, 0.7);

    let sfz_path = dir.path().join("rr_strings.sfz");
    fs::write(
        &sfz_path,
        "
<group> seq_length=2 lokey=48 hikey=84 pitch_keycenter=60
<region> sample=rr1.wav seq_position=1
<region> sample=rr2.wav seq_position=2
",
    )
    .expect("write rr sfz");

    let entry = SoundBankEntry {
        channel: 1,
        instrument: "strings".to_string(),
        name: "Test Strings".to_string(),
        category: InstrumentCategory::BowedString,
        format: SoundBankFormat::Sfz,
        path: sfz_path.display().to_string(),
        sample_path: None,
        program: 48,
    };

    let bank = load_soundbank(&entry, 48_000, false).expect("load RR SFZ");
    assert_eq!(bank.zone_count(), 2);

    let mut graph = AudioRenderGraph::new(48_000, Arc::new(AudioAtomicTelemetry::default()));
    graph.set_bank(1, Some(bank));
    // Default blend has strings = 0.0 -> silent; set strings = 0.8 -> audible!
    graph.handle_command(AudioControlCommand::SetBlend(InstrumentBlend {
        piano: 0.0,
        strings: 0.8,
        erhu: 0.0,
        guzheng: 0.0,
        clarinet: 0.0,
        channel_gains: BTreeMap::new(),
    }));
    graph.handle_command(AudioControlCommand::NoteOn {
        channel: 1,
        midi: 60,
        velocity: 100,
    });
    let pcm = graph.render_offline(2400);
    let peak = pcm.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
    assert!(peak > 0.01);
}

#[test]
fn exs24_caf_parses_concert_grand_pedal_resonance_and_no_damper_treble() {
    let dir = TempDirGuard::new("exs24-caf");
    let caf_path = dir.path().join("piano_test.caf");
    let exs_path = dir.path().join("piano_test.exs");

    // Generate 2 seconds of stereo 44.1 kHz LPCM: first half 220Hz (dry), second half 440Hz (pedal).
    let sr = 44_100usize;
    let mut pcm = Vec::with_capacity(sr * 2 * 2);
    for i in 0..sr {
        let s = ((2.0 * PI * 220.0 * i as f32 / sr as f32).sin() * 18000.0) as i16;
        pcm.push(s);
        pcm.push(s);
    }
    for i in 0..sr {
        let s = ((2.0 * PI * 440.0 * i as f32 / sr as f32).sin() * 18000.0) as i16;
        pcm.push(s);
        pcm.push(s);
    }
    write_stereo_lpcm_caf(&caf_path, 44_100.0, &pcm);

    // Build binary EXS24: Header (type 0), 2 Groups (dry + CC64 pedal resonance), 2 Zones, 1 Sample.
    let mut exs_bytes = Vec::new();
    exs_bytes.extend_from_slice(&build_exs_chunk(0, 40, "Test Piano EXS", false));

    // Group 0: Dry
    let mut grp0 = build_exs_chunk(2, 100, "Dry mf", false);
    grp0[89] = 0;
    grp0[90] = 127;
    grp0[172] = 0;
    grp0[173] = 127;
    exs_bytes.extend_from_slice(&grp0);

    // Group 1: Sympathetic Pedal Resonance (select_by = 3, CC64 >= 64)
    let mut grp1 = build_exs_chunk(2, 100, "Pedal Resonance", false);
    grp1[89] = 0;
    grp1[90] = 127;
    grp1[168] = 3;
    grp1[169] = 64;
    grp1[170] = 64;
    grp1[171] = 127;
    grp1[172] = 0;
    grp1[173] = 127;
    exs_bytes.extend_from_slice(&grp1);

    // Zone 0: Dry zone covering keys 0..91 (root 60) -> frames 0..44100
    let mut z0 = build_exs_chunk(1, 124, "Dry Mid Zone", false);
    z0[85] = 60; // root
    z0[90] = 0;
    z0[91] = 91;
    z0[93] = 0;
    z0[94] = 127;
    z0[96..100].copy_from_slice(&0i32.to_le_bytes());
    z0[100..104].copy_from_slice(&(sr as i32).to_le_bytes());
    z0[172..176].copy_from_slice(&0i32.to_le_bytes()); // group 0
    z0[176..180].copy_from_slice(&0i32.to_le_bytes()); // sample 0
    exs_bytes.extend_from_slice(&z0);

    // Zone 1: Dry treble no-damper zone covering keys 92..127 (root 96) -> frames 0..44100
    let mut z1_treble = build_exs_chunk(1, 124, "Dry Treble Zone", false);
    z1_treble[85] = 96; // root
    z1_treble[90] = 92;
    z1_treble[91] = 127;
    z1_treble[93] = 0;
    z1_treble[94] = 127;
    z1_treble[96..100].copy_from_slice(&0i32.to_le_bytes());
    z1_treble[100..104].copy_from_slice(&(sr as i32).to_le_bytes());
    z1_treble[172..176].copy_from_slice(&0i32.to_le_bytes()); // group 0
    z1_treble[176..180].copy_from_slice(&0i32.to_le_bytes());
    exs_bytes.extend_from_slice(&z1_treble);

    // Zone 2: Pedal resonance zone covering keys 0..127 -> frames 44100..88200
    let mut z2 = build_exs_chunk(1, 124, "Pedal Zone", false);
    z2[85] = 60;
    z2[90] = 0;
    z2[91] = 127;
    z2[93] = 0;
    z2[94] = 127;
    z2[96..100].copy_from_slice(&(sr as i32).to_le_bytes());
    z2[100..104].copy_from_slice(&((sr * 2) as i32).to_le_bytes());
    z2[172..176].copy_from_slice(&1i32.to_le_bytes()); // group 1
    z2[176..180].copy_from_slice(&0i32.to_le_bytes());
    exs_bytes.extend_from_slice(&z2);

    // Sample chunk
    let mut smpl = build_exs_chunk(3, 592, "piano_test.caf", false);
    let fname = b"piano_test.caf";
    smpl[420..420 + fname.len()].copy_from_slice(fname);
    exs_bytes.extend_from_slice(&smpl);

    fs::write(&exs_path, &exs_bytes).expect("write test exs");

    let entry = SoundBankEntry {
        channel: 0,
        instrument: "piano".to_string(),
        name: "Test Concert Grand EXS24".to_string(),
        category: InstrumentCategory::Keyboard,
        format: SoundBankFormat::Exs24,
        path: exs_path.display().to_string(),
        sample_path: Some(caf_path.display().to_string()),
        program: 0,
    };

    let mut bank = load_soundbank(&entry, 48_000, false).expect("load EXS24+CAF bank");
    assert_eq!(bank.zone_count(), 3);

    // 1. Trigger pedal resonance with CC64 = 1.0 -> audible stereo render.
    bank.control_change(0, 64, 1.0);
    bank.note_on(0, 60, 100);
    let mut l = vec![0.0; 1024];
    let mut r = vec![0.0; 1024];
    bank.render(&mut l, &mut r);
    assert!(l.iter().any(|&s| s.abs() > 0.01));

    // 2. Verify mid-register key 60 damps out within ~0.35s when CC64 = 0.0 and released.
    bank.all_notes_off();
    bank.render(&mut l, &mut r);
    bank.control_change(0, 64, 0.0);
    bank.note_on(0, 60, 100);
    bank.note_off(0, 60, 100);
    for _ in 0..20 {
        bank.render(&mut l, &mut r);
    }
    assert_eq!(
        bank.active_voices(),
        0,
        "mid-register damped note should finish decaying after note_off with pedal up"
    );

    // 3. Verify treble key >= 92 (no-damper register) sustains even after note_off with sustain = 0.0!
    bank.note_on(0, 96, 100);
    bank.note_off(0, 96, 64);
    for _ in 0..20 {
        bank.render(&mut l, &mut r);
    }
    assert!(
        bank.active_voices() >= 1,
        "treble key >= 92 (no-damper register) should continue ringing after note_off"
    );
}

#[test]
fn exs24_jbos_format_with_standalone_wav_resolves_cleanly() {
    let dir = TempDirGuard::new("exs24-jbos");
    let wav_path = dir.path().join("TestString.wav");
    write_sine_wav(&wav_path, 48_000, 293.66, 0.4, 0.7);

    let exs_path = dir.path().join("jbos_strings.exs");
    let mut exs_bytes = Vec::new();
    exs_bytes.extend_from_slice(&build_exs_chunk(0, 40, "JBOS Strings", true));
    let mut grp = build_exs_chunk(2, 100, "Strings Sus", true);
    grp[89] = 0;
    grp[90] = 127;
    grp[172] = 0;
    grp[173] = 127;
    exs_bytes.extend_from_slice(&grp);

    let mut zone = build_exs_chunk(1, 108, "Zone #1", true);
    zone[85] = 62;
    zone[90] = 0;
    zone[91] = 127;
    zone[93] = 0;
    zone[94] = 127;
    zone[96..100].copy_from_slice(&0i32.to_le_bytes());
    zone[100..104].copy_from_slice(&19_200i32.to_le_bytes());
    zone[172..176].copy_from_slice(&0i32.to_le_bytes());
    zone[176..180].copy_from_slice(&0i32.to_le_bytes());
    exs_bytes.extend_from_slice(&zone);

    let mut smpl = build_exs_chunk(3, 592, "TestString.wav", true);
    let fname = b"TestString.wav";
    smpl[420..420 + fname.len()].copy_from_slice(fname);
    exs_bytes.extend_from_slice(&smpl);

    fs::write(&exs_path, &exs_bytes).expect("write jbos exs");

    let entry = SoundBankEntry {
        channel: 1,
        instrument: "strings".to_string(),
        name: "Test JBOS Strings".to_string(),
        category: InstrumentCategory::BowedString,
        format: SoundBankFormat::Exs24,
        path: exs_path.display().to_string(),
        sample_path: None,
        program: 48,
    };

    let mut bank = load_soundbank(&entry, 48_000, false).expect("load JBOS EXS24 + WAV");
    assert_eq!(bank.zone_count(), 1);
    bank.note_on(1, 62, 100);
    let mut l = vec![0.0; 1024];
    let mut r = vec![0.0; 1024];
    bank.render(&mut l, &mut r);
    assert!(l.iter().any(|&s| s.abs() > 0.01));
}

#[test]
fn breath_tracker_accurately_tracks_440hz_sine_and_silence_gate() {
    let sr = 48_000u32;
    let mut tracker = BreathTracker::new(sr);

    // Silence must stay strictly inactive.
    let silence = vec![0.0_f32; 4800];
    let silent_state = tracker.process_samples(&silence);
    assert!(!silent_state.active);
    assert_eq!(silent_state.rms, 0.0);
    assert_eq!(silent_state.pitch_hz, 0.0);

    // Feed 0.4s of synthetic 440 Hz sine wave.
    let total = (sr as f32 * 0.4) as usize;
    let sine_440: Vec<f32> = (0..total)
        .map(|i| 0.25 * (2.0 * PI * 440.0 * (i as f32 / sr as f32)).sin())
        .collect();
    let active_state = tracker.process_samples(&sine_440);
    assert!(active_state.active, "breath tracker should activate on 440 Hz tone");
    assert!(active_state.rms > 0.1, "expected positive RMS, got {}", active_state.rms);
    assert!(
        (active_state.pitch_hz - 440.0).abs() < 2.0,
        "expected ~440.0 Hz pitch, got {} Hz",
        active_state.pitch_hz
    );
}

#[test]
fn humming_recorder_captures_audio_and_exports_valid_wav() {
    let sr = 16_000u32;
    let mut rec = HummingRecorder::new(sr);

    let started = rec.start();
    assert!(started.recording);
    assert!(started.capture_id.is_some());

    // Push 1.0 second of 329.63 Hz (E4) humming sine wave.
    let samples: Vec<f32> = (0..sr as usize)
        .map(|i| 0.3 * (2.0 * PI * 329.63 * (i as f32 / sr as f32)).sin())
        .collect();
    let mid_status = rec.push_samples(&samples);
    assert!(mid_status.recording);
    assert!((mid_status.duration_sec - 1.0).abs() < 0.01);
    assert!(mid_status.rms > 0.05);
    assert!(
        (mid_status.pitch_hz - 329.63).abs() < 3.0,
        "expected ~329.63 Hz, got {}",
        mid_status.pitch_hz
    );

    let (final_status, wav_bytes) = rec
        .stop_and_export_wav()
        .expect("WAV export should succeed");
    assert!(!final_status.recording);
    assert!(wav_bytes.len() > 44);
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");

    let reader = WavReader::new(Cursor::new(&wav_bytes)).expect("valid WAV bytes");
    assert_eq!(reader.spec().sample_rate, sr);
    assert_eq!(reader.spec().channels, 1);
    assert_eq!(reader.len(), sr);
}

#[test]
fn devices_and_soft_limiter_and_manifest_invariants() {
    assert!(is_bluetooth_suspect_name("User's AirPods Pro"));
    assert!(is_bluetooth_suspect_name("Sony WH-1000XM5 (Bluetooth)"));
    assert!(!is_bluetooth_suspect_name("Mac Studio Speakers"));
    assert!(!is_bluetooth_suspect_name("Focusrite Scarlett 2i2 USB"));

    let _devs = list_audio_devices();

    assert_eq!(soft_limit_sample(f32::NAN), 0.0);
    assert_eq!(soft_limit_sample(f32::INFINITY), 0.0);
    assert!(soft_limit_sample(10.0) <= 1.0);
    assert!(soft_limit_sample(-10.0) >= -1.0);

    let manifest_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("assets/soundbanks/manifest.json");
    let raw = fs::read_to_string(&manifest_path).expect("read soundbank manifest.json");
    let parsed: serde_json::Value =
        serde_json::from_str(&raw).expect("manifest.json must be valid JSON");
    let list = parsed["soundbanks"].as_array().expect("soundbanks array");
    assert!(list.len() >= 4);
}

#[test]
fn breath_tracker_detects_vibrato_and_pitch_bend() {
    let sr = 48_000u32;
    let mut tracker = BreathTracker::new(sr);
    let total = (sr as f32 * 0.8) as usize;
    let mut phase = 0.0_f64;
    let mut buf = Vec::with_capacity(total);
    for i in 0..total {
        let t = i as f64 / sr as f64;
        // 440 Hz with 5.8 Hz ±0.5 semitone vibrato modulation
        let semi_mod = 0.5 * (2.0 * std::f64::consts::PI * 5.8 * t).sin();
        let freq = 440.0 * 2.0_f64.powf(semi_mod / 12.0);
        phase += 2.0 * std::f64::consts::PI * freq / sr as f64;
        buf.push(0.3 * phase.sin() as f32);
    }
    let st = tracker.process_samples(&buf);
    assert!(st.active);
    assert!(st.vibrato > 0.01, "expected non-zero vibrato depth, got {}", st.vibrato);
}

fn riff_chunk(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn riff_list(list_type: &[u8; 4], children: &[Vec<u8>]) -> Vec<u8> {
    let body_len: usize = 4 + children.iter().map(|c| c.len()).sum::<usize>();
    let mut out = Vec::with_capacity(8 + body_len);
    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&(body_len as u32).to_le_bytes());
    out.extend_from_slice(list_type);
    for c in children {
        out.extend_from_slice(c);
    }
    out
}

fn write_minimal_sf2(path: &Path) {
    // Build a valid minimal SF2 containing a 1-second 440Hz sine sample at 44.1 kHz.
    let sr = 44_100usize;
    let total_samples = sr + 64; // includes SF2 trailing pad
    let mut smpl_bytes = Vec::with_capacity(total_samples * 2);
    for i in 0..sr {
        let s = ((2.0 * PI * 440.0 * i as f32 / sr as f32).sin() * 20000.0) as i16;
        smpl_bytes.extend_from_slice(&s.to_le_bytes());
    }
    smpl_bytes.resize(total_samples * 2, 0);

    // INFO list
    let mut ifil = Vec::new();
    ifil.extend_from_slice(&2u16.to_le_bytes());
    ifil.extend_from_slice(&1u16.to_le_bytes());
    let info_list = riff_list(
        b"INFO",
        &[
            riff_chunk(b"ifil", &ifil),
            riff_chunk(b"isng", b"EMU8000\0"),
            riff_chunk(b"INAM", b"TestSine\0\0"),
        ],
    );

    // sdta list
    let sdta_list = riff_list(b"sdta", &[riff_chunk(b"smpl", &smpl_bytes)]);

    // pdta subchunks
    let fixed20 = |s: &str| -> [u8; 20] {
        let mut buf = [0u8; 20];
        let b = s.as_bytes();
        let n = b.len().min(19);
        buf[..n].copy_from_slice(&b[..n]);
        buf
    };

    // phdr: 1 preset (bank 0, patch 0 -> zone 0..1) + EOP
    let mut phdr = Vec::new();
    phdr.extend_from_slice(&fixed20("Piano"));
    phdr.extend_from_slice(&0u16.to_le_bytes()); // patch 0
    phdr.extend_from_slice(&0u16.to_le_bytes()); // bank 0
    phdr.extend_from_slice(&0u16.to_le_bytes()); // zone start 0
    phdr.extend_from_slice(&[0u8; 12]);
    phdr.extend_from_slice(&fixed20("EOP"));
    phdr.extend_from_slice(&255u16.to_le_bytes());
    phdr.extend_from_slice(&255u16.to_le_bytes());
    phdr.extend_from_slice(&1u16.to_le_bytes());
    phdr.extend_from_slice(&[0u8; 12]);

    // pbag: 1 zone (gen 0) + terminator (gen 1)
    let mut pbag = Vec::new();
    pbag.extend_from_slice(&0u16.to_le_bytes());
    pbag.extend_from_slice(&0u16.to_le_bytes());
    pbag.extend_from_slice(&1u16.to_le_bytes());
    pbag.extend_from_slice(&0u16.to_le_bytes());

    // pmod: 10-byte terminator
    let pmod = vec![0u8; 10];

    // pgen: INSTRUMENT(41) = 0 + terminator
    let mut pgen = Vec::new();
    pgen.extend_from_slice(&41u16.to_le_bytes());
    pgen.extend_from_slice(&0u16.to_le_bytes());
    pgen.extend_from_slice(&0u32.to_le_bytes());

    // inst: 1 instrument -> zone 0 + EOI
    let mut inst = Vec::new();
    inst.extend_from_slice(&fixed20("SineInst"));
    inst.extend_from_slice(&0u16.to_le_bytes());
    inst.extend_from_slice(&fixed20("EOI"));
    inst.extend_from_slice(&1u16.to_le_bytes());

    // ibag: 1 zone (gen 0) + terminator (gen 1)
    let mut ibag = Vec::new();
    ibag.extend_from_slice(&0u16.to_le_bytes());
    ibag.extend_from_slice(&0u16.to_le_bytes());
    ibag.extend_from_slice(&1u16.to_le_bytes());
    ibag.extend_from_slice(&0u16.to_le_bytes());

    let imod = vec![0u8; 10];

    // igen: SAMPLE_ID(53) = 0 + terminator
    let mut igen = Vec::new();
    igen.extend_from_slice(&53u16.to_le_bytes());
    igen.extend_from_slice(&0u16.to_le_bytes());
    igen.extend_from_slice(&0u32.to_le_bytes());

    // shdr: 1 sample (root=69 A4) + EOS
    let mut shdr = Vec::new();
    shdr.extend_from_slice(&fixed20("SineA4"));
    shdr.extend_from_slice(&0u32.to_le_bytes()); // start
    shdr.extend_from_slice(&(sr as u32).to_le_bytes()); // end
    shdr.extend_from_slice(&0u32.to_le_bytes()); // start_loop
    shdr.extend_from_slice(&(sr as u32).to_le_bytes()); // end_loop
    shdr.extend_from_slice(&(sr as u32).to_le_bytes()); // sample_rate
    shdr.push(69); // original_pitch = A4
    shdr.push(0); // pitch_correction
    shdr.extend_from_slice(&0u16.to_le_bytes()); // link
    shdr.extend_from_slice(&1u16.to_le_bytes()); // monoSample = 1
    shdr.extend_from_slice(&fixed20("EOS"));
    shdr.extend_from_slice(&[0u8; 26]);

    let pdta_list = riff_list(
        b"pdta",
        &[
            riff_chunk(b"phdr", &phdr),
            riff_chunk(b"pbag", &pbag),
            riff_chunk(b"pmod", &pmod),
            riff_chunk(b"pgen", &pgen),
            riff_chunk(b"inst", &inst),
            riff_chunk(b"ibag", &ibag),
            riff_chunk(b"imod", &imod),
            riff_chunk(b"igen", &igen),
            riff_chunk(b"shdr", &shdr),
        ],
    );

    let sfbk_body_len = 4 + info_list.len() + sdta_list.len() + pdta_list.len();
    let mut sf2 = Vec::with_capacity(8 + sfbk_body_len);
    sf2.extend_from_slice(b"RIFF");
    sf2.extend_from_slice(&(sfbk_body_len as u32).to_le_bytes());
    sf2.extend_from_slice(b"sfbk");
    sf2.extend_from_slice(&info_list);
    sf2.extend_from_slice(&sdta_list);
    sf2.extend_from_slice(&pdta_list);

    fs::write(path, sf2).expect("write minimal test sf2");
}

#[test]
fn sf2_loads_and_renders_with_cc64_cc11_pitch_bend() {
    let dir = TempDirGuard::new("sf2-render");
    let sf2_path = dir.path().join("test.sf2");
    write_minimal_sf2(&sf2_path);

    let entry = SoundBankEntry {
        channel: 0,
        instrument: "piano".to_string(),
        name: "Test SF2 Piano".to_string(),
        category: InstrumentCategory::Keyboard,
        format: SoundBankFormat::Sf2,
        path: sf2_path.display().to_string(),
        sample_path: None,
        program: 0,
    };

    let bank = load_soundbank(&entry, 48_000, false).expect("SF2 should load cleanly");
    assert_eq!(bank.zone_count(), 1);
    assert!(bank.memory_bytes() > 0);

    let mut graph = AudioRenderGraph::new(48_000, Arc::new(AudioAtomicTelemetry::default()));
    graph.set_bank(0, Some(bank));
    graph.handle_command(AudioControlCommand::ControlChange {
        channel: 0,
        cc: 64,
        value: 1.0,
    });
    graph.handle_command(AudioControlCommand::ControlChange {
        channel: 0,
        cc: 11,
        value: 0.9,
    });
    graph.handle_command(AudioControlCommand::PitchBend {
        channel: 0,
        value: 0.25,
    });
    graph.handle_command(AudioControlCommand::NoteOn {
        channel: 0,
        midi: 69,
        velocity: 100,
    });

    let pcm = graph.render_offline(4096);
    assert!(pcm.iter().any(|&s| s.abs() > 0.01));
    assert!(pcm.iter().all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s)));
}

#[test]
fn audio_engine_hot_reloads_soundbanks_and_clears_failed_channels() {
    let dir = TempDirGuard::new("engine-reload");
    let wav_path = dir.path().join("tone.wav");
    write_sine_wav(&wav_path, 48_000, 440.0, 0.3, 0.7);
    let sfz_path = dir.path().join("valid.sfz");
    fs::write(
        &sfz_path,
        "<region> sample=tone.wav lokey=0 hikey=127 pitch_keycenter=69\n",
    )
    .expect("write sfz");

    let valid_entry = SoundBankEntry {
        channel: 0,
        instrument: "piano".to_string(),
        name: "Valid Piano".to_string(),
        category: InstrumentCategory::Keyboard,
        format: SoundBankFormat::Sfz,
        path: sfz_path.display().to_string(),
        sample_path: None,
        program: 0,
    };

    let missing_entry = SoundBankEntry {
        channel: 0,
        instrument: "piano".to_string(),
        name: "Missing Piano".to_string(),
        category: InstrumentCategory::Keyboard,
        format: SoundBankFormat::Sfz,
        path: dir.path().join("absent.sfz").display().to_string(),
        sample_path: None,
        program: 0,
    };

    let cfg = AudioConfig {
        output_device: "nonexistent-ci-null-device".to_string(),
        reverb_mix: 0.0,
        ..Default::default()
    };
    let engine = AudioEngine::new(&cfg, std::slice::from_ref(&missing_entry));
    assert!(!engine.status().soundbanks[0].loaded);

    let reloaded = engine.reload_soundbanks(&[valid_entry], false);
    assert_eq!(reloaded.len(), 1);
    assert!(reloaded[0].loaded);
    assert_eq!(reloaded[0].zone_count, 1);

    // Send commands through rtrb and render offline when headless.
    engine.send_command(AudioControlCommand::NoteOn {
        channel: 0,
        midi: 69,
        velocity: 100,
    });
    if let Some(pcm) = engine.render_offline(1024) {
        assert!(pcm.iter().any(|&s| s.abs() > 0.01));
    }

    // Reload with missing entry -> must unload channel cleanly and report error.
    let cleared = engine.reload_soundbanks(&[missing_entry], false);
    assert!(!cleared[0].loaded);
    assert_eq!(
        cleared[0].error.as_ref().map(|e| e.code.as_str()),
        Some("SOUNDBANK_MISSING")
    );
    if let Some(pcm) = engine.render_offline(512) {
        assert!(pcm.iter().all(|&s| s == 0.0));
    }
}

#[test]
fn switch_devices_propagates_sample_rate_and_validates_missing_device() {
    let cfg = AudioConfig {
        output_device: "nonexistent-ci-null-device".to_string(),
        sample_rate: 48_000,
        buffer_frames: 64,
        ..Default::default()
    };
    let engine = AudioEngine::new(&cfg, &[]);
    assert_eq!(engine.status().sample_rate, 48_000);

    // Explicit nonexistent output device must fail fast with AUDIO_DEVICE_ERROR even when sample_rate is passed.
    let err = engine
        .switch_devices(
            Some("nonexistent-ci-null-device".to_string()),
            None,
            Some(44_100),
            Some(128),
        )
        .expect_err("switching to nonexistent device must return AudioDeviceError");
    assert_eq!(err.code(), "AUDIO_DEVICE_ERROR");

    // If default audio output exists on this host, verify sample_rate propagation on switch_devices.
    let devs = list_audio_devices();
    if !devs.output_devices.is_empty() {
        let default_engine = AudioEngine::new(&AudioConfig::default(), &[]);
        if default_engine.status().running {
            let switched = default_engine
                .switch_devices(None, None, Some(44_100), Some(128))
                .expect("switch sample rate on active audio device");
            assert!(switched.running);
            // Restoring 48 kHz should also succeed cleanly.
            let restored = default_engine
                .switch_devices(None, None, Some(48_000), Some(64))
                .expect("restore 48 kHz on active audio device");
            assert!(restored.running);
        }
    }
}

fn make_sfz_bank(
    dir: &Path,
    stem: &str,
    channel: u8,
    instrument: &str,
    category: InstrumentCategory,
    freq_hz: f32,
) -> SoundBankEntry {
    let wav_name = format!("{stem}.wav");
    write_sine_wav(&dir.join(&wav_name), 48_000, freq_hz, 0.4, 0.7);
    let sfz_path = dir.join(format!("{stem}.sfz"));
    fs::write(
        &sfz_path,
        format!("<region> sample={wav_name} lokey=0 hikey=127 pitch_keycenter=60\n"),
    )
    .expect("write sfz");
    SoundBankEntry {
        channel,
        instrument: instrument.to_string(),
        name: format!("Test {stem}"),
        category,
        format: SoundBankFormat::Sfz,
        path: sfz_path.display().to_string(),
        sample_path: None,
        program: 0,
    }
}

#[test]
fn sixteen_channel_set_channel_gains_routes_channels_5_7_12_and_set_blend_updates_all() {
    let dir = TempDirGuard::new("n-channel-gains");
    let e0 = make_sfz_bank(dir.path(), "ch0", 0, "piano", InstrumentCategory::Keyboard, 220.0);
    let e5 = make_sfz_bank(dir.path(), "ch5", 5, "pipa", InstrumentCategory::PluckedString, 293.66);
    let e7 = make_sfz_bank(dir.path(), "ch7", 7, "bass", InstrumentCategory::Bass, 146.83);
    let e12 = make_sfz_bank(dir.path(), "ch12", 12, "koto", InstrumentCategory::PluckedString, 440.0);

    let mut graph = AudioRenderGraph::new(48_000, Arc::new(AudioAtomicTelemetry::default()));
    graph.set_reverb_mix(0.0);
    for entry in [&e0, &e5, &e7, &e12] {
        let bank = load_soundbank(entry, 48_000, false).expect("load channel sfz");
        graph.set_channel_category(entry.channel, entry.category);
        graph.set_bank(entry.channel, Some(bank));
    }

    // Route exclusively to channels 5, 7, and 12 via SetChannelGains (channel 0 omitted -> muted).
    let mut gains = BTreeMap::new();
    gains.insert(5, 0.85);
    gains.insert(7, 0.70);
    gains.insert(12, 0.65);
    graph.handle_command(AudioControlCommand::SetChannelGains(gains));
    // Allow the 4ms click-free gain smoother to settle channel 0 from default 1.0 -> 0.0.
    let _ = graph.render_offline(512);

    // Verify channel 0 stays silent even when triggered (because SetChannelGains omitted ch 0).
    graph.handle_command(AudioControlCommand::NoteOn {
        channel: 0,
        midi: 60,
        velocity: 110,
    });
    let ch0_only_pcm = graph.render_offline(1024);
    let ch0_peak = ch0_only_pcm.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
    assert!(ch0_peak < 1e-5, "omitted channel 0 should be muted, got peak={ch0_peak}");
    graph.handle_command(AudioControlCommand::AllNotesOff);
    let _ = graph.render_offline(2048);

    // Verify each of channels 5, 7, 12 renders audible non-clipping PCM independently.
    for ch in [5u8, 7u8, 12u8] {
        graph.handle_command(AudioControlCommand::NoteOn {
            channel: ch,
            midi: 60,
            velocity: 110,
        });
        let pcm = graph.render_offline(1024);
        let peak = pcm.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        assert!(peak > 0.02, "channel {ch} must render audible PCM via SetChannelGains, got peak={peak}");
        assert!(pcm.iter().all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s)));
        graph.handle_command(AudioControlCommand::AllNotesOff);
        let _ = graph.render_offline(2048);
    }

    // Verify SetBlend updates all channels 0..=15 via blend.gain_for_channel(ch).
    let mut blend = InstrumentBlend::default();
    blend.set_channel_gain(0, 0.0);
    blend.set_channel_gain(5, 0.9);
    blend.set_channel_gain(12, 0.0);
    graph.handle_command(AudioControlCommand::SetBlend(blend));
    let _ = graph.render_offline(512);

    graph.handle_command(AudioControlCommand::NoteOn {
        channel: 12,
        midi: 60,
        velocity: 110,
    });
    let muted12 = graph.render_offline(1024);
    assert!(muted12.iter().fold(0.0_f32, |m, &s| m.max(s.abs())) < 1e-4);

    graph.handle_command(AudioControlCommand::NoteOn {
        channel: 5,
        midi: 60,
        velocity: 110,
    });
    let audible5 = graph.render_offline(1024);
    assert!(audible5.iter().fold(0.0_f32, |m, &s| m.max(s.abs())) > 0.02);
}

#[test]
fn instrument_category_propagates_in_soundbank_status_and_engine_categories() {
    let dir = TempDirGuard::new("category-propagation");
    let entries = vec![
        make_sfz_bank(dir.path(), "piano", 0, "piano", InstrumentCategory::Keyboard, 261.63),
        make_sfz_bank(dir.path(), "erhu", 2, "erhu", InstrumentCategory::BowedString, 440.0),
        make_sfz_bank(dir.path(), "flute", 8, "flute", InstrumentCategory::Woodwind, 523.25),
        make_sfz_bank(dir.path(), "horn", 9, "french_horn", InstrumentCategory::Brass, 233.08),
        SoundBankEntry {
            channel: 10,
            instrument: "harp".to_string(),
            name: "Missing Harp".to_string(),
            category: InstrumentCategory::PluckedString,
            format: SoundBankFormat::Sfz,
            path: dir.path().join("missing_harp.sfz").display().to_string(),
            sample_path: None,
            program: 46,
        },
    ];

    let cfg = AudioConfig {
        output_device: "nonexistent-ci-null-device".to_string(),
        reverb_mix: 0.0,
        ..Default::default()
    };
    let engine = AudioEngine::new(&cfg, &entries);
    let status = engine.status();
    assert_eq!(status.soundbanks.len(), 5);

    assert_eq!(status.soundbanks[0].category, InstrumentCategory::Keyboard);
    assert!(status.soundbanks[0].loaded);
    assert_eq!(status.soundbanks[1].category, InstrumentCategory::BowedString);
    assert!(status.soundbanks[1].loaded);
    assert_eq!(status.soundbanks[2].category, InstrumentCategory::Woodwind);
    assert!(status.soundbanks[2].loaded);
    assert_eq!(status.soundbanks[3].category, InstrumentCategory::Brass);
    assert!(status.soundbanks[3].loaded);
    // Failed banks must also preserve their configured InstrumentCategory.
    assert_eq!(status.soundbanks[4].category, InstrumentCategory::PluckedString);
    assert!(!status.soundbanks[4].loaded);

    let cats = engine.channel_categories();
    assert_eq!(cats.get(&0), Some(&InstrumentCategory::Keyboard));
    assert_eq!(cats.get(&2), Some(&InstrumentCategory::BowedString));
    assert_eq!(cats.get(&8), Some(&InstrumentCategory::Woodwind));
    assert_eq!(cats.get(&9), Some(&InstrumentCategory::Brass));
    assert!(!cats.contains_key(&10));
}

#[test]
fn category_aware_cc11_and_pitch_bend_modulate_sustained_channels_smoothly() {
    use std::sync::atomic::AtomicUsize;

    struct ProbeBank {
        pitch_bends: Arc<parking_lot::Mutex<Vec<f32>>>,
        cc11_count: Arc<AtomicUsize>,
    }

    impl InstrumentBank for ProbeBank {
        fn note_on(&mut self, _ch: u8, _midi: u8, _vel: u8) {}
        fn note_off(&mut self, _ch: u8, _midi: u8, _rel: u8) {}
        fn control_change(&mut self, _ch: u8, cc: u8, _val: f32) {
            if cc == 11 {
                self.cc11_count.fetch_add(1, Ordering::Relaxed);
            }
        }
        fn pitch_bend(&mut self, _ch: u8, value: f32) {
            self.pitch_bends.lock().push(value);
        }
        fn all_notes_off(&mut self) {}
        fn render(&mut self, left: &mut [f32], right: &mut [f32]) {
            left.fill(0.5);
            right.fill(0.5);
        }
        fn active_voices(&self) -> usize {
            1
        }
        fn zone_count(&self) -> usize {
            1
        }
        fn memory_bytes(&self) -> u64 {
            0
        }
        fn mlocked(&self) -> bool {
            false
        }
    }

    let bends = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let cc11_count = Arc::new(AtomicUsize::new(0));
    let mut graph = AudioRenderGraph::new(48_000, Arc::new(AudioAtomicTelemetry::default()));
    graph.set_channel_category(8, InstrumentCategory::Woodwind);
    graph.set_bank(
        8,
        Some(Box::new(ProbeBank {
            pitch_bends: Arc::clone(&bends),
            cc11_count: Arc::clone(&cc11_count),
        })),
    );
    graph.set_channel_gain_immediate(8, 1.0);

    // Trigger pitch bend jump on Woodwind channel -> should glide smoothly over multiple small blocks.
    graph.handle_command(AudioControlCommand::PitchBend {
        channel: 8,
        value: 1.0,
    });
    for _ in 0..8 {
        let _ = graph.render_offline(128);
    }
    let recorded = bends.lock().clone();
    assert!(
        recorded.len() >= 3,
        "expected smooth intermediate pitch bend steps on Woodwind channel, got {recorded:?}"
    );
    assert!(recorded.first().copied().unwrap_or(1.0) < 0.8);
    assert!(recorded.last().copied().unwrap_or(0.0) > *recorded.first().unwrap());

    // Lower CC11 breath expression -> amplitude smoothly attenuates without zippering or NaNs.
    let full_pcm = graph.render_offline(512);
    let full_rms = (full_pcm.iter().map(|s| s * s).sum::<f32>() / full_pcm.len() as f32).sqrt();
    graph.handle_command(AudioControlCommand::ControlChange {
        channel: 8,
        cc: 11,
        value: 0.2,
    });
    assert_eq!(cc11_count.load(Ordering::Relaxed), 1);
    for _ in 0..10 {
        let _ = graph.render_offline(512);
    }
    let soft_pcm = graph.render_offline(512);
    let soft_rms = (soft_pcm.iter().map(|s| s * s).sum::<f32>() / soft_pcm.len() as f32).sqrt();
    assert!(
        soft_rms < full_rms * 0.85,
        "CC11=0.2 should smoothly attenuate sustained Woodwind channel (full={full_rms}, soft={soft_rms})"
    );
    assert!(soft_pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
}

fn write_mono_16bit_aiff(path: &Path, sample_rate: u32, freq_hz: f32, duration_sec: f32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create aiff parent");
    }
    let num_frames = (sample_rate as f32 * duration_sec).round() as u32;
    let ssnd_pcm_bytes = num_frames * 2;
    let ssnd_body_len = 8 + ssnd_pcm_bytes;
    let comm_body_len = 18u32;
    let form_body_len = 4 + (8 + comm_body_len) + (8 + ssnd_body_len);

    let mut out = Vec::with_capacity(8 + form_body_len as usize);
    out.extend_from_slice(b"FORM");
    out.extend_from_slice(&form_body_len.to_be_bytes());
    out.extend_from_slice(b"AIFF");

    // COMM chunk
    out.extend_from_slice(b"COMM");
    out.extend_from_slice(&comm_body_len.to_be_bytes());
    out.extend_from_slice(&1i16.to_be_bytes()); // channels = 1
    out.extend_from_slice(&num_frames.to_be_bytes());
    out.extend_from_slice(&16i16.to_be_bytes()); // bits = 16
    let lz = sample_rate.leading_zeros();
    let exp = (16_383 + 31 - lz) as u16;
    let mant = (sample_rate as u64) << (32 + lz);
    out.extend_from_slice(&exp.to_be_bytes());
    out.extend_from_slice(&mant.to_be_bytes());

    // SSND chunk
    out.extend_from_slice(b"SSND");
    out.extend_from_slice(&ssnd_body_len.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes()); // offset
    out.extend_from_slice(&0u32.to_be_bytes()); // block_size
    for i in 0..num_frames {
        let t = i as f32 / sample_rate as f32;
        let s = ((2.0 * PI * freq_hz * t).sin() * 18000.0).round() as i16;
        out.extend_from_slice(&s.to_be_bytes());
    }
    fs::write(path, out).expect("write test aiff");
}

fn write_portable_test_exs(
    exs_path: &Path,
    embedded_folder_path: &str,
    sample_file_name: &str,
    frame_count: i32,
) {
    if let Some(parent) = exs_path.parent() {
        fs::create_dir_all(parent).expect("create exs parent");
    }
    let mut exs_bytes = Vec::new();
    exs_bytes.extend_from_slice(&build_exs_chunk(0, 40, "Portable EXS", false));

    let mut grp = build_exs_chunk(2, 100, "Main Group", false);
    grp[89] = 0;
    grp[90] = 127;
    grp[172] = 0;
    grp[173] = 127;
    exs_bytes.extend_from_slice(&grp);

    let mut zone = build_exs_chunk(1, 108, "Zone #1", false);
    zone[85] = 60;
    zone[90] = 0;
    zone[91] = 127;
    zone[93] = 0;
    zone[94] = 127;
    zone[96..100].copy_from_slice(&0i32.to_le_bytes());
    zone[100..104].copy_from_slice(&frame_count.to_le_bytes());
    zone[172..176].copy_from_slice(&0i32.to_le_bytes());
    zone[176..180].copy_from_slice(&0i32.to_le_bytes());
    exs_bytes.extend_from_slice(&zone);

    let mut smpl = build_exs_chunk(3, 592, sample_file_name, false);
    let fb = embedded_folder_path.as_bytes();
    let f_len = fb.len().min(255);
    smpl[164..164 + f_len].copy_from_slice(&fb[..f_len]);
    let nb = sample_file_name.as_bytes();
    let n_len = nb.len().min(255);
    smpl[420..420 + n_len].copy_from_slice(&nb[..n_len]);
    exs_bytes.extend_from_slice(&smpl);

    fs::write(exs_path, exs_bytes).expect("write portable exs");
}

#[test]
fn exs24_resolves_ancestor_sample_dirs_and_decodes_aiff_without_sample_path() {
    let dir = TempDirGuard::new("exs24-ancestor-resolve");

    // Case A: `.exs` inside `Logic/Sampler Instruments/08 Guitars/` while `.aif` lives in
    // sibling `GarageBand/Instrument Library/Sampler/Sampler Files/Classical Guitar/`
    // with stale nonexistent SMPL folder_path and NO explicit sample_path!
    let exs_a = dir
        .path()
        .join("Logic/Sampler Instruments/08 Guitars/TestGuitar.exs");
    let aif_a = dir
        .path()
        .join("GarageBand/Instrument Library/Sampler/Sampler Files/Classical Guitar/guitar_c4.aif");
    write_mono_16bit_aiff(&aif_a, 44_100, 261.63, 0.35);
    write_portable_test_exs(
        &exs_a,
        "/nonexistent_origin/Sampler Files/Classical Guitar",
        "guitar_c4.aif",
        15_435,
    );

    let entry_a = SoundBankEntry {
        channel: 6,
        instrument: "classical_guitar".to_string(),
        name: "Portable Guitar".to_string(),
        category: InstrumentCategory::PluckedString,
        format: SoundBankFormat::Exs24,
        path: exs_a.display().to_string(),
        sample_path: None,
        program: 24,
    };
    let mut bank_a = load_soundbank(&entry_a, 48_000, false)
        .expect("EXS24 must resolve sibling ancestor Sampler Files + decode AIFF");
    assert_eq!(bank_a.zone_count(), 1);
    bank_a.note_on(6, 60, 100);
    let mut l = vec![0.0_f32; 1024];
    let mut r = vec![0.0_f32; 1024];
    bank_a.render(&mut l, &mut r);
    assert!(l.iter().any(|&s| s.abs() > 0.01));

    // Case B: `.exs` inside `Pack/Sampler Instruments/09 Strings/` while sample lives in
    // `Pack/EXS Factory Samples/09 Strings/` without explicit sample_path.
    let exs_b = dir
        .path()
        .join("Pack/Sampler Instruments/09 Strings/TestStrings.exs");
    let wav_b = dir
        .path()
        .join("Pack/EXS Factory Samples/09 Strings/strings_c4.wav");
    write_sine_wav(&wav_b, 48_000, 329.63, 0.35, 0.7);
    write_portable_test_exs(
        &exs_b,
        "/stale_machine/EXS Factory Samples/09 Strings",
        "strings_c4.wav",
        16_800,
    );

    let entry_b = SoundBankEntry {
        channel: 1,
        instrument: "strings".to_string(),
        name: "Portable Strings".to_string(),
        category: InstrumentCategory::BowedString,
        format: SoundBankFormat::Exs24,
        path: exs_b.display().to_string(),
        sample_path: None,
        program: 48,
    };
    let mut bank_b = load_soundbank(&entry_b, 48_000, false)
        .expect("EXS24 must resolve ancestor EXS Factory Samples dynamically");
    bank_b.note_on(1, 60, 100);
    l.fill(0.0);
    r.fill(0.0);
    bank_b.render(&mut l, &mut r);
    assert!(l.iter().any(|&s| s.abs() > 0.01));
}

#[test]
fn global_hid_monitor_lifecycle_and_macos_keycode_mapping() {
    let monitor = GlobalHidMonitor::new();
    assert!(!monitor.is_active());

    let noop_cb: Arc<dyn Fn(RawKeyEvent) + Send + Sync> = Arc::new(|_| {});
    let disabled_res = monitor.set_enabled(false, noop_cb);
    assert!(!disabled_res);
    assert!(!monitor.is_active());

    monitor.stop();
    assert!(!monitor.is_active());

    // Verify comprehensive macOS virtual keycode -> DOM code + KeyKind mapping.
    assert_eq!(map_macos_virtual_keycode(0x00, false), Some(("KeyA", KeyKind::Char)));
    assert_eq!(map_macos_virtual_keycode(0x06, false), Some(("KeyZ", KeyKind::Char)));
    assert_eq!(map_macos_virtual_keycode(0x1D, false), Some(("Digit0", KeyKind::Char)));
    assert_eq!(map_macos_virtual_keycode(0x12, false), Some(("Digit1", KeyKind::Char)));
    assert_eq!(map_macos_virtual_keycode(0x12, true), Some(("Digit1", KeyKind::PunctExclaim)));
    assert_eq!(map_macos_virtual_keycode(0x31, false), Some(("Space", KeyKind::Space)));
    assert_eq!(map_macos_virtual_keycode(0x24, false), Some(("Enter", KeyKind::Enter)));
    assert_eq!(map_macos_virtual_keycode(0x33, false), Some(("Backspace", KeyKind::Backspace)));
    assert_eq!(map_macos_virtual_keycode(0x2B, false), Some(("Comma", KeyKind::PunctComma)));
    assert_eq!(map_macos_virtual_keycode(0x2F, false), Some(("Period", KeyKind::PunctPeriod)));
    assert_eq!(map_macos_virtual_keycode(0x2C, false), Some(("Slash", KeyKind::Char)));
    assert_eq!(map_macos_virtual_keycode(0x2C, true), Some(("Slash", KeyKind::PunctQuestion)));
    assert_eq!(map_macos_virtual_keycode(0x35, false), Some(("Escape", KeyKind::Control)));
}

#[test]
fn freeverb_reverb_adds_real_stereo_tail_after_note_off_and_zero_clipping() {
    let dir = TempDirGuard::new("freeverb-reverb");
    let entry = make_sfz_bank(dir.path(), "piano", 0, "piano", InstrumentCategory::Keyboard, 261.63);
    let bank = load_soundbank(&entry, 48_000, false).expect("load sfz bank");

    let mut graph = AudioRenderGraph::new(48_000, Arc::new(AudioAtomicTelemetry::default()));
    graph.set_channel_category(0, InstrumentCategory::Keyboard);
    graph.set_bank(0, Some(bank));
    graph.handle_command(AudioControlCommand::SetReverbMix(0.24));

    // Trigger note and render short attack block.
    graph.handle_command(AudioControlCommand::NoteOn {
        channel: 0,
        midi: 60,
        velocity: 112,
    });
    let attack_pcm = graph.render_offline(2048);
    assert!(attack_pcm.iter().any(|&s| s.abs() > 0.02));
    assert!(attack_pcm.iter().all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s)));

    // Kill all instrument voices immediately and advance past any SFZ release envelope (~1.0s).
    graph.handle_command(AudioControlCommand::AllNotesOff);
    let _ = graph.render_offline(8192);
    let tail_pcm = graph.render_offline(8192);

    let mut l_energy = 0.0_f64;
    let mut r_energy = 0.0_f64;
    let mut stereo_diff = 0.0_f64;
    for lr in tail_pcm.chunks_exact(2) {
        assert!(lr[0].is_finite() && (-1.0..=1.0).contains(&lr[0]));
        assert!(lr[1].is_finite() && (-1.0..=1.0).contains(&lr[1]));
        l_energy += (lr[0] as f64) * (lr[0] as f64);
        r_energy += (lr[1] as f64) * (lr[1] as f64);
        stereo_diff += ((lr[0] - lr[1]) as f64).abs();
    }
    assert!(l_energy > 1e-4, "expected non-zero left reverb tail, got {l_energy}");
    assert!(r_energy > 1e-4, "expected non-zero right reverb tail, got {r_energy}");
    assert!(stereo_diff > 1e-3, "expected stereo reverb decorrelation between L and R");
}

#[test]
fn humming_recorder_preallocates_full_16s_capacity_without_reallocation() {
    let sr = 48_000u32;
    let mut rec = HummingRecorder::new(sr);
    let expected_cap = (sr as usize) * 16;
    assert_eq!(rec.max_samples(), expected_cap);
    assert!(
        rec.samples_capacity() >= expected_cap,
        "expected >= 16s pre-allocated capacity ({expected_cap}), got {}",
        rec.samples_capacity()
    );

    let initial_ptr = rec.samples_buffer_ptr();
    let initial_cap = rec.samples_capacity();
    rec.start();

    let chunk = vec![0.15_f32; 512];
    let total_chunks = expected_cap / chunk.len();
    for _ in 0..total_chunks {
        let _ = rec.push_samples(&chunk);
    }
    assert_eq!(
        rec.samples_buffer_ptr(),
        initial_ptr,
        "HummingRecorder must NEVER reallocate inside 16s audio callback pushes"
    );
    assert_eq!(rec.samples_capacity(), initial_cap);

    // Reconfiguring to a higher sample rate pre-allocates full 16s for the new rate off-callback.
    rec.discard();
    rec.reconfigure_sample_rate(96_000);
    assert_eq!(rec.max_samples(), 96_000 * 16);
    assert!(rec.samples_capacity() >= 96_000 * 16);
}

#[cfg(target_os = "macos")]
#[test]
fn coreaudio_hardware_latency_query_returns_real_latency_or_clean_fallback() {
    use crate::devices::macos_query_output_latency_ms;

    // Nonexistent device name cleanly returns None so caller falls back to buffer_frames / sr.
    assert!(macos_query_output_latency_ms("nonexistent-unstrung-audio-device", 48_000, 64).is_none());

    // Default CoreAudio output device (when available on macOS host) reports total hardware latency >= buffer period.
    if let Some((buf_frames, latency_ms)) = macos_query_output_latency_ms("", 48_000, 64) {
        let min_buf_ms = (buf_frames as f32 / 48_000.0) * 1000.0 * 0.5;
        assert!(buf_frames > 0);
        assert!(latency_ms.is_finite() && latency_ms >= min_buf_ms);
    }
}

#[test]
fn offline_export_renders_normalized_wav_and_m4a_with_reverb_tail() {
    use crate::{
        DEFAULT_EXPORT_SAMPLE_RATE, ExportAudioFormat, TimedAudioCommand, encode_audio_output,
        render_timed_events_to_wav,
    };

    let dir = TempDirGuard::new("offline-export");
    let sample_wav = dir.path().join("samples/Grand Piano A4.wav");
    write_sine_wav(&sample_wav, 48_000, 440.0, 0.8, 0.85);

    let sfz_path = dir.path().join("export_piano.sfz");
    fs::write(
        &sfz_path,
        "
<control>
default_path=samples/
<global>
ampeg_attack=0.002
ampeg_release=0.25
<region>
sample=Grand Piano A4.wav
lokey=48
hikey=84
pitch_keycenter=69
",
    )
    .expect("write export sfz");

    let entry = SoundBankEntry {
        channel: 0,
        instrument: "piano".to_string(),
        name: "Export Test Piano".to_string(),
        category: InstrumentCategory::Keyboard,
        format: SoundBankFormat::Sfz,
        path: sfz_path.display().to_string(),
        sample_path: None,
        program: 0,
    };

    let events = vec![
        TimedAudioCommand {
            timestamp_ms: 0.0,
            command: AudioControlCommand::SetBlend(InstrumentBlend::default()),
        },
        TimedAudioCommand {
            timestamp_ms: 0.0,
            command: AudioControlCommand::ControlChange {
                channel: 0,
                cc: 64,
                value: 0.85,
            },
        },
        TimedAudioCommand {
            timestamp_ms: 10.0,
            command: AudioControlCommand::NoteOn {
                channel: 0,
                midi: 69,
                velocity: 112,
            },
        },
        TimedAudioCommand {
            timestamp_ms: 500.0,
            command: AudioControlCommand::NoteOff {
                channel: 0,
                midi: 69,
                release_velocity: 64,
            },
        },
        TimedAudioCommand {
            timestamp_ms: 520.0,
            command: AudioControlCommand::ControlChange {
                channel: 0,
                cc: 64,
                value: 0.0,
            },
        },
    ];

    let wav_bytes = render_timed_events_to_wav(
        &events,
        &[entry],
        600.0,
        DEFAULT_EXPORT_SAMPLE_RATE,
        1.5,
    )
    .expect("offline WAV render should succeed");

    assert!(wav_bytes.len() > 44);
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");

    let mut reader = WavReader::new(Cursor::new(&wav_bytes)).expect("parse exported WAV");
    let spec = reader.spec();
    assert_eq!(spec.sample_rate, 48_000);
    assert_eq!(spec.channels, 2);
    assert_eq!(spec.bits_per_sample, 16);

    let samples: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
    let expected_min_frames = (48_000.0 * 2.0) as usize; // 0.6s + 1.5s tail = 2.1s
    assert!(samples.len() / 2 >= expected_min_frames);

    let peak_i16 = samples.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    assert!(peak_i16 > 5_000, "expected strong normalized PCM peak, got {peak_i16}");
    assert!(
        peak_i16 <= 29_300,
        "expected peak normalized cleanly <= -1.0 dBFS (~29203), got {peak_i16}"
    );

    // Verify natural concert-hall tail carries energy past note-off (> 0.65s).
    let tail_start = (48_000 * 2) * 7 / 10; // 0.7s
    let tail_end = (48_000 * 2) * 12 / 10; // 1.2s
    let tail_energy: f64 = samples[tail_start..tail_end]
        .iter()
        .map(|&s| (s as f64) * (s as f64))
        .sum();
    assert!(tail_energy > 1e5, "expected audible reverb/release tail, got {tail_energy}");

    let encoded = encode_audio_output(wav_bytes, ExportAudioFormat::M4a)
        .expect("encode_audio_output should succeed");
    if Path::new("/usr/bin/afconvert").is_file() {
        assert_eq!(encoded.format, ExportAudioFormat::M4a);
        assert_eq!(encoded.content_type, "audio/mp4");
        assert!(encoded.bytes.len() > 32);
        assert_eq!(&encoded.bytes[4..8], b"ftyp");
    } else {
        assert_eq!(encoded.format, ExportAudioFormat::Wav);
        assert_eq!(&encoded.bytes[0..4], b"RIFF");
    }
}
