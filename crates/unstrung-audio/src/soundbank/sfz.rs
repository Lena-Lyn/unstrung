use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use unstrung_protocol::SoundBankEntry;

use crate::error::AudioError;
use crate::soundbank::InstrumentBank;
use crate::soundbank::sampler_core::{
    PolyphonicSamplerKernel, SampleBacking, SamplerProfile, SamplerZone, decode_audio_file,
};

#[derive(Debug, Clone)]
struct SfzRegionFilter {
    key_low: u8,
    key_high: u8,
    vel_low: u8,
    vel_high: u8,
    seq_length: u16,
    seq_position: u16,
    locc64: u8,
    hicc64: u8,
}

/// Open-standard SFZ (`.sfz`) multi-velocity / key-range / round-robin sample instrument backend.
pub struct SfzBank {
    kernel: PolyphonicSamplerKernel,
    filters: Vec<SfzRegionFilter>,
    zones_by_key: [Vec<usize>; 128],
    round_robin_by_key: [u32; 128],
}

impl SfzBank {
    /// Parses an SFZ definition file and loads all referenced WAV/FLAC samples (fail-fast on missing/corrupt files).
    pub fn load(
        entry: &SoundBankEntry,
        sample_rate: u32,
        mlock_samples: bool,
    ) -> Result<Self, AudioError> {
        let sfz_path = Path::new(&entry.path);
        if !sfz_path.exists() {
            return Err(AudioError::SoundBankMissing {
                path: entry.path.clone(),
                reason: "SFZ definition file does not exist".to_string(),
                action_hint: None,
            });
        }

        let mut defines: HashMap<String, String> = HashMap::new();
        let expanded_text = read_and_preprocess_sfz(sfz_path, &mut defines, 0)?;
        let raw_regions = parse_sfz_regions(&expanded_text);
        if raw_regions.is_empty() {
            return Err(AudioError::SoundBankParseError {
                path: entry.path.clone(),
                format: "SFZ".to_string(),
                reason: "SFZ file defines 0 playable <region> entries".to_string(),
                action_hint: Some("Check that the SFZ file contains valid <region> blocks with sample= opcodes.".to_string()),
            });
        }

        let sfz_dir = sfz_path.parent().unwrap_or_else(|| Path::new("."));
        let sample_root_override = entry
            .sample_path
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);

        let mut sample_cache: HashMap<PathBuf, (usize, u32, usize)> = HashMap::new();
        let mut banks: Vec<Arc<SampleBacking>> = Vec::new();
        let mut zones: Vec<SamplerZone> = Vec::with_capacity(raw_regions.len());
        let mut filters: Vec<SfzRegionFilter> = Vec::with_capacity(raw_regions.len());
        let mut zones_by_key: [Vec<usize>; 128] = std::array::from_fn(|_| Vec::new());

        for region in raw_regions {
            let Some(sample_rel_raw) = region.opcodes.get("sample").map(|s| s.trim()) else {
                continue;
            };
            if sample_rel_raw.is_empty() || sample_rel_raw.starts_with('*') {
                continue;
            }

            let resolved_path = resolve_sfz_sample_path(
                sfz_dir,
                sample_root_override.as_deref(),
                region.default_path.as_deref(),
                sample_rel_raw,
            );

            let (bank_idx, src_sr, bank_frames) = if let Some(&cached) = sample_cache.get(&resolved_path) {
                cached
            } else {
                let decoded = decode_audio_file(&resolved_path, "SFZ")?;
                let backing = Arc::new(SampleBacking::from_owned_i16(
                    decoded.samples_i16,
                    decoded.channels,
                    mlock_samples,
                ));
                let idx = banks.len();
                let frames = backing.total_frames();
                let sr = decoded.sample_rate;
                banks.push(backing);
                sample_cache.insert(resolved_path.clone(), (idx, sr, frames));
                (idx, sr, frames)
            };

            if bank_frames <= 4 {
                continue;
            }

            let ops = &region.opcodes;
            let single_key = ops.get("key").and_then(|v| parse_sfz_note(v));
            let key_low = ops
                .get("lokey")
                .and_then(|v| parse_sfz_note(v))
                .or(single_key)
                .unwrap_or(0);
            let key_high = ops
                .get("hikey")
                .and_then(|v| parse_sfz_note(v))
                .or(single_key)
                .unwrap_or(127)
                .max(key_low);
            let root_key = ops
                .get("pitch_keycenter")
                .and_then(|v| parse_sfz_note(v))
                .or(single_key)
                .unwrap_or(key_low) as i32;

            let vel_low = ops.get("lovel").and_then(|v| v.parse::<u8>().ok()).unwrap_or(0).min(127);
            let vel_high = ops
                .get("hivel")
                .and_then(|v| v.parse::<u8>().ok())
                .unwrap_or(127)
                .min(127)
                .max(vel_low);

            let fine_tune_cents = ops
                .get("tune")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0)
                .round() as i32;
            let coarse_tune_semitones = ops
                .get("transpose")
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(0);
            let pitch_keytrack = (ops
                .get("pitch_keytrack")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(100.0)
                / 100.0)
                .clamp(0.0, 2.0);

            let pan = (ops
                .get("pan")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0)
                / 100.0)
                .clamp(-1.0, 1.0);
            let vol_db = ops
                .get("volume")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0);
            let linear_gain = 10.0_f32.powf(vol_db / 20.0);
            let amp_veltrack = (ops
                .get("amp_veltrack")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(100.0)
                / 100.0)
                .clamp(0.0, 1.0);

            let attack_sec = ops
                .get("ampeg_attack")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.002)
                .max(0.0);
            let release_sec = ops
                .get("ampeg_release")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.25)
                .max(0.02);

            let sample_start = ops
                .get("offset")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0)
                .min(bank_frames.saturating_sub(1));
            let sample_end = ops
                .get("end")
                .and_then(|v| v.parse::<usize>().ok())
                .map(|e| e.min(bank_frames))
                .unwrap_or(bank_frames)
                .max(sample_start + 1);
            let total_frames = sample_end - sample_start;

            let loop_mode = ops.get("loop_mode").map(|s| s.trim()).unwrap_or("");
            let raw_loop_start = ops.get("loop_start").and_then(|v| v.parse::<usize>().ok());
            let raw_loop_end = ops.get("loop_end").and_then(|v| v.parse::<usize>().ok());

            let wants_loop = matches!(loop_mode, "loop_continuous" | "loop_sustain")
                || (loop_mode.is_empty() && raw_loop_start.is_some() && raw_loop_end.is_some());

            let (loop_enabled, virtual_loop_start, virtual_loop_end) = if wants_loop {
                let ls = raw_loop_start.unwrap_or(sample_start).saturating_sub(sample_start);
                let le = raw_loop_end
                    .unwrap_or(sample_end)
                    .min(sample_end)
                    .saturating_sub(sample_start);
                if le > ls + 64 && le <= total_frames {
                    (true, ls, le)
                } else {
                    (false, 0, 0)
                }
            } else {
                (false, 0, 0)
            };

            let seq_length = ops
                .get("seq_length")
                .and_then(|v| v.parse::<u16>().ok())
                .unwrap_or(1)
                .max(1);
            let seq_position = ops
                .get("seq_position")
                .and_then(|v| v.parse::<u16>().ok())
                .unwrap_or(1)
                .clamp(1, seq_length);
            let locc64 = ops.get("locc64").and_then(|v| v.parse::<u8>().ok()).unwrap_or(0).min(127);
            let hicc64 = ops
                .get("hicc64")
                .and_then(|v| v.parse::<u8>().ok())
                .unwrap_or(127)
                .min(127)
                .max(locc64);

            let zone_idx = zones.len();
            zones.push(SamplerZone {
                sample_bank_index: bank_idx,
                sample_rate: src_sr as f64,
                root_key,
                key_low,
                key_high,
                vel_low,
                vel_high,
                fine_tune_cents,
                coarse_tune_semitones,
                pitch_keytrack,
                pan,
                linear_gain,
                amp_veltrack,
                attack_sec,
                release_sec,
                sample_start,
                head_frames: total_frames,
                tail_start: 0,
                total_frames,
                loop_enabled,
                virtual_loop_start,
                virtual_loop_end,
                is_no_damper: false,
            });
            filters.push(SfzRegionFilter {
                key_low,
                key_high,
                vel_low,
                vel_high,
                seq_length,
                seq_position,
                locc64,
                hicc64,
            });

            for key in key_low..=key_high {
                zones_by_key[key as usize].push(zone_idx);
            }
        }

        if zones.is_empty() {
            return Err(AudioError::SoundBankParseError {
                path: entry.path.clone(),
                format: "SFZ".to_string(),
                reason: "no playable sample regions remained after parsing SFZ".to_string(),
                action_hint: None,
            });
        }

        let profile = if entry.instrument.eq_ignore_ascii_case("piano") {
            SamplerProfile::ConcertGrand
        } else if entry.instrument.eq_ignore_ascii_case("erhu") {
            SamplerProfile::Erhu
        } else if entry.instrument.eq_ignore_ascii_case("guzheng") {
            SamplerProfile::Guzheng
        } else {
            SamplerProfile::Standard
        };

        Ok(Self {
            kernel: PolyphonicSamplerKernel::new(profile, sample_rate, banks, zones),
            filters,
            zones_by_key,
            round_robin_by_key: [0; 128],
        })
    }
}

impl InstrumentBank for SfzBank {
    fn note_on(&mut self, channel: u8, midi: u8, velocity: u8) {
        let key = midi.min(127);
        let vel = velocity.min(127);
        if vel == 0 {
            self.note_off(channel, key, 64);
            return;
        }

        let rr_count = self.round_robin_by_key[key as usize];
        self.round_robin_by_key[key as usize] = rr_count.wrapping_add(1);
        let cc64 = (self.kernel.sustain_value().clamp(0.0, 1.0) * 127.0).round() as u8;

        // Collect matching zone indices on the stack (zero heap allocations).
        let mut matched: [usize; 16] = [0; 16];
        let mut matched_len = 0usize;

        for &z_idx in &self.zones_by_key[key as usize] {
            let f = &self.filters[z_idx];
            if key < f.key_low || key > f.key_high {
                continue;
            }
            if vel < f.vel_low || vel > f.vel_high {
                continue;
            }
            if cc64 < f.locc64 || cc64 > f.hicc64 {
                continue;
            }
            if f.seq_length > 1 {
                let target_seq = ((rr_count % f.seq_length as u32) + 1) as u16;
                if f.seq_position != target_seq {
                    continue;
                }
            }
            if matched_len < matched.len() {
                matched[matched_len] = z_idx;
                matched_len += 1;
            }
        }

        for &z_idx in &matched[..matched_len] {
            self.kernel.trigger_zone(z_idx, channel, key, vel, 1.0);
        }
    }

    fn note_off(&mut self, channel: u8, midi: u8, release_velocity: u8) {
        self.kernel.note_off(channel, midi, release_velocity);
    }

    fn control_change(&mut self, _channel: u8, cc: u8, value: f32) {
        match cc {
            64 => self.kernel.set_sustain(value),
            11 => self.kernel.set_expression(value),
            123 | 120 => self.kernel.all_notes_off(),
            _ => {}
        }
    }

    fn pitch_bend(&mut self, _channel: u8, value: f32) {
        self.kernel.set_pitch_bend(value);
    }

    fn all_notes_off(&mut self) {
        self.kernel.all_notes_off();
    }

    fn render(&mut self, left: &mut [f32], right: &mut [f32]) {
        self.kernel.render(left, right);
    }

    fn active_voices(&self) -> usize {
        self.kernel.active_voices()
    }

    fn zone_count(&self) -> usize {
        self.kernel.zone_count()
    }

    fn memory_bytes(&self) -> u64 {
        self.kernel.memory_bytes()
    }

    fn mlocked(&self) -> bool {
        self.kernel.mlocked()
    }
}

#[derive(Debug, Clone)]
struct ParsedSfzRegion {
    default_path: Option<String>,
    opcodes: HashMap<String, String>,
}

fn read_and_preprocess_sfz(
    path: &Path,
    defines: &mut HashMap<String, String>,
    depth: usize,
) -> Result<String, AudioError> {
    if depth > 16 {
        return Err(AudioError::SoundBankParseError {
            path: path.display().to_string(),
            format: "SFZ".to_string(),
            reason: "exceeded maximum #include depth (16)".to_string(),
            action_hint: None,
        });
    }

    let raw = fs::read_to_string(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            AudioError::SoundBankMissing {
                path: path.display().to_string(),
                reason: format!("missing SFZ file: {e}"),
                action_hint: None,
            }
        } else {
            AudioError::SoundBankParseError {
                path: path.display().to_string(),
                format: "SFZ".to_string(),
                reason: format!("failed to read UTF-8 SFZ text: {e}"),
                action_hint: None,
            }
        }
    })?;

    let parent_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut output = String::with_capacity(raw.len());
    let mut in_block_comment = false;

    for raw_line in raw.lines() {
        let line = strip_sfz_comments(raw_line, &mut in_block_comment);
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("#define") {
            let mut parts = rest.trim().splitn(2, char::is_whitespace);
            if let (Some(var), Some(val)) = (parts.next(), parts.next()) {
                defines.insert(var.trim().to_string(), val.trim().to_string());
            }
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("#include") {
            let inc_raw = rest.trim().trim_matches('"').trim_matches('\'').replace('\\', "/");
            if !inc_raw.is_empty() {
                let inc_path = parent_dir.join(inc_raw);
                let sub = read_and_preprocess_sfz(&inc_path, defines, depth + 1)?;
                output.push_str(&sub);
                output.push('\n');
            }
            continue;
        }

        let mut expanded = line;
        for (var, val) in defines.iter() {
            if expanded.contains(var) {
                expanded = expanded.replace(var, val);
            }
        }
        output.push_str(&expanded);
        output.push('\n');
    }

    Ok(output)
}

fn strip_sfz_comments(line: &str, in_block_comment: &mut bool) -> String {
    let mut out = String::with_capacity(line.len());
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if *in_block_comment {
            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                *in_block_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            *in_block_comment = true;
            i += 2;
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            break;
        }
        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SfzSection {
    None,
    Control,
    Global,
    Master,
    Group,
    Region,
    Other,
}

fn parse_sfz_regions(text: &str) -> Vec<ParsedSfzRegion> {
    let mut default_path: Option<String> = None;
    let mut global_ops: HashMap<String, String> = HashMap::new();
    let mut master_ops: HashMap<String, String> = HashMap::new();
    let mut group_ops: HashMap<String, String> = HashMap::new();
    let mut current_region_ops: Option<HashMap<String, String>> = None;
    let mut current_section = SfzSection::None;
    let mut regions = Vec::new();

    let mut pos = 0usize;
    while pos < text.len() {
        if let Some(rel_lt) = text[pos..].find('<') {
            let chunk = &text[pos..pos + rel_lt];
            apply_section_chunk(
                current_section,
                chunk,
                &mut default_path,
                &mut global_ops,
                &mut master_ops,
                &mut group_ops,
                &mut current_region_ops,
            );

            let tag_start = pos + rel_lt + 1;
            if let Some(rel_gt) = text[tag_start..].find('>') {
                let tag = text[tag_start..tag_start + rel_gt].trim().to_ascii_lowercase();
                if current_section == SfzSection::Region
                    && let Some(opcodes) = current_region_ops.take()
                {
                    regions.push(ParsedSfzRegion {
                        default_path: default_path.clone(),
                        opcodes,
                    });
                }
                current_section = match tag.as_str() {
                    "control" => SfzSection::Control,
                    "global" => {
                        global_ops.clear();
                        master_ops.clear();
                        group_ops.clear();
                        SfzSection::Global
                    }
                    "master" => {
                        master_ops.clear();
                        group_ops.clear();
                        SfzSection::Master
                    }
                    "group" => {
                        group_ops.clear();
                        SfzSection::Group
                    }
                    "region" => {
                        let mut merged = global_ops.clone();
                        merged.extend(master_ops.clone());
                        merged.extend(group_ops.clone());
                        current_region_ops = Some(merged);
                        SfzSection::Region
                    }
                    _ => SfzSection::Other,
                };
                pos = tag_start + rel_gt + 1;
            } else {
                break;
            }
        } else {
            let chunk = &text[pos..];
            apply_section_chunk(
                current_section,
                chunk,
                &mut default_path,
                &mut global_ops,
                &mut master_ops,
                &mut group_ops,
                &mut current_region_ops,
            );
            break;
        }
    }

    if current_section == SfzSection::Region
        && let Some(opcodes) = current_region_ops.take()
    {
        regions.push(ParsedSfzRegion {
            default_path,
            opcodes,
        });
    }

    regions
}

fn apply_section_chunk(
    section: SfzSection,
    chunk: &str,
    default_path: &mut Option<String>,
    global_ops: &mut HashMap<String, String>,
    master_ops: &mut HashMap<String, String>,
    group_ops: &mut HashMap<String, String>,
    current_region_ops: &mut Option<HashMap<String, String>>,
) {
    let pairs = parse_opcode_pairs(chunk);
    if pairs.is_empty() {
        return;
    }
    match section {
        SfzSection::Control => {
            for (k, v) in pairs {
                if k == "default_path" {
                    *default_path = Some(v);
                }
            }
        }
        SfzSection::Global => {
            for (k, v) in pairs {
                global_ops.insert(k, v);
            }
        }
        SfzSection::Master => {
            for (k, v) in pairs {
                master_ops.insert(k, v);
            }
        }
        SfzSection::Group => {
            for (k, v) in pairs {
                group_ops.insert(k, v);
            }
        }
        SfzSection::Region => {
            if let Some(ops) = current_region_ops.as_mut() {
                for (k, v) in pairs {
                    ops.insert(k, v);
                }
            }
        }
        SfzSection::None | SfzSection::Other => {}
    }
}

/// Scans `opcode=value` pairs preserving spaces inside values (e.g., `sample=Grand Piano/C4 mf.wav`).
fn parse_opcode_pairs(chunk: &str) -> Vec<(String, String)> {
    let bytes = chunk.as_bytes();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let is_boundary = i == 0 || bytes[i - 1].is_ascii_whitespace();
        if is_boundary && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
            let key_start = i;
            let mut j = i + 1;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'=' {
                spans.push((key_start, j, j + 1));
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }

    let mut pairs = Vec::with_capacity(spans.len());
    for idx in 0..spans.len() {
        let (k_start, k_end, v_start) = spans[idx];
        let v_end = if idx + 1 < spans.len() {
            spans[idx + 1].0
        } else {
            chunk.len()
        };
        let key = chunk[k_start..k_end].to_ascii_lowercase();
        let val = chunk[v_start..v_end].trim().to_string();
        pairs.push((key, val));
    }
    pairs
}

fn resolve_sfz_sample_path(
    sfz_dir: &Path,
    sample_root_override: Option<&Path>,
    default_path: Option<&str>,
    sample_raw: &str,
) -> PathBuf {
    let sample_norm = sample_raw.replace('\\', "/");
    let sample_path = Path::new(&sample_norm);
    if sample_path.is_absolute() {
        return sample_path.to_path_buf();
    }

    let base = sample_root_override.unwrap_or(sfz_dir);
    let mut combined = base.to_path_buf();
    if let Some(dp) = default_path {
        let dp_norm = dp.trim().replace('\\', "/");
        if !dp_norm.is_empty() {
            let dp_path = Path::new(&dp_norm);
            if dp_path.is_absolute() {
                combined = dp_path.to_path_buf();
            } else {
                combined.push(dp_path);
            }
        }
    }
    combined.push(sample_path);
    if combined.exists() || sample_root_override.is_none() {
        return combined;
    }

    // Also try relative to sfz_dir if an explicit sample_path didn't contain default_path.
    let mut alt = sfz_dir.to_path_buf();
    if let Some(dp) = default_path {
        let dp_norm = dp.trim().replace('\\', "/");
        if !dp_norm.is_empty() {
            alt.push(dp_norm);
        }
    }
    alt.push(sample_path);
    if alt.exists() {
        alt
    } else {
        combined
    }
}

/// Parses SFZ MIDI note number (`0..=127`) or scientific pitch name (`c4` -> `60`, `f#3` -> `54`, `bb2` -> `46`).
pub(crate) fn parse_sfz_note(raw: &str) -> Option<u8> {
    let s = raw.trim();
    if let Ok(num) = s.parse::<i32>() {
        return Some(num.clamp(0, 127) as u8);
    }

    let mut chars = s.chars();
    let base_pc: i32 = match chars.next()?.to_ascii_lowercase() {
        'c' => 0,
        'd' => 2,
        'e' => 4,
        'f' => 5,
        'g' => 7,
        'a' => 9,
        'b' => 11,
        _ => return None,
    };

    let rest = chars.as_str();
    let (accidental, octave_str) = if let Some(r) = rest.strip_prefix('#') {
        (1, r)
    } else if let Some(r) = rest.strip_prefix('b').or_else(|| rest.strip_prefix('B')) {
        (-1, r)
    } else {
        (0, rest)
    };

    let octave: i32 = octave_str.parse().ok()?;
    let midi = (octave + 1) * 12 + base_pc + accidental;
    if (0..=127).contains(&midi) {
        Some(midi as u8)
    } else {
        None
    }
}
