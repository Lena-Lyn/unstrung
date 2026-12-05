use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use unstrung_protocol::SoundBankEntry;

use crate::error::AudioError;
use crate::soundbank::InstrumentBank;
use crate::soundbank::sampler_core::{
    PolyphonicSamplerKernel, SampleBacking, SamplerProfile, SamplerZone, decode_audio_file,
};

#[derive(Debug, Clone)]
struct ExsGroup {
    index: usize,
    name: String,
    volume_db: i8,
    velocity_low: u8,
    velocity_high: u8,
    key_low: u8,
    release_trigger: bool,
    select_by: u8,
    select_control_number: u8,
    select_range_low: u8,
}

impl ExsGroup {
    fn is_pedal_resonance(&self) -> bool {
        if self.select_by == 3 && self.select_control_number == 64 {
            return self.select_range_low >= 64;
        }
        self.index >= 16
    }

    fn is_no_damper_register(&self) -> bool {
        self.key_low >= 92 || self.name.to_ascii_lowercase().contains("no damper")
    }
}

#[derive(Debug, Clone)]
struct ExsSampleRef {
    folder_path: String,
    file_name: String,
}

struct RawExsZone {
    flags: u8,
    root_key: u8,
    fine_tune_cents: i32,
    coarse_tune_semitones: i32,
    pan: i8,
    vol_db: f32,
    key_low: u8,
    key_high: u8,
    vel_low: u8,
    vel_high: u8,
    raw_sample_start: i32,
    raw_sample_end: i32,
    raw_loop_start: i32,
    raw_loop_end: i32,
    raw_tail_start: i32,
    raw_tail_end: i32,
    group_index: i32,
    sample_index: i32,
}

/// Portable EXS24 + CAF (or standalone sample directory) instrument bank.
pub struct Exs24Bank {
    kernel: PolyphonicSamplerKernel,
    dry_tables: Vec<Vec<Option<usize>>>,
    pedal_table: Vec<Option<usize>>,
    round_robin_counter: usize,
}

impl Exs24Bank {
    /// Parses a binary `.exs` instrument and loads its CAF or standalone sample files (zero hardcoded paths).
    pub fn load(
        entry: &SoundBankEntry,
        sample_rate: u32,
        mlock_samples: bool,
    ) -> Result<Self, AudioError> {
        let exs_path = Path::new(&entry.path);
        let data = fs::read(exs_path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                AudioError::SoundBankMissing {
                    path: entry.path.clone(),
                    reason: format!("EXS24 file does not exist: {e}"),
                    action_hint: None,
                }
            } else {
                AudioError::SoundBankMissing {
                    path: entry.path.clone(),
                    reason: format!("unable to read EXS24 file: {e}"),
                    action_hint: None,
                }
            }
        })?;

        if data.len() < 84 {
            return Err(AudioError::SoundBankParseError {
                path: entry.path.clone(),
                format: "EXS24".to_string(),
                reason: format!("EXS24 file too short ({} bytes, minimum 84)", data.len()),
                action_hint: None,
            });
        }

        let magic = &data[16..20];
        let (big_endian, size_mask) = match magic {
            b"TBOS" => (false, u32::MAX),
            b"JBOS" => (false, 0xFFFF_7FFF),
            b"SOBT" => (true, u32::MAX),
            b"SOBJ" => (true, 0xFFFF_7FFF),
            _ => {
                return Err(AudioError::SoundBankParseError {
                    path: entry.path.clone(),
                    format: "EXS24".to_string(),
                    reason: format!(
                        "unrecognized EXS24 header magic {:?}",
                        String::from_utf8_lossy(magic)
                    ),
                    action_hint: None,
                });
            }
        };

        let profile = detect_profile(&entry.instrument, &entry.name);

        let mut raw_zones: Vec<RawExsZone> = Vec::new();
        let mut parsed_groups: Vec<ExsGroup> = Vec::new();
        let mut parsed_samples: Vec<ExsSampleRef> = Vec::new();

        let mut offset = 0usize;
        while offset + 84 <= data.len() {
            let chunk_sig = read_u32(&data, offset, big_endian);
            let raw_chunk_size = read_u32(&data, offset + 4, big_endian);
            let chunk_size = (raw_chunk_size & size_mask) as usize;
            let chunk_type = (chunk_sig & 0x0F00_0000) >> 24;
            let total_len = 84usize.saturating_add(chunk_size);
            if offset.saturating_add(total_len) > data.len() {
                break;
            }

            if chunk_type == 1 && total_len >= 180 {
                let (raw_tail_start, raw_tail_end) = if total_len >= 208 && offset + 208 <= data.len() {
                    (
                        read_i32(&data, offset + 200, big_endian),
                        read_i32(&data, offset + 204, big_endian),
                    )
                } else {
                    (0, 0)
                };
                raw_zones.push(RawExsZone {
                    flags: data[offset + 84],
                    root_key: data[offset + 85].min(127),
                    fine_tune_cents: (data[offset + 86] as i8) as i32,
                    coarse_tune_semitones: (data[offset + 164] as i8) as i32,
                    pan: data[offset + 87] as i8,
                    vol_db: (data[offset + 88] as i8) as f32,
                    key_low: data[offset + 90].min(127),
                    key_high: data[offset + 91].min(127),
                    vel_low: data[offset + 93].min(127),
                    vel_high: data[offset + 94].min(127),
                    raw_sample_start: read_i32(&data, offset + 96, big_endian),
                    raw_sample_end: read_i32(&data, offset + 100, big_endian),
                    raw_loop_start: read_i32(&data, offset + 104, big_endian),
                    raw_loop_end: read_i32(&data, offset + 108, big_endian),
                    raw_tail_start,
                    raw_tail_end,
                    group_index: read_i32(&data, offset + 172, big_endian),
                    sample_index: read_i32(&data, offset + 176, big_endian),
                });
            } else if chunk_type == 2 && total_len >= 176 {
                let idx = parsed_groups.len();
                let name = read_latin1_cstring(&data[offset + 20..offset + 84]);
                parsed_groups.push(ExsGroup {
                    index: idx,
                    name,
                    volume_db: data[offset + 84] as i8,
                    velocity_low: data[offset + 89].min(127),
                    velocity_high: data[offset + 90].min(127),
                    release_trigger: (data[offset + 157] & 0x01) != 0,
                    select_by: data[offset + 168],
                    select_control_number: data[offset + 169],
                    select_range_low: data[offset + 170],
                    key_low: data[offset + 172].min(127),
                });
            } else if chunk_type == 3 {
                let name = read_latin1_cstring(&data[offset + 20..offset + 84]);
                let folder_path = if total_len >= 164 + 256 {
                    read_latin1_cstring(&data[offset + 164..offset + 420])
                } else {
                    String::new()
                };
                let file_name = if total_len >= 420 + 256 {
                    let s = read_latin1_cstring(&data[offset + 420..offset + 676]);
                    if s.is_empty() { name } else { s }
                } else {
                    name
                };
                parsed_samples.push(ExsSampleRef {
                    folder_path,
                    file_name,
                });
            }

            offset += total_len;
        }

        if raw_zones.is_empty() {
            return Err(AudioError::SoundBankParseError {
                path: entry.path.clone(),
                format: "EXS24".to_string(),
                reason: "EXS24 archive contains 0 zone (SOZE) chunks".to_string(),
                action_hint: None,
            });
        }

        let loaded_samples = load_referenced_samples(
            entry,
            exs_path,
            &raw_zones,
            &parsed_samples,
            mlock_samples,
        )?;

        let mut sampler_zones = Vec::with_capacity(raw_zones.len());
        let mut zone_group_indices = Vec::with_capacity(raw_zones.len());
        let mut zone_is_pedal = Vec::with_capacity(raw_zones.len());

        for rz in &raw_zones {
            let slot_idx = if loaded_samples.consolidated {
                0usize
            } else if rz.sample_index >= 0 {
                *loaded_samples
                    .sample_idx_to_slot
                    .get(&(rz.sample_index as usize))
                    .unwrap_or(&0)
            } else {
                0usize
            };

            let (backing, sample_sr) = &loaded_samples.slots[slot_idx];
            let bank_frames = backing.total_frames();
            if bank_frames <= 1 {
                continue;
            }

            let sample_start = (rz.raw_sample_start.max(0) as usize).min(bank_frames - 1);
            let sample_end = if rz.raw_sample_end > rz.raw_sample_start {
                (rz.raw_sample_end as usize).min(bank_frames).max(sample_start + 1)
            } else {
                bank_frames
            };

            let (tail_start, tail_end) = if rz.raw_tail_start >= 0
                && rz.raw_tail_end > rz.raw_tail_start
                && (rz.raw_tail_end as usize) <= bank_frames
            {
                (rz.raw_tail_start as usize, rz.raw_tail_end as usize)
            } else {
                (0, 0)
            };

            let head_frames = sample_end - sample_start;
            let tail_frames = tail_end.saturating_sub(tail_start);
            let total_frames = head_frames + tail_frames;

            let grp = (rz.group_index >= 0)
                .then(|| parsed_groups.get(rz.group_index as usize))
                .flatten();
            let group_vol_db = grp.map(|g| g.volume_db as f32).unwrap_or(0.0);
            let is_pedal = profile == SamplerProfile::ConcertGrand
                && grp
                    .map(|g| g.is_pedal_resonance())
                    .unwrap_or(rz.group_index >= 16);
            let is_no_damper = profile == SamplerProfile::ConcertGrand
                && (rz.key_low >= 92 || grp.is_some_and(|g| g.is_no_damper_register()));

            let linear_gain = 10.0_f32.powf((rz.vol_db + group_vol_db) / 20.0);
            let pan = (rz.pan as f32 / 64.0).clamp(-1.0, 1.0);

            let (loop_enabled, virtual_loop_start, virtual_loop_end) = detect_exs_loop(
                profile,
                rz.flags,
                rz.raw_loop_start,
                rz.raw_loop_end,
                sample_start,
                sample_end,
                head_frames,
                tail_start,
                tail_end,
                tail_frames,
            );

            let key_low = rz.key_low;
            let key_high = rz.key_high.max(key_low);
            let vel_low = rz.vel_low;
            let vel_high = rz.vel_high.max(vel_low);

            sampler_zones.push(SamplerZone {
                sample_bank_index: slot_idx,
                sample_rate: *sample_sr,
                root_key: rz.root_key as i32,
                key_low,
                key_high,
                vel_low,
                vel_high,
                fine_tune_cents: rz.fine_tune_cents,
                coarse_tune_semitones: rz.coarse_tune_semitones,
                pitch_keytrack: 1.0,
                pan,
                linear_gain,
                amp_veltrack: 1.0,
                attack_sec: 0.0,
                release_sec: 0.22,
                sample_start,
                head_frames,
                tail_start,
                total_frames,
                loop_enabled,
                virtual_loop_start,
                virtual_loop_end,
                is_no_damper,
            });
            zone_group_indices.push(rz.group_index);
            zone_is_pedal.push(is_pedal);
        }

        if sampler_zones.is_empty() {
            return Err(AudioError::SoundBankParseError {
                path: entry.path.clone(),
                format: "EXS24".to_string(),
                reason: "no playable sample zones could be mapped to loaded PCM".to_string(),
                action_hint: None,
            });
        }

        let (dry_tables, pedal_table) = build_lookup_tables(
            profile,
            &sampler_zones,
            &zone_group_indices,
            &zone_is_pedal,
            &parsed_groups,
        );

        let banks: Vec<Arc<SampleBacking>> = loaded_samples
            .slots
            .into_iter()
            .map(|(b, _)| b)
            .collect();

        Ok(Self {
            kernel: PolyphonicSamplerKernel::new(profile, sample_rate, banks, sampler_zones),
            dry_tables,
            pedal_table,
            round_robin_counter: 0,
        })
    }

    #[inline(always)]
    fn velocity_layer_index(velocity: u8) -> usize {
        if velocity <= 39 {
            0
        } else if velocity <= 59 {
            1
        } else if velocity <= 89 {
            2
        } else {
            3
        }
    }
}

impl InstrumentBank for Exs24Bank {
    fn note_on(&mut self, channel: u8, midi: u8, velocity: u8) {
        let key = midi.min(127);
        let vel = velocity.min(127);
        if vel == 0 {
            self.note_off(channel, key, 64);
            return;
        }

        self.round_robin_counter = self.round_robin_counter.wrapping_add(1);
        let layer = Self::velocity_layer_index(vel);
        let slot_idx = layer * 128 + key as usize;

        let rr_count = self.dry_tables.len().max(1);
        let rr_idx = self.round_robin_counter % rr_count;
        let dry_zone = self.dry_tables.get(rr_idx).and_then(|t| t[slot_idx]);
        let pedal_zone = if self.kernel.profile == SamplerProfile::ConcertGrand {
            self.pedal_table[slot_idx]
        } else {
            None
        };

        let sustain = self.kernel.sustain_value();
        if self.kernel.profile != SamplerProfile::ConcertGrand || sustain <= 0.35 || pedal_zone.is_none() {
            if let Some(z_idx) = dry_zone {
                self.kernel.trigger_zone(z_idx, channel, key, vel, 1.0);
            }
        } else if sustain >= 0.80 || dry_zone.is_none() {
            if let Some(p_idx) = pedal_zone {
                self.kernel.trigger_zone(p_idx, channel, key, vel, 1.0);
            }
        } else if let (Some(d_idx), Some(p_idx)) = (dry_zone, pedal_zone) {
            let mix = ((sustain - 0.35) / 0.45).clamp(0.0, 1.0);
            let angle = mix * std::f32::consts::FRAC_PI_2;
            self.kernel.trigger_zone(d_idx, channel, key, vel, angle.cos());
            self.kernel.trigger_zone(p_idx, channel, key, vel, angle.sin());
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

fn detect_profile(instrument: &str, name: &str) -> SamplerProfile {
    let inst_lower = instrument.to_ascii_lowercase();
    let name_lower = name.to_ascii_lowercase();
    if inst_lower.contains("piano") || name_lower.contains("grand") {
        SamplerProfile::ConcertGrand
    } else if inst_lower.contains("erhu") || name_lower.contains("erhu") {
        SamplerProfile::Erhu
    } else if inst_lower.contains("guzheng")
        || name_lower.contains("guzheng")
        || inst_lower.contains("koto")
        || name_lower.contains("koto")
    {
        SamplerProfile::Guzheng
    } else {
        SamplerProfile::Standard
    }
}

#[allow(clippy::too_many_arguments)]
fn detect_exs_loop(
    profile: SamplerProfile,
    flags: u8,
    raw_loop_start: i32,
    raw_loop_end: i32,
    sample_start: usize,
    sample_end: usize,
    head_frames: usize,
    tail_start: usize,
    tail_end: usize,
    tail_frames: usize,
) -> (bool, usize, usize) {
    if raw_loop_start < 0 || raw_loop_end <= raw_loop_start {
        return (false, 0, 0);
    }
    let ls = raw_loop_start as usize;
    let le = raw_loop_end as usize;

    if profile == SamplerProfile::Erhu {
        if tail_frames > 512 && ls >= tail_start && le > ls + 512 && le <= tail_end {
            return (
                true,
                head_frames + (ls - tail_start),
                head_frames + (le - tail_start),
            );
        }
        return (false, 0, 0);
    }

    if profile != SamplerProfile::ConcertGrand
        && profile != SamplerProfile::Guzheng
        && (flags & 0x01) != 0
    {
        if tail_frames > 512 && ls >= tail_start && le > ls + 512 && le <= tail_end {
            return (
                true,
                head_frames + (ls - tail_start),
                head_frames + (le - tail_start),
            );
        }
        if ls >= sample_start && le > ls + 512 && le <= sample_end {
            return (true, ls - sample_start, le - sample_start);
        }
    }

    (false, 0, 0)
}

fn build_lookup_tables(
    profile: SamplerProfile,
    zones: &[SamplerZone],
    zone_group_indices: &[i32],
    zone_is_pedal: &[bool],
    groups: &[ExsGroup],
) -> (Vec<Vec<Option<usize>>>, Vec<Option<usize>>) {
    const VEL_SAMPLE_POINTS: [u8; 4] = [18, 50, 82, 115];
    let mut pedal_table = vec![None; 4 * 128];
    let mut dry_tables = Vec::new();

    match profile {
        SamplerProfile::ConcertGrand => {
            let mut dry = vec![None; 4 * 128];
            for (layer, &rep_vel) in VEL_SAMPLE_POINTS.iter().enumerate() {
                for note in 0u8..128 {
                    for (z_idx, z) in zones.iter().enumerate() {
                        if zone_is_pedal[z_idx] || note < z.key_low || note > z.key_high {
                            continue;
                        }
                        let g_idx = zone_group_indices[z_idx];
                        if g_idx >= 0
                            && let Some(g) = groups.get(g_idx as usize)
                            && rep_vel >= g.velocity_low
                            && rep_vel <= g.velocity_high
                        {
                            dry[layer * 128 + note as usize] = Some(z_idx);
                            break;
                        }
                    }
                    for (z_idx, z) in zones.iter().enumerate() {
                        if !zone_is_pedal[z_idx] || note < z.key_low || note > z.key_high {
                            continue;
                        }
                        let g_idx = zone_group_indices[z_idx];
                        if g_idx >= 0
                            && let Some(g) = groups.get(g_idx as usize)
                            && rep_vel >= g.velocity_low
                            && rep_vel <= g.velocity_high
                        {
                            pedal_table[layer * 128 + note as usize] = Some(z_idx);
                            break;
                        }
                    }
                }
            }
            dry_tables.push(dry);
        }
        SamplerProfile::Erhu => {
            let preferred = [
                "Sus GB Up rr1",
                "Sus GB Up rr2",
                "Sus GB Down rr1",
                "Sus GB Down rr2",
            ];
            let mut group_sets = collect_named_group_sets(groups, &preferred);
            if group_sets.is_empty() {
                let sus: HashSet<i32> = groups
                    .iter()
                    .filter(|g| g.name.to_ascii_lowercase().contains("sus"))
                    .map(|g| g.index as i32)
                    .collect();
                group_sets.push(if sus.is_empty() {
                    groups.iter().map(|g| g.index as i32).collect()
                } else {
                    sus
                });
            }
            for allowed in group_sets {
                dry_tables.push(build_zone_lookup_table(
                    zones,
                    zone_group_indices,
                    groups,
                    &allowed,
                    &VEL_SAMPLE_POINTS,
                ));
            }
        }
        SamplerProfile::Guzheng => {
            let preferred = [
                "Main Picks [rr1]",
                "Main Picks [rr2]",
                "Main Notes Picked",
                "Main Notes Plucked",
            ];
            let mut group_sets = collect_named_group_sets(groups, &preferred);
            if group_sets.is_empty() {
                let main: HashSet<i32> = groups
                    .iter()
                    .filter(|g| g.name.to_ascii_lowercase().contains("main"))
                    .map(|g| g.index as i32)
                    .collect();
                group_sets.push(if main.is_empty() {
                    groups.iter().map(|g| g.index as i32).collect()
                } else {
                    main
                });
            }
            for allowed in group_sets {
                dry_tables.push(build_zone_lookup_table(
                    zones,
                    zone_group_indices,
                    groups,
                    &allowed,
                    &VEL_SAMPLE_POINTS,
                ));
            }
        }
        SamplerProfile::Standard => {
            if groups.is_empty() {
                let allowed: HashSet<i32> = zone_group_indices.iter().copied().collect();
                dry_tables.push(build_zone_lookup_table(
                    zones,
                    zone_group_indices,
                    groups,
                    &allowed,
                    &VEL_SAMPLE_POINTS,
                ));
            } else {
                // Exclude key-release / note-off FX groups so note-on lookups play primary voices.
                let non_release: Vec<&ExsGroup> = groups
                    .iter()
                    .filter(|g| !g.release_trigger && !g.name.to_ascii_lowercase().contains("note off"))
                    .collect();
                let pool: Vec<&ExsGroup> = if non_release.is_empty() {
                    groups.iter().collect()
                } else {
                    non_release
                };

                // Prefer open round-robin pairs when present (e.g. plucked traditional instruments).
                let open_rr = collect_named_group_sets(groups, &["GB Open rr1", "GB Open rr2"]);
                if !open_rr.is_empty() {
                    for allowed in open_rr {
                        dry_tables.push(build_zone_lookup_table(
                            zones,
                            zone_group_indices,
                            groups,
                            &allowed,
                            &VEL_SAMPLE_POINTS,
                        ));
                    }
                } else {
                    // When articulation groups are controller-switched (select_by 5 or 6),
                    // prefer the baseline articulation (select_range_low == 0) over staccato/mute layers.
                    let has_ctrl_switch = pool.iter().any(|g| {
                        matches!(g.select_by, 5 | 6) && g.select_range_low > 0
                    });
                    let allowed: HashSet<i32> = if has_ctrl_switch {
                        let base: HashSet<i32> = pool
                            .iter()
                            .filter(|g| g.select_range_low == 0)
                            .map(|g| g.index as i32)
                            .collect();
                        if base.is_empty() {
                            pool.iter().map(|g| g.index as i32).collect()
                        } else {
                            base
                        }
                    } else {
                        pool.iter().map(|g| g.index as i32).collect()
                    };
                    dry_tables.push(build_zone_lookup_table(
                        zones,
                        zone_group_indices,
                        groups,
                        &allowed,
                        &VEL_SAMPLE_POINTS,
                    ));
                }
            }
        }
    }

    if dry_tables.is_empty() {
        dry_tables.push(vec![None; 4 * 128]);
    }
    (dry_tables, pedal_table)
}

fn collect_named_group_sets(groups: &[ExsGroup], preferred_names: &[&str]) -> Vec<HashSet<i32>> {
    preferred_names
        .iter()
        .filter_map(|target| {
            let matched: HashSet<i32> = groups
                .iter()
                .filter(|g| g.name.eq_ignore_ascii_case(target))
                .map(|g| g.index as i32)
                .collect();
            if matched.is_empty() {
                None
            } else {
                Some(matched)
            }
        })
        .collect()
}

fn build_zone_lookup_table(
    zones: &[SamplerZone],
    zone_group_indices: &[i32],
    groups: &[ExsGroup],
    allowed_groups: &HashSet<i32>,
    vel_sample_points: &[u8; 4],
) -> Vec<Option<usize>> {
    let mut table = vec![None; 4 * 128];
    let candidates: Vec<usize> = zones
        .iter()
        .enumerate()
        .filter(|(idx, z)| {
            z.total_frames > 16
                && (allowed_groups.is_empty() || allowed_groups.contains(&zone_group_indices[*idx]))
        })
        .map(|(idx, _)| idx)
        .collect();

    if candidates.is_empty() {
        return table;
    }

    for (layer, &rep_vel) in vel_sample_points.iter().enumerate() {
        for note in 0u8..128 {
            let mut chosen: Option<usize> = None;
            let mut best_score = i64::MAX;

            for &z_idx in &candidates {
                let z = &zones[z_idx];
                if note < z.key_low || note > z.key_high {
                    continue;
                }
                let g_idx = zone_group_indices[z_idx];
                if g_idx >= 0
                    && let Some(g) = groups.get(g_idx as usize)
                    && (rep_vel < g.velocity_low || rep_vel > g.velocity_high)
                {
                    continue;
                }
                if rep_vel < z.vel_low || rep_vel > z.vel_high {
                    continue;
                }
                let span = (z.key_high - z.key_low) as i64;
                let root_dist = (note as i64 - z.root_key as i64).abs();
                let score = root_dist * 256 + span;
                if score < best_score {
                    best_score = score;
                    chosen = Some(z_idx);
                }
            }

            if chosen.is_none() {
                let mut best_dist = i64::MAX;
                for &z_idx in &candidates {
                    let z = &zones[z_idx];
                    let key_dist = if note < z.key_low {
                        (z.key_low - note) as i64
                    } else if note > z.key_high {
                        (note - z.key_high) as i64
                    } else {
                        0
                    };
                    let vel_mid = ((z.vel_low as i64) + (z.vel_high as i64)) / 2;
                    let vel_dist = (rep_vel as i64 - vel_mid).abs();
                    let root_dist = (note as i64 - z.root_key as i64).abs();
                    let score = key_dist * 4096 + root_dist * 64 + vel_dist;
                    if score < best_dist {
                        best_dist = score;
                        chosen = Some(z_idx);
                    }
                }
            }

            table[layer * 128 + note as usize] = chosen;
        }
    }

    table
}

struct LoadedExsSamples {
    consolidated: bool,
    slots: Vec<(Arc<SampleBacking>, f64)>,
    sample_idx_to_slot: HashMap<usize, usize>,
}

fn load_referenced_samples(
    entry: &SoundBankEntry,
    exs_path: &Path,
    raw_zones: &[RawExsZone],
    sample_refs: &[ExsSampleRef],
    mlock_samples: bool,
) -> Result<LoadedExsSamples, AudioError> {
    let exs_dir = exs_path.parent().unwrap_or_else(|| Path::new("."));
    let exs_stem = exs_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let ancestor_roots = discover_exs_search_roots(exs_path, exs_stem);

    if let Some(sp) = entry
        .sample_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let raw_sp = Path::new(sp);
        let sample_path = if raw_sp.exists() {
            raw_sp.to_path_buf()
        } else if raw_sp.is_relative() && exs_dir.join(raw_sp).exists() {
            exs_dir.join(raw_sp)
        } else {
            return Err(AudioError::SoundBankMissing {
                path: sp.to_string(),
                reason: "configured EXS24 sample_path does not exist".to_string(),
                action_hint: Some("Check soundbanks[].sample_path in config.toml.".to_string()),
            });
        };

        if sample_path.is_file() {
            let (backing, sr) = load_single_sample_file(&sample_path, mlock_samples)?;
            if sample_refs.len() > 1
                && let Some(sp_parent) = sample_path.parent()
            {
                let mut extra_roots = vec![sp_parent.to_path_buf()];
                extra_roots.extend(ancestor_roots.iter().cloned());
                let mut preloaded = HashMap::new();
                preloaded.insert(sample_path.clone(), (Arc::clone(&backing), sr));
                if let Some(sp_name) = sample_path.file_name().and_then(|n| n.to_str())
                    && let Ok(multi) = try_load_directory_samples_with_preloaded(
                        entry,
                        exs_stem,
                        raw_zones,
                        sample_refs,
                        &extra_roots,
                        mlock_samples,
                        Some((sp_name, &preloaded)),
                    )
                {
                    return Ok(multi);
                }
            }
            return Ok(LoadedExsSamples {
                consolidated: true,
                slots: vec![(backing, sr)],
                sample_idx_to_slot: HashMap::new(),
            });
        }
        if sample_path.is_dir() {
            let mut roots = vec![sample_path];
            roots.extend(ancestor_roots);
            return load_directory_samples(
                entry,
                exs_stem,
                raw_zones,
                sample_refs,
                &roots,
                mlock_samples,
            );
        }
    }

    // No explicit sample_path configured: resolve single consolidated or multi-sample directories
    // dynamically relative to `exs_path` and its ancestors.
    if sample_refs.len() == 1 {
        let sref = &sample_refs[0];
        let mut index_cache: Option<HashMap<String, PathBuf>> = None;
        if let Some(found) = resolve_sample_candidate_roots(&ancestor_roots, exs_stem, sref, &mut index_cache) {
            let (backing, sr) = load_single_sample_file(&found, mlock_samples)?;
            return Ok(LoadedExsSamples {
                consolidated: true,
                slots: vec![(backing, sr)],
                sample_idx_to_slot: HashMap::new(),
            });
        }
        return Err(AudioError::SoundBankMissing {
            path: sref.file_name.clone(),
            reason: format!(
                "missing consolidated sample '{}' referenced by {}",
                sref.file_name, entry.path
            ),
            action_hint: Some(
                "Specify soundbanks[].sample_path pointing to the CAF/WAV file or sample directory."
                    .to_string(),
            ),
        });
    }

    load_directory_samples(
        entry,
        exs_stem,
        raw_zones,
        sample_refs,
        &ancestor_roots,
        mlock_samples,
    )
}

type PreloadedSampleMap = HashMap<PathBuf, (Arc<SampleBacking>, f64)>;

fn load_directory_samples(
    entry: &SoundBankEntry,
    exs_stem: &str,
    raw_zones: &[RawExsZone],
    sample_refs: &[ExsSampleRef],
    search_roots: &[PathBuf],
    mlock_samples: bool,
) -> Result<LoadedExsSamples, AudioError> {
    try_load_directory_samples_with_preloaded(
        entry,
        exs_stem,
        raw_zones,
        sample_refs,
        search_roots,
        mlock_samples,
        None,
    )
}

fn try_load_directory_samples_with_preloaded(
    entry: &SoundBankEntry,
    exs_stem: &str,
    raw_zones: &[RawExsZone],
    sample_refs: &[ExsSampleRef],
    search_roots: &[PathBuf],
    mlock_samples: bool,
    preloaded_hint: Option<(&str, &PreloadedSampleMap)>,
) -> Result<LoadedExsSamples, AudioError> {
    if sample_refs.is_empty() {
        return Err(AudioError::SoundBankParseError {
            path: entry.path.clone(),
            format: "EXS24".to_string(),
            reason: "EXS24 contains no sample (SMPL) chunks and no sample_path was configured"
                .to_string(),
            action_hint: Some(
                "Set soundbanks[].sample_path to the CAF file or sample directory.".to_string(),
            ),
        });
    }

    let needed_indices: HashSet<usize> = raw_zones
        .iter()
        .filter_map(|z| (z.sample_index >= 0).then_some(z.sample_index as usize))
        .collect();

    let mut path_cache: HashMap<PathBuf, usize> = HashMap::new();
    let mut slots: Vec<(Arc<SampleBacking>, f64)> = Vec::new();
    let mut sample_idx_to_slot = HashMap::new();
    let mut filename_index_cache: Option<HashMap<String, PathBuf>> = None;

    for idx in needed_indices {
        let Some(sref) = sample_refs.get(idx) else {
            return Err(AudioError::SoundBankParseError {
                path: entry.path.clone(),
                format: "EXS24".to_string(),
                reason: format!("zone references missing SMPL index {idx}"),
                action_hint: None,
            });
        };

        if let Some((hint_name, preloaded_map)) = preloaded_hint
            && sref.file_name.trim() == hint_name
            && let Some((pre_path, (backing, sr))) = preloaded_map.iter().next()
        {
            let slot = if let Some(&existing) = path_cache.get(pre_path) {
                existing
            } else {
                let slot_idx = slots.len();
                slots.push((Arc::clone(backing), *sr));
                path_cache.insert(pre_path.clone(), slot_idx);
                slot_idx
            };
            sample_idx_to_slot.insert(idx, slot);
            continue;
        }

        let found = resolve_sample_candidate_roots(
            search_roots,
            exs_stem,
            sref,
            &mut filename_index_cache,
        )
        .ok_or_else(|| AudioError::SoundBankMissing {
            path: sref.file_name.clone(),
            reason: format!(
                "sample '{}' referenced by '{}' could not be located",
                sref.file_name, entry.path
            ),
            action_hint: Some(
                "Set soundbanks[].sample_path to the directory containing the instrument samples."
                    .to_string(),
            ),
        })?;

        let slot = if let Some(&existing) = path_cache.get(&found) {
            existing
        } else {
            let loaded = load_single_sample_file(&found, mlock_samples)?;
            let slot_idx = slots.len();
            slots.push(loaded);
            path_cache.insert(found, slot_idx);
            slot_idx
        };
        sample_idx_to_slot.insert(idx, slot);
    }

    if slots.is_empty() {
        return Err(AudioError::SoundBankParseError {
            path: entry.path.clone(),
            format: "EXS24".to_string(),
            reason: "failed to resolve any sample files for EXS24 zones".to_string(),
            action_hint: None,
        });
    }

    Ok(LoadedExsSamples {
        consolidated: false,
        slots,
        sample_idx_to_slot,
    })
}

/// Discovers portable candidate sample root directories purely relative to `exs_path` and its ancestors.
fn discover_exs_search_roots(exs_path: &Path, exs_stem: &str) -> Vec<PathBuf> {
    let exs_dir = exs_path.parent().unwrap_or_else(|| Path::new("."));
    let mut roots = Vec::new();
    let mut seen = HashSet::new();

    let mut push_if_dir = |candidate: PathBuf| {
        if candidate.is_dir() && seen.insert(candidate.clone()) {
            roots.push(candidate);
        }
    };

    push_if_dir(exs_dir.to_path_buf());
    if !exs_stem.is_empty() {
        push_if_dir(exs_dir.join(exs_stem));
        let trimmed = exs_stem.trim_end_matches('+').trim();
        if !trimmed.is_empty() && trimmed != exs_stem {
            push_if_dir(exs_dir.join(trimmed));
        }
    }
    push_if_dir(exs_dir.join("Samples"));

    // Walk ancestor directories relative to `exs_path` (never hardcoded OS paths) looking for
    // standard EXS sample container folders alongside or above `Sampler Instruments`.
    const CONTAINER_CANDIDATES: &[&str] = &[
        "EXS Factory Samples",
        "Sampler Files",
        "Samples",
        "Logic/EXS Factory Samples",
        "GarageBand/Instrument Library/Sampler/Sampler Files",
        "Instrument Library/Sampler/Sampler Files",
        "Sampler/Sampler Files",
    ];

    for anc in exs_dir.ancestors().take(6) {
        if anc.as_os_str().is_empty() || anc.parent().is_none() {
            // Do not blindly treat filesystem root `/` as a search root.
            continue;
        }
        for rel in CONTAINER_CANDIDATES {
            push_if_dir(anc.join(rel));
        }
    }

    roots
}

/// Extracts portable relative subfolder candidates from the EXS24 `SMPL` chunk's `folder_path` field.
fn extract_exs_relative_subpaths(folder_path: &str) -> Vec<PathBuf> {
    let normalized = folder_path.trim().replace('\\', "/");
    if normalized.is_empty() {
        return Vec::new();
    }

    let components: Vec<&str> = normalized
        .split('/')
        .map(str::trim)
        .filter(|c| !c.is_empty() && *c != ".")
        .collect();
    if components.is_empty() {
        return Vec::new();
    }

    let mut subpaths = Vec::new();
    let mut seen = HashSet::new();
    let mut push_rel = |slice: &[&str]| {
        if slice.is_empty() {
            return;
        }
        let mut p = PathBuf::new();
        for seg in slice {
            p.push(seg);
        }
        if seen.insert(p.clone()) {
            subpaths.push(p);
        }
    };

    const MARKERS: &[&str] = &[
        "exs factory samples",
        "sampler files",
        "samples",
        "audio files",
    ];
    for (idx, comp) in components.iter().enumerate() {
        let lower = comp.to_ascii_lowercase();
        if MARKERS.iter().any(|m| *m == lower) && idx + 1 < components.len() {
            push_rel(&components[idx + 1..]);
        }
    }

    if components.len() >= 2 {
        push_rel(&components[components.len() - 2..]);
    }
    push_rel(&components[components.len() - 1..]);

    subpaths
}

fn resolve_sample_candidate_roots(
    roots: &[PathBuf],
    exs_stem: &str,
    sref: &ExsSampleRef,
    filename_index_cache: &mut Option<HashMap<String, PathBuf>>,
) -> Option<PathBuf> {
    let file_name = sref.file_name.trim();
    if file_name.is_empty() {
        return None;
    }

    let rel_subpaths = extract_exs_relative_subpaths(&sref.folder_path);

    // 1. O(1) direct candidate checks under ancestor-discovered sample roots.
    for root in roots {
        for rel in &rel_subpaths {
            let cand = root.join(rel).join(file_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
        let direct = root.join(file_name);
        if direct.is_file() {
            return Some(direct);
        }
        if !exs_stem.is_empty() {
            let by_stem = root.join(exs_stem).join(file_name);
            if by_stem.is_file() {
                return Some(by_stem);
            }
            let trimmed = exs_stem.trim_end_matches('+').trim();
            if !trimmed.is_empty() {
                let by_trimmed = root.join(trimmed).join(file_name);
                if by_trimmed.is_file() {
                    return Some(by_trimmed);
                }
            }
        }
    }

    // 2. Single-pass lazy filename index across discovered sample directories (depth <= 4).
    let index = filename_index_cache.get_or_insert_with(|| build_filename_index(roots, 4));
    if let Some(found) = index.get(file_name) {
        return Some(found.clone());
    }

    // 3. Fallback to the exact folder_path embedded inside the EXS24 SMPL chunk metadata.
    let folder = sref.folder_path.trim();
    if !folder.is_empty() {
        let embedded = Path::new(folder).join(file_name);
        if embedded.is_file() {
            return Some(embedded);
        }
    }
    None
}

fn build_filename_index(roots: &[PathBuf], max_depth: usize) -> HashMap<String, PathBuf> {
    let mut index = HashMap::new();
    for root in roots {
        if root.is_dir() {
            index_dir_recursive(root, max_depth, &mut index);
        }
    }
    index
}

fn index_dir_recursive(dir: &Path, depth_left: usize, index: &mut HashMap<String, PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                index.entry(name.to_string()).or_insert(p);
            }
        } else if depth_left > 1 && p.is_dir() {
            index_dir_recursive(&p, depth_left - 1, index);
        }
    }
}

fn load_single_sample_file(
    path: &Path,
    mlock_samples: bool,
) -> Result<(Arc<SampleBacking>, f64), AudioError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "caf" || has_caf_magic(path) {
        return load_caf_file(path, mlock_samples);
    }

    let decoded = decode_audio_file(path, "EXS24")?;
    let sr = decoded.sample_rate as f64;
    let backing = Arc::new(SampleBacking::from_owned_i16(
        decoded.samples_i16,
        decoded.channels,
        mlock_samples,
    ));
    Ok((backing, sr))
}

fn has_caf_magic(path: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0u8; 4];
    File::open(path)
        .and_then(|mut f| f.read_exact(&mut magic))
        .is_ok()
        && &magic == b"caff"
}

fn load_caf_file(
    path: &Path,
    mlock_samples: bool,
) -> Result<(Arc<SampleBacking>, f64), AudioError> {
    let file = File::open(path).map_err(|e| AudioError::SoundBankMissing {
        path: path.display().to_string(),
        reason: format!("unable to open CAF file: {e}"),
        action_hint: None,
    })?;

    let meta = file.metadata().map_err(|e| AudioError::SoundBankParseError {
        path: path.display().to_string(),
        format: "CAF".to_string(),
        reason: format!("failed to stat CAF file: {e}"),
        action_hint: None,
    })?;
    let file_len = meta.len() as usize;
    if file_len < 64 {
        return Err(AudioError::SoundBankParseError {
            path: path.display().to_string(),
            format: "CAF".to_string(),
            reason: "CAF file is smaller than minimum header size".to_string(),
            action_hint: None,
        });
    }

    use std::io::{Read, Seek, SeekFrom};
    let mut reader = File::open(path).map_err(|e| AudioError::SoundBankMissing {
        path: path.display().to_string(),
        reason: format!("unable to open CAF header reader: {e}"),
        action_hint: None,
    })?;

    let mut hdr = [0u8; 8];
    reader
        .read_exact(&mut hdr)
        .map_err(|e| AudioError::SoundBankParseError {
            path: path.display().to_string(),
            format: "CAF".to_string(),
            reason: format!("failed reading CAF header: {e}"),
            action_hint: None,
        })?;
    if &hdr[0..4] != b"caff" {
        return Err(AudioError::SoundBankParseError {
            path: path.display().to_string(),
            format: "CAF".to_string(),
            reason: "missing 'caff' magic bytes".to_string(),
            action_hint: None,
        });
    }

    let mut parsed_sr = 44_100.0_f64;
    let mut parsed_fmt = *b"lpcm";
    let mut parsed_flags = 0u32;
    let mut parsed_bpp = 4u32;
    let mut parsed_channels = 2u32;
    let mut parsed_bits = 16u32;
    let mut data_offset: Option<usize> = None;
    let mut data_bytes: usize = 0;

    let mut cursor = 8usize;
    while cursor + 12 <= file_len {
        reader
            .seek(SeekFrom::Start(cursor as u64))
            .map_err(|e| AudioError::SoundBankParseError {
                path: path.display().to_string(),
                format: "CAF".to_string(),
                reason: format!("CAF seek error: {e}"),
                action_hint: None,
            })?;
        let mut ch_hdr = [0u8; 12];
        if reader.read_exact(&mut ch_hdr).is_err() {
            break;
        }
        let fourcc = [ch_hdr[0], ch_hdr[1], ch_hdr[2], ch_hdr[3]];
        let raw_chunk_size = i64::from_be_bytes(ch_hdr[4..12].try_into().unwrap());
        let body_offset = cursor + 12;

        if &fourcc == b"desc" && raw_chunk_size >= 32 && body_offset + 32 <= file_len {
            let mut desc = [0u8; 32];
            reader
                .read_exact(&mut desc)
                .map_err(|e| AudioError::SoundBankParseError {
                    path: path.display().to_string(),
                    format: "CAF".to_string(),
                    reason: format!("failed reading CAF desc chunk: {e}"),
                    action_hint: None,
                })?;
            parsed_sr = f64::from_be_bytes(desc[0..8].try_into().unwrap());
            parsed_fmt = [desc[8], desc[9], desc[10], desc[11]];
            parsed_flags = u32::from_be_bytes(desc[12..16].try_into().unwrap());
            parsed_bpp = u32::from_be_bytes(desc[16..20].try_into().unwrap());
            parsed_channels = u32::from_be_bytes(desc[24..28].try_into().unwrap());
            parsed_bits = u32::from_be_bytes(desc[28..32].try_into().unwrap());
        } else if &fourcc == b"data" {
            let audio_start = body_offset + 4;
            let len = if raw_chunk_size < 0 {
                file_len.saturating_sub(audio_start)
            } else {
                (raw_chunk_size as usize)
                    .saturating_sub(4)
                    .min(file_len.saturating_sub(audio_start))
            };
            data_offset = Some(audio_start);
            data_bytes = len;
            break;
        }

        if raw_chunk_size < 0 {
            break;
        }
        cursor = body_offset.saturating_add(raw_chunk_size as usize);
    }

    let is_little_endian = (parsed_flags & 0x2) != 0;
    let is_float = (parsed_flags & 0x1) != 0;

    if &parsed_fmt == b"lpcm"
        && let Some(off) = data_offset
        && data_bytes > 0
        && (parsed_channels == 1 || parsed_channels == 2)
    {
        if !is_float && parsed_bits == 16 && parsed_bpp == parsed_channels * 2 {
            let backing = SampleBacking::from_mmap_lpcm(
                file,
                path,
                off,
                data_bytes,
                parsed_channels as u16,
                is_little_endian,
                mlock_samples,
            )?;
            return Ok((Arc::new(backing), parsed_sr));
        }

        if let Some(decoded) = decode_lpcm_caf_to_i16(
            path,
            off,
            data_bytes,
            parsed_channels as u16,
            parsed_bits,
            parsed_bpp,
            is_float,
            is_little_endian,
        )? {
            let backing = SampleBacking::from_owned_i16(
                decoded,
                parsed_channels as u16,
                mlock_samples,
            );
            return Ok((Arc::new(backing), parsed_sr));
        }
    }

    // Compressed CAF path (`aac `, `alac`, `ima4`, etc.)
    #[cfg(target_os = "macos")]
    {
        if let Ok((samples, ch, actual_sr)) =
            crate::soundbank::sampler_core::decode_audio_with_audiotoolbox(path, parsed_sr)
        {
            let backing = SampleBacking::from_owned_i16(samples, ch, mlock_samples);
            return Ok((Arc::new(backing), actual_sr));
        }
    }

    let codec_name = String::from_utf8_lossy(&parsed_fmt).to_string();
    Err(AudioError::SoundBankParseError {
        path: path.display().to_string(),
        format: "CAF".to_string(),
        reason: format!(
            "unsupported CAF codec '{codec_name}' (bits={parsed_bits}, channels={parsed_channels})"
        ),
        action_hint: Some(
            "Use uncompressed LPCM CAF, WAV/FLAC SFZ, or SF2 soundbanks on this platform."
                .to_string(),
        ),
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_lpcm_caf_to_i16(
    path: &Path,
    offset: usize,
    data_bytes: usize,
    channels: u16,
    bits: u32,
    bpp: u32,
    is_float: bool,
    is_little_endian: bool,
) -> Result<Option<Vec<i16>>, AudioError> {
    let raw = fs::read(path).map_err(|e| AudioError::SoundBankParseError {
        path: path.display().to_string(),
        format: "CAF".to_string(),
        reason: format!("failed reading LPCM CAF bytes: {e}"),
        action_hint: None,
    })?;
    let end = offset.saturating_add(data_bytes).min(raw.len());
    if end <= offset {
        return Ok(None);
    }
    let slice = &raw[offset..end];
    let bytes_per_sample = (bits / 8) as usize;
    if bpp as usize != channels as usize * bytes_per_sample || bytes_per_sample == 0 {
        return Ok(None);
    }

    let mut out = Vec::with_capacity(slice.len() / bytes_per_sample);
    if is_float && bits == 32 {
        for chunk in slice.chunks_exact(4) {
            let val = if is_little_endian {
                f32::from_le_bytes(chunk.try_into().unwrap())
            } else {
                f32::from_be_bytes(chunk.try_into().unwrap())
            };
            out.push((val.clamp(-1.0, 1.0) * 32767.0).round() as i16);
        }
        return Ok(Some(out));
    }

    if !is_float && bits == 24 {
        for chunk in slice.chunks_exact(3) {
            let i24 = if is_little_endian {
                ((chunk[2] as i8 as i32) << 16) | ((chunk[1] as i32) << 8) | (chunk[0] as i32)
            } else {
                ((chunk[0] as i8 as i32) << 16) | ((chunk[1] as i32) << 8) | (chunk[2] as i32)
            };
            out.push((i24 >> 8).clamp(i16::MIN as i32, i16::MAX as i32) as i16);
        }
        return Ok(Some(out));
    }

    if !is_float && bits == 32 {
        for chunk in slice.chunks_exact(4) {
            let i32_v = if is_little_endian {
                i32::from_le_bytes(chunk.try_into().unwrap())
            } else {
                i32::from_be_bytes(chunk.try_into().unwrap())
            };
            out.push((i32_v >> 16) as i16);
        }
        return Ok(Some(out));
    }

    Ok(None)
}

#[inline(always)]
fn read_u32(data: &[u8], off: usize, big_endian: bool) -> u32 {
    let bytes: [u8; 4] = data[off..off + 4].try_into().unwrap();
    if big_endian {
        u32::from_be_bytes(bytes)
    } else {
        u32::from_le_bytes(bytes)
    }
}

#[inline(always)]
fn read_i32(data: &[u8], off: usize, big_endian: bool) -> i32 {
    let bytes: [u8; 4] = data[off..off + 4].try_into().unwrap();
    if big_endian {
        i32::from_be_bytes(bytes)
    } else {
        i32::from_le_bytes(bytes)
    }
}

fn read_latin1_cstring(slice: &[u8]) -> String {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    slice[..end].iter().map(|&b| b as char).collect()
}
