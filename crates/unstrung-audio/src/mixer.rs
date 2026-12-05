use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use unstrung_protocol::{InstrumentBlend, InstrumentCategory};
use rtrb::{Consumer, Producer};

use crate::reverb::StereoHallReverb;
use crate::soundbank::InstrumentBank;

pub const MAX_CHANNELS: usize = 16;
const SCRATCH_CHUNK_FRAMES: usize = 4096;

#[inline(always)]
pub(crate) fn sanitize_gain(gain: f32) -> f32 {
    if gain.is_finite() {
        gain.clamp(0.0, 2.0)
    } else {
        0.0
    }
}

#[inline(always)]
fn is_expressive_sustained_category(cat: InstrumentCategory) -> bool {
    matches!(
        cat,
        InstrumentCategory::BowedString
            | InstrumentCategory::Woodwind
            | InstrumentCategory::Brass
    )
}

/// Lock-free real-time command pushed from control/conductor threads into `AudioRenderGraph`.
#[derive(Debug, Clone, PartialEq)]
pub enum AudioControlCommand {
    NoteOn {
        channel: u8,
        midi: u8,
        velocity: u8,
    },
    NoteOff {
        channel: u8,
        midi: u8,
        release_velocity: u8,
    },
    /// Normalized control change (`value` in `0.0..=1.0`, e.g. CC64 sustain, CC11 expression).
    ControlChange {
        channel: u8,
        cc: u8,
        value: f32,
    },
    /// Raw MIDI 7-bit control change (`0..=127`), automatically normalized to `0.0..=1.0`.
    ControlChangeMidi {
        channel: u8,
        cc: u8,
        value: u8,
    },
    /// Broadcasts a normalized CC (`0.0..=1.0`) across all loaded channels.
    BroadcastControlChange {
        cc: u8,
        value: f32,
    },
    /// Normalized pitch bend in `[-1.0, 1.0]`.
    PitchBend {
        channel: u8,
        value: f32,
    },
    AllNotesOff,
    AllNotesOffChannel {
        channel: u8,
    },
    SetBlend(InstrumentBlend),
    SetChannelGain {
        channel: u8,
        gain: f32,
    },
    SetChannelGains(BTreeMap<u8, f32>),
    SetChannelCategory {
        channel: u8,
        category: InstrumentCategory,
    },
    #[doc(hidden)]
    SetChannelGainsFlat([f32; MAX_CHANNELS]),
    SetMasterGain(f32),
    SetReverbMix(f32),
}

/// Ownership transfer message used to hot-swap soundbanks without locking or allocating on the audio thread.
pub struct BankSwapMessage {
    pub channel: u8,
    pub category: InstrumentCategory,
    pub bank: Option<Box<dyn InstrumentBank>>,
}

/// Atomic telemetry shared lock-free from the real-time audio callback to status readers.
#[derive(Debug)]
pub struct AudioAtomicTelemetry {
    active_voices: AtomicU32,
    peak_linear_bits: AtomicU32,
    xrun_count: AtomicU64,
    sample_rate: AtomicU32,
    buffer_frames: AtomicU32,
}

impl Default for AudioAtomicTelemetry {
    fn default() -> Self {
        Self {
            active_voices: AtomicU32::new(0),
            peak_linear_bits: AtomicU32::new(0.0_f32.to_bits()),
            xrun_count: AtomicU64::new(0),
            sample_rate: AtomicU32::new(48_000),
            buffer_frames: AtomicU32::new(64),
        }
    }
}

impl AudioAtomicTelemetry {
    pub fn set_stream_params(&self, sample_rate: u32, buffer_frames: u32) {
        self.sample_rate.store(sample_rate, Ordering::Relaxed);
        self.buffer_frames.store(buffer_frames, Ordering::Relaxed);
    }

    pub fn record_xrun(&self) {
        self.xrun_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn set_xrun_count(&self, count: u64) {
        self.xrun_count.store(count, Ordering::Relaxed);
    }

    pub fn publish_block(&self, active_voices: u32, block_peak: f32) {
        self.active_voices.store(active_voices, Ordering::Relaxed);
        let prev = f32::from_bits(self.peak_linear_bits.load(Ordering::Relaxed));
        let next = if block_peak > prev {
            block_peak
        } else {
            prev * 0.92 + block_peak * 0.08
        };
        self.peak_linear_bits
            .store(next.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    pub fn active_voices(&self) -> u32 {
        self.active_voices.load(Ordering::Relaxed)
    }

    pub fn peak_linear(&self) -> f32 {
        f32::from_bits(self.peak_linear_bits.load(Ordering::Relaxed))
    }

    pub fn peak_level_db(&self) -> f32 {
        let lin = self.peak_linear();
        if lin <= 1e-6 {
            -120.0
        } else {
            (20.0 * lin.log10()).clamp(-120.0, 0.0)
        }
    }

    pub fn xrun_count(&self) -> u64 {
        self.xrun_count.load(Ordering::Relaxed)
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate.load(Ordering::Relaxed)
    }

    pub fn buffer_frames(&self) -> u32 {
        self.buffer_frames.load(Ordering::Relaxed)
    }
}

/// Lock-free, allocation-free 16-channel real-time audio mixer and soft limiter.
pub struct AudioRenderGraph {
    sample_rate: u32,
    channels: [Option<Box<dyn InstrumentBank>>; MAX_CHANNELS],
    channel_categories: [InstrumentCategory; MAX_CHANNELS],
    channel_gain_target: [f32; MAX_CHANNELS],
    channel_gain_current: [f32; MAX_CHANNELS],
    channel_expr_target: [f32; MAX_CHANNELS],
    channel_expr_current: [f32; MAX_CHANNELS],
    channel_bend_target: [f32; MAX_CHANNELS],
    channel_bend_current: [f32; MAX_CHANNELS],
    channel_bend_sent: [f32; MAX_CHANNELS],
    channel_lp_l: [f32; MAX_CHANNELS],
    channel_lp_r: [f32; MAX_CHANNELS],
    master_gain_target: f32,
    master_gain_current: f32,
    reverb: StereoHallReverb,
    scratch_left: Box<[f32]>,
    scratch_right: Box<[f32]>,
    mix_left: Box<[f32]>,
    mix_right: Box<[f32]>,
    cmd_rx: Option<Consumer<AudioControlCommand>>,
    swap_rx: Option<Consumer<BankSwapMessage>>,
    ret_tx: Option<Producer<Box<dyn InstrumentBank>>>,
    telemetry: Arc<AudioAtomicTelemetry>,
}

impl AudioRenderGraph {
    /// Creates an empty 16-channel render graph with pre-allocated scratch buffers.
    pub fn new(sample_rate: u32, telemetry: Arc<AudioAtomicTelemetry>) -> Self {
        let blend = InstrumentBlend::default();
        let gains: [f32; MAX_CHANNELS] =
            std::array::from_fn(|ch| sanitize_gain(blend.gain_for_channel(ch as u8)));
        let sr = sample_rate.max(8_000);

        Self {
            sample_rate: sr,
            channels: std::array::from_fn(|_| None),
            channel_categories: [InstrumentCategory::Keyboard; MAX_CHANNELS],
            channel_gain_target: gains,
            channel_gain_current: gains,
            channel_expr_target: [1.0_f32; MAX_CHANNELS],
            channel_expr_current: [1.0_f32; MAX_CHANNELS],
            channel_bend_target: [0.0_f32; MAX_CHANNELS],
            channel_bend_current: [0.0_f32; MAX_CHANNELS],
            channel_bend_sent: [0.0_f32; MAX_CHANNELS],
            channel_lp_l: [0.0_f32; MAX_CHANNELS],
            channel_lp_r: [0.0_f32; MAX_CHANNELS],
            master_gain_target: 1.0,
            master_gain_current: 1.0,
            reverb: StereoHallReverb::new(sr, 0.24),
            scratch_left: vec![0.0_f32; SCRATCH_CHUNK_FRAMES].into_boxed_slice(),
            scratch_right: vec![0.0_f32; SCRATCH_CHUNK_FRAMES].into_boxed_slice(),
            mix_left: vec![0.0_f32; SCRATCH_CHUNK_FRAMES].into_boxed_slice(),
            mix_right: vec![0.0_f32; SCRATCH_CHUNK_FRAMES].into_boxed_slice(),
            cmd_rx: None,
            swap_rx: None,
            ret_tx: None,
            telemetry,
        }
    }

    /// Attaches lock-free `rtrb` channels for live audio thread consumption.
    pub fn attach_queues(
        &mut self,
        cmd_rx: Consumer<AudioControlCommand>,
        swap_rx: Consumer<BankSwapMessage>,
        ret_tx: Producer<Box<dyn InstrumentBank>>,
    ) {
        self.cmd_rx = Some(cmd_rx);
        self.swap_rx = Some(swap_rx);
        self.ret_tx = Some(ret_tx);
    }

    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        self.sample_rate = sample_rate.max(8_000);
        self.reverb.set_sample_rate(self.sample_rate);
    }

    pub fn set_reverb_mix(&mut self, mix: f32) {
        self.reverb.set_mix_immediate(mix);
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Assigns the `InstrumentCategory` for `channel` (`0..16`) for category-aware expression shaping.
    pub fn set_channel_category(&mut self, channel: u8, category: InstrumentCategory) {
        let idx = channel as usize;
        if idx < MAX_CHANNELS {
            self.channel_categories[idx] = category;
        }
    }

    /// Directly installs or replaces a soundbank on `channel` (`0..16`), returning any prior bank.
    pub fn set_bank(
        &mut self,
        channel: u8,
        bank: Option<Box<dyn InstrumentBank>>,
    ) -> Option<Box<dyn InstrumentBank>> {
        let idx = channel as usize;
        if idx >= MAX_CHANNELS {
            return None;
        }
        self.reset_channel_expression(idx);
        std::mem::replace(&mut self.channels[idx], bank)
    }

    fn reset_channel_expression(&mut self, idx: usize) {
        if idx < MAX_CHANNELS {
            self.channel_expr_target[idx] = 1.0;
            self.channel_expr_current[idx] = 1.0;
            self.channel_bend_target[idx] = 0.0;
            self.channel_bend_current[idx] = 0.0;
            self.channel_bend_sent[idx] = 0.0;
            self.channel_lp_l[idx] = 0.0;
            self.channel_lp_r[idx] = 0.0;
        }
    }

    /// Directly sets a channel gain immediately (useful for deterministic offline setup/tests).
    pub fn set_channel_gain_immediate(&mut self, channel: u8, gain: f32) {
        let idx = channel as usize;
        if idx < MAX_CHANNELS {
            let g = sanitize_gain(gain);
            self.channel_gain_target[idx] = g;
            self.channel_gain_current[idx] = g;
        }
    }

    /// Snaps all channel and master gains directly to their targets without smoothing delay.
    pub fn snap_gains_to_targets(&mut self) {
        self.channel_gain_current = self.channel_gain_target;
        self.master_gain_current = self.master_gain_target;
    }

    /// Drains any queued bank swaps and control commands without blocking or allocating.
    pub fn drain_queues(&mut self) {
        while let Some(msg) = self.swap_rx.as_mut().and_then(|rx| rx.pop().ok()) {
            let idx = msg.channel as usize;
            if idx < MAX_CHANNELS {
                self.channel_categories[idx] = msg.category;
                self.reset_channel_expression(idx);
                let old = std::mem::replace(&mut self.channels[idx], msg.bank);
                if let Some(old_bank) = old
                    && let Some(ret_tx) = self.ret_tx.as_mut()
                {
                    // Return old bank to control thread so Drop never executes on audio thread.
                    let _ = ret_tx.push(old_bank);
                }
            }
        }

        while let Some(cmd) = self.cmd_rx.as_mut().and_then(|rx| rx.pop().ok()) {
            self.handle_command(cmd);
        }
    }

    /// Executes a single `AudioControlCommand` immediately (allocation-free).
    pub fn handle_command(&mut self, cmd: AudioControlCommand) {
        match cmd {
            AudioControlCommand::NoteOn {
                channel,
                midi,
                velocity,
            } => {
                if let Some(Some(bank)) = self.channels.get_mut(channel as usize) {
                    bank.note_on(channel, midi, velocity);
                }
            }
            AudioControlCommand::NoteOff {
                channel,
                midi,
                release_velocity,
            } => {
                if let Some(Some(bank)) = self.channels.get_mut(channel as usize) {
                    bank.note_off(channel, midi, release_velocity);
                }
            }
            AudioControlCommand::ControlChange { channel, cc, value } => {
                let v = if value.is_finite() {
                    value.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let idx = channel as usize;
                if cc == 11 && idx < MAX_CHANNELS {
                    self.channel_expr_target[idx] = v;
                }
                if let Some(Some(bank)) = self.channels.get_mut(idx) {
                    bank.control_change(channel, cc, v);
                }
            }
            AudioControlCommand::ControlChangeMidi { channel, cc, value } => {
                let v = (value.min(127) as f32) / 127.0;
                let idx = channel as usize;
                if cc == 11 && idx < MAX_CHANNELS {
                    self.channel_expr_target[idx] = v;
                }
                if let Some(Some(bank)) = self.channels.get_mut(idx) {
                    bank.control_change(channel, cc, v);
                }
            }
            AudioControlCommand::BroadcastControlChange { cc, value } => {
                let v = if value.is_finite() {
                    value.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                for (ch, slot) in self.channels.iter_mut().enumerate() {
                    if let Some(bank) = slot.as_mut() {
                        if cc == 11 {
                            self.channel_expr_target[ch] = v;
                        }
                        bank.control_change(ch as u8, cc, v);
                    }
                }
            }
            AudioControlCommand::PitchBend { channel, value } => {
                let v = if value.is_finite() {
                    value.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let idx = channel as usize;
                if idx < MAX_CHANNELS {
                    self.channel_bend_target[idx] = v;
                    if is_expressive_sustained_category(self.channel_categories[idx]) {
                        // Bowed/wind/brass channels smoothly slew pitch bend in `render_chunk`.
                    } else {
                        self.channel_bend_current[idx] = v;
                        self.channel_bend_sent[idx] = v;
                        if let Some(bank) = self.channels[idx].as_mut() {
                            bank.pitch_bend(channel, v);
                        }
                    }
                }
            }
            AudioControlCommand::AllNotesOff => {
                for slot in self.channels.iter_mut().flatten() {
                    slot.all_notes_off();
                }
            }
            AudioControlCommand::AllNotesOffChannel { channel } => {
                if let Some(Some(bank)) = self.channels.get_mut(channel as usize) {
                    bank.all_notes_off();
                }
            }
            AudioControlCommand::SetBlend(blend) => {
                for ch in 0..MAX_CHANNELS {
                    self.channel_gain_target[ch] = sanitize_gain(blend.gain_for_channel(ch as u8));
                }
            }
            AudioControlCommand::SetChannelGain { channel, gain } => {
                if let Some(target) = self.channel_gain_target.get_mut(channel as usize) {
                    *target = sanitize_gain(gain);
                }
            }
            AudioControlCommand::SetChannelGains(gains) => {
                for ch in 0..MAX_CHANNELS {
                    let g = gains.get(&(ch as u8)).copied().unwrap_or(0.0);
                    self.channel_gain_target[ch] = sanitize_gain(g);
                }
            }
            AudioControlCommand::SetChannelCategory { channel, category } => {
                self.set_channel_category(channel, category);
            }
            AudioControlCommand::SetChannelGainsFlat(gains) => {
                for (dst, &src) in self.channel_gain_target.iter_mut().zip(gains.iter()) {
                    *dst = sanitize_gain(src);
                }
            }
            AudioControlCommand::SetMasterGain(gain) => {
                self.master_gain_target = sanitize_gain(gain);
            }
            AudioControlCommand::SetReverbMix(mix) => {
                self.reverb.set_mix(mix);
            }
        }
    }

    /// Renders one chunk `<= SCRATCH_CHUNK_FRAMES` into `self.mix_left` / `self.mix_right`.
    fn render_chunk(&mut self, chunk: usize) -> (f32, u32) {
        self.mix_left[..chunk].fill(0.0);
        self.mix_right[..chunk].fill(0.0);

        let smooth_alpha = (chunk as f32 / (self.sample_rate as f32 * 0.004)).clamp(0.01, 1.0);
        let bend_alpha = (chunk as f32 / (self.sample_rate as f32 * 0.012)).clamp(0.01, 1.0);
        let expr_alpha = (1.0 / (self.sample_rate as f32 * 0.022)).clamp(0.0002, 0.05);
        let mut voices_in_chunk = 0u32;

        for ch in 0..MAX_CHANNELS {
            let target_gain = self.channel_gain_target[ch];
            let prev_gain = self.channel_gain_current[ch];
            let next_gain = prev_gain + (target_gain - prev_gain) * smooth_alpha;
            self.channel_gain_current[ch] = if (target_gain - next_gain).abs() < 0.0005 {
                target_gain
            } else {
                next_gain
            };

            let Some(bank) = self.channels[ch].as_mut() else {
                self.channel_lp_l[ch] = 0.0;
                self.channel_lp_r[ch] = 0.0;
                continue;
            };
            voices_in_chunk = voices_in_chunk.saturating_add(bank.active_voices() as u32);

            if prev_gain <= 1e-5
                && self.channel_gain_current[ch] <= 1e-5
                && bank.active_voices() == 0
            {
                self.channel_lp_l[ch] = 0.0;
                self.channel_lp_r[ch] = 0.0;
                continue;
            }

            let expressive_sustained = is_expressive_sustained_category(self.channel_categories[ch]);
            if expressive_sustained {
                let bend_tgt = self.channel_bend_target[ch];
                let bend_next =
                    self.channel_bend_current[ch] + (bend_tgt - self.channel_bend_current[ch]) * bend_alpha;
                self.channel_bend_current[ch] = if (bend_tgt - bend_next).abs() < 0.0004 {
                    bend_tgt
                } else {
                    bend_next
                };
                if (self.channel_bend_current[ch] - self.channel_bend_sent[ch]).abs() > 0.0005 {
                    self.channel_bend_sent[ch] = self.channel_bend_current[ch];
                    bank.pitch_bend(ch as u8, self.channel_bend_current[ch]);
                }
            }

            let scr_l = &mut self.scratch_left[..chunk];
            let scr_r = &mut self.scratch_right[..chunk];
            bank.render(scr_l, scr_r);

            let g_step = (self.channel_gain_current[ch] - prev_gain) / (chunk as f32);
            if expressive_sustained {
                let expr_tgt = self.channel_expr_target[ch];
                let mut expr_cur = self.channel_expr_current[ch];
                let mut lp_l = self.channel_lp_l[ch];
                let mut lp_r = self.channel_lp_r[ch];

                for f in 0..chunk {
                    expr_cur += (expr_tgt - expr_cur) * expr_alpha;
                    let e = expr_cur.clamp(0.0, 1.0);
                    let dyn_mod = if e < 0.02 {
                        (e / 0.02) * 0.65
                    } else {
                        0.65 + 0.35 * e
                    };
                    let mut sl = scr_l[f] * dyn_mod;
                    let mut sr = scr_r[f] * dyn_mod;
                    if e < 0.96 {
                        let lp_a = 0.18 + 0.82 * e * e;
                        lp_l += lp_a * (sl - lp_l);
                        lp_r += lp_a * (sr - lp_r);
                        sl = lp_l;
                        sr = lp_r;
                    } else {
                        lp_l = sl;
                        lp_r = sr;
                    }
                    let g = prev_gain + g_step * (f as f32);
                    self.mix_left[f] += sl * g;
                    self.mix_right[f] += sr * g;
                }

                self.channel_expr_current[ch] = if (expr_tgt - expr_cur).abs() < 0.0004 {
                    expr_tgt
                } else {
                    expr_cur
                };
                self.channel_lp_l[ch] = lp_l;
                self.channel_lp_r[ch] = lp_r;
            } else {
                for f in 0..chunk {
                    let g = prev_gain + g_step * (f as f32);
                    self.mix_left[f] += scr_l[f] * g;
                    self.mix_right[f] += scr_r[f] * g;
                }
            }
        }

        self.reverb
            .process_block(&mut self.mix_left[..chunk], &mut self.mix_right[..chunk]);

        let master_prev = self.master_gain_current;
        let master_next = master_prev + (self.master_gain_target - master_prev) * smooth_alpha;
        self.master_gain_current = if (self.master_gain_target - master_next).abs() < 0.0005 {
            self.master_gain_target
        } else {
            master_next
        };
        let master_step = (self.master_gain_current - master_prev) / (chunk as f32);

        let mut chunk_peak = 0.0_f32;
        for f in 0..chunk {
            let mg = master_prev + master_step * (f as f32);
            let l = soft_limit_sample(self.mix_left[f] * mg);
            let r = soft_limit_sample(self.mix_right[f] * mg);
            self.mix_left[f] = l;
            self.mix_right[f] = r;
            chunk_peak = chunk_peak.max(l.abs()).max(r.abs());
        }

        (chunk_peak, voices_in_chunk)
    }

    /// Renders `frames` into planar stereo slices (`out_left`, `out_right`) with zero heap allocations.
    pub fn render_planar(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        self.drain_queues();
        let total = out_left.len().min(out_right.len());
        if total == 0 {
            return;
        }

        let mut offset = 0usize;
        let mut latest_peak = 0.0_f32;
        let mut total_voices = 0u32;

        while offset < total {
            let chunk = (total - offset).min(SCRATCH_CHUNK_FRAMES);
            let (chunk_peak, voices) = self.render_chunk(chunk);
            out_left[offset..offset + chunk].copy_from_slice(&self.mix_left[..chunk]);
            out_right[offset..offset + chunk].copy_from_slice(&self.mix_right[..chunk]);
            latest_peak = latest_peak.max(chunk_peak);
            total_voices = voices;
            offset += chunk;
        }

        self.telemetry.publish_block(total_voices, latest_peak);
    }

    /// Renders `frames` into interleaved multi-channel output (`cpal` callback buffer) with zero allocations.
    pub fn render_interleaved(&mut self, output: &mut [f32], channels: usize) {
        if channels == 0 || output.is_empty() {
            return;
        }
        self.drain_queues();
        let total_frames = output.len() / channels;
        if total_frames == 0 {
            return;
        }

        let mut frame_offset = 0usize;
        let mut latest_peak = 0.0_f32;
        let mut total_voices = 0u32;

        while frame_offset < total_frames {
            let chunk = (total_frames - frame_offset).min(SCRATCH_CHUNK_FRAMES);
            let (chunk_peak, voices) = self.render_chunk(chunk);
            for f in 0..chunk {
                let base = (frame_offset + f) * channels;
                if channels == 1 {
                    output[base] = 0.5 * (self.mix_left[f] + self.mix_right[f]);
                } else {
                    output[base] = self.mix_left[f];
                    output[base + 1] = self.mix_right[f];
                    for extra in 2..channels {
                        output[base + extra] = 0.0;
                    }
                }
            }
            latest_peak = latest_peak.max(chunk_peak);
            total_voices = voices;
            frame_offset += chunk;
        }

        self.telemetry.publish_block(total_voices, latest_peak);
    }

    /// Deterministic offline stereo rendering returning interleaved `[L, R, ...]` samples clamped to `[-1.0, 1.0]`.
    pub fn render_offline(&mut self, frames: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; frames * 2];
        self.render_interleaved(&mut out, 2);
        out
    }

    pub fn active_voices(&self) -> usize {
        self.channels
            .iter()
            .filter_map(|c| c.as_ref())
            .map(|b| b.active_voices())
            .sum()
    }
}

/// Smooth soft-knee saturator followed by strict `[-1.0, 1.0]` safety clamp and NaN/Inf guard.
#[inline(always)]
pub fn soft_limit_sample(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    if ax <= 0.82 {
        return x;
    }
    let excess = (ax - 0.82) / 0.175;
    let limited = (0.82 + 0.175 * excess.tanh()).clamp(0.0, 1.0);
    if x >= 0.0 { limited } else { -limited }
}
