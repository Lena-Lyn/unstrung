use std::io::Cursor;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hound::{SampleFormat as HoundSampleFormat, WavSpec, WavWriter};
use unstrung_protocol::{BreathTelemetry, HummingCaptureStatus};

use crate::error::AudioError;

const DEFAULT_MAX_HUMMING_SEC: f32 = 16.0;

static CAPTURE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Snapshot of continuous microphone breath, pitch contour, and vibrato state.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BreathState {
    pub active: bool,
    pub rms: f32,
    pub pitch_hz: f32,
    pub rel_pitch_semi: f32,
    pub vibrato: f32,
}

impl BreathState {
    pub fn to_telemetry(self) -> BreathTelemetry {
        BreathTelemetry {
            active: self.active,
            rms: self.rms,
            rel_pitch_semi: self.rel_pitch_semi,
            vibrato: self.vibrato,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct BiquadSection {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BiquadSection {
    fn hpf(fc: f64, fs: f64, q: f64) -> Self {
        let w0 = 2.0 * std::f64::consts::PI * fc / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: (((1.0 + cos_w0) * 0.5) / a0) as f32,
            b1: (-(1.0 + cos_w0) / a0) as f32,
            b2: (((1.0 + cos_w0) * 0.5) / a0) as f32,
            a1: ((-2.0 * cos_w0) / a0) as f32,
            a2: ((1.0 - alpha) / a0) as f32,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn lpf(fc: f64, fs: f64, q: f64) -> Self {
        let w0 = 2.0 * std::f64::consts::PI * fc / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: (((1.0 - cos_w0) * 0.5) / a0) as f32,
            b1: ((1.0 - cos_w0) / a0) as f32,
            b2: (((1.0 - cos_w0) * 0.5) / a0) as f32,
            a1: ((-2.0 * cos_w0) / a0) as f32,
            a2: ((1.0 - alpha) / a0) as f32,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline(always)]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        if y.is_finite() { y } else { 0.0 }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Continuous slow breath & YIN pitch-bend tracker for sustained melodic expression.
///
/// Designed explicitly for continuous slow expression on bowed/wind/vocal lines
/// rather than percussive piano onset triggering.
pub struct BreathTracker {
    sample_rate: f64,
    hop_size: usize,
    yin_window: usize,
    tau_min: usize,
    tau_max: usize,
    hpf: BiquadSection,
    lpf: BiquadSection,
    hop_buf: Vec<f32>,
    hop_fill: usize,
    ring: Vec<f32>,
    ring_write: usize,
    yin_diff: Vec<f32>,
    noise_floor: f32,
    smoothed_rms: f32,
    active: bool,
    has_pitch_anchor: bool,
    pitch_anchor_midi: f64,
    smoothed_pitch_midi: f64,
    pitch_hz: f32,
    rel_pitch_semi: f32,
    prev_rel_pitch_semi: f32,
    vib_y1: f64,
    vib_y2: f64,
    vib_x1: f64,
    vib_x2: f64,
    vibrato_env: f64,
    latest: BreathState,
}

impl BreathTracker {
    pub fn new(sample_rate: u32) -> Self {
        let sr = (sample_rate.max(8_000)) as f64;
        let hop_size = (sr * 0.010).round().clamp(128.0, 512.0) as usize;
        let yin_window = (sr * 0.024).round().clamp(256.0, 1200.0) as usize;
        let tau_min = (sr / 1100.0).floor().max(4.0) as usize;
        let tau_max = ((sr / 75.0).ceil() as usize).max(tau_min + 16);
        let ring_cap = yin_window + tau_max + 32;

        Self {
            sample_rate: sr,
            hop_size,
            yin_window,
            tau_min,
            tau_max,
            hpf: BiquadSection::hpf(75.0, sr, std::f64::consts::FRAC_1_SQRT_2),
            lpf: BiquadSection::lpf(1100.0, sr, std::f64::consts::FRAC_1_SQRT_2),
            hop_buf: vec![0.0; hop_size],
            hop_fill: 0,
            ring: vec![0.0; ring_cap],
            ring_write: 0,
            yin_diff: vec![0.0; tau_max + 2],
            noise_floor: 0.002,
            smoothed_rms: 0.0,
            active: false,
            has_pitch_anchor: false,
            pitch_anchor_midi: 60.0,
            smoothed_pitch_midi: 60.0,
            pitch_hz: 0.0,
            rel_pitch_semi: 0.0,
            prev_rel_pitch_semi: 0.0,
            vib_y1: 0.0,
            vib_y2: 0.0,
            vib_x1: 0.0,
            vib_x2: 0.0,
            vibrato_env: 0.0,
            latest: BreathState::default(),
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate.round() as u32
    }

    pub fn reset(&mut self) {
        self.hpf.reset();
        self.lpf.reset();
        self.hop_buf.fill(0.0);
        self.hop_fill = 0;
        self.ring.fill(0.0);
        self.ring_write = 0;
        self.noise_floor = 0.002;
        self.smoothed_rms = 0.0;
        self.active = false;
        self.has_pitch_anchor = false;
        self.pitch_hz = 0.0;
        self.rel_pitch_semi = 0.0;
        self.prev_rel_pitch_semi = 0.0;
        self.vib_y1 = 0.0;
        self.vib_y2 = 0.0;
        self.vib_x1 = 0.0;
        self.vib_x2 = 0.0;
        self.vibrato_env = 0.0;
        self.latest = BreathState::default();
    }

    pub fn state(&self) -> BreathState {
        self.latest
    }

    pub fn to_telemetry(&self) -> BreathTelemetry {
        self.latest.to_telemetry()
    }

    /// Feeds mono PCM samples (`[-1.0, 1.0]`) without heap allocation and returns latest state.
    pub fn process_samples(&mut self, mono_samples: &[f32]) -> BreathState {
        let mut idx = 0usize;
        while idx < mono_samples.len() {
            let need = self.hop_size - self.hop_fill;
            let take = need.min(mono_samples.len() - idx);
            for i in 0..take {
                let raw = mono_samples[idx + i];
                let clean = if raw.is_finite() { raw } else { 0.0 };
                let bp = self.lpf.process(self.hpf.process(clean));
                self.hop_buf[self.hop_fill + i] = bp;
                self.ring[self.ring_write] = bp;
                self.ring_write += 1;
                if self.ring_write >= self.ring.len() {
                    self.ring_write = 0;
                }
            }
            self.hop_fill += take;
            idx += take;

            if self.hop_fill == self.hop_size {
                self.hop_fill = 0;
                self.process_hop();
            }
        }
        self.latest
    }

    fn process_hop(&mut self) {
        let sum_sq: f32 = self.hop_buf.iter().map(|&s| s * s).sum();
        let frame_rms = (sum_sq / self.hop_size as f32).sqrt();
        let frame_rms = if frame_rms.is_finite() { frame_rms } else { 0.0 };

        let hop_sec = self.hop_size as f32 / self.sample_rate as f32;
        // Slow continuous envelope (45 ms attack, 90 ms release).
        let tau = if frame_rms > self.smoothed_rms { 0.045 } else { 0.090 };
        let alpha = 1.0 - (-hop_sec / tau).exp();
        self.smoothed_rms += (frame_rms - self.smoothed_rms) * alpha;

        if frame_rms < self.noise_floor * 1.4 {
            self.noise_floor = self.noise_floor * 0.992 + frame_rms * 0.008;
        } else {
            self.noise_floor = self.noise_floor * 0.9995 + frame_rms.min(0.012) * 0.0005;
        }

        let open_thresh = (self.noise_floor * 2.5).max(0.005);
        let close_thresh = open_thresh * 0.72;

        if !self.active {
            if self.smoothed_rms >= open_thresh {
                self.active = true;
            }
        } else if self.smoothed_rms < close_thresh {
            self.active = false;
            self.has_pitch_anchor = false;
        }

        if !self.active {
            self.vibrato_env *= 0.88;
            self.pitch_hz = 0.0;
            self.rel_pitch_semi = 0.0;
            self.prev_rel_pitch_semi = 0.0;
            self.latest = BreathState::default();
            return;
        }

        if let Some(f0) = self.estimate_yin_pitch() {
            self.pitch_hz = if self.pitch_hz > 1.0 {
                self.pitch_hz * 0.25 + (f0 as f32) * 0.75
            } else {
                f0 as f32
            };

            let raw_midi = 69.0 + 12.0 * (f0 / 440.0).log2();
            if !self.has_pitch_anchor {
                self.pitch_anchor_midi = raw_midi;
                self.smoothed_pitch_midi = raw_midi;
                self.has_pitch_anchor = true;
            } else {
                self.smoothed_pitch_midi = self.smoothed_pitch_midi * 0.65 + raw_midi * 0.35;
                self.pitch_anchor_midi =
                    self.pitch_anchor_midi * 0.996 + self.smoothed_pitch_midi * 0.004;
            }
            self.prev_rel_pitch_semi = self.rel_pitch_semi;
            self.rel_pitch_semi =
                (self.smoothed_pitch_midi - self.pitch_anchor_midi).clamp(-12.0, 12.0) as f32;
        }

        // 4.5–7.5 Hz vibrato bandpass resonator on pitch delta at hop rate.
        let dpitch = (self.rel_pitch_semi - self.prev_rel_pitch_semi) as f64;
        let hop_rate = self.sample_rate / self.hop_size as f64;
        let f_vib = 5.8;
        let w_vib = 2.0 * std::f64::consts::PI * f_vib / hop_rate;
        let r_vib = 0.96_f64;
        let b0 = 1.0 - r_vib;
        let bp_out = b0 * (dpitch - self.vib_x2)
            + (2.0 * r_vib * w_vib.cos()) * self.vib_y1
            - (r_vib * r_vib) * self.vib_y2;
        self.vib_x2 = self.vib_x1;
        self.vib_x1 = dpitch;
        self.vib_y2 = self.vib_y1;
        self.vib_y1 = bp_out;
        self.vibrato_env = self.vibrato_env * 0.90 + (bp_out.abs() * 18.0).min(1.0) * 0.10;

        let norm_rms = (self.smoothed_rms * 3.5).clamp(0.0, 1.0);
        self.latest = BreathState {
            active: true,
            rms: norm_rms,
            pitch_hz: self.pitch_hz,
            rel_pitch_semi: self.rel_pitch_semi,
            vibrato: self.vibrato_env.clamp(0.0, 1.0) as f32,
        };
    }

    fn estimate_yin_pitch(&mut self) -> Option<f64> {
        let cap = self.ring.len();
        let win = self.yin_window;
        let tau_min = self.tau_min;
        let tau_max = self.tau_max;
        let span = win + tau_max + 2;
        if span >= cap {
            return None;
        }
        let start = (self.ring_write + cap - span) % cap;

        let sample_at = |i: usize| -> f32 { self.ring[(start + i) % cap] };

        let mut running_sum = 0.0_f64;
        let mut count = 0usize;
        let mut best_tau = 0usize;
        let mut best_cmnd = f64::MAX;
        let mut below_threshold = false;
        let j_stride = if win >= 512 { 2 } else { 1 };

        for tau in tau_min..=tau_max {
            let mut diff_sum = 0.0_f64;
            let mut j = 0usize;
            while j < win {
                let d = (sample_at(j) - sample_at(j + tau)) as f64;
                diff_sum += d * d;
                j += j_stride;
            }
            diff_sum *= j_stride as f64;
            self.yin_diff[tau] = diff_sum as f32;

            count += 1;
            running_sum += diff_sum;
            let cmnd = if running_sum > 1e-10 {
                diff_sum * (count as f64) / running_sum
            } else {
                1.0
            };

            if cmnd < best_cmnd {
                best_cmnd = cmnd;
                best_tau = tau;
            }
            if cmnd < 0.15 {
                below_threshold = true;
            } else if below_threshold {
                // Passed the first clear period minimum below threshold.
                break;
            }
        }

        if best_tau <= tau_min || best_cmnd >= 0.36 {
            return None;
        }

        // Local full-resolution refinement around best_tau.
        let lo = best_tau.saturating_sub(2).max(tau_min);
        let hi = (best_tau + 2).min(tau_max);
        let mut fine_tau = best_tau;
        let mut fine_val = f32::MAX;
        for tau in lo..=hi {
            let mut diff_sum = 0.0_f32;
            for j in 0..win {
                let d = sample_at(j) - sample_at(j + tau);
                diff_sum += d * d;
            }
            self.yin_diff[tau] = diff_sum;
            if diff_sum < fine_val {
                fine_val = diff_sum;
                fine_tau = tau;
            }
        }

        let mut refined_tau = fine_tau as f64;
        if fine_tau > lo && fine_tau < hi {
            let y0 = self.yin_diff[fine_tau - 1] as f64;
            let y1 = self.yin_diff[fine_tau] as f64;
            let y2 = self.yin_diff[fine_tau + 1] as f64;
            let denom = 2.0 * (y0 + y2 - 2.0 * y1);
            if denom.abs() > 1e-9 {
                refined_tau += ((y0 - y2) / denom).clamp(-0.5, 0.5);
            }
        }

        let freq = self.sample_rate / refined_tau.max(1.0);
        if (75.0..=1100.0).contains(&freq) {
            Some(freq)
        } else {
            None
        }
    }
}

/// Captures 4–16s mono humming phrases, tracks live RMS & pitch, and exports valid WAV bytes.
pub struct HummingRecorder {
    sample_rate: u32,
    max_samples: usize,
    recording: bool,
    capture_id: Option<String>,
    samples: Vec<f32>,
    tracker: BreathTracker,
}

impl HummingRecorder {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(8_000);
        let max_samples = ((sr as f32) * DEFAULT_MAX_HUMMING_SEC).round() as usize;
        Self {
            sample_rate: sr,
            max_samples,
            recording: false,
            capture_id: None,
            samples: Vec::with_capacity(max_samples),
            tracker: BreathTracker::new(sr),
        }
    }

    pub fn reconfigure_sample_rate(&mut self, sample_rate: u32) {
        let sr = sample_rate.max(8_000);
        if sr != self.sample_rate {
            self.sample_rate = sr;
            self.max_samples = ((sr as f32) * DEFAULT_MAX_HUMMING_SEC).round() as usize;
            self.tracker = BreathTracker::new(sr);
            if self.samples.capacity() < self.max_samples {
                let extra = self.max_samples.saturating_sub(self.samples.len());
                self.samples.reserve(extra);
            }
        }
    }

    pub fn max_samples(&self) -> usize {
        self.max_samples
    }

    pub fn samples_capacity(&self) -> usize {
        self.samples.capacity()
    }

    pub fn samples_buffer_ptr(&self) -> usize {
        self.samples.as_ptr() as usize
    }

    pub fn start(&mut self) -> HummingCaptureStatus {
        self.samples.clear();
        self.tracker.reset();
        self.recording = true;
        self.capture_id = Some(next_capture_id());
        self.status()
    }

    pub fn push_samples(&mut self, mono_samples: &[f32]) -> HummingCaptureStatus {
        if !self.recording {
            return self.status();
        }
        let remaining = self.max_samples.saturating_sub(self.samples.len());
        let take = remaining.min(mono_samples.len());
        if take > 0 {
            let slice = &mono_samples[..take];
            for &s in slice {
                self.samples.push(if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 });
            }
            self.tracker.process_samples(slice);
        }
        if self.samples.len() >= self.max_samples {
            self.recording = false;
        }
        self.status()
    }

    pub fn stop_and_export_wav(&mut self) -> Result<(HummingCaptureStatus, Vec<u8>), AudioError> {
        if self.capture_id.is_none() && self.samples.is_empty() {
            return Err(AudioError::MicUnavailable {
                reason: "no active or recorded humming capture to export".to_string(),
                detail: None,
                action_hint: Some("Start humming capture before stopping.".to_string()),
            });
        }
        self.recording = false;
        let status = self.status();
        let wav_bytes = encode_mono_wav(&self.samples, self.sample_rate)?;
        Ok((status, wav_bytes))
    }

    pub fn discard(&mut self) {
        self.recording = false;
        self.capture_id = None;
        self.samples.clear();
        self.tracker.reset();
    }

    pub fn status(&self) -> HummingCaptureStatus {
        let breath = self.tracker.state();
        let duration_sec = self.samples.len() as f32 / self.sample_rate.max(1) as f32;
        HummingCaptureStatus {
            recording: self.recording,
            duration_sec,
            rms: breath.rms,
            pitch_hz: breath.pitch_hz,
            capture_id: self.capture_id.clone(),
        }
    }
}

fn encode_mono_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>, AudioError> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: sample_rate.max(8_000),
        bits_per_sample: 16,
        sample_format: HoundSampleFormat::Int,
    };
    let mut cursor = Cursor::new(Vec::with_capacity(44 + samples.len() * 2));
    {
        let mut writer = WavWriter::new(&mut cursor, spec).map_err(|e| AudioError::AudioDeviceError {
            reason: format!("failed to initialize WAV encoder: {e}"),
            detail: None,
            action_hint: None,
        })?;
        for &s in samples {
            let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            let i16_sample = (clamped * 32767.0).round() as i16;
            writer
                .write_sample(i16_sample)
                .map_err(|e| AudioError::AudioDeviceError {
                    reason: format!("failed writing WAV sample: {e}"),
                    detail: None,
                    action_hint: None,
                })?;
        }
        writer.finalize().map_err(|e| AudioError::AudioDeviceError {
            reason: format!("failed finalizing WAV header: {e}"),
            detail: None,
            action_hint: None,
        })?;
    }
    Ok(cursor.into_inner())
}

fn next_capture_id() -> String {
    let seq = CAPTURE_SEQ.fetch_add(1, Ordering::Relaxed);
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("hum-{ms:x}-{seq:04}")
}

/// Downmixes an arbitrary interleaved multi-channel audio frame buffer into mono scratch slice.
pub(crate) fn downmix_interleaved_to_mono(input: &[f32], channels: usize, out: &mut Vec<f32>) {
    out.clear();
    if channels == 0 || input.is_empty() {
        return;
    }
    if channels == 1 {
        out.extend_from_slice(input);
        return;
    }
    let inv = 1.0 / channels as f32;
    for frame in input.chunks_exact(channels) {
        let sum: f32 = frame.iter().copied().sum();
        out.push(sum * inv);
    }
}
