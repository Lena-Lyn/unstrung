use std::f32::consts::FRAC_PI_2;

/// Classic Freeverb comb delay lengths tuned at 44,100 Hz.
const COMB_TUNINGS_44K: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
/// Classic Freeverb Schroeder allpass delay lengths tuned at 44,100 Hz.
const ALLPASS_TUNINGS_44K: [usize; 4] = [556, 441, 341, 225];
/// Right-channel stereo spread offset at 44,100 Hz.
const STEREO_SPREAD_44K: usize = 23;

const INPUT_GAIN: f32 = 0.024;
const COMB_FEEDBACK: f32 = 0.918;
const DAMP_1: f32 = 0.26;
const DAMP_2: f32 = 1.0 - DAMP_1;
const ALLPASS_FEEDBACK: f32 = 0.5;

#[inline(always)]
fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-18 {
        0.0
    } else {
        x
    }
}

#[inline]
fn scale_delay_len(base_44k: usize, sample_rate: u32) -> usize {
    let scaled = ((base_44k as f64) * (sample_rate.max(8_000) as f64) / 44_100.0).round() as usize;
    scaled.max(1)
}

#[inline]
pub(crate) fn sanitize_reverb_mix(mix: f32) -> f32 {
    if mix.is_finite() {
        mix.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[derive(Debug, Clone)]
struct CombFilter {
    buffer: Vec<f32>,
    idx: usize,
    filterstore: f32,
}

impl CombFilter {
    fn new(len: usize) -> Self {
        Self {
            buffer: vec![0.0_f32; len.max(1)],
            idx: 0,
            filterstore: 0.0,
        }
    }

    fn resize_and_clear(&mut self, len: usize) {
        let target = len.max(1);
        if self.buffer.len() != target {
            self.buffer.resize(target, 0.0);
        }
        self.buffer.fill(0.0);
        self.idx = 0;
        self.filterstore = 0.0;
    }

    #[inline(always)]
    fn process(&mut self, input: f32) -> f32 {
        let len = self.buffer.len();
        let output = flush_denormal(self.buffer[self.idx]);
        self.filterstore = flush_denormal(output * DAMP_2 + self.filterstore * DAMP_1);
        self.buffer[self.idx] = input + self.filterstore * COMB_FEEDBACK;
        self.idx += 1;
        if self.idx >= len {
            self.idx = 0;
        }
        output
    }
}

#[derive(Debug, Clone)]
struct AllpassFilter {
    buffer: Vec<f32>,
    idx: usize,
}

impl AllpassFilter {
    fn new(len: usize) -> Self {
        Self {
            buffer: vec![0.0_f32; len.max(1)],
            idx: 0,
        }
    }

    fn resize_and_clear(&mut self, len: usize) {
        let target = len.max(1);
        if self.buffer.len() != target {
            self.buffer.resize(target, 0.0);
        }
        self.buffer.fill(0.0);
        self.idx = 0;
    }

    /// Unity-gain Schroeder allpass diffuser: H(z) = (z^-N - g) / (1 - g * z^-N).
    #[inline(always)]
    fn process(&mut self, input: f32) -> f32 {
        let len = self.buffer.len();
        let bufout = flush_denormal(self.buffer[self.idx]);
        let v = input + bufout * ALLPASS_FEEDBACK;
        self.buffer[self.idx] = v;
        self.idx += 1;
        if self.idx >= len {
            self.idx = 0;
        }
        bufout - v * ALLPASS_FEEDBACK
    }
}

/// Lock-free, zero-allocation stereo concert hall reverb (Freeverb / Schroeder topology:
/// 8 parallel damped comb filters + 4 series allpass diffusers per channel).
#[derive(Debug, Clone)]
pub struct StereoHallReverb {
    sample_rate: u32,
    mix_target: f32,
    mix_current: f32,
    send_lp_l: f32,
    send_lp_r: f32,
    combs_l: [CombFilter; 8],
    combs_r: [CombFilter; 8],
    allpasses_l: [AllpassFilter; 4],
    allpasses_r: [AllpassFilter; 4],
}

impl StereoHallReverb {
    /// Pre-allocates all delay lines once at initialization for the given `sample_rate` and `mix`.
    pub fn new(sample_rate: u32, mix: f32) -> Self {
        let sr = sample_rate.max(8_000);
        let spread = scale_delay_len(STEREO_SPREAD_44K, sr);
        let sanitized = sanitize_reverb_mix(mix);

        Self {
            sample_rate: sr,
            mix_target: sanitized,
            mix_current: sanitized,
            send_lp_l: 0.0,
            send_lp_r: 0.0,
            combs_l: std::array::from_fn(|i| CombFilter::new(scale_delay_len(COMB_TUNINGS_44K[i], sr))),
            combs_r: std::array::from_fn(|i| {
                CombFilter::new(scale_delay_len(COMB_TUNINGS_44K[i], sr) + spread)
            }),
            allpasses_l: std::array::from_fn(|i| {
                AllpassFilter::new(scale_delay_len(ALLPASS_TUNINGS_44K[i], sr))
            }),
            allpasses_r: std::array::from_fn(|i| {
                AllpassFilter::new(scale_delay_len(ALLPASS_TUNINGS_44K[i], sr) + spread)
            }),
        }
    }

    /// Reconfigures delay lengths when the audio device sample rate changes (called off-audio-thread).
    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        let sr = sample_rate.max(8_000);
        if sr == self.sample_rate {
            return;
        }
        self.sample_rate = sr;
        let spread = scale_delay_len(STEREO_SPREAD_44K, sr);
        for (i, comb) in self.combs_l.iter_mut().enumerate() {
            comb.resize_and_clear(scale_delay_len(COMB_TUNINGS_44K[i], sr));
        }
        for (i, comb) in self.combs_r.iter_mut().enumerate() {
            comb.resize_and_clear(scale_delay_len(COMB_TUNINGS_44K[i], sr) + spread);
        }
        for (i, ap) in self.allpasses_l.iter_mut().enumerate() {
            ap.resize_and_clear(scale_delay_len(ALLPASS_TUNINGS_44K[i], sr));
        }
        for (i, ap) in self.allpasses_r.iter_mut().enumerate() {
            ap.resize_and_clear(scale_delay_len(ALLPASS_TUNINGS_44K[i], sr) + spread);
        }
        self.send_lp_l = 0.0;
        self.send_lp_r = 0.0;
    }

    pub fn set_mix(&mut self, mix: f32) {
        self.mix_target = sanitize_reverb_mix(mix);
    }

    pub fn set_mix_immediate(&mut self, mix: f32) {
        let m = sanitize_reverb_mix(mix);
        self.mix_target = m;
        self.mix_current = m;
        if m <= 1e-5 {
            self.reset();
        }
    }

    pub fn mix_target(&self) -> f32 {
        self.mix_target
    }

    pub fn reset(&mut self) {
        for c in &mut self.combs_l {
            c.buffer.fill(0.0);
            c.idx = 0;
            c.filterstore = 0.0;
        }
        for c in &mut self.combs_r {
            c.buffer.fill(0.0);
            c.idx = 0;
            c.filterstore = 0.0;
        }
        for ap in &mut self.allpasses_l {
            ap.buffer.fill(0.0);
            ap.idx = 0;
        }
        for ap in &mut self.allpasses_r {
            ap.buffer.fill(0.0);
            ap.idx = 0;
        }
        self.send_lp_l = 0.0;
        self.send_lp_r = 0.0;
    }

    /// Processes a stereo audio block in-place with zero heap allocations.
    pub fn process_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        let frames = left.len().min(right.len());
        if frames == 0 {
            return;
        }
        if self.mix_current <= 1e-5 && self.mix_target <= 1e-5 {
            self.mix_current = 0.0;
            return;
        }

        let mix_alpha = (1.0 / (self.sample_rate as f32 * 0.015)).clamp(0.0005, 0.05);
        // Gentle air-absorption pre-LPF (~7.2 kHz at 48 kHz).
        let send_lp_alpha = (2.0 * std::f32::consts::PI * 7200.0 / self.sample_rate as f32).clamp(0.1, 0.85);

        for i in 0..frames {
            self.mix_current += (self.mix_target - self.mix_current) * mix_alpha;
            if (self.mix_target - self.mix_current).abs() < 1e-5 {
                self.mix_current = self.mix_target;
            }
            let mix = self.mix_current.clamp(0.0, 1.0);

            let dry_l = if left[i].is_finite() { left[i] } else { 0.0 };
            let dry_r = if right[i].is_finite() { right[i] } else { 0.0 };

            let raw_send_l = (0.72 * dry_l + 0.28 * dry_r) * INPUT_GAIN;
            let raw_send_r = (0.72 * dry_r + 0.28 * dry_l) * INPUT_GAIN;
            self.send_lp_l = flush_denormal(self.send_lp_l + send_lp_alpha * (raw_send_l - self.send_lp_l));
            self.send_lp_r = flush_denormal(self.send_lp_r + send_lp_alpha * (raw_send_r - self.send_lp_r));

            let mut out_l = 0.0_f32;
            let mut out_r = 0.0_f32;
            for c in 0..8 {
                out_l += self.combs_l[c].process(self.send_lp_l);
                out_r += self.combs_r[c].process(self.send_lp_r);
            }

            for ap in 0..4 {
                out_l = self.allpasses_l[ap].process(out_l);
                out_r = self.allpasses_r[ap].process(out_r);
            }

            let theta = mix * FRAC_PI_2;
            let dry_gain = theta.cos();
            let wet_gain = theta.sin();

            let mixed_l = dry_l * dry_gain + out_l * wet_gain;
            let mixed_r = dry_r * dry_gain + out_r * wet_gain;
            left[i] = if mixed_l.is_finite() { mixed_l } else { 0.0 };
            right[i] = if mixed_r.is_finite() { mixed_r } else { 0.0 };
        }
    }
}
