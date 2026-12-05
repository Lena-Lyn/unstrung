use std::collections::VecDeque;
use std::f32::consts::PI;

use unstrung_protocol::PhraseShapingConfig;

/// Reason a strike was accepted or gated by [`PhraseElasticGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateDecisionReason {
    /// First strike after idle or reset — always accepted with zero lag.
    FirstStrike,
    /// Normal rhythmic step accepted beyond the elastic/burst threshold.
    Accepted,
    /// Suppressed mechanical burst faster than `min_step_guard_ms`.
    SuppressedBurst,
    /// Held momentarily while proportionally honoring a longer score note duration.
    ElasticRhythmicHold,
}

/// Output decision returned by [`PhraseElasticGate::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticGateDecision {
    pub should_advance: bool,
    pub reason: GateDecisionReason,
    pub iki_ms: f32,
    pub smoothed_iki_ms: f32,
    pub effective_guard_ms: f32,
    pub suggested_duration_ms: f32,
    pub wpm_estimate: f32,
}

/// Adaptive inter-keystroke rhythmic gate eliminating mechanical "machine-gun" stepping.
///
/// Tracks recent inter-keystroke intervals (IKI), suppresses sub-threshold bursts shorter than
/// `min_step_guard_ms`, and proportionally stretches the minimum step window when sustaining
/// longer score note durations according to `elastic_quantize_strength`.
#[derive(Debug, Clone)]
pub struct PhraseElasticGate {
    last_accepted_ms: Option<f64>,
    recent_ikis: VecDeque<f32>,
    smoothed_iki_ms: f32,
    burst_suppressed_count: u64,
    accepted_count: u64,
}

impl Default for PhraseElasticGate {
    fn default() -> Self {
        Self::new()
    }
}

impl PhraseElasticGate {
    const IKI_HISTORY_LEN: usize = 8;
    const DEFAULT_IKI_MS: f32 = 220.0;
    const PHRASE_BREATH_RESET_MS: f32 = 1600.0;

    pub fn new() -> Self {
        Self {
            last_accepted_ms: None,
            recent_ikis: VecDeque::with_capacity(Self::IKI_HISTORY_LEN),
            smoothed_iki_ms: Self::DEFAULT_IKI_MS,
            burst_suppressed_count: 0,
            accepted_count: 0,
        }
    }

    pub fn reset(&mut self) {
        self.last_accepted_ms = None;
        self.recent_ikis.clear();
        self.smoothed_iki_ms = Self::DEFAULT_IKI_MS;
    }

    pub fn smoothed_iki_ms(&self) -> f32 {
        self.smoothed_iki_ms
    }

    pub fn estimated_wpm(&self) -> f32 {
        let clamped = self.smoothed_iki_ms.clamp(50.0, 1200.0);
        12_000.0 / clamped
    }

    pub fn burst_suppressed_count(&self) -> u64 {
        self.burst_suppressed_count
    }

    pub fn accepted_count(&self) -> u64 {
        self.accepted_count
    }

    /// Evaluates whether an input trigger at `now_ms` should advance to the next musical step.
    ///
    /// - `current_step_beats`: rhythmic duration (in beats) of the currently sounding step.
    /// - `reference_beats`: nominal beat value corresponding to one normal strike (e.g. `0.5` or `1.0`).
    pub fn evaluate(
        &mut self,
        now_ms: f64,
        current_step_beats: f32,
        reference_beats: f32,
        cfg: &PhraseShapingConfig,
    ) -> ElasticGateDecision {
        let guard_floor = cfg.min_step_guard_ms.clamp(0.0, 600.0);
        let elastic_strength = cfg.elastic_quantize_strength.clamp(0.0, 1.0);
        let ref_beats = reference_beats.max(0.125);
        let step_beats = current_step_beats.max(0.125);
        let beat_ratio = (step_beats / ref_beats).clamp(0.25, 4.0);

        let Some(prev_ms) = self.last_accepted_ms else {
            self.last_accepted_ms = Some(now_ms);
            self.accepted_count += 1;
            let suggested_dur = self.compute_suggested_duration(beat_ratio, elastic_strength);
            return ElasticGateDecision {
                should_advance: true,
                reason: GateDecisionReason::FirstStrike,
                iki_ms: self.smoothed_iki_ms,
                smoothed_iki_ms: self.smoothed_iki_ms,
                effective_guard_ms: guard_floor,
                suggested_duration_ms: suggested_dur,
                wpm_estimate: self.estimated_wpm(),
            };
        };

        let dt_ms = (now_ms - prev_ms).max(0.0) as f32;

        // Hard anti-machine-gun guard: block sub-threshold mechanical key chatter / bursts.
        if dt_ms < guard_floor {
            self.burst_suppressed_count += 1;
            let suggested_dur = self.compute_suggested_duration(beat_ratio, elastic_strength);
            return ElasticGateDecision {
                should_advance: false,
                reason: GateDecisionReason::SuppressedBurst,
                iki_ms: dt_ms,
                smoothed_iki_ms: self.smoothed_iki_ms,
                effective_guard_ms: guard_floor,
                suggested_duration_ms: suggested_dur,
                wpm_estimate: self.estimated_wpm(),
            };
        }

        // If user paused for a natural phrase breath, accept immediately without rhythmic hold.
        if dt_ms >= Self::PHRASE_BREATH_RESET_MS {
            self.push_iki(dt_ms.clamp(guard_floor.max(45.0), 1200.0));
            self.last_accepted_ms = Some(now_ms);
            self.accepted_count += 1;
            let suggested_dur = self.compute_suggested_duration(beat_ratio, elastic_strength);
            return ElasticGateDecision {
                should_advance: true,
                reason: GateDecisionReason::Accepted,
                iki_ms: dt_ms,
                smoothed_iki_ms: self.smoothed_iki_ms,
                effective_guard_ms: guard_floor,
                suggested_duration_ms: suggested_dur,
                wpm_estimate: self.estimated_wpm(),
            };
        }

        // Compute elastic rhythmic guard proportional to the score step's duration ratio.
        let extra_hold_ms = if beat_ratio > 1.0 {
            let scaled = self.smoothed_iki_ms * (beat_ratio - 1.0) * 0.65;
            elastic_strength * scaled.min(500.0)
        } else {
            0.0
        };
        let effective_guard_ms = guard_floor + extra_hold_ms;

        if dt_ms < effective_guard_ms {
            self.burst_suppressed_count += 1;
            let suggested_dur = self.compute_suggested_duration(beat_ratio, elastic_strength);
            return ElasticGateDecision {
                should_advance: false,
                reason: GateDecisionReason::ElasticRhythmicHold,
                iki_ms: dt_ms,
                smoothed_iki_ms: self.smoothed_iki_ms,
                effective_guard_ms,
                suggested_duration_ms: suggested_dur,
                wpm_estimate: self.estimated_wpm(),
            };
        }

        self.push_iki(dt_ms.clamp(45.0, 1200.0));
        self.last_accepted_ms = Some(now_ms);
        self.accepted_count += 1;
        let suggested_dur = self.compute_suggested_duration(beat_ratio, elastic_strength);

        ElasticGateDecision {
            should_advance: true,
            reason: GateDecisionReason::Accepted,
            iki_ms: dt_ms,
            smoothed_iki_ms: self.smoothed_iki_ms,
            effective_guard_ms,
            suggested_duration_ms: suggested_dur,
            wpm_estimate: self.estimated_wpm(),
        }
    }

    fn push_iki(&mut self, iki_ms: f32) {
        if self.recent_ikis.len() >= Self::IKI_HISTORY_LEN {
            self.recent_ikis.pop_front();
        }
        self.recent_ikis.push_back(iki_ms);
        // Weighted average giving slightly more weight to recent strokes while smoothing outliers.
        let sum: f32 = self.recent_ikis.iter().sum();
        let mean = sum / self.recent_ikis.len() as f32;
        self.smoothed_iki_ms = self.smoothed_iki_ms * 0.35 + mean * 0.65;
    }

    fn compute_suggested_duration(&self, beat_ratio: f32, elastic_strength: f32) -> f32 {
        let proportional = self.smoothed_iki_ms * beat_ratio;
        let raw = self.smoothed_iki_ms;
        (raw * (1.0 - elastic_strength) + proportional * elastic_strength).clamp(40.0, 4000.0)
    }
}

/// Voice hierarchy role used by [`PhraseArcShaper`] for melody vs accompaniment separation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceRole {
    MelodyTop,
    MelodyInner,
    Accompaniment,
    BassAnchor,
}

/// Contextual dynamics parameters for shaping a single MIDI note velocity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhraseVelocityContext {
    pub base_velocity: u8,
    /// Normalized position inside the phrase (`0.0..=1.0`).
    pub phrase_pos: f32,
    /// Beat offset within current measure (`0.0..beats_per_measure`).
    pub beat_in_measure: f32,
    /// Active simultaneous fingers (`1..=5`).
    pub finger_count: u8,
    /// Recent inter-keystroke interval (ms).
    pub iki_ms: f32,
    /// Normalized human strike energy (`0.0..=1.0`).
    pub velocity_proxy: f32,
    pub role: VoiceRole,
}

/// Computes expressive musical dynamics over phrase arcs, separating melody from accompaniment
/// and eliminating flat mechanical keyboard velocity.
#[derive(Debug, Clone, Copy, Default)]
pub struct PhraseArcShaper;

impl PhraseArcShaper {
    /// Asymmetric smooth phrase-arc envelope (`0.30` soft entry -> `1.00` climax swell at `0.62` ->
    /// `0.35` natural phrase-tail tapering).
    pub fn arc_curve_sample(phrase_pos: f32) -> f32 {
        let pos = phrase_pos.clamp(0.0, 1.0);
        const PEAK: f32 = 0.62;
        if pos <= PEAK {
            let t = pos / PEAK;
            0.30 + 0.70 * 0.5 * (1.0 - (PI * t).cos())
        } else {
            let t = (pos - PEAK) / (1.0 - PEAK);
            0.35 + 0.65 * 0.5 * (1.0 + (PI * t).cos())
        }
    }

    /// Computes final MIDI velocity clamped strictly inside `[velocity_min, velocity_max]`.
    pub fn shape_velocity(ctx: &PhraseVelocityContext, cfg: &PhraseShapingConfig) -> u8 {
        let vmin = cfg.velocity_min.min(cfg.velocity_max).max(1);
        let vmax = cfg.velocity_max.max(cfg.velocity_min).min(127);

        let arc = Self::arc_curve_sample(ctx.phrase_pos);
        let arc_depth = cfg.phrase_arc_depth.clamp(0.0, 1.0);
        // Center around ~1.0 while swinging from soft entry (~0.82) to climax (~1.36) at depth=1.0.
        let arc_mult = 1.0 + arc_depth * ((arc - 0.52) * 0.80);

        // Subtle metrical pulse: downbeats breathe slightly warmer than weak offbeats.
        let beat_frac = ctx.beat_in_measure.rem_euclid(1.0);
        let metric_mult = if ctx.beat_in_measure < 0.12 {
            1.05
        } else if beat_frac < 0.08 {
            1.02
        } else {
            0.97
        };

        // IKI & multi-finger expressive multiplier.
        let iki_clamped = ctx.iki_ms.clamp(60.0, 900.0);
        let iki_norm = (900.0 - iki_clamped) / 840.0; // faster deliberate energy -> higher
        let iki_mult = 0.90 + 0.22 * iki_norm;
        let finger_mult = 1.0 + ((ctx.finger_count.clamp(1, 5) - 1) as f32) * 0.04;
        let proxy_mult = 0.84 + 0.34 * ctx.velocity_proxy.clamp(0.0, 1.0);

        // Melody projection vs accompaniment separation.
        let lift = cfg.melody_lift.clamp(0.0, 1.0);
        let role_mult = match ctx.role {
            VoiceRole::MelodyTop => 1.0 + lift * 0.36,
            VoiceRole::MelodyInner => 1.0 - lift * 0.12,
            VoiceRole::BassAnchor => 1.0 - lift * 0.14,
            VoiceRole::Accompaniment => 1.0 - lift * 0.30,
        };

        let raw = ctx.base_velocity as f32
            * arc_mult
            * metric_mult
            * iki_mult
            * finger_mult
            * proxy_mult
            * role_mult;

        (raw.round() as i32).clamp(vmin as i32, vmax as i32) as u8
    }

    /// Shapes an entire sequence of flat velocities across a phrase (`0..len`) for inspection or
    /// batch arrangement.
    pub fn shape_phrase_slice(
        base_velocities: &[u8],
        role: VoiceRole,
        finger_count: u8,
        iki_ms: f32,
        velocity_proxy: f32,
        cfg: &PhraseShapingConfig,
    ) -> Vec<u8> {
        let len = base_velocities.len();
        if len == 0 {
            return Vec::new();
        }
        let denom = (len.saturating_sub(1)).max(1) as f32;
        base_velocities
            .iter()
            .enumerate()
            .map(|(i, &base)| {
                let ctx = PhraseVelocityContext {
                    base_velocity: base,
                    phrase_pos: i as f32 / denom,
                    beat_in_measure: (i % 4) as f32,
                    finger_count,
                    iki_ms,
                    velocity_proxy,
                    role,
                };
                Self::shape_velocity(&ctx, cfg)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elastic_gate_blocks_machine_gun_bursts_and_honors_long_notes() {
        let mut gate = PhraseElasticGate::new();
        let cfg = PhraseShapingConfig {
            min_step_guard_ms: 85.0,
            elastic_quantize_strength: 0.80,
            ..PhraseShapingConfig::default()
        };

        // Simulate 10 rapid 20ms keystrokes over 180ms on 0.5-beat notes.
        let mut advances = 0usize;
        for i in 0..10 {
            let t = i as f64 * 20.0;
            let dec = gate.evaluate(t, 0.5, 0.5, &cfg);
            if dec.should_advance {
                advances += 1;
            }
        }
        // Only t=0, t=100ms (dt=100 >= 85) should advance -> 2 advances out of 10 rapid hits!
        assert!(
            advances <= 3,
            "expected burst suppression <= 3 advances, got {advances}"
        );

        // Long 2.0-beat note should stretch the rhythmic hold above min_step_guard_ms.
        gate.reset();
        let _ = gate.evaluate(0.0, 2.0, 0.5, &cfg);
        let d_short = gate.evaluate(100.0, 2.0, 0.5, &cfg);
        assert!(!d_short.should_advance);
        assert_eq!(d_short.reason, GateDecisionReason::ElasticRhythmicHold);
        assert!(d_short.effective_guard_ms > cfg.min_step_guard_ms);
    }

    #[test]
    fn phrase_arc_shaper_produces_dynamic_swell_and_melody_separation() {
        let cfg = PhraseShapingConfig {
            phrase_arc_depth: 0.85,
            melody_lift: 0.60,
            velocity_min: 40,
            velocity_max: 115,
            ..PhraseShapingConfig::default()
        };

        let flat_input = vec![75u8; 9];
        let mel_vels = PhraseArcShaper::shape_phrase_slice(
            &flat_input,
            VoiceRole::MelodyTop,
            2,
            220.0,
            0.65,
            &cfg,
        );
        let acc_vels = PhraseArcShaper::shape_phrase_slice(
            &flat_input,
            VoiceRole::Accompaniment,
            2,
            220.0,
            0.65,
            &cfg,
        );

        let mel_min = *mel_vels.iter().min().unwrap();
        let mel_max = *mel_vels.iter().max().unwrap();
        assert!(
            mel_max - mel_min >= 18,
            "expected clear dynamic arc variance, got min={mel_min}, max={mel_max}, curve={mel_vels:?}"
        );
        // Peak should occur near the climax region (~0.62 -> index 5 or 6), louder than entry and tail.
        assert!(mel_vels[5] > mel_vels[0]);
        assert!(mel_vels[5] > mel_vels[8]);

        // Melody must consistently sing louder than accompaniment at every phrase point.
        for (m, a) in mel_vels.iter().zip(acc_vels.iter()) {
            assert!(m > a, "expected melody {m} > accompaniment {a}");
        }
        // Clamped within configured bounds.
        for &v in mel_vels.iter().chain(acc_vels.iter()) {
            assert!((cfg.velocity_min..=cfg.velocity_max).contains(&v));
        }
    }
}
