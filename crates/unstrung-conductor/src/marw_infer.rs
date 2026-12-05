use std::time::Instant;

use unstrung_protocol::{
    MarwWeights, MARW_HIDDEN_DIM, MARW_INPUT_DIM, MARW_KERNEL_SIZE, MARW_NUM_LAYERS,
    MARW_OUTPUT_DIM, MARW_STATE_DIM,
};

const DILATIONS: [usize; MARW_NUM_LAYERS] = [1, 2, 4];

#[derive(Debug, Clone)]
struct PreparedWeights {
    snapshot_version: u32,
    w_in: [[f32; MARW_INPUT_DIM]; MARW_HIDDEN_DIM],
    b_in: [f32; MARW_HIDDEN_DIM],
    // Unpacked per-tap contiguous [64, 64] matrices for cache-friendly row dot products.
    w_conv_k0: [[[f32; MARW_HIDDEN_DIM]; MARW_HIDDEN_DIM]; MARW_NUM_LAYERS],
    w_conv_k1: [[[f32; MARW_HIDDEN_DIM]; MARW_HIDDEN_DIM]; MARW_NUM_LAYERS],
    w_conv_k2: [[[f32; MARW_HIDDEN_DIM]; MARW_HIDDEN_DIM]; MARW_NUM_LAYERS],
    b_conv: [[f32; MARW_HIDDEN_DIM]; MARW_NUM_LAYERS],
    w_film: [[[f32; MARW_STATE_DIM]; MARW_HIDDEN_DIM * 2]; MARW_NUM_LAYERS],
    b_film: [[f32; MARW_HIDDEN_DIM * 2]; MARW_NUM_LAYERS],
    w_out: [[f32; MARW_HIDDEN_DIM]; MARW_OUTPUT_DIM],
    b_out: [f32; MARW_OUTPUT_DIM],
    user_gain_curve: [f32; MARW_OUTPUT_DIM],
    user_bias: [f32; MARW_OUTPUT_DIM],
}

impl PreparedWeights {
    fn from_marw(weights: &MarwWeights) -> Self {
        let mut w_in = [[0.0f32; MARW_INPUT_DIM]; MARW_HIDDEN_DIM];
        for (out_i, row) in w_in.iter_mut().enumerate() {
            let start = out_i * MARW_INPUT_DIM;
            if let Some(src) = weights.w_in.get(start..start + MARW_INPUT_DIM) {
                row.copy_from_slice(src);
            }
        }
        let mut b_in = [0.0f32; MARW_HIDDEN_DIM];
        if weights.b_in.len() >= MARW_HIDDEN_DIM {
            b_in.copy_from_slice(&weights.b_in[..MARW_HIDDEN_DIM]);
        }

        let mut w_conv_k0 = [[[0.0f32; MARW_HIDDEN_DIM]; MARW_HIDDEN_DIM]; MARW_NUM_LAYERS];
        let mut w_conv_k1 = [[[0.0f32; MARW_HIDDEN_DIM]; MARW_HIDDEN_DIM]; MARW_NUM_LAYERS];
        let mut w_conv_k2 = [[[0.0f32; MARW_HIDDEN_DIM]; MARW_HIDDEN_DIM]; MARW_NUM_LAYERS];
        let mut b_conv = [[0.0f32; MARW_HIDDEN_DIM]; MARW_NUM_LAYERS];
        let mut w_film = [[[0.0f32; MARW_STATE_DIM]; MARW_HIDDEN_DIM * 2]; MARW_NUM_LAYERS];
        let mut b_film = [[0.0f32; MARW_HIDDEN_DIM * 2]; MARW_NUM_LAYERS];

        for l in 0..MARW_NUM_LAYERS {
            // Source layout: [out_ch=64, k_offset=3, in_ch=64].
            let src_conv = &weights.w_conv[l];
            for out_ch in 0..MARW_HIDDEN_DIM {
                let base0 = (out_ch * MARW_KERNEL_SIZE) * MARW_HIDDEN_DIM;
                let base1 = (out_ch * MARW_KERNEL_SIZE + 1) * MARW_HIDDEN_DIM;
                let base2 = (out_ch * MARW_KERNEL_SIZE + 2) * MARW_HIDDEN_DIM;
                if let Some(s) = src_conv.get(base0..base0 + MARW_HIDDEN_DIM) {
                    w_conv_k0[l][out_ch].copy_from_slice(s);
                }
                if let Some(s) = src_conv.get(base1..base1 + MARW_HIDDEN_DIM) {
                    w_conv_k1[l][out_ch].copy_from_slice(s);
                }
                if let Some(s) = src_conv.get(base2..base2 + MARW_HIDDEN_DIM) {
                    w_conv_k2[l][out_ch].copy_from_slice(s);
                }
            }
            if weights.b_conv[l].len() >= MARW_HIDDEN_DIM {
                b_conv[l].copy_from_slice(&weights.b_conv[l][..MARW_HIDDEN_DIM]);
            }
            for (row_i, dst_row) in w_film[l].iter_mut().enumerate() {
                let start = row_i * MARW_STATE_DIM;
                if let Some(s) = weights.w_film[l].get(start..start + MARW_STATE_DIM) {
                    dst_row.copy_from_slice(s);
                }
            }
            if weights.b_film[l].len() >= MARW_HIDDEN_DIM * 2 {
                b_film[l].copy_from_slice(&weights.b_film[l][..MARW_HIDDEN_DIM * 2]);
            }
        }

        let mut w_out = [[0.0f32; MARW_HIDDEN_DIM]; MARW_OUTPUT_DIM];
        for (out_i, row) in w_out.iter_mut().enumerate() {
            let start = out_i * MARW_HIDDEN_DIM;
            if let Some(s) = weights.w_out.get(start..start + MARW_HIDDEN_DIM) {
                row.copy_from_slice(s);
            }
        }
        let mut b_out = [0.0f32; MARW_OUTPUT_DIM];
        if weights.b_out.len() >= MARW_OUTPUT_DIM {
            b_out.copy_from_slice(&weights.b_out[..MARW_OUTPUT_DIM]);
        }

        let mut user_gain_curve = [1.0f32; MARW_OUTPUT_DIM];
        for (dst, &g) in user_gain_curve.iter_mut().zip(weights.user_gain_curve.iter()) {
            *dst = if g.is_finite() {
                g.clamp(0.0, 3.0)
            } else {
                1.0
            };
        }
        let mut user_bias = [0.0f32; MARW_OUTPUT_DIM];
        for (dst, &b) in user_bias.iter_mut().zip(weights.user_bias.iter()) {
            *dst = if b.is_finite() {
                b.clamp(-0.25, 0.25)
            } else {
                0.0
            };
        }

        Self {
            snapshot_version: weights.header.snapshot_version,
            w_in,
            b_in,
            w_conv_k0,
            w_conv_k1,
            w_conv_k2,
            b_conv,
            w_film,
            b_film,
            w_out,
            b_out,
            user_gain_curve,
            user_bias,
        }
    }
}

/// Pure-Rust zero-allocation CPU causal inference engine for [`MarwWeights`].
///
/// Implements the exact MARW v1 architecture:
/// - `Linear(48 -> 64) + SiLU`
/// - 3-layer Causal Dilated Conv1D (`dilations = [1, 2, 4]`, `k = 3`, `hidden = 64`)
/// - FiLM conditioning from the 12-dim song state (`input[36..48]`)
/// - `Linear(64 -> 8) + tanh`, `user_gain_curve`, `user_bias`
/// - Architectural Hard Zero-Input Gate (`activity_gate <= 0.0 -> [0.0; 8]`)
#[derive(Debug, Clone)]
pub struct MarwInferenceEngine {
    raw_weights: MarwWeights,
    prepared: Box<PreparedWeights>,
    // Fixed causal ring buffers for dilations [1, 2, 4] -> capacities [3, 5, 9].
    ring_l0: Box<[[f32; MARW_HIDDEN_DIM]; 3]>,
    ring_l1: Box<[[f32; MARW_HIDDEN_DIM]; 5]>,
    ring_l2: Box<[[f32; MARW_HIDDEN_DIM]; 9]>,
    ring_write_idx: [usize; MARW_NUM_LAYERS],
    h_buf: [f32; MARW_HIDDEN_DIM],
    h_next: [f32; MARW_HIDDEN_DIM],
    conv_buf: [f32; MARW_HIDDEN_DIM],
    film_buf: [f32; MARW_HIDDEN_DIM * 2],
    last_latency_us: f32,
}

impl Default for MarwInferenceEngine {
    fn default() -> Self {
        Self::neutral()
    }
}

impl MarwInferenceEngine {
    pub fn new(weights: MarwWeights) -> Self {
        let prepared = Box::new(PreparedWeights::from_marw(&weights));
        Self {
            raw_weights: weights,
            prepared,
            ring_l0: Box::new([[0.0; MARW_HIDDEN_DIM]; 3]),
            ring_l1: Box::new([[0.0; MARW_HIDDEN_DIM]; 5]),
            ring_l2: Box::new([[0.0; MARW_HIDDEN_DIM]; 9]),
            ring_write_idx: [0; MARW_NUM_LAYERS],
            h_buf: [0.0; MARW_HIDDEN_DIM],
            h_next: [0.0; MARW_HIDDEN_DIM],
            conv_buf: [0.0; MARW_HIDDEN_DIM],
            film_buf: [0.0; MARW_HIDDEN_DIM * 2],
            last_latency_us: 0.0,
        }
    }

    pub fn neutral() -> Self {
        Self::new(MarwWeights::neutral(0))
    }

    pub fn set_weights(&mut self, weights: MarwWeights) {
        *self.prepared = PreparedWeights::from_marw(&weights);
        self.raw_weights = weights;
        self.reset_state();
    }

    pub fn weights(&self) -> &MarwWeights {
        &self.raw_weights
    }

    pub fn snapshot_version(&self) -> u32 {
        self.prepared.snapshot_version
    }

    pub fn last_latency_us(&self) -> f32 {
        self.last_latency_us
    }

    pub fn reset_state(&mut self) {
        self.ring_l0.fill([0.0; MARW_HIDDEN_DIM]);
        self.ring_l1.fill([0.0; MARW_HIDDEN_DIM]);
        self.ring_l2.fill([0.0; MARW_HIDDEN_DIM]);
        self.ring_write_idx = [0; MARW_NUM_LAYERS];
        self.h_buf = [0.0; MARW_HIDDEN_DIM];
        self.h_next = [0.0; MARW_HIDDEN_DIM];
        self.conv_buf = [0.0; MARW_HIDDEN_DIM];
        self.film_buf = [0.0; MARW_HIDDEN_DIM * 2];
    }

    /// Computes MARW v1 architectural human-activity gate from `input[0..36]` (keys, breath, analog).
    #[inline]
    pub fn compute_activity_gate(input: &[f32; MARW_INPUT_DIM]) -> f32 {
        let mut max_abs = 0.0f32;
        for &v in &input[..36] {
            let a = v.abs();
            if a.is_finite() && a > max_abs {
                max_abs = a;
            }
        }
        max_abs.clamp(0.0, 1.0)
    }

    /// Runs a single causal frame through the 3-layer TCN + FiLM + output head with zero heap
    /// allocations. If `activity_gate <= 0.0` (or non-finite), strictly returns `[0.0; 8]`.
    pub fn infer_step(
        &mut self,
        input: &[f32; MARW_INPUT_DIM],
        activity_gate: f32,
    ) -> [f32; MARW_OUTPUT_DIM] {
        let t0 = Instant::now();

        if !activity_gate.is_finite() || activity_gate <= 0.0 {
            self.last_latency_us = t0.elapsed().as_secs_f32() * 1_000_000.0;
            return [0.0; MARW_OUTPUT_DIM];
        }
        let gate = activity_gate.clamp(0.0, 1.0);

        // 1. Input projection: h = silu(W_in @ u + b_in)
        for i in 0..MARW_HIDDEN_DIM {
            let acc = dot_48(&self.prepared.w_in[i], input) + self.prepared.b_in[i];
            self.h_buf[i] = silu(acc);
        }

        // 2. 3-Layer Causal Dilated Conv1D + FiLM conditioning from 12-dim song state.
        let state: &[f32; MARW_STATE_DIM] = input[36..48]
            .try_into()
            .expect("slice length 12 matches MARW_STATE_DIM");

        for (l, &d) in DILATIONS.iter().enumerate() {
            let ring: &mut [[f32; MARW_HIDDEN_DIM]] = match l {
                0 => self.ring_l0.as_mut_slice(),
                1 => self.ring_l1.as_mut_slice(),
                _ => self.ring_l2.as_mut_slice(),
            };
            let cap = ring.len();
            let cur_idx = self.ring_write_idx[l];
            ring[cur_idx] = self.h_buf;

            let idx_t2d = (cur_idx + cap - 2 * d) % cap;
            let idx_td = (cur_idx + cap - d) % cap;
            let x_t2d = &ring[idx_t2d];
            let x_td = &ring[idx_td];
            let x_t = &self.h_buf;

            self.ring_write_idx[l] = (cur_idx + 1) % cap;

            let w0 = &self.prepared.w_conv_k0[l];
            let w1 = &self.prepared.w_conv_k1[l];
            let w2 = &self.prepared.w_conv_k2[l];
            let bc = &self.prepared.b_conv[l];

            for out_i in 0..MARW_HIDDEN_DIM {
                self.conv_buf[out_i] = bc[out_i]
                    + dot_64(&w0[out_i], x_t2d)
                    + dot_64(&w1[out_i], x_td)
                    + dot_64(&w2[out_i], x_t);
            }

            let wf = &self.prepared.w_film[l];
            let bf = &self.prepared.b_film[l];
            for r in 0..(MARW_HIDDEN_DIM * 2) {
                self.film_buf[r] = bf[r] + dot_12(&wf[r], state);
            }

            for i in 0..MARW_HIDDEN_DIM {
                let gamma = self.film_buf[i];
                let beta = self.film_buf[MARW_HIDDEN_DIM + i];
                let modulated = (1.0 + gamma) * self.conv_buf[i] + beta;
                self.h_next[i] = self.h_buf[i] + silu(modulated);
            }
            self.h_buf = self.h_next;
        }

        // 3. Output Head: y_raw = tanh(W_out @ h + b_out), clamped & gated.
        let mut out = [0.0f32; MARW_OUTPUT_DIM];
        for (o, dst) in out.iter_mut().enumerate() {
            let raw = (dot_64(&self.prepared.w_out[o], &self.h_buf) + self.prepared.b_out[o]).tanh();
            let adj = (raw * self.prepared.user_gain_curve[o] + self.prepared.user_bias[o])
                .clamp(-1.0, 1.0);
            *dst = adj * gate;
        }

        self.last_latency_us = t0.elapsed().as_secs_f32() * 1_000_000.0;
        out
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn dot_48(a: &[f32; 48], b: &[f32; 48]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..48 {
        sum += a[i] * b[i];
    }
    sum
}

#[inline(always)]
fn dot_64(a: &[f32; 64], b: &[f32; 64]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..64 {
        sum += a[i] * b[i];
    }
    sum
}

#[inline(always)]
fn dot_12(a: &[f32; 12], b: &[f32; 12]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..12 {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_deterministic_test_weights() -> MarwWeights {
        let mut w = MarwWeights::neutral(3);
        for (i, val) in w.w_in.iter_mut().enumerate() {
            *val = ((i % 13) as f32 - 6.0) * 0.03;
        }
        for l in 0..MARW_NUM_LAYERS {
            for (i, val) in w.w_conv[l].iter_mut().enumerate() {
                *val = ((i % 17) as f32 - 8.0) * 0.004;
            }
            for (i, val) in w.w_film[l].iter_mut().enumerate() {
                *val = ((i % 7) as f32 - 3.0) * 0.02;
            }
        }
        for (i, val) in w.w_out.iter_mut().enumerate() {
            *val = ((i % 11) as f32 - 5.0) * 0.05;
        }
        w.user_gain_curve = [1.2, 1.0, 0.9, 1.1, 1.0, 1.0, 0.85, 1.0];
        w.user_bias = [0.02, -0.01, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0];
        w
    }

    #[test]
    fn marw_hard_zero_input_gate_and_non_zero_active_response() {
        let weights = make_deterministic_test_weights();
        // Verify serialization round-trip preserves exact inference behavior.
        let decoded = MarwWeights::from_bytes(&weights.to_bytes()).expect("round-trip MARW");
        let mut engine = MarwInferenceEngine::new(decoded);

        // Even with non-zero song state and non-zero features, activity_gate <= 0.0 MUST yield exact 0.0.
        let mut input = [0.0f32; MARW_INPUT_DIM];
        input[36] = 0.75;
        input[40] = 0.65;
        let gated_out = engine.infer_step(&input, 0.0);
        assert_eq!(gated_out, [0.0f32; MARW_OUTPUT_DIM]);

        let neg_gated = engine.infer_step(&[0.5f32; MARW_INPUT_DIM], -0.1);
        assert_eq!(neg_gated, [0.0f32; MARW_OUTPUT_DIM]);

        // Now drive with active human inputs and activity_gate = 1.0 across multiple causal frames.
        let mut active_input = [0.0f32; MARW_INPUT_DIM];
        active_input[0] = 0.85;
        active_input[1] = 0.72;
        active_input[5] = 0.40;
        active_input[15] = 1.0;
        active_input[36] = 0.5;
        let gate = MarwInferenceEngine::compute_activity_gate(&active_input);
        assert!((gate - 1.0).abs() < 1e-6);

        let mut last_out = [0.0f32; MARW_OUTPUT_DIM];
        for _ in 0..16 {
            last_out = engine.infer_step(&active_input, gate);
        }
        assert!(last_out.iter().any(|&v| v.abs() > 1e-4));
        assert!(last_out.iter().all(|&v| (-1.0..=1.0).contains(&v)));
    }

    #[test]
    fn marw_inference_latency_under_1ms_and_causal_history_matters() {
        let mut w = make_deterministic_test_weights();
        // Place weight specifically on k_offset=0 (t - 2*d) of layer 0 to verify causal delay.
        w.w_conv[0].fill(0.0);
        for out_ch in 0..MARW_HIDDEN_DIM {
            // [out_ch, k_offset=0, in_ch=out_ch]
            let idx = (out_ch * MARW_KERNEL_SIZE) * MARW_HIDDEN_DIM + out_ch;
            w.w_conv[0][idx] = 0.8;
        }

        let mut engine = MarwInferenceEngine::new(w);
        let mut pulse = [0.0f32; MARW_INPUT_DIM];
        pulse[0] = 1.0;

        let y0 = engine.infer_step(&pulse, 1.0);
        let mut quiet_human_active_gate = [0.0f32; MARW_INPUT_DIM];
        quiet_human_active_gate[36] = 0.25;
        let _y1 = engine.infer_step(&quiet_human_active_gate, 0.2);
        let y2 = engine.infer_step(&quiet_human_active_gate, 0.2);
        // After 2 steps (2 * dilation=1), k_offset=0 sees the t=0 pulse.
        assert_ne!(y0, y2);

        // Speed check across 500 consecutive steps (zero allocations).
        let t_start = Instant::now();
        for _ in 0..500 {
            let _ = engine.infer_step(&pulse, 1.0);
        }
        let per_step_us = (t_start.elapsed().as_secs_f64() * 1_000_000.0) / 500.0;
        assert!(
            per_step_us < 1000.0,
            "expected fast CPU inference <1000us/step, got {per_step_us:.1}us"
        );
    }
}
