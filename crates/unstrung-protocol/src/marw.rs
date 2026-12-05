use crate::error::ProtocolError;

pub const MARW_MAGIC: &[u8; 4] = b"MARW";
pub const MARW_VERSION: u32 = 1;
pub const MARW_HEADER_BYTES: usize = 32;
pub const MARW_INPUT_DIM: usize = 48;
pub const MARW_HIDDEN_DIM: usize = 64;
pub const MARW_OUTPUT_DIM: usize = 8;
pub const MARW_NUM_LAYERS: usize = 3;
pub const MARW_KERNEL_SIZE: usize = 3;
pub const MARW_STATE_DIM: usize = 12;

/// Exact float32 count in MARW v1 payload:
/// W_in (64*48) + b_in (64)
/// + 3 * (W_conv (64*64*3) + b_conv (64) + W_film (128*12) + b_film (128))
/// + W_out (8*64) + b_out (8) + userGainCurve (8) + userBias (8) = 45,720 floats.
pub const MARW_TOTAL_FLOATS: usize = 45_720;
pub const MARW_TOTAL_BYTES: usize = MARW_HEADER_BYTES + MARW_TOTAL_FLOATS * 4;

#[derive(Debug, Clone, PartialEq)]
pub struct MarwHeader {
    pub version: u32,
    pub input_dim: u32,
    pub hidden_dim: u32,
    pub output_dim: u32,
    pub num_layers: u32,
    pub kernel_size: u32,
    pub snapshot_version: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MarwWeights {
    pub header: MarwHeader,
    pub w_in: Vec<f32>,
    pub b_in: Vec<f32>,
    pub w_conv: [Vec<f32>; MARW_NUM_LAYERS],
    pub b_conv: [Vec<f32>; MARW_NUM_LAYERS],
    pub w_film: [Vec<f32>; MARW_NUM_LAYERS],
    pub b_film: [Vec<f32>; MARW_NUM_LAYERS],
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
    pub user_gain_curve: [f32; MARW_OUTPUT_DIM],
    pub user_bias: [f32; MARW_OUTPUT_DIM],
}

impl MarwWeights {
    /// Neutral identity-residual weights (outputs 0.0 residual until personalized).
    pub fn neutral(snapshot_version: u32) -> Self {
        Self {
            header: MarwHeader {
                version: MARW_VERSION,
                input_dim: MARW_INPUT_DIM as u32,
                hidden_dim: MARW_HIDDEN_DIM as u32,
                output_dim: MARW_OUTPUT_DIM as u32,
                num_layers: MARW_NUM_LAYERS as u32,
                kernel_size: MARW_KERNEL_SIZE as u32,
                snapshot_version,
            },
            w_in: vec![0.0; MARW_HIDDEN_DIM * MARW_INPUT_DIM],
            b_in: vec![0.0; MARW_HIDDEN_DIM],
            w_conv: std::array::from_fn(|_| {
                vec![0.0; MARW_HIDDEN_DIM * MARW_HIDDEN_DIM * MARW_KERNEL_SIZE]
            }),
            b_conv: std::array::from_fn(|_| vec![0.0; MARW_HIDDEN_DIM]),
            w_film: std::array::from_fn(|_| vec![0.0; MARW_HIDDEN_DIM * 2 * MARW_STATE_DIM]),
            b_film: std::array::from_fn(|_| vec![0.0; MARW_HIDDEN_DIM * 2]),
            w_out: vec![0.0; MARW_OUTPUT_DIM * MARW_HIDDEN_DIM],
            b_out: vec![0.0; MARW_OUTPUT_DIM],
            user_gain_curve: [1.0; MARW_OUTPUT_DIM],
            user_bias: [0.0; MARW_OUTPUT_DIM],
        }
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ProtocolError> {
        if bytes.len() < MARW_HEADER_BYTES {
            return Err(ProtocolError::InvalidMarwHeader(format!(
                "file too short: {} bytes",
                bytes.len()
            )));
        }
        if &bytes[0..4] != MARW_MAGIC {
            return Err(ProtocolError::InvalidMarwHeader(
                "missing MARW magic bytes".to_string(),
            ));
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
        };
        let header = MarwHeader {
            version: read_u32(4),
            input_dim: read_u32(8),
            hidden_dim: read_u32(12),
            output_dim: read_u32(16),
            num_layers: read_u32(20),
            kernel_size: read_u32(24),
            snapshot_version: read_u32(28),
        };
        if header.version != MARW_VERSION
            || header.input_dim != MARW_INPUT_DIM as u32
            || header.hidden_dim != MARW_HIDDEN_DIM as u32
            || header.output_dim != MARW_OUTPUT_DIM as u32
            || header.num_layers != MARW_NUM_LAYERS as u32
            || header.kernel_size != MARW_KERNEL_SIZE as u32
        {
            return Err(ProtocolError::InvalidMarwHeader(format!(
                "unsupported MARW dimensions: {:?}",
                header
            )));
        }
        let payload = &bytes[MARW_HEADER_BYTES..];
        if payload.len() != MARW_TOTAL_FLOATS * 4 {
            return Err(ProtocolError::InvalidMarwLength {
                expected: MARW_TOTAL_FLOATS,
                actual: payload.len() / 4,
            });
        }

        let mut floats = Vec::with_capacity(MARW_TOTAL_FLOATS);
        for chunk in payload.chunks_exact(4) {
            let v = f32::from_le_bytes(chunk.try_into().unwrap());
            if !v.is_finite() {
                return Err(ProtocolError::InvalidMarwHeader(
                    "non-finite float weight detected".to_string(),
                ));
            }
            floats.push(v);
        }

        let mut cursor = 0usize;
        let mut take = |n: usize| -> Vec<f32> {
            let slice = floats[cursor..cursor + n].to_vec();
            cursor += n;
            slice
        };

        let w_in = take(MARW_HIDDEN_DIM * MARW_INPUT_DIM);
        let b_in = take(MARW_HIDDEN_DIM);
        let mut w_conv_v = Vec::with_capacity(MARW_NUM_LAYERS);
        let mut b_conv_v = Vec::with_capacity(MARW_NUM_LAYERS);
        let mut w_film_v = Vec::with_capacity(MARW_NUM_LAYERS);
        let mut b_film_v = Vec::with_capacity(MARW_NUM_LAYERS);
        for _ in 0..MARW_NUM_LAYERS {
            w_conv_v.push(take(MARW_HIDDEN_DIM * MARW_HIDDEN_DIM * MARW_KERNEL_SIZE));
            b_conv_v.push(take(MARW_HIDDEN_DIM));
            w_film_v.push(take(MARW_HIDDEN_DIM * 2 * MARW_STATE_DIM));
            b_film_v.push(take(MARW_HIDDEN_DIM * 2));
        }
        let w_out = take(MARW_OUTPUT_DIM * MARW_HIDDEN_DIM);
        let b_out = take(MARW_OUTPUT_DIM);
        let gain_v = take(MARW_OUTPUT_DIM);
        let bias_v = take(MARW_OUTPUT_DIM);

        let mut user_gain_curve = [1.0f32; MARW_OUTPUT_DIM];
        user_gain_curve.copy_from_slice(&gain_v);
        let mut user_bias = [0.0f32; MARW_OUTPUT_DIM];
        for (dst, &v) in user_bias.iter_mut().zip(bias_v.iter()) {
            *dst = v.clamp(-0.25, 0.25);
        }

        Ok(Self {
            header,
            w_in,
            b_in,
            w_conv: w_conv_v.try_into().unwrap(),
            b_conv: b_conv_v.try_into().unwrap(),
            w_film: w_film_v.try_into().unwrap(),
            b_film: b_film_v.try_into().unwrap(),
            w_out,
            b_out,
            user_gain_curve,
            user_bias,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(MARW_TOTAL_BYTES);
        out.extend_from_slice(MARW_MAGIC);
        out.extend_from_slice(&self.header.version.to_le_bytes());
        out.extend_from_slice(&self.header.input_dim.to_le_bytes());
        out.extend_from_slice(&self.header.hidden_dim.to_le_bytes());
        out.extend_from_slice(&self.header.output_dim.to_le_bytes());
        out.extend_from_slice(&self.header.num_layers.to_le_bytes());
        out.extend_from_slice(&self.header.kernel_size.to_le_bytes());
        out.extend_from_slice(&self.header.snapshot_version.to_le_bytes());

        let mut push_slice = |s: &[f32]| {
            for &v in s {
                out.extend_from_slice(&v.to_le_bytes());
            }
        };
        push_slice(&self.w_in);
        push_slice(&self.b_in);
        for l in 0..MARW_NUM_LAYERS {
            push_slice(&self.w_conv[l]);
            push_slice(&self.b_conv[l]);
            push_slice(&self.w_film[l]);
            push_slice(&self.b_film[l]);
        }
        push_slice(&self.w_out);
        push_slice(&self.b_out);
        push_slice(&self.user_gain_curve);
        push_slice(&self.user_bias);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::UnstrungConfig;
    use crate::music::ConcertPiece;

    #[test]
    fn marw_round_trip_exact_size() {
        let mut w = MarwWeights::neutral(7);
        w.w_in[0] = 0.25;
        w.user_bias[3] = 0.12;
        let bytes = w.to_bytes();
        assert_eq!(bytes.len(), MARW_TOTAL_BYTES);
        let decoded = MarwWeights::from_bytes(&bytes).expect("decode MARW");
        assert_eq!(decoded, w);
    }

    #[test]
    fn config_redacts_secrets() {
        let mut cfg = UnstrungConfig::default();
        cfg.llm.api_key = "sk-secret".to_string();
        cfg.gpu_worker.api_key = "gpu-secret".to_string();
        let redacted = cfg.redacted();
        assert_eq!(redacted.llm.api_key, "***REDACTED***");
        assert_eq!(redacted.gpu_worker.api_key, "***REDACTED***");
    }

    #[test]
    fn exported_repertoire_json_deserializes() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/repertoire");
        let entries: Vec<_> = std::fs::read_dir(&dir)
            .expect("read assets/repertoire")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "json"))
            .collect();
        assert!(
            entries.len() >= 4,
            "expected at least 4 repertoire files, got {}",
            entries.len()
        );
        for entry in entries {
            let text = std::fs::read_to_string(entry.path()).unwrap();
            let piece: ConcertPiece = serde_json::from_str(&text)
                .unwrap_or_else(|e| panic!("failed {:?}: {}", entry.path(), e));
            assert!(!piece.measures.is_empty());
        }
    }
}
