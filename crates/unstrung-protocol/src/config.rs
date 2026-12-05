use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum Locale {
    #[serde(rename = "zh-CN")]
    #[default]
    ZhCn,
    #[serde(rename = "en-US")]
    EnUs,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct UnstrungConfig {
    pub locale: Locale,
    pub server: ServerConfig,
    pub storage: StorageConfig,
    pub audio: AudioConfig,
    pub soundbanks: Vec<SoundBankEntry>,
    pub llm: LlmConfig,
    pub gpu_worker: GpuWorkerConfig,
}

impl Default for UnstrungConfig {
    fn default() -> Self {
        Self {
            locale: Locale::ZhCn,
            server: ServerConfig::default(),
            storage: StorageConfig::default(),
            audio: AudioConfig::default(),
            soundbanks: Vec::new(),
            llm: LlmConfig::default(),
            gpu_worker: GpuWorkerConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub osc_bind_addr: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:17888".to_string(),
            osc_bind_addr: "127.0.0.1:17899".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct StorageConfig {
    pub data_dir: String,
    pub repertoire_seed_dir: String,
    pub soundbank_dir: String,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            data_dir: "./data".to_string(),
            repertoire_seed_dir: "./assets/repertoire".to_string(),
            soundbank_dir: "./assets/soundbanks".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AudioConfig {
    pub output_device: String,
    pub input_device: String,
    pub sample_rate: u32,
    pub buffer_frames: u32,
    pub mlock_samples: bool,
    /// Concert hall stereo reverb wet mix (0.0 = dry, 0.24 = studio concert hall, 1.0 = wet).
    pub reverb_mix: f32,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            output_device: String::new(),
            input_device: String::new(),
            sample_rate: 48_000,
            buffer_frames: 64,
            mlock_samples: false,
            reverb_mix: 0.24,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum InstrumentCategory {
    #[default]
    Keyboard,
    BowedString,
    PluckedString,
    Bass,
    Woodwind,
    Brass,
    Percussion,
    Synth,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SoundBankFormat {
    Sf2,
    Sfz,
    Exs24,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SoundBankEntry {
    pub channel: u8,
    pub instrument: String,
    pub name: String,
    #[serde(default)]
    pub category: InstrumentCategory,
    pub format: SoundBankFormat,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_path: Option<String>,
    #[serde(default)]
    pub program: u8,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum LlmMode {
    Disabled,
    #[default]
    OpenaiCompatible,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct LlmConfig {
    pub mode: LlmMode,
    pub endpoint: String,
    pub model: String,
    pub api_key: String,
    pub api_key_env: String,
    pub timeout_ms: u64,
    /// When true, includes `chat_template_kwargs: { enable_thinking: false }` for compatible
    /// local reasoning servers to avoid multi-thousand-token thinking loops on low-latency calls.
    pub disable_thinking: bool,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            mode: LlmMode::OpenaiCompatible,
            endpoint: String::new(),
            model: String::new(),
            api_key: String::new(),
            api_key_env: "UNSTRUNG_LLM_API_KEY".to_string(),
            timeout_ms: 60_000,
            disable_thinking: false,
        }
    }
}

impl LlmConfig {
    /// Returns a copy safe to send over HTTP/WS (strips raw secret keys).
    pub fn redacted(&self) -> Self {
        let mut copy = self.clone();
        if !copy.api_key.is_empty() {
            copy.api_key = "***REDACTED***".to_string();
        }
        copy
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct GpuWorkerConfig {
    pub endpoint: String,
    pub api_key: String,
    pub api_key_env: String,
    pub timeout_ms: u64,
}

impl Default for GpuWorkerConfig {
    fn default() -> Self {
        Self {
            endpoint: String::new(),
            api_key: String::new(),
            api_key_env: "UNSTRUNG_GPU_WORKER_KEY".to_string(),
            timeout_ms: 120_000,
        }
    }
}

impl GpuWorkerConfig {
    pub fn redacted(&self) -> Self {
        let mut copy = self.clone();
        if !copy.api_key.is_empty() {
            copy.api_key = "***REDACTED***".to_string();
        }
        copy
    }
}

impl UnstrungConfig {
    pub fn redacted(&self) -> Self {
        let mut copy = self.clone();
        copy.llm = self.llm.redacted();
        copy.gpu_worker = self.gpu_worker.redacted();
        copy
    }
}
