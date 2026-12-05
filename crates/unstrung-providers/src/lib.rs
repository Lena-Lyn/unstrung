pub mod config_loader;
pub mod error;
pub mod gpu_client;
pub(crate) mod http_util;
pub mod llm;
pub mod store;

pub use config_loader::{
    LoadedConfig, default_user_config_path, load_config, load_config_from, load_config_with,
    locale_tag, parse_locale_str, preserve_redacted_secrets, resolve_gpu_api_key,
    resolve_llm_api_key, save_user_config, validate_config,
};
pub use error::ProviderError;
pub use gpu_client::{
    AudioSeparationResult, CalibrateRequest, CalibrateResponse, DpoRequest, DpoResponse,
    DpoTrajectory, GpuWorkerClient, SeparatedStemInfo, TrainingMetrics,
    decode_and_validate_marw_base64,
};
pub use llm::{
    BranchRequest, OpenAiLlmProvider, StoryboardRequest, TextComposeRequest, TextComposeResult,
    extract_json_object, parse_branch_generation_json, parse_models_response,
    parse_song_analysis_json, parse_storyboard_plan_json, parse_text_compose_json,
};
pub use store::{
    PieceMetaPatch, PieceVersionInfo, RecordingSummary, RepertoireFilter, RepertoireStore,
    SeedReport, piece_to_summary,
};
