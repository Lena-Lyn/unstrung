use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use unstrung_protocol::{GpuWorkerConfig, LlmConfig, LlmMode, Locale, UnstrungConfig};
use reqwest::Url;
use uuid::Uuid;

use crate::error::ProviderError;

const REDACTED_MARKER: &str = "***REDACTED***";
const LOCAL_CONFIG_FILENAME: &str = "config.local.toml";
const MAX_LOCAL_CONFIG_ANCESTORS: usize = 5;

/// Result of layered configuration resolution, including diagnostics of which files were loaded.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedConfig {
    pub config: UnstrungConfig,
    pub loaded_paths: Vec<PathBuf>,
    pub user_config_path: Option<PathBuf>,
    pub save_target_path: Option<PathBuf>,
}

fn is_writable_config_target(path: &Path) -> bool {
    if path.exists() {
        return fs::metadata(path)
            .map(|m| !m.permissions().readonly())
            .unwrap_or(false);
    }
    for ancestor in path.ancestors().skip(1) {
        if ancestor.exists() {
            return fs::metadata(ancestor)
                .map(|m| m.is_dir() && !m.permissions().readonly())
                .unwrap_or(false);
        }
    }
    false
}

/// Returns `<os_config_dir>/unstrung/config.toml` when the OS config directory is discoverable.
pub fn default_user_config_path() -> Option<PathBuf> {
    dirs::config_dir().map(|dir| dir.join("unstrung").join("config.toml"))
}

/// Searches `start_dir` and up to `max_parents` ancestor directories for `config.local.toml`.
pub fn find_local_config_in_ancestors(start_dir: &Path, max_parents: usize) -> Option<PathBuf> {
    for dir in start_dir.ancestors().take(max_parents.saturating_add(1)) {
        let candidate = dir.join(LOCAL_CONFIG_FILENAME);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Loads configuration using the standard layered precedence:
/// 1. `UnstrungConfig::default()`
/// 2. `<os_config_dir>/unstrung/config.toml` (if exists)
/// 3. `UNSTRUNG_CONFIG` env file (if set; fails fast if path does not exist)
/// 4. `config.local.toml` in cwd or up to 5 parent directories (only when `UNSTRUNG_CONFIG` is not set)
/// 5. Explicit `UNSTRUNG_*` environment variable overrides
pub fn load_config() -> Result<LoadedConfig, ProviderError> {
    let os_cfg = default_user_config_path();
    let cwd = std::env::current_dir().ok();
    load_config_from(os_cfg.as_deref(), cwd.as_deref(), |key| {
        std::env::var(key).ok()
    })
}

/// Deterministic configuration loader accepting explicit OS config path, working directory,
/// and environment lookup closure (useful for tests without mutating process env).
pub fn load_config_from<F>(
    os_config_path: Option<&Path>,
    cwd: Option<&Path>,
    env_lookup: F,
) -> Result<LoadedConfig, ProviderError>
where
    F: Fn(&str) -> Option<String>,
{
    let env_cfg = env_lookup("UNSTRUNG_CONFIG")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let local_cfg = if env_cfg.is_none() {
        cwd.and_then(|dir| find_local_config_in_ancestors(dir, MAX_LOCAL_CONFIG_ANCESTORS))
    } else {
        None
    };

    load_config_with(
        os_config_path,
        env_cfg.as_deref(),
        local_cfg.as_deref(),
        env_lookup,
    )
}

/// Deterministic layered loader accepting explicit layer paths and an env lookup closure.
pub fn load_config_with<F>(
    os_config_path: Option<&Path>,
    explicit_env_config_path: Option<&Path>,
    local_config_path: Option<&Path>,
    env_lookup: F,
) -> Result<LoadedConfig, ProviderError>
where
    F: Fn(&str) -> Option<String>,
{
    let mut merged = toml::Value::try_from(UnstrungConfig::default()).map_err(|e| {
        ProviderError::config_with_detail("failed to serialize default config", e.to_string(), None)
    })?;
    let mut loaded_paths = Vec::new();
    let mut loaded_local_dir: Option<&Path> = None;
    let mut loaded_local_path: Option<&Path> = None;

    if let Some(path) = os_config_path
        && path.exists()
    {
        apply_toml_file(&mut merged, path)?;
        loaded_paths.push(path.to_path_buf());
    }

    if let Some(path) = explicit_env_config_path {
        if !path.exists() {
            return Err(ProviderError::config_with_detail(
                format!("UNSTRUNG_CONFIG file does not exist: {}", path.display()),
                "Explicit UNSTRUNG_CONFIG path must point to a readable TOML file.",
                Some("Fix or unset UNSTRUNG_CONFIG.".to_string()),
            ));
        }
        apply_toml_file(&mut merged, path)?;
        loaded_paths.push(path.to_path_buf());
    }

    if let Some(path) = local_config_path
        && path.exists()
    {
        apply_toml_file(&mut merged, path)?;
        loaded_paths.push(path.to_path_buf());
        loaded_local_dir = path.parent().filter(|p| !p.as_os_str().is_empty());
        loaded_local_path = Some(path);
    }

    let mut config: UnstrungConfig = merged.try_into().map_err(|e| {
        ProviderError::config_with_detail(
            "merged configuration failed schema validation",
            e.to_string(),
            Some("Check TOML field names and types against config.example.toml.".to_string()),
        )
    })?;

    if let Some(local_dir) = loaded_local_dir {
        resolve_relative_paths_against(&mut config, local_dir);
    }

    apply_env_overrides(&mut config, &env_lookup)?;
    validate_config(&config)?;

    let user_config_path = explicit_env_config_path
        .map(Path::to_path_buf)
        .or_else(|| os_config_path.map(Path::to_path_buf));

    let save_target_path = loaded_local_path
        .filter(|p| is_writable_config_target(p))
        .map(Path::to_path_buf)
        .or_else(|| {
            explicit_env_config_path
                .filter(|p| is_writable_config_target(p))
                .map(Path::to_path_buf)
        })
        .or_else(|| os_config_path.map(Path::to_path_buf));

    Ok(LoadedConfig {
        config,
        loaded_paths,
        user_config_path,
        save_target_path,
    })
}

fn resolve_relative_paths_against(config: &mut UnstrungConfig, base_dir: &Path) {
    config.storage.data_dir = resolve_relative_str(base_dir, &config.storage.data_dir);
    config.storage.repertoire_seed_dir =
        resolve_relative_str(base_dir, &config.storage.repertoire_seed_dir);
    config.storage.soundbank_dir = resolve_relative_str(base_dir, &config.storage.soundbank_dir);

    for sb in &mut config.soundbanks {
        sb.path = resolve_relative_str(base_dir, &sb.path);
        if let Some(ref mut sample_path) = sb.sample_path {
            *sample_path = resolve_relative_str(base_dir, sample_path);
        }
    }
}

fn resolve_relative_str(base_dir: &Path, raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return raw.to_string();
    }
    let path = Path::new(trimmed);
    if path.is_absolute() {
        return trimmed.to_string();
    }
    normalize_lexical_path(&base_dir.join(path))
        .to_string_lossy()
        .into_owned()
}

fn normalize_lexical_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !matches!(
                    out.components().next_back(),
                    Some(Component::RootDir | Component::Prefix(_))
                ) && out.file_name().is_some()
                {
                    out.pop();
                } else if out.as_os_str().is_empty()
                    || matches!(out.components().next_back(), Some(Component::ParentDir))
                {
                    out.push(comp);
                }
            }
            Component::Normal(_) | Component::RootDir | Component::Prefix(_) => out.push(comp),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

fn apply_toml_file(base: &mut toml::Value, path: &Path) -> Result<(), ProviderError> {
    let raw = fs::read_to_string(path).map_err(|e| {
        ProviderError::config_with_detail(
            format!("failed to read config file {}", path.display()),
            e.to_string(),
            Some("Verify file permissions and path.".to_string()),
        )
    })?;

    let overlay: toml::Value = toml::from_str(&raw).map_err(|e| {
        ProviderError::config_with_detail(
            format!("invalid TOML syntax in {}", path.display()),
            e.to_string(),
            Some("Fix TOML syntax errors in the configuration file.".to_string()),
        )
    })?;

    merge_toml_values(base, overlay);
    Ok(())
}

fn merge_toml_values(base: &mut toml::Value, overlay: toml::Value) {
    match (base, overlay) {
        (toml::Value::Table(base_map), toml::Value::Table(overlay_map)) => {
            for (k, v) in overlay_map {
                if let Some(existing) = base_map.get_mut(&k) {
                    merge_toml_values(existing, v);
                } else {
                    base_map.insert(k, v);
                }
            }
        }
        (base_slot, overlay_val) => {
            *base_slot = overlay_val;
        }
    }
}

fn apply_env_overrides<F>(config: &mut UnstrungConfig, env_lookup: &F) -> Result<(), ProviderError>
where
    F: Fn(&str) -> Option<String>,
{
    let non_empty = |key: &str| -> Option<String> {
        env_lookup(key)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };

    if let Some(locale_raw) = non_empty("UNSTRUNG_LOCALE") {
        config.locale = parse_locale_str(&locale_raw)?;
    }
    if let Some(bind_addr) = non_empty("UNSTRUNG_BIND_ADDR") {
        config.server.bind_addr = bind_addr;
    }
    if let Some(osc_addr) = env_lookup("UNSTRUNG_OSC_BIND_ADDR") {
        let trimmed = osc_addr.trim();
        if trimmed.eq_ignore_ascii_case("disabled") || trimmed.eq_ignore_ascii_case("none") {
            config.server.osc_bind_addr.clear();
        } else if !trimmed.is_empty() {
            config.server.osc_bind_addr = trimmed.to_string();
        }
    }
    if let Some(data_dir) = non_empty("UNSTRUNG_DATA_DIR") {
        config.storage.data_dir = data_dir;
    }
    if let Some(seed_dir) = non_empty("UNSTRUNG_REPERTOIRE_SEED_DIR") {
        config.storage.repertoire_seed_dir = seed_dir;
    }
    if let Some(soundbank_dir) = non_empty("UNSTRUNG_SOUNDBANK_DIR") {
        config.storage.soundbank_dir = soundbank_dir;
    }
    if let Some(llm_mode) = non_empty("UNSTRUNG_LLM_MODE") {
        config.llm.mode = match llm_mode.to_ascii_lowercase().as_str() {
            "disabled" => LlmMode::Disabled,
            "openai_compatible" | "openai-compatible" => LlmMode::OpenaiCompatible,
            _ => {
                return Err(ProviderError::config_with_detail(
                    format!("invalid UNSTRUNG_LLM_MODE '{llm_mode}'"),
                    "Expected 'disabled' or 'openai_compatible'.",
                    None,
                ));
            }
        };
    }
    if let Some(llm_endpoint) = non_empty("UNSTRUNG_LLM_ENDPOINT") {
        config.llm.endpoint = llm_endpoint;
    }
    if let Some(llm_model) = non_empty("UNSTRUNG_LLM_MODEL") {
        config.llm.model = llm_model;
    }
    if let Some(llm_api_key) = non_empty("UNSTRUNG_LLM_API_KEY") {
        config.llm.api_key = llm_api_key;
    }
    if let Some(gpu_endpoint) = non_empty("UNSTRUNG_GPU_WORKER_ENDPOINT") {
        config.gpu_worker.endpoint = gpu_endpoint;
    }
    if let Some(gpu_key) =
        non_empty("UNSTRUNG_GPU_WORKER_KEY").or_else(|| non_empty("UNSTRUNG_GPU_WORKER_API_KEY"))
    {
        config.gpu_worker.api_key = gpu_key;
    }

    Ok(())
}

/// Parses `"zh-CN"` / `"en-US"` into `Locale`.
pub fn parse_locale_str(raw: &str) -> Result<Locale, ProviderError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "zh-cn" | "zh_cn" | "zh" => Ok(Locale::ZhCn),
        "en-us" | "en_us" | "en" => Ok(Locale::EnUs),
        other => Err(ProviderError::config_with_detail(
            format!("invalid locale '{other}'"),
            "Supported locales are 'zh-CN' and 'en-US'.",
            Some("Set UNSTRUNG_LOCALE to 'zh-CN' or 'en-US'.".to_string()),
        )),
    }
}

/// Canonical string tag for `Locale`.
pub fn locale_tag(locale: Locale) -> &'static str {
    match locale {
        Locale::ZhCn => "zh-CN",
        Locale::EnUs => "en-US",
    }
}

/// Validates structural invariants at the configuration boundary.
pub fn validate_config(config: &UnstrungConfig) -> Result<(), ProviderError> {
    if config.server.bind_addr.trim().is_empty() {
        return Err(ProviderError::config("server.bind_addr must not be empty"));
    }
    if config.storage.data_dir.trim().is_empty() {
        return Err(ProviderError::config("storage.data_dir must not be empty"));
    }
    if config.audio.sample_rate == 0 {
        return Err(ProviderError::config("audio.sample_rate must be > 0"));
    }
    if config.audio.buffer_frames == 0 {
        return Err(ProviderError::config("audio.buffer_frames must be > 0"));
    }
    validate_optional_http_url("llm.endpoint", &config.llm.endpoint)?;
    validate_optional_http_url("gpu_worker.endpoint", &config.gpu_worker.endpoint)?;
    Ok(())
}

fn validate_optional_http_url(field: &str, raw: &str) -> Result<(), ProviderError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let parsed = Url::parse(trimmed).map_err(|e| {
        ProviderError::config_with_detail(
            format!("invalid URL in {field}: '{trimmed}'"),
            e.to_string(),
            Some("Provide a valid http:// or https:// URL.".to_string()),
        )
    })?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(ProviderError::config(format!(
            "{field} must use http:// or https:// scheme"
        )));
    }
    Ok(())
}

/// Resolves an LLM API key safely at call time from inline `api_key` or `std::env::var(&api_key_env)`.
pub fn resolve_llm_api_key(cfg: &LlmConfig) -> Option<String> {
    resolve_secret_with(&cfg.api_key, &cfg.api_key_env, |k| std::env::var(k).ok())
}

/// Resolves a GPU worker API key safely at call time from inline `api_key` or `std::env::var(&api_key_env)`.
pub fn resolve_gpu_api_key(cfg: &GpuWorkerConfig) -> Option<String> {
    resolve_secret_with(&cfg.api_key, &cfg.api_key_env, |k| std::env::var(k).ok())
}

pub fn resolve_secret_with<F>(inline: &str, env_var_name: &str, env_lookup: F) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    let trimmed = inline.trim();
    if !trimmed.is_empty() && trimmed != REDACTED_MARKER {
        return Some(trimmed.to_string());
    }
    let env_name = env_var_name.trim();
    if env_name.is_empty() {
        return None;
    }
    env_lookup(env_name)
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty() && v != REDACTED_MARKER)
}

/// Preserves existing raw API keys when a redacted config snapshot is submitted back from UI.
pub fn preserve_redacted_secrets(incoming: &mut UnstrungConfig, existing: &UnstrungConfig) {
    if incoming.llm.api_key == REDACTED_MARKER {
        incoming.llm.api_key = existing.llm.api_key.clone();
    }
    if incoming.gpu_worker.api_key == REDACTED_MARKER {
        incoming.gpu_worker.api_key = existing.gpu_worker.api_key.clone();
    }
}

/// Serializes `config` as clean TOML and atomically writes it to `path` via a sibling temporary file.
pub fn save_user_config(path: &Path, config: &UnstrungConfig) -> Result<(), ProviderError> {
    validate_config(config)?;

    let toml_text = toml::to_string_pretty(config).map_err(|e| {
        ProviderError::config_with_detail("failed to serialize config to TOML", e.to_string(), None)
    })?;

    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(dir) = parent {
        fs::create_dir_all(dir).map_err(|e| {
            ProviderError::config_with_detail(
                format!("failed to create config directory {}", dir.display()),
                e.to_string(),
                None,
            )
        })?;
    }

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("config.toml");
    let tmp_name = format!(".{file_name}.tmp.{}", Uuid::new_v4());
    let tmp_path = match parent {
        Some(dir) => dir.join(tmp_name),
        None => PathBuf::from(tmp_name),
    };

    let write_res = (|| -> std::io::Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(toml_text.as_bytes())?;
        file.sync_all()?;
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(ProviderError::config_with_detail(
            format!("failed to save config atomically to {}", path.display()),
            err.to_string(),
            None,
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!("unstrung_cfg_test_{}", Uuid::new_v4()));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn layered_config_resolution_and_env_overrides() {
        let tmp = TempDirGuard::new();
        let os_cfg = tmp.0.join("os_config.toml");
        let env_cfg = tmp.0.join("env_config.toml");
        let local_cfg = tmp.0.join("config.local.toml");

        fs::write(
            &os_cfg,
            r#"
locale = "en-US"
[server]
bind_addr = "127.0.0.1:18000"
[llm]
endpoint = "http://localhost:11434/v1"
model = "base-model"
"#,
        )
        .unwrap();

        fs::write(
            &env_cfg,
            r#"
[llm]
model = "env-file-model"
[gpu_worker]
endpoint = "http://localhost:17900"
"#,
        )
        .unwrap();

        fs::write(
            &local_cfg,
            r#"
[storage]
data_dir = "./local_data"
"#,
        )
        .unwrap();

        let env_vars = HashMap::from([
            ("UNSTRUNG_LOCALE", "zh-CN"),
            ("UNSTRUNG_BIND_ADDR", "127.0.0.1:19999"),
            ("UNSTRUNG_LLM_ENDPOINT", "https://api.example.invalid/v1"),
            ("UNSTRUNG_LLM_MODEL", "override-model"),
            ("UNSTRUNG_LLM_API_KEY", "test-key-from-env"),
            ("UNSTRUNG_GPU_WORKER_ENDPOINT", "http://127.0.0.1:17901"),
            ("UNSTRUNG_DATA_DIR", "./override_data"),
        ]);

        let loaded = load_config_with(
            Some(&os_cfg),
            Some(&env_cfg),
            Some(&local_cfg),
            |k| env_vars.get(k).map(|v| (*v).to_string()),
        )
        .expect("layered load should succeed");

        assert_eq!(loaded.loaded_paths, vec![os_cfg, env_cfg, local_cfg]);
        assert_eq!(loaded.config.locale, Locale::ZhCn);
        assert_eq!(loaded.config.server.bind_addr, "127.0.0.1:19999");
        assert_eq!(loaded.config.llm.endpoint, "https://api.example.invalid/v1");
        assert_eq!(loaded.config.llm.model, "override-model");
        assert_eq!(loaded.config.llm.api_key, "test-key-from-env");
        assert_eq!(loaded.config.gpu_worker.endpoint, "http://127.0.0.1:17901");
        assert_eq!(loaded.config.storage.data_dir, "./override_data");
    }

    #[test]
    fn partial_toml_preserves_earlier_layers() {
        let tmp = TempDirGuard::new();
        let os_cfg = tmp.0.join("os.toml");
        let local_cfg = tmp.0.join("local.toml");

        fs::write(
            &os_cfg,
            r#"
locale = "en-US"
[llm]
endpoint = "http://localhost:11434/v1"
model = "qwen"
"#,
        )
        .unwrap();
        fs::write(
            &local_cfg,
            r#"
[llm]
model = "llama"
"#,
        )
        .unwrap();

        let loaded = load_config_with(Some(&os_cfg), None, Some(&local_cfg), |_| None).unwrap();
        assert_eq!(loaded.config.locale, Locale::EnUs);
        assert_eq!(loaded.config.llm.endpoint, "http://localhost:11434/v1");
        assert_eq!(loaded.config.llm.model, "llama");
    }

    #[test]
    fn atomic_save_and_reload_round_trip() {
        let tmp = TempDirGuard::new();
        let save_path = tmp.0.join("nested").join("config.toml");

        let mut cfg = UnstrungConfig {
            locale: Locale::EnUs,
            ..Default::default()
        };
        cfg.llm.endpoint = "http://127.0.0.1:11434/v1".to_string();
        cfg.llm.model = "local-test-model".to_string();
        cfg.gpu_worker.endpoint = "http://127.0.0.1:17891".to_string();

        save_user_config(&save_path, &cfg).expect("atomic save succeeds");
        assert!(save_path.exists());

        let reloaded = load_config_with(Some(&save_path), None, None, |_| None).unwrap();
        assert_eq!(reloaded.config, cfg);
        assert_eq!(reloaded.loaded_paths, vec![save_path]);
    }

    #[test]
    fn resolves_api_keys_from_inline_or_env_and_ignores_redacted() {
        let env_map = HashMap::from([("CUSTOM_KEY_ENV", "from-env-secret")]);
        assert_eq!(
            resolve_secret_with("inline-secret", "CUSTOM_KEY_ENV", |k| {
                env_map.get(k).map(|s| s.to_string())
            }),
            Some("inline-secret".to_string())
        );
        assert_eq!(
            resolve_secret_with("", "CUSTOM_KEY_ENV", |k| {
                env_map.get(k).map(|s| s.to_string())
            }),
            Some("from-env-secret".to_string())
        );
        assert_eq!(
            resolve_secret_with(REDACTED_MARKER, "CUSTOM_KEY_ENV", |k| {
                env_map.get(k).map(|s| s.to_string())
            }),
            Some("from-env-secret".to_string())
        );
    }

    #[test]
    fn explicit_missing_unstrung_config_fails_fast() {
        let missing = PathBuf::from("/tmp/definitely_missing_unstrung_config_12345.toml");
        let err = load_config_with(None, Some(&missing), None, |_| None).unwrap_err();
        assert_eq!(err.error_code(), "CONFIG_ERROR");
    }

    #[test]
    fn ancestor_search_finds_local_config_up_to_5_parents_and_resolves_relative_paths() {
        let tmp = TempDirGuard::new();
        let repo_root = tmp.0.join("repo");
        let nested_3 = repo_root.join("apps").join("desktop").join("src-tauri");
        let nested_5 = repo_root.join("a").join("b").join("c").join("d").join("e");
        let nested_6 = nested_5.join("f");
        fs::create_dir_all(&nested_3).unwrap();
        fs::create_dir_all(&nested_6).unwrap();

        let local_cfg = repo_root.join("config.local.toml");
        fs::write(
            &local_cfg,
            r#"
locale = "en-US"
[storage]
data_dir = "./data"
repertoire_seed_dir = "./assets/repertoire"
soundbank_dir = "./assets/soundbanks"

[[soundbanks]]
channel = 0
instrument = "piano"
name = "Grand"
category = "keyboard"
format = "sf2"
path = "./assets/soundbanks/grand.sf2"
"#,
        )
        .unwrap();

        // 3 levels deep (e.g. apps/desktop/src-tauri) -> finds repo config.local.toml
        let loaded = load_config_from(None, Some(&nested_3), |_| None).unwrap();
        assert_eq!(loaded.loaded_paths, vec![local_cfg.clone()]);
        assert_eq!(loaded.config.locale, Locale::EnUs);
        assert_eq!(
            PathBuf::from(&loaded.config.storage.data_dir),
            repo_root.join("data")
        );
        assert_eq!(
            PathBuf::from(&loaded.config.storage.repertoire_seed_dir),
            repo_root.join("assets").join("repertoire")
        );
        assert_eq!(
            PathBuf::from(&loaded.config.storage.soundbank_dir),
            repo_root.join("assets").join("soundbanks")
        );
        assert_eq!(
            PathBuf::from(&loaded.config.soundbanks[0].path),
            repo_root.join("assets").join("soundbanks").join("grand.sf2")
        );

        // Exactly 5 parents up -> still found
        assert_eq!(
            find_local_config_in_ancestors(&nested_5, 5),
            Some(local_cfg.clone())
        );
        // 6 parents up -> beyond 5-parent cap, ignored
        assert_eq!(find_local_config_in_ancestors(&nested_6, 5), None);
    }

    #[test]
    fn explicit_unstrung_config_skips_ancestor_local_config_override() {
        let tmp = TempDirGuard::new();
        let repo_root = tmp.0.join("repo");
        let nested = repo_root.join("apps").join("desktop").join("src-tauri");
        fs::create_dir_all(&nested).unwrap();

        let local_cfg = repo_root.join("config.local.toml");
        fs::write(&local_cfg, "locale = \"en-US\"\n").unwrap();

        let explicit_cfg = tmp.0.join("explicit.toml");
        fs::write(&explicit_cfg, "locale = \"zh-CN\"\n").unwrap();

        let env_map = HashMap::from([(
            "UNSTRUNG_CONFIG",
            explicit_cfg.to_string_lossy().into_owned(),
        )]);
        let loaded =
            load_config_from(None, Some(&nested), |k| env_map.get(k).cloned()).unwrap();

        assert_eq!(loaded.loaded_paths, vec![explicit_cfg.clone()]);
        assert_eq!(loaded.save_target_path, Some(explicit_cfg));
        assert_eq!(loaded.config.locale, Locale::ZhCn);
        assert_eq!(loaded.config.storage.data_dir, "./data");
    }

    #[test]
    fn save_target_path_resolves_highest_priority_writable_target_and_survives_reload() {
        let tmp = TempDirGuard::new();
        let os_cfg = tmp.0.join("os").join("config.toml");
        let repo_root = tmp.0.join("repo");
        fs::create_dir_all(os_cfg.parent().unwrap()).unwrap();
        fs::create_dir_all(&repo_root).unwrap();

        fs::write(&os_cfg, "locale = \"en-US\"\n[llm]\nmodel = \"old-os-model\"\n").unwrap();

        // Case 1: Only os_cfg (no config.local.toml, no UNSTRUNG_CONFIG) -> saves to os_cfg
        let loaded_os = load_config_from(Some(&os_cfg), Some(&repo_root), |_| None).unwrap();
        assert_eq!(loaded_os.save_target_path, Some(os_cfg.clone()));

        // Case 2: config.local.toml exists in repo -> save_target_path points to config.local.toml,
        // so edits survive subsequent restarts instead of being overwritten by stale config.local.toml.
        let local_cfg = repo_root.join("config.local.toml");
        fs::write(&local_cfg, "locale = \"zh-CN\"\n[llm]\nmodel = \"initial-local\"\n").unwrap();

        let mut loaded_local =
            load_config_from(Some(&os_cfg), Some(&repo_root), |_| None).unwrap();
        assert_eq!(loaded_local.save_target_path, Some(local_cfg.clone()));

        loaded_local.config.llm.model = "updated-ui-model".to_string();
        loaded_local.config.audio.reverb_mix = 0.42;
        save_user_config(
            loaded_local.save_target_path.as_ref().unwrap(),
            &loaded_local.config,
        )
        .unwrap();

        let reloaded = load_config_from(Some(&os_cfg), Some(&repo_root), |_| None).unwrap();
        assert_eq!(reloaded.config.llm.model, "updated-ui-model");
        assert!((reloaded.config.audio.reverb_mix - 0.42).abs() < 1e-6);

        // Case 3: UNSTRUNG_CONFIG set -> save_target_path points to UNSTRUNG_CONFIG even if config.local.toml exists
        let explicit_cfg = tmp.0.join("explicit.toml");
        fs::write(&explicit_cfg, "locale = \"en-US\"\n").unwrap();
        let env_map = HashMap::from([(
            "UNSTRUNG_CONFIG",
            explicit_cfg.to_string_lossy().into_owned(),
        )]);
        let loaded_env = load_config_from(Some(&os_cfg), Some(&repo_root), |k| {
            env_map.get(k).cloned()
        })
        .unwrap();
        assert_eq!(loaded_env.save_target_path, Some(explicit_cfg));
    }
}
