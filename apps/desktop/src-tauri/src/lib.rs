use std::path::{Path, PathBuf};
use std::sync::Mutex;

use unstrung_providers::{load_config, LoadedConfig};
use unstrung_server::{UnstrungRuntime, RunningServer};
use tauri::window::Color;
use tauri::{Manager, RunEvent, WebviewUrl, WebviewWindowBuilder};

struct EmbeddedBackend {
    backend_url: String,
    tokio_rt: Option<tokio::runtime::Runtime>,
    server: Option<RunningServer>,
}

#[tauri::command]
fn get_backend_url(state: tauri::State<'_, Mutex<EmbeddedBackend>>) -> String {
    state
        .lock()
        .map(|guard| guard.backend_url.clone())
        .unwrap_or_default()
}

fn is_valid_web_dist(dir: &Path) -> bool {
    dir.is_dir() && dir.join("index.html").is_file()
}

fn find_web_dist_dir(app: &tauri::App) -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("UNSTRUNG_WEB_DIST") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed);
            if is_valid_web_dist(&candidate) {
                return Some(candidate);
            }
        }
    }

    for rel in ["../web/dist", "apps/desktop/web/dist"] {
        let candidate = Path::new(rel);
        if is_valid_web_dist(candidate) {
            return Some(candidate.to_path_buf());
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors().take(6) {
            for rel in ["web/dist", "apps/desktop/web/dist", "dist"] {
                let candidate = ancestor.join(rel);
                if is_valid_web_dist(&candidate) {
                    return Some(candidate);
                }
            }
        }
    }

    if let Ok(res_dir) = app.path().resource_dir() {
        for rel in ["web/dist", "dist"] {
            let candidate = res_dir.join(rel);
            if is_valid_web_dist(&candidate) {
                return Some(candidate);
            }
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(7) {
            for rel in ["web/dist", "apps/desktop/web/dist", "dist"] {
                let candidate = ancestor.join(rel);
                if is_valid_web_dist(&candidate) {
                    return Some(candidate);
                }
            }
        }
    }

    None
}

fn find_portable_subdir(app: &tauri::App, relative: &str) -> Option<PathBuf> {
    let direct = Path::new(relative);
    if direct.exists() && direct.is_dir() {
        return Some(direct.to_path_buf());
    }

    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors().take(6) {
            let candidate = ancestor.join(relative);
            if candidate.exists() && candidate.is_dir() {
                return Some(candidate);
            }
        }
    }

    if let Ok(res_dir) = app.path().resource_dir() {
        let candidate = res_dir.join(relative);
        if candidate.exists() && candidate.is_dir() {
            return Some(candidate);
        }
        if let Some(leaf) = Path::new(relative).file_name() {
            let leaf_candidate = res_dir.join(leaf);
            if leaf_candidate.exists() && leaf_candidate.is_dir() {
                return Some(leaf_candidate);
            }
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(6) {
            let candidate = ancestor.join(relative);
            if candidate.exists() && candidate.is_dir() {
                return Some(candidate);
            }
        }
    }

    None
}

fn resolve_portable_storage(app: &tauri::App, loaded: &mut LoadedConfig) {
    let seed_path = Path::new(&loaded.config.storage.repertoire_seed_dir);
    if !seed_path.exists() {
        if let Some(found) = find_portable_subdir(app, "assets/repertoire") {
            loaded.config.storage.repertoire_seed_dir = found.to_string_lossy().into_owned();
        }
    }

    let sb_path = Path::new(&loaded.config.storage.soundbank_dir);
    if !sb_path.exists() {
        if let Some(found) = find_portable_subdir(app, "assets/soundbanks") {
            loaded.config.storage.soundbank_dir = found.to_string_lossy().into_owned();
        }
    }

    // When packaged/double-clicked outside a writable project directory, place SQLite data
    // inside the OS application data directory unless UNSTRUNG_DATA_DIR was explicitly set.
    let explicit_data_env = std::env::var("UNSTRUNG_DATA_DIR")
        .ok()
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    if !explicit_data_env && loaded.config.storage.data_dir == "./data" {
        let cwd_has_assets = Path::new("assets/repertoire").exists();
        if !cwd_has_assets {
            if let Ok(app_data) = app.path().app_data_dir() {
                loaded.config.storage.data_dir =
                    app_data.join("data").to_string_lossy().into_owned();
            }
        }
    }
}

fn spawn_embedded_backend(
    loaded: LoadedConfig,
    web_dist_dir: Option<PathBuf>,
) -> Result<(tokio::runtime::Runtime, RunningServer), String> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("failed to build Tokio runtime: {e}"))?;

    let explicit_bind = std::env::var("UNSTRUNG_BIND_ADDR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let server = rt.block_on(async {
        if let Some(bind) = explicit_bind.as_deref() {
            if let Ok(srv) =
                UnstrungRuntime::spawn_bound(loaded.clone(), Some(bind), web_dist_dir.clone()).await
            {
                return Ok(srv);
            }
        }
        UnstrungRuntime::spawn_bound(loaded, Some("127.0.0.1:0"), web_dist_dir)
            .await
            .map_err(|e| format!("failed to start embedded UNSTRUNG server: {e}"))
    })?;

    Ok((rt, server))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![get_backend_url])
        .setup(|app| {
            let mut loaded = load_config().map_err(|e| {
                Box::new(std::io::Error::other(format!("UNSTRUNG config error: {e}")))
                    as Box<dyn std::error::Error>
            })?;
            resolve_portable_storage(app, &mut loaded);

            let web_dist_dir = find_web_dist_dir(app);
            let has_external_dist = web_dist_dir.is_some();

            let (tokio_rt, server) =
                spawn_embedded_backend(loaded, web_dist_dir).map_err(|msg| {
                    Box::new(std::io::Error::other(msg)) as Box<dyn std::error::Error>
                })?;
            let backend_url = format!("http://{}", server.addr());

            app.manage(Mutex::new(EmbeddedBackend {
                backend_url: backend_url.clone(),
                tokio_rt: Some(tokio_rt),
                server: Some(server),
            }));

            let escaped_url =
                serde_json::to_string(&backend_url).unwrap_or_else(|_| "\"\"".to_string());
            let init_script = format!("window.__UNSTRUNG_BACKEND_URL__ = {escaped_url};");

            let window_url = if has_external_dist {
                let parsed = url::Url::parse(&backend_url).map_err(|e| {
                    Box::new(std::io::Error::other(format!(
                        "invalid embedded UNSTRUNG URL '{backend_url}': {e}"
                    ))) as Box<dyn std::error::Error>
                })?;
                WebviewUrl::External(parsed)
            } else {
                WebviewUrl::App("index.html".into())
            };

            WebviewWindowBuilder::new(app, "main", window_url)
                .title("Unstrung — 无弦 · Causal Musical Performance Engine")
                .inner_size(1440.0, 900.0)
                .min_inner_size(1024.0, 680.0)
                .resizable(true)
                .background_color(Color(9, 11, 16, 255))
                .initialization_script(&init_script)
                .build()?;

            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building UNSTRUNG desktop application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(state) = app_handle.try_state::<Mutex<EmbeddedBackend>>() {
                if let Ok(mut guard) = state.lock() {
                    let server = guard.server.take();
                    let rt = guard.tokio_rt.take();
                    if let (Some(srv), Some(runtime)) = (server, rt) {
                        runtime.block_on(srv.shutdown());
                        drop(runtime);
                    }
                }
            }
        }
    });
}
