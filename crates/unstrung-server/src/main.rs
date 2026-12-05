use std::path::PathBuf;
use std::process::ExitCode;

use unstrung_providers::{load_config, load_config_with};
use unstrung_server::UnstrungRuntime;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

struct CliArgs {
    config: Option<PathBuf>,
    bind: Option<String>,
    web_dist: Option<PathBuf>,
    show_help: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = std::env::args().skip(1);
    let mut parsed = CliArgs {
        config: None,
        bind: None,
        web_dist: None,
        show_help: false,
    };

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                parsed.show_help = true;
            }
            "--config" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--config requires a file path argument".to_string())?;
                parsed.config = Some(PathBuf::from(val));
            }
            "--bind" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--bind requires a host:port argument".to_string())?;
                parsed.bind = Some(val);
            }
            "--web-dist" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--web-dist requires a directory path argument".to_string())?;
                parsed.web_dist = Some(PathBuf::from(val));
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
    }
    Ok(parsed)
}

fn print_help() {
    println!(
        "unstrung-engine {}\n\
         USAGE:\n\
         \tunstrung-engine [OPTIONS]\n\n\
         OPTIONS:\n\
         \t--config <PATH>     Override configuration TOML file (same as UNSTRUNG_CONFIG)\n\
         \t--bind <ADDR>       Override HTTP/WebSocket bind address (e.g. 127.0.0.1:17888)\n\
         \t--web-dist <DIR>    Serve built frontend static assets with SPA fallback\n\
         \t-h, --help          Print help information",
        env!("CARGO_PKG_VERSION")
    );
}

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("unstrung_server=info,unstrung_audio=info,tower_http=info")),
        )
        .init();

    let cli = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            print_help();
            return ExitCode::from(2);
        }
    };

    if cli.show_help {
        print_help();
        return ExitCode::SUCCESS;
    }

    let mut loaded = match cli.config {
        Some(path) => {
            let local_cfg = std::env::current_dir()
                .ok()
                .map(|cwd| cwd.join("config.local.toml"));
            let os_cfg = unstrung_providers::default_user_config_path();
            match load_config_with(
                os_cfg.as_deref(),
                Some(&path),
                local_cfg.as_deref(),
                |k| std::env::var(k).ok(),
            ) {
                Ok(c) => c,
                Err(err) => {
                    error!(error = %err, "failed to load configuration");
                    return ExitCode::FAILURE;
                }
            }
        }
        None => match load_config() {
            Ok(c) => c,
            Err(err) => {
                error!(error = %err, "failed to load configuration");
                return ExitCode::FAILURE;
            }
        },
    };

    if let Some(bind) = cli.bind {
        let trimmed = bind.trim().to_string();
        if trimmed.is_empty() {
            eprintln!("error: --bind value must not be empty");
            return ExitCode::from(2);
        }
        loaded.config.server.bind_addr = trimmed;
    }

    let web_dist = cli.web_dist.or_else(|| {
        std::env::var("UNSTRUNG_WEB_DIST")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    });

    info!(
        bind_addr = %loaded.config.server.bind_addr,
        data_dir = %loaded.config.storage.data_dir,
        loaded_configs = ?loaded.loaded_paths,
        "starting UNSTRUNG v4 engine"
    );

    let runtime = match UnstrungRuntime::start(loaded).await {
        Ok(rt) => rt,
        Err(err) => {
            error!(error = %err, "failed to start UNSTRUNG runtime");
            return ExitCode::FAILURE;
        }
    };

    if let Err(err) = runtime.serve(web_dist).await {
        error!(error = %err, "UNSTRUNG server failed");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
