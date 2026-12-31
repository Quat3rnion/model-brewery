use anyhow::{Context, Result};
use brewery_live_daemon::{
    DaemonConfig, DaemonState, bind_unix_socket,
    docker::SystemDockerRuntime,
    protocol::{DEFAULT_DRAIN_TIMEOUT_SECS, DEFAULT_LEASE_TTL_SECS},
    router, write_or_load_token,
};
use std::{env, fs, path::PathBuf, sync::Arc, time::Duration};

fn default_state_dir() -> PathBuf {
    if let Ok(xdg) = env::var("XDG_STATE_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("model-brewery");
    }
    let home = env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".local/state/model-brewery")
}

fn default_socket_path() -> PathBuf {
    if let Ok(runtime) = env::var("XDG_RUNTIME_DIR")
        && !runtime.is_empty()
    {
        return PathBuf::from(runtime).join("model-brewery/live-daemon.sock");
    }
    default_state_dir().join("live-daemon.sock")
}

fn env_nonempty(key: &str) -> Option<String> {
    env::var(key).ok().filter(|v| !v.trim().is_empty())
}

fn load_config() -> Result<(PathBuf, DaemonConfig)> {
    let socket_path = env_nonempty("BREWERY_LIVE_DAEMON_SOCKET")
        .map(PathBuf::from)
        .unwrap_or_else(default_socket_path);
    let token_path = env_nonempty("BREWERY_LIVE_DAEMON_TOKEN_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| default_state_dir().join("live-daemon.token"));
    let token = write_or_load_token(&token_path)?;
    let approved_checkpoint_roots = env_nonempty("BREWERY_LIVE_CHECKPOINT_ROOTS")
        .map(|raw| {
            raw.split(':')
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default();
    let approved_export_root = env_nonempty("BREWERY_LIVE_EXPORT_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| default_state_dir().join("live-exports"));
    let isolated_enabled = env_nonempty("BREWERY_LIVE_ISOLATED_ENABLED")
        .map(|v| !matches!(v.as_str(), "0" | "false" | "FALSE" | "no"))
        .unwrap_or(true);
    let default_lease_ttl = env_nonempty("BREWERY_LIVE_LEASE_TTL_SECS")
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_secs)
        .unwrap_or_else(|| Duration::from_secs(DEFAULT_LEASE_TTL_SECS));
    let default_drain_timeout = env_nonempty("BREWERY_LIVE_DRAIN_TIMEOUT_SECS")
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_secs)
        .unwrap_or_else(|| Duration::from_secs(DEFAULT_DRAIN_TIMEOUT_SECS));

    Ok((
        socket_path,
        DaemonConfig {
            token,
            halogen_image_id: env_nonempty("BREWERY_HALOGEN_IMAGE_ID"),
            probe_image_id: env_nonempty("BREWERY_LIVE_PROBE_IMAGE_ID"),
            allowed_container_prefix: env_nonempty("BREWERY_LIVE_ALLOWED_CONTAINER_PREFIX")
                .unwrap_or_default(),
            approved_checkpoint_roots,
            approved_export_root,
            registered_eval_cache: env_nonempty("BREWERY_REGISTERED_EVALUATION_CACHE")
                .map(PathBuf::from),
            resource_queue_bin: env_nonempty("BREWERY_RESOURCE_QUEUE_BIN").map(PathBuf::from),
            isolated_enabled,
            default_lease_ttl,
            default_drain_timeout,
        },
    ))
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .expect("install SIGTERM handler");
    tokio::select! {
        _ = ctrl_c => {}
        _ = term.recv() => {}
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    if env::args().skip(1).eq(["--version"]) {
        println!("{}", brewery_worker::version_line("brewery-live-daemon"));
        return Ok(());
    }
    // Ensure sockets and token files are never created with group/world permissions.
    unsafe {
        libc::umask(0o077);
    }
    let (socket_path, config) = load_config()?;
    let runtime = Arc::new(SystemDockerRuntime::new(config.resource_queue_bin.clone())?);
    let state = DaemonState::new(config, runtime);
    let app = router(state.clone());
    let listener = bind_unix_socket(&socket_path).context("bind daemon Unix socket")?;
    eprintln!(
        "brewery-live-daemon {} listening on {} (not release-qualified)",
        env!("CARGO_PKG_VERSION"),
        socket_path.display()
    );
    let serve_result = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await;
    state.shutdown_all().await;
    let _ = fs::remove_file(&socket_path);
    serve_result.context("serve daemon Unix socket")
}
