use kv_routed::config::Config;
use kv_routed::health::spawn_health_loop;
use kv_routed::metrics::Metrics;
use kv_routed::proxy::{AppState, build_admin_router, build_data_router};
use kv_routed::router::RouterPool;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::{error, info};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .json()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let config = Config::from_env();
    let pool = Arc::new(RouterPool::new(
        config.backends.clone(),
        config.routing_policy,
        config.virtual_nodes,
        config.load_factor_cap,
        config.max_inflight_per_backend,
        config.gpu_cache_high_watermark,
    ));
    let metrics = Arc::new(Metrics::new());
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(128)
        .tcp_nodelay(true)
        .build()?;

    let draining = Arc::new(AtomicBool::new(false));
    let state = Arc::new(AppState {
        pool: Arc::clone(&pool),
        metrics: Arc::clone(&metrics),
        client: client.clone(),
        config: config.clone(),
        draining: Arc::clone(&draining),
    });

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let health_handle = spawn_health_loop(
        Arc::clone(&pool),
        Arc::clone(&metrics),
        client,
        config.clone(),
        shutdown_rx.clone(),
    );

    let data_listener = TcpListener::bind(&config.data_addr).await?;
    let admin_listener = TcpListener::bind(&config.admin_addr).await?;

    info!(
        data_addr = %config.data_addr,
        admin_addr = %config.admin_addr,
        policy = %config.routing_policy,
        backends = ?config.backends,
        "kv-routed listening"
    );

    let data_app = build_data_router(Arc::clone(&state));
    let admin_app = build_admin_router(Arc::clone(&state));

    let mut data_rx = shutdown_rx.clone();
    let data_server = axum::serve(data_listener, data_app).with_graceful_shutdown(async move {
        let _ = data_rx.changed().await;
    });

    let mut admin_rx = shutdown_rx;
    let admin_server = axum::serve(admin_listener, admin_app).with_graceful_shutdown(async move {
        let _ = admin_rx.changed().await;
    });

    tokio::select! {
        res = data_server => {
            if let Err(e) = res {
                error!(error = %e, "data server exited with error");
            }
        }
        res = admin_server => {
            if let Err(e) = res {
                error!(error = %e, "admin server exited with error");
            }
        }
        _ = shutdown_signal() => {
            info!("shutdown signal received; marking /readyz not-ready and draining in-flight streams");
            draining.store(true, Ordering::Release);
            let _ = shutdown_tx.send(true);
        }
    }

    let drain_deadline = Instant::now() + Duration::from_secs(config.drain_timeout_secs);
    while pool.total_inflight() > 0 && Instant::now() < drain_deadline {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let _ = health_handle.await;
    info!(
        remaining_inflight = pool.total_inflight(),
        "kv-routed shutdown complete"
    );
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
