use crate::config::Config;
use crate::metrics::{BackendLabels, Metrics};
use crate::router::{BackendNode, RouterPool};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tokio::sync::watch;
use tracing::{debug, warn};

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct VllmMetrics {
    pub running: usize,
    pub waiting: usize,
    pub gpu_cache_ratio: f64,
}

/// Parses Prometheus text exposition from a vLLM `/metrics` endpoint.
/// Handles optional labels (e.g. `vllm:num_requests_running{model_name="..."} 4`).
pub fn parse_vllm_metrics(body: &str) -> VllmMetrics {
    let mut running_sum = 0.0_f64;
    let mut waiting_sum = 0.0_f64;
    let mut gpu_cache_max = 0.0_f64;

    for line in body.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((metric_part, val_str)) = split_metric_line(line) else {
            continue;
        };
        let Ok(val) = val_str.parse::<f64>() else {
            continue;
        };
        let metric_name = metric_part.split('{').next().unwrap_or(metric_part);
        match metric_name {
            "vllm:num_requests_running" => running_sum += val.max(0.0),
            "vllm:num_requests_waiting" => waiting_sum += val.max(0.0),
            "vllm:gpu_cache_usage_perc" => {
                // vLLM reports 0.0..=1.0 ratio (some versions 0..100; normalize >1.0)
                let ratio = if val > 1.0 { val / 100.0 } else { val };
                gpu_cache_max = gpu_cache_max.max(ratio.clamp(0.0, 1.0));
            }
            _ => {}
        }
    }

    VllmMetrics {
        running: running_sum.round() as usize,
        waiting: waiting_sum.round() as usize,
        gpu_cache_ratio: gpu_cache_max,
    }
}

fn split_metric_line(line: &str) -> Option<(&str, &str)> {
    let mut parts = line.split_whitespace();
    let metric = parts.next()?;
    let value = parts.next()?;
    Some((metric, value))
}

pub fn spawn_health_loop(
    pool: Arc<RouterPool>,
    metrics: Arc<Metrics>,
    client: reqwest::Client,
    config: Config,
    mut shutdown: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let interval = Duration::from_millis(config.health_interval_ms.max(100));
        loop {
            probe_all_backends(&pool, &metrics, &client, &config).await;

            tokio::select! {
                _ = tokio::time::sleep(interval) => {}
                res = shutdown.changed() => {
                    if res.is_err() || *shutdown.borrow() {
                        break;
                    }
                }
            }
        }
    })
}

pub async fn probe_all_backends(
    pool: &RouterPool,
    metrics: &Metrics,
    client: &reqwest::Client,
    config: &Config,
) {
    let timeout = Duration::from_millis((config.health_interval_ms / 2).clamp(250, 2000));
    let mut futures = Vec::with_capacity(pool.backends().len());
    for node in pool.backends() {
        futures.push(probe_one(
            Arc::clone(node),
            metrics,
            client,
            timeout,
            config.fail_threshold,
            config.recovery_threshold,
        ));
    }
    futures_util::future::join_all(futures).await;
}

async fn probe_one(
    node: Arc<BackendNode>,
    metrics: &Metrics,
    client: &reqwest::Client,
    timeout: Duration,
    fail_threshold: usize,
    recovery_threshold: usize,
) {
    let health_url = format!("{}/health", node.url);
    let is_up = match client.get(&health_url).timeout(timeout).send().await {
        Ok(resp) => resp.status().is_success(),
        Err(err) => {
            debug!(backend = %node.url, error = %err, "health check failed");
            false
        }
    };

    if is_up {
        node.consecutive_failures.store(0, Ordering::Relaxed);
        let succ = node.consecutive_successes.fetch_add(1, Ordering::AcqRel) + 1;
        if !node.is_healthy() && succ >= recovery_threshold {
            node.healthy.store(true, Ordering::Release);
            tracing::info!(backend = %node.url, "backend recovered and marked healthy");
        }

        let metrics_url = format!("{}/metrics", node.url);
        if let Ok(resp) = client.get(&metrics_url).timeout(timeout).send().await
            && resp.status().is_success()
            && let Ok(body) = resp.text().await
        {
            let parsed = parse_vllm_metrics(&body);
            node.set_vllm_telemetry(parsed.running, parsed.waiting, parsed.gpu_cache_ratio);
            metrics
                .backend_gpu_cache_ratio
                .get_or_create(&BackendLabels {
                    backend: node.url.clone(),
                })
                .set(parsed.gpu_cache_ratio);
        }
    } else {
        node.consecutive_successes.store(0, Ordering::Relaxed);
        let fails = node.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1;
        if node.is_healthy() && fails >= fail_threshold {
            node.healthy.store(false, Ordering::Release);
            warn!(backend = %node.url, consecutive_failures = fails, "backend ejected from healthy pool");
        }
    }

    metrics
        .backend_healthy
        .get_or_create(&BackendLabels {
            backend: node.url.clone(),
        })
        .set(i64::from(node.is_healthy()));
}
