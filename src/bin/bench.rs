use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::{get, post};
use bytes::Bytes;
use futures_util::StreamExt;
use kv_routed::config::{Config, RoutingPolicy};
use kv_routed::health::probe_all_backends;
use kv_routed::metrics::Metrics;
use kv_routed::prefix::extract_prefix;
use kv_routed::proxy::{AppState, build_data_router};
use kv_routed::router::RouterPool;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::Serialize;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::Mutex;

#[derive(Clone)]
struct MockVllmState {
    cache: Arc<Mutex<VecDeque<u64>>>,
    cache_cap: usize,
    hits: Arc<AtomicUsize>,
    total: Arc<AtomicUsize>,
    running: Arc<AtomicUsize>,
}

impl MockVllmState {
    fn new(cache_cap: usize) -> Self {
        Self {
            cache: Arc::new(Mutex::new(VecDeque::with_capacity(cache_cap))),
            cache_cap,
            hits: Arc::new(AtomicUsize::new(0)),
            total: Arc::new(AtomicUsize::new(0)),
            running: Arc::new(AtomicUsize::new(0)),
        }
    }

    async fn check_and_insert(&self, prefix_key: u64) -> bool {
        let mut q = self.cache.lock().await;
        if let Some(pos) = q.iter().position(|&k| k == prefix_key) {
            q.remove(pos);
            q.push_back(prefix_key);
            true
        } else {
            if q.len() >= self.cache_cap {
                q.pop_front();
            }
            q.push_back(prefix_key);
            false
        }
    }
}

async fn spawn_instant_backend() -> String {
    let app = Router::new()
        .route("/health", get(|| async { (StatusCode::OK, "ok") }))
        .route(
            "/v1/chat/completions",
            post(|| async { (StatusCode::OK, r#"{"id":"fast","choices":[]}"#) }),
        );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

async fn spawn_vllm_mock_worker(
    cache_cap: usize,
) -> (String, MockVllmState, tokio::sync::oneshot::Sender<()>) {
    let st = MockVllmState::new(cache_cap);
    let st_metrics = st.clone();
    let st_chat = st.clone();

    let app = Router::new()
        .route("/health", get(|| async { (StatusCode::OK, "ok") }))
        .route(
            "/metrics",
            get(move || {
                let s = st_metrics.clone();
                async move {
                    let r = s.running.load(Ordering::Relaxed);
                    let ratio = (r as f64 / 32.0).min(0.95);
                    format!(
                        "vllm:num_requests_running {r}\nvllm:num_requests_waiting 0\nvllm:gpu_cache_usage_perc {ratio:.3}\n"
                    )
                }
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |State(s): State<MockVllmState>, body: Bytes| async move {
                s.running.fetch_add(1, Ordering::Relaxed);
                s.total.fetch_add(1, Ordering::Relaxed);
                let pinfo = extract_prefix(&body, 256, 2048);
                let key = pinfo.prefix_key.unwrap_or(0);
                let hit = s.check_and_insert(key).await;
                if hit {
                    s.hits.fetch_add(1, Ordering::Relaxed);
                }
                let ttft_ms = if hit { 15 } else { 120 };
                let s_stream = s.clone();
                let stream = futures_util::stream::unfold(0_usize, move |step| {
                    let s_inner = s_stream.clone();
                    async move {
                        if step == 0 {
                            tokio::time::sleep(Duration::from_millis(ttft_ms)).await;
                            return Some((
                                Ok::<Bytes, std::io::Error>(Bytes::from_static(
                                    b"data: {\"choices\":[{\"delta\":{\"content\":\"tok0\"}}]}\n\n",
                                )),
                                1,
                            ));
                        }
                        if step < 6 {
                            tokio::time::sleep(Duration::from_millis(5)).await;
                            return Some((
                                Ok(Bytes::from_static(
                                    b"data: {\"choices\":[{\"delta\":{\"content\":\"tok\"}}]}\n\n",
                                )),
                                step + 1,
                            ));
                        }
                        if step == 6 {
                            s_inner.running.fetch_sub(1, Ordering::Relaxed);
                            return Some((
                                Ok(Bytes::from_static(b"data: [DONE]\n\n")),
                                step + 1,
                            ));
                        }
                        None
                    }
                });
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from_stream(stream))
                    .unwrap()
            }),
        )
        .with_state(st_chat);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });
    (format!("http://{addr}"), st, tx)
}

async fn spawn_router(backends: Vec<String>, policy: RoutingPolicy) -> (String, Arc<AppState>) {
    let cfg = Config {
        backends: backends.clone(),
        routing_policy: policy,
        load_factor_cap: 1.25,
        max_inflight_per_backend: 64,
        fail_threshold: 2,
        ..Default::default()
    };

    let pool = Arc::new(RouterPool::new(
        backends,
        cfg.routing_policy,
        cfg.virtual_nodes,
        cfg.load_factor_cap,
        cfg.max_inflight_per_backend,
        cfg.gpu_cache_high_watermark,
    ));
    let metrics = Arc::new(Metrics::new());
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(256)
        .tcp_nodelay(true)
        .build()
        .unwrap();
    let state = Arc::new(AppState {
        pool,
        metrics,
        client,
        config: cfg,
        draining: Arc::new(AtomicBool::new(false)),
    });

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_data_router(Arc::clone(&state));
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), state)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[derive(Serialize)]
struct OverheadResult {
    concurrency: usize,
    requests: usize,
    rps: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    error_rate_pct: f64,
}

#[derive(Serialize)]
struct PrefixComparisonResult {
    policy: String,
    requests: usize,
    concurrency: usize,
    kv_cache_hit_rate_pct: f64,
    ttft_p50_ms: f64,
    ttft_p95_ms: f64,
    ttft_p99_ms: f64,
    e2e_p95_ms: f64,
}

#[derive(Serialize)]
struct FailoverResult {
    requests: usize,
    concurrency: usize,
    error_rate_pct: f64,
    healthy_backends_after: usize,
}

#[derive(Serialize)]
struct BenchmarkSuite {
    overhead: Vec<OverheadResult>,
    prefix_vs_round_robin: Vec<PrefixComparisonResult>,
    failover: FailoverResult,
}

async fn run_overhead_bench(concurrency: usize, total_reqs: usize) -> OverheadResult {
    let mut backends = Vec::new();
    for _ in 0..4 {
        backends.push(spawn_instant_backend().await);
    }
    let (router_url, _) = spawn_router(backends, RoutingPolicy::PrefixBounded).await;
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(concurrency * 2)
        .tcp_nodelay(true)
        .build()
        .unwrap();

    let payload = Arc::new(
        serde_json::json!({
            "model": "llama-3.1-8b",
            "messages": [{"role": "user", "content": "ping"}]
        })
        .to_string(),
    );

    // Warmup
    for _ in 0..50 {
        let _ = client
            .post(format!("{router_url}/v1/chat/completions"))
            .header("content-type", "application/json")
            .body(payload.as_str().to_string())
            .send()
            .await;
    }

    let counter = Arc::new(AtomicUsize::new(0));
    let errors = Arc::new(AtomicUsize::new(0));
    let latencies = Arc::new(Mutex::new(Vec::with_capacity(total_reqs)));

    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(concurrency);
    for _ in 0..concurrency {
        let c = client.clone();
        let url = format!("{router_url}/v1/chat/completions");
        let p = Arc::clone(&payload);
        let cnt = Arc::clone(&counter);
        let err = Arc::clone(&errors);
        let lats = Arc::clone(&latencies);
        handles.push(tokio::spawn(async move {
            let mut local = Vec::new();
            loop {
                let idx = cnt.fetch_add(1, Ordering::Relaxed);
                if idx >= total_reqs {
                    break;
                }
                let start = Instant::now();
                match c
                    .post(&url)
                    .header("content-type", "application/json")
                    .body(p.as_str().to_string())
                    .send()
                    .await
                {
                    Ok(r) if r.status().is_success() => {
                        let _ = r.bytes().await;
                        local.push(start.elapsed().as_secs_f64() * 1000.0);
                    }
                    _ => {
                        err.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            lats.lock().await.extend(local);
        }));
    }
    for h in handles {
        let _ = h.await;
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let mut vals = latencies.lock().await.clone();
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let err_cnt = errors.load(Ordering::Relaxed);

    OverheadResult {
        concurrency,
        requests: total_reqs,
        rps: (total_reqs as f64) / elapsed,
        p50_ms: percentile(&vals, 0.50),
        p95_ms: percentile(&vals, 0.95),
        p99_ms: percentile(&vals, 0.99),
        error_rate_pct: (err_cnt as f64 / total_reqs as f64) * 100.0,
    }
}

async fn run_prefix_bench(
    policy: RoutingPolicy,
    total_reqs: usize,
    concurrency: usize,
) -> PrefixComparisonResult {
    let mut urls = Vec::new();
    let mut states = Vec::new();
    let mut shutdowns = Vec::new();
    for _ in 0..4 {
        // Cache capacity 8 per worker across 24 distinct system prompts ->
        // Round-robin thrashes (24/4 = 6 per worker on average, but every prompt rotates across all 4),
        // while prefix-affinity pins ~6 prompts per worker cleanly inside capacity 8!
        let (u, st, tx) = spawn_vllm_mock_worker(8).await;
        urls.push(u);
        states.push(st);
        shutdowns.push(tx);
    }

    let (router_url, _) = spawn_router(urls, policy).await;
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(concurrency * 2)
        .tcp_nodelay(true)
        .build()
        .unwrap();

    let prompts: Arc<Vec<String>> = Arc::new(
        (0..24)
            .map(|i| {
                let sys = format!("System-Prompt-{i:02}-{}", "X".repeat(280));
                serde_json::json!({
                    "model": "llama-3.1-8b",
                    "stream": true,
                    "messages": [
                        {"role": "system", "content": sys},
                        {"role": "user", "content": "summarize"}
                    ]
                })
                .to_string()
            })
            .collect(),
    );

    let counter = Arc::new(AtomicUsize::new(0));
    let ttfts = Arc::new(Mutex::new(Vec::with_capacity(total_reqs)));
    let e2es = Arc::new(Mutex::new(Vec::with_capacity(total_reqs)));

    let mut handles = Vec::with_capacity(concurrency);
    for worker_idx in 0..concurrency {
        let c = client.clone();
        let url = format!("{router_url}/v1/chat/completions");
        let ps = Arc::clone(&prompts);
        let cnt = Arc::clone(&counter);
        let t_vec = Arc::clone(&ttfts);
        let e_vec = Arc::clone(&e2es);
        handles.push(tokio::spawn(async move {
            let mut rng = StdRng::seed_from_u64(worker_idx as u64 + 1);
            let mut local_ttft = Vec::new();
            let mut local_e2e = Vec::new();
            loop {
                let idx = cnt.fetch_add(1, Ordering::Relaxed);
                if idx >= total_reqs {
                    break;
                }
                // Skewed workload: 70% hot 8 prompts, 30% remaining 16
                let prompt_idx = if rng.random_bool(0.70) {
                    (idx + worker_idx) % 8
                } else {
                    8 + (rng.random_range(0..16))
                };
                let start = Instant::now();
                if let Ok(resp) = c
                    .post(&url)
                    .header("content-type", "application/json")
                    .body(ps[prompt_idx].clone())
                    .send()
                    .await
                {
                    let mut stream = resp.bytes_stream();
                    let mut got_first = false;
                    while let Some(Ok(_chunk)) = stream.next().await {
                        if !got_first {
                            got_first = true;
                            local_ttft.push(start.elapsed().as_secs_f64() * 1000.0);
                        }
                    }
                    local_e2e.push(start.elapsed().as_secs_f64() * 1000.0);
                }
            }
            t_vec.lock().await.extend(local_ttft);
            e_vec.lock().await.extend(local_e2e);
        }));
    }
    for h in handles {
        let _ = h.await;
    }

    let total_hits: usize = states.iter().map(|s| s.hits.load(Ordering::Relaxed)).sum();
    let total_seen: usize = states.iter().map(|s| s.total.load(Ordering::Relaxed)).sum();
    let hit_rate = if total_seen > 0 {
        (total_hits as f64 / total_seen as f64) * 100.0
    } else {
        0.0
    };

    let mut t_sorted = ttfts.lock().await.clone();
    t_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut e_sorted = e2es.lock().await.clone();
    e_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    for tx in shutdowns {
        let _ = tx.send(());
    }

    PrefixComparisonResult {
        policy: policy.to_string(),
        requests: total_reqs,
        concurrency,
        kv_cache_hit_rate_pct: hit_rate,
        ttft_p50_ms: percentile(&t_sorted, 0.50),
        ttft_p95_ms: percentile(&t_sorted, 0.95),
        ttft_p99_ms: percentile(&t_sorted, 0.99),
        e2e_p95_ms: percentile(&e_sorted, 0.95),
    }
}

async fn run_failover_bench() -> FailoverResult {
    let mut urls = Vec::new();
    let mut shutdowns = Vec::new();
    for _ in 0..4 {
        let (u, _st, tx) = spawn_vllm_mock_worker(16).await;
        urls.push(u);
        shutdowns.push(Some(tx));
    }

    let (router_url, state) = spawn_router(urls, RoutingPolicy::PrefixBounded).await;
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(64)
        .tcp_nodelay(true)
        .build()
        .unwrap();

    let total_reqs = 200;
    let concurrency = 20;
    let counter = Arc::new(AtomicUsize::new(0));
    let errors = Arc::new(AtomicUsize::new(0));
    let payload = Arc::new(
        serde_json::json!({
            "model": "llama-3.1-8b",
            "stream": true,
            "messages": [{"role": "user", "content": "failover test"}]
        })
        .to_string(),
    );

    let killed = Arc::new(AtomicBool::new(false));
    let kill_tx = Arc::new(Mutex::new(shutdowns[0].take()));
    let state_clone = Arc::clone(&state);

    let mut handles = Vec::with_capacity(concurrency);
    for _ in 0..concurrency {
        let c = client.clone();
        let url = format!("{router_url}/v1/chat/completions");
        let p = Arc::clone(&payload);
        let cnt = Arc::clone(&counter);
        let err = Arc::clone(&errors);
        let k_flag = Arc::clone(&killed);
        let k_tx = Arc::clone(&kill_tx);
        let st_c = Arc::clone(&state_clone);
        handles.push(tokio::spawn(async move {
            loop {
                let idx = cnt.fetch_add(1, Ordering::Relaxed);
                if idx >= total_reqs {
                    break;
                }
                if idx == 50 && !k_flag.swap(true, Ordering::AcqRel) {
                    if let Some(tx) = k_tx.lock().await.take() {
                        let _ = tx.send(());
                    }
                    // Run health probes so circuit breaker ejects dead worker
                    for _ in 0..st_c.config.fail_threshold {
                        probe_all_backends(&st_c.pool, &st_c.metrics, &st_c.client, &st_c.config)
                            .await;
                    }
                }
                match c
                    .post(&url)
                    .header("content-type", "application/json")
                    .body(p.as_str().to_string())
                    .send()
                    .await
                {
                    Ok(r) if r.status().is_success() => {
                        let mut s = r.bytes_stream();
                        while let Some(chunk) = s.next().await {
                            if chunk.is_err() {
                                err.fetch_add(1, Ordering::Relaxed);
                                break;
                            }
                        }
                    }
                    _ => {
                        err.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }));
    }
    for h in handles {
        let _ = h.await;
    }

    let err_cnt = errors.load(Ordering::Relaxed);
    let healthy_after = state.pool.healthy_count();
    for tx in shutdowns.into_iter().flatten() {
        let _ = tx.send(());
    }

    FailoverResult {
        requests: total_reqs,
        concurrency,
        error_rate_pct: (err_cnt as f64 / total_reqs as f64) * 100.0,
        healthy_backends_after: healthy_after,
    }
}

#[tokio::main]
async fn main() {
    let overhead_50 = run_overhead_bench(50, 2000).await;
    let overhead_100 = run_overhead_bench(100, 2000).await;
    let rr = run_prefix_bench(RoutingPolicy::RoundRobin, 400, 24).await;
    let pb = run_prefix_bench(RoutingPolicy::PrefixBounded, 400, 24).await;
    let failover = run_failover_bench().await;

    let suite = BenchmarkSuite {
        overhead: vec![overhead_50, overhead_100],
        prefix_vs_round_robin: vec![rr, pb],
        failover,
    };

    std::fs::create_dir_all("benchmarks").unwrap();
    let json = serde_json::to_string_pretty(&suite).unwrap();
    std::fs::write("benchmarks/results.json", &json).unwrap();
    println!("{json}");
}
