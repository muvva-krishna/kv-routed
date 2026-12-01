use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use bytes::Bytes;
use futures_util::StreamExt;
use kv_routed::config::{Config, RoutingPolicy};
use kv_routed::health::{parse_vllm_metrics, probe_all_backends};
use kv_routed::metrics::Metrics;
use kv_routed::prefix::extract_prefix;
use kv_routed::proxy::{AppState, build_admin_router, build_data_router};
use kv_routed::router::{RouterPool, RoutingOutcome};
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;
use tokio::net::TcpListener;

async fn spawn_mock_backend(router: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (format!("http://{addr}"), handle)
}

async fn spawn_kv_routed(
    backends: Vec<String>,
    policy: RoutingPolicy,
) -> (String, String, Arc<AppState>) {
    let cfg = Config {
        backends: backends.clone(),
        routing_policy: policy,
        load_factor_cap: 1.25,
        max_inflight_per_backend: 4,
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
        .pool_max_idle_per_host(32)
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

    let data_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let data_addr = data_listener.local_addr().unwrap();
    let data_app = build_data_router(Arc::clone(&state));
    tokio::spawn(async move {
        let _ = axum::serve(data_listener, data_app).await;
    });

    let admin_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let admin_addr = admin_listener.local_addr().unwrap();
    let admin_app = build_admin_router(Arc::clone(&state));
    tokio::spawn(async move {
        let _ = axum::serve(admin_listener, admin_app).await;
    });

    (
        format!("http://{data_addr}"),
        format!("http://{admin_addr}"),
        state,
    )
}

#[test]
fn test_prefix_extraction_alignment_and_fallback() {
    let sys = "S".repeat(300);
    let body_a = serde_json::json!({
        "model": "llama-3.1-8b",
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": "question one"}
        ]
    });
    let body_b = serde_json::json!({
        "model": "llama-3.1-8b",
        "messages": [
            {"role": "system", "content": "S".repeat(300)},
            {"role": "user", "content": "completely different suffix"}
        ]
    });

    let info_a = extract_prefix(body_a.to_string().as_bytes(), 256, 2048);
    let info_b = extract_prefix(body_b.to_string().as_bytes(), 256, 2048);
    assert!(info_a.prefix_key.is_some());
    assert_eq!(info_a.prefix_key, info_b.prefix_key);
    assert_eq!(info_a.canonical_len, 256);

    let comp = serde_json::json!({"model": "mistral-7b", "prompt": "Explain KV cache"});
    let comp_info = extract_prefix(comp.to_string().as_bytes(), 256, 2048);
    assert!(comp_info.prefix_key.is_some());

    let bad = extract_prefix(b"not-json", 256, 2048);
    assert_eq!(bad.prefix_key, None);
}

#[test]
fn test_vllm_metrics_parser() {
    let sample = r#"
# HELP vllm:num_requests_running Number of requests currently running on GPU.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="meta-llama/Llama-3.1-8B"} 5.0
vllm:num_requests_waiting{model_name="meta-llama/Llama-3.1-8B"} 2.0
vllm:gpu_cache_usage_perc{model_name="meta-llama/Llama-3.1-8B"} 0.72
"#;
    let parsed = parse_vllm_metrics(sample);
    assert_eq!(parsed.running, 5);
    assert_eq!(parsed.waiting, 2);
    assert!((parsed.gpu_cache_ratio - 0.72).abs() < 1e-6);
}

#[test]
fn test_bounded_load_and_gpu_watermark_spillover() {
    let urls = vec![
        "http://b0:8000".to_string(),
        "http://b1:8000".to_string(),
        "http://b2:8000".to_string(),
    ];
    let pool = RouterPool::new(urls, RoutingPolicy::PrefixBounded, 128, 1.25, 8, 0.85);
    let key = 0xdead_beef_cafe_1234_u64;

    let first = pool.select(Some(key), None).unwrap();
    assert_eq!(first.outcome, RoutingOutcome::AffinityHit);
    let primary_id = first.node.id;

    // Push primary GPU KV-cache above high watermark (0.85)
    pool.backends()[primary_id].set_vllm_telemetry(2, 0, 0.91);
    let spilled = pool.select(Some(key), None).unwrap();
    assert_eq!(spilled.outcome, RoutingOutcome::LoadOverflow);
    assert_ne!(spilled.node.id, primary_id);
}

#[tokio::test]
async fn test_prefix_affinity_routes_to_same_backend_and_preserves_multivalue_headers() {
    let hits0 = Arc::new(AtomicUsize::new(0));
    let hits1 = Arc::new(AtomicUsize::new(0));

    let h0 = Arc::clone(&hits0);
    let r0 = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let h = Arc::clone(&h0);
            async move {
                h.fetch_add(1, Ordering::Relaxed);
                let mut headers = HeaderMap::new();
                headers.append("set-cookie", HeaderValue::from_static("a=1"));
                headers.append("set-cookie", HeaderValue::from_static("b=2"));
                (StatusCode::OK, headers, r#"{"id":"b0"}"#)
            }
        }),
    );

    let h1 = Arc::clone(&hits1);
    let r1 = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let h = Arc::clone(&h1);
            async move {
                h.fetch_add(1, Ordering::Relaxed);
                let mut headers = HeaderMap::new();
                headers.append("set-cookie", HeaderValue::from_static("a=1"));
                headers.append("set-cookie", HeaderValue::from_static("b=2"));
                (StatusCode::OK, headers, r#"{"id":"b1"}"#)
            }
        }),
    );

    let (u0, _) = spawn_mock_backend(r0).await;
    let (u1, _) = spawn_mock_backend(r1).await;
    let (data_url, _admin_url, _state) =
        spawn_kv_routed(vec![u0, u1], RoutingPolicy::PrefixBounded).await;

    let client = reqwest::Client::new();
    let payload = serde_json::json!({
        "model": "llama-3.1-8b",
        "messages": [{"role": "system", "content": "Shared system prompt for cache affinity"}]
    });

    let mut chosen = HashSet::new();
    for _ in 0..8 {
        let resp = client
            .post(format!("{data_url}/v1/chat/completions"))
            .json(&payload)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers().get("x-kvroute-outcome").unwrap(),
            "affinity_hit"
        );
        let cookies: Vec<_> = resp.headers().get_all("set-cookie").iter().collect();
        assert_eq!(cookies.len(), 2);
        chosen.insert(
            resp.headers()
                .get("x-kvroute-backend")
                .unwrap()
                .to_str()
                .unwrap()
                .to_string(),
        );
    }
    assert_eq!(chosen.len(), 1);
    assert!(hits0.load(Ordering::Relaxed) == 8 || hits1.load(Ordering::Relaxed) == 8);
}

#[tokio::test]
async fn test_sse_streaming_ttft_tpot_and_midstream_abort_metrics() {
    let r0 = Router::new()
        .route(
            "/v1/chat/completions",
            post(|| async move {
                let stream = async_stream_chunks(vec![
                    (
                        15,
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
                    ),
                    (
                        10,
                        "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n",
                    ),
                    (10, "data: [DONE]\n\n"),
                ]);
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from_stream(stream))
                    .unwrap()
            }),
        )
        .route(
            "/v1/completions",
            post(|| async move {
                let stream = async_stream_chunks(vec![
                    (10, "data: {\"choices\":[{\"text\":\"First\"}]}\n\n"),
                    (400, "data: [DONE]\n\n"),
                ]);
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from_stream(stream))
                    .unwrap()
            }),
        );

    let (u0, _) = spawn_mock_backend(r0).await;
    let (data_url, admin_url, state) =
        spawn_kv_routed(vec![u0], RoutingPolicy::PrefixBounded).await;

    let client = reqwest::Client::new();
    let payload = serde_json::json!({
        "model": "llama-3.1-8b",
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}]
    });

    // Complete SSE stream
    let resp = client
        .post(format!("{data_url}/v1/chat/completions"))
        .json(&payload)
        .send()
        .await
        .unwrap();
    let full = resp.text().await.unwrap();
    assert!(full.contains("Hello"));
    assert!(full.contains("[DONE]"));

    // Mid-stream client disconnect before [DONE]
    let comp_payload = serde_json::json!({
        "model": "llama-3.1-8b",
        "stream": true,
        "prompt": "hi"
    });
    let resp2 = client
        .post(format!("{data_url}/v1/completions"))
        .json(&comp_payload)
        .send()
        .await
        .unwrap();
    let mut s = resp2.bytes_stream();
    let _first_chunk = s.next().await;
    drop(s);
    tokio::time::sleep(Duration::from_millis(80)).await;

    assert_eq!(state.pool.total_inflight(), 0);

    let metrics_text = client
        .get(format!("{admin_url}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics_text.contains("kv_routed_ttft_seconds_count"));
    assert!(metrics_text.contains("kv_routed_tpot_seconds_count"));
    assert!(metrics_text.contains("kv_routed_stream_aborts_total"));
    assert!(metrics_text.contains("client_disconnect"));
}

fn async_stream_chunks(
    chunks: Vec<(u64, &'static str)>,
) -> impl futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send {
    futures_util::stream::unfold(chunks.into_iter(), |mut iter| async move {
        let (delay_ms, text) = iter.next()?;
        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        Some((Ok(Bytes::from_static(text.as_bytes())), iter))
    })
}

#[tokio::test]
async fn test_pre_response_retry_and_admin_isolation() {
    let r_flaky = Router::new().route(
        "/v1/chat/completions",
        post(|| async { (StatusCode::SERVICE_UNAVAILABLE, "overloaded") }),
    );
    let r_good = Router::new()
        .route("/health", get(|| async { (StatusCode::OK, "ok") }))
        .route(
            "/v1/chat/completions",
            post(|| async { (StatusCode::OK, r#"{"ok":true}"#) }),
        );

    let (u0, _) = spawn_mock_backend(r_flaky).await;
    let (u1, _) = spawn_mock_backend(r_good).await;
    let (data_url, admin_url, state) =
        spawn_kv_routed(vec![u0, u1], RoutingPolicy::PrefixBounded).await;

    let client = reqwest::Client::new();
    let payload = serde_json::json!({
        "model": "llama-3.1-8b",
        "messages": [{"role": "user", "content": "retry me"}]
    });

    // Even if primary returns 503, router retries once on healthy peer and succeeds
    let resp = client
        .post(format!("{data_url}/v1/chat/completions"))
        .json(&payload)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Admin endpoints are isolated from data plane
    assert_eq!(
        client
            .get(format!("{admin_url}/livez"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        client
            .get(format!("{admin_url}/readyz"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );

    // Draining flips /readyz to 503
    state.draining.store(true, Ordering::Release);
    assert_eq!(
        client
            .get(format!("{admin_url}/readyz"))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );

    // Active health probe ejects flaky backend after fail_threshold
    state.draining.store(false, Ordering::Release);
    for _ in 0..state.config.fail_threshold {
        probe_all_backends(&state.pool, &state.metrics, &state.client, &state.config).await;
    }
    assert_eq!(state.pool.healthy_count(), 1);
}
