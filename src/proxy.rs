use crate::config::Config;
use crate::metrics::{AbortLabels, BackendLabels, Metrics, RequestLabels};
use crate::prefix::extract_prefix;
use crate::router::{BackendSnapshot, InFlightGuard, RouterPool};
use axum::body::{Body, to_bytes};
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, Request, Response, StatusCode};
use axum::routing::{any, get};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::Stream;
use std::collections::HashSet;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

pub struct AppState {
    pub pool: Arc<RouterPool>,
    pub metrics: Arc<Metrics>,
    pub client: reqwest::Client,
    pub config: Config,
    pub draining: Arc<AtomicBool>,
}

pub fn build_data_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/{*path}", any(proxy_handler))
        .with_state(state)
}

pub fn build_admin_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/livez", get(livez_handler))
        .route("/readyz", get(readyz_handler))
        .route("/metrics", get(metrics_handler))
        .route("/admin/backends", get(backends_handler))
        .with_state(state)
}

async fn livez_handler() -> (StatusCode, &'static str) {
    (StatusCode::OK, "ok\n")
}

async fn readyz_handler(State(state): State<Arc<AppState>>) -> (StatusCode, &'static str) {
    if state.draining.load(Ordering::Acquire) || state.pool.healthy_count() == 0 {
        (StatusCode::SERVICE_UNAVAILABLE, "not ready\n")
    } else {
        (StatusCode::OK, "ready\n")
    }
}

async fn metrics_handler(State(state): State<Arc<AppState>>) -> Response<Body> {
    let body = state.metrics.encode();
    Response::builder()
        .status(StatusCode::OK)
        .header(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )
        .body(Body::from(body))
        .expect("valid metrics response")
}

async fn backends_handler(State(state): State<Arc<AppState>>) -> Json<Vec<BackendSnapshot>> {
    Json(state.pool.snapshots())
}

async fn proxy_handler(State(state): State<Arc<AppState>>, req: Request<Body>) -> Response<Body> {
    let request_start = Instant::now();
    let method = req.method().clone();
    let uri_path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| req.uri().path().to_string());
    let route_label = req.uri().path().to_string();
    let req_headers = req.headers().clone();

    let body_bytes = match to_bytes(req.into_body(), state.config.max_request_body_bytes).await {
        Ok(b) => b,
        Err(_) => {
            return error_response(StatusCode::PAYLOAD_TOO_LARGE, "request body exceeds limit");
        }
    };

    let prefix_info = extract_prefix(
        &body_bytes,
        state.config.prefix_block_bytes,
        state.config.max_prefix_bytes,
    );

    let req_id = req_headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(ToString::to_string)
        .unwrap_or_else(|| {
            let n = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
            format!("kv-{n}")
        });

    let hop_by_hop = collect_hop_by_hop(&req_headers);
    let forward_headers = build_forward_headers(&req_headers, &hop_by_hop, &req_id);

    let mut exclude_id: Option<usize> = None;
    let max_attempts = 2_usize;

    for attempt in 0..max_attempts {
        let t_dispatch = Instant::now();
        let Some(decision) = state.pool.select(prefix_info.prefix_key, exclude_id) else {
            state
                .metrics
                .requests_total
                .get_or_create(&RequestLabels {
                    route: route_label,
                    backend: "none".to_string(),
                    status_class: "5xx".to_string(),
                    outcome: "no_healthy_backend".to_string(),
                })
                .inc();
            return error_response(StatusCode::SERVICE_UNAVAILABLE, "no healthy backends");
        };

        let guard = InFlightGuard::new(Arc::clone(&decision.node), Arc::clone(&state.metrics));
        let target_url = format!("{}{}", decision.node.url, uri_path_and_query);
        let reqwest_method = reqwest::Method::from_bytes(method.as_str().as_bytes())
            .unwrap_or(reqwest::Method::POST);

        let mut builder = state
            .client
            .request(reqwest_method, &target_url)
            .headers(forward_headers.clone());

        if !matches!(method, Method::GET | Method::HEAD) && !body_bytes.is_empty() {
            builder = builder.body(body_bytes.clone());
        }

        let dispatch_elapsed = t_dispatch.elapsed().as_secs_f64();
        state
            .metrics
            .proxy_overhead_seconds
            .observe(dispatch_elapsed);

        let timeout_dur = Duration::from_secs(state.config.request_timeout_secs);
        let send_res = tokio::time::timeout(timeout_dur, builder.send()).await;

        match send_res {
            Ok(Ok(upstream_resp)) => {
                let status = upstream_resp.status();
                let is_retryable_status =
                    status == StatusCode::BAD_GATEWAY || status == StatusCode::SERVICE_UNAVAILABLE;

                if is_retryable_status
                    && attempt + 1 < max_attempts
                    && state.pool.healthy_count() > 1
                {
                    drop(guard);
                    exclude_id = Some(decision.node.id);
                    continue;
                }

                let status_class = format!("{}xx", status.as_u16() / 100);
                state
                    .metrics
                    .requests_total
                    .get_or_create(&RequestLabels {
                        route: route_label,
                        backend: decision.node.url.clone(),
                        status_class,
                        outcome: decision.outcome.as_str().to_string(),
                    })
                    .inc();

                return build_client_response(
                    upstream_resp,
                    guard,
                    Arc::clone(&state.metrics),
                    decision.node.url.clone(),
                    decision.outcome.as_str(),
                    request_start,
                );
            }
            Ok(Err(err)) => {
                tracing::warn!(
                    backend = %decision.node.url,
                    attempt = attempt,
                    error = %err,
                    "upstream request failed"
                );
                drop(guard);
                if attempt + 1 < max_attempts && state.pool.healthy_count() > 1 {
                    exclude_id = Some(decision.node.id);
                    continue;
                }
                state
                    .metrics
                    .requests_total
                    .get_or_create(&RequestLabels {
                        route: route_label,
                        backend: decision.node.url.clone(),
                        status_class: "5xx".to_string(),
                        outcome: "upstream_error".to_string(),
                    })
                    .inc();
                return error_response(StatusCode::BAD_GATEWAY, "upstream connection failed");
            }
            Err(_) => {
                drop(guard);
                state
                    .metrics
                    .requests_total
                    .get_or_create(&RequestLabels {
                        route: route_label,
                        backend: decision.node.url.clone(),
                        status_class: "5xx".to_string(),
                        outcome: "upstream_timeout".to_string(),
                    })
                    .inc();
                return error_response(StatusCode::GATEWAY_TIMEOUT, "upstream request timed out");
            }
        }
    }

    error_response(StatusCode::BAD_GATEWAY, "upstream exhausted")
}

fn build_client_response(
    upstream_resp: reqwest::Response,
    guard: InFlightGuard,
    metrics: Arc<Metrics>,
    backend_url: String,
    outcome: &'static str,
    request_start: Instant,
) -> Response<Body> {
    let status =
        StatusCode::from_u16(upstream_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let resp_hop_by_hop = collect_hop_by_hop(upstream_resp.headers());

    let is_sse = upstream_resp
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));

    let mut out_headers = HeaderMap::new();
    for (name, val) in upstream_resp.headers().iter() {
        let lower = name.as_str().to_ascii_lowercase();
        if resp_hop_by_hop.contains(&lower) {
            continue;
        }
        if let Ok(hn) = HeaderName::from_bytes(name.as_str().as_bytes())
            && let Ok(hv) = HeaderValue::from_bytes(val.as_bytes())
        {
            out_headers.append(hn, hv);
        }
    }

    if let Ok(hv) = HeaderValue::from_str(&backend_url) {
        out_headers.insert(HeaderName::from_static("x-kvroute-backend"), hv);
    }
    out_headers.insert(
        HeaderName::from_static("x-kvroute-outcome"),
        HeaderValue::from_static(outcome),
    );

    let byte_stream = upstream_resp.bytes_stream();
    let body = if is_sse {
        let sse_stream = SseTelemetryStream {
            inner: Box::pin(byte_stream),
            _guard: guard,
            metrics,
            backend_url,
            request_start,
            last_token_at: None,
            saw_first_token: false,
            saw_done: false,
            upstream_errored: false,
            line_buf: Vec::new(),
        };
        Body::from_stream(sse_stream)
    } else {
        let passthrough = GuardedStream {
            inner: Box::pin(byte_stream),
            _guard: guard,
        };
        Body::from_stream(passthrough)
    };

    let mut resp = Response::new(body);
    *resp.status_mut() = status;
    *resp.headers_mut() = out_headers;
    resp
}

struct GuardedStream<S> {
    inner: Pin<Box<S>>,
    _guard: InFlightGuard,
}

impl<S> Stream for GuardedStream<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>>,
{
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(b))) => Poll::Ready(Some(Ok(b))),
            Poll::Ready(Some(Err(e))) => Poll::Ready(Some(Err(std::io::Error::other(e)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

struct SseTelemetryStream<S> {
    inner: Pin<Box<S>>,
    _guard: InFlightGuard,
    metrics: Arc<Metrics>,
    backend_url: String,
    request_start: Instant,
    last_token_at: Option<Instant>,
    saw_first_token: bool,
    saw_done: bool,
    upstream_errored: bool,
    line_buf: Vec<u8>,
}

impl<S> SseTelemetryStream<S> {
    fn inspect_chunk(&mut self, chunk: &[u8]) {
        self.line_buf.extend_from_slice(chunk);
        while let Some(pos) = self.line_buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = self.line_buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let trimmed = line.trim();
            if let Some(data) = trimmed.strip_prefix("data:") {
                let payload = data.trim();
                if payload == "[DONE]" {
                    self.saw_done = true;
                } else if !payload.is_empty() {
                    let now = Instant::now();
                    if !self.saw_first_token {
                        self.saw_first_token = true;
                        let ttft = now.duration_since(self.request_start).as_secs_f64();
                        self.metrics
                            .ttft_seconds
                            .get_or_create(&BackendLabels {
                                backend: self.backend_url.clone(),
                            })
                            .observe(ttft);
                    } else if let Some(prev) = self.last_token_at {
                        let tpot = now.duration_since(prev).as_secs_f64();
                        self.metrics
                            .tpot_seconds
                            .get_or_create(&BackendLabels {
                                backend: self.backend_url.clone(),
                            })
                            .observe(tpot);
                    }
                    self.last_token_at = Some(now);
                }
            }
        }
    }
}

impl<S> Stream for SseTelemetryStream<S>
where
    S: Stream<Item = Result<Bytes, reqwest::Error>>,
{
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                self.inspect_chunk(&chunk);
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(err))) => {
                self.upstream_errored = true;
                self.metrics
                    .stream_aborts_total
                    .get_or_create(&AbortLabels {
                        backend: self.backend_url.clone(),
                        reason: "upstream_error".to_string(),
                    })
                    .inc();
                Poll::Ready(Some(Err(std::io::Error::other(err))))
            }
            Poll::Ready(None) => {
                // Flush any trailing line without newline
                if !self.line_buf.is_empty() {
                    let rem = std::mem::take(&mut self.line_buf);
                    let s = String::from_utf8_lossy(&rem);
                    if s.trim() == "data: [DONE]" || s.trim() == "data:[DONE]" {
                        self.saw_done = true;
                    }
                }
                if !self.saw_done && !self.upstream_errored {
                    self.metrics
                        .stream_aborts_total
                        .get_or_create(&AbortLabels {
                            backend: self.backend_url.clone(),
                            reason: "eof_without_done".to_string(),
                        })
                        .inc();
                }
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl<S> Drop for SseTelemetryStream<S> {
    fn drop(&mut self) {
        if !self.saw_done && !self.upstream_errored {
            self.metrics
                .stream_aborts_total
                .get_or_create(&AbortLabels {
                    backend: self.backend_url.clone(),
                    reason: "client_disconnect".to_string(),
                })
                .inc();
        }
    }
}

fn collect_hop_by_hop(headers: &HeaderMap) -> HashSet<String> {
    let mut set: HashSet<String> = [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    ]
    .into_iter()
    .map(ToString::to_string)
    .collect();

    for val in headers.get_all(axum::http::header::CONNECTION) {
        if let Ok(s) = val.to_str() {
            for item in s.split(',') {
                let trimmed = item.trim().to_ascii_lowercase();
                if !trimmed.is_empty() {
                    set.insert(trimmed);
                }
            }
        }
    }
    set
}

fn build_forward_headers(
    headers: &HeaderMap,
    hop_by_hop: &HashSet<String>,
    req_id: &str,
) -> HeaderMap {
    let mut out = HeaderMap::new();
    for (name, val) in headers.iter() {
        let lower = name.as_str().to_ascii_lowercase();
        if hop_by_hop.contains(&lower) || lower == "host" || lower == "content-length" {
            continue;
        }
        out.append(name.clone(), val.clone());
    }
    if let Ok(hv) = HeaderValue::from_str(req_id) {
        out.insert(HeaderName::from_static("x-request-id"), hv);
    }
    out
}

fn error_response(status: StatusCode, msg: &str) -> Response<Body> {
    let payload = serde_json::json!({
        "error": {
            "message": msg,
            "type": "router_error",
            "code": status.as_u16(),
        }
    });
    Response::builder()
        .status(status)
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload.to_string()))
        .expect("valid error response")
}
