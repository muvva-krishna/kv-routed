# kv-routed

A lightweight, high-throughput **prefix- and KV-cache-aware LLM inference router** written in **Rust** (`tokio`, `axum`, `hyper`, `reqwest`), designed for OpenAI-compatible inference engines such as **vLLM** and **SGLang**.

`kv-routed` solves the classic problem of naive L7 round-robin load balancing in LLM clusters: spraying requests with shared system prompts across replicas thrashes each GPU's prefix/KV cache and inflates Time-To-First-Token (TTFT).

---

## Architecture

```
                     ┌──────────────────────────────────────┐
  OpenAI /v1/*  ───▶ │  Data Plane (:8080)                  │
  (HTTP + SSE)       │  • Block-aligned xxh3 prefix hash    │
                     │  • Bounded-load consistent hash ring │ ──▶ vLLM Worker 0
                     │  • Pre-response retry (502/503/conn) │ ──▶ vLLM Worker 1
                     │  • Zero-buffering SSE TTFT/TPOT tap  │ ──▶ vLLM Worker N
                     └──────────────────────────────────────┘
                                       ▲
                                       │ health + vLLM /metrics
                     ┌──────────────────────────────────────┐
  Prometheus /  ───▶ │  Admin Plane (:9090, NetworkPolicy)  │
  K8s Probes         │  • /livez, /readyz (drain-aware 503) │
                     │  • /metrics (OpenMetrics/Prom)       │
                     │  • /admin/backends (live telemetry)  │
                     └──────────────────────────────────────┘
```

### Key Design Choices & Trade-Offs
- **Block-aligned prefix hashing (`src/prefix.rs`):** Extracts `model` + leading `messages` / `prompt` up to `MAX_PREFIX_BYTES` (default `2048`), truncates to `PREFIX_BLOCK_BYTES` (`256`) boundaries, and hashes with `xxh3_64`. Different user suffixes sharing the same system prompt map to the same ring key.
- **Bounded-load consistent hashing + vLLM telemetry (`src/router.rs`, `src/health.rs`):** Uses a 128-vnode consistent hash ring with Google-style bounded load (`LOAD_FACTOR_CAP = 1.25`) combined with scraped `vllm:num_requests_running`, `vllm:num_requests_waiting`, and `vllm:gpu_cache_usage_perc` (`GPU_CACHE_HIGH_WATERMARK = 0.85`). Hot prefixes stay pinned until a replica approaches capacity or KV-cache pressure, then spill clockwise to the next healthy node.
- **Zero-buffering SSE stream tap (`src/proxy.rs`):** Wraps `reqwest::Response::bytes_stream()` in `SseTelemetryStream`, yielding each chunk immediately while measuring **TTFT**, inter-chunk **TPOT**, and mid-stream `client_disconnect` aborts on `Drop`.
- **Isolated control & data planes:** Admin routes (`/livez`, `/readyz`, `/metrics`, `/admin/backends`) run on `:9090` (isolated via Kubernetes `NetworkPolicy`), never shadowing `/v1/*` on `:8080`. Graceful `SIGTERM` flips `/readyz` to `503` and drains in-flight streams before exit.

---

## Reproducible Benchmarks (`cargo run --release --bin bench`)

Measured locally against compiled `--release` binaries (exact output saved in [`benchmarks/results.json`](benchmarks/results.json)):

### 1. Pure Proxy Overhead (4 local backends, 2,000 requests)
| Concurrency | Throughput (RPS) | p50 Latency | p95 Latency | p99 Latency | Error Rate |
|---:|---:|---:|---:|---:|---:|
| 50 | **31,905 RPS** | 1.32 ms | **2.22 ms** | 9.48 ms | 0.0% |
| 100 | **30,816 RPS** | 2.37 ms | **5.35 ms** | 18.26 ms | 0.0% |

### 2. Prefix-Aware Bounded-Load vs. Round-Robin (4 mock vLLM workers, 400 SSE streams, concurrency 24)
| Policy | KV-Cache Hit Rate | TTFT p50 | TTFT p95 | E2E p95 |
|---|---:|---:|---:|---:|
| `round_robin` | 49.0% | 120.7 ms | 122.3 ms | 153.6 ms |
| `prefix_bounded` | **83.0%** *(+34 pp)* | **41.3 ms** *(-65.8%)* | 122.0 ms | 152.9 ms |

### 3. Mid-Run Worker Outage Failover (4 -> 3 workers, 200 SSE streams, concurrency 20)
- **0.0% error rate** during live worker termination, with automatic pre-response retry and active health-probe ejection (`healthy_backends_after = 3`).

---

## Quickstart

```bash
# Run unit & integration tests
cargo test

# Run release benchmark suite
cargo run --release --bin bench

# Run router locally
BACKENDS="http://127.0.0.1:8001,http://127.0.0.1:8002" \
ROUTING_POLICY="prefix_bounded" \
cargo run --release --bin kv-routed
```

## Kubernetes, Helm & Observability

- **Kubernetes manifests:** `deploy/k8s/` (`Deployment` with non-root UID `65532`, `readOnlyRootFilesystem`, `preStop` drain, `Service`, `ServiceMonitor`, `PodDisruptionBudget`, `NetworkPolicy`, `HorizontalPodAutoscaler`).
- **Helm chart:** `deploy/helm/kv-routed/`
- **Prometheus & Alertmanager:** `deploy/monitoring/prometheus-rules.yaml` (recording rules + `1h/5m` 14.4x and `6h/30m` 6x multi-window burn-rate alerts + `KVRoutedHighTTFT`) and `deploy/monitoring/alertmanager.yaml`.
