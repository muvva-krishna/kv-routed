use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::encoding::text::encode;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::metrics::histogram::Histogram;
use prometheus_client::registry::Registry;
use std::sync::atomic::AtomicU64;

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct RequestLabels {
    pub route: String,
    pub backend: String,
    pub status_class: String,
    pub outcome: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct BackendLabels {
    pub backend: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct AbortLabels {
    pub backend: String,
    pub reason: String,
}

pub struct Metrics {
    registry: Registry,
    pub requests_total: Family<RequestLabels, Counter>,
    pub ttft_seconds: Family<BackendLabels, Histogram>,
    pub tpot_seconds: Family<BackendLabels, Histogram>,
    pub proxy_overhead_seconds: Histogram,
    pub stream_aborts_total: Family<AbortLabels, Counter>,
    pub backend_inflight: Family<BackendLabels, Gauge>,
    pub backend_healthy: Family<BackendLabels, Gauge>,
    pub backend_gpu_cache_ratio: Family<BackendLabels, Gauge<f64, AtomicU64>>,
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    pub fn new() -> Self {
        let mut registry = Registry::default();

        let requests_total = Family::<RequestLabels, Counter>::default();
        registry.register(
            "kv_routed_requests",
            "Total HTTP requests routed by kv-routed",
            requests_total.clone(),
        );

        let ttft_seconds = Family::<BackendLabels, Histogram>::new_with_constructor(|| {
            Histogram::new([
                0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
            ])
        });
        registry.register(
            "kv_routed_ttft_seconds",
            "Time to first token (TTFT) observed on SSE streams",
            ttft_seconds.clone(),
        );

        let tpot_seconds = Family::<BackendLabels, Histogram>::new_with_constructor(|| {
            Histogram::new([0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5])
        });
        registry.register(
            "kv_routed_tpot_seconds",
            "Inter-chunk time per output token (TPOT) observed on SSE streams",
            tpot_seconds.clone(),
        );

        let proxy_overhead_seconds = Histogram::new([
            0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05,
        ]);
        registry.register(
            "kv_routed_proxy_overhead_seconds",
            "Router dispatch and header processing overhead before upstream stream",
            proxy_overhead_seconds.clone(),
        );

        let stream_aborts_total = Family::<AbortLabels, Counter>::default();
        registry.register(
            "kv_routed_stream_aborts",
            "SSE streams terminated before [DONE]",
            stream_aborts_total.clone(),
        );

        let backend_inflight = Family::<BackendLabels, Gauge>::default();
        registry.register(
            "kv_routed_backend_inflight",
            "Current in-flight requests per backend",
            backend_inflight.clone(),
        );

        let backend_healthy = Family::<BackendLabels, Gauge>::default();
        registry.register(
            "kv_routed_backend_healthy",
            "Backend health status (1 = healthy, 0 = unhealthy)",
            backend_healthy.clone(),
        );

        let backend_gpu_cache_ratio = Family::<BackendLabels, Gauge<f64, AtomicU64>>::default();
        registry.register(
            "kv_routed_backend_gpu_cache_ratio",
            "Scraped vLLM GPU KV-cache utilization ratio (0.0 - 1.0)",
            backend_gpu_cache_ratio.clone(),
        );

        Self {
            registry,
            requests_total,
            ttft_seconds,
            tpot_seconds,
            proxy_overhead_seconds,
            stream_aborts_total,
            backend_inflight,
            backend_healthy,
            backend_gpu_cache_ratio,
        }
    }

    pub fn encode(&self) -> String {
        let mut buf = String::new();
        let _ = encode(&mut buf, &self.registry);
        buf
    }
}
