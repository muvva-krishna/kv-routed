use std::env;
use std::fmt;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutingPolicy {
    PrefixBounded,
    LeastLoaded,
    RoundRobin,
}

impl fmt::Display for RoutingPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PrefixBounded => write!(f, "prefix_bounded"),
            Self::LeastLoaded => write!(f, "least_loaded"),
            Self::RoundRobin => write!(f, "round_robin"),
        }
    }
}

impl FromStr for RoutingPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "prefix_bounded" | "prefix-bounded" => Ok(Self::PrefixBounded),
            "least_loaded" | "least-loaded" => Ok(Self::LeastLoaded),
            "round_robin" | "round-robin" => Ok(Self::RoundRobin),
            other => Err(format!("unknown routing policy: {other}")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub data_addr: String,
    pub admin_addr: String,
    pub backends: Vec<String>,
    pub routing_policy: RoutingPolicy,
    pub prefix_block_bytes: usize,
    pub max_prefix_bytes: usize,
    pub virtual_nodes: usize,
    pub load_factor_cap: f64,
    pub max_inflight_per_backend: usize,
    pub gpu_cache_high_watermark: f64,
    pub health_interval_ms: u64,
    pub fail_threshold: usize,
    pub recovery_threshold: usize,
    pub request_timeout_secs: u64,
    pub drain_timeout_secs: u64,
    pub max_request_body_bytes: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            data_addr: "0.0.0.0:8080".to_string(),
            admin_addr: "0.0.0.0:9090".to_string(),
            backends: vec!["http://127.0.0.1:8000".to_string()],
            routing_policy: RoutingPolicy::PrefixBounded,
            prefix_block_bytes: 256,
            max_prefix_bytes: 2048,
            virtual_nodes: 128,
            load_factor_cap: 1.25,
            max_inflight_per_backend: 64,
            gpu_cache_high_watermark: 0.85,
            health_interval_ms: 2000,
            fail_threshold: 3,
            recovery_threshold: 2,
            request_timeout_secs: 120,
            drain_timeout_secs: 30,
            max_request_body_bytes: 2 * 1024 * 1024,
        }
    }
}

impl Config {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = env::var("DATA_ADDR") {
            cfg.data_addr = v;
        }
        if let Ok(v) = env::var("ADMIN_ADDR") {
            cfg.admin_addr = v;
        }
        if let Ok(v) = env::var("BACKENDS") {
            let parsed: Vec<String> = v
                .split(',')
                .map(|s| s.trim().trim_end_matches('/').to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if !parsed.is_empty() {
                cfg.backends = parsed;
            }
        }
        if let Ok(v) = env::var("ROUTING_POLICY")
            && let Ok(p) = v.parse()
        {
            cfg.routing_policy = p;
        }
        if let Ok(v) = env::var("PREFIX_BLOCK_BYTES")
            && let Ok(n) = v.parse()
        {
            cfg.prefix_block_bytes = n;
        }
        if let Ok(v) = env::var("MAX_PREFIX_BYTES")
            && let Ok(n) = v.parse()
        {
            cfg.max_prefix_bytes = n;
        }
        if let Ok(v) = env::var("VIRTUAL_NODES")
            && let Ok(n) = v.parse()
        {
            cfg.virtual_nodes = n;
        }
        if let Ok(v) = env::var("LOAD_FACTOR_CAP")
            && let Ok(n) = v.parse()
        {
            cfg.load_factor_cap = n;
        }
        if let Ok(v) = env::var("MAX_INFLIGHT_PER_BACKEND")
            && let Ok(n) = v.parse()
        {
            cfg.max_inflight_per_backend = n;
        }
        if let Ok(v) = env::var("GPU_CACHE_HIGH_WATERMARK")
            && let Ok(n) = v.parse()
        {
            cfg.gpu_cache_high_watermark = n;
        }
        if let Ok(v) = env::var("HEALTH_INTERVAL_MS")
            && let Ok(n) = v.parse()
        {
            cfg.health_interval_ms = n;
        }
        if let Ok(v) = env::var("FAIL_THRESHOLD")
            && let Ok(n) = v.parse()
        {
            cfg.fail_threshold = n;
        }
        if let Ok(v) = env::var("RECOVERY_THRESHOLD")
            && let Ok(n) = v.parse()
        {
            cfg.recovery_threshold = n;
        }
        if let Ok(v) = env::var("REQUEST_TIMEOUT_SECS")
            && let Ok(n) = v.parse()
        {
            cfg.request_timeout_secs = n;
        }
        if let Ok(v) = env::var("DRAIN_TIMEOUT_SECS")
            && let Ok(n) = v.parse()
        {
            cfg.drain_timeout_secs = n;
        }
        cfg
    }
}
