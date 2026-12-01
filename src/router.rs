use crate::config::RoutingPolicy;
use crate::metrics::{BackendLabels, Metrics};
use serde::Serialize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use xxhash_rust::xxh3::xxh3_64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingOutcome {
    AffinityHit,
    LoadOverflow,
    LeastLoaded,
    RoundRobin,
    Fallback,
}

impl RoutingOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AffinityHit => "affinity_hit",
            Self::LoadOverflow => "load_overflow",
            Self::LeastLoaded => "least_loaded",
            Self::RoundRobin => "round_robin",
            Self::Fallback => "fallback",
        }
    }
}

#[derive(Debug)]
pub struct BackendNode {
    pub id: usize,
    pub url: String,
    pub healthy: AtomicBool,
    pub consecutive_failures: AtomicUsize,
    pub consecutive_successes: AtomicUsize,
    pub in_flight: AtomicUsize,
    pub vllm_running: AtomicUsize,
    pub vllm_waiting: AtomicUsize,
    /// GPU KV-cache ratio scaled to basis points (0..=10000) for lock-free atomic reads.
    pub vllm_gpu_cache_bps: AtomicU64,
}

impl BackendNode {
    pub fn new(id: usize, url: String) -> Self {
        Self {
            id,
            url,
            healthy: AtomicBool::new(true),
            consecutive_failures: AtomicUsize::new(0),
            consecutive_successes: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            vllm_running: AtomicUsize::new(0),
            vllm_waiting: AtomicUsize::new(0),
            vllm_gpu_cache_bps: AtomicU64::new(0),
        }
    }

    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }

    pub fn effective_load(&self) -> usize {
        let inflight = self.in_flight.load(Ordering::Relaxed);
        let vllm_load =
            self.vllm_running.load(Ordering::Relaxed) + self.vllm_waiting.load(Ordering::Relaxed);
        inflight.max(vllm_load)
    }

    pub fn gpu_cache_ratio(&self) -> f64 {
        self.vllm_gpu_cache_bps.load(Ordering::Relaxed) as f64 / 10_000.0
    }

    pub fn set_vllm_telemetry(&self, running: usize, waiting: usize, gpu_cache_ratio: f64) {
        self.vllm_running.store(running, Ordering::Relaxed);
        self.vllm_waiting.store(waiting, Ordering::Relaxed);
        let bps = (gpu_cache_ratio.clamp(0.0, 1.0) * 10_000.0).round() as u64;
        self.vllm_gpu_cache_bps.store(bps, Ordering::Relaxed);
    }
}

#[derive(Debug, Serialize)]
pub struct BackendSnapshot {
    pub id: usize,
    pub url: String,
    pub healthy: bool,
    pub in_flight: usize,
    pub vllm_running: usize,
    pub vllm_waiting: usize,
    pub gpu_cache_ratio: f64,
}

pub struct InFlightGuard {
    node: Arc<BackendNode>,
    metrics: Arc<Metrics>,
}

impl InFlightGuard {
    pub fn new(node: Arc<BackendNode>, metrics: Arc<Metrics>) -> Self {
        let current = node.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
        metrics
            .backend_inflight
            .get_or_create(&BackendLabels {
                backend: node.url.clone(),
            })
            .set(current as i64);
        Self { node, metrics }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let prev = self.node.in_flight.fetch_sub(1, Ordering::AcqRel);
        let current = prev.saturating_sub(1);
        self.metrics
            .backend_inflight
            .get_or_create(&BackendLabels {
                backend: self.node.url.clone(),
            })
            .set(current as i64);
    }
}

pub struct RoutingDecision {
    pub node: Arc<BackendNode>,
    pub outcome: RoutingOutcome,
}

pub struct RouterPool {
    backends: Vec<Arc<BackendNode>>,
    ring: Vec<(u64, usize)>,
    policy: RoutingPolicy,
    load_factor_cap: f64,
    max_inflight_per_backend: usize,
    gpu_cache_high_watermark: f64,
    rr_cursor: AtomicUsize,
}

impl RouterPool {
    pub fn new(
        urls: Vec<String>,
        policy: RoutingPolicy,
        virtual_nodes: usize,
        load_factor_cap: f64,
        max_inflight_per_backend: usize,
        gpu_cache_high_watermark: f64,
    ) -> Self {
        let backends: Vec<Arc<BackendNode>> = urls
            .into_iter()
            .enumerate()
            .map(|(id, url)| Arc::new(BackendNode::new(id, url)))
            .collect();

        let vnodes = virtual_nodes.max(1);
        let mut ring = Vec::with_capacity(backends.len() * vnodes);
        for b in &backends {
            for v in 0..vnodes {
                let key = format!("{}#{}", b.url, v);
                ring.push((xxh3_64(key.as_bytes()), b.id));
            }
        }
        ring.sort_unstable_by_key(|&(h, _)| h);

        Self {
            backends,
            ring,
            policy,
            load_factor_cap: load_factor_cap.max(1.0),
            max_inflight_per_backend: max_inflight_per_backend.max(1),
            gpu_cache_high_watermark: gpu_cache_high_watermark.clamp(0.1, 1.0),
            rr_cursor: AtomicUsize::new(0),
        }
    }

    pub fn backends(&self) -> &[Arc<BackendNode>] {
        &self.backends
    }

    pub fn healthy_count(&self) -> usize {
        self.backends.iter().filter(|b| b.is_healthy()).count()
    }

    pub fn total_inflight(&self) -> usize {
        self.backends
            .iter()
            .map(|b| b.in_flight.load(Ordering::Relaxed))
            .sum()
    }

    pub fn snapshots(&self) -> Vec<BackendSnapshot> {
        self.backends
            .iter()
            .map(|b| BackendSnapshot {
                id: b.id,
                url: b.url.clone(),
                healthy: b.is_healthy(),
                in_flight: b.in_flight.load(Ordering::Relaxed),
                vllm_running: b.vllm_running.load(Ordering::Relaxed),
                vllm_waiting: b.vllm_waiting.load(Ordering::Relaxed),
                gpu_cache_ratio: b.gpu_cache_ratio(),
            })
            .collect()
    }

    pub fn select(
        &self,
        prefix_key: Option<u64>,
        exclude_id: Option<usize>,
    ) -> Option<RoutingDecision> {
        let candidates: Vec<&Arc<BackendNode>> = self
            .backends
            .iter()
            .filter(|b| b.is_healthy() && Some(b.id) != exclude_id)
            .collect();

        if candidates.is_empty() {
            return None;
        }

        match self.policy {
            RoutingPolicy::RoundRobin => {
                let idx = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % candidates.len();
                Some(RoutingDecision {
                    node: Arc::clone(candidates[idx]),
                    outcome: RoutingOutcome::RoundRobin,
                })
            }
            RoutingPolicy::LeastLoaded => {
                let best = candidates
                    .into_iter()
                    .min_by_key(|b| b.effective_load())
                    .expect("non-empty candidates");
                Some(RoutingDecision {
                    node: Arc::clone(best),
                    outcome: RoutingOutcome::LeastLoaded,
                })
            }
            RoutingPolicy::PrefixBounded => {
                let Some(key) = prefix_key else {
                    let best = candidates
                        .into_iter()
                        .min_by_key(|b| b.effective_load())
                        .expect("non-empty candidates");
                    return Some(RoutingDecision {
                        node: Arc::clone(best),
                        outcome: RoutingOutcome::LeastLoaded,
                    });
                };

                let total_load: usize = candidates.iter().map(|b| b.effective_load()).sum();
                let avg_load = (total_load as f64) / (candidates.len() as f64);
                let soft_cap = ((avg_load + 1.0) * self.load_factor_cap).ceil().max(1.0) as usize;
                let cap = soft_cap.min(self.max_inflight_per_backend);

                let start_idx = match self.ring.binary_search_by_key(&key, |&(h, _)| h) {
                    Ok(i) => i,
                    Err(i) => {
                        if i >= self.ring.len() {
                            0
                        } else {
                            i
                        }
                    }
                };

                let mut seen = vec![false; self.backends.len()];
                let mut first_healthy_seen = false;

                for offset in 0..self.ring.len() {
                    let (_, backend_id) = self.ring[(start_idx + offset) % self.ring.len()];
                    if seen[backend_id] {
                        continue;
                    }
                    seen[backend_id] = true;

                    if Some(backend_id) == exclude_id {
                        continue;
                    }
                    let node = &self.backends[backend_id];
                    if !node.is_healthy() {
                        continue;
                    }

                    let under_load_cap = node.effective_load() < cap;
                    let under_kv_watermark = node.gpu_cache_ratio() < self.gpu_cache_high_watermark;

                    if under_load_cap && under_kv_watermark {
                        let outcome = if !first_healthy_seen {
                            RoutingOutcome::AffinityHit
                        } else {
                            RoutingOutcome::LoadOverflow
                        };
                        return Some(RoutingDecision {
                            node: Arc::clone(node),
                            outcome,
                        });
                    }
                    first_healthy_seen = true;
                }

                // All healthy backends are above soft cap or KV-cache watermark -> pick least loaded
                let best = candidates
                    .into_iter()
                    .min_by_key(|b| b.effective_load())
                    .expect("non-empty candidates");
                Some(RoutingDecision {
                    node: Arc::clone(best),
                    outcome: RoutingOutcome::Fallback,
                })
            }
        }
    }
}
