//! Cooperative single-GPU-thread multi-slot inference scheduler (`--slots N`).
//!
//! One owner thread holds [`LlamaModel`], [`Tokenizer`], and `N` independent [`KvCache`] slots in
//! unified memory (`1x` model weight footprint regardless of `--slots`). Active slots interleave
//! chunked prompt prefill (`prefill_chunk` tokens/tick) and single-token decode (`1` token/tick)
//! round-robin, materializing `slot.cache.arrays()` via [`crate::eval`] on every tick, with
//! automatic multi-turn prefix KV cache reuse and LRU slot eviction.

use super::chat::{ChatRenderConfig, ThoughtProtocol};
use super::embed::{EmbedJob, RerankJob};
use super::tools::{ParsedToolCall, ToolCallDelta, ToolDef, ToolFamily};
use super::watcher::{DisconnectGuard, DisconnectWatcher};
use crate::grammar::{Grammar, GrammarActivation};
use crate::random::SamplerChainParams;
use crate::{Error, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Instant;

mod admit;
mod slot_ops;
pub(in crate::serve) mod tick;

pub use tick::run_engine_loop;

/// Streaming / completion events emitted by a slot to its waiting HTTP connection.
#[derive(Debug)]
pub enum JobEvent {
    Delta {
        reasoning: String,
        content: String,
        tool_calls: Vec<ToolCallDelta>,
        /// Per-token logprobs for the tokens behind this delta (empty unless requested).
        logprobs: Vec<super::logprobs::TokenLogprob>,
    },
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        reused_tokens: usize,
        completion_tokens: usize,
        tool_calls: Vec<ParsedToolCall>,
    },
    Error {
        code: u16,
        message: String,
    },
}

/// Request queued from an HTTP worker thread onto the GPU scheduler.
pub struct GenerationJob {
    pub req_id: u64,
    pub prompt_tokens: Vec<u32>,
    pub system_prefix_len: usize,
    /// Tool calls already in the prompt's history (Kimi numbers new call ids after them).
    pub history_calls: usize,
    pub explicit_prefix_len: Option<usize>,
    pub cache_prompt: bool,
    pub stream: bool,
    pub protocol: ThoughtProtocol,
    pub split_reasoning: bool,
    pub max_new: usize,
    pub params: SamplerChainParams,
    pub custom_dry_breakers: bool,
    pub seed: u64,
    pub stop_strings: Vec<String>,
    pub grammar: Option<(Grammar, GrammarActivation)>,
    pub tools: Option<(ToolFamily, Vec<ToolDef>)>,
    /// `logit_bias` + logprob capture (`Default` = neither).
    pub ext: super::logprobs::SampleExt,
    /// LoRA adapter set the request runs with (empty: the base model / `model.adapter`).
    pub lora: super::lora_set::AdapterSetKey,
    /// Images of the prompt (their media ids are in `prompt_tokens`); encoded at admission.
    pub media: Vec<crate::vision::media::PendingImage>,
    pub cancelled: Arc<AtomicBool>,
    pub tx: mpsc::Sender<JobEvent>,
}

/// Public snapshot of one server slot (`GET /slots`).
#[derive(Clone, Debug)]
pub struct SlotStatus {
    pub id: usize,
    pub is_processing: bool,
    pub req_id: Option<u64>,
    pub n_ctx: usize,
    pub n_past: usize,
    pub n_decoded: usize,
}

struct AtomicSlotStatus {
    id: usize,
    n_ctx: usize,
    is_processing: AtomicBool,
    req_id: AtomicU64, // 0 => None
    n_past: AtomicUsize,
    n_decoded: AtomicUsize,
}

impl AtomicSlotStatus {
    fn new(id: usize, n_ctx: usize) -> Self {
        AtomicSlotStatus {
            id,
            n_ctx,
            is_processing: AtomicBool::new(false),
            req_id: AtomicU64::new(0),
            n_past: AtomicUsize::new(0),
            n_decoded: AtomicUsize::new(0),
        }
    }

    fn store(&self, is_processing: bool, req_id: Option<u64>, n_past: usize, n_decoded: usize) {
        self.req_id.store(req_id.unwrap_or(0), Ordering::Relaxed);
        self.n_past.store(n_past, Ordering::Relaxed);
        self.n_decoded.store(n_decoded, Ordering::Relaxed);
        self.is_processing.store(is_processing, Ordering::Release);
    }

    fn snapshot(&self) -> SlotStatus {
        let is_processing = self.is_processing.load(Ordering::Acquire);
        let raw_id = self.req_id.load(Ordering::Relaxed);
        SlotStatus {
            id: self.id,
            is_processing,
            req_id: (raw_id != 0).then_some(raw_id),
            n_ctx: self.n_ctx,
            n_past: self.n_past.load(Ordering::Relaxed),
            n_decoded: self.n_decoded.load(Ordering::Relaxed),
        }
    }
}

/// Reason an enqueue onto a model's [`SharedScheduler`] was rejected.
#[derive(Debug, Clone)]
pub enum EnqueueError {
    /// Per-model `max_queue_depth` reached (HTTP 429 for this model only).
    QueueFull { limit: usize },
    /// Server or model is shutting down / draining (HTTP 503).
    Shutdown,
    /// Internal lock error (HTTP 500).
    Internal(String),
}

impl EnqueueError {
    pub fn to_http(&self) -> (u16, &'static str, String) {
        match self {
            EnqueueError::QueueFull { limit } => (
                429,
                "rate_limit_error",
                format!("model request queue is full (limit={limit})"),
            ),
            EnqueueError::Shutdown => (503, "server_error", "server is shutting down".into()),
            EnqueueError::Internal(m) => (500, "server_error", m.clone()),
        }
    }
}

pub(super) struct QueueInner {
    pending: VecDeque<(GenerationJob, Instant)>,
    pending_embed: VecDeque<EmbedJob>,
    pending_rerank: VecDeque<RerankJob>,
    pending_slot_ops: VecDeque<super::slot_store::SlotOp>,
    shutdown: bool,
}

/// Thread-safe handle shared between HTTP connection threads and the GPU scheduler loop.
pub struct SharedScheduler {
    pub(super) inner: Mutex<QueueInner>,
    cv: Condvar,
    slots: Vec<AtomicSlotStatus>,
    watcher: Option<Arc<DisconnectWatcher>>,
    next_req_id: AtomicU64,
    max_queue_depth: AtomicUsize,
    wake_hook: std::sync::OnceLock<Arc<dyn Fn() + Send + Sync>>,
    pub alias: String,
    pub ctx_size: usize,
    pub num_slots: usize,
    pub default_max_tokens: usize,
    pub reasoning_split: bool,
    pub api_key: Option<String>,
    pub is_qwen4: bool,
    pub exec_mode: crate::ExecMode,
    pub chat_render: Arc<ChatRenderConfig>,
    pub(crate) metrics: super::metrics::ServeMetrics,
    spec_counters: super::spec::SpecCounters,
    /// KV persistence / context-shift options (set once by `serve_with_listener`).
    persist: std::sync::OnceLock<super::slot_store::PersistConfig>,
    /// Runtime LoRA adapters (`--lora`), their global scales and resolved per-request sets.
    pub(crate) lora: super::lora_set::LoraBank,
    /// Image input (`--mmproj`): the model's media store, set once at load.
    vision: std::sync::OnceLock<VisionFront>,
}

/// What request threads need for image input: the store (decode, hash, token grid, handles),
/// the placeholder text each image part becomes, and that text's token id.
pub struct VisionFront {
    pub store: Arc<crate::vision::media::MediaStore>,
    pub marker: String,
    pub pad_id: u32,
}

impl SharedScheduler {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        alias: String,
        ctx_size: usize,
        num_slots: usize,
        default_max_tokens: usize,
        reasoning_split: bool,
        api_key: Option<String>,
        is_qwen4: bool,
        exec_mode: crate::ExecMode,
        chat_render: Arc<ChatRenderConfig>,
    ) -> Arc<Self> {
        let slots = (0..num_slots).map(|id| AtomicSlotStatus::new(id, ctx_size)).collect();
        Arc::new(SharedScheduler {
            inner: Mutex::new(QueueInner {
                pending: VecDeque::new(),
                pending_embed: VecDeque::new(),
                pending_rerank: VecDeque::new(),
                pending_slot_ops: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            slots,
            watcher: DisconnectWatcher::new(),
            next_req_id: AtomicU64::new(1),
            max_queue_depth: AtomicUsize::new(0),
            wake_hook: std::sync::OnceLock::new(),
            alias,
            ctx_size,
            num_slots,
            default_max_tokens,
            reasoning_split,
            api_key,
            is_qwen4,
            exec_mode,
            chat_render,
            metrics: super::metrics::ServeMetrics::default(),
            spec_counters: super::spec::SpecCounters::default(),
            persist: std::sync::OnceLock::new(),
            lora: super::lora_set::LoraBank::default(),
            vision: std::sync::OnceLock::new(),
        })
    }

    /// Enable image input (first call wins).
    pub fn set_vision(&self, v: VisionFront) {
        let _ = self.vision.set(v);
    }

    /// The image input front, when a vision projector is loaded.
    pub fn vision(&self) -> Option<&VisionFront> {
        self.vision.get()
    }

    /// Install the persistence options (first call wins).
    pub(crate) fn set_persist(&self, cfg: super::slot_store::PersistConfig) {
        let _ = self.persist.set(cfg);
    }

    /// The persistence / context-shift options (defaults when never set).
    pub(crate) fn persist(&self) -> &super::slot_store::PersistConfig {
        static DEFAULT: std::sync::OnceLock<super::slot_store::PersistConfig> = std::sync::OnceLock::new();
        self.persist.get().unwrap_or_else(|| DEFAULT.get_or_init(super::slot_store::PersistConfig::default))
    }

    /// Configure a per-model bounded queue depth (`0` = unbounded).
    pub(crate) fn set_max_queue_depth(&self, limit: usize) {
        self.max_queue_depth.store(limit, Ordering::Relaxed);
    }

    /// Install a router-level wake callback invoked whenever work is enqueued onto this model.
    pub(crate) fn set_wake_hook(&self, hook: Arc<dyn Fn() + Send + Sync>) {
        let _ = self.wake_hook.set(hook);
    }

    fn notify_engine(&self) {
        self.cv.notify_one();
        if let Some(hook) = self.wake_hook.get() {
            hook();
        }
    }

    /// Queue a slot save / restore / erase for the engine thread.
    pub fn enqueue_slot_op(&self, op: super::slot_store::SlotOp) -> Result<()> {
        let mut g = self.inner.lock().map_err(|_| Error::Internal("scheduler mutex poisoned".into()))?;
        if g.shutdown {
            return Err(Error::Io("server is shutting down".into()));
        }
        g.pending_slot_ops.push_back(op);
        drop(g);
        self.notify_engine();
        Ok(())
    }

    pub(crate) fn watch_disconnect(
        &self,
        stream: &std::net::TcpStream,
        cancelled: &Arc<AtomicBool>,
    ) -> Option<DisconnectGuard> {
        self.watcher.as_ref()?.watch(stream, cancelled)
    }

    pub(crate) fn watcher(&self) -> Option<Arc<DisconnectWatcher>> {
        self.watcher.clone()
    }

    pub fn alloc_req_id(&self) -> u64 {
        self.next_req_id.fetch_add(1, Ordering::Relaxed)
    }

    fn check_queue_limit(&self, g: &QueueInner) -> std::result::Result<(), EnqueueError> {
        let limit = self.max_queue_depth.load(Ordering::Relaxed);
        if limit > 0 && (g.pending.len() + g.pending_embed.len() + g.pending_rerank.len()) >= limit {
            self.metrics.inc_rejected_429();
            return Err(EnqueueError::QueueFull { limit });
        }
        Ok(())
    }

    pub fn try_enqueue(&self, job: GenerationJob) -> std::result::Result<(), EnqueueError> {
        let mut g = self.inner.lock().map_err(|_| EnqueueError::Internal("scheduler mutex poisoned".into()))?;
        if g.shutdown {
            return Err(EnqueueError::Shutdown);
        }
        self.check_queue_limit(&g)?;
        g.pending.push_back((job, Instant::now()));
        drop(g);
        self.notify_engine();
        Ok(())
    }

    pub fn try_enqueue_embed(&self, job: EmbedJob) -> std::result::Result<(), EnqueueError> {
        let mut g = self.inner.lock().map_err(|_| EnqueueError::Internal("scheduler mutex poisoned".into()))?;
        if g.shutdown {
            return Err(EnqueueError::Shutdown);
        }
        self.check_queue_limit(&g)?;
        g.pending_embed.push_back(job);
        drop(g);
        self.notify_engine();
        Ok(())
    }

    pub fn try_enqueue_rerank(&self, job: RerankJob) -> std::result::Result<(), EnqueueError> {
        let mut g = self.inner.lock().map_err(|_| EnqueueError::Internal("scheduler mutex poisoned".into()))?;
        if g.shutdown {
            return Err(EnqueueError::Shutdown);
        }
        self.check_queue_limit(&g)?;
        g.pending_rerank.push_back(job);
        drop(g);
        self.notify_engine();
        Ok(())
    }

    pub fn enqueue(&self, job: GenerationJob) -> Result<()> {
        self.try_enqueue(job).map_err(|e| match e {
            EnqueueError::QueueFull { limit } => Error::Io(format!("model request queue is full (limit={limit})")),
            EnqueueError::Shutdown => Error::Io("server is shutting down".into()),
            EnqueueError::Internal(m) => Error::Internal(m),
        })
    }

    pub fn enqueue_embed(&self, job: EmbedJob) -> Result<()> {
        self.try_enqueue_embed(job).map_err(|e| match e {
            EnqueueError::QueueFull { limit } => Error::Io(format!("model request queue is full (limit={limit})")),
            EnqueueError::Shutdown => Error::Io("server is shutting down".into()),
            EnqueueError::Internal(m) => Error::Internal(m),
        })
    }

    pub fn enqueue_rerank(&self, job: RerankJob) -> Result<()> {
        self.try_enqueue_rerank(job).map_err(|e| match e {
            EnqueueError::QueueFull { limit } => Error::Io(format!("model request queue is full (limit={limit})")),
            EnqueueError::Shutdown => Error::Io("server is shutting down".into()),
            EnqueueError::Internal(m) => Error::Internal(m),
        })
    }

    /// Fail every queued job with `code`/`msg` (used on shutdown, drain-abort, or unhealthy isolation).
    pub(crate) fn fail_queued_jobs(&self, code: u16, msg: &str, set_shutdown: bool) {
        let (gen_jobs, embed_jobs, rerank_jobs, slot_ops) = {
            let mut g = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if set_shutdown {
                g.shutdown = true;
            }
            self.cv.notify_all();
            (
                std::mem::take(&mut g.pending),
                std::mem::take(&mut g.pending_embed),
                std::mem::take(&mut g.pending_rerank),
                std::mem::take(&mut g.pending_slot_ops),
            )
        };
        for op in slot_ops {
            let _ = op.tx.send(Err((code, msg.into())));
        }
        for (job, _) in gen_jobs {
            let _ = job.tx.send(JobEvent::Error { code, message: msg.into() });
        }
        for job in embed_jobs {
            let _ = job.tx.send(Err((code, msg.into())));
        }
        for job in rerank_jobs {
            let _ = job.tx.send(Err((code, msg.into())));
        }
    }

    /// Stop accepting work and answer every queued job with 503: the engine never pops them
    /// after shutdown, and their HTTP workers would otherwise wait on the reply forever (and
    /// `serve_with_listener`, which joins the workers, would never return).
    pub fn signal_shutdown(&self) {
        self.fail_queued_jobs(503, "server is shutting down", true);
        if let Some(hook) = self.wake_hook.get() {
            hook();
        }
    }

    /// Total pending jobs across generation, embedding, and rerank queues.
    pub(crate) fn total_queue_depth(&self) -> usize {
        self.inner
            .lock()
            .map_or(0, |g| g.pending.len() + g.pending_embed.len() + g.pending_rerank.len())
    }

    /// Whether this scheduler has any queued work waiting to be popped.
    pub(crate) fn has_queued_work(&self) -> bool {
        self.inner.lock().is_ok_and(|g| {
            !g.pending.is_empty()
                || !g.pending_embed.is_empty()
                || !g.pending_rerank.is_empty()
                || !g.pending_slot_ops.is_empty()
        })
    }

    pub fn is_shutdown(&self) -> bool {
        self.inner.lock().map_or(true, |g| g.shutdown)
    }

    /// Server-wide speculative decoding counters (draft model / n-gram steps, drafted, accepted).
    pub fn spec_counters(&self) -> super::spec::SpecCountersSnapshot {
        self.spec_counters.snapshot()
    }

    pub(super) fn spec_counters_ref(&self) -> &super::spec::SpecCounters {
        &self.spec_counters
    }

    pub fn slot_snapshots(&self) -> Vec<SlotStatus> {
        self.slots.iter().map(AtomicSlotStatus::snapshot).collect()
    }

    pub(super) fn pending_len(&self) -> usize {
        self.inner.lock().map_or(0, |g| g.pending.len())
    }

    pub(super) fn update_slot(&self, id: usize, is_processing: bool, req_id: Option<u64>, n_past: usize, n_decoded: usize) {
        if let Some(s) = self.slots.get(id) {
            s.store(is_processing, req_id, n_past, n_decoded);
        }
    }
}

/// Pick at most one prefilling slot per tick (fewest remaining tokens, earliest `started_at`, lowest `slot_id`).
pub(super) fn pick_next_prefill_slot(candidates: impl IntoIterator<Item = (usize, usize, Instant, usize)>) -> Option<usize> {
    candidates.into_iter().filter(|&(_, rem, _, _)| rem > 0).min_by_key(|&(_, r, t, id)| (r, t, id)).map(|(i, ..)| i)
}

#[cfg(test)]
mod tests {
    use super::pick_next_prefill_slot;
    use std::time::{Duration, Instant};

    #[test]
    fn shortest_remaining_prefill_finishes_cold_burst_sequentially() {
        let (t0, mut rem, mut order) = (Instant::now(), [8192usize; 8], Vec::new());
        while rem.iter().any(|&r| r > 0) {
            let Some(c) = pick_next_prefill_slot((0..8).map(|i| (i, rem[i], t0 + Duration::from_millis(i as u64), i))) else { break };
            rem[c] = rem[c].saturating_sub(2048);
            if rem[c] == 0 { order.push(c); }
        }
        assert_eq!(order, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(pick_next_prefill_slot([(0, 0, t0, 0), (1, 0, t0, 1)]), None);
    }
}
