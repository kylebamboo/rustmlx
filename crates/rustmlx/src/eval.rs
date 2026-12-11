//! Graph evaluation.
//!
//! Phase-1 rules:
//! - Topologically order all pending nodes reachable from the roots (depth-first, then
//!   grouped by dependency level within windows: `level_order`).
//! - GPU nodes are encoded into concurrent compute encoders with a memory barrier wherever a
//!   node depends on (or overwrites) a buffer touched since the last barrier, and between the
//!   dispatches of one node (`OpenBatch::order`, `NodeEncoder`): each dispatch reads exactly
//!   what it would on a serial encoder, while independent nodes may overlap.
//! - GPU nodes are encoded one dispatch per node into command buffers of at most
//!   SUBMIT_DISPATCHES dispatches, each committed without waiting as soon as it is full, so
//!   the GPU starts while the host still encodes (Metal runs a queue's command buffers in
//!   commit order and tracks the resources between them). The host waits only at a flush:
//!   at the end, before a CPU node, or when the work since the last flush exceeds
//!   BATCH_MAX_BYTES / BATCH_MAX_DISPATCHES (bounded memory).
//! - Before a CPU node runs, the pending GPU batch is committed and awaited (the CPU
//!   reads the same unified-memory buffers).
//! - A node becomes `Ready` only after the command buffer that computed it (and every one
//!   before it) completed successfully, so a failed eval leaves the graph pending (and
//!   re-evaluable).
//! - Inputs (and therefore their buffers) stay alive until that point; only then can
//!   their storage return to the pool.
//! - Error paths drop the open batch; `metal::ComputeEncoder`'s Drop ends the encoder and the
//!   uncommitted command buffer is discarded. Committed ones are waited for before their
//!   inputs are released.
//! - One autorelease pool per eval.

use crate::alloc::Storage;
use crate::array::{Array, Device, Node, Prim, ReduceOp, State};
use crate::layout::*;
use kernels::metal::{CommandBuffer, ComputeEncoder, Error, MTLSize, Result, autorelease_pool};
use kernels::{AttnParams, Layout1, Layout2, MAX_DIMS, MatmulParams, THREADGROUP};
use reference::dtype::Dtype;
use reference::elementwise::{BinaryOp, UnaryOp};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

type Resolved = HashMap<*const Node, Arc<Storage>>;

/// Evaluate every array in `roots` (and everything they depend on).
pub fn eval(roots: &[&Array]) -> Result<()> {
    eval_with(roots, EvalOptions::default())
}

/// How [`eval_with`] schedules work. Never changes results: fused and unfused evaluation
/// are bit-identical by construction (docs/FP_CONTRACT.md).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EvalOptions {
    /// Fuse connected elementwise regions into generated kernels (one dispatch per region).
    pub fuse: bool,
}

impl Default for EvalOptions {
    fn default() -> Self {
        EvalOptions { fuse: true }
    }
}

/// [`eval`] with explicit scheduling options.
pub fn eval_with(roots: &[&Array], opts: EvalOptions) -> Result<()> {
    let order = level_order(topo_order(roots));
    if order.is_empty() {
        return Ok(());
    }
    let roots: HashSet<*const Node> = roots.iter().map(|r| r.ptr_id()).collect();
    autorelease_pool(|| run(order, &roots, opts))
}

/// Unevaluated nodes reachable from `roots`, counted per primitive kind (diagnostics, e.g.
/// to see what a graph is made of before fusing it). Sorted by count, descending.
pub fn graph_stats(roots: &[&Array]) -> Vec<(String, usize)> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for a in topo_order(roots) {
        if let Some((prim, _)) = a.pending() {
            let name = match prim {
                Prim::Binary(op) => format!("Binary({op:?})"),
                Prim::Unary(op) => format!("Unary({op:?})"),
                Prim::Reduce(op) => format!("Reduce({op:?})"),
                Prim::Compare(_) => "Compare".into(),
                p => format!("{p:?}").split(['{', '(']).next().unwrap_or("?").trim().to_string(),
            };
            *counts.entry(name).or_default() += 1;
        }
    }
    let mut v: Vec<(String, usize)> = counts.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v
}

/// Nodes per window of [`level_order`]: bounds how far a node moves from its depth-first
/// position (and so how many extra intermediates are live at once). Qwen3 0.6B decode
/// (ROADMAP, "Performance analysis"): 500 barriers per token without the sort, 419 with
/// windows of 64, 417-418 with 256 or 4096 (same speed), so 64.
const LEVEL_WINDOW: usize = 64;

/// A topological order that lets independent nodes run concurrently: within each window of
/// LEVEL_WINDOW consecutive nodes of the depth-first order, nodes are stably sorted by their
/// level (1 + the largest level of their in-eval inputs, 0 without any). Levels strictly
/// increase along edges and windows keep their order, so the result is still topological;
/// nodes of one level in a window are independent, so the batch encoder (`OpenBatch::order`)
/// runs them without a barrier between them (e.g. the q, k and v projections of a layer).
/// Only the schedule changes: every node computes the same function of the same input bits.
fn level_order(order: Vec<Array>) -> Vec<Array> {
    let pos: HashMap<*const Node, usize> = order.iter().enumerate().map(|(i, a)| (a.ptr_id(), i)).collect();
    let mut level = vec![0usize; order.len()];
    for (i, a) in order.iter().enumerate() {
        if let Some((_, inputs)) = a.pending() {
            level[i] = inputs.iter().filter_map(|x| pos.get(&x.ptr_id())).map(|&j| level[j] + 1).max().unwrap_or(0);
        }
    }
    let mut idx: Vec<usize> = (0..order.len()).collect();
    for w in idx.chunks_mut(LEVEL_WINDOW) {
        w.sort_by_key(|&i| level[i]); // stable
    }
    let mut slots: Vec<Option<Array>> = order.into_iter().map(Some).collect();
    idx.into_iter().filter_map(|i| slots[i].take()).collect()
}

/// Post-order DFS over pending nodes (iterative; graphs can be deep).
fn topo_order(roots: &[&Array]) -> Vec<Array> {
    let mut order = vec![];
    let mut visited: HashSet<*const Node> = HashSet::new();
    let mut stack: Vec<(Array, bool)> = roots.iter().rev().map(|a| ((*a).clone(), false)).collect();
    while let Some((a, expanded)) = stack.pop() {
        if expanded {
            order.push(a);
            continue;
        }
        if !visited.insert(a.ptr_id()) {
            continue;
        }
        let inputs = match &*a.0.state() {
            State::Ready(_) => continue,
            State::Pending { inputs, .. } => inputs.clone(),
        };
        stack.push((a, true));
        for i in inputs.into_iter().rev() {
            if !visited.contains(&i.ptr_id()) {
                stack.push((i, false));
            }
        }
    }
    order
}

/// Flush the open command buffer once its outputs exceed this many bytes or dispatches,
/// so long graphs run in bounded memory: after a flush, committed nodes drop their inputs
/// and intermediates nobody else holds return to the pool.
const BATCH_MAX_BYTES: usize = 256 << 20;
const BATCH_MAX_DISPATCHES: usize = 4096;

/// Dispatches after which the open command buffer is committed without waiting (host/GPU
/// overlap). Only the schedule changes: dispatches run in the same order with the same
/// inputs. See docs/ROADMAP.md, "Performance analysis", for the measurement.
const SUBMIT_DISPATCHES: usize = 64;

/// An open command buffer and its encoder. RAII sequencing is explicit, not left to field
/// declaration order: Drop ends the encoder, then releases the command buffer
/// (an uncommitted command buffer is simply discarded).
///
/// The encoder is concurrent: dispatches may overlap unless a barrier separates them.
/// [`OpenBatch::order`] puts a barrier before a node exactly when it reads a buffer written,
/// or writes a buffer read or written, since the last barrier, and [`NodeEncoder`] separates
/// the dispatches of one node. So every dispatch still sees exactly the data it saw on a
/// serial encoder (same kernels, same inputs, same bits); only independent nodes (e.g. the
/// q/k/v projections) overlap. Buffers are identified by their `Storage`: each owns one
/// Metal buffer, and every storage bound in the open batch stays alive until it completes
/// (inputs in `keep_alive`, outputs in `resolved`), so no address is reused within it.
struct OpenBatch {
    enc: Option<ComputeEncoder>,
    cb: Option<CommandBuffer>,
    /// Storages read / written by the dispatches since the last barrier.
    read: HashSet<usize>,
    written: HashSet<usize>,
}

impl OpenBatch {
    fn new(ctx: &kernels::Context) -> Result<OpenBatch> {
        let cb = ctx.queue.command_buffer()?;
        let enc = cb.compute_encoder_concurrent()?;
        Ok(OpenBatch { enc: Some(enc), cb: Some(cb), read: HashSet::new(), written: HashSet::new() })
    }

    fn encoder(&self) -> Result<&ComputeEncoder> {
        self.enc.as_ref().ok_or_else(|| Error::Internal("open batch without encoder".into()))
    }

    /// Order the next node (reading `reads`, writing `writes`) after the dispatches it
    /// depends on: a barrier on any read-after-write, write-after-read or write-after-write
    /// hazard with the dispatches since the last barrier. A node must declare every buffer
    /// it writes besides its own fresh scratch (which `NodeEncoder` orders). Today writes are
    /// fresh outputs or a donated `write_slice` destination that no pending work binds, so
    /// the write-after-read case cannot occur; it guards future in-place primitives.
    fn order(&mut self, reads: &[&Storage], writes: &[&Storage]) -> Result<()> {
        let id = |s: &&Storage| *s as *const Storage as usize;
        let hazard = reads.iter().any(|s| self.written.contains(&id(s))) || writes.iter().any(|s| self.written.contains(&id(s)) || self.read.contains(&id(s)));
        if hazard {
            self.encoder()?.memory_barrier_buffers();
            count(0, 1);
            self.read.clear();
            self.written.clear();
        }
        self.read.extend(reads.iter().map(id));
        self.written.extend(writes.iter().map(id));
        Ok(())
    }

    /// End encoding and commit without waiting.
    fn submit(mut self) -> Option<CommandBuffer> {
        if let Some(enc) = self.enc.take() {
            enc.end_encoding();
        }
        let cb = self.cb.take()?;
        cb.commit();
        COMMAND_BUFFERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(test)]
        LOCAL_COMMAND_BUFFERS.with(|c| c.set(c.get() + 1));
        Some(cb)
    }
}

/// The batch's encoder as one node sees it: a barrier separates each of the node's
/// dispatches from the previous one (a node's dispatches may communicate through scratch
/// or its output), so within a node the order is the serial one. Only argument setters and
/// these dispatch methods are exposed (no Deref to the raw encoder).
pub(crate) struct NodeEncoder<'a> {
    enc: &'a ComputeEncoder,
    /// dispatches encoded for this node (counted here, not trusted from the encoder's result)
    dispatches: std::cell::Cell<usize>,
    /// barriers this encoder inserted (one before each dispatch after the first)
    barriers: std::cell::Cell<usize>,
    /// addresses of every buffer bound for this node, checked against the declared reads,
    /// writes and scratch by `check_bindings`
    bound: std::cell::RefCell<Vec<usize>>,
}

impl<'a> NodeEncoder<'a> {
    fn new(enc: &'a ComputeEncoder) -> NodeEncoder<'a> {
        NodeEncoder { enc, dispatches: std::cell::Cell::new(0), barriers: std::cell::Cell::new(0), bound: std::cell::RefCell::new(vec![]) }
    }

    fn dispatch_count(&self) -> usize {
        self.dispatches.get()
    }

    /// Every bound buffer must be one the node declared to `OpenBatch::order` (a read or a
    /// write) or scratch it allocated itself: an undeclared buffer would escape the hazard
    /// tracking and could overlap its producer under the concurrent scheduler.
    fn check_bindings(&self, declared: &[&Storage], scratch: &[Arc<Storage>]) -> Result<()> {
        let ok = |a: usize| declared.iter().any(|s| buffer_addr(s.buffer()) == a) || scratch.iter().any(|s| buffer_addr(s.buffer()) == a);
        match self.bound.borrow().iter().find(|&&a| !ok(a)) {
            Some(_) => Err(Error::Internal("a node bound a buffer it did not declare to the scheduler".into())),
            None => Ok(()),
        }
    }

    fn before_dispatch(&self) {
        if self.dispatches.replace(self.dispatches.get() + 1) > 0 {
            self.barriers.set(self.barriers.get() + 1);
            self.enc.memory_barrier_buffers();
            count(0, 1);
        }
    }

    pub(crate) fn dispatch_threadgroups(&self, groups: MTLSize, threads_per_group: MTLSize) {
        self.before_dispatch();
        self.enc.dispatch_threadgroups(groups, threads_per_group);
    }

    pub(crate) fn dispatch_threads(&self, threads: MTLSize, threads_per_group: MTLSize) {
        self.before_dispatch();
        self.enc.dispatch_threads(threads, threads_per_group);
    }
}

fn buffer_addr(b: &kernels::metal::Buffer) -> usize {
    std::ptr::from_ref(b) as usize
}

// No Deref to the raw encoder: a function taking `&ComputeEncoder` must not accept a node's
// encoder, or its dispatches would skip the barrier between them (this happened once). Only
// the argument setters are forwarded; dispatches go through the methods above.
impl NodeEncoder<'_> {
    pub(crate) fn set_pipeline(&self, p: &kernels::metal::ComputePipeline) {
        self.enc.set_pipeline(p);
    }

    pub(crate) fn set_buffer(&self, index: usize, buf: &kernels::metal::Buffer, offset: usize) {
        self.bound.borrow_mut().push(buffer_addr(buf));
        self.enc.set_buffer(index, buf, offset);
    }

    pub(crate) fn set_bytes(&self, index: usize, bytes: &[u8]) {
        self.enc.set_bytes(index, bytes);
    }

    pub(crate) fn set_value<T: kernels::metal::Pod>(&self, index: usize, value: T) {
        self.enc.set_value(index, value);
    }
}

/// A committed command buffer and everything its work touches. Its nodes become Ready only
/// after it (and every earlier one) completed; dropping it waits for completion first, so
/// its inputs never return to the pool while the GPU may still read them.
struct InFlight {
    cb: Option<CommandBuffer>,
    nodes: Vec<Array>,
    keep_alive: Vec<Arc<Storage>>,
}

impl InFlight {
    /// Wait for completion; surfaces GPU errors and counts GPU time.
    fn wait(&mut self) -> Result<()> {
        match self.cb.take() {
            Some(cb) => {
                let r = cb.wait();
                GPU_NANOS.fetch_add((cb.gpu_time() * 1e9).round() as u64, std::sync::atomic::Ordering::Relaxed);
                r
            }
            None => Ok(()),
        }
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if let Some(cb) = self.cb.take() {
            cb.wait_until_completed();
        }
    }
}

impl Drop for OpenBatch {
    fn drop(&mut self) {
        if let Some(enc) = self.enc.take() {
            enc.end_encoding();
            drop(enc);
        }
        drop(self.cb.take());
    }
}

/// GPU dispatches encoded by eval so far (diagnostics).
pub(crate) static DISPATCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Memory barriers encoded by eval so far (diagnostics: dispatches - barriers - command
/// buffers is how many dispatches could overlap their predecessor).
pub(crate) static BARRIERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    /// Per-thread twins of DISPATCHES / BARRIERS for tests: eval encodes on the calling thread,
    /// so a test reads only its own counts even while other tests evaluate concurrently.
    static LOCAL_COUNTS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    /// Per-thread twin of COMMAND_BUFFERS for tests (same reason).
    static LOCAL_COMMAND_BUFFERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count `d` dispatches and `b` barriers (process-wide diagnostics; per thread in tests).
fn count(d: usize, b: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    if d > 0 {
        DISPATCHES.fetch_add(d, Relaxed);
    }
    if b > 0 {
        BARRIERS.fetch_add(b, Relaxed);
    }
    #[cfg(test)]
    LOCAL_COUNTS.with(|c| {
        let (d0, b0) = c.get();
        c.set((d0 + d, b0 + b));
    });
}

/// GPU execution time of all command buffers eval has completed, in nanoseconds
/// (diagnostics: separates GPU time from host overhead and machine noise).
pub(crate) static GPU_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Per-dispatch GPU profiling (diagnostics): when on, every node or fused region runs in its
/// own command buffer and its GPU time is attributed to a kernel-class label.
pub(crate) static PROFILE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Profile table: label -> (dispatching nodes, GPU seconds).
pub(crate) static PROFILE_TABLE: std::sync::Mutex<Vec<(String, usize, f64)>> = std::sync::Mutex::new(Vec::new());

fn profile_on() -> bool {
    PROFILE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Flush and attribute the batch's GPU time to `label` (profile mode only).
fn profile_flush(label: &str, batch: &mut GpuBatch, resolved: &mut Resolved) -> Result<()> {
    let t0 = GPU_NANOS.load(std::sync::atomic::Ordering::Relaxed);
    flush(batch, resolved)?;
    let dt = GPU_NANOS.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(t0) as f64 * 1e-9;
    let mut tab = PROFILE_TABLE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    match tab.iter_mut().find(|e| e.0 == label) {
        Some(e) => {
            e.1 += 1;
            e.2 += dt;
        }
        None => tab.push((label.to_string(), 1, dt)),
    }
    Ok(())
}

/// Kernel-class label of a GPU node (profile mode).
fn prim_label(prim: Prim, inputs: &[Array]) -> String {
    match prim {
        Prim::QMatmul { .. } => {
            let x = &inputs[0];
            let rows: usize = x.shape()[..x.ndim().saturating_sub(1)].iter().product();
            if rows <= QMV_MAX_ROWS {
                "qmatvec".into()
            } else if x.shape()[x.ndim() - 2] <= QMM_SMALL_MAX_M {
                "qmatmul(small)".into()
            } else {
                "qmatmul".into()
            }
        }
        Prim::Attention { .. } => {
            if inputs[0].shape().get(2).is_some_and(|&t| t <= ATTN_DECODE_MAX_TQ) { "attention(decode)".into() } else { "attention(prefill)".into() }
        }
        Prim::Binary(_) | Prim::Unary(_) | Prim::Compare(_) | Prim::Where | Prim::Cast | Prim::Copy => "elementwise".into(),
        p => {
            let d = format!("{p:?}");
            d.split([' ', '(', '{']).next().unwrap_or("?").to_string()
        }
    }
}

/// write_slice evaluations that reused their destination's buffer (diagnostics, tests).
pub(crate) static IN_PLACE_WRITES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Gated-delta-rule evaluations that updated their state input's buffer in place.
pub(crate) static IN_PLACE_STATES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Command buffers committed by eval so far (process-wide; tests and diagnostics).
pub(crate) static COMMAND_BUFFERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The GPU work since the last flush: the open command buffer and the committed ones not yet
/// waited for. Owns everything the encoded work touches until it completes.
struct GpuBatch {
    open: Option<OpenBatch>,
    /// Nodes computed in the open command buffer, committed to Ready after completion.
    nodes: Vec<Array>,
    /// Input storages bound by the open command buffer's dispatches. Held until completion
    /// so the pool can never recycle a buffer the GPU may still read, even if another thread
    /// commits the same node first and drops its inputs.
    keep_alive: Vec<Arc<Storage>>,
    /// Dispatches in the open command buffer.
    open_dispatches: usize,
    /// Committed command buffers, in commit order.
    inflight: Vec<InFlight>,
    /// Bytes and dispatches since the last flush (open and in flight).
    bytes: usize,
    dispatches: usize,
}

impl GpuBatch {
    fn new() -> Self {
        GpuBatch { open: None, nodes: vec![], keep_alive: vec![], open_dispatches: 0, inflight: vec![], bytes: 0, dispatches: 0 }
    }

    /// Whether pending GPU work (open or in flight) binds `st`.
    fn binds(&self, st: &Arc<Storage>) -> bool {
        self.keep_alive.iter().chain(self.inflight.iter().flat_map(|f| f.keep_alive.iter())).any(|k| Arc::ptr_eq(k, st))
    }

    /// Commit the open command buffer without waiting, once it holds SUBMIT_DISPATCHES.
    fn maybe_submit(&mut self) {
        if self.open_dispatches >= SUBMIT_DISPATCHES {
            self.submit();
        }
    }

    /// Commit the open command buffer (if any) without waiting.
    fn submit(&mut self) {
        if let Some(cb) = self.open.take().and_then(OpenBatch::submit) {
            let (nodes, keep_alive) = (std::mem::take(&mut self.nodes), std::mem::take(&mut self.keep_alive));
            self.inflight.push(InFlight { cb: Some(cb), nodes, keep_alive });
        }
        self.open_dispatches = 0;
    }
}

fn storage_of(a: &Array, resolved: &Resolved) -> Result<Arc<Storage>> {
    a.storage()
        .or_else(|| resolved.get(&a.ptr_id()).cloned())
        .ok_or_else(|| Error::Internal("input used before it was evaluated".into()))
}

fn run(order: Vec<Array>, roots: &HashSet<*const Node>, opts: EvalOptions) -> Result<()> {
    let ctx = crate::context()?;
    // Storage for nodes computed during this eval but not yet committed to Ready.
    let mut resolved: Resolved = HashMap::new();
    let mut batch = GpuBatch::new();

    // Fusion plan: regions run as one generated dispatch at their first member. All new
    // kernels of this eval compile together (one library). Fusion only ever changes the
    // schedule: any region that cannot run fused (compile or pipeline failure, a member
    // evaluated concurrently) falls back to per-node dispatch.
    // Liveness for fusion: `users[i]` are the in-eval consumers of node i; `keep[i]` if it is
    // a root or held by anything the graph does not account for (optimizer state, user
    // handles): its reference count exceeds `order`'s one plus its in-graph consumers'.
    // Computed before planning, while no temporary handles inflate the counts.
    let mut region_of: Vec<Option<usize>> = vec![None; order.len()];
    let mut regions: Vec<Option<ReadyRegion>> = vec![];
    if opts.fuse {
        let (users, keep, key) = liveness(&order, roots);
        let generation = PLAN_GENERATION.load(std::sync::atomic::Ordering::Acquire);
        let cached = plan_cache_get(&key);
        let specs: Vec<Option<Arc<RegionSpec>>> = match &cached {
            Some(specs) => specs.as_ref().clone(),
            None => {
                let (specs, transient) = plan_regions(ctx, &order, &users, &keep);
                // cache only a plan of the whole graph as it was keyed: no node evaluated
                // concurrently during planning (that would shrink or break regions just once)
                if !transient && order.iter().all(|a| !a.is_evaluated()) {
                    plan_cache_put(key, Arc::new(specs.clone()), generation);
                }
                specs
            }
        };
        // instantiate: the spec's member/external positions on this eval's nodes; a region
        // whose members were evaluated concurrently runs per node
        for (r, spec) in specs.into_iter().enumerate() {
            let ready = spec.and_then(|spec| {
                let members: Vec<Array> = spec.members.iter().map(|&m| order[m].clone()).collect();
                let inputs: Vec<Vec<Array>> = members.iter().map(|m| m.pending().map(|(_, i)| i)).collect::<Option<_>>()?;
                let externals = spec.ext_refs.iter().map(|&(m, n)| inputs[m].get(n).cloned()).collect::<Option<Vec<_>>>()?;
                // the head's inputs, captured now: a concurrent commit of the head cannot
                // take them away before the dispatch (it then simply recomputes, same bits)
                let head_inputs = spec.head.map_or(vec![], |(j, _)| inputs[j].clone());
                Some(RegionRun { spec, members, externals, head_inputs })
            });
            if let Some(run) = &ready {
                for &m in &run.spec.members {
                    region_of[m] = Some(r);
                }
            }
            regions.push(ready);
        }
    }

    // Consume `order` so each node is held only by its consumers (and the batch) once
    // processed; that is what lets mid-eval flushes free intermediates.
    for (idx, node) in order.into_iter().enumerate() {
        let (prim, inputs) = match &*node.0.state() {
            State::Pending { prim, inputs } => (*prim, inputs.clone()),
            State::Ready(_) => continue,
        };
        if let Some(r) = region_of[idx] {
            if let Some(region) = regions[r].take() {
                run_region(ctx, &mut batch, &mut resolved, &region)?;
                if profile_on() {
                    let label = match region.spec.head {
                        Some((_, h)) => format!("fused+{h:?}"),
                        None => "fused elementwise".to_string(),
                    };
                    profile_flush(&label, &mut batch, &mut resolved)?;
                }
                if batch.bytes >= BATCH_MAX_BYTES || batch.dispatches >= BATCH_MAX_DISPATCHES {
                    flush(&mut batch, &mut resolved)?;
                }
                batch.maybe_submit();
            }
            let _ = (prim, inputs);
            continue; // computed by its region
        }

        if prim == Prim::View {
            // Read the source's state ONCE: if it is Ready, share that (final) storage and
            // commit now; otherwise use this eval's pending storage and commit after the
            // batch completes. Two separate reads raced with concurrent evals (review).
            match inputs[0].storage() {
                Some(ready) => {
                    resolved.insert(node.ptr_id(), ready);
                    commit(&node, &mut resolved)?;
                }
                None => {
                    let pending = resolved
                        .get(&inputs[0].ptr_id())
                        .cloned()
                        .ok_or_else(|| Error::Internal("view source used before it was evaluated".into()))?;
                    resolved.insert(node.ptr_id(), pending);
                    batch.nodes.push(node);
                }
            }
            continue;
        }

        let ins = inputs.iter().map(|i| storage_of(i, &resolved)).collect::<Result<Vec<_>>>()?;
        let out_bytes = node.size() * node.dtype().size();
        match node.device() {
            Device::Gpu => {
                // write_slice may take over dest's buffer if nothing else can observe it:
                // holders = the op's input list + `inputs` here; storage holders = dest's
                // Ready state + `ins` here (any view, other array or pending GPU use adds more)
                // the gated delta rule may take over its state input's buffer the same way
                // when that buffer is large enough for [state | y]
                let donor = match prim {
                    Prim::WriteSlice { .. } => Some(0),
                    Prim::GatedDeltaRule => Some(5),
                    _ => None,
                };
                let donor = donor.filter(|&i| inputs[i].donatable(2, 2) && !batch.binds(&ins[i]) && ins[i].buffer().len() >= out_bytes);
                let donate = donor.is_some();
                let out = if let Some(i) = donor {
                    let counter = if i == 0 { &IN_PLACE_WRITES } else { &IN_PLACE_STATES };
                    counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    ins[i].clone()
                } else {
                    Arc::new(Storage::alloc(out_bytes)?)
                };
                if batch.open.is_none() {
                    batch.open = Some(OpenBatch::new(ctx)?);
                }
                let held = batch.keep_alive.len();
                if let Some(open) = &mut batch.open {
                    let reads: Vec<&Storage> = ins.iter().map(|s| &**s).collect();
                    open.order(&reads, &[&*out])?;
                    let enc = NodeEncoder::new(open.encoder()?);
                    let claimed = encode_gpu((ctx, &enc), prim, &node, &inputs, &ins, &out, &mut batch.keep_alive)?;
                    let k = enc.dispatch_count();
                    if k != claimed {
                        return Err(Error::Internal(format!("{prim:?}: encoded {k} dispatches but reported {claimed}")));
                    }
                    let mut declared = reads.clone();
                    declared.push(&*out);
                    enc.check_bindings(&declared, &batch.keep_alive[held..])?;
                    batch.dispatches += k;
                    batch.open_dispatches += k;
                    count(k, 0);
                }
                // memory this node added to the batch: its output unless donated (no new
                // buffer), plus any scratch the encoder allocated (pushed to keep_alive)
                let scratch: usize = batch.keep_alive[held..].iter().map(|s| s.buffer().len()).sum();
                batch.bytes += if donate { 0 } else { out_bytes } + scratch;
                resolved.insert(node.ptr_id(), out);
                batch.keep_alive.extend(ins);
                batch.nodes.push(node);
                if profile_on() {
                    profile_flush(&prim_label(prim, &inputs), &mut batch, &mut resolved)?;
                }
                if batch.bytes >= BATCH_MAX_BYTES || batch.dispatches >= BATCH_MAX_DISPATCHES {
                    flush(&mut batch, &mut resolved)?;
                }
                batch.maybe_submit();
            }
            Device::Cpu => {
                flush(&mut batch, &mut resolved)?;
                let mut out = Storage::alloc(out_bytes)?;
                run_cpu(prim, &node, &inputs, &ins, &mut out)?;
                resolved.insert(node.ptr_id(), Arc::new(out));
                commit(&node, &mut resolved)?;
            }
        }
    }
    flush(&mut batch, &mut resolved)
}

/// In-eval consumers of each node, whether each node must be materialised regardless (a
/// root, or held outside the graph), and the graph's structural key: everything planning and
/// kernel generation depend on (per node: primitive code, dtype, device, shape, strides,
/// offset, keep flag; per input: its position in the order, or an external's identity class
/// and metadata).
fn liveness(order: &[Array], roots: &HashSet<*const Node>) -> (Vec<Vec<usize>>, Vec<bool>, Vec<u64>) {
    let pos: HashMap<*const Node, usize> = order.iter().enumerate().map(|(i, a)| (a.ptr_id(), i)).collect();
    let mut users: Vec<Vec<usize>> = vec![vec![]; order.len()];
    let mut uses: Vec<usize> = vec![0; order.len()];
    let mut ext_ids: HashMap<*const Node, u64> = HashMap::new();
    let mut key: Vec<u64> = Vec::with_capacity(order.len() * 16);
    let meta = |key: &mut Vec<u64>, a: &Array| {
        let dcode = match a.dtype() {
            Dtype::F32 => 0u64,
            Dtype::F16 => 1,
            Dtype::BF16 => 2,
            Dtype::U32 => 3,
        };
        let dev = u64::from(a.device() == Device::Gpu);
        key.push(dcode | dev << 8 | (a.ndim() as u64) << 16);
        key.push(a.offset() as u64);
        key.extend(a.shape().iter().map(|&d| d as u64));
        key.extend(a.strides().iter().map(|&s| s as u64));
    };
    for (i, a) in order.iter().enumerate() {
        let (prim, inputs) = a.pending().unwrap_or((Prim::View, vec![]));
        let [c0, c1] = crate::fuse::prim_code(prim);
        key.push(u64::from(c0) | u64::from(c1) << 8 | (inputs.len() as u64) << 16 | 1 << 63);
        meta(&mut key, a);
        for inp in &inputs {
            if let Some(&p) = pos.get(&inp.ptr_id()) {
                uses[p] += 1;
                if users[p].last() != Some(&i) {
                    users[p].push(i);
                }
                key.push(p as u64);
            } else {
                let next = ext_ids.len() as u64;
                let id = *ext_ids.entry(inp.ptr_id()).or_insert(next);
                key.push(id | 1 << 62);
                if id == next {
                    meta(&mut key, inp);
                }
            }
        }
    }
    // (each iteration's temporary input handles are dropped: they never count as holders)
    let keep: Vec<bool> = order.iter().enumerate().map(|(i, a)| roots.contains(&a.ptr_id()) || a.ref_count() > 1 + uses[i]).collect();
    key.extend(keep.iter().map(|&k| u64::from(k)));
    (users, keep, key)
}

/// A planned region, independent of the particular nodes: positions of its members in the
/// evaluation order, its pipeline, write mask, externals as (member, input) references, head
/// and layout bytes. Determined entirely by the graph's structure (see `liveness`), so it is
/// reused across evals of structurally identical graphs.
struct RegionSpec {
    members: Vec<usize>,
    pso: Arc<kernels::metal::ComputePipeline>,
    /// members the kernel writes
    write: Vec<bool>,
    /// alias-view members that share the written output of an earlier member (no copy)
    share: Vec<Option<usize>>,
    ext_refs: Vec<(usize, usize)>,
    head: Option<(usize, crate::fuse::HeadKind)>,
    layout: Vec<u8>,
}

/// A region spec bound to this eval's nodes.
struct RegionRun {
    spec: Arc<RegionSpec>,
    members: Vec<Array>,
    externals: Vec<Array>,
    head_inputs: Vec<Array>,
}
type ReadyRegion = RegionRun;

/// Plan regions and build their kernels. Returns the specs (None: runs per node) and
/// whether any fallback was transient (members evaluated concurrently), which must not be
/// cached.
fn plan_regions(ctx: &kernels::Context, order: &[Array], users: &[Vec<usize>], keep: &[bool]) -> (Vec<Option<Arc<RegionSpec>>>, bool) {
    let plan = crate::fuse::plan(order, users, keep);
    let mut transient = false;
    let mut sources = vec![];
    let mut planned = vec![];
    for r in &plan.regions {
        let members: Vec<Array> = r.members.iter().map(|&m| order[m].clone()).collect();
        if members.iter().any(|m| m.pending().is_none()) {
            transient = true; // evaluated concurrently since planning: run per node
            planned.push(None);
            continue;
        }
        // a member is needed iff kept or consumed by a node outside its region; a needed alias
        // view whose source is also materialised shares the source's buffer (as a plain view
        // would) instead of being written again
        let mut write: Vec<bool> = r.members.iter().map(|&m| keep[m] || users[m].iter().any(|&u| plan.region_of[u] != plan.region_of[m])).collect();
        let mut share: Vec<Option<usize>> = vec![None; members.len()];
        for j in 0..members.len() {
            if let Some((Prim::View, ins)) = members[j].pending()
                && let Some(src) = members[..j].iter().position(|m| m.ptr_id() == ins[0].ptr_id())
                && write[j]
                && (write[src] || share[src].is_some())
            {
                write[j] = false;
                share[j] = Some(src);
            }
        }
        match crate::fuse::codegen(&members, &write, |n, k| ctx.generated_lookup(n, k)) {
            Ok(g) if ctx.generated_failed(&g.name) => planned.push(None),
            Ok(g) => {
                let layout = match crate::fuse::layout(members[0].size(), &g.classes, &g.externals, &g.ext_class) {
                    Ok(l) => l,
                    Err(_) => {
                        planned.push(None);
                        continue;
                    }
                };
                if let Some((key, src)) = g.source {
                    sources.push((g.name.clone(), key, src));
                }
                planned.push(Some((g.name, r.members.clone(), write, share, g.ext_refs, g.head, layout)));
            }
            Err(_) => {
                // a member committed concurrently, or a hash collision: run per node, and do
                // not cache the fallback
                transient = true;
                planned.push(None);
            }
        }
    }
    if !sources.is_empty() && ctx.compile_generated(&sources).is_err() {
        // remember the failure (no recompiling every eval) and run these regions per node
        ctx.mark_generated_failed(sources.iter().map(|(n, _, _)| n.clone()));
    }
    // hold each pipeline now: a concurrent clear_kernel_cache cannot pull it from under us
    let specs = planned
        .into_iter()
        .map(|p| {
            let (name, members, write, share, ext_refs, head, layout) = p?;
            match ctx.generated_pipeline(&name) {
                Ok(pso) => Some(Arc::new(RegionSpec { members, pso, write, share, ext_refs, head, layout })),
                Err(_) => {
                    // failed compiles were marked above (permanent); otherwise a concurrent
                    // clear_kernel_cache removed it: run per node this time only
                    transient |= !ctx.generated_failed(&name);
                    None
                }
            }
        })
        .collect();
    (specs, transient)
}

/// Structural plan cache: full key -> region specs. Context-global like the kernel cache,
/// bounded (cleared when full), and dropped by `clear_kernel_cache`.
type PlanSpecs = Arc<Vec<Option<Arc<RegionSpec>>>>;
/// Hash of the full key -> (full key, specs) entries with that hash.
type PlanMap = HashMap<u64, Vec<(Vec<u64>, PlanSpecs)>>;
static PLAN_CACHE: std::sync::Mutex<Option<PlanMap>> = std::sync::Mutex::new(None);
const PLAN_CACHE_MAX: usize = 64;
/// Total key words kept (8 bytes each): graphs whose structure keeps changing (e.g. decode with
/// a growing KV length) never hit, so their keys must not accumulate.
const PLAN_CACHE_MAX_WORDS: usize = 1 << 20;
/// Bumped by every clear: a plan built before a clear is never stored after it.
static PLAN_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PLAN_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PLAN_MISSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn key_hash(key: &[u64]) -> u64 {
    key.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| (h.rotate_left(5) ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

fn plan_cache_get(key: &[u64]) -> Option<PlanSpecs> {
    let guard = PLAN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    // (no early return: an absent cache or bucket is a miss and is counted as one)
    let hit = guard.as_ref().and_then(|m| m.get(&key_hash(key))).and_then(|b| b.iter().find(|(k, _)| k.as_slice() == key)).map(|(_, v)| v.clone());
    let counter = if hit.is_some() { &PLAN_HITS } else { &PLAN_MISSES };
    counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    hit
}

fn plan_cache_put(key: Vec<u64>, specs: PlanSpecs, generation: u64) {
    if key.len() > PLAN_CACHE_MAX_WORDS / 4 {
        return; // too large to be worth keeping
    }
    let mut guard = PLAN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if PLAN_GENERATION.load(std::sync::atomic::Ordering::Acquire) != generation {
        return; // cleared since this plan was built
    }
    let map = guard.get_or_insert_with(HashMap::new);
    let (entries, words) = map.values().flatten().fold((0, 0), |(n, w), (k, _)| (n + 1, w + k.len()));
    if entries >= PLAN_CACHE_MAX || words + key.len() > PLAN_CACHE_MAX_WORDS {
        map.clear();
    }
    let bucket = map.entry(key_hash(&key)).or_default();
    if !bucket.iter().any(|(k, _)| *k == key) {
        bucket.push((key, specs));
    }
}

/// Drop every cached plan (and with it the pipelines they hold).
pub(crate) fn clear_plan_cache() {
    let mut guard = PLAN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    PLAN_GENERATION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    let dropped = guard.take();
    drop(guard);
    drop(dropped);
}

/// Plan-cache (hits, misses, entries).
pub fn plan_cache_stats() -> (usize, usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let entries = PLAN_CACHE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |m| m.values().map(Vec::len).sum());
    (PLAN_HITS.load(Relaxed), PLAN_MISSES.load(Relaxed), entries)
}

/// One fused region: every member's output from one generated dispatch (the head's kernel
/// with the region as its epilogue, or an elementwise grid).
fn run_region(ctx: &kernels::Context, batch: &mut GpuBatch, resolved: &mut Resolved, region: &ReadyRegion) -> Result<()> {
    use crate::fuse::HeadKind;
    let RegionRun { spec, members, externals, head_inputs } = region;
    let RegionSpec { pso, write, share, head, layout, .. } = &**spec;
    let ins = externals.iter().map(|e| storage_of(e, resolved)).collect::<Result<Vec<_>>>()?;
    let head_ins = head_inputs.iter().map(|e| storage_of(e, resolved)).collect::<Result<Vec<_>>>()?;
    let n = members[0].size();
    let written: Vec<&Array> = members.iter().zip(write).filter(|(_, w)| **w).map(|(m, _)| m).collect();
    let outs = written.iter().map(|m| Storage::alloc(m.size() * m.dtype().size()).map(Arc::new)).collect::<Result<Vec<_>>>()?;
    if batch.open.is_none() {
        batch.open = Some(OpenBatch::new(ctx)?);
    }
    if let Some(open) = &mut batch.open {
        let reads: Vec<&Storage> = ins.iter().chain(&head_ins).map(|s| &**s).collect();
        let writes: Vec<&Storage> = outs.iter().map(|s| &**s).collect();
        open.order(&reads, &writes)?;
        let enc = &NodeEncoder::new(open.encoder()?);
        let declared: Vec<&Storage> = reads.iter().chain(&writes).copied().collect();
        enc.set_pipeline(pso);
        let hs = head.map_or(0, |(_, h)| h.slots());
        for (k, st) in ins.iter().enumerate() {
            enc.set_buffer(hs + k, st.buffer(), 0);
        }
        for (j, st) in outs.iter().enumerate() {
            enc.set_buffer(hs + ins.len() + j, st.buffer(), 0);
        }
        enc.set_bytes(hs + ins.len() + outs.len(), layout);
        let u32_of = |v: usize, what: &str| u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")));
        match head {
            None => enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP)),
            Some((_, HeadKind::Matmul)) => {
                // identical to the plain matmul dispatch
                let p = matmul_params(&head_inputs[0], &head_inputs[1])?;
                enc.set_buffer(0, head_ins[0].buffer(), 0);
                enc.set_buffer(1, head_ins[1].buffer(), 0);
                enc.set_bytes(2, &p.to_bytes());
                let groups = MTLSize::new((p.n as usize).div_ceil(MatmulParams::TILE_N), (p.m as usize).div_ceil(MatmulParams::TILE_M), p.batch as usize);
                enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::THREADS_X, MatmulParams::THREADS_Y, 1));
            }
            Some((_, h)) => {
                // identical to the plain row-reduction dispatch: one threadgroup per output
                let a = &head_inputs[0];
                let row = a.shape().last().copied().ok_or_else(|| Error::Internal("row op on a 0-d array".into()))?;
                enc.set_buffer(0, head_ins[0].buffer(), 0);
                enc.set_value(1, u32_of(row, "row length")?);
                enc.set_value(2, u32_of(a.offset(), "offset")?);
                if *h == HeadKind::Mean {
                    enc.set_value(3, row as f32);
                }
                enc.dispatch_threadgroups(MTLSize::x(n), MTLSize::x(THREADGROUP));
            }
        }
        if enc.dispatch_count() != 1 {
            return Err(Error::Internal("a fused region must be exactly one dispatch".into()));
        }
        enc.check_bindings(&declared, &[])?;
    }
    batch.dispatches += 1;
    batch.open_dispatches += 1;
    count(1, 0);
    // each written member's buffer; shared alias views take their source's (members are in
    // evaluation order, so a source is resolved before its views)
    let mut storage: Vec<Option<Arc<Storage>>> = vec![None; members.len()];
    let mut outs = outs.into_iter();
    for (j, m) in members.iter().enumerate() {
        let st = if write[j] {
            batch.bytes += m.size() * m.dtype().size();
            outs.next()
        } else {
            share[j].and_then(|src| storage[src].clone())
        };
        if let Some(st) = &st {
            resolved.insert(m.ptr_id(), st.clone());
            batch.nodes.push(m.clone());
        }
        storage[j] = st;
    }
    let _ = written;
    batch.keep_alive.extend(ins);
    batch.keep_alive.extend(head_ins);
    Ok(())
}

fn commit(node: &Array, resolved: &mut Resolved) -> Result<()> {
    let s = resolved.remove(&node.ptr_id()).ok_or_else(|| Error::Internal("committing an unresolved node".into()))?;
    let mut state = node.0.state();
    // Another thread may have evaluated the same node concurrently; results are identical
    // by determinism, so keep the first committed storage (views may already share it).
    if matches!(*state, State::Pending { .. }) {
        // Replacing the state drops the node's inputs: their buffers can now be reused.
        *state = State::Ready(s);
    }
    Ok(())
}

/// Commit the open command buffer, wait for every one in flight (in commit order), and make
/// their nodes Ready. After a GPU error, the failed buffer's nodes and every later one's stay
/// pending (later work may have read its results); all are still waited for before their
/// inputs are released.
fn flush(batch: &mut GpuBatch, resolved: &mut Resolved) -> Result<()> {
    batch.submit();
    batch.bytes = 0;
    batch.dispatches = 0;
    for mut f in std::mem::take(&mut batch.inflight) {
        f.wait()?; // on error, the remaining entries drop here: each waits first
        for n in std::mem::take(&mut f.nodes) {
            commit(&n, resolved)?;
        }
        // GPU work done: f's inputs may return to the pool
    }
    // views recorded while no command buffer was open (their sources' buffers were waited
    // for above): no dispatch of their own
    for n in std::mem::take(&mut batch.nodes) {
        commit(&n, resolved)?;
    }
    batch.keep_alive.clear();
    Ok(())
}

/// Query rows per head up to which attention uses the three-stage decode schedule (wide
/// parallelism over keys) instead of one threadgroup per query row. Bit-identical.
const ATTN_DECODE_MAX_TQ: usize = 4;

/// Keys from which attention with more than ATTN_DECODE_MAX_TQ query rows uses the chunked
/// three-stage prefill schedule (tiled matmuls for scores and P @ V) instead of one
/// threadgroup per query row. Bit-identical; this only picks the faster schedule.
const ATTN_PREFILL_MIN_TK: usize = 1;

/// Query rows per prefill-attention chunk when nonzero (tests: forces several chunks);
/// 0 = sized by ATTN_PREFILL_SCRATCH. Only the schedule changes, never a bit.
pub(crate) static ATTN_CHUNK_ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Scratch bytes per prefill-attention chunk ([B, H, chunk, Tk] scores): sets the chunk.
const ATTN_PREFILL_SCRATCH: usize = 128 << 20;

/// Segment slots (simdgroups) per quantised matrix-vector threadgroup, at most (RX_QMV_SG_MAX
/// in quant.metal).
const QMV_SG_MAX: usize = 8;

/// Threads per quantised matrix-vector threadgroup for contraction length `k`: one simdgroup
/// per 256-element K segment, up to QMV_SG_MAX (more segments run in rounds). A schedule
/// choice only: the fold order is fixed by the definition, never by this.
pub(crate) fn qmv_threads(k: usize) -> usize {
    32 * k.div_ceil(reference::linalg::QSEG).clamp(1, QMV_SG_MAX)
}

/// Rows (batch * M) up to which quantized_matmul uses the matrix-vector kernel. The two
/// kernels are bit-identical; this only picks the faster schedule.
const QMV_MAX_ROWS: usize = 4;

/// Rows (M) up to which quantized_matmul above QMV_MAX_ROWS rows uses the small-tile
/// configuration (32x64 tiles on 16x8 threads: more threadgroups for narrow outputs). Bit-identical.
const QMM_SMALL_MAX_M: usize = 192;

/// Fused-attention parameters; `scale` is rounded to the dtype (as the unfused graph's
/// scalar array would be).
pub(crate) fn attn_params(q: &Array, k: &Array, dt: Dtype, scale_bits: u32, mask: reference::attention::Mask) -> Result<AttnParams> {
    let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("attention dim beyond 2^32-1".into()));
    let (qs, ks) = (q.shape(), k.shape());
    let (masked, offset, window) = match mask {
        reference::attention::Mask::None => (0, 0, 0),
        reference::attention::Mask::Causal { offset, window } => (1, offset, window),
    };
    Ok(AttnParams {
        b: u(qs[0])?,
        h: u(qs[1])?,
        hkv: u(ks[1])?,
        tq: u(qs[2])?,
        tk: u(ks[2])?,
        d: u(qs[3])?,
        offset,
        window,
        masked,
        scale: dt.load(dt.store(f32::from_bits(scale_bits))),
        kv_hs: u(crate::layout::kv_head_stride(k.shape(), k.strides()).ok_or_else(|| Error::Internal("attention k is not head-strided".into()))?)?,
    })
}

/// qmatmul: x view [batch.., M, K] (batch collapsible) and wq [N, words].
fn qmatmul_params(x: &Array, wq: &Array) -> Result<MatmulParams> {
    let nd = x.ndim();
    let nb = nd - 2;
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("qmatmul dim beyond 2^32-1".into()));
    Ok(MatmulParams {
        a_rs: x.strides()[nd - 2] as i64,
        a_cs: x.strides()[nd - 1] as i64,
        a_bs: collapse_batch(&x.shape()[..nb], &x.strides()[..nb]).ok_or_else(|| Error::Internal("qmatmul batch".into()))? as i64,
        a_off: x.offset() as i64,
        m: to_u32(x.shape()[nd - 2])?,
        n: to_u32(wq.shape()[0])?,
        k: to_u32(x.shape()[nd - 1])?,
        batch: to_u32(x.shape()[..nb].iter().product())?,
        ..MatmulParams::default()
    })
}

/// Matmul operand strides from the two input views (batch dims collapse to one stride).
pub(crate) fn matmul_params(a: &Array, b: &Array) -> Result<MatmulParams> {
    let (an, bn) = (a.ndim(), b.ndim());
    let nb = an - 2;
    let bad = || Error::Internal("matmul operand batch dims do not collapse".into());
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("matmul dim beyond 2^32-1".into()));
    Ok(MatmulParams {
        a_rs: a.strides()[an - 2] as i64,
        a_cs: a.strides()[an - 1] as i64,
        a_bs: collapse_batch(&a.shape()[..nb], &a.strides()[..nb]).ok_or_else(bad)? as i64,
        a_off: a.offset() as i64,
        b_rs: b.strides()[bn - 2] as i64,
        b_cs: b.strides()[bn - 1] as i64,
        b_bs: collapse_batch(&b.shape()[..nb], &b.strides()[..nb]).ok_or_else(bad)? as i64,
        b_off: b.offset() as i64,
        m: to_u32(a.shape()[an - 2])?,
        n: to_u32(b.shape()[bn - 1])?,
        k: to_u32(a.shape()[an - 1])?,
        batch: to_u32(a.shape()[..nb].iter().product())?,
    })
}

fn dims_u32(shape: &[usize]) -> [u32; MAX_DIMS] {
    let mut s = [1u32; MAX_DIMS];
    for (d, &x) in shape.iter().enumerate() {
        s[d] = x as u32; // numel <= u32::MAX is enforced at node construction
    }
    s
}

fn strides_i64(strides: &[isize]) -> [i64; MAX_DIMS] {
    let mut s = [0i64; MAX_DIMS];
    for (d, &x) in strides.iter().enumerate() {
        s[d] = x as i64;
    }
    s
}

fn binary_kernel(op: BinaryOp, dt: Dtype) -> String {
    let name = match op {
        BinaryOp::Add => "add",
        BinaryOp::Sub => "sub",
        BinaryOp::Mul => "mul",
        BinaryOp::Div => "div",
        BinaryOp::Maximum => "maximum",
        BinaryOp::Minimum => "minimum",
    };
    format!("{name}_strided_{}", dt.name())
}

/// Kernel for a one-input elementwise prim producing `node` from `input`.
fn unary_kernel(prim: Prim, input: Dtype, out: Dtype) -> Result<String> {
    match prim {
        Prim::Unary(op) => {
            let name = match op {
                UnaryOp::Exp => "exp",
                UnaryOp::Neg => "neg",
                UnaryOp::Abs => "abs",
                UnaryOp::Relu => "relu",
                UnaryOp::Log => "log",
                UnaryOp::Sqrt => "sqrt",
                UnaryOp::Rsqrt => "rsqrt",
            };
            Ok(format!("{name}_strided_{}", out.name()))
        }
        Prim::Copy => Ok(format!("copy_strided_b{}", out.size() * 8)),
        Prim::Cast => Ok(format!("cast_strided_{}_{}", input.name(), out.name())),
        p => Err(Error::Internal(format!("{p:?} is not a one-input elementwise kernel"))),
    }
}

fn encode_gpu(
    (ctx, enc): (&kernels::Context, &NodeEncoder),
    prim: Prim,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let n = node.size();
    let shape = node.shape();
    if n == 0 {
        return Ok(0);
    }
    let mut dispatches = 1;
    match prim {
        Prim::Binary(op) => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let layout = Layout2 {
                a_strides: strides_i64(&broadcast_strides(a.shape(), a.strides(), shape)?),
                b_strides: strides_i64(&broadcast_strides(b.shape(), b.strides(), shape)?),
                shape: dims_u32(shape),
                a_off: a.offset() as i64,
                b_off: b.offset() as i64,
                ndim: shape.len() as u32,
                n: n as u32,
            };
            enc.set_pipeline(&*ctx.pipeline(&binary_kernel(op, node.dtype()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_bytes(3, &layout.to_bytes());
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::Compare(op) => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let layout = Layout2 {
                a_strides: strides_i64(&broadcast_strides(a.shape(), a.strides(), shape)?),
                b_strides: strides_i64(&broadcast_strides(b.shape(), b.strides(), shape)?),
                shape: dims_u32(shape),
                a_off: a.offset() as i64,
                b_off: b.offset() as i64,
                ndim: shape.len() as u32,
                n: n as u32,
            };
            let name = format!("{op:?}").to_lowercase();
            enc.set_pipeline(&*ctx.pipeline(&format!("{name}_strided_{}", a.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_bytes(3, &layout.to_bytes());
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::TakeAlongLast => {
            let (x, ix) = (&inputs[0], &inputs[1]);
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("take_along_last size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline(&format!("take_along_last_b{}", node.dtype().size() * 8))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u(x.shape()[x.ndim() - 1])?);
            enc.set_value(4, u(x.offset())?);
            enc.set_value(5, u(ix.offset())?);
            enc.set_value(6, node.dtype().canonical_nan().unwrap_or(0));
            enc.set_value(7, u(n)?);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::ScatterAlongLast { v } => {
            let (g, ix) = (&inputs[0], &inputs[1]);
            let u = |x: usize| u32::try_from(x).map_err(|_| Error::Unsupported("scatter_along_last size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline(&format!("scatter_along_last_b{}", node.dtype().size() * 8))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u(v)?);
            enc.set_value(4, u(g.offset())?);
            enc.set_value(5, u(ix.offset())?);
            enc.set_value(6, u(n)?);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::ScatterAddRows => {
            let (base, ix, src) = (&inputs[0], &inputs[1], &inputs[2]);
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("scatter_add_rows size beyond 2^32-1".into()));
            let (v, d, ni) = (base.shape()[0], base.shape()[1], ix.size());
            // out = bit copy of base
            let layout = Layout1 { a_strides: strides_i64(base.strides()), shape: dims_u32(shape), a_off: base.offset() as i64, ndim: shape.len() as u32, n: u(n)? };
            enc.set_pipeline(&*ctx.pipeline(&format!("copy_strided_b{}", node.dtype().size() * 8))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_bytes(2, &layout.to_bytes());
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
            if ni > 0 && d > 0 {
                // scatter threads index n * d in uint
                u(ni.checked_mul(d).ok_or_else(|| Error::Unsupported("scatter_add_rows size overflows".into()))?)?;
                let npow2 = ni.next_power_of_two();
                let keys = Arc::new(Storage::alloc(npow2 * 8)?);
                let links = Arc::new(Storage::alloc(2 * ni * 4)?); // next | first
                enc.set_pipeline(&*ctx.pipeline("scatter_keys")?);
                enc.set_buffer(0, ins[1].buffer(), 0);
                enc.set_buffer(1, keys.buffer(), 0);
                enc.set_value(2, u(ix.offset())?);
                enc.set_value(3, u(ni)?);
                enc.set_value(4, u(npow2)?);
                enc.dispatch_threads(MTLSize::x(npow2), MTLSize::x(THREADGROUP));
                dispatches += 1;
                enc.set_pipeline(&*ctx.pipeline("bitonic_step")?);
                enc.set_buffer(0, keys.buffer(), 0);
                let mut k = 2usize;
                while k <= npow2 {
                    let mut j = k / 2;
                    while j > 0 {
                        enc.set_value(1, u(j)?);
                        enc.set_value(2, u(k)?);
                        enc.set_value(3, u(npow2)?);
                        enc.dispatch_threads(MTLSize::x(npow2), MTLSize::x(THREADGROUP));
                        dispatches += 1;
                        j /= 2;
                    }
                    k *= 2;
                }
                enc.set_pipeline(&*ctx.pipeline("scatter_links")?);
                enc.set_buffer(0, keys.buffer(), 0);
                enc.set_buffer(1, links.buffer(), 0);
                enc.set_buffer(2, links.buffer(), ni * 4);
                enc.set_value(3, u(ni)?);
                enc.dispatch_threads(MTLSize::x(ni), MTLSize::x(THREADGROUP));
                enc.set_pipeline(&*ctx.pipeline(&format!("scatter_add_rows_{}", node.dtype().name()))?);
                enc.set_buffer(0, ins[2].buffer(), 0);
                enc.set_buffer(1, ins[1].buffer(), 0);
                enc.set_buffer(2, links.buffer(), 0);
                enc.set_buffer(3, links.buffer(), ni * 4);
                enc.set_buffer(4, out.buffer(), 0);
                enc.set_value(5, u(v)?);
                enc.set_value(6, u(d)?);
                enc.set_value(7, u(ni)?);
                enc.set_value(8, u(src.offset())?);
                enc.set_value(9, u(ix.offset())?);
                enc.dispatch_threads(MTLSize::x(ni * d), MTLSize::x(THREADGROUP));
                dispatches += 2;
                scratch.push(keys);
                scratch.push(links);
            }
        }
        Prim::Where => {
            let st = |a: &Array| -> Result<[i64; MAX_DIMS]> { Ok(strides_i64(&broadcast_strides(a.shape(), a.strides(), shape)?)) };
            let (c, a, b) = (&inputs[0], &inputs[1], &inputs[2]);
            let layout = kernels::Layout3 {
                a_strides: st(c)?,
                b_strides: st(a)?,
                c_strides: st(b)?,
                shape: dims_u32(shape),
                a_off: c.offset() as i64,
                b_off: a.offset() as i64,
                c_off: b.offset() as i64,
                ndim: shape.len() as u32,
                n: n as u32,
            };
            enc.set_pipeline(&*ctx.pipeline(&format!("where_strided_b{}", node.dtype().size() * 8))?);
            for (k, st) in ins.iter().enumerate() {
                enc.set_buffer(k, st.buffer(), 0);
            }
            enc.set_buffer(3, out.buffer(), 0);
            enc.set_bytes(4, &layout.to_bytes());
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::Unary(_) | Prim::Copy | Prim::Cast => {
            let a = &inputs[0];
            let layout = Layout1 {
                a_strides: strides_i64(a.strides()),
                shape: dims_u32(shape),
                a_off: a.offset() as i64,
                ndim: shape.len() as u32,
                n: n as u32,
            };
            enc.set_pipeline(&*ctx.pipeline(&unary_kernel(prim, a.dtype(), node.dtype())?)?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_bytes(2, &layout.to_bytes());
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::Reduce(_) | Prim::Softmax | Prim::RmsNorm { .. } | Prim::LayerNorm { .. } => {
            // Row kernels: one threadgroup per row of the row-major input. Buffers:
            // 0 x, 1 y, 2 n, 3 x_off, then op-specific parameters.
            let a = &inputs[0];
            let row = a.shape().last().copied().ok_or_else(|| Error::Internal("row op on a 0-d array".into()))?;
            let rows = if matches!(prim, Prim::Reduce(_)) { n } else { n / row.max(1) };
            let u32_of = |v: usize, what: &str| u32::try_from(v).map_err(|_| Error::Unsupported(format!("{what} beyond 2^32-1")));
            let nf = row as f32; // RNE; the reference uses the same conversion
            let kernel = match prim {
                Prim::Reduce(ReduceOp::Sum) => "sum_rows",
                Prim::Reduce(ReduceOp::Mean) => "mean_rows",
                Prim::Reduce(ReduceOp::Max) => "max_rows",
                Prim::Reduce(ReduceOp::Argmax) => "argmax_rows",
                Prim::Softmax => "softmax_rows",
                Prim::RmsNorm { .. } => "rms_norm_rows",
                _ => "layer_norm_rows",
            };
            enc.set_pipeline(&*ctx.pipeline(&format!("{kernel}_{}", a.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_value(2, u32_of(row, "row length")?);
            enc.set_value(3, u32_of(a.offset(), "offset")?);
            match prim {
                Prim::Reduce(ReduceOp::Mean) => enc.set_value(4, nf),
                Prim::RmsNorm { eps_bits } | Prim::LayerNorm { eps_bits } => {
                    enc.set_buffer(4, ins[1].buffer(), 0);
                    enc.set_value(5, u32_of(inputs[1].offset(), "offset")?);
                    enc.set_value(6, nf);
                    enc.set_value(7, f32::from_bits(eps_bits));
                    if matches!(prim, Prim::LayerNorm { .. }) {
                        enc.set_buffer(8, ins[2].buffer(), 0);
                        enc.set_value(9, u32_of(inputs[2].offset(), "offset")?);
                    }
                }
                _ => {}
            }
            enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
        }
        Prim::Concat { axis } => {
            let out_strides = row_major_strides(shape);
            let bits = node.dtype().size() * 8;
            enc.set_pipeline(&*ctx.pipeline(&format!("copy_into_b{bits}"))?);
            let mut start = 0usize;
            dispatches = 0;
            for (a, s) in inputs.iter().zip(ins) {
                let len = a.size();
                if len > 0 {
                    let layout = Layout2 {
                        a_strides: strides_i64(a.strides()),
                        b_strides: strides_i64(&out_strides),
                        shape: dims_u32(a.shape()),
                        a_off: a.offset() as i64,
                        b_off: (start as isize * out_strides[axis]) as i64,
                        ndim: a.ndim() as u32,
                        n: len as u32,
                    };
                    enc.set_buffer(0, s.buffer(), 0);
                    enc.set_buffer(1, out.buffer(), 0);
                    enc.set_bytes(2, &layout.to_bytes());
                    enc.dispatch_threads(MTLSize::x(len), MTLSize::x(THREADGROUP));
                    dispatches += 1;
                }
                start += a.shape()[axis];
            }
        }
        Prim::WriteSlice { axis, at } => {
            // [copy dest unless its buffer was donated (out is dest's storage)], then src
            let out_strides = row_major_strides(shape);
            let bits = node.dtype().size() * 8;
            enc.set_pipeline(&*ctx.pipeline(&format!("copy_into_b{bits}"))?);
            let donated = std::ptr::eq(out, &*ins[0]);
            dispatches = 0;
            let parts: &[(usize, isize)] = if donated { &[(1, at as isize)] } else { &[(0, 0), (1, at as isize)] };
            for &(k, start) in parts {
                let a = &inputs[k];
                let len = a.size();
                if len == 0 {
                    continue;
                }
                let layout = Layout2 {
                    a_strides: strides_i64(a.strides()),
                    b_strides: strides_i64(&out_strides),
                    shape: dims_u32(a.shape()),
                    a_off: a.offset() as i64,
                    b_off: (start * out_strides[axis]) as i64,
                    ndim: a.ndim() as u32,
                    n: u32::try_from(len).map_err(|_| Error::Unsupported("write_slice size".into()))?,
                };
                enc.set_buffer(0, ins[k].buffer(), 0);
                enc.set_buffer(1, out.buffer(), 0);
                enc.set_bytes(2, &layout.to_bytes());
                enc.dispatch_threads(MTLSize::x(len), MTLSize::x(THREADGROUP));
                dispatches += 1;
            }
        }
        Prim::SwiGlu => {
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("swiglu size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline(&format!("swiglu_{}", node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u(inputs[0].offset())?);
            enc.set_value(4, u(inputs[1].offset())?);
            enc.set_value(5, u(n)?);
            enc.set_value(6, -1.0f32);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::TakeRows => {
            let (t, ix) = (&inputs[0], &inputs[1]);
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("take_rows size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline(&format!("take_rows_b{}", node.dtype().size() * 8))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u(t.shape()[0])?);
            enc.set_value(4, u(t.shape()[1])?);
            enc.set_value(5, u(t.offset())?);
            enc.set_value(6, u(ix.offset())?);
            enc.set_value(7, node.dtype().canonical_nan().unwrap_or(0));
            enc.set_value(8, u(n)?);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::Rope { traditional } => {
            let (x, c, sn) = (&inputs[0], &inputs[1], &inputs[2]);
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("rope size beyond 2^32-1".into()));
            let nd = x.ndim();
            enc.set_pipeline(&*ctx.pipeline(&format!("rope_{}", node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_buffer(2, ins[1].buffer(), 0);
            enc.set_buffer(3, ins[2].buffer(), 0);
            enc.set_value(4, u(x.shape()[nd - 2])?);
            enc.set_value(5, u(x.shape()[nd - 1])?);
            enc.set_value(6, u(2 * c.shape()[1])?);
            enc.set_value(7, traditional as u32);
            enc.set_value(8, u(n)?);
            enc.set_value(9, u(x.offset())?);
            enc.set_value(10, u(c.offset())?);
            enc.set_value(11, u(sn.offset())?);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::Attention { scale_bits, mask } if inputs[0].shape()[2] <= ATTN_DECODE_MAX_TQ => {
            // decode schedule: scores -> softmax -> P @ V through a [rows, Tk] scratch buffer
            // (bit-identical to the fused kernel; see attention.metal)
            let p = attn_params(&inputs[0], &inputs[1], node.dtype(), scale_bits, mask)?;
            let dt = node.dtype().name();
            let rows = [p.b, p.h, p.tq].iter().try_fold(1u32, |a, &x| a.checked_mul(x)).ok_or_else(|| Error::Unsupported("attention rows beyond 2^32-1".into()))? as usize;
            let tk = p.tk as usize;
            let s_bytes = rows.checked_mul(tk).and_then(|x| x.checked_mul(node.dtype().size())).ok_or_else(|| Error::Unsupported("attention scratch size".into()))?;
            let sc = Arc::new(Storage::alloc(s_bytes)?);
            let (qb, kb, vb) = (inputs[0].offset() * node.dtype().size(), inputs[1].offset() * node.dtype().size(), inputs[2].offset() * node.dtype().size());
            let pbytes = p.to_bytes();
            if tk > 0 {
                enc.set_pipeline(&*ctx.pipeline(&format!("attn_scores_{dt}"))?);
                enc.set_buffer(0, ins[0].buffer(), qb);
                enc.set_buffer(1, ins[1].buffer(), kb);
                enc.set_buffer(2, sc.buffer(), 0);
                enc.set_bytes(3, &pbytes);
                enc.dispatch_threads(MTLSize::new(tk, rows, 1), MTLSize::x(THREADGROUP));
                enc.set_pipeline(&*ctx.pipeline(&format!("attn_softmax_{dt}"))?);
                enc.set_buffer(0, sc.buffer(), 0);
                enc.set_bytes(1, &pbytes);
                enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
                dispatches += 2;
            }
            let pv = ctx.pipeline(&format!("attn_pv_{dt}"))?;
            enc.set_pipeline(&pv);
            enc.set_buffer(0, sc.buffer(), 0);
            enc.set_buffer(1, ins[2].buffer(), vb);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_bytes(3, &pbytes);
            // (pipelines are verified to allow >= 256 threads and d <= 256; clamp anyway)
            let width = (p.d as usize).min(pv.max_total_threads_per_threadgroup());
            enc.dispatch_threads(MTLSize::new(p.d as usize, rows, 1), MTLSize::new(width, 1, 1));
            scratch.push(sc);
        }
        Prim::Attention { scale_bits, mask } if inputs[1].shape()[2] >= ATTN_PREFILL_MIN_TK => {
            // prefill schedule: per chunk of query rows, scores (tiled matmul) -> softmax ->
            // P @ V (tiled matmul) through a [B, H, chunk, Tk] scratch buffer (bit-identical
            // to the fused kernel; see attention.metal)
            let p = attn_params(&inputs[0], &inputs[1], node.dtype(), scale_bits, mask)?;
            let dt = node.dtype().name();
            let (heads, tq, tk, g) = (p.b as usize * p.h as usize, p.tq as usize, p.tk as usize, (p.h / p.hkv) as usize);
            let row_bytes = heads.checked_mul(tk).and_then(|x| x.checked_mul(node.dtype().size())).ok_or_else(|| Error::Unsupported("attention scratch size".into()))?;
            let forced = ATTN_CHUNK_ROWS.load(std::sync::atomic::Ordering::Relaxed);
            let tc = if forced > 0 { forced } else { ATTN_PREFILL_SCRATCH / row_bytes.max(1) }.clamp(1, tq);
            let sc = Arc::new(Storage::alloc(row_bytes * tc)?);
            // causal-skip predicate: per-group maxima, then the flag (see attention.metal)
            let part_bytes = AttnParams::BOUND_GROUPS * 3 * 4;
            let bound = Arc::new(Storage::alloc(part_bytes + 4)?);
            let (qb, kb, vb) = (inputs[0].offset() * node.dtype().size(), inputs[1].offset() * node.dtype().size(), inputs[2].offset() * node.dtype().size());
            let pbytes = p.to_bytes();
            // Q, K, V bindings at 4-element-aligned offsets: the tiled stages may read vectors
            let aligned = (0..3).fold(0u32, |a, k| a | (u32::from(inputs[k].offset().is_multiple_of(4)) << k));
            let (scores, softmax, pv) = (ctx.pipeline(&format!("attn_scores_mm_{dt}"))?, ctx.pipeline(&format!("attn_softmax_mm_{dt}"))?, ctx.pipeline(&format!("attn_pv_mm_{dt}"))?);
            let kv_groups = p.b as usize * p.hkv as usize;
            dispatches = 0;
            if p.masked != 0 {
                enc.set_pipeline(&*ctx.pipeline(&format!("attn_bound_part_{dt}"))?);
                enc.set_buffer(0, ins[0].buffer(), qb);
                enc.set_buffer(1, ins[1].buffer(), kb);
                enc.set_buffer(2, ins[2].buffer(), vb);
                enc.set_buffer(3, bound.buffer(), 0);
                enc.set_bytes(4, &pbytes);
                enc.dispatch_threadgroups(MTLSize::x(AttnParams::BOUND_GROUPS), MTLSize::x(THREADGROUP));
                enc.set_pipeline(&*ctx.pipeline("attn_bound_final")?);
                enc.set_buffer(0, bound.buffer(), 0);
                enc.set_buffer(1, bound.buffer(), part_bytes);
                enc.set_bytes(2, &pbytes);
                // scores stay finite below this (f16 overflows at 65504; see attention.metal)
                enc.set_value(3, if node.dtype() == Dtype::F16 { 16384.0f32 } else { 1e37f32 });
                enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
                dispatches += 2;
            }
            for i0 in (0..tq).step_by(tc) {
                let c = tc.min(tq - i0);
                let (i0u, cu) = (i0 as u32, c as u32); // < tq, which fits u32 (attn_params)
                enc.set_pipeline(&scores);
                enc.set_buffer(0, ins[0].buffer(), qb);
                enc.set_buffer(1, ins[1].buffer(), kb);
                enc.set_buffer(2, sc.buffer(), 0);
                enc.set_bytes(3, &pbytes);
                enc.set_value(4, i0u);
                enc.set_value(5, cu);
                enc.set_buffer(6, bound.buffer(), part_bytes); // read only when masked
                enc.set_value(7, aligned);
                enc.dispatch_threadgroups(MTLSize::new(tk.div_ceil(MatmulParams::TILE_N), (g * c).div_ceil(MatmulParams::TILE_M), kv_groups), MTLSize::new(MatmulParams::THREADS_X, MatmulParams::THREADS_Y, 1));
                enc.set_pipeline(&softmax);
                enc.set_buffer(0, sc.buffer(), 0);
                enc.set_bytes(1, &pbytes);
                enc.set_value(2, i0u);
                enc.set_value(3, cu);
                enc.set_buffer(4, bound.buffer(), part_bytes);
                enc.dispatch_threadgroups(MTLSize::x(heads * c), MTLSize::x(THREADGROUP));
                enc.set_pipeline(&pv);
                enc.set_buffer(0, sc.buffer(), 0);
                enc.set_buffer(1, ins[2].buffer(), vb);
                enc.set_buffer(2, out.buffer(), 0);
                enc.set_bytes(3, &pbytes);
                enc.set_value(4, i0u);
                enc.set_value(5, cu);
                enc.set_buffer(6, bound.buffer(), part_bytes);
                enc.set_value(7, aligned);
                enc.dispatch_threadgroups(MTLSize::new((p.d as usize).div_ceil(MatmulParams::TILE_N), (g * c).div_ceil(MatmulParams::TILE_M), kv_groups), MTLSize::new(MatmulParams::THREADS_X, MatmulParams::THREADS_Y, 1));
                dispatches += 3;
            }
            scratch.push(sc);
            scratch.push(bound);
        }
        Prim::Attention { scale_bits, mask } => {
            let p = attn_params(&inputs[0], &inputs[1], node.dtype(), scale_bits, mask)?;
            enc.set_pipeline(&*ctx.pipeline(&format!("attention_{}", node.dtype().name()))?);
            for k in 0..3 {
                enc.set_buffer(k, ins[k].buffer(), inputs[k].offset() * node.dtype().size());
            }
            enc.set_buffer(3, out.buffer(), 0);
            enc.set_bytes(4, &p.to_bytes());
            // B*H*Tq is bounded by the validated output shape; checked anyway (the kernel indexes in uint)
            let rows = [p.b, p.h, p.tq].iter().try_fold(1u32, |a, &x| a.checked_mul(x)).ok_or_else(|| Error::Unsupported("attention rows beyond 2^32-1".into()))?;
            enc.dispatch_threadgroups(MTLSize::x(rows as usize), MTLSize::x(THREADGROUP));
        }
        Prim::Dequantize { group, bits } => {
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("dequantize size beyond 2^32-1".into()));
            u(n)?; // the kernel's bounds guard computes rows * K in uint
            let (rows, k) = (u(shape[0])?, u(shape[1])?);
            enc.set_pipeline(&*ctx.pipeline(&format!("dequantize_{}", node.dtype().name()))?);
            for j in 0..3 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(3, out.buffer(), 0);
            enc.set_value(4, rows);
            enc.set_value(5, k);
            enc.set_value(6, group);
            enc.set_value(7, bits);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::QMatmul { group, bits } => {
            let p = qmatmul_params(&inputs[0], &inputs[1])?;
            let rows = p.m as usize * p.batch as usize;
            // few rows: the matrix-vector kernel (K segments in parallel, a fixed 1 KiB of
            // threadgroup partials, so K is unbounded); else the tiled kernel. Same definition.
            let matvec = rows <= QMV_MAX_ROWS;
            let small = !matvec && p.m as usize <= QMM_SMALL_MAX_M;
            let kernel = match () {
                _ if matvec => format!("qmatvec{bits}_{group}"),
                _ if small => format!("qmatmul_small{bits}_{group}"),
                _ => format!("qmatmul{bits}_{group}"),
            };
            enc.set_pipeline(&*ctx.pipeline(&format!("{kernel}_{}", node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 1..4 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(4, out.buffer(), 0);
            enc.set_bytes(5, &p.to_bytes());
            enc.set_value(6, group);
            enc.set_value(7, bits);
            if matvec {
                // 32 output columns x one simdgroup per K segment; group and bits are
                // template parameters (buffers 6/7 unused)
                enc.dispatch_threadgroups(MTLSize::new((p.n as usize).div_ceil(32), rows, 1), MTLSize::x(qmv_threads(p.k as usize)));
            } else if small {
                let groups = MTLSize::new((p.n as usize).div_ceil(MatmulParams::SMALL_TILE_N), (p.m as usize).div_ceil(MatmulParams::SMALL_TILE_M), p.batch as usize);
                enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::SMALL_THREADS_X, MatmulParams::SMALL_THREADS_Y, 1));
            } else {
                let groups = MTLSize::new((p.n as usize).div_ceil(MatmulParams::TILE_N), (p.m as usize).div_ceil(MatmulParams::TILE_M), p.batch as usize);
                enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::THREADS_X, MatmulParams::THREADS_Y, 1));
            }
        }
        Prim::GgufDequantize(fmt) => {
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("gguf dequantize size beyond 2^32-1".into()));
            u(n)?; // the kernel's bounds guard computes rows * K in uint
            let (rows, k) = (u(shape[0])?, u(shape[1])?);
            enc.set_pipeline(&*ctx.pipeline(&format!("gguf_dequantize_{}_{}", fmt.name(), node.dtype().name()))?);
            for j in 0..2 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, rows);
            enc.set_value(4, k);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::GgufMatmul(fmt) => {
            let p = qmatmul_params(&inputs[0], &inputs[1])?;
            let rows = p.m as usize * p.batch as usize;
            // same chains either way; the matrix-vector schedule only for few rows (decode)
            // (the qmatvec schedule), else the tiled core in the small or big configuration,
            // as quantized_matmul
            let matvec = rows <= QMV_MAX_ROWS;
            let small = !matvec && p.m as usize <= QMM_SMALL_MAX_M;
            let kind = match () {
                _ if matvec => "qmatvec",
                _ if small => "qmatmul_small",
                _ => "qmatmul",
            };
            enc.set_pipeline(&*ctx.pipeline(&format!("gguf_{kind}_{}_{}", fmt.name(), node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            for j in 1..3 {
                enc.set_buffer(j, ins[j].buffer(), inputs[j].offset() * inputs[j].dtype().size());
            }
            enc.set_buffer(3, out.buffer(), 0);
            enc.set_bytes(4, &p.to_bytes());
            if matvec {
                enc.dispatch_threadgroups(MTLSize::new((p.n as usize).div_ceil(32), rows, 1), MTLSize::x(qmv_threads(p.k as usize)));
            } else if small {
                let groups = MTLSize::new((p.n as usize).div_ceil(MatmulParams::SMALL_TILE_N), (p.m as usize).div_ceil(MatmulParams::SMALL_TILE_M), p.batch as usize);
                enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::SMALL_THREADS_X, MatmulParams::SMALL_THREADS_Y, 1));
            } else {
                let groups = MTLSize::new((p.n as usize).div_ceil(MatmulParams::TILE_N), (p.m as usize).div_ceil(MatmulParams::TILE_M), p.batch as usize);
                enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::THREADS_X, MatmulParams::THREADS_Y, 1));
            }
        }
        Prim::Matmul => {
            let p = matmul_params(&inputs[0], &inputs[1])?;
            enc.set_pipeline(&*ctx.pipeline(&format!("matmul_{}", node.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_bytes(3, &p.to_bytes());
            let groups = MTLSize::new((p.n as usize).div_ceil(MatmulParams::TILE_N), (p.m as usize).div_ceil(MatmulParams::TILE_M), p.batch as usize);
            enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::THREADS_X, MatmulParams::THREADS_Y, 1));
        }
        Prim::Random { key, uniform } => {
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("random size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline(if uniform { "random_uniform" } else { "random_bits" })?);
            enc.set_buffer(0, out.buffer(), 0);
            enc.set_value(1, key[0]);
            enc.set_value(2, key[1]);
            enc.set_value(3, u(n)?);
            enc.dispatch_threads(MTLSize::x(n.div_ceil(4)), MTLSize::x(THREADGROUP));
        }
        Prim::Argsort => {
            dispatches = encode_argsort(ctx, enc, &inputs[0], &ins[0], out, scratch)?;
        }
        Prim::InvertPermutation => {
            let a = &inputs[0];
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("permutation size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline("invert_permutation")?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_value(2, u(a.shape()[a.ndim() - 1])?);
            enc.set_value(3, u(a.offset())?);
            enc.set_value(4, u(n)?);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::GatherLast => {
            let (x, ix) = (&inputs[0], &inputs[1]);
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("gather_last size beyond 2^32-1".into()));
            enc.set_pipeline(&*ctx.pipeline(&format!("gather_last_b{}", node.dtype().size() * 8))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, ins[1].buffer(), 0);
            enc.set_buffer(2, out.buffer(), 0);
            enc.set_value(3, u(x.shape()[x.ndim() - 1])?);
            enc.set_value(4, u(ix.shape()[ix.ndim() - 1])?);
            enc.set_value(5, u(x.offset())?);
            enc.set_value(6, u(ix.offset())?);
            enc.set_value(7, node.dtype().canonical_nan().unwrap_or(0));
            enc.set_value(8, u(n)?);
            enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
        }
        Prim::Cumsum => {
            let a = &inputs[0];
            let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("cumsum size beyond 2^32-1".into()));
            let row = a.shape()[a.ndim() - 1];
            let rows = n / row; // n > 0, so row > 0
            enc.set_pipeline(&*ctx.pipeline(&format!("cumsum_rows_{}", a.dtype().name()))?);
            enc.set_buffer(0, ins[0].buffer(), 0);
            enc.set_buffer(1, out.buffer(), 0);
            enc.set_value(2, u(row)?);
            enc.set_value(3, u(a.offset())?);
            enc.set_value(4, u(rows)?);
            enc.dispatch_threads(MTLSize::x(rows), MTLSize::x(THREADGROUP));
        }
        Prim::TopK { .. } | Prim::GatherMatmul | Prim::GatherQMatmul { .. } => {
            dispatches = crate::moe::encode_gpu((ctx, enc), prim, node, inputs, ins, out, scratch)?;
        }
        Prim::GatedDeltaRule => {
            dispatches = crate::linear::encode_gpu((ctx, enc), inputs, ins, out)?;
        }
        Prim::FlashAttention { scale_bits, mask } => {
            let p = attn_params(&inputs[0], &inputs[1], node.dtype(), scale_bits, mask)?;
            dispatches = crate::flash::encode_gpu((ctx, enc), &p, node, inputs, ins, out, scratch)?;
        }
        Prim::KvQuantize(_) | Prim::KvDequantize(_) | Prim::KvAttention { .. } | Prim::KvSoftmaxDots { .. } | Prim::KvPvFix { .. } => {
            dispatches = crate::kvcache::encode_gpu((ctx, enc), prim, node, inputs, ins, out, scratch)?;
        }
        Prim::View => return Err(Error::Internal("views are not dispatched".into())),
    }
    Ok(dispatches)
}

/// CPU stream of the quantised matmul family, `x [batch.., M, K] @ W.T` for W [nrows, K] given
/// as its f32 dequantised values (not rounded to `odt`): one `seg_dot` per output (pinned K
/// segments folded in order), stored once.
fn matmul_wt_cpu(x: &Array, w_rows: &Array, xs: &Storage, w: &[f32], nrows: usize, k: usize, odt: Dtype) -> Result<Vec<u32>> {
    let p = qmatmul_params(x, w_rows)?;
    let xb = bits_of(xs, x)?;
    let needed = extent(x.shape(), x.strides(), x.offset());
    if needed > xb.len() {
        return Err(Error::Internal(format!("input view needs {needed} elements, storage has {}", xb.len())));
    }
    let mut y = Vec::with_capacity(p.batch as usize * p.m as usize * nrows);
    for bz in 0..p.batch as usize {
        for i in 0..p.m as usize {
            for j in 0..nrows {
                let xa = |kk: usize| x.dtype().load(xb[(p.a_off + bz as i64 * p.a_bs + i as i64 * p.a_rs + kk as i64 * p.a_cs) as usize]);
                y.push(odt.store(reference::linalg::seg_dot(k, xa, |kk| w[j * k + kk])));
            }
        }
    }
    Ok(y)
}

/// Keys per threadgroup pass of the bitonic sort (`RX_SORT_BLOCK` in sort.metal).
const SORT_BLOCK: usize = 2048;
/// Threads per threadgroup pass (`RX_SORT_TPG`).
const SORT_TPG: usize = 256;

/// Argsort of the last axis of row-major `a` into `out` (docs/FP_CONTRACT.md "Sampling"):
/// unique 64-bit keys per row, a bitonic network (global steps for distances >= SORT_BLOCK,
/// threadgroup passes below), then the low words. Returns the number of dispatches.
fn encode_argsort(ctx: &kernels::Context, enc: &NodeEncoder, a: &Array, x: &Arc<Storage>, out: &Storage, scratch: &mut Vec<Arc<Storage>>) -> Result<usize> {
    let u = |v: usize| u32::try_from(v).map_err(|_| Error::Unsupported("argsort size beyond 2^32-1".into()));
    let n = a.size();
    let row = a.shape()[a.ndim() - 1];
    let rows = n / row; // n > 0, so row > 0
    let npow2 = row.next_power_of_two();
    let total = rows.checked_mul(npow2).ok_or_else(|| Error::Unsupported("argsort size overflows".into()))?;
    let keys = Arc::new(Storage::alloc(total * 8)?);
    let mut dispatches = 0;
    enc.set_pipeline(&*ctx.pipeline(&format!("sort_keys_{}", a.dtype().name()))?);
    enc.set_buffer(0, x.buffer(), 0);
    enc.set_buffer(1, keys.buffer(), 0);
    enc.set_value(2, u(row)?);
    enc.set_value(3, u(a.offset())?);
    enc.set_value(4, u(npow2)?);
    enc.set_value(5, u(total)?);
    enc.dispatch_threads(MTLSize::x(total), MTLSize::x(THREADGROUP));
    dispatches += 1;
    if npow2 >= 2 {
        let bs = npow2.min(SORT_BLOCK);
        let local = |k_start: usize, k_end: usize| -> Result<()> {
            enc.set_pipeline(&*ctx.pipeline("sort_bitonic_local")?);
            enc.set_buffer(0, keys.buffer(), 0);
            enc.set_value(1, u(k_start)?);
            enc.set_value(2, u(k_end)?);
            enc.set_value(3, u(npow2)?);
            enc.dispatch_threadgroups(MTLSize::x(total / bs), MTLSize::x(SORT_TPG));
            Ok(())
        };
        local(2, bs)?;
        dispatches += 1;
        let mut k = bs * 2;
        while k <= npow2 {
            enc.set_pipeline(&*ctx.pipeline("sort_bitonic_step")?);
            enc.set_buffer(0, keys.buffer(), 0);
            let mut j = k / 2;
            while j >= bs {
                enc.set_value(1, u(j)?);
                enc.set_value(2, u(k)?);
                enc.set_value(3, u(npow2)?);
                enc.set_value(4, u(total)?);
                enc.dispatch_threads(MTLSize::x(total), MTLSize::x(THREADGROUP));
                dispatches += 1;
                j /= 2;
            }
            local(k, k)?;
            dispatches += 1;
            k *= 2;
        }
    }
    enc.set_pipeline(&*ctx.pipeline("sort_emit")?);
    enc.set_buffer(0, keys.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_value(2, u(row)?);
    enc.set_value(3, u(npow2)?);
    enc.set_value(4, u(n)?);
    enc.dispatch_threads(MTLSize::x(n), MTLSize::x(THREADGROUP));
    dispatches += 1;
    scratch.push(keys);
    Ok(dispatches)
}

/// The window of `st` that view `a` addresses, as stored bits.
fn bits_of(st: &Storage, a: &Array) -> Result<Win<u32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    Ok(Win::new(st.read_bits_range(a.dtype(), lo, hi)?, lo))
}

/// As [`bits_of`], for an f32 view, as values.
fn f32_of(st: &Storage, a: &Array) -> Result<Win<f32>> {
    let (lo, hi) = span(a.shape(), a.strides(), a.offset());
    Ok(Win::new(st.read_f32_range(lo, hi)?, lo))
}

/// CPU stream: the reference implementation, applied with the same index decomposition
/// and the same load (exact) / compute (f32, `reference::ops`) / store (RNE) steps.
fn run_cpu(prim: Prim, node: &Array, inputs: &[Array], ins: &[Arc<Storage>], out: &mut Storage) -> Result<()> {
    let n = node.size();
    let shape = node.shape();
    let odt = node.dtype();
    let check = |sh: &[usize], st: &[isize], off: usize, len: usize| -> Result<()> {
        let needed = extent(sh, st, off);
        if needed > len {
            return Err(Error::Internal(format!("input view needs {needed} elements, storage has {len}")));
        }
        Ok(())
    };
    let y: Vec<u32> = match prim {
        Prim::Binary(op) => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let (xa, xb) = (bits_of(&ins[0], a)?, bits_of(&ins[1], b)?);
            let sa = broadcast_strides(a.shape(), a.strides(), shape)?;
            let sb = broadcast_strides(b.shape(), b.strides(), shape)?;
            check(shape, &sa, a.offset(), xa.len())?;
            check(shape, &sb, b.offset(), xb.len())?;
            (0..n)
                .map(|i| {
                    let x = a.dtype().load(xa[strided_offset(i, shape, &sa, a.offset())]);
                    let z = b.dtype().load(xb[strided_offset(i, shape, &sb, b.offset())]);
                    odt.store(reference::elementwise::binary_f32(op, x, z))
                })
                .collect()
        }
        Prim::Compare(op) => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let (xa, xb) = (bits_of(&ins[0], a)?, bits_of(&ins[1], b)?);
            let sa = broadcast_strides(a.shape(), a.strides(), shape)?;
            let sb = broadcast_strides(b.shape(), b.strides(), shape)?;
            check(shape, &sa, a.offset(), xa.len())?;
            check(shape, &sb, b.offset(), xb.len())?;
            (0..n)
                .map(|i| {
                    let x = a.dtype().load(xa[strided_offset(i, shape, &sa, a.offset())]);
                    let z = b.dtype().load(xb[strided_offset(i, shape, &sb, b.offset())]);
                    u32::from(reference::elementwise::compare(op, x, z))
                })
                .collect()
        }
        Prim::TakeAlongLast => {
            let (x, ix) = (&inputs[0], &inputs[1]);
            let (xb, ib) = (bits_of(&ins[0], x)?, bits_of(&ins[1], ix)?);
            check(x.shape(), x.strides(), x.offset(), xb.len())?;
            check(ix.shape(), ix.strides(), ix.offset(), ib.len())?;
            let v = x.shape()[x.ndim() - 1];
            reference::index::take_along_last(&xb[x.offset()..x.offset() + n * v], n, v, &ib[ix.offset()..ix.offset() + n], odt)
        }
        Prim::ScatterAlongLast { v } => {
            let (g, ix) = (&inputs[0], &inputs[1]);
            let (gb, ib) = (bits_of(&ins[0], g)?, bits_of(&ins[1], ix)?);
            let rows = g.size();
            check(g.shape(), g.strides(), g.offset(), gb.len())?;
            check(ix.shape(), ix.strides(), ix.offset(), ib.len())?;
            reference::index::scatter_along_last(&gb[g.offset()..g.offset() + rows], rows, v, &ib[ix.offset()..ix.offset() + rows])
        }
        Prim::ScatterAddRows => {
            let (base, ix, src) = (&inputs[0], &inputs[1], &inputs[2]);
            let (bb, ib, sb) = (bits_of(&ins[0], base)?, bits_of(&ins[1], ix)?, bits_of(&ins[2], src)?);
            check(base.shape(), base.strides(), base.offset(), bb.len())?;
            check(ix.shape(), ix.strides(), ix.offset(), ib.len())?;
            check(src.shape(), src.strides(), src.offset(), sb.len())?;
            let (v, d, ni) = (base.shape()[0], base.shape()[1], ix.size());
            reference::index::scatter_add_rows(
                &bb[base.offset()..base.offset() + v * d],
                v,
                d,
                &ib[ix.offset()..ix.offset() + ni],
                &sb[src.offset()..src.offset() + ni * d],
                odt,
            )
        }
        Prim::Where => {
            let mut wins = vec![];
            let mut strides = vec![];
            for (k, a) in inputs.iter().enumerate() {
                let w = bits_of(&ins[k], a)?;
                let st = broadcast_strides(a.shape(), a.strides(), shape)?;
                check(shape, &st, a.offset(), w.len())?;
                wins.push(w);
                strides.push(st);
            }
            let at = |k: usize, i: usize| wins[k][strided_offset(i, shape, &strides[k], inputs[k].offset())];
            (0..n).map(|i| if at(0, i) != 0 { at(1, i) } else { at(2, i) }).collect()
        }
        Prim::Unary(_) | Prim::Copy | Prim::Cast => {
            let a = &inputs[0];
            let xa = bits_of(&ins[0], a)?;
            check(a.shape(), a.strides(), a.offset(), xa.len())?;
            let src = |i: usize| xa[strided_offset(i, shape, a.strides(), a.offset())];
            match prim {
                Prim::Unary(op) => (0..n).map(|i| odt.store(reference::elementwise::unary(op, a.dtype().load(src(i))))).collect(),
                Prim::Copy => (0..n).map(src).collect(), // bit copy
                _ => (0..n).map(|i| odt.store(a.dtype().load(src(i)))).collect(), // Cast
            }
        }
        Prim::Reduce(_) | Prim::Softmax | Prim::RmsNorm { .. } | Prim::LayerNorm { .. } => {
            use reference::{norm, reduce};
            let a = &inputs[0];
            let row = a.shape().last().copied().ok_or_else(|| Error::Internal("row op on a 0-d array".into()))?;
            let rows = if matches!(prim, Prim::Reduce(_)) { n } else { n / row.max(1) };
            let xa = bits_of(&ins[0], a)?;
            check(a.shape(), a.strides(), a.offset(), xa.len())?;
            let vals: Vec<f32> = xa[a.offset()..a.offset() + rows * row].iter().map(|&b| a.dtype().load(b)).collect();
            // per-row parameter vectors (weight, bias), loaded exactly
            let param = |k: usize| -> Result<Vec<f32>> {
                let p = &inputs[k];
                let bits = bits_of(&ins[k], p)?;
                check(p.shape(), p.strides(), p.offset(), bits.len())?;
                Ok(bits[p.offset()..p.offset() + row].iter().map(|&b| p.dtype().load(b)).collect())
            };
            let rows_of = |r: usize| &vals[r * row..(r + 1) * row];
            match prim {
                Prim::Reduce(ReduceOp::Argmax) => (0..rows).map(|r| reduce::argmax_row_f32(rows_of(r))).collect(),
                Prim::Reduce(op) => (0..rows)
                    .map(|r| {
                        let x = rows_of(r);
                        odt.store(match op {
                            ReduceOp::Sum => reduce::sum_row_f32(x),
                            ReduceOp::Mean => reduce::mean_row_f32(x),
                            _ => reduce::max_row_f32(x),
                        })
                    })
                    .collect(),
                Prim::Softmax => (0..rows).flat_map(|r| norm::softmax_row(rows_of(r))).map(|v| odt.store(v)).collect(),
                Prim::RmsNorm { eps_bits } => {
                    let w = param(1)?;
                    let eps = f32::from_bits(eps_bits);
                    (0..rows).flat_map(|r| norm::rms_norm_row(rows_of(r), &w, eps)).map(|v| odt.store(v)).collect()
                }
                Prim::LayerNorm { eps_bits } => {
                    let (w, b) = (param(1)?, param(2)?);
                    let eps = f32::from_bits(eps_bits);
                    (0..rows).flat_map(|r| norm::layer_norm_row(rows_of(r), &w, &b, eps)).map(|v| odt.store(v)).collect()
                }
                _ => return Err(Error::Internal("unreachable row op".into())),
            }
        }
        Prim::Concat { axis } => {
            let out_strides = row_major_strides(shape);
            let mut y = vec![0u32; n];
            let mut start = 0usize;
            for (a, st) in inputs.iter().zip(ins) {
                let xa = bits_of(st, a)?;
                check(a.shape(), a.strides(), a.offset(), xa.len())?;
                let base = start as isize * out_strides[axis];
                for i in 0..a.size() {
                    let dst = strided_offset(i, a.shape(), &out_strides, 0) as isize + base;
                    y[dst as usize] = xa[strided_offset(i, a.shape(), a.strides(), a.offset())];
                }
                start += a.shape()[axis];
            }
            y
        }
        Prim::WriteSlice { axis, at } => {
            let (dst, src) = (&inputs[0], &inputs[1]);
            let (db, sb) = (bits_of(&ins[0], dst)?, bits_of(&ins[1], src)?);
            check(dst.shape(), dst.strides(), dst.offset(), db.len())?;
            check(src.shape(), src.strides(), src.offset(), sb.len())?;
            let out_strides = row_major_strides(shape);
            let mut y: Vec<u32> = (0..n).map(|i| db[strided_offset(i, shape, dst.strides(), dst.offset())]).collect();
            for i in 0..src.size() {
                let o = strided_offset(i, src.shape(), &out_strides, 0) as isize + at as isize * out_strides[axis];
                y[o as usize] = sb[strided_offset(i, src.shape(), src.strides(), src.offset())];
            }
            y
        }
        Prim::SwiGlu => {
            let (g, u) = (&inputs[0], &inputs[1]);
            let (gb, ub) = (bits_of(&ins[0], g)?, bits_of(&ins[1], u)?);
            check(g.shape(), g.strides(), g.offset(), gb.len())?;
            check(u.shape(), u.strides(), u.offset(), ub.len())?;
            (0..n).map(|i| odt.store(reference::elementwise::swiglu_f32(odt.load(gb[g.offset() + i]), odt.load(ub[u.offset() + i])))).collect()
        }
        Prim::TakeRows => {
            let (t, ix) = (&inputs[0], &inputs[1]);
            let (tb, ib) = (bits_of(&ins[0], t)?, bits_of(&ins[1], ix)?);
            check(t.shape(), t.strides(), t.offset(), tb.len())?;
            check(ix.shape(), ix.strides(), ix.offset(), ib.len())?;
            let (v, d) = (t.shape()[0], t.shape()[1]);
            reference::index::take_rows(&tb[t.offset()..t.offset() + v * d], v, d, &ib[ix.offset()..ix.offset() + ix.size()], odt)
        }
        Prim::Rope { traditional } => {
            let (x, c, sn) = (&inputs[0], &inputs[1], &inputs[2]);
            let xb = bits_of(&ins[0], x)?;
            let (cb, sb) = (f32_of(&ins[1], c)?, f32_of(&ins[2], sn)?);
            check(x.shape(), x.strides(), x.offset(), xb.len())?;
            check(c.shape(), c.strides(), c.offset(), cb.len())?;
            check(sn.shape(), sn.strides(), sn.offset(), sb.len())?;
            let nd = x.ndim();
            let (t, d, half) = (x.shape()[nd - 2], x.shape()[nd - 1], c.shape()[1]);
            let mut y = Vec::with_capacity(n);
            for r in 0..n / d.max(1) {
                let pos = r % t;
                let row: Vec<f32> = xb[x.offset() + r * d..x.offset() + (r + 1) * d].iter().map(|&b| x.dtype().load(b)).collect();
                let cr = &cb[c.offset() + pos * half..c.offset() + (pos + 1) * half];
                let sr = &sb[sn.offset() + pos * half..sn.offset() + (pos + 1) * half];
                y.extend(reference::rope::rotate(&row, cr, sr, 2 * half, traditional).into_iter().map(|v| odt.store(v)));
            }
            y
        }
        Prim::Attention { scale_bits, mask } => {
            let dt = node.dtype();
            let p = attn_params(&inputs[0], &inputs[1], dt, scale_bits, mask)?;
            let load = |k: usize| -> Result<Vec<f32>> {
                let a = &inputs[k];
                let bits = bits_of(&ins[k], a)?;
                check(a.shape(), a.strides(), a.offset(), bits.len())?;
                // k/v may be head-strided views of a cache buffer: gather row-major
                Ok((0..a.size()).map(|e| dt.load(bits[strided_offset(e, a.shape(), a.strides(), a.offset())])).collect())
            };
            let (q, k, v) = (load(0)?, load(1)?, load(2)?);
            let (h, hkv, tq, tk, d) = (p.h as usize, p.hkv as usize, p.tq as usize, p.tk as usize, p.d as usize);
            let spec = reference::attention::AttnSpec { tk, d, scale_t: p.scale, mask, dt };
            let mut y = Vec::with_capacity(n);
            for row in 0..(p.b as usize) * h * tq {
                let (i, hh, bb) = (row % tq, (row / tq) % h, row / (tq * h));
                let kv = (bb * hkv + hh / (h / hkv)) * tk * d;
                let o = reference::attention::attention_row(&spec, &q[row * d..(row + 1) * d], &k[kv..kv + tk * d], &v[kv..kv + tk * d], i);
                y.extend(o.into_iter().map(|x| odt.store(x)));
            }
            y
        }
        Prim::Dequantize { group, bits } | Prim::QMatmul { group, bits } => {
            let qi = if matches!(prim, Prim::Dequantize { .. }) { 0 } else { 1 };
            let raw = |j: usize| -> Result<Vec<u32>> {
                let a = &inputs[j];
                let b = bits_of(&ins[j], a)?;
                check(a.shape(), a.strides(), a.offset(), b.len())?;
                Ok(b[a.offset()..a.offset() + a.size()].to_vec())
            };
            let (wq, sc, bi) = (raw(qi)?, raw(qi + 1)?, raw(qi + 2)?);
            let (nrows, k) = (inputs[qi].shape()[0], inputs[qi + 1].shape()[1] * group as usize);
            let spec = reference::quant::QuantSpec { k, group: group as usize, bits, dt: odt };
            // dequantize rounds to the dtype; quantized_matmul keeps the f32 values in its chains
            let w: Vec<f32> = (0..nrows * k).map(|e| reference::quant::dequant_f32(&spec, &wq, &sc, &bi, e / k, e % k)).collect();
            if qi == 0 { w.into_iter().map(|v| odt.store(v)).collect() } else { matmul_wt_cpu(&inputs[0], &inputs[1], &ins[0], &w, nrows, k, odt)? }
        }
        Prim::GgufDequantize(fmt) | Prim::GgufMatmul(fmt) => {
            let qi = if matches!(prim, Prim::GgufDequantize(_)) { 0 } else { 1 };
            let raw = |j: usize| -> Result<Vec<u32>> {
                let a = &inputs[j];
                let b = bits_of(&ins[j], a)?;
                check(a.shape(), a.strides(), a.offset(), b.len())?;
                Ok(b[a.offset()..a.offset() + a.size()].to_vec())
            };
            let planes = reference::gguf::Planes { qs: raw(qi)?, meta: raw(qi + 1)? };
            let (nrows, k) = (inputs[qi].shape()[0], inputs[qi].shape()[1] * fmt.per_word());
            let w: Vec<f32> = (0..nrows * k).map(|e| reference::gguf::dequant_f32(fmt, &planes, k, e / k, e % k)).collect();
            if qi == 0 { w.into_iter().map(|v| odt.store(v)).collect() } else { matmul_wt_cpu(&inputs[0], &inputs[1], &ins[0], &w, nrows, k, odt)? }
        }
        Prim::Matmul => {
            let (a, b) = (&inputs[0], &inputs[1]);
            let p = matmul_params(a, b)?;
            let (xa, xb) = (bits_of(&ins[0], a)?, bits_of(&ins[1], b)?);
            check(a.shape(), a.strides(), a.offset(), xa.len())?;
            check(b.shape(), b.strides(), b.offset(), xb.len())?;
            let (m, nn, k) = (p.m as usize, p.n as usize, p.k as usize);
            let at = |bz: usize, i: usize, kk: usize| {
                a.dtype().load(xa[(p.a_off + bz as i64 * p.a_bs + i as i64 * p.a_rs + kk as i64 * p.a_cs) as usize])
            };
            let bt = |bz: usize, kk: usize, j: usize| {
                b.dtype().load(xb[(p.b_off + bz as i64 * p.b_bs + kk as i64 * p.b_rs + j as i64 * p.b_cs) as usize])
            };
            let mut y = Vec::with_capacity(n);
            for bz in 0..p.batch as usize {
                for i in 0..m {
                    for j in 0..nn {
                        y.push(odt.store(reference::linalg::dot_chain(k, |kk| at(bz, i, kk), |kk| bt(bz, kk, j))));
                    }
                }
            }
            y
        }
        Prim::Random { key, uniform } => {
            let b = reference::random::bits(key, n);
            if uniform { b.into_iter().map(|w| reference::random::uniform_from_bits(w).to_bits()).collect() } else { b }
        }
        Prim::Argsort | Prim::InvertPermutation | Prim::Cumsum => {
            let a = &inputs[0];
            let xa = bits_of(&ins[0], a)?;
            check(a.shape(), a.strides(), a.offset(), xa.len())?;
            let row = a.shape().last().copied().ok_or_else(|| Error::Internal("row op on a 0-d array".into()))?;
            let rows = n.checked_div(row).unwrap_or(0);
            let raw = &xa[a.offset()..a.offset() + n];
            let row_bits = |r: usize| &raw[r * row..(r + 1) * row];
            let row_vals = |r: usize| -> Vec<f32> { row_bits(r).iter().map(|&b| a.dtype().load(b)).collect() };
            match prim {
                Prim::Argsort => (0..rows).flat_map(|r| reference::sort::argsort_row(&row_vals(r))).collect(),
                Prim::InvertPermutation => (0..rows).flat_map(|r| reference::sort::invert_permutation(row_bits(r))).collect(),
                _ => (0..rows).flat_map(|r| reference::sort::cumsum_row(&row_vals(r))).map(|v| odt.store(v)).collect(),
            }
        }
        Prim::GatherLast => {
            let (x, ix) = (&inputs[0], &inputs[1]);
            let (xb, ib) = (bits_of(&ins[0], x)?, bits_of(&ins[1], ix)?);
            check(x.shape(), x.strides(), x.offset(), xb.len())?;
            check(ix.shape(), ix.strides(), ix.offset(), ib.len())?;
            let (nx, m) = (x.shape()[x.ndim() - 1], ix.shape()[ix.ndim() - 1]);
            let rows = n.checked_div(m).unwrap_or(0);
            reference::index::gather_last(&xb[x.offset()..x.offset() + rows * nx], nx, &ib[ix.offset()..ix.offset() + n], m, odt)
        }
        Prim::TopK { .. } | Prim::GatherMatmul | Prim::GatherQMatmul { .. } => crate::moe::run_cpu(prim, node, inputs, ins)?,
        Prim::GatedDeltaRule => crate::linear::run_cpu(inputs, ins)?,
        Prim::FlashAttention { scale_bits, mask } => crate::flash::run_cpu(&attn_params(&inputs[0], &inputs[1], odt, scale_bits, mask)?, mask, node, inputs, ins)?,
        Prim::KvQuantize(_) | Prim::KvDequantize(_) | Prim::KvAttention { .. } | Prim::KvSoftmaxDots { .. } | Prim::KvPvFix { .. } => crate::kvcache::run_cpu(prim, node, inputs, ins)?,
        Prim::View => return Err(Error::Internal("views are not computed".into())),
    };
    out.write_bits(odt, &y)
}

#[cfg(test)]
mod tests {
    /// Multi-dispatch nodes: encoding two dispatches through a node's encoder (the only way the
    /// runtime can encode; the raw encoder is unreachable, see the policy test
    /// `raw_compute_encoder_confined_to_the_scheduler`) inserts exactly one barrier between
    /// them; a single-dispatch node inserts none; each node starts fresh.
    #[test]
    fn node_encoder_separates_a_nodes_dispatches_with_a_barrier() {
        let ctx = crate::context().unwrap();
        let open = super::OpenBatch::new(ctx).unwrap();
        let pso = ctx.pipeline("sum_rows_f32").unwrap();
        let two = super::NodeEncoder::new(open.encoder().unwrap());
        two.set_pipeline(&pso);
        two.dispatch_threads(super::MTLSize::x(1), super::MTLSize::x(1));
        two.dispatch_threads(super::MTLSize::x(1), super::MTLSize::x(1));
        assert_eq!((two.dispatch_count(), two.barriers.get()), (2, 1), "two dispatches need one barrier between them");
        let one = super::NodeEncoder::new(open.encoder().unwrap());
        one.set_pipeline(&pso);
        one.dispatch_threads(super::MTLSize::x(1), super::MTLSize::x(1));
        assert_eq!((one.dispatch_count(), one.barriers.get()), (1, 0), "a fresh node starts without a pending barrier");
        drop(open); // never committed: nothing runs
    }

    use super::*;

    /// Review finding: an error between opening the encoder and flushing used to drop the
    /// encoder without `endEncoding`, which makes Metal abort the process. Now guaranteed
    /// by `metal::ComputeEncoder`'s Drop; this keeps the eval-level path covered.
    #[test]
    fn dropping_an_open_batch_does_not_abort() {
        let ctx = crate::context().unwrap();
        let mut batch = GpuBatch::new();
        batch.open = Some(OpenBatch::new(ctx).unwrap());
        drop(batch); // simulated `?` early return
    }

    /// Review finding: the batch cap counted nodes, not dispatches; a concatenate issues one
    /// dispatch per input. 4 concatenates of 2048 inputs = 8192 dispatches must span at least
    /// 2 command buffers (cap 4096); counting nodes would have used 1.
    /// Tests here count process-wide command buffers: run them one at a time.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Review finding: a donated write_slice allocates nothing, but its whole output used to
    /// count toward BATCH_MAX_BYTES, forcing commit-and-wait flushes mid-graph (a decode
    /// step with a large KV cache). 8 donated writes into 40 MiB buffers (the old count
    /// crossed 256 MiB at the 7th, mid-graph): one command buffer.
    #[test]
    fn donated_writes_do_not_force_flushes() {
        use crate::{Array, Device};
        use std::sync::atomic::Ordering;
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let n = 10 << 20; // f32 elements: 40 MiB
        let row = Array::from_slice(&[1.0; 4], &[1, 4], Device::Gpu).unwrap();
        row.eval().unwrap();
        let outs: Vec<Array> = (0..8)
            .map(|_| {
                let dest = Array::from_slice(&vec![0.0; n], &[n / 4, 4], Device::Gpu).unwrap();
                dest.eval().unwrap();
                Array::write_slice(&dest, &row, 0, 3) // dest dropped here: donatable
            })
            .collect();
        let (before, inplace) = (LOCAL_COMMAND_BUFFERS.with(|c| c.get()), IN_PLACE_WRITES.load(Ordering::Relaxed));
        eval(&outs.iter().collect::<Vec<_>>()).unwrap();
        assert!(IN_PLACE_WRITES.load(Ordering::Relaxed) - inplace >= 8);
        assert_eq!(LOCAL_COMMAND_BUFFERS.with(|c| c.get()) - before, 1, "donated writes forced a flush");
    }

    /// Host/GPU overlap: a long graph is committed in chunks of SUBMIT_DISPATCHES without
    /// waiting, and waited for once. Each step reads the previous one's output (1 Mi
    /// elements, so the GPU is still busy when the host finishes encoding): results read
    /// before their command buffer completed, or inputs released early, would show here.
    #[test]
    fn long_graphs_are_committed_in_chunks() {
        use crate::{Array, Device};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let n = 1 << 20;
        let one = Array::from_slice(&vec![1.0; n], &[n], Device::Gpu).unwrap();
        let steps = 3 * SUBMIT_DISPATCHES + 5;
        let mut x = Array::from_slice(&vec![0.0; n], &[n], Device::Gpu).unwrap();
        for _ in 0..steps {
            x = &x + &one;
        }
        let before = LOCAL_COMMAND_BUFFERS.with(|c| c.get());
        eval_with(&[&x], EvalOptions { fuse: false }).unwrap(); // one dispatch per step
        assert_eq!(LOCAL_COMMAND_BUFFERS.with(|c| c.get()) - before, steps.div_ceil(SUBMIT_DISPATCHES));
        assert!(x.to_vec().unwrap().iter().all(|&v| v == steps as f32));
    }

    #[test]
    fn batch_cap_counts_dispatches() {
        use crate::{Array, Device};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let x = Array::from_slice(&[1.0], &[1], Device::Gpu).unwrap();
        let parts: Vec<Array> = (0..2048).map(|_| &x + &x).collect(); // 2048 dispatches
        let refs: Vec<&Array> = parts.iter().collect();
        let cats: Vec<Array> = (0..4).map(|_| Array::concatenate(&refs, 0)).collect();
        let all: Vec<&Array> = cats.iter().collect();
        let before = LOCAL_COMMAND_BUFFERS.with(|c| c.get());
        eval(&all).unwrap();
        let used = LOCAL_COMMAND_BUFFERS.with(|c| c.get()) - before;
        // 2048 adds + 4 * 2048 concat dispatches = 10240 dispatches -> at least 3 buffers
        assert!(used >= 3, "only {used} command buffers for 10240 dispatches");
        assert!(cats.iter().all(|c| c.to_vec().unwrap().iter().all(|&v| v == 2.0)));
    }

    /// Concurrent encoding: two independent chains a = (x + 1) + 1 and b = (x * 2) * 2 into
    /// z = a + b. Depth-first order is a1 a2 b1 b2 z (3 barriers: a2, b2, z); level order
    /// is a1 b1 | a2 b2 | z, so a1/b1 and a2/b2 overlap: 2 barriers. 1 Mi elements, so a
    /// missing barrier would read unwritten data.
    #[test]
    fn independent_nodes_overlap_dependent_ones_do_not() {
        use crate::{Array, Device};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let n = 1 << 20;
        let xs: Vec<f32> = (0..n).map(|i| (i % 1000) as f32).collect();
        let x = Array::from_slice(&xs, &[n], Device::Gpu).unwrap();
        let one = Array::from_slice(&vec![1.0; n], &[n], Device::Gpu).unwrap();
        let two = Array::from_slice(&vec![2.0; n], &[n], Device::Gpu).unwrap();
        let a = &(&x + &one) + &one;
        let b = &(&x * &two) * &two;
        let z = &a + &b;
        // per-thread counts: other lib tests evaluate concurrently and move the global ones
        let (d0, b0) = LOCAL_COUNTS.with(|c| c.get());
        eval_with(&[&z], EvalOptions { fuse: false }).unwrap();
        let (d1, b1) = LOCAL_COUNTS.with(|c| c.get());
        assert_eq!(d1 - d0, 5);
        assert_eq!(b1 - b0, 2, "a level's independent nodes should share one barrier interval");
        let got = z.to_vec().unwrap();
        assert!(got.iter().zip(&xs).all(|(&g, &v)| g == (v + 2.0) + v * 4.0));
    }
}

#[cfg(test)]
mod plan_cache_tests {
    use super::*;

    /// Review fix: a plan built before a clear is never stored after it, oversized keys are
    /// not kept, and the total key size stays bounded.
    #[test]
    fn generation_guard_and_bounds() {
        let has = |k: &[u64]| plan_cache_get(k).is_some();
        let stale = PLAN_GENERATION.load(std::sync::atomic::Ordering::Acquire);
        clear_plan_cache(); // a clear lands between planning and the put
        let key = vec![u64::MAX, 0xdead, 3];
        plan_cache_put(key.clone(), Arc::new(vec![]), stale);
        assert!(!has(&key), "stale plan stored after a clear");
        let now = PLAN_GENERATION.load(std::sync::atomic::Ordering::Acquire);
        plan_cache_put(key.clone(), Arc::new(vec![]), now);
        assert!(has(&key));
        let big = vec![u64::MAX - 7; PLAN_CACHE_MAX_WORDS / 4 + 1];
        plan_cache_put(big.clone(), Arc::new(vec![]), now);
        assert!(!has(&big), "oversized key kept");
        for i in 0..8u64 {
            plan_cache_put(vec![i + 100; PLAN_CACHE_MAX_WORDS / 4], Arc::new(vec![]), now);
        }
        let words: usize = PLAN_CACHE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |m| m.values().flatten().map(|(k, _)| k.len()).sum());
        assert!(words <= PLAN_CACHE_MAX_WORDS, "{words} key words kept");
    }
}
