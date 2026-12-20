//! GPU command-buffer batching, concurrent hazard barriers, and node dispatch encoding.

use super::order::PtrHash;
use super::timeline;
use crate::alloc::Storage;
use crate::array::Array;
use kernels::metal::{CommandBuffer, ComputeEncoder, Error, MTLSize, Result};
use std::collections::HashSet;
use std::sync::Arc;

/// Flush the open command buffer once its outputs exceed this many bytes or dispatches,
/// so long graphs run in bounded memory: after a flush, committed nodes drop their inputs
/// and intermediates nobody else holds return to the pool.
pub(super) const BATCH_MAX_BYTES: usize = 256 << 20;
pub(super) const BATCH_MAX_DISPATCHES: usize = 4096;

/// Score scratch bytes one pass of a decode attention node (exact Tq <= ATTN_DECODE_MAX_TQ, and
/// the KV-cache kernels) may hold: its head rows run in passes under it, and a row past it runs
/// without scratch (docs/FP_CONTRACT_ATTENTION_SCRATCH.md). Half of BATCH_MAX_BYTES (one node's
/// scratch never forces a flush by itself); a 32-head f32 decode row stays one pass up to 1M keys.
/// Measured on M3 Ultra (one decode node, Qwen3-8B shapes, f32 over a bf16 store, medians of 7):
/// unsplit 2.0 / 6.6 / 27 / 54 ms at 32k / 128k / 512k / 1M keys, the same as before the cap; a
/// pass costs about a whole node's P·V chains (2 / 4 / 8 passes at 128k: 9.9 / 18.8 / 33.6 ms):
/// at 64 MiB, 1M keys took 2 passes, 82 ms (+51%), hence 128 MiB. The fused kernel: 66 ms at 128k
/// (10x; tier 2 only past 32M keys in f32).
pub(super) const SCRATCH_CAP: usize = 128 << 20;

/// Test override of SCRATCH_CAP in bytes when nonzero (forces passes and the scratch-free
/// kernel at small shapes). Only the schedule changes, never a bit.
pub(crate) static SCRATCH_CAP_FORCE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Dispatches after which the open command buffer is committed without waiting (host/GPU
/// overlap). Only the schedule changes: dispatches run in the same order with the same
/// inputs. See docs/PERFORMANCE.md, "Performance analysis", for the measurement.
pub(super) const SUBMIT_DISPATCHES: usize = 64;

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
pub(super) struct OpenBatch {
    enc: Option<ComputeEncoder>,
    cb: Option<CommandBuffer>,
    /// Storages read / written by the dispatches since the last barrier.
    read: HashSet<usize, PtrHash>,
    written: HashSet<usize, PtrHash>,
}

impl OpenBatch {
    pub(super) fn new(ctx: &kernels::Context) -> Result<OpenBatch> {
        let cb = ctx.queue.command_buffer()?;
        let enc = cb.compute_encoder_concurrent()?;
        Ok(OpenBatch { enc: Some(enc), cb: Some(cb), read: HashSet::default(), written: HashSet::default() })
    }

    fn encoder(&self) -> Result<&ComputeEncoder> {
        self.enc.as_ref().ok_or_else(|| Error::Internal("open batch without encoder".into()))
    }

    pub(super) fn node_encoder(&self) -> Result<NodeEncoder<'_>> {
        Ok(NodeEncoder::new(self.encoder()?))
    }

    /// Order the next node (reading `reads`, writing `writes`) after the dispatches it
    /// depends on: a barrier on any read-after-write, write-after-read or write-after-write
    /// hazard with the dispatches since the last barrier. A node must declare every buffer
    /// it writes besides its own fresh scratch (which `NodeEncoder` orders). Today writes are
    /// fresh outputs or a donated `write_slice` destination that no pending work binds, so
    /// the write-after-read case cannot occur; it guards future in-place primitives.
    pub(super) fn order(&mut self, reads: &[&Storage], writes: &[&Storage]) -> Result<()> {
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
    pub(super) fn submit(mut self) -> Option<CommandBuffer> {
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
    /// writes and scratch by `check_bindings` in debug builds
    #[cfg(debug_assertions)]
    bound: std::cell::RefCell<Vec<usize>>,
}

impl<'a> NodeEncoder<'a> {
    fn new(enc: &'a ComputeEncoder) -> NodeEncoder<'a> {
        NodeEncoder {
            enc,
            dispatches: std::cell::Cell::new(0),
            barriers: std::cell::Cell::new(0),
            #[cfg(debug_assertions)]
            bound: std::cell::RefCell::new(vec![]),
        }
    }

    pub(super) fn dispatch_count(&self) -> usize {
        self.dispatches.get()
    }

    /// Every bound buffer must be one the node declared to `OpenBatch::order` (a read or a
    /// write) or scratch it allocated itself: an undeclared buffer would escape the hazard
    /// tracking and could overlap its producer under the concurrent scheduler.
    #[cfg(debug_assertions)]
    pub(super) fn check_bindings(&self, declared: &[&Storage], scratch: &[Arc<Storage>]) -> Result<()> {
        let ok = |a: usize| declared.iter().any(|s| buffer_addr(s.buffer()) == a) || scratch.iter().any(|s| buffer_addr(s.buffer()) == a);
        match self.bound.borrow().iter().find(|&&a| !ok(a)) {
            Some(_) => Err(Error::Internal("a node bound a buffer it did not declare to the scheduler".into())),
            None => Ok(()),
        }
    }

    #[cfg(not(debug_assertions))]
    #[inline]
    pub(super) fn check_bindings(&self, _declared: &[&Storage], _scratch: &[Arc<Storage>]) -> Result<()> {
        Ok(())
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

    pub(crate) fn dispatch_threadgroups_indirect(
        &self,
        indirect: &kernels::metal::Buffer,
        indirect_offset: usize,
        threads_per_group: MTLSize,
    ) {
        #[cfg(debug_assertions)]
        self.bound.borrow_mut().push(buffer_addr(indirect));
        self.before_dispatch();
        self.enc.dispatch_threadgroups_indirect(indirect, indirect_offset, threads_per_group);
    }

    pub(crate) fn dispatch_threads(&self, threads: MTLSize, threads_per_group: MTLSize) {
        self.before_dispatch();
        self.enc.dispatch_threads(threads, threads_per_group);
    }
}

#[cfg(debug_assertions)]
pub(super) fn buffer_addr(b: &kernels::metal::Buffer) -> usize {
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
        #[cfg(debug_assertions)]
        self.bound.borrow_mut().push(buffer_addr(buf));
        self.enc.set_buffer(index, buf, offset);
    }

    pub(crate) fn use_resource(&self, buf: &kernels::metal::Buffer, write: bool) {
        #[cfg(debug_assertions)]
        self.bound.borrow_mut().push(buffer_addr(buf));
        self.enc.use_resource(buf, write);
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
pub(super) struct InFlight {
    cb: Option<CommandBuffer>,
    pub(super) nodes: Vec<Array>,
    keep_alive: Vec<Arc<Storage>>,
    pub(super) bytes: usize,
    pub(super) dispatches: usize,
    rec: Option<timeline::CbRecord>,
}

impl InFlight {
    /// Wait for completion; surfaces GPU errors and counts GPU time.
    pub(super) fn wait(&mut self) -> Result<()> {
        match self.cb.take() {
            Some(cb) => {
                let r = timeline::waited(self.rec.take(), &cb, || cb.wait());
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
            timeline::waited(self.rec.take(), &cb, || cb.wait_until_completed()); // recorded when unwinding too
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
    pub(crate) static LOCAL_COUNTS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    /// Per-thread twin of COMMAND_BUFFERS for tests (same reason).
    pub(super) static LOCAL_COMMAND_BUFFERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count `d` dispatches and `b` barriers (process-wide diagnostics; per thread in tests).
pub(super) fn count(d: usize, b: usize) {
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

/// write_slice evaluations that reused their destination's buffer (diagnostics, tests).
pub(crate) static IN_PLACE_WRITES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Command buffers committed by eval so far (process-wide; tests and diagnostics).
pub(crate) static COMMAND_BUFFERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Key + strong `idx` storage handle for a cached `moe_bucket` buffer within one `eval`: holding
/// `Arc<Storage>` for `idx` prevents the pool from recycling `idx`'s address across mid-eval flushes.
pub(super) type MoeBucketCacheEntry = ((Arc<Storage>, usize, usize, usize, usize), (Arc<Storage>, usize, [u32; 4]));

/// The GPU work since the last flush: the open command buffer and the committed ones not yet
/// waited for. Owns everything the encoded work touches until it completes.
pub(super) struct GpuBatch {
    pub(super) open: Option<OpenBatch>,
    /// Nodes computed in the open command buffer, committed to Ready after completion.
    pub(super) nodes: Vec<Array>,
    /// Input storages bound by the open command buffer's dispatches. Held until completion
    /// so the pool can never recycle a buffer the GPU may still read, even if another thread
    /// commits the same node first and drops its inputs.
    pub(super) keep_alive: Vec<Arc<Storage>>,
    /// Dispatches and output bytes in the open command buffer.
    pub(super) open_dispatches: usize,
    pub(super) open_bytes: usize,
    /// Committed command buffers, in commit order.
    pub(super) inflight: Vec<InFlight>,
    /// Resident `(scores, bound)` buffers reused across exact-attention prefill nodes in this eval.
    /// Declared after `inflight` so unwinding drops/waits all in-flight command buffers first.
    pub(super) prefill_scratch: Option<(Arc<Storage>, Arc<Storage>)>,
    /// Transient `[N, K]` f32 weight scratch (`<= 128 MiB`) reused across multi-row `GgufMatmul`
    /// projections within this eval (`0 B` persistent dequant cache).
    pub(super) dequant_scratch: Option<Arc<Storage>>,
    /// Shared `moe_bucket` outputs keyed by `(idx_storage, idx_offset, rows, experts, bm)`.
    pub(super) moe_buckets: Vec<MoeBucketCacheEntry>,
    /// Bytes and dispatches since the last flush (open and in flight).
    pub(super) bytes: usize,
    pub(super) dispatches: usize,
}

impl GpuBatch {
    pub(super) fn new() -> Self {
        GpuBatch {
            open: None,
            nodes: vec![],
            keep_alive: vec![],
            open_dispatches: 0,
            open_bytes: 0,
            inflight: vec![],
            prefill_scratch: None,
            dequant_scratch: None,
            moe_buckets: vec![],
            bytes: 0,
            dispatches: 0,
        }
    }

    /// Whether pending GPU work (open or in flight) binds `st`.
    pub(super) fn binds(&self, st: &Arc<Storage>) -> bool {
        self.keep_alive.iter().chain(self.inflight.iter().flat_map(|f| f.keep_alive.iter())).any(|k| Arc::ptr_eq(k, st))
    }

    /// Commit the open command buffer without waiting, once it holds SUBMIT_DISPATCHES.
    pub(super) fn maybe_submit(&mut self) {
        if self.open_dispatches >= SUBMIT_DISPATCHES {
            self.submit();
        }
    }

    /// Commit the open command buffer (if any) without waiting.
    pub(super) fn submit(&mut self) {
        if let Some(cb) = self.open.take().and_then(OpenBatch::submit) {
            let (nodes, keep_alive) = (std::mem::take(&mut self.nodes), std::mem::take(&mut self.keep_alive));
            let (bytes, dispatches) = (self.open_bytes, self.open_dispatches);
            self.inflight.push(InFlight {
                cb: Some(cb),
                nodes,
                keep_alive,
                bytes,
                dispatches,
                rec: timeline::committed(dispatches),
            });
        }
        self.open_dispatches = 0;
        self.open_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::super::{EvalOptions, eval, eval_with};
    use super::*;
    use crate::alloc::fault::GPU_COUNTERS as SERIAL;

    /// Multi-dispatch nodes: encoding two dispatches through a node's encoder (the only way the
    /// runtime can encode; the raw encoder is unreachable, see the policy test
    /// `raw_compute_encoder_confined_to_the_scheduler`) inserts exactly one barrier between
    /// them; a single-dispatch node inserts none; each node starts fresh.
    #[test]
    fn node_encoder_separates_a_nodes_dispatches_with_a_barrier() {
        let ctx = crate::context().unwrap();
        let open = OpenBatch::new(ctx).unwrap();
        let pso = ctx.pipeline("sum_rows_f32").unwrap();
        let two = open.node_encoder().unwrap();
        two.set_pipeline(&pso);
        two.dispatch_threads(MTLSize::x(1), MTLSize::x(1));
        two.dispatch_threads(MTLSize::x(1), MTLSize::x(1));
        assert_eq!((two.dispatch_count(), two.barriers.get()), (2, 1), "two dispatches need one barrier between them");
        let one = open.node_encoder().unwrap();
        one.set_pipeline(&pso);
        one.dispatch_threads(MTLSize::x(1), MTLSize::x(1));
        assert_eq!((one.dispatch_count(), one.barriers.get()), (1, 0), "a fresh node starts without a pending barrier");
        drop(open); // never committed: nothing runs
    }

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
    /// waiting, and waited for once. Each step reads the previous one's output (256 Ki
    /// elements: 197 MiB of outputs in all, under the 256 MiB byte limit, which would add
    /// submissions of its own; `tests/flush_pipeline.rs` covers that): results read
    /// before their command buffer completed, or inputs released early, would show here.
    #[test]
    fn long_graphs_are_committed_in_chunks() {
        use crate::{Array, Device};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let n = 1 << 18;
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

    /// The same long graph with 4 MiB outputs (788 MiB in all): the 256 MiB byte limit is passed
    /// three times, and each time the host waits for the oldest command buffer only while a
    /// newer one is queued (never draining the GPU). Submissions: the four of the
    /// SUBMIT_DISPATCHES limit, plus two where the open buffer joins the queue at a quarter of the byte
    /// limit (64 MiB, 16 steps) once the limit is passed.
    /// Values read afterwards check that no input was released before its consumer finished.
    #[test]
    fn long_graphs_with_large_outputs_pass_the_byte_limit() {
        use crate::{Array, Device};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let n = 1 << 20;
        let one = Array::from_slice(&vec![1.0; n], &[n], Device::Gpu).unwrap();
        let steps = 3 * SUBMIT_DISPATCHES + 5;
        let mut x = Array::from_slice(&vec![0.0; n], &[n], Device::Gpu).unwrap();
        let mut mid = None;
        for i in 0..steps {
            x = &x + &one;
            if i == 100 {
                mid = Some(x.clone());
            }
        }
        assert!(steps * n * 4 > 3 * BATCH_MAX_BYTES);
        let before = LOCAL_COMMAND_BUFFERS.with(|c| c.get());
        eval_with(&[&x], EvalOptions { fuse: false }).unwrap();
        let used = LOCAL_COMMAND_BUFFERS.with(|c| c.get()) - before;
        assert_eq!(used, steps.div_ceil(SUBMIT_DISPATCHES) + 2, "the four dispatch-limit submissions plus two byte-limit ones");
        assert!(x.to_vec().unwrap().iter().all(|&v| v == steps as f32));
        assert!(mid.unwrap().to_vec().unwrap().iter().all(|&v| v == 101.0));
    }

    /// Review finding: the batch cap counted nodes, not dispatches; a concatenate issues one
    /// dispatch per input. 4 concatenates of 2048 inputs = 8192 dispatches must span at least
    /// 2 command buffers (cap 4096); counting nodes would have used 1.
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
