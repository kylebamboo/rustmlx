//! Fusion planning for one eval, and the structural plan cache (docs/FP_CONTRACT.md "Fusion").
//!
//! The cache key holds everything `fuse::plan`, region codegen, layout generation and pipeline
//! selection read, and nothing else, so a decode step hits the plan of the previous one:
//! - per node: its primitive code (exact for every primitive fusion can use), input count,
//!   role (`fuse::Role`: opaque, elementwise, alias view or head kind), each input's position
//!   in the order or an external's identity, and its keep flag;
//! - the metadata (dtype, device, shape, strides, offset) of every node whose role is not
//!   opaque and of every input of such a node: planning, codegen and the layout read exactly
//!   these (members, externals, head inputs, an alias view's source).
//!
//! An opaque node (a KV `write_slice`, the K/V views, attention, argmax, ...) is never a member,
//! so planning reads only its structure: its varying shape, offset or parameters (write
//! position, key length, mask offset) are read when it is encoded, as without fusion. A
//! varying value that reaches a region (an external's offset, a head input's shape) is in the
//! key: that eval misses and plans afresh. Generated source never holds a size or offset (they
//! are in the layout bytes and head parameters, bound at dispatch), and a pipeline is chosen
//! by the generated kernel's structural name, so nothing per step is compiled in.
//!
//! The key ends with the `kernels::Context`'s identity and epoch: its kernels, isolated failures
//! and environment's health are per context, and the epoch changes with any of them (a
//! recovery, a clear, a new base source), so a context never gets another's plan, nor its own
//! from before such a change.
//!
//! Debug builds verify every hit: they plan afresh and require the identical plan.

use super::{matmul, timeline};
use crate::array::{Array, Device, Node, Prim, State};
use crate::fuse::Role;
use kernels::metal::Result;
use reference::dtype::Dtype;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// The liveness and role of each node of an evaluation order, and the graph's plan-cache key.
pub(super) struct Liveness {
    /// in-eval consumers of each node
    pub users: Vec<Vec<usize>>,
    /// materialised regardless: a root, or held by anything the graph does not account for
    /// (optimizer state, user handles): its reference count exceeds `order`'s one plus its
    /// in-graph consumers'
    pub keep: Vec<bool>,
    pub roles: Vec<Role>,
    pub key: Vec<u64>,
}

fn meta(key: &mut Vec<u64>, a: &Array) {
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
}

/// Liveness, roles and the key (module docs). Each node's state is read once, under its lock,
/// without cloning its inputs (so no temporary handle counts as a holder).
/// `users` is left empty here and built lazily by [`Liveness::ensure_users`] only on a
/// `PLAN_CACHE` miss (or debug verification), avoiding `N` heap `Vec` allocations per cache hit.
pub(super) fn liveness(order: &[Array], pos: &super::order::Positions, roots: &HashSet<*const Node>) -> Liveness {
    let n = order.len();
    let mut uses: Vec<usize> = vec![0; n];
    let mut roles: Vec<Role> = Vec::with_capacity(n);
    // an external's identity (by first appearance) and whether its metadata is in the key yet
    let mut ext_ids: HashMap<*const Node, (u64, bool), super::order::PtrHash> = HashMap::default();
    let mut key: Vec<u64> = Vec::with_capacity(n * 8);
    for a in order {
        let state = a.0.state();
        // a node evaluated concurrently: opaque, no inputs
        let (prim, inputs, role): (Prim, &[Array], Role) = match &*state {
            State::Pending { prim, inputs } => (*prim, inputs, crate::fuse::role(a, *prim, inputs)),
            State::Ready(_) => (Prim::View, &[], Role::Opaque),
        };
        let [c0, c1] = crate::fuse::prim_code(prim);
        let open = role != Role::Opaque;
        key.push(u64::from(c0) | u64::from(c1) << 8 | (inputs.len() as u64) << 16 | role.code() << 32 | 1 << 63);
        if open {
            meta(&mut key, a);
        }
        for inp in inputs {
            if let Some(&p) = pos.get(&inp.ptr_id()) {
                uses[p] += 1;
                key.push(p as u64);
                // an opaque input of a non-opaque node: planning reads its metadata here
                if open && roles[p] == Role::Opaque {
                    meta(&mut key, inp);
                }
            } else {
                let next = ext_ids.len() as u64;
                let (id, described) = ext_ids.entry(inp.ptr_id()).or_insert((next, false));
                key.push(*id | 1 << 62);
                if open && !*described {
                    *described = true;
                    meta(&mut key, inp);
                }
            }
        }
        drop(state);
        roles.push(role);
    }
    let keep: Vec<bool> = order.iter().enumerate().map(|(i, a)| roots.contains(&a.ptr_id()) || a.ref_count() > 1 + uses[i]).collect();
    key.extend(keep.iter().map(|&k| u64::from(k)));
    Liveness { users: Vec::new(), keep, roles, key }
}

impl Liveness {
    fn ensure_users(&mut self, order: &[Array], pos: &super::order::Positions) {
        if !self.users.is_empty() || order.is_empty() {
            return;
        }
        let mut users: Vec<Vec<usize>> = vec![vec![]; order.len()];
        for (i, a) in order.iter().enumerate() {
            let state = a.0.state();
            if let State::Pending { inputs, .. } = &*state {
                for inp in inputs {
                    if let Some(&p) = pos.get(&inp.ptr_id())
                        && users[p].last() != Some(&i)
                    {
                        users[p].push(i);
                    }
                }
            }
        }
        self.users = users;
    }
}

/// Bound regions: `region_of[i]` for each node, and each region ready to run (None: it runs
/// per node).
type Bound = (Vec<Option<usize>>, Vec<Option<RegionRun>>);

/// Plan this eval's regions (from the cache when its key hits) and bind them to its nodes.
/// Regions only ever change the schedule: a region that cannot run fused (compile or pipeline
/// failure, a member evaluated concurrently) runs per node. All new kernels of an eval
/// compile together (one library).
pub(super) fn regions(ctx: &kernels::Context, order: &[Array], pos: &super::order::Positions, roots: &HashSet<*const Node>) -> Result<Bound> {
    // an unhealthy kernel environment is retried every ENV_RETRY_EVALS fused evals (a recovery
    // bumps the context's epoch: the plans made meanwhile are not hit again)
    ctx.generated_tick();
    // computed before planning, while no temporary handles inflate the reference counts
    let mut live = liveness(order, pos, roots);
    // kernels, failures and health are the context's: plans are per (context, epoch)
    let owner = (ctx.id(), ctx.generated_epoch());
    live.key.extend([owner.0, owner.1]);
    timeline::mark("liveness");
    let generation = PLAN_GENERATION.load(std::sync::atomic::Ordering::Acquire);
    let cached = plan_cache_get(&live.key);
    timeline::mark("plan_lookup");
    let specs: Vec<Option<Arc<RegionSpec>>> = match &cached {
        Some(specs) => {
            #[cfg(debug_assertions)]
            {
                live.ensure_users(order, pos);
                verify_hit(ctx, order, pos, &live, specs)?;
            }
            specs.as_ref().clone()
        }
        None => {
            live.ensure_users(order, pos);
            let (specs, transient) = plan_regions(ctx, order, pos, &live);
            // cache only a plan of the whole graph as it was keyed: no node evaluated
            // concurrently during planning (that would shrink or break regions just once); the
            // put checks, under the cache's lock, that the context's epoch did not change
            if !transient && order.iter().all(|a| !a.is_evaluated()) {
                plan_cache_put(live.key, Arc::new(specs.clone()), generation, Some((ctx, owner.1)));
            }
            specs
        }
    };
    timeline::mark("plan_ready");
    // instantiate: the spec's member/external positions on this eval's nodes; a region
    // whose members were evaluated concurrently runs per node
    let mut region_of: Vec<Option<usize>> = vec![None; order.len()];
    let mut regions = Vec::with_capacity(specs.len());
    for (r, spec) in specs.into_iter().enumerate() {
        let ready = spec.and_then(|spec| {
            let members: Vec<Array> = spec.members.iter().map(|&m| order[m].clone()).collect();
            let (prims, inputs): (Vec<Prim>, Vec<Vec<Array>>) = members.iter().map(|m| m.pending()).collect::<Option<Vec<_>>>()?.into_iter().unzip();
            let externals = spec.ext_refs.iter().map(|&(m, n)| inputs[m].get(n).cloned()).collect::<Option<Vec<_>>>()?;
            // the head's inputs and every primitive (the head's parameters), captured now: a
            // concurrent commit cannot take them away before the dispatch (it recomputes, same bits)
            let head_inputs = spec.head.map_or(vec![], |(j, _)| inputs[j].clone());
            Some(RegionRun { spec, members, prims, externals, head_inputs })
        });
        if let Some(run) = &ready {
            for &m in &run.spec.members {
                region_of[m] = Some(r);
            }
        }
        regions.push(ready);
    }
    Ok((region_of, regions))
}

thread_local! {
    /// This thread's plan-cache (hits, misses, hits verified against a fresh plan).
    static LOCAL: std::cell::Cell<(usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
}

/// This thread's plan-cache (hits, misses, hits verified against a fresh plan: debug builds
/// verify every hit, release builds none). For tests, which run concurrently.
#[doc(hidden)]
pub fn plan_cache_thread_stats() -> (usize, usize, usize) {
    LOCAL.with(std::cell::Cell::get)
}

/// A cache hit must be exactly the plan a fresh planning makes: plan afresh and compare every
/// region (kernel, members, write mask, shared views, externals, head, layout bytes); a
/// mismatch fails the eval. Debug builds only, so the suite's debug run (`make test-debug`)
/// checks every hit it makes. A fresh plan made while another thread evaluated part of the
/// graph is not compared (it would not be cached either).
#[cfg(debug_assertions)]
fn verify_hit(ctx: &kernels::Context, order: &[Array], pos: &super::order::Positions, live: &Liveness, cached: &PlanSpecs) -> Result<()> {
    let (fresh, transient) = plan_regions(ctx, order, pos, live);
    // as for a put: only a plan of the whole graph as keyed (no node evaluated concurrently)
    if transient || order.iter().any(Array::is_evaluated) {
        return Ok(());
    }
    let same = |a: &Option<Arc<RegionSpec>>, b: &Option<Arc<RegionSpec>>| match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => (&a.name, &a.key, &a.members, &a.write, &a.share, &a.ext_refs, a.head, &a.layout) == (&b.name, &b.key, &b.members, &b.write, &b.share, &b.ext_refs, b.head, &b.layout),
        _ => false,
    };
    if fresh.len() != cached.len() || !fresh.iter().zip(cached.iter()).all(|(a, b)| same(a, b)) {
        return Err(kernels::metal::Error::Internal("plan cache: a cached plan differs from a fresh plan of the same key".into()));
    }
    LOCAL.with(|c| c.set((c.get().0, c.get().1, c.get().2 + 1)));
    Ok(())
}

/// A planned region, independent of the particular nodes: positions of its members in the
/// evaluation order, its pipeline, write mask, externals as (member, input) references, head
/// and layout bytes. Determined entirely by the graph's structure (see `liveness`), so it is
/// reused across evals of structurally identical graphs.
pub(super) struct RegionSpec {
    /// the generated kernel's name (its structural key's hash; compared by `verify_hit`)
    #[cfg_attr(not(debug_assertions), allow(dead_code))]
    pub name: String,
    /// its full structural key (the kernel's identity)
    #[cfg_attr(not(any(debug_assertions, test)), allow(dead_code))]
    pub key: Vec<u8>,
    pub members: Vec<usize>,
    pub pso: Arc<kernels::metal::ComputePipeline>,
    /// members the kernel writes
    pub write: Vec<bool>,
    /// alias-view members that share the written output of an earlier member (no copy)
    pub share: Vec<Option<usize>>,
    pub ext_refs: Vec<(usize, usize)>,
    pub head: Option<(usize, crate::fuse::HeadKind)>,
    pub layout: Vec<u8>,
}

/// A region spec bound to this eval's nodes.
pub(super) struct RegionRun {
    pub spec: Arc<RegionSpec>,
    pub members: Vec<Array>,
    /// each member's primitive at instantiation (dispatch never reads a member's state)
    pub prims: Vec<Prim>,
    pub externals: Vec<Array>,
    pub head_inputs: Vec<Array>,
}
pub(super) type ReadyRegion = RegionRun;

/// Plan regions and build their kernels. Returns the specs (None: runs per node) and
/// whether any fallback was transient (members evaluated concurrently), which must not be
/// cached.
fn plan_regions(ctx: &kernels::Context, order: &[Array], pos: &super::order::Positions, live: &Liveness) -> (Vec<Option<Arc<RegionSpec>>>, bool) {
    // a matvec head whose kernel with a prologue cannot run (its pipeline allows too few
    // threads, or broke the dispatch contract) is planned again without the prologue, so the
    // prologue's members still fuse among themselves: decided by the pipelines' reported
    // limits only (deterministic), and at most once per head
    let mut no_prologue: Vec<usize> = vec![];
    loop {
        let (specs, transient, mut retry) = plan_once(ctx, order, pos, live, &no_prologue);
        // only heads not excluded yet: `no_prologue` grows on every pass and holds order
        // indices, so this ends after at most order.len() passes (each a pure function of it)
        retry.sort_unstable();
        retry.dedup();
        retry.retain(|h| !no_prologue.contains(h));
        if retry.is_empty() {
            return (specs, transient);
        }
        no_prologue.extend(retry);
    }
}

/// The matvec head (order index) of a region with a prologue: a matvec head after the
/// region's first member (the members before a head are its prologue).
fn matvec_prologue_head(head: Option<(usize, crate::fuse::HeadKind)>, members: &[usize]) -> Option<usize> {
    use crate::fuse::HeadKind::{Matvec1, Matvec4, SegMatvec1, SegMatvec4};
    match head {
        Some((j, Matvec1 | Matvec4 | SegMatvec1 | SegMatvec4)) if j > 0 => members.get(j).copied(),
        _ => None,
    }
}

/// One planning pass (`plan_regions`): the specs, whether a fallback was transient, and the
/// matvec heads (order indices) whose region with a prologue cannot run.
fn plan_once(ctx: &kernels::Context, order: &[Array], pos: &super::order::Positions, live: &Liveness, no_prologue: &[usize]) -> (Vec<Option<Arc<RegionSpec>>>, bool, Vec<usize>) {
    let (users, keep) = (&live.users[..], &live.keep[..]);
    let plan = crate::fuse::plan(order, pos, users, keep, &live.roles, no_prologue);
    timeline::mark("fuse_plan");
    let mut transient = false;
    let mut sources = vec![];
    let mut planned = vec![];
    // matvec heads whose region with a prologue cannot run (re-planned without the prologue)
    let mut retry = vec![];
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
        // a name held by another key (a collision) generates no source: its status below
        match crate::fuse::codegen(&members, &write, |n, k| Ok(ctx.generated_lookup(n, k).unwrap_or(true))) {
            Ok(g) => {
                // in the order every pass checks them, whatever earlier evals compiled or marked:
                // the layout, then the kernel's failure mark (the decision of the pass that
                // first failed it), then the pipeline below
                let layout = match region_layout(&members, &g) {
                    Ok(l) => l,
                    Err(_) => {
                        planned.push(None);
                        continue;
                    }
                };
                if ctx.generated_failed(&g.name, &g.key) {
                    if let Some(h) = matvec_prologue_head(g.head, &r.members) {
                        retry.push(h);
                    }
                    planned.push(None);
                    continue;
                }
                if let Some(src) = g.source {
                    sources.push((g.name.clone(), g.key.clone(), src));
                }
                planned.push(Some((g.name, g.key, r.members.clone(), write, share, g.ext_refs, g.head, layout)));
            }
            Err(_) => {
                // a member committed concurrently, or a hash collision: run per node, and do
                // not cache the fallback
                transient = true;
                planned.push(None);
            }
        }
    }
    timeline::mark("codegen");
    #[cfg(test)]
    super::region_tests::before_compile();
    if !sources.is_empty() && ctx.compile_generated(&sources).is_err() {
        // the environment is unhealthy (`generated_last_error` has the first error since the
        // last clear): nothing is marked, and these regions run per node until it recovers.
        // This eval's plan is not cached (the failure moved the context's epoch); the next
        // eval's per-node plan, at the new epoch, is. It recovers by `generated_tick` (retried
        // every ENV_RETRY_EVALS evals) or clear_kernel_cache. Isolated `Failed` marks persist.
        timeline::mark("compile_error");
    }
    // hold each pipeline now: a concurrent clear_kernel_cache cannot pull it from under us
    let specs = planned
        .into_iter()
        .map(|p| {
            let (name, key, members, write, share, ext_refs, head, layout) = p?;
            // fetched by the full key: a name another key holds (a collision) is never that kernel
            let cannot_run = match ctx.generated_status(&name, &key) {
                kernels::GeneratedStatus::Ready(pso) if matmul::head_fits(head, &pso) => {
                    return Some(Arc::new(RegionSpec { name, key, members, pso, write, share, ext_refs, head, layout }));
                }
                // too few threads, or an isolated failure (permanent): re-planned or per node
                kernels::GeneratedStatus::Ready(_) | kernels::GeneratedStatus::Failed => true,
                // deterministic (the graph, the source, the environment's health): per node, and
                // the plan may be cached
                kernels::GeneratedStatus::Collision | kernels::GeneratedStatus::Unhealthy => false,
                kernels::GeneratedStatus::Missing => {
                    // removed by a concurrent clear_kernel_cache: per node this time only
                    transient = true;
                    false
                }
            };
            if cannot_run && let Some(h) = matvec_prologue_head(head, &members) {
                retry.push(h);
            }
            None
        })
        .collect();
    (specs, transient, retry)
}

/// A region's layout bytes (`fuse::layout`).
fn region_layout(members: &[Array], g: &crate::fuse::Generated) -> crate::Result<Vec<u8>> {
    #[cfg(test)]
    if super::region_tests::LAYOUT_FAILS_WITH_PROLOGUE.with(std::cell::Cell::get) && g.head.is_some_and(|(j, _)| j > 0) {
        return Err(crate::Error::Internal("test: layout refused".into()));
    }
    crate::fuse::layout(members[0].size(), &g.classes, &g.externals, &g.ext_class)
}

/// Structural plan cache: full key -> region specs, keyed per `kernels::Context` and its epoch
/// (the key's last two words), bounded (cleared when full), and dropped by `clear_kernel_cache`.
/// Plans that can never hit again are evicted: a context's plans when it drops (`evict_context`),
/// and its strictly older epochs (and any dropped context's left over) by its next put.
pub(super) type PlanSpecs = Arc<Vec<Option<Arc<RegionSpec>>>>;
/// A cached plan: (full key, specs, owner: (context id, epoch)).
type PlanEntry = (Vec<u64>, PlanSpecs, Option<(u64, u64)>);
/// Hash of the full key -> the entries with that hash.
type PlanMap = HashMap<u64, Vec<PlanEntry>>;
pub(super) static PLAN_CACHE: std::sync::Mutex<Option<PlanMap>> = std::sync::Mutex::new(None);
pub(super) const PLAN_CACHE_MAX: usize = 64;
/// Total key words kept (8 bytes each): graphs whose structure keeps changing (e.g. decode with
/// a growing KV length) never hit, so their keys must not accumulate.
pub(super) const PLAN_CACHE_MAX_WORDS: usize = 1 << 20;
/// Bumped by every clear: a plan built before a clear is never stored after it.
pub(super) static PLAN_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Times the cache was emptied because it was full (other threads' plans stay storable).
static PLAN_FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PLAN_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PLAN_MISSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn key_hash(key: &[u64]) -> u64 {
    key.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| (h.rotate_left(5) ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

pub(super) fn plan_cache_get(key: &[u64]) -> Option<PlanSpecs> {
    let guard = PLAN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    // (no early return: an absent cache or bucket is a miss and is counted as one)
    let hit = guard.as_ref().and_then(|m| m.get(&key_hash(key))).and_then(|b| b.iter().find(|(k, ..)| k.as_slice() == key)).map(|(_, v, _)| v.clone());
    let counter = if hit.is_some() { &PLAN_HITS } else { &PLAN_MISSES };
    counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let (h, m) = (usize::from(hit.is_some()), usize::from(hit.is_none()));
    LOCAL.with(|c| c.set((c.get().0 + h, c.get().1 + m, c.get().2)));
    hit
}

/// Store `specs` under `key` (planned in cache generation `generation`). `owner`: the context
/// the plan was made on and its epoch then. Epochs only grow, so under the lock: a plan whose
/// context moved to a newer epoch (or whose newer plans are already cached) is not stored, and
/// only strictly older epochs of the context, and plans of dropped contexts, are evicted. What is
/// evicted is dropped after the lock is released.
pub(super) fn plan_cache_put(key: Vec<u64>, specs: PlanSpecs, generation: u64, owner: Option<(&kernels::Context, u64)>) {
    if key.len() > PLAN_CACHE_MAX_WORDS / 4 {
        return; // too large to be worth keeping
    }
    // a dropped context's plans (holding its pipelines) go when it drops
    kernels::on_context_drop(evict_context);
    let mut evicted: Vec<PlanEntry> = vec![];
    {
        let mut guard = PLAN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if PLAN_GENERATION.load(std::sync::atomic::Ordering::Acquire) != generation {
            return; // cleared since this plan was built
        }
        let owner = owner.map(|(ctx, epoch)| (ctx.id(), epoch, ctx.generated_epoch()));
        if owner.is_some_and(|(_, epoch, now)| now != epoch) {
            return; // the context moved on during planning: a plan of a later state
        }
        let map = guard.get_or_insert_with(HashMap::new);
        let newer = |o: &Option<(u64, u64)>| owner.is_some_and(|(id, epoch, _)| o.is_some_and(|(i, e)| i == id && e > epoch));
        if map.values().flatten().any(|(_, _, o)| newer(o)) {
            return;
        }
        let dead = |o: &Option<(u64, u64)>| o.is_some_and(|(i, e)| !kernels::context_alive(i) || owner.is_some_and(|(id, epoch, _)| i == id && e < epoch));
        for bucket in map.values_mut() {
            let (gone, kept): (Vec<_>, Vec<_>) = std::mem::take(bucket).into_iter().partition(|(_, _, o)| dead(o));
            *bucket = kept;
            evicted.extend(gone);
        }
        map.retain(|_, b| !b.is_empty());
        let (entries, words) = map.values().flatten().fold((0, 0), |(n, w), (k, ..)| (n + 1, w + k.len()));
        if entries >= PLAN_CACHE_MAX || words + key.len() > PLAN_CACHE_MAX_WORDS {
            evicted.extend(std::mem::take(map).into_values().flatten());
            PLAN_FULL.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        let bucket = map.entry(key_hash(&key)).or_default();
        if !bucket.iter().any(|(k, ..)| *k == key) {
            bucket.push((key, specs, owner.map(|(id, epoch, _)| (id, epoch))));
        }
    }
    drop(evicted);
}

/// Drop the plans of context `id` (it is being dropped): they hold its pipelines and can never
/// hit again. Dropped after the lock is released.
fn evict_context(id: u64) {
    let mut evicted = vec![];
    {
        let mut guard = PLAN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = guard.as_mut() {
            for bucket in map.values_mut() {
                let (gone, kept): (Vec<_>, Vec<_>) = std::mem::take(bucket).into_iter().partition(|(_, _, o)| o.is_some_and(|(i, _)| i == id));
                *bucket = kept;
                evicted.extend(gone);
            }
            map.retain(|_, b| !b.is_empty());
        }
    }
    drop(evicted);
}

/// Drop every cached plan (and with it the pipelines they hold). Returns the cache's new epoch
/// (`plan_epoch`): while it is unchanged, every plan stored since is still cached.
pub(crate) fn clear_plan_cache() -> (u64, u64) {
    let mut guard = PLAN_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    PLAN_GENERATION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    let epoch = plan_epoch();
    let dropped = guard.take();
    drop(guard);
    drop(dropped);
    epoch
}

/// The plan cache's epoch: (clears, emptyings because full). While it is unchanged, every
/// plan stored since it was read is still cached.
pub(super) fn plan_epoch() -> (u64, u64) {
    use std::sync::atomic::Ordering::Acquire;
    (PLAN_GENERATION.load(Acquire), PLAN_FULL.load(Acquire))
}

/// Plan-cache (hits, misses, entries).
pub fn plan_cache_stats() -> (usize, usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let entries = PLAN_CACHE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |m| m.values().map(Vec::len).sum());
    (PLAN_HITS.load(Relaxed), PLAN_MISSES.load(Relaxed), entries)
}

