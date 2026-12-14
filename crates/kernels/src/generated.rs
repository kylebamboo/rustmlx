//! Generated (fused) kernels: the context's cache of region kernels and the environment's
//! health.
//!
//! Invariant: whether a region is fused depends only on the graph, the generator source and
//! options, and the environment's health (itself a function of the evaluations counted below,
//! never of wall-clock time), never on evaluation order, threads or which kernels were compiled
//! together. State: one [`CacheEntry`] per kernel name, either a ready kernel or an isolated
//! failure (the only permanent negative state), and one [`Environment`]. Rules:
//!
//! 1. **No permanent mark without isolation.** A key is marked `Failed` only when it fails on
//!    its own while the base library ([`generated_source`] alone) builds in the same attempt:
//!    as a singleton library found by bisection (rule 4), or, its library built, when its
//!    function or pipeline cannot be made; a pipeline that breaks the dispatch contract is the
//!    kernel's own (marked). `Failed` marks persist across `clear_generated` (they follow from
//!    the source); `reset_generated_failures` (hidden, tests) drops them.
//! 2. **Collision.** A kernel is its full key (its name is a hash of it). A name held by
//!    another key, or a second key for one name within a batch: the first key keeps the name,
//!    the other's region runs per node; nothing is marked. ([`GeneratedStatus::Collision`]:
//!    deterministic, so a plan may keep it.)
//! 3. **Environmental failure.** The bit-exact options rejected, or the base library failing:
//!    the environment becomes `Unhealthy { cause }` for this generator source and options, no
//!    kernel is marked or unmarked, and every compile under them is refused at once.
//!    **Recovery:** every [`ENV_RETRY_EVALS`] evaluations since it became unhealthy (counted
//!    by `generated_tick`, one per fused evaluation), one base-library compile is tried:
//!    healthy again resumes fusion (`generated_tick` reports it), still failing restarts the
//!    count. `clear_generated`, or a change of the source or options, makes it healthy at once.
//! 4. **Bisection.** A batch library that does not build is split in halves and each compiled
//!    again, down to the singletons at fault: about 2 log2 n libraries per fault.
//! 5. **Atomic writes.** Under one lock, an entry is inserted only if its name is free (never
//!    over another key's entry), a `Failed` entry only after the isolation check; and a compile
//!    records nothing (entries, environment, error) if `clear_generated` ran since it started.
//! 6. **Diagnostics.** `generated_last_error` is the cause of the first failure since the last
//!    `clear_generated` (a later one does not replace it); `clear_generated` drops ready
//!    kernels, the environment's state and the last error.

use super::{Context, THREADGROUP, generated_source};
use metal::*;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, OnceLock};

/// Evaluations between recovery attempts of an unhealthy environment (rule 3): one base-library
/// compile per 256 fused evaluations at most (a decode token is one evaluation), so a failing
/// compiler costs nothing measurable, and a recovered one resumes within 256 tokens.
pub const ENV_RETRY_EVALS: u64 = 256;

/// One kernel to build: (name, full structural key, source).
type Source = (String, Vec<u8>, String);

/// A cached kernel, for its full structural key.
pub enum CacheEntry {
    Ready(Arc<ComputePipeline>),
    /// isolated (rule 1): fails on its own in a healthy environment
    Failed { cause: String },
}

/// The process-wide state of the generated-kernel environment (rule 3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Environment {
    Healthy,
    /// for the generator source and options hashed in `of`; `evals` counted since
    Unhealthy { of: u64, cause: String, evals: u64 },
}

/// What a kernel (name, key) is now (`generated_status`).
pub enum GeneratedStatus {
    Ready(Arc<ComputePipeline>),
    /// an isolated failure (rule 1)
    Failed,
    /// the name is held by another key (rule 2)
    Collision,
    /// not compiled: the environment is unhealthy (rule 3)
    Unhealthy,
    /// not compiled (e.g. cleared since)
    Missing,
}

/// A test hook run after each generated library compile, before its result is recorded.
type BuildHook = Arc<dyn Fn(&Context) + Send + Sync>;

/// The generated-kernel state, under one lock.
pub(crate) struct Generated {
    /// name -> (full structural key, entry)
    entries: HashMap<String, (Vec<u8>, CacheEntry)>,
    env: Environment,
    last_error: Option<String>,
    /// bumped by `clear_generated`: a compile started before records nothing (rule 5)
    clears: u64,
    /// base source override and its hash (`set_generated_base`: tests inject a failure)
    base: Option<(String, u64)>,
    /// libraries compiled for generated kernels (statistics)
    libraries: usize,
    hook: Option<BuildHook>,
    /// every library compile fails (`set_generated_fault`: tests inject a compiler failure)
    fault: bool,
    /// bumped whenever what planning reads of this context may change (`generated_epoch`)
    epoch: u64,
}

impl Default for Generated {
    fn default() -> Self {
        Generated { entries: HashMap::new(), env: Environment::Healthy, last_error: None, clears: 0, base: None, libraries: 0, hook: None, fault: false, epoch: 0 }
    }
}

/// Statistics of the generated-kernel cache.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GeneratedStats {
    pub hits: usize,
    pub misses: usize,
    /// ready kernels
    pub entries: usize,
    /// libraries compiled for generated kernels
    pub libraries: usize,
}

/// The bit-exact options' identity: the generator is keyed by its base source and these.
const OPTIONS: &str = "bit_exact";

fn fnv(s: &str) -> u64 {
    s.bytes().chain(OPTIONS.bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// The generator's base source and its hash (computed once).
fn default_base() -> &'static (String, u64) {
    static BASE: OnceLock<(String, u64)> = OnceLock::new();
    BASE.get_or_init(|| {
        let s = generated_source();
        let h = fnv(&s);
        (s, h)
    })
}

impl Generated {
    fn base(&self) -> (&str, u64) {
        let (s, h) = self.base.as_ref().unwrap_or_else(|| default_base());
        (s, *h)
    }

    fn note(&mut self, cause: String) {
        self.last_error.get_or_insert(cause);
    }

    /// Rule 5: insert `entry` for (`name`, `key`) only if the name is free.
    fn insert(&mut self, name: &str, key: &[u8], entry: CacheEntry) -> bool {
        match self.entries.entry(name.to_string()) {
            Entry::Vacant(v) => {
                v.insert((key.to_vec(), entry));
                true
            }
            Entry::Occupied(_) => false,
        }
    }

    fn unhealthy_for(&self, of: u64) -> bool {
        matches!(&self.env, Environment::Unhealthy { of: o, .. } if *o == of)
    }
}

impl Context {
    fn generated_state(&self) -> std::sync::MutexGuard<'_, Generated> {
        self.generated.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Look up kernel (`name`, `key`): `Ok(true)` if its entry exists (ready, or failed: see
    /// [`Context::generated_status`]), `Ok(false)` if the name is free. A name held by another
    /// key is a collision (rule 2): an `Internal` error, never that kernel. Counts ready hits.
    pub fn generated_lookup(&self, name: &str, key: &[u8]) -> Result<bool> {
        match self.generated_state().entries.get(name) {
            Some((k, e)) if k == key => {
                if matches!(e, CacheEntry::Ready(_)) {
                    self.generated_hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                Ok(true)
            }
            Some(_) => Err(Error::Internal(format!("generated kernel name collision: {name}"))),
            None => Ok(false),
        }
    }

    /// Whether kernel (`name`, `key`) is an isolated failure (rule 1): its regions run otherwise.
    pub fn generated_failed(&self, name: &str, key: &[u8]) -> bool {
        matches!(self.generated_status(name, key), GeneratedStatus::Failed)
    }

    /// What kernel (`name`, `key`) is now.
    pub fn generated_status(&self, name: &str, key: &[u8]) -> GeneratedStatus {
        let g = self.generated_state();
        match g.entries.get(name) {
            Some((k, CacheEntry::Ready(p))) if k == key => GeneratedStatus::Ready(p.clone()),
            Some((k, CacheEntry::Failed { .. })) if k == key => GeneratedStatus::Failed,
            Some(_) => GeneratedStatus::Collision,
            None if g.unhealthy_for(g.base().1) => GeneratedStatus::Unhealthy,
            None => GeneratedStatus::Missing,
        }
    }

    /// The ready kernel (`name`, `key`): an `Internal` error if it is not compiled, failed, or
    /// `name` is held by another key (a collision: never the other kernel).
    pub fn generated_pipeline(&self, name: &str, key: &[u8]) -> Result<Arc<ComputePipeline>> {
        match self.generated_status(name, key) {
            GeneratedStatus::Ready(p) => Ok(p),
            GeneratedStatus::Collision => Err(Error::Internal(format!("generated kernel name collision: {name}"))),
            _ => Err(Error::Internal(format!("generated kernel {name} not compiled"))),
        }
    }

    /// Mark kernels (name, key) failed with `cause`, as an isolated failure would be (tests;
    /// rule 5: only a free name).
    #[doc(hidden)]
    pub fn mark_generated_failed(&self, kernels: impl IntoIterator<Item = (String, Vec<u8>)>, cause: &str) {
        let mut g = self.generated_state();
        for (n, k) in kernels {
            g.insert(&n, &k, CacheEntry::Failed { cause: format!("{n}: {cause}") });
        }
        g.epoch += 1;
    }

    /// Drop every `Failed` mark (tests only: marks otherwise persist, rule 1).
    #[doc(hidden)]
    pub fn reset_generated_failures(&self) {
        let mut g = self.generated_state();
        g.entries.retain(|_, (_, e)| matches!(e, CacheEntry::Ready(_)));
        g.epoch += 1;
    }

    /// The cause of the first failure since the last `clear_generated` (rule 6), if any.
    pub fn generated_last_error(&self) -> Option<String> {
        self.generated_state().last_error.clone()
    }

    /// The environment's state (rule 3) for the current generator source and options.
    pub fn generated_environment(&self) -> Environment {
        let g = self.generated_state();
        if g.unhealthy_for(g.base().1) { g.env.clone() } else { Environment::Healthy }
    }

    /// Use `base` instead of [`generated_source`] as every generated library's base (tests
    /// inject an environmental failure with a base that does not build); `None` restores it.
    #[doc(hidden)]
    pub fn set_generated_base(&self, base: Option<String>) {
        let mut g = self.generated_state();
        g.base = base.map(|b| {
            let h = fnv(&b);
            (b, h)
        });
        g.epoch += 1;
    }

    /// Make every generated library compile fail (tests: a compiler failure without a change of
    /// the source).
    #[doc(hidden)]
    pub fn set_generated_fault(&self, fault: bool) {
        self.generated_state().fault = fault;
    }

    /// Run `hook` after each generated library compile, before its result is recorded (tests).
    #[doc(hidden)]
    pub fn set_generated_build_hook(&self, hook: Option<BuildHook>) {
        self.generated_state().hook = hook;
    }

    /// This context's identity (unique in the process): plans are cached per context.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// This context's epoch: plans are cached per (context, epoch) (rustmlx's plan cache), so a
    /// change of what planning reads of the context makes them miss. Bumped by exactly: the
    /// environment turning unhealthy (a failing compile) or healthy (a recovery in
    /// `generated_tick`), `clear_generated` (drops ready kernels, health and error),
    /// `set_generated_base` (another generator source), and the test-only
    /// `mark_generated_failed` / `reset_generated_failures`. An isolated `Failed` mark found by
    /// a compile does not bump it: it is permanent and follows from the source, so the plan made
    /// in that eval already reflects it and no earlier plan can hold that (never ready) kernel.
    pub fn generated_epoch(&self) -> u64 {
        self.generated_state().epoch
    }

    /// Count one fused evaluation (rule 3). While the environment is unhealthy, every
    /// [`ENV_RETRY_EVALS`]-th call tries one base-library compile; returns true when that makes
    /// it healthy again (fusion resumes: plans made meanwhile ran per node).
    pub fn generated_tick(&self) -> bool {
        let (base, of, clears) = {
            let mut g = self.generated_state();
            let of = g.base().1;
            match &mut g.env {
                Environment::Unhealthy { of: o, evals, .. } if *o == of => {
                    *evals += 1;
                    if *evals < ENV_RETRY_EVALS {
                        return false;
                    }
                    *evals = 0;
                }
                _ => return false,
            }
            // (the base source is copied only for a retry)
            (g.base().0.to_string(), of, g.clears)
        };
        let healthy = CompileOptions::bit_exact().is_ok_and(|o| self.library(&[], &base, &o).is_ok());
        let mut g = self.generated_state();
        if healthy && g.clears == clears && g.unhealthy_for(of) {
            g.env = Environment::Healthy;
            g.epoch += 1;
            return true;
        }
        false
    }

    /// Compile generated kernels `(name, key, source)` whose names are free (the base source plus
    /// each kernel's, across up to 4 parallel chunk libraries for batches of `>= 8` kernels;
    /// bit-exact options), following the module rules. An error means the environment is unhealthy
    /// (rule 3): nothing is marked and those regions run per node.
    pub fn compile_generated(&self, kernels: &[Source]) -> Result<()> {
        let (todo, base, of, clears) = {
            let g = self.generated_state();
            let (base, of) = g.base();
            if let Environment::Unhealthy { cause, .. } = &g.env
                && g.unhealthy_for(of)
            {
                return Err(Error::Internal(format!("generated kernels: environment unhealthy ({cause})")));
            }
            // rule 2: names already held, and later keys of a name in this batch, are skipped
            let mut seen: Vec<&str> = vec![];
            let mut todo: Vec<&Source> = vec![];
            for k in kernels {
                if !g.entries.contains_key(&k.0) && !seen.contains(&k.0.as_str()) {
                    seen.push(&k.0);
                    todo.push(k);
                }
            }
            (todo, base.to_string(), of, g.clears)
        };
        if todo.is_empty() {
            return Ok(());
        }
        let at = Attempt { base: &base, of, clears };
        let opts = CompileOptions::bit_exact().map_err(|e| self.unhealthy(&at, format!("bit-exact compile options: {e}")))?;
        self.build(&todo, &at, &opts)
    }

    /// Build `kernels` in parallel libraries across worker threads when `todo.len() >= 8` and no
    /// test hook/fault is active, or in one library otherwise; bisect a failed batch (rule 4);
    /// check a failed singleton against the base library in the same attempt (rule 1, or rule 3).
    fn build(&self, kernels: &[&Source], at: &Attempt, opts: &CompileOptions) -> Result<()> {
        let can_parallel = kernels.len() >= 8 && {
            let g = self.generated_state();
            !g.fault && g.hook.is_none() && g.base.is_none()
        };
        if can_parallel {
            let workers = std::thread::available_parallelism().map_or(1, |p| p.get()).clamp(1, 4).min(kernels.len() / 4);
            if workers > 1 {
                let chunk_sz = kernels.len().div_ceil(workers);
                type ChunkBuild<'a> = (&'a [&'a Source], Result<Vec<Result<ComputePipeline>>>);
                let built: Vec<ChunkBuild<'_>> = std::thread::scope(|s| {
                    let handles: Vec<_> = kernels
                        .chunks(chunk_sz)
                        .map(|chunk| {
                            let base_src = at.base;
                            s.spawn(move || {
                                let thread_opts = CompileOptions::bit_exact()?;
                                let lib = self.library(chunk, base_src, &thread_opts)?;
                                let psos = chunk
                                    .iter()
                                    .map(|(name, _, _)| lib.function(name).and_then(|f| self.device.new_compute_pipeline(&f)))
                                    .collect::<Vec<_>>();
                                Ok(psos)
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .zip(kernels.chunks(chunk_sz))
                        .map(|(h, chunk)| {
                            let res = h.join().unwrap_or_else(|_| Err(Error::Internal("shader compile worker panicked".into())));
                            (chunk, res)
                        })
                        .collect()
                });
                for (chunk, res) in built {
                    match res {
                        Ok(psos) => {
                            for (k, pso) in chunk.iter().zip(psos) {
                                self.store_built(pso, k, at, opts)?;
                            }
                        }
                        Err(e) if chunk.len() == 1 => self.isolate(chunk[0], format!("{e}"), at, opts)?,
                        Err(_) => {
                            let (a, b) = chunk.split_at(chunk.len() / 2);
                            self.build_serial(a, at, opts)?;
                            self.build_serial(b, at, opts)?;
                        }
                    }
                }
                return Ok(());
            }
        }
        self.build_serial(kernels, at, opts)
    }

    fn build_serial(&self, kernels: &[&Source], at: &Attempt, opts: &CompileOptions) -> Result<()> {
        match self.library(kernels, at.base, opts) {
            Ok(lib) => {
                for k in kernels {
                    self.store(&lib, k, at, opts)?;
                }
                Ok(())
            }
            Err(e) if kernels.len() == 1 => self.isolate(kernels[0], format!("{e}"), at, opts),
            Err(_) => {
                let (a, b) = kernels.split_at(kernels.len() / 2);
                self.build_serial(a, at, opts)?;
                self.build_serial(b, at, opts)
            }
        }
    }

    /// Rule 1: `k` failed on its own; mark it if the base library builds now, else the
    /// environment is unhealthy (rule 3).
    fn isolate(&self, k: &Source, why: String, at: &Attempt, opts: &CompileOptions) -> Result<()> {
        match self.library(&[], at.base, opts) {
            Ok(_) => {
                let (name, key, _) = k;
                let mut g = self.generated_state();
                let cause = format!("{name}: {why}");
                if g.clears == at.clears && g.insert(name, key, CacheEntry::Failed { cause: cause.clone() }) {
                    g.note(cause);
                }
                Ok(())
            }
            Err(b) => Err(self.unhealthy(at, format!("base library: {b} (after {why})"))),
        }
    }

    fn library(&self, kernels: &[&Source], base: &str, opts: &CompileOptions) -> Result<Library> {
        let mut src = base.to_string();
        for (_, _, k) in kernels {
            src.push('\n');
            src.push_str(k);
        }
        let (fault, hook) = {
            let mut g = self.generated_state();
            g.libraries += 1;
            (g.fault, g.hook.clone())
        };
        let lib = if fault { Err(Error::Internal("injected compiler failure".into())) } else { self.device.new_library_with_source(&src, opts) };
        if let Some(h) = hook {
            h(self);
        }
        lib
    }

    /// Rule 3: the environment is unhealthy (no kernel marked), unless a clear ran since the
    /// attempt started (rule 5); its error.
    fn unhealthy(&self, at: &Attempt, cause: String) -> Error {
        let mut g = self.generated_state();
        if g.clears == at.clears {
            g.env = Environment::Unhealthy { of: at.of, cause: cause.clone(), evals: 0 };
            g.epoch += 1;
            g.note(cause.clone());
        }
        Error::Internal(format!("generated kernels: environment unhealthy ({cause})"))
    }

    /// Make `k`'s pipeline from its built library and store it; or mark it failed when its
    /// function or pipeline cannot be made and the base library still builds (rule 1), or its
    /// pipeline breaks the dispatch contract. Only a free name is written (rule 5).
    fn store(&self, lib: &Library, k: &Source, at: &Attempt, opts: &CompileOptions) -> Result<()> {
        let pso = lib.function(&k.0).and_then(|f| self.device.new_compute_pipeline(&f));
        self.store_built(pso, k, at, opts)
    }

    fn store_built(&self, pso: Result<ComputePipeline>, k: &Source, at: &Attempt, opts: &CompileOptions) -> Result<()> {
        let (name, key, _) = k;
        let entry = match pso {
            Ok(p) if p.thread_execution_width() == 32 && p.max_total_threads_per_threadgroup() >= THREADGROUP => CacheEntry::Ready(Arc::new(p)),
            Ok(_) => CacheEntry::Failed { cause: format!("{name}: generated pipeline violates the dispatch contract") },
            Err(e) => return self.isolate(k, format!("{e}"), at, opts),
        };
        let mut g = self.generated_state();
        if g.clears != at.clears {
            return Ok(());
        }
        let cause = match &entry {
            CacheEntry::Failed { cause } => Some(cause.clone()),
            CacheEntry::Ready(_) => None,
        };
        if g.insert(name, key, entry) {
            match cause {
                Some(c) => g.note(c),
                None => {
                    self.generated_misses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        Ok(())
    }

    /// Drop every ready generated kernel (built-in pipelines stay), the environment's state
    /// and the last error (rule 6); compiles in flight record nothing (rule 5). `Failed` marks
    /// stay (rule 1). Later evals recompile as needed.
    pub fn clear_generated(&self) {
        let dropped: Vec<(String, (Vec<u8>, CacheEntry))> = {
            let mut g = self.generated_state();
            g.env = Environment::Healthy;
            g.last_error = None;
            g.clears += 1;
            g.epoch += 1;
            let (ready, failed) = std::mem::take(&mut g.entries).into_iter().partition(|(_, (_, e))| matches!(e, CacheEntry::Ready(_)));
            g.entries = failed;
            ready.into_iter().collect()
        };
        drop(dropped);
    }

    pub fn generated_stats(&self) -> GeneratedStats {
        use std::sync::atomic::Ordering::Relaxed;
        let g = self.generated_state();
        let entries = g.entries.values().filter(|(_, e)| matches!(e, CacheEntry::Ready(_))).count();
        GeneratedStats { hits: self.generated_hits.load(Relaxed), misses: self.generated_misses.load(Relaxed), entries, libraries: g.libraries }
    }
}

/// One compile attempt: its base source, that source's hash, and the clear epoch it started in.
struct Attempt<'a> {
    base: &'a str,
    of: u64,
    clears: u64,
}
