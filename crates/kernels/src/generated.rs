//! Generated (fused) kernels: the context's cache of region kernels and the environment's
//! health.
//!
//! Invariant: whether a region is fused depends only on the graph, the generator source and
//! options, and the environment's health, never on evaluation order, threads, timing or which
//! kernels were compiled together. State: one [`CacheEntry`] per kernel name, either a ready
//! kernel or an isolated failure (the only permanent negative state), and one process-wide
//! [`Environment`]. Rules:
//!
//! 1. **No permanent mark without isolation.** A key is marked `Failed` only when bisection
//!    (rule 4) shows it failing as a singleton while the base library ([`generated_source`]
//!    alone, a trivial library) builds in the same attempt; or when its library builds but it
//!    has no function of its name, no pipeline, or a pipeline that breaks the dispatch contract.
//! 2. **Collision.** A kernel is its full key (its name is a hash of it). A name held by
//!    another key, or a second key for one name within a batch: the first key keeps the name,
//!    the other is skipped and its region runs per node for that eval (the lookup by name and
//!    key fails); nothing is marked.
//! 3. **Environmental failure.** The bit-exact options rejected, or the base library failing:
//!    the environment becomes `Unhealthy { cause }` for this generator source and options,
//!    no kernel is marked or unmarked, and every compile under them is refused at once (regions
//!    run per node, nothing recompiled per eval) until `clear_generated` or a change of the
//!    source or options. No time or count enters it.
//! 4. **Bisection.** A batch library that does not build is split in halves and each compiled
//!    again, down to the singletons at fault: about 2 log2 n libraries per fault.
//! 5. **Atomic writes.** Under one lock, an entry is inserted only if its name is free: never
//!    over another key's entry; a `Failed` entry only after the isolation check.
//! 6. **Diagnostics.** `generated_last_error` keeps the cause of the first failure since the
//!    last `clear_generated` (a later mark does not replace it); `clear_generated` drops ready
//!    kernels, the environment's state and the last error (isolated failures stay: they follow
//!    from the source).

use super::{Context, THREADGROUP, generated_source};
use metal::*;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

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
    /// for the generator source and options hashed in `of`
    Unhealthy { of: u64, cause: String },
}

/// The generated-kernel state, under one lock.
pub(crate) struct Generated {
    /// name -> (full structural key, entry)
    entries: HashMap<String, (Vec<u8>, CacheEntry)>,
    env: Environment,
    last_error: Option<String>,
    /// base source override (`set_generated_base`: tests inject an environmental failure)
    base: Option<String>,
    /// libraries compiled for generated kernels (statistics)
    libraries: usize,
}

impl Default for Generated {
    fn default() -> Self {
        Generated { entries: HashMap::new(), env: Environment::Healthy, last_error: None, base: None, libraries: 0 }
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

impl Generated {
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
}

impl Context {
    fn generated_state(&self) -> std::sync::MutexGuard<'_, Generated> {
        self.generated.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Look up kernel (`name`, `key`): `Ok(true)` if its entry exists (ready, or failed: see
    /// [`Context::generated_failed`]), `Ok(false)` if the name is free. A name held by another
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
        matches!(self.generated_state().entries.get(name), Some((k, CacheEntry::Failed { .. })) if k == key)
    }

    /// Mark kernels (name, key) failed with `cause`, as an isolated failure would be (tests;
    /// rule 5: only a free name).
    #[doc(hidden)]
    pub fn mark_generated_failed(&self, kernels: impl IntoIterator<Item = (String, Vec<u8>)>, cause: &str) {
        let mut g = self.generated_state();
        for (n, k) in kernels {
            g.insert(&n, &k, CacheEntry::Failed { cause: format!("{n}: {cause}") });
        }
    }

    /// The cause of the first failure since the last `clear_generated` (rule 6), if any.
    pub fn generated_last_error(&self) -> Option<String> {
        self.generated_state().last_error.clone()
    }

    /// The environment's state (rule 3) for the current generator source and options.
    pub fn generated_environment(&self) -> Environment {
        let g = self.generated_state();
        let base = g.base.clone().unwrap_or_else(generated_source);
        match &g.env {
            Environment::Unhealthy { of, .. } if *of == fnv(&base) => g.env.clone(),
            _ => Environment::Healthy,
        }
    }

    /// Use `base` instead of [`generated_source`] as every generated library's base (tests
    /// inject an environmental failure with a base that does not build); `None` restores it.
    #[doc(hidden)]
    pub fn set_generated_base(&self, base: Option<String>) {
        self.generated_state().base = base;
    }

    /// Compile generated kernels `(name, key, source)` whose names are free, in one library (the
    /// base source plus each kernel's; bit-exact options), following the module rules. An error
    /// means the environment is unhealthy (rule 3): nothing is marked and those regions run per
    /// node.
    pub fn compile_generated(&self, kernels: &[Source]) -> Result<()> {
        let (todo, base) = {
            let g = self.generated_state();
            let base = g.base.clone().unwrap_or_else(generated_source);
            if let Environment::Unhealthy { of, cause } = &g.env
                && *of == fnv(&base)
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
            (todo, base)
        };
        if todo.is_empty() {
            return Ok(());
        }
        let opts = CompileOptions::bit_exact().map_err(|e| self.unhealthy(&base, format!("bit-exact compile options: {e}")))?;
        self.build(&todo, &base, &opts)
    }

    /// Build `kernels` in one library; bisect a failed batch (rule 4); check a failed singleton
    /// against the base library in the same attempt (rule 1, or rule 3).
    fn build(&self, kernels: &[&Source], base: &str, opts: &CompileOptions) -> Result<()> {
        match self.library(kernels, base, opts) {
            Ok(lib) => {
                for k in kernels {
                    self.store(&lib, k);
                }
                Ok(())
            }
            Err(e) if kernels.len() == 1 => match self.library(&[], base, opts) {
                Ok(_) => {
                    let (name, key, _) = kernels[0];
                    let mut g = self.generated_state();
                    let cause = format!("{name}: {e}");
                    if g.insert(name, key, CacheEntry::Failed { cause: cause.clone() }) {
                        g.note(cause);
                    }
                    Ok(())
                }
                Err(b) => Err(self.unhealthy(base, format!("base library: {b} (after {e})"))),
            },
            Err(_) => {
                let (a, b) = kernels.split_at(kernels.len() / 2);
                self.build(a, base, opts)?;
                self.build(b, base, opts)
            }
        }
    }

    fn library(&self, kernels: &[&Source], base: &str, opts: &CompileOptions) -> Result<Library> {
        let mut src = base.to_string();
        for (_, _, k) in kernels {
            src.push('\n');
            src.push_str(k);
        }
        self.generated_state().libraries += 1;
        self.device.new_library_with_source(&src, opts)
    }

    /// Rule 3: the environment is unhealthy for `base` (no kernel marked); its error.
    fn unhealthy(&self, base: &str, cause: String) -> Error {
        let mut g = self.generated_state();
        g.env = Environment::Unhealthy { of: fnv(base), cause: cause.clone() };
        g.note(cause.clone());
        Error::Internal(format!("generated kernels: environment unhealthy ({cause})"))
    }

    /// Make `k`'s pipeline from its built library and store it, or mark it failed (rule 1: the
    /// library built, so the fault is the kernel's own). Only a free name is written (rule 5).
    fn store(&self, lib: &Library, k: &Source) {
        let (name, key, _) = k;
        let made = lib.function(name).and_then(|f| self.device.new_compute_pipeline(&f));
        let mut g = self.generated_state();
        let entry = match made {
            Ok(p) if p.thread_execution_width() == 32 && p.max_total_threads_per_threadgroup() >= THREADGROUP => CacheEntry::Ready(Arc::new(p)),
            Ok(_) => CacheEntry::Failed { cause: format!("{name}: generated pipeline violates the dispatch contract") },
            Err(e) => CacheEntry::Failed { cause: format!("{name}: {e}") },
        };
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
    }

    /// The ready kernel (`name`, `key`): an `Internal` error if it is not compiled, failed, or
    /// `name` is held by another key (a collision: never the other kernel).
    pub fn generated_pipeline(&self, name: &str, key: &[u8]) -> Result<Arc<ComputePipeline>> {
        match self.generated_state().entries.get(name) {
            Some((k, CacheEntry::Ready(p))) if k == key => Ok(p.clone()),
            Some((k, _)) if k != key => Err(Error::Internal(format!("generated kernel name collision: {name}"))),
            _ => Err(Error::Internal(format!("generated kernel {name} not compiled"))),
        }
    }

    /// Drop every ready generated kernel (built-in pipelines stay), the environment's state
    /// and the last error (rule 6). Later evals recompile as needed.
    pub fn clear_generated(&self) {
        let dropped: Vec<(String, (Vec<u8>, CacheEntry))> = {
            let mut g = self.generated_state();
            g.env = Environment::Healthy;
            g.last_error = None;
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
