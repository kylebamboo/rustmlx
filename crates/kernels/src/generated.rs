//! Generated (fused) kernels: the context's cache of compiled region kernels and of the ones
//! that cannot be built.
//!
//! A kernel's identity is its full structural key; its name is a hash of the key. Every
//! lookup compares the key, so a name collision (two keys, one name) is an error and never
//! dispatches the other key's kernel.
//!
//! Whether a region is fused must be a pure function of the graph and the source, never of
//! evaluation order, threads or which kernels were compiled together. So a kernel is marked
//! failed only for a reason of its own: its source does not build in a library of its own,
//! it has no function of its name, its pipeline cannot be made or breaks the dispatch
//! contract. A batch library that fails is rebuilt kernel by kernel; a failure of the
//! environment (the base library or the compile options rejected) marks nothing and is
//! reported (`generated_last_error`). A stored kernel is never marked failed: storing and
//! marking happen under one lock.

use super::{Context, THREADGROUP, generated_source};
use metal::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// A cached generated kernel: its full structural key and its pipeline.
type Entry = (Vec<u8>, Arc<ComputePipeline>);

/// The generated-kernel state, under one lock.
#[derive(Default)]
pub(crate) struct Generated {
    /// name -> (full structural key, pipeline). Dropped only by `clear_generated`.
    stored: HashMap<String, Entry>,
    /// Kernels that cannot be built (module docs): their regions run otherwise, without
    /// retrying the compile on every eval. Never a stored name.
    failed: HashSet<String>,
    /// The last compile error, for diagnostics.
    last_error: Option<String>,
}

impl Generated {
    fn mark(&mut self, name: &str, why: String) {
        if !self.stored.contains_key(name) {
            self.failed.insert(name.to_string());
        }
        self.last_error = Some(why);
    }
}

/// Statistics of the generated-kernel cache.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GeneratedStats {
    pub hits: usize,
    pub misses: usize,
    pub entries: usize,
}

/// One kernel to build: (name, full structural key, source).
type Source = (String, Vec<u8>, String);

impl Context {
    fn generated_state(&self) -> std::sync::MutexGuard<'_, Generated> {
        self.generated.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Look up a generated kernel by `name` (a hash of `key`): `Ok(true)` if cached with this
    /// exact key, `Ok(false)` if absent. A cached entry with a different key is a hash
    /// collision: an `Internal` error, never a wrong kernel. Counts hits (misses are counted
    /// per kernel actually compiled, in `compile_generated`).
    pub fn generated_lookup(&self, name: &str, key: &[u8]) -> Result<bool> {
        match self.generated_state().stored.get(name) {
            Some((k, _)) if k == key => {
                self.generated_hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(true)
            }
            Some(_) => Err(Error::Internal(format!("generated kernel name collision: {name}"))),
            None => Ok(false),
        }
    }

    /// Whether `name` cannot be built (module docs): its regions run otherwise.
    pub fn generated_failed(&self, name: &str) -> bool {
        self.generated_state().failed.contains(name)
    }

    /// Mark kernels failed (never a stored one).
    pub fn mark_generated_failed(&self, names: impl IntoIterator<Item = String>) {
        let mut g = self.generated_state();
        for n in names {
            g.mark(&n, format!("{n}: marked failed"));
        }
    }

    /// The last error building a generated kernel (diagnostics), if any.
    pub fn generated_last_error(&self) -> Option<String> {
        self.generated_state().last_error.clone()
    }

    /// Compile generated kernels `(name, key, source)` not cached yet, in one library
    /// ([`generated_source`] plus each source; bit-exact options). Failures are per kernel
    /// (module docs): kernels of one name with different keys in the batch, and a kernel that
    /// fails on its own, are marked failed and the others kept; a batch library that does not
    /// build is rebuilt kernel by kernel. An error means the environment failed (nothing is
    /// marked; the next eval tries again).
    pub fn compile_generated(&self, kernels: &[Source]) -> Result<()> {
        let missing: Vec<&Source> = {
            let mut g = self.generated_state();
            let mut seen: HashMap<&str, &[u8]> = HashMap::new();
            let mut collided: Vec<&str> = vec![];
            let mut v: Vec<&Source> = vec![];
            for k in kernels {
                let (n, key, _) = k;
                // stored (under any key): a collision is the caller's to see, when it fetches
                // the pipeline with its key (`generated_pipeline`)
                if g.stored.contains_key(n) {
                    continue;
                }
                match seen.get(n.as_str()) {
                    Some(&other) if other != key.as_slice() => collided.push(n),
                    Some(_) => {}
                    None => {
                        seen.insert(n, key);
                        v.push(k);
                    }
                }
            }
            for n in &collided {
                g.mark(n, format!("generated kernel name collision: {n}"));
            }
            v.retain(|k| !collided.contains(&k.0.as_str()));
            v
        };
        if missing.is_empty() {
            return Ok(());
        }
        let opts = CompileOptions::bit_exact()?;
        match self.device.new_library_with_source(&batch_source(&missing), &opts) {
            Ok(lib) => {
                for k in missing {
                    self.store_generated(&lib, k);
                }
                Ok(())
            }
            Err(batch) => {
                // which kernel? each alone, after checking the environment builds at all
                if let Err(e) = self.device.new_library_with_source(&generated_source(), &opts) {
                    self.generated_state().last_error = Some(format!("generated kernels: {e} (batch: {batch})"));
                    return Err(e);
                }
                for k in missing {
                    match self.device.new_library_with_source(&batch_source(&[k]), &opts) {
                        Ok(lib) => self.store_generated(&lib, k),
                        Err(e) => self.generated_state().mark(&k.0, format!("{}: {e}", k.0)),
                    }
                }
                Ok(())
            }
        }
    }

    /// Make and store `k`'s pipeline from `lib`, or mark it failed (no function of its name,
    /// no pipeline, or the dispatch contract broken).
    fn store_generated(&self, lib: &Library, k: &Source) {
        let (name, key, _) = k;
        let made = lib.function(name).and_then(|f| self.device.new_compute_pipeline(&f));
        let mut g = self.generated_state();
        match made {
            Ok(p) if p.thread_execution_width() == 32 && p.max_total_threads_per_threadgroup() >= THREADGROUP => {
                g.failed.remove(name);
                g.stored.insert(name.clone(), (key.clone(), Arc::new(p)));
                self.generated_misses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(_) => g.mark(name, format!("{name}: generated pipeline violates the dispatch contract")),
            Err(e) => g.mark(name, format!("{name}: {e}")),
        }
    }

    /// The compiled generated kernel `name` with structural key `key`: an `Internal` error if
    /// it is not compiled or `name` holds another key (a collision: never the other kernel).
    pub fn generated_pipeline(&self, name: &str, key: &[u8]) -> Result<Arc<ComputePipeline>> {
        match self.generated_state().stored.get(name) {
            Some((k, p)) if k == key => Ok(p.clone()),
            Some(_) => Err(Error::Internal(format!("generated kernel name collision: {name}"))),
            None => Err(Error::Internal(format!("generated kernel {name} not compiled"))),
        }
    }

    /// Drop every generated kernel (built-in pipelines stay). Later evals recompile as needed.
    pub fn clear_generated(&self) {
        let dropped = std::mem::take(&mut self.generated_state().stored);
        drop(dropped);
    }

    pub fn generated_stats(&self) -> GeneratedStats {
        use std::sync::atomic::Ordering::Relaxed;
        GeneratedStats { hits: self.generated_hits.load(Relaxed), misses: self.generated_misses.load(Relaxed), entries: self.generated_state().stored.len() }
    }
}

/// One library's source: the helpers and templates generated kernels use (without the main
/// library's own instantiations), then each kernel's source.
fn batch_source(kernels: &[&Source]) -> String {
    let mut src = generated_source();
    for (_, _, k) in kernels {
        src.push('\n');
        src.push_str(k);
    }
    src
}
