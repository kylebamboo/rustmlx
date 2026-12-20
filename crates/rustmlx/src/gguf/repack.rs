//! Parallel repack of the small block-quantised tensors a GGUF decoder load collects.

use crate::{Device, Error, GgufWeight, Result};

/// A small block-quantised tensor waiting for [`repack_parallel`].
pub(super) struct PendingQuant<'a> {
    pub hf: String,
    pub fmt: crate::GgufFormat,
    pub shape: Vec<usize>,
    pub raw_slice: &'a [u8],
    pub owned_raw: Option<Vec<u8>>,
    /// the NVFP4 tensor scale (see [`Gguf::tensor_scale`])
    pub scales: Option<Vec<f32>>,
    /// the tensor and its byte range in the file, released once repacked
    pub release: Option<(&'a kernels::metal::ReadOnlyMap, usize, usize)>,
}

/// Repack `jobs` on up to 16 worker threads, releasing each tensor's file pages once its repack
/// succeeds; returns `(hf name, weight)` in job order.
pub(super) fn repack_parallel(jobs: Vec<PendingQuant<'_>>, dev: Device) -> Result<Vec<(String, GgufWeight)>> {
    let n_jobs = jobs.len();
    if n_jobs == 0 {
        return Ok(Vec::new());
    }
    let n_threads = std::thread::available_parallelism().map_or(1, |p| p.get()).clamp(1, 16).min(n_jobs);
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let res_slots: Vec<std::sync::Mutex<Option<Result<GgufWeight>>>> = (0..n_jobs).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            handles.push(s.spawn(|| loop {
                let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n_jobs {
                    break;
                }
                let job = &jobs[i];
                let raw = job.owned_raw.as_deref().unwrap_or(job.raw_slice);
                let r = match &job.scales {
                    Some(s) => GgufWeight::from_blocks_scaled_serial(raw, job.fmt, &job.shape, dev, s),
                    None => GgufWeight::from_blocks_serial(raw, job.fmt, &job.shape, dev),
                };
                if let (Ok(_), Some((m, off, len))) = (&r, job.release) {
                    m.release(off, len);
                }
                if let Ok(mut g) = res_slots[i].lock() {
                    *g = Some(r);
                }
            }));
        }
        for h in handles {
            h.join().map_err(|_| Error::Internal("GGUF parallel repack worker panicked".into()))?;
        }
        Ok(())
    })?;
    let mut out = Vec::with_capacity(n_jobs);
    for (job, slot) in jobs.into_iter().zip(res_slots) {
        let res_opt = slot.into_inner().ok().flatten();
        let w = res_opt.ok_or_else(|| Error::Internal("GGUF parallel repack missed tensor".into()))??;
        out.push((job.hf, w));
    }
    Ok(out)
}
