//! Metal kernels + dispatch. Every kernel here has a bit-exact twin in the `reference` crate.

use metal::*;
use std::collections::HashMap;
use std::sync::Mutex;

pub use metal;

pub mod probe;

pub const PRELUDE: &str = include_str!("msl/prelude.metal");

/// Op library sources (concatenated after the prelude into one MTLLibrary).
pub const SOURCES: &[(&str, &str)] = &[
    ("math.metal", include_str!("msl/math.metal")),
    ("reduce.metal", include_str!("msl/reduce.metal")),
    ("probe.metal", include_str!("msl/probe.metal")),
];

pub fn full_source() -> String {
    let mut s = String::from(PRELUDE);
    for (name, src) in SOURCES {
        s.push_str(&format!("\n// ===== {name} =====\n"));
        s.push_str(src);
    }
    s
}

/// Device + queue + compiled library + pipeline cache.
pub struct Context {
    pub device: Device,
    pub queue: CommandQueue,
    pub library: Library,
    pipelines: Mutex<HashMap<String, std::sync::Arc<ComputePipeline>>>,
}

impl Context {
    pub fn new() -> Result<Self> {
        let device = Device::system_default().ok_or_else(|| Error("no Metal device".into()))?;
        let queue = device.new_command_queue();
        let library = device.new_library_with_source(&full_source(), &CompileOptions::bit_exact())?;
        Ok(Context { device, queue, library, pipelines: Mutex::new(HashMap::new()) })
    }

    /// Compile an ad-hoc source with explicit options (used by probes).
    pub fn library_from(&self, src: &str, opts: &CompileOptions) -> Result<Library> {
        self.device.new_library_with_source(src, opts)
    }

    pub fn pipeline(&self, name: &str) -> Result<std::sync::Arc<ComputePipeline>> {
        let mut map = self.pipelines.lock().unwrap();
        if let Some(p) = map.get(name) {
            return Ok(p.clone());
        }
        let p = std::sync::Arc::new(self.device.new_compute_pipeline(&self.library.function(name)?)?);
        if p.thread_execution_width() != 32 {
            return Err(Error(format!("{name}: SIMD width {} != 32 (contract assumes 32)", p.thread_execution_width())));
        }
        map.insert(name.to_string(), p.clone());
        Ok(p)
    }

    pub fn buffer<T: Copy>(&self, data: &[T]) -> Buffer {
        self.device.new_buffer_with_data(data, resource::STORAGE_MODE_SHARED)
    }

    pub fn empty<T: Copy>(&self, len: usize) -> Buffer {
        self.device.new_buffer(len * size_of::<T>(), resource::STORAGE_MODE_SHARED)
    }

    /// Encode one 1-D elementwise dispatch: buffers bound at 0.., then `n` as a u32 constant.
    pub fn run_elementwise(&self, kernel: &str, bufs: &[&Buffer], n: usize) -> Result<()> {
        let pso = self.pipeline(kernel)?;
        autorelease_pool(|| {
            let cb = self.queue.command_buffer();
            let enc = cb.compute_encoder();
            enc.set_pipeline(&pso);
            for (i, b) in bufs.iter().enumerate() {
                enc.set_buffer(i, b, 0);
            }
            let n32 = u32::try_from(n).expect("n exceeds u32");
            enc.set_bytes(bufs.len(), &n32);
            enc.dispatch_threads(MTLSize::x(n.max(1)), MTLSize::x(256));
            enc.end_encoding();
            cb.commit_and_wait()
        })
    }

    /// y[i] = op(a[i]) or op(a[i], b[i]) for f32 vectors.
    pub fn map_f32(&self, kernel: &str, inputs: &[&[f32]]) -> Result<Vec<f32>> {
        let n = inputs[0].len();
        let ins: Vec<Buffer> = inputs.iter().map(|x| self.buffer(x)).collect();
        let out = self.empty::<f32>(n);
        let mut refs: Vec<&Buffer> = ins.iter().collect();
        refs.push(&out);
        self.run_elementwise(kernel, &refs, n)?;
        Ok(unsafe { out.as_slice::<f32>() }[..n].to_vec())
    }

    /// Sum each row of a [rows, n] matrix with the fixed reduction tree.
    pub fn sum_rows_f32(&self, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        assert!(rows > 0 && x.len() % rows == 0);
        let n = (x.len() / rows) as u32;
        let pso = self.pipeline("sum_rows_f32")?;
        let xb = self.buffer(x);
        let yb = self.empty::<f32>(rows);
        autorelease_pool(|| {
            let cb = self.queue.command_buffer();
            let enc = cb.compute_encoder();
            enc.set_pipeline(&pso);
            enc.set_buffer(0, &xb, 0);
            enc.set_buffer(1, &yb, 0);
            enc.set_bytes(2, &n);
            // threadgroup size is part of the op spec: exactly reference::reduce::TG
            enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(reference::reduce::TG));
            enc.end_encoding();
            cb.commit_and_wait()
        })?;
        Ok(unsafe { yb.as_slice::<f32>() }[..rows].to_vec())
    }
}
