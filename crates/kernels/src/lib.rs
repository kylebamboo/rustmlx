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
    ("elementwise.metal", include_str!("msl/elementwise.metal")),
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

/// Max rank supported by the strided elementwise kernels.
pub const MAX_DIMS: usize = 8;

/// Strided layout of one input over a contiguous output. Mirrors `RxLayout1` in elementwise.metal.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct Layout1 {
    pub a_strides: [i64; MAX_DIMS],
    pub shape: [u32; MAX_DIMS],
    pub a_off: i64,
    pub ndim: u32,
    pub n: u32,
}

/// Strided layouts of two inputs over a contiguous output. Mirrors `RxLayout2`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct Layout2 {
    pub a_strides: [i64; MAX_DIMS],
    pub b_strides: [i64; MAX_DIMS],
    pub shape: [u32; MAX_DIMS],
    pub a_off: i64,
    pub b_off: i64,
    pub ndim: u32,
    pub n: u32,
}

// Layout must match the MSL structs byte for byte.
const _: () = assert!(size_of::<Layout1>() == 112);
const _: () = assert!(size_of::<Layout2>() == 184);

/// Threads per threadgroup for every dispatch (and the reduction tree's fixed width).
pub const THREADGROUP: usize = reference::reduce::TG;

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
        // Every dispatch uses 256-thread groups, and reductions require exactly 256.
        if p.max_total_threads_per_threadgroup() < THREADGROUP {
            return Err(Error(format!("{name}: max {} threads/threadgroup < {THREADGROUP} required", p.max_total_threads_per_threadgroup())));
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
            enc.dispatch_threads(MTLSize::x(n.max(1)), MTLSize::x(THREADGROUP));
            enc.end_encoding();
            cb.commit_and_wait()
        })
    }

    /// y[i] = op(a[i]) or op(a[i], b[i]) for f32 vectors of equal length.
    pub fn map_f32(&self, kernel: &str, inputs: &[&[f32]]) -> Result<Vec<f32>> {
        let n = inputs.first().ok_or_else(|| Error("map_f32: no inputs".into()))?.len();
        if let Some(bad) = inputs.iter().find(|x| x.len() != n) {
            return Err(Error(format!("map_f32: input lengths differ ({} vs {n})", bad.len())));
        }
        let ins: Vec<Buffer> = inputs.iter().map(|x| self.buffer(x)).collect();
        let out = self.empty::<f32>(n);
        let mut refs: Vec<&Buffer> = ins.iter().collect();
        refs.push(&out);
        self.run_elementwise(kernel, &refs, n)?;
        Ok(unsafe { out.as_slice::<f32>() }[..n].to_vec())
    }

    /// Sum each row of a [rows, n] matrix with the fixed reduction tree.
    pub fn sum_rows_f32(&self, x: &[f32], rows: usize) -> Result<Vec<f32>> {
        if rows == 0 || x.len() % rows != 0 {
            return Err(Error(format!("sum_rows_f32: {} elements not divisible into {rows} rows", x.len())));
        }
        let n = u32::try_from(x.len() / rows).map_err(|_| Error("sum_rows_f32: row length exceeds u32".into()))?;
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
            enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
            enc.end_encoding();
            cb.commit_and_wait()
        })?;
        Ok(unsafe { yb.as_slice::<f32>() }[..rows].to_vec())
    }
}
