//! Shader compilation: `LanguageVersion`, `MathMode`, and the `CompileOptions`, `Library`,
//! `Function` and `ComputePipeline` methods.

use crate::{CompileOptions, ComputePipeline, Error, Function, Library, Result, autorelease_pool, objc, owned};
use crate::objc::{Id, NSInteger, NSUInteger, id, msg};

/// MTLLanguageVersion.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LanguageVersion(usize);

impl LanguageVersion {
    pub const V3_2: LanguageVersion = LanguageVersion((3 << 16) + 2);
}

/// MTLMathMode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(isize)]
pub enum MathMode {
    Safe = 0,
    Relaxed = 1,
    Fast = 2,
}

impl CompileOptions {
    /// The project-wide FP contract (docs/FP_CONTRACT.md): safe math mode, precise
    /// library functions, pinned language version.
    pub fn bit_exact() -> Result<Self> {
        let o = Self::new()?;
        o.set_math_mode(MathMode::Safe);
        o.set_precise_fp_functions(true);
        o.set_language_version(LanguageVersion::V3_2);
        Ok(o)
    }

    /// Tier T1 fast compilation options (`ExecMode::Fast`): fast math, FP contraction allowed,
    /// hardware matrix units (`simdgroup_matrix`) permitted, pinned language version.
    pub fn fast_t1() -> Result<Self> {
        let o = Self::new()?;
        o.set_math_mode(MathMode::Fast);
        o.set_precise_fp_functions(false);
        o.set_language_version(LanguageVersion::V3_2);
        Ok(o)
    }

    /// Metal's default options (fast math on, contraction allowed). Probes only.
    pub fn new() -> Result<Self> {
        let cls = objc::class(c"MTLCompileOptions").ok_or(Error::ObjectCreation("MTLCompileOptions class"))?;
        // SAFETY: `cls` is the MTLCompileOptions class; alloc -> +1 uninitialised, init
        // consumes it and returns +1 or nil.
        unsafe {
            let a: id = msg!(id; cls, "alloc");
            owned(msg!(id; a, "init"), "MTLCompileOptions init")
        }
        .map(CompileOptions)
    }

    pub fn set_math_mode(&self, m: MathMode) {
        // SAFETY: live MTLCompileOptions; setter takes MTLMathMode (NSInteger).
        unsafe { msg!((); self.as_ptr(), "setMathMode:", m as NSInteger => NSInteger) };
    }

    pub fn set_precise_fp_functions(&self, precise: bool) {
        // SAFETY: live MTLCompileOptions; setter takes MTLMathFloatingPointFunctions (NSInteger).
        unsafe { msg!((); self.as_ptr(), "setMathFloatingPointFunctions:", precise as NSInteger => NSInteger) };
    }

    pub fn set_language_version(&self, v: LanguageVersion) {
        // SAFETY: live MTLCompileOptions; setter takes MTLLanguageVersion (NSUInteger).
        unsafe { msg!((); self.as_ptr(), "setLanguageVersion:", v.0 => NSUInteger) };
    }
}

impl Library {
    pub fn function(&self, name: &str) -> Result<Function> {
        autorelease_pool(|| {
            let n = objc::nsstring(name).ok_or(Error::ObjectCreation("NSString"))?;
            // SAFETY: live MTLLibrary and NSString; `newFunctionWithName:` returns +1 or nil.
            let p = unsafe { msg!(id; self.as_ptr(), "newFunctionWithName:", n.as_ptr() => id) };
            // SAFETY: +1 or nil.
            unsafe { Id::from_owned(p) }.map(Function).ok_or_else(|| Error::FunctionNotFound(name.to_string()))
        })
    }
}

impl Function {
    pub fn name(&self) -> String {
        autorelease_pool(|| {
            // SAFETY: live MTLFunction; `name` returns an autoreleased NSString used in-pool.
            unsafe { objc::string_from_nsstring(msg!(id; self.as_ptr(), "name")) }
        })
    }
}

impl ComputePipeline {
    pub fn max_total_threads_per_threadgroup(&self) -> usize {
        // SAFETY: live pipeline state; property returns NSUInteger.
        unsafe { msg!(NSUInteger; self.as_ptr(), "maxTotalThreadsPerThreadgroup") }
    }

    /// Bytes of statically declared threadgroup memory of the compiled kernel (`staticThreadgroupMemoryLength`).
    pub fn static_threadgroup_memory_length(&self) -> usize {
        // SAFETY: live pipeline state; property returns NSUInteger.
        unsafe { msg!(NSUInteger; self.as_ptr(), "staticThreadgroupMemoryLength") }
    }

    pub fn thread_execution_width(&self) -> usize {
        // SAFETY: live pipeline state; property returns NSUInteger.
        unsafe { msg!(NSUInteger; self.as_ptr(), "threadExecutionWidth") }
    }
}
