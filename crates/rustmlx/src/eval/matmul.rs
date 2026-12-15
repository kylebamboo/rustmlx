//! Dense matmul dispatch: the tiled kernel, or the matrix-vector schedule for few rows. Both
//! compute the same definition (one FMA chain per output in k order from +0, one rounding;
//! docs/FP_CONTRACT.md, "Matmul"), so the choice changes speed, never bits.

use super::NodeEncoder;
use crate::fuse::HeadKind;
use kernels::MatmulParams;
use kernels::metal::{ComputePipeline, Error, MTLSize, Result};

/// Kernel dtype suffix for dense matmul/matvec/gather_matmul (`"f32"`, `"f16"`, `"bf16"`,
/// `"f16_f32"`, or `"bf16_f32"`).
pub(crate) fn dtype_tag(in_dt: crate::Dtype, out_dt: crate::Dtype) -> &'static str {
    match (in_dt, out_dt) {
        (crate::Dtype::F16, crate::Dtype::F32) => "f16_f32",
        (crate::Dtype::BF16, crate::Dtype::F32) => "bf16_f32",
        _ => out_dt.name(),
    }
}

/// Whether a dense matmul with these operands runs the matrix-vector schedule: M rows per
/// batch entry up to `MatmulParams::MV_MAX_M` (decode: one row per sequence).
pub(crate) fn is_matvec(p: &MatmulParams) -> bool {
    p.m as usize <= MatmulParams::MV_MAX_M
}

pub(crate) fn is_seg_matvec(p: &MatmulParams) -> bool {
    p.m as usize <= MatmulParams::SEG_MV_MAX_M
}

pub(crate) fn is_small_tiled(p: &MatmulParams) -> bool {
    !is_matvec(p) && (p.m as usize) <= MatmulParams::DENSE_SMALL_MAX_M
}

/// The kernel family of a dense matmul's schedule: `matvec1` (`M <= 1`), `matvec4` (`M = 2..4`),
/// `matvec8` (`M = 5..8`), `matvec16` (`M = 9..16`), `matmul_small` (`M = 17..64`, `32x64` tiles),
/// or `matmul` (`M > 64`, `64x64` tiles). All produce 0-ULP identical bits.
pub(crate) fn kernel(p: &MatmulParams) -> &'static str {
    match p.m {
        0 | 1 => "matvec1",
        2..=4 => "matvec4",
        5..=8 => "matvec8",
        9..=16 => "matvec16",
        _ if is_small_tiled(p) => "matmul_small",
        _ => "matmul",
    }
}

/// Columns up to which a plain (unfused) one-row matmul runs `matvec1n` (8 columns per
/// threadgroup, 1 KiB tiles) instead of `matvec1` (32 columns, 256-byte tiles). Measured on M3
/// Ultra (`bench_matvec`, chained, K = 2048): a narrow layer has too few threadgroups to cover
/// the tile round trips, e.g. the MoE router (F32 [128, 2048]: 35.8 -> 27.9 us per node on the
/// 30B; docs/MATMUL_TUNING.md "the MoE router"). On bf16 the chain is the floor (no gain, no loss).
pub(crate) const NARROW_MAX_N: u32 = 640;

/// Whether a plain dense matmul runs `matvec1n` by the rule (same bits as `matvec1`: the
/// schedule only); [`plain_pipeline`] may still fall back to `matvec1`.
pub(crate) fn narrow(p: &MatmulParams) -> bool {
    p.m <= 1 && p.n <= NARROW_MAX_N
}

/// The pipeline of a plain dense matmul node, and whether it is `matvec1n`: that one when
/// [`narrow`] and its pipeline allows `MV_THREADS` threads per threadgroup (pipeline creation
/// only guarantees `kernels::THREADGROUP`), else [`kernel`]'s (`matvec1`: the same bits). A pure
/// function of the pipeline's reported limit. The encoder binds what this returns.
pub(crate) fn plain_pipeline(ctx: &kernels::Context, p: &MatmulParams, dt: &str) -> Result<(std::sync::Arc<ComputePipeline>, bool)> {
    let chosen = plain_choice(ctx, p, dt)?;
    #[cfg(test)]
    BOUND.with(|b| {
        if let Some(v) = b.borrow_mut().as_mut() {
            v.push(if chosen.1 { "matvec1n" } else { kernel(p) });
        }
    });
    Ok(chosen)
}

/// [`plain_pipeline`]'s decision, without the test record (also used for profile labels).
fn plain_choice(ctx: &kernels::Context, p: &MatmulParams, dt: &str) -> Result<(std::sync::Arc<ComputePipeline>, bool)> {
    if narrow(p) {
        let pso = ctx.pipeline(&format!("matvec1n_{dt}"))?;
        let max = pso.max_total_threads_per_threadgroup();
        #[cfg(test)]
        let max = NARROW_LIMIT.with(std::cell::Cell::get).map_or(max, |l| l.min(max));
        if max >= MatmulParams::MV_THREADS {
            return Ok((pso, true));
        }
    }
    Ok((ctx.pipeline(&format!("{}_{dt}", kernel(p)))?, false))
}

#[cfg(test)]
thread_local! {
    /// Test override: a lower reported limit for `matvec1n`'s pipeline on this thread.
    /// `crate::eval` encodes synchronously on the calling thread (`eval::run` spawns no worker
    /// threads), so thread-local overrides/records apply iff `eval` runs on the guard's thread.
    pub(crate) static NARROW_LIMIT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Test record, while a test holds `Some`: the kernel of each plain dense matmul
    /// [`plain_pipeline`] chose on this thread (nothing is recorded otherwise).
    pub(crate) static BOUND: std::cell::RefCell<Option<Vec<&'static str>>> = const { std::cell::RefCell::new(None) };
}

/// [`dispatch`] for a plain node, with the `matvec1n` grid when `narrow_kernel` (from
/// [`plain_pipeline`]).
pub(crate) fn dispatch_plain(enc: &NodeEncoder, p: &MatmulParams, narrow_kernel: bool, max_threads: usize) -> Result<()> {
    if !narrow_kernel {
        return dispatch(enc, p, max_threads);
    }
    check_threads(p, "matvec1n", max_threads)?;
    enc.dispatch_threadgroups(MTLSize::new((p.n as usize).div_ceil(MatmulParams::MV_NARROW_COLS), 1, p.batch as usize), MTLSize::x(MatmulParams::MV_THREADS));
    Ok(())
}

/// Threads per threadgroup of the schedule's kernel. The kernels are compiled for exactly
/// this many (the matrix-vector kernel's consumer and producer roles are fixed by thread
/// index), so it is not adjustable at dispatch.
pub(crate) fn threads_per_group(p: &MatmulParams) -> usize {
    if is_matvec(p) { MatmulParams::MV_THREADS } else { MatmulParams::THREADS_X * MatmulParams::THREADS_Y }
}

/// `Unsupported` if a pipeline allowing at most `max_threads` threads per threadgroup cannot
/// run the schedule. Pipeline creation only guarantees `kernels::THREADGROUP` (256); a
/// register-heavy kernel (a fused matvec head, say) may allow fewer than the matvec's
/// `MV_THREADS`, and dispatching more than the limit is undefined. `name`: the kernel the error
/// names (the one actually bound).
pub(crate) fn check_threads(p: &MatmulParams, name: &str, max_threads: usize) -> Result<()> {
    let need = threads_per_group(p);
    if need > max_threads {
        return Err(Error::Unsupported(format!(
            "{name}: this pipeline allows {max_threads} threads per threadgroup, the schedule needs {need}"
        )));
    }
    Ok(())
}

/// Threads per threadgroup a generated (fused) pipeline allows: its reported limit (a test may
/// lower it on its own thread, to exercise the fallback).
pub(crate) fn generated_max_threads(pso: &ComputePipeline) -> usize {
    let max = pso.max_total_threads_per_threadgroup();
    #[cfg(test)]
    let max = GENERATED_LIMIT.with(std::cell::Cell::get).map_or(max, |l| l.min(max));
    max
}

#[cfg(test)]
thread_local! {
    /// Test override: a lower `generated_max_threads` on this thread.
    pub(crate) static GENERATED_LIMIT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Whether a fused region with this head can run on its generated pipeline. Every region needs
/// THREADGROUP threads per threadgroup (the contract `compile_generated` checks; restated here so
/// the test limit reaches it), and a matrix-vector head `MV_THREADS`, more than pipeline creation
/// guarantees: a register-heavy generated kernel may allow fewer. A region that does not fit is
/// re-planned without its matvec prologue, or runs per node (the plain kernels), with the same
/// bits. A pure function of the pipeline's reported limit, decided at planning (and cached).
pub(crate) fn head_fits(head: Option<(usize, HeadKind)>, pso: &ComputePipeline) -> bool {
    let max = generated_max_threads(pso);
    max >= kernels::THREADGROUP
        && (!matches!(head, Some((_, HeadKind::Matvec1 | HeadKind::Matvec4 | HeadKind::Matvec8 | HeadKind::Matvec16)))
            || max >= MatmulParams::MV_THREADS)
}

/// Grid of a dense matmul (plain or fused head) for its schedule, on a bound pipeline allowing
/// `max_threads` per threadgroup; refused when that cannot run the schedule's threadgroup size.
/// A plain `matvec1n` node whose pipeline allows fewer than `MV_THREADS` threads has already
/// fallen back to `matvec1` ([`plain_pipeline`], same bits); `matvec1` and `matvec4` have no
/// other schedule: a device whose limit for them is below `MV_THREADS` gets this clear
/// `Unsupported` (never a silently different kernel).
pub(crate) fn dispatch(enc: &NodeEncoder, p: &MatmulParams, max_threads: usize) -> Result<()> {
    check_threads(p, kernel(p), max_threads)?;
    if is_matvec(p) {
        let groups = MTLSize::new((p.n as usize).div_ceil(MatmulParams::MV_COLS), 1, p.batch as usize);
        enc.dispatch_threadgroups(groups, MTLSize::x(MatmulParams::MV_THREADS));
    } else if is_small_tiled(p) {
        let groups = MTLSize::new(
            (p.n as usize).div_ceil(MatmulParams::SMALL_TILE_N),
            (p.m as usize).div_ceil(MatmulParams::SMALL_TILE_M),
            p.batch as usize,
        );
        enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::SMALL_THREADS_X, MatmulParams::SMALL_THREADS_Y, 1));
    } else {
        let groups = MTLSize::new((p.n as usize).div_ceil(MatmulParams::TILE_N), (p.m as usize).div_ceil(MatmulParams::TILE_M), p.batch as usize);
        enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::THREADS_X, MatmulParams::THREADS_Y, 1));
    }
    Ok(())
}

/// Kernel-class label of a plain dense matmul node (profile mode): the kernel
/// [`plain_pipeline`] binds on the eval's `ctx` (cached pipelines), so a `matvec1n` fallback
/// shows as `matvec1`.
pub(crate) fn label(ctx: &kernels::Context, inputs: &[crate::Array], out_dt: crate::Dtype) -> String {
    let Ok(p) = super::matmul_params(&inputs[0], &inputs[1]) else { return "matmul".into() };
    let narrow = plain_choice(ctx, &p, dtype_tag(inputs[0].dtype(), out_dt)).is_ok_and(|(_, n)| n);
    if narrow { "matvec1n".into() } else { kernel(&p).into() }
}

/// Kernel family of an opt-in segmented split-K dense matmul (`Prim::SegMatmul`,
/// `docs/FP_CONTRACT_DENSE_SPLIT_K.md`). Plain nodes with `5 <= M <= QMM_SMALL_MAX_M` use
/// `seg_matmul_small` (`32 x 64` tiles); fused heads (`HeadKind::SegMatmul`) use `seg_matmul`
/// (`64 x 64` tiles).
pub(crate) fn seg_kernel(p: &MatmulParams, plain: bool) -> &'static str {
    match p.m {
        _ if !is_seg_matvec(p) => {
            if plain && (p.m as usize) <= super::quant::QMM_SMALL_MAX_M {
                "seg_matmul_small"
            } else {
                "seg_matmul"
            }
        }
        0 | 1 => "seg_matvec1",
        _ => "seg_matvec4",
    }
}

/// Output columns per threadgroup (`RX_SEG_MV_COLS` in `matvec.metal`) and threads per
/// threadgroup (`qmv_threads(k) <= 256 == THREADGROUP`) for `seg_matvec*` / `gather_seg_matvec*`.
pub(crate) const SEG_MV_COLS: usize = 32;

pub(crate) fn seg_mv_threads(k: usize) -> usize {
    super::quant::qmv_threads(k)
}

/// Dispatch grid of `Prim::SegMatmul` (plain or fused `HeadKind::Seg*`). `seg_matvec*` uses
/// `seg_mv_threads(k) <= 256 == THREADGROUP`, `seg_matmul_small` uses `16 x 8 = 128` threads,
/// and `seg_matmul` (`RxMmSeg64`) uses `16 x 16 = 256` threads.
pub(crate) fn dispatch_seg(enc: &NodeEncoder, p: &MatmulParams, plain: bool, max_threads: usize) -> Result<()> {
    let small = plain && !is_seg_matvec(p) && (p.m as usize) <= super::quant::QMM_SMALL_MAX_M;
    let need = if is_seg_matvec(p) {
        seg_mv_threads(p.k as usize)
    } else if small {
        MatmulParams::SMALL_THREADS_X * MatmulParams::SMALL_THREADS_Y
    } else {
        MatmulParams::THREADS_X * MatmulParams::SEG_THREADS_Y
    };
    if need > max_threads {
        let name = seg_kernel(p, plain);
        return Err(Error::Unsupported(format!("{name}: this pipeline allows {max_threads} threads per threadgroup, the schedule needs {need}")));
    }
    if is_seg_matvec(p) {
        let groups = MTLSize::new((p.n as usize).div_ceil(SEG_MV_COLS), 1, p.batch as usize);
        enc.dispatch_threadgroups(groups, MTLSize::x(need));
    } else if small {
        let groups = MTLSize::new((p.n as usize).div_ceil(MatmulParams::SMALL_TILE_N), (p.m as usize).div_ceil(MatmulParams::SMALL_TILE_M), p.batch as usize);
        enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::SMALL_THREADS_X, MatmulParams::SMALL_THREADS_Y, 1));
    } else {
        let groups = MTLSize::new((p.n as usize).div_ceil(MatmulParams::TILE_N), (p.m as usize).div_ceil(MatmulParams::TILE_M), p.batch as usize);
        enc.dispatch_threadgroups(groups, MTLSize::new(MatmulParams::THREADS_X, MatmulParams::SEG_THREADS_Y, 1));
    }
    Ok(())
}

/// Profile kernel-class label for `Prim::SegMatmul`.
pub(crate) fn seg_label(inputs: &[crate::Array]) -> String {
    let Ok(p) = super::matmul_params(&inputs[0], &inputs[1]) else { return "seg_matmul".into() };
    seg_kernel(&p, true).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(m: u32) -> MatmulParams {
        MatmulParams { a_rs: 64, a_cs: 1, a_bs: 0, a_off: 0, b_rs: 1, b_cs: 64, b_bs: 0, b_off: 0, m, n: 96, k: 64, batch: 1 }
    }

    /// A pipeline limit below the schedule's threadgroup is refused before any dispatch
    /// (pipeline creation alone admits 256..MV_THREADS-1); at or above it, accepted.
    #[test]
    fn threadgroup_limit_below_the_schedule_is_refused() {
        for m in [1, 4, 8, 16] {
            let p = params(m);
            const { assert!(MatmulParams::MV_THREADS > kernels::THREADGROUP, "the case the guard exists for") };
            for max in [kernels::THREADGROUP, MatmulParams::MV_THREADS - 1] {
                let e = check_threads(&p, kernel(&p), max).expect_err("a limit below the matvec threadgroup must be refused");
                assert!(matches!(e, Error::Unsupported(_)), "{e:?}");
            }
            assert!(check_threads(&p, kernel(&p), MatmulParams::MV_THREADS).is_ok());
            assert!(check_threads(&p, kernel(&p), 1024).is_ok());
        }
        let tiled = params(17);
        assert_eq!(threads_per_group(&tiled), MatmulParams::THREADS_X * MatmulParams::THREADS_Y);
        assert!(check_threads(&tiled, "matmul_small", kernels::THREADGROUP).is_ok());
    }

    /// The narrow rule: `matvec1n` exactly for one row and N <= NARROW_MAX_N, plain nodes only
    /// (a fused head keeps `kernel`'s family). Bits: tests/matvec.rs runs both kernels.
    #[test]
    fn narrow_rule() {
        for (m, n, want, want_k) in [
            (1, 128, true, "matvec1"),
            (1, NARROW_MAX_N, true, "matvec1"),
            (1, NARROW_MAX_N + 1, false, "matvec1"),
            (0, 8, true, "matvec1"),
            (2, 128, false, "matvec4"),
            (5, 128, false, "matvec8"),
            (16, 128, false, "matvec16"),
            (32, 128, false, "matmul_small"),
            (65, 128, false, "matmul"),
        ] {
            let p = MatmulParams { n, ..params(m) };
            assert_eq!(narrow(&p), want, "m {m} n {n}");
            assert_eq!(kernel(&p), want_k, "m {m}");
        }
    }

    /// RAII guard for `NARROW_LIMIT` and `BOUND` so an early `?` return or panic never leaves
    /// thread-local recording or limit overrides active on the test thread.
    struct NarrowGuard {
        owner: std::thread::ThreadId,
    }

    impl NarrowGuard {
        fn new(limit: Option<usize>, record: bool) -> Self {
            NARROW_LIMIT.with(|l| {
                assert!(l.get().is_none(), "nested NarrowGuard on the same thread");
                l.set(limit);
            });
            BOUND.with(|b| {
                let mut slot = b.borrow_mut();
                assert!(slot.is_none(), "nested BOUND recording on the same thread");
                if record {
                    *slot = Some(vec![]);
                }
            });
            Self { owner: std::thread::current().id() }
        }

        fn take_bound(&self) -> Vec<&'static str> {
            assert_eq!(std::thread::current().id(), self.owner, "eval must encode on the calling thread");
            BOUND.with(|b| b.borrow_mut().take()).unwrap_or_default()
        }
    }

    impl Drop for NarrowGuard {
        fn drop(&mut self) {
            debug_assert_eq!(std::thread::current().id(), self.owner);
            NARROW_LIMIT.with(|l| l.set(None));
            BOUND.with(|b| {
                b.borrow_mut().take();
            });
        }
    }

    /// Review fix: a `matvec1n` pipeline allowing fewer than MV_THREADS threads falls back to
    /// `matvec1` (same bits) instead of failing the eval; with the limit lifted it runs again.
    #[test]
    fn narrow_pipeline_below_the_schedule_falls_back_to_matvec1() -> crate::Result<()> {
        use crate::{Array, Device};
        let (k, n) = (300, 128);
        let xv: Vec<f32> = (0..k).map(|i| ((i * 7) % 13) as f32 * 0.25 - 1.5).collect();
        let wv: Vec<f32> = (0..n * k).map(|i| ((i * 11) % 17) as f32 * 0.125 - 1.0).collect();
        let run = |d: Device| -> crate::Result<Vec<u32>> { Array::from_slice(&xv, &[1, k], d)?.try_matmul(&Array::from_slice(&wv, &[n, k], d)?.t())?.to_bits() };
        let want = run(Device::Cpu)?;
        let ctx = crate::context()?;
        let p = MatmulParams { n: n as u32, k: k as u32, ..params(1) };
        assert!(plain_pipeline(ctx, &p, "f32")?.1, "without a limit: matvec1n");
        // the kernel each GPU run binds (the bits are equal either way, so record it)
        let bound = |limit: Option<usize>| -> crate::Result<(Vec<u32>, Vec<&'static str>)> {
            let guard = NarrowGuard::new(limit, true);
            let got = run(Device::Gpu)?;
            Ok((got, guard.take_bound()))
        };
        assert_eq!(bound(Some(MatmulParams::MV_THREADS - 1))?, (want.clone(), vec!["matvec1"]), "below the limit: matvec1, same bits");
        assert_eq!(bound(None)?, (want, vec!["matvec1n"]), "without the limit: matvec1n again");
        // an error inside a guarded scope still resets BOUND and NARROW_LIMIT on drop
        let failing = || -> crate::Result<()> {
            let _guard = NarrowGuard::new(Some(1), true);
            let _ = Array::from_slice(&[1.0f32], &[1, 1], Device::Gpu)?.try_matmul(&Array::from_slice(&[1.0f32; 2], &[2, 1], Device::Gpu)?)?;
            Ok(())
        };
        assert!(failing().is_err());
        assert!(BOUND.with(|b| b.borrow().is_none()) && NARROW_LIMIT.with(|l| l.get().is_none()));
        // the profile label follows the same decision on the eval's context
        let ins = [Array::from_slice(&xv, &[1, k], Device::Gpu)?, Array::from_slice(&wv, &[n, k], Device::Gpu)?.t()];
        let limited = {
            let _guard = NarrowGuard::new(Some(MatmulParams::MV_THREADS - 1), false);
            label(ctx, &ins, ins[0].dtype())
        };
        assert_eq!((limited.as_str(), label(ctx, &ins, ins[0].dtype()).as_str()), ("matvec1", "matvec1n"));
        Ok(())
    }
}
