//! Host side of the `simdgroup_matrix` MLA decode kernel (`t1_attn_mla_decode_mm_*`, `mla_decode_mm_t1.metal`): the
//! shape and hardware gate, the scratch plan and the dispatches. Everything that can fail at encode time (missing
//! pipeline, thread or threadgroup-memory limits, scratch size) is decided before the first command is encoded, and a
//! refusal returns `Ok(None)` so the caller keeps the scalar split-K kernel.

use super::{MLA_MAX_SPLITS, MLA_SCRATCH_CAP_BYTES};
use crate::alloc::Storage;
use crate::{Dtype, Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

/// Keys per split (the split count is capped at `MLA_MAX_SPLITS`).
const KEYS_PER_SPLIT: usize = 256;
/// Fewest visible keys at which the matrix kernel is used: below it the scalar split-K kernel is as fast or faster per
/// call (measured on GLM shapes: 1k-3k keys 75-95 us against 47-107 us; 4k and up the matrix kernel wins).
const MIN_KEYS: usize = 4096;
/// Threadgroup memory of every Apple GPU family (the kernel declares 31.4 KB at `dk = 576`).
const TG_MEMORY_LIMIT: usize = 32 * 1024;

/// Process-wide switches, read once: a switch that changed mid-process would change the numerics of later tokens.
struct Knobs {
    /// `RUSTMLX_MLA_SCALAR=1`: debugging / A-B switch that keeps the scalar split-K kernel everywhere.
    scalar: bool,
    /// `RUSTMLX_MLA_MM_MIN_KEYS=n`: test hook that lowers [`MIN_KEYS`] so short synthetic shapes cover the kernel.
    min_keys: usize,
}

fn parse_switch(name: &str, v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("" | "0" | "false" | "off") => false,
        Some("1" | "true" | "on") => true,
        Some(other) => {
            eprintln!("warning: {name}={other:?} is not 0 or 1; ignored");
            false
        }
    }
}

fn parse_min_keys(name: &str, v: Option<&str>) -> usize {
    match v.map(str::trim) {
        None => MIN_KEYS,
        Some(s) => match s.parse::<usize>() {
            Ok(n) => n.max(1),
            Err(_) => {
                eprintln!("warning: {name}={s:?} is not a key count; using {MIN_KEYS}");
                MIN_KEYS
            }
        },
    }
}

fn knobs() -> &'static Knobs {
    static KNOBS: std::sync::OnceLock<Knobs> = std::sync::OnceLock::new();
    KNOBS.get_or_init(|| Knobs {
        scalar: parse_switch("RUSTMLX_MLA_SCALAR", std::env::var("RUSTMLX_MLA_SCALAR").ok().as_deref()),
        min_keys: parse_min_keys("RUSTMLX_MLA_MM_MIN_KEYS", std::env::var("RUSTMLX_MLA_MM_MIN_KEYS").ok().as_deref()),
    })
}

/// `[b, h, tq = 1, dk]` query against `[b, 1, tk, dk]` latent, value width `dv`.
pub(super) struct Shape {
    pub b: usize,
    pub h: usize,
    pub tk: usize,
    pub dk: usize,
    pub dv: usize,
}

/// The scalar parameters of the call and the element offsets of the two inputs.
pub(super) struct Words {
    pub tq: u32,
    pub tk: u32,
    pub dk: u32,
    pub dv: u32,
    pub offset: u32,
    pub causal: bool,
    pub scale_bits: u32,
    pub q_off: u64,
    pub kv_off: u64,
}

/// Whether the shape and hardware allow the kernel: single-query decode, `dk` and `dv` multiples of 64 (`dk <= 576`),
/// an f16 latent (f16 / bf16 / f32 queries) or a bf16 latent on a native-bfloat-matrix GPU, a 16-byte aligned latent.
fn applies(caps: &kernels::GpuCaps, tq: u32, s: &Shape, (q_dt, kv_dt): (Dtype, Dtype), kv_off: u64) -> bool {
    let kv_ok = match kv_dt {
        Dtype::F16 => true,
        Dtype::BF16 => caps.simdgroup_bf16,
        _ => false,
    };
    !knobs().scalar
        && tq == 1
        && caps.simdgroup_f16_f32
        && kv_ok
        && matches!(q_dt, Dtype::F16 | Dtype::BF16 | Dtype::F32)
        && s.dk.is_multiple_of(64)
        && s.dv.is_multiple_of(64)
        && s.dk <= 576
        && kv_off.is_multiple_of(8)
}

/// Split count for `k_end` visible keys.
fn split_count(k_end: usize) -> usize {
    k_end.div_ceil(KEYS_PER_SPLIT).clamp(1, MLA_MAX_SPLITS)
}

/// How the `b * h` rows share the scratch: `None` when all fit in one dispatch pair, otherwise `Some(heads)`, the heads
/// per dispatch pair (a multiple of 8 unless `h` is smaller, one batch element per pair). Also returns the scratch bytes.
fn plan(b: usize, h: usize, per_row_bytes: usize) -> Result<(Option<usize>, usize)> {
    let too_big = || Error::Unsupported("FastMlaAttention scratch size overflow".into());
    let rows = b.checked_mul(h).ok_or_else(too_big)?;
    let total = rows.checked_mul(per_row_bytes).ok_or_else(too_big)?;
    if total <= MLA_SCRATCH_CAP_BYTES {
        return Ok((None, total.max(4)));
    }
    let heads = ((MLA_SCRATCH_CAP_BYTES / per_row_bytes.max(1)) & !7).max(8).min(h);
    Ok((Some(heads), heads.checked_mul(per_row_bytes).ok_or_else(too_big)?))
}

/// The 64-byte `T1MlaParams` block (`splits` is the 9th `u32`).
fn params(w: &Words, (b, h): (usize, usize), splits: usize, kv_bs: u64, (q_off, kv_off): (u64, u64)) -> Result<[u8; 64]> {
    let b32 = u32::try_from(b).map_err(|_| Error::Unsupported("FastMlaAttention b overflow".into()))?;
    let h32 = u32::try_from(h).map_err(|_| Error::Unsupported("FastMlaAttention h overflow".into()))?;
    let u = [b32, h32, w.tq, w.tk, w.dk, w.dv, w.offset, u32::from(w.causal), splits as u32, w.scale_bits];
    let mut pb = [0u8; 64];
    for (i, v) in u.iter().enumerate() {
        pb[4 * i..4 * i + 4].copy_from_slice(&v.to_ne_bytes());
    }
    for (i, v) in [kv_bs, q_off, kv_off].iter().enumerate() {
        pb[40 + 8 * i..48 + 8 * i].copy_from_slice(&v.to_ne_bytes());
    }
    Ok(pb)
}

/// Encode the matrix decode; `Ok(None)` if the call does not qualify (nothing has been encoded then).
pub(super) fn encode(
    (ctx, enc): (&kernels::Context, &crate::eval::NodeEncoder),
    (s, w): (Shape, Words),
    (q_dt, kv_dt): (Dtype, Dtype),
    (ptag, qtag): (&str, &str),
    (ins, out, scratch): (&[Arc<Storage>], &Storage, &mut Vec<Arc<Storage>>),
) -> Result<Option<usize>> {
    let k_end = if w.causal { s.tk.min(w.offset as usize + 1) } else { s.tk };
    if k_end < knobs().min_keys || !applies(&ctx.caps, w.tq, &s, (q_dt, kv_dt), w.kv_off) {
        return Ok(None);
    }
    let threads = (s.dk / 64) * 32;
    let Ok(mm_pso) = ctx.pipeline(&format!("t1_attn_mla_decode_mm_{ptag}")) else { return Ok(None) };
    if mm_pso.max_total_threads_per_threadgroup() < threads || mm_pso.static_threadgroup_memory_length() > TG_MEMORY_LIMIT {
        return Ok(None);
    }
    let red_pso = ctx.pipeline(&format!("t1_attn_mla_reduce_{qtag}"))?;

    let splits = split_count(k_end);
    let per_row = splits
        .checked_mul(s.dv + 2)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| Error::Unsupported("FastMlaAttention scratch size overflow".into()))?;
    let (chunk_heads, bytes) = plan(s.b, s.h, per_row)?;
    let partials = Arc::new(Storage::alloc(bytes)?);
    let kv_bs = (s.tk * s.dk) as u64;
    let q_elem = q_dt.size();

    let run = |cb: usize, ch: usize, q_off: u64, kv_off: u64, o_byte_off: usize| -> Result<()> {
        let pb = params(&w, (cb, ch), splits, kv_bs, (q_off, kv_off))?;
        enc.set_pipeline(&mm_pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_buffer(1, ins[1].buffer(), 0);
        enc.set_buffer(2, partials.buffer(), 0);
        enc.set_bytes(3, &pb);
        enc.dispatch_threadgroups(MTLSize::new(splits, ch.div_ceil(8), cb), MTLSize::x(threads));
        enc.set_pipeline(&red_pso);
        enc.set_buffer(0, partials.buffer(), 0);
        enc.set_buffer(1, out.buffer(), o_byte_off);
        enc.set_bytes(2, &pb);
        enc.dispatch_threadgroups(MTLSize::new(s.dv.div_ceil(32), cb * ch, 1), MTLSize::x(256));
        Ok(())
    };
    let dispatches = match chunk_heads {
        None => {
            run(s.b, s.h, w.q_off, w.kv_off, 0)?;
            2
        }
        Some(step) => {
            let mut n = 0;
            for bi in 0..s.b {
                let mut h0 = 0;
                while h0 < s.h {
                    let ch = (s.h - h0).min(step);
                    let row = bi * s.h + h0;
                    run(1, ch, w.q_off + (row * s.dk) as u64, w.kv_off + (bi * s.tk * s.dk) as u64, row * s.dv * q_elem)?;
                    n += 2;
                    h0 += ch;
                }
            }
            n
        }
    };
    scratch.push(partials);
    Ok(Some(dispatches))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_parse_strictly() {
        assert!(!parse_switch("X", None));
        assert!(!parse_switch("X", Some("0")));
        assert!(parse_switch("X", Some("1")));
        assert!(!parse_switch("X", Some("yes please")));
        assert_eq!(parse_min_keys("X", None), MIN_KEYS);
        assert_eq!(parse_min_keys("X", Some("0")), 1);
        assert_eq!(parse_min_keys("X", Some("12")), 12);
        assert_eq!(parse_min_keys("X", Some("many")), MIN_KEYS);
    }

    #[test]
    fn scratch_plan_is_capped() -> Result<()> {
        // GLM-sized batch 1 fits in one dispatch pair
        let row = split_count(32768) * 514 * 4;
        assert_eq!(plan(1, 20, row)?.0, None);
        // batch 8, 128 heads, 32k keys: 270 MB in one go, so chunks of whole 8-head groups under the cap
        let (chunk, bytes) = plan(8, 128, row)?;
        let step = chunk.ok_or(Error::Internal("expected chunking".into()))?;
        assert!(step % 8 == 0 && (8..=128).contains(&step));
        assert!(bytes <= MLA_SCRATCH_CAP_BYTES, "{bytes}");
        assert!(plan(usize::MAX, 2, 4).is_err());
        // fewer than 8 heads with a huge row still returns a usable chunk
        assert_eq!(plan(1, 3, MLA_SCRATCH_CAP_BYTES + 1)?.0, Some(3));
        Ok(())
    }
}
