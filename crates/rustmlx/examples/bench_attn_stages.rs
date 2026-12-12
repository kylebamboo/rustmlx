//! GPU time per stage of the exact prefill attention schedule (attention.metal: the causal-skip
//! predicate, then per pass of `tc` query rows: scores, softmax, P·V), at one chunk's shapes over
//! a cache of `tk` keys: Q [1, H, tq, D], K/V [1, Hkv, tk, D] (f32, as GGUF models run, or bf16),
//! causal at offset tk - tq.
//! Each stage runs in its own command buffer (its GPU time); every configuration's output is
//! compared bit for bit with the first one's.
//!
//! cargo run --release -p rustmlx --example bench_attn_stages -- [tk,list] [--tq N] [--heads H]
//!     [--kv-heads Hkv] [--dim D] [--scratch-mib a,b | --rows a,b] [--pv big,small]
//!     [--passes N] [--dtype f32|bf16]

use kernels::metal::{Buffer, MTLSize, autorelease_pool};
use kernels::{AttnParams, Context, MatmulParams as Mm, THREADGROUP};

type R<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// (name, pipeline infix, tile rows, tile cols, threads x, threads y): the `attn_pv_mm` tiles
const PV: &[(&str, &str, usize, usize, usize, usize)] = &[
    ("big", "", Mm::TILE_M, Mm::TILE_N, Mm::THREADS_X, Mm::THREADS_Y),
    ("small", "small_", Mm::SMALL_TILE_M, Mm::SMALL_TILE_N, Mm::SMALL_THREADS_X, Mm::SMALL_THREADS_Y),
];

fn bf16_of(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// `n` values uniform in [-2, 2) as bytes of the dtype (`es` bytes: 4 = f32, 2 = bf16).
fn random(n: usize, seed: u64, es: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut out = Vec::with_capacity(n * es);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let x = ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0;
        if es == 4 {
            out.extend_from_slice(&x.to_ne_bytes());
        } else {
            out.extend_from_slice(&bf16_of(x).to_ne_bytes());
        }
    }
    out
}

fn gpu(ctx: &Context, f: impl FnOnce(&kernels::metal::ComputeEncoder)) -> R<f64> {
    autorelease_pool(|| -> R<f64> {
        let cb = ctx.queue.command_buffer()?;
        let enc = cb.compute_encoder()?;
        f(&enc);
        enc.end_encoding();
        cb.commit_and_wait()?;
        Ok(cb.gpu_time())
    })
}

fn list(args: &[String], flag: &str) -> Option<Vec<String>> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).map(|s| s.split(',').map(str::to_string).collect())
}

fn main() -> R<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let num = |flag: &str, d: usize| list(&args, flag).and_then(|v| v[0].parse().ok()).unwrap_or(d);
    let tks: Vec<usize> = args.first().filter(|a| !a.starts_with("--")).map_or_else(|| vec![8192, 32768, 65536, 131072], |s| s.split(',').filter_map(|x| x.parse().ok()).collect());
    let (tq, h, hkv, d) = (num("--tq", 2048), num("--heads", 32), num("--kv-heads", 8), num("--dim", 128));
    // query rows per pass: from a scores budget (128 MiB was the rule before the 256-row floor)
    // or given directly
    let budgets: Vec<usize> = list(&args, "--scratch-mib").map_or(vec![128], |v| v.iter().filter_map(|x| x.parse().ok()).collect());
    let rows: Option<Vec<usize>> = list(&args, "--rows").map(|v| v.iter().filter_map(|x| x.parse().ok()).collect());
    let pvs = list(&args, "--pv").unwrap_or_else(|| vec!["big".into()]);
    let max_passes = num("--passes", usize::MAX);
    let dt = list(&args, "--dtype").map_or("f32".to_string(), |v| v[0].clone());
    let es = match dt.as_str() {
        "f32" => 4,
        "bf16" => 2,
        _ => return Err(format!("--dtype {dt}: f32 or bf16").into()),
    };
    if max_passes == 0 || tq == 0 || tks.iter().any(|&tk| tk < tq) {
        return Err("need --passes >= 1, --tq >= 1 and every tk >= tq (the chunk's own keys)".into());
    }
    let ctx = Context::new()?;
    let g = h / hkv;
    for &tk in &tks {
        let q = ctx.buffer(&random(h * tq * d, 1, es))?;
        let k = ctx.buffer(&random(hkv * tk * d, 2, es))?;
        let v = ctx.buffer(&random(hkv * tk * d, 3, es))?;
        let s32 = 1.0 / (d as f32).sqrt();
        let scale = if es == 4 { s32 } else { f32::from_bits(u32::from(bf16_of(s32)) << 16) };
        let p = AttnParams { b: 1, h: h as u32, hkv: hkv as u32, tq: tq as u32, tk: tk as u32, d: d as u32, offset: (tk - tq) as u32, window: 0, masked: 1, scale, kv_hs: (tk * d) as u32 };
        let pb = p.to_bytes();
        let part_bytes = AttnParams::BOUND_GROUPS * 3 * 4;
        let bound: Buffer = ctx.empty::<u8>(part_bytes + 4)?;
        let (bpart, bfinal) = (ctx.pipeline(&format!("attn_bound_part_{dt}"))?, ctx.pipeline("attn_bound_final")?);
        let t_bound = gpu(&ctx, |enc| {
            enc.set_pipeline(&bpart);
            enc.set_buffer(0, &q, 0);
            enc.set_buffer(1, &k, 0);
            enc.set_buffer(2, &v, 0);
            enc.set_buffer(3, &bound, 0);
            enc.set_bytes(4, &pb);
            enc.dispatch_threadgroups(MTLSize::x(AttnParams::BOUND_GROUPS), MTLSize::x(THREADGROUP));
            enc.memory_barrier_buffers();
            enc.set_pipeline(&bfinal);
            enc.set_buffer(0, &bound, 0);
            enc.set_buffer(1, &bound, part_bytes);
            enc.set_bytes(2, &pb);
            enc.set_value(3, 1e37f32);
            enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
        })?;
        let mut flag = [0u32];
        bound.read(part_bytes / 4, &mut flag)?; // offset in elements
        println!("{dt} tk {tk} tq {tq} H {h} Hkv {hkv} D {d}: bound {:.2} ms, causal skip {}", t_bound * 1e3, flag[0] == 1);
        let mut first: Option<Vec<u8>> = None;
        let row_bytes = h * tk * es;
        let tcs: Vec<usize> = rows.clone().unwrap_or_else(|| budgets.iter().map(|&mib| (mib << 20) / row_bytes).collect());
        for tc in tcs {
            let tc = tc.clamp(1, tq);
            let sc = ctx.empty::<u8>(h * tc * tk * es)?;
            for pv in &pvs {
                let &(name, infix, bm, bn, tx, ty) = PV.iter().find(|c| c.0 == pv).ok_or("unknown --pv")?;
                let (scores, softmax, pvp) =
                    (ctx.pipeline(&format!("attn_scores_mm_{dt}"))?, ctx.pipeline(&format!("attn_softmax_mm_{dt}"))?, ctx.pipeline(&format!("attn_pv_mm_{infix}{dt}"))?);
                let out = ctx.empty::<u8>(h * tq * d * es)?;
                let (mut ts, mut tsm, mut tpv, mut passes) = (0.0, 0.0, 0.0, 0);
                for i0 in (0..tq).step_by(tc).take(max_passes) {
                    let c = tc.min(tq - i0);
                    let (i0u, cu) = (i0 as u32, c as u32);
                    ts += gpu(&ctx, |enc| {
                        enc.set_pipeline(&scores);
                        enc.set_buffer(0, &q, 0);
                        enc.set_buffer(1, &k, 0);
                        enc.set_buffer(2, &sc, 0);
                        enc.set_bytes(3, &pb);
                        enc.set_value(4, i0u);
                        enc.set_value(5, cu);
                        enc.set_buffer(6, &bound, part_bytes);
                        enc.set_value(7, 7u32);
                        enc.dispatch_threadgroups(MTLSize::new(tk.div_ceil(Mm::TILE_N), (g * c).div_ceil(Mm::TILE_M), hkv), MTLSize::new(Mm::THREADS_X, Mm::THREADS_Y, 1));
                    })?;
                    tsm += gpu(&ctx, |enc| {
                        enc.set_pipeline(&softmax);
                        enc.set_buffer(0, &sc, 0);
                        enc.set_bytes(1, &pb);
                        enc.set_value(2, i0u);
                        enc.set_value(3, cu);
                        enc.set_buffer(4, &bound, part_bytes);
                        enc.dispatch_threadgroups(MTLSize::x(h * c), MTLSize::x(THREADGROUP));
                    })?;
                    tpv += gpu(&ctx, |enc| {
                        enc.set_pipeline(&pvp);
                        enc.set_buffer(0, &sc, 0);
                        enc.set_buffer(1, &v, 0);
                        enc.set_buffer(2, &out, 0);
                        enc.set_bytes(3, &pb);
                        enc.set_value(4, i0u);
                        enc.set_value(5, cu);
                        enc.set_buffer(6, &bound, part_bytes);
                        enc.set_value(7, 7u32);
                        enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(bn), (g * c).div_ceil(bm), hkv), MTLSize::new(tx, ty, 1));
                    })?;
                    passes += 1;
                }
                let total_passes = tq.div_ceil(tc);
                let x = total_passes as f64 / passes as f64; // extrapolated to the whole chunk
                let mut bits = vec![0u8; h * tq * d * es];
                out.read(0, &mut bits)?;
                let same = if passes == total_passes {
                    match &first {
                        None => {
                            first = Some(bits);
                            "reference".to_string()
                        }
                        Some(f) => if *f == bits { "identical".into() } else { format!("DIFFERENT ({} elements)", f.iter().zip(&bits).filter(|(a, b)| a != b).count()) },
                    }
                } else {
                    "partial run".into()
                };
                let pv_groups = d.div_ceil(bn) * (g * tc).div_ceil(bm) * hkv;
                println!(
                    "  scratch {:>5} MiB tc {tc:>4} ({total_passes:>4} passes) pv {name:<5} ({pv_groups:>5} tg x {:>3} thr): scores {:>8.1} softmax {:>8.1} pv {:>8.1} total {:>8.1} ms/layer; {same}",
                    (h * tc * tk * es) >> 20,
                    tx * ty,
                    ts * x * 1e3,
                    tsm * x * 1e3,
                    tpv * x * 1e3,
                    (ts + tsm + tpv) * x * 1e3 + t_bound * 1e3
                );
            }
        }
    }
    Ok(())
}
