//! Vision encoders (docs/VISION.md §4, §6): on synthetic `qwen3vl_merger` mmproj files (BF16 and
//! Q8_0 weights) the encoder is GPU == CPU bit for bit under `ExecMode::Exact`, its output grid
//! and shape follow the token grid, and it depends on the image content and position. The
//! real-checkpoint check is `#[ignore]`d (`RUSTMLX_QWEN_MMPROJ=/path/mmproj.gguf`).

use reference::dtype::Dtype as RDtype;
use rustmlx::gguf::{ArrayValue, GgmlType, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::image::RgbImage;
use rustmlx::vision::{ProjectorKind, VisionModel};
use rustmlx::Device;
use std::path::Path;

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * s).collect()
    }
}

struct T {
    name: String,
    ty: GgmlType,
    dims: Vec<usize>,
    data: Vec<u8>,
    /// the values the file holds (after BF16 / Q8_0 rounding), innermost dimension first
    vals: Vec<f32>,
}

fn f32t(name: &str, dims: &[usize], v: &[f32]) -> T {
    T { name: name.into(), ty: GgmlType::F32, dims: dims.to_vec(), data: v.iter().flat_map(|x| x.to_le_bytes()).collect(), vals: v.to_vec() }
}

fn bf16t(name: &str, dims: &[usize], v: &[f32]) -> T {
    let data = v.iter().flat_map(|&x| (RDtype::BF16.store(x) as u16).to_le_bytes()).collect();
    let vals = v.iter().map(|&x| RDtype::BF16.load(RDtype::BF16.store(x))).collect();
    T { name: name.into(), ty: GgmlType::BF16, dims: dims.to_vec(), data, vals }
}

/// Q8_0 blocks of 32: f16 scale `max|x| / 127`, then 32 rounded int8 values.
fn q80t(name: &str, dims: &[usize], v: &[f32]) -> T {
    let mut data = Vec::new();
    let mut vals = Vec::new();
    for b in v.chunks(32) {
        let amax = b.iter().fold(0f32, |m, x| m.max(x.abs()));
        let d = amax / 127.0;
        let dbits = RDtype::F16.store(d) as u16;
        let dq = RDtype::F16.load(dbits as u32);
        data.extend_from_slice(&dbits.to_le_bytes());
        for &x in b {
            let q = if dq == 0.0 { 0 } else { (x / dq).round().clamp(-127.0, 127.0) as i8 };
            data.push(q as u8);
            vals.push(q as f32 * dq);
        }
    }
    T { name: name.into(), ty: GgmlType::Q8_0, dims: dims.to_vec(), data, vals }
}

struct Dims {
    e: usize,
    heads: usize,
    ff: usize,
    layers: usize,
    patch: usize,
    side: usize,
    proj: usize,
}

const SMALL: Dims = Dims { e: 32, heads: 4, ff: 64, layers: 2, patch: 4, side: 4, proj: 24 };

fn write_qwen_mmproj(path: &Path, d: &Dims, quant: bool, seed: u64) -> std::collections::HashMap<String, Vec<f32>> {
    let mut r = Rng(seed);
    let mat = |r: &mut Rng, name: &str, inp: usize, out: usize| -> T {
        let v = r.vec(inp * out, 1.0 / (inp as f32).sqrt());
        if quant { q80t(name, &[inp, out], &v) } else { bf16t(name, &[inp, out], &v) }
    };
    let (e, p) = (d.e, d.patch);
    let mut ts = vec![
        f32t("v.patch_embd.weight", &[p, p, 3, e], &r.vec(p * p * 3 * e, 0.2)),
        f32t("v.patch_embd.weight.1", &[p, p, 3, e], &r.vec(p * p * 3 * e, 0.2)),
        f32t("v.patch_embd.bias", &[e], &r.vec(e, 0.1)),
        f32t("v.position_embd.weight", &[e, d.side * d.side], &r.vec(e * d.side * d.side, 0.5)),
    ];
    for i in 0..d.layers {
        let b = format!("v.blk.{i}");
        let ln = |r: &mut Rng, n: &str| -> [T; 2] {
            let w: Vec<f32> = r.vec(e, 0.2).iter().map(|x| 1.0 + x).collect();
            [f32t(&format!("{n}.weight"), &[e], &w), f32t(&format!("{n}.bias"), &[e], &r.vec(e, 0.1))]
        };
        ts.extend(ln(&mut r, &format!("{b}.ln1")));
        ts.push(mat(&mut r, &format!("{b}.attn_qkv.weight"), e, 3 * e));
        ts.push(f32t(&format!("{b}.attn_qkv.bias"), &[3 * e], &r.vec(3 * e, 0.1)));
        ts.push(mat(&mut r, &format!("{b}.attn_out.weight"), e, e));
        ts.push(f32t(&format!("{b}.attn_out.bias"), &[e], &r.vec(e, 0.1)));
        ts.extend(ln(&mut r, &format!("{b}.ln2")));
        ts.push(mat(&mut r, &format!("{b}.ffn_up.weight"), e, d.ff));
        ts.push(f32t(&format!("{b}.ffn_up.bias"), &[d.ff], &r.vec(d.ff, 0.1)));
        ts.push(mat(&mut r, &format!("{b}.ffn_down.weight"), d.ff, e));
        ts.push(f32t(&format!("{b}.ffn_down.bias"), &[e], &r.vec(e, 0.1)));
    }
    ts.push(f32t("v.post_ln.weight", &[e], &vec![1.0; e]));
    ts.push(f32t("v.post_ln.bias", &[e], &r.vec(e, 0.1)));
    ts.push(mat(&mut r, "mm.0.weight", 4 * e, 4 * e));
    ts.push(f32t("mm.0.bias", &[4 * e], &r.vec(4 * e, 0.1)));
    ts.push(mat(&mut r, "mm.2.weight", 4 * e, d.proj));
    ts.push(f32t("mm.2.bias", &[d.proj], &r.vec(d.proj, 0.1)));
    let u = |v: usize| Value::U32(v as u32);
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("clip".into())),
        ("clip.has_vision_encoder".into(), Value::Bool(true)),
        ("clip.projector_type".into(), Value::String("qwen3vl_merger".into())),
        ("clip.vision.image_size".into(), u(d.side * p)),
        ("clip.vision.patch_size".into(), u(p)),
        ("clip.vision.embedding_length".into(), u(e)),
        ("clip.vision.feed_forward_length".into(), u(d.ff)),
        ("clip.vision.block_count".into(), u(d.layers)),
        ("clip.vision.attention.head_count".into(), u(d.heads)),
        ("clip.vision.projection_dim".into(), u(d.proj)),
        ("clip.vision.attention.layer_norm_epsilon".into(), Value::F32(1e-6)),
        ("clip.vision.image_mean".into(), Value::Array(ArrayValue::F32(vec![0.5; 3]))),
        ("clip.vision.image_std".into(), Value::Array(ArrayValue::F32(vec![0.5; 3]))),
        ("clip.vision.spatial_merge_size".into(), u(2)),
        ("clip.use_gelu".into(), Value::Bool(true)),
    ];
    let specs = ts.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap_or_else(|e| panic!("{e}")));
    let mut w = GgufWriter::new(f, &md, specs).unwrap_or_else(|e| panic!("{e}"));
    for t in &ts {
        w.write_tensor(&t.data).unwrap_or_else(|e| panic!("{e}"));
    }
    w.finish().unwrap_or_else(|e| panic!("{e}"));
    ts.into_iter().map(|t| (t.name, t.vals)).collect()
}

fn tmp(name: &str) -> TmpPath {
    TmpPath::new("rustmlx-vision", name)
}

fn test_image(w: u32, h: u32, salt: u32) -> RgbImage {
    let pixels = (0..w * h * 3).map(|i| ((i * 37 + salt * 101 + (i / 3 / w) * 13) % 251) as u8).collect();
    RgbImage { width: w, height: h, pixels }
}

fn bits(m: &VisionModel, img: &RgbImage) -> (Vec<u32>, usize, usize) {
    let e = m.encode(img).unwrap_or_else(|e| panic!("{e}"));
    let v = e.embeds.to_vec().unwrap_or_else(|e| panic!("{e}"));
    (v.iter().map(|x| x.to_bits()).collect(), e.nx, e.ny)
}

fn check_gpu_cpu(quant: bool) {
    let path = tmp(if quant { "q8.gguf" } else { "bf16.gguf" });
    write_qwen_mmproj(&path, &SMALL, quant, 7);
    let gpu = VisionModel::load(&path, Device::Gpu).unwrap_or_else(|e| panic!("{e}"));
    let cpu = VisionModel::load(&path, Device::Cpu).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(gpu.config.kind, ProjectorKind::Qwen3Vl);
    // 40 x 24 -> aligned to 8 = 5 x 3 tokens on the default limits scaled to this patch size
    for (w, h) in [(40, 24), (16, 16), (64, 40)] {
        let img = test_image(w, h, w + h);
        let (g, nx, ny) = bits(&gpu, &img);
        let (c, cnx, cny) = bits(&cpu, &img);
        assert_eq!((nx, ny), (cnx, cny));
        assert_eq!(g.len(), nx * ny * SMALL.proj, "{w}x{h}: one row of projection_dim per token");
        let diff = g.iter().zip(&c).filter(|(a, b)| a != b).count();
        assert_eq!(diff, 0, "{w}x{h} (quant {quant}): GPU != CPU in {diff} of {} values", g.len());
        assert!(g.iter().all(|&b| f32::from_bits(b).is_finite()));
    }
}

#[test]
fn qwen_encoder_gpu_equals_cpu_bf16() {
    check_gpu_cpu(false);
}

#[test]
fn qwen_encoder_gpu_equals_cpu_q8_0() {
    check_gpu_cpu(true);
}

/// The output must change when one pixel changes, and token rows follow the grid: a mirrored
/// image is not the same embedding (positions matter).
#[test]
fn qwen_encoder_depends_on_content_and_position() {
    let path = tmp("dep.gguf");
    write_qwen_mmproj(&path, &SMALL, false, 11);
    let m = VisionModel::load(&path, Device::Gpu).unwrap_or_else(|e| panic!("{e}"));
    let img = test_image(32, 32, 3);
    let (a, _, _) = bits(&m, &img);
    let mut one = img.clone();
    one.pixels[0] ^= 0x40;
    let (b, _, _) = bits(&m, &one);
    assert_ne!(a, b, "a changed pixel must change the embedding");
    let mut mirrored = img.clone();
    for y in 0..32 {
        for x in 0..32 {
            for c in 0..3 {
                mirrored.pixels[(y * 32 + x) * 3 + c] = img.pixels[(y * 32 + 31 - x) * 3 + c];
            }
        }
    }
    let (mi, _, _) = bits(&m, &mirrored);
    assert_ne!(a, mi);
}

#[test]
fn mmproj_errors_are_clear() {
    let path = tmp("not_clip.gguf");
    let md = vec![("general.architecture".to_string(), Value::String("llama".into()))];
    let f = std::fs::File::create(&path).unwrap_or_else(|e| panic!("{e}"));
    GgufWriter::new(f, &md, vec![]).and_then(|w| w.finish()).unwrap_or_else(|e| panic!("{e}"));
    let err = VisionModel::load(&path, Device::Cpu).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("clip"), "{err}");
}

/// Real checkpoint: GPU == CPU on a small image (`RUSTMLX_QWEN_MMPROJ`).
#[test]
#[ignore]
fn real_qwen_mmproj_gpu_equals_cpu() {
    let Ok(p) = std::env::var("RUSTMLX_QWEN_MMPROJ") else { return };
    let gpu = VisionModel::load(&p, Device::Gpu).unwrap_or_else(|e| panic!("{e}"));
    let cpu = VisionModel::load(&p, Device::Cpu).unwrap_or_else(|e| panic!("{e}"));
    let img = test_image(67, 45, 1);
    let (g, nx, ny) = bits(&gpu, &img);
    let (c, _, _) = bits(&cpu, &img);
    assert_eq!((nx, ny), (4, 3));
    assert_eq!(g, c);
}

// ---------------------------------------------------------------------------------------
// Independent f64 forward written from the model description (docs/VISION.md §4.1), so a
// wrong patch order, RoPE pairing, position interpolation or merger layout cannot pass.

type W = std::collections::HashMap<String, Vec<f64>>;

fn bf(x: f64) -> f64 {
    RDtype::BF16.load(RDtype::BF16.store(x as f32)) as f64
}

/// `y[o] = sum_i w[o * inp + i] * bf16(x[i]) + b[o]` (the encoder rounds matmul inputs to BF16).
fn lin(w: &W, name: &str, x: &[f64], round_in: bool) -> Vec<f64> {
    let wt = &w[&format!("{name}.weight")];
    let b = &w[&format!("{name}.bias")];
    let inp = x.len();
    (0..b.len()).map(|o| (0..inp).map(|i| wt[o * inp + i] * if round_in { bf(x[i]) } else { x[i] }).sum::<f64>() + b[o]).collect()
}

fn layer_norm(x: &[f64], w: &[f64], b: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    x.iter().enumerate().map(|(i, v)| (v - mean) / (var + 1e-6).sqrt() * w[i] + b[i]).collect()
}

fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

fn naive_qwen(w: &W, d: &Dims, planar: &[f32], iw: usize, ih: usize) -> Vec<f64> {
    let (e, p, hd) = (d.e, d.patch, d.e / d.heads);
    let (gw, gh) = (iw / p, ih / p);
    // sequence: merged rows, merged columns, then the 2x2 block
    let mut seq = Vec::new();
    for ty in 0..gh / 2 {
        for tx in 0..gw / 2 {
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                seq.push((2 * ty + dy, 2 * tx + dx));
            }
        }
    }
    let interp = |i: usize, n_out: usize| -> (usize, usize, f64) {
        let s = if n_out > 1 { i as f64 * (d.side - 1) as f64 / (n_out - 1) as f64 } else { 0.0 };
        let x0 = s.floor() as usize;
        (x0, (x0 + 1).min(d.side - 1), s - x0 as f64)
    };
    let (k0, k1, kb, pt) = (&w["v.patch_embd.weight"], &w["v.patch_embd.weight.1"], &w["v.patch_embd.bias"], &w["v.position_embd.weight"]);
    let mut x: Vec<Vec<f64>> = seq
        .iter()
        .map(|&(py, px)| {
            let (y0, y1, dy) = interp(py, gh);
            let (x0, x1, dx) = interp(px, gw);
            (0..e)
                .map(|o| {
                    let mut acc = kb[o];
                    for c in 0..3 {
                        for ky in 0..p {
                            for kx in 0..p {
                                let pix = planar[c * iw * ih + (py * p + ky) * iw + px * p + kx] as f64;
                                let wi = ((o * 3 + c) * p + ky) * p + kx;
                                acc += (k0[wi] + k1[wi]) * pix;
                            }
                        }
                    }
                    let t = |yy: usize, xx: usize| pt[(yy * d.side + xx) * e + o];
                    acc + t(y0, x0) * (1.0 - dx) * (1.0 - dy) + t(y0, x1) * dx * (1.0 - dy) + t(y1, x0) * (1.0 - dx) * dy + t(y1, x1) * dx * dy
                })
                .collect()
        })
        .collect();
    let n = seq.len();
    let (half, quarter) = (hd / 2, hd / 4);
    let rope = |v: &mut [f64], (py, px): (usize, usize)| {
        for j in 0..half {
            let k = j % quarter;
            let pos = if j < quarter { py } else { px } as f64;
            let ang = pos * 10000f64.powf(-2.0 * k as f64 / half as f64);
            let (a, b) = (v[j], v[j + half]);
            v[j] = a * ang.cos() - b * ang.sin();
            v[j + half] = b * ang.cos() + a * ang.sin();
        }
    };
    for l in 0..d.layers {
        let b = format!("v.blk.{l}");
        let qkv: Vec<Vec<f64>> = x.iter().map(|r| lin(w, &format!("{b}.attn_qkv"), &layer_norm(r, &w[&format!("{b}.ln1.weight")], &w[&format!("{b}.ln1.bias")]), true)).collect();
        let mut att = vec![vec![0f64; e]; n];
        for h in 0..d.heads {
            let get = |t: usize, part: usize| -> Vec<f64> {
                let mut v = qkv[t][part * e + h * hd..part * e + (h + 1) * hd].to_vec();
                if part < 2 {
                    rope(&mut v, seq[t]);
                }
                v
            };
            for (i, row) in att.iter_mut().enumerate() {
                let q = get(i, 0);
                let s: Vec<f64> = (0..n).map(|j| q.iter().zip(get(j, 1)).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt()).collect();
                let m = s.iter().cloned().fold(f64::MIN, f64::max);
                let z: f64 = s.iter().map(|v| (v - m).exp()).sum();
                for (j, sj) in s.iter().enumerate() {
                    let pj = (sj - m).exp() / z;
                    for (o, vv) in get(j, 2).iter().enumerate() {
                        row[h * hd + o] += pj * vv;
                    }
                }
            }
        }
        for (xi, ai) in x.iter_mut().zip(&att) {
            for (xf, of) in xi.iter_mut().zip(lin(w, &format!("{b}.attn_out"), ai, true)) {
                *xf += of;
            }
            let hn = layer_norm(xi, &w[&format!("{b}.ln2.weight")], &w[&format!("{b}.ln2.bias")]);
            let up: Vec<f64> = lin(w, &format!("{b}.ffn_up"), &hn, true).into_iter().map(gelu).collect();
            for (xf, df) in xi.iter_mut().zip(lin(w, &format!("{b}.ffn_down"), &up, true)) {
                *xf += df;
            }
        }
    }
    let mut out = Vec::new();
    for t in 0..n / 4 {
        let cat: Vec<f64> = (0..4).flat_map(|k| layer_norm(&x[4 * t + k], &w["v.post_ln.weight"], &w["v.post_ln.bias"])).collect();
        let h: Vec<f64> = lin(w, "mm.0", &cat, true).into_iter().map(gelu).collect();
        out.extend(lin(w, "mm.2", &h, true));
    }
    out
}

#[test]
fn qwen_encoder_matches_independent_f64_forward() {
    let path = tmp("sem.gguf");
    let w32 = write_qwen_mmproj(&path, &SMALL, false, 23);
    let w: W = w32.into_iter().map(|(k, v)| (k, v.into_iter().map(f64::from).collect())).collect();
    let m = VisionModel::load(&path, Device::Gpu).unwrap_or_else(|e| panic!("{e}"));
    let img = test_image(40, 24, 9);
    let planar = rustmlx::vision::preprocess::normalize_planar(&img, [0.5; 3], [0.5; 3]);
    let want = naive_qwen(&w, &SMALL, &planar, 40, 24);
    let (got, nx, ny) = bits(&m, &img);
    assert_eq!((nx, ny), (5, 3));
    let got: Vec<f64> = got.iter().map(|&b| f32::from_bits(b) as f64).collect();
    assert_eq!(got.len(), want.len());
    let rms = |v: &mut dyn Iterator<Item = f64>| -> f64 { let (s, n) = v.fold((0.0, 0usize), |(s, n), x| (s + x * x, n + 1)); (s / n as f64).sqrt() };
    let err = rms(&mut got.iter().zip(&want).map(|(a, b)| a - b)) / rms(&mut want.iter().copied());
    eprintln!("relative RMS error vs f64 forward: {err:e}");
    assert!(err < 1e-5, "relative RMS error {err:e} against the f64 forward");
}

/// A 24-bit BMP file of `w x h` pixels (rows bottom-up, padded to 4 bytes).
fn bmp(w: usize, h: usize) -> Vec<u8> {
    let row = (w * 3).div_ceil(4) * 4;
    let size = 54 + row * h;
    let mut b = Vec::with_capacity(size);
    b.extend_from_slice(b"BM");
    b.extend_from_slice(&(size as u32).to_le_bytes());
    b.extend_from_slice(&[0; 4]);
    b.extend_from_slice(&54u32.to_le_bytes());
    b.extend_from_slice(&40u32.to_le_bytes());
    b.extend_from_slice(&(w as i32).to_le_bytes());
    b.extend_from_slice(&(h as i32).to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&24u16.to_le_bytes());
    b.extend_from_slice(&[0; 24]);
    for y in 0..h {
        for x in 0..w {
            b.extend_from_slice(&[((x * 7 + y) % 256) as u8, ((x / 3) % 256) as u8, ((y * 31) % 256) as u8]);
        }
        b.resize(b.len() + row - w * 3, 0);
    }
    b
}

/// Extreme aspect ratios: the sizing rule is not idempotent at the max-pixels clamp (17005 x 8
/// sizes to 16960 x 8, which would size again to 16936 x 8), so the planned grid must be the one
/// encoded: prepare + ensure agree on the token count.
#[test]
fn extreme_aspect_ratios_keep_the_planned_grid() {
    let path = tmp("aspect.gguf");
    write_qwen_mmproj(&path, &SMALL, false, 5);
    let vm = VisionModel::load(&path, Device::Gpu).unwrap_or_else(|e| panic!("{e}"));
    let rule = vm.config.size;
    let once = rustmlx::vision::preprocess::target_size(17005, 8, &rule).unwrap_or((0, 0));
    let twice = rustmlx::vision::preprocess::target_size(once.0, once.1, &rule).unwrap_or((0, 0));
    assert_ne!(once, twice, "the case must exercise the non-idempotent clamp");
    let store = rustmlx::vision::media::MediaStore::with_encoder(1, 1 << 30, vm);
    for (w, h) in [(17005, 8), (8, 17005), (17005, 3)] {
        let (mut p, ids) = store.prepare(&bmp(w, h)).unwrap_or_else(|e| panic!("{w}x{h}: {e}"));
        store.ensure(&mut p).unwrap_or_else(|e| panic!("{w}x{h}: {e}"));
        assert_eq!(p.entry.as_ref().map(|e| e.n_tokens()), Some(ids.len()), "{w}x{h}");
    }
}

/// The same on the real Gemma 4 projector (align 48, 280 tokens): 20000 x 60 plans 305 tokens
/// (`RUSTMLX_GEMMA_MMPROJ=/path/mmproj.gguf`).
#[test]
#[ignore]
fn real_gemma_extreme_aspect_ratios_keep_the_planned_grid() {
    let Ok(p) = std::env::var("RUSTMLX_GEMMA_MMPROJ") else { return };
    let vm = VisionModel::load(&p, Device::Gpu).unwrap_or_else(|e| panic!("{e}"));
    let store = rustmlx::vision::media::MediaStore::with_encoder(1, 1 << 30, vm);
    for (w, h) in [(20000, 60), (60, 20000)] {
        let (mut pi, ids) = store.prepare(&bmp(w, h)).unwrap_or_else(|e| panic!("{w}x{h}: {e}"));
        assert_eq!(ids.len(), 305);
        store.ensure(&mut pi).unwrap_or_else(|e| panic!("{w}x{h}: {e}"));
    }
}
