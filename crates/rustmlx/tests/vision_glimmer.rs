//! The `muse-glimmer-1.5` vision encoder (docs/VISION.md §4.3) on synthetic mmproj files: GPU == CPU
//! bit for bit under `ExecMode::Exact` (F32 and Q8_0 weights), and an independent f64 forward
//! written from the model description (raster order, window ids instead of a permutation) that the
//! encoder agrees with, while wrong variants of each design choice (split-half RoPE, swapped axes,
//! no windows, aligned-corner positions, spatial-outer shuffle) do not.

use reference::dtype::Dtype as RDtype;
use rustmlx::gguf::{ArrayValue, GgmlType, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};
use rustmlx::image::RgbImage;
use rustmlx::vision::{ProjectorKind, VisionModel};
use rustmlx::Device;
use std::collections::HashMap;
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
    /// the values the file holds, innermost dimension first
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

fn q80t(name: &str, dims: &[usize], v: &[f32]) -> T {
    let mut data = Vec::new();
    let mut vals = Vec::new();
    for b in v.chunks(32) {
        let d = b.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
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

#[derive(Clone, Copy)]
struct Dims {
    e: usize,
    heads: usize,
    ff: usize,
    layers: usize,
    patch: usize,
    side: usize,
    proj: usize,
}

/// 5 layers: windowed 0-2, then full attention on layer 3 (every 4th) and 4 (the last).
const SMALL: Dims = Dims { e: 32, heads: 2, ff: 64, layers: 5, patch: 4, side: 2, proj: 24 };

fn write_mmproj(path: &Path, d: &Dims, q8: bool, seed: u64) -> HashMap<String, Vec<f32>> {
    let mut r = Rng(seed);
    let (e, p) = (d.e, d.patch);
    let mat = |r: &mut Rng, name: &str, inp: usize, out: usize| -> T {
        let v = r.vec(inp * out, 1.0 / (inp as f32).sqrt());
        if q8 { q80t(name, &[inp, out], &v) } else { f32t(name, &[inp, out], &v) }
    };
    let mut ts = vec![
        f32t("v.patch_embd.weight", &[p, p, 3, e], &r.vec(p * p * 3 * e, 0.2)),
        f32t("v.patch_embd.weight.1", &[p, p, 3, e], &r.vec(p * p * 3 * e, 0.2)),
        f32t("v.position_embd.weight", &[e, d.side * d.side], &r.vec(e * d.side * d.side, 0.5)),
    ];
    let ln = |r: &mut Rng, n: &str| -> [T; 2] {
        let w: Vec<f32> = r.vec(e, 0.2).iter().map(|x| 1.0 + x).collect();
        [f32t(&format!("{n}.weight"), &[e], &w), f32t(&format!("{n}.bias"), &[e], &r.vec(e, 0.1))]
    };
    ts.extend(ln(&mut r, "v.pre_ln"));
    for i in 0..d.layers {
        let b = format!("v.blk.{i}");
        ts.extend(ln(&mut r, &format!("{b}.ln1")));
        for (n, out) in [("attn_q", e), ("attn_k", e), ("attn_v", e), ("attn_out", e)] {
            ts.push(mat(&mut r, &format!("{b}.{n}.weight"), e, out));
            ts.push(f32t(&format!("{b}.{n}.bias"), &[out], &r.vec(out, 0.1)));
        }
        ts.extend(ln(&mut r, &format!("{b}.ln2")));
        ts.push(mat(&mut r, &format!("{b}.ffn_up.weight"), e, d.ff));
        ts.push(f32t(&format!("{b}.ffn_up.bias"), &[d.ff], &r.vec(d.ff, 0.1)));
        ts.push(mat(&mut r, &format!("{b}.ffn_down.weight"), d.ff, e));
        ts.push(f32t(&format!("{b}.ffn_down.bias"), &[e], &r.vec(e, 0.1)));
    }
    ts.extend(ln(&mut r, "v.post_ln"));
    let adapter = [("mm.0.weight", 4 * e, 4 * e), ("mm.1.weight", 4 * e, 4 * e), ("mm.2.weight", 4 * e, d.proj)];
    for (n, inp, out) in adapter {
        ts.push(bf16t(n, &[inp, out], &r.vec(inp * out, 1.0 / (inp as f32).sqrt())));
    }
    let u = |v: usize| Value::U32(v as u32);
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("clip".into())),
        ("clip.has_vision_encoder".into(), Value::Bool(true)),
        ("clip.vision.projector_type".into(), Value::String("muse-glimmer-1.5".into())),
        ("clip.vision.image_size".into(), u(d.side * p)),
        ("clip.vision.patch_size".into(), u(p)),
        ("clip.vision.embedding_length".into(), u(e)),
        ("clip.vision.feed_forward_length".into(), u(d.ff)),
        ("clip.vision.block_count".into(), u(d.layers)),
        ("clip.vision.attention.head_count".into(), u(d.heads)),
        ("clip.vision.projection_dim".into(), u(d.proj)),
        ("clip.vision.attention.layer_norm_epsilon".into(), Value::F32(1e-5)),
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

fn test_image(w: u32, h: u32, salt: u32) -> RgbImage {
    let pixels = (0..w * h * 3).map(|i| ((i * 37 + salt * 101 + (i / 3 / w) * 13) % 251) as u8).collect();
    RgbImage { width: w, height: h, pixels }
}

fn encode(m: &VisionModel, img: &RgbImage) -> (Vec<f32>, usize, usize) {
    let e = m.encode_sized(img).unwrap_or_else(|e| panic!("{e}"));
    (e.embeds.to_vec().unwrap_or_else(|e| panic!("{e}")), e.nx, e.ny)
}

#[test]
fn glimmer_encoder_gpu_equals_cpu() {
    for q8 in [false, true] {
        let path = TmpPath::new("rustmlx-glimmer", "m.gguf");
        write_mmproj(&path, &SMALL, q8, 7);
        let gpu = VisionModel::load(&path, Device::Gpu).unwrap_or_else(|e| panic!("{e}"));
        let cpu = VisionModel::load(&path, Device::Cpu).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(gpu.config.kind, ProjectorKind::MuseGlimmer15);
        // 2 x 2 windows of patches (side 2): one window, a ragged grid, and several windows
        for (w, h) in [(16, 16), (24, 40), (40, 24), (32, 32)] {
            let img = test_image(w, h, w + h);
            let (g, nx, ny) = encode(&gpu, &img);
            let (c, cnx, cny) = encode(&cpu, &img);
            assert_eq!((nx, ny), (cnx, cny));
            assert_eq!((nx, ny), (w as usize / 8, h as usize / 8));
            assert_eq!(g.len(), nx * ny * SMALL.proj);
            let diff = g.iter().zip(&c).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(diff, 0, "{w}x{h} (q8 {q8}): GPU != CPU in {diff} of {} values", g.len());
            assert!(g.iter().all(|v| v.is_finite()));
        }
    }
}

// ---------------------------------------------------------------------------------------
// Independent f64 forward written from the model description, in raster order.

type W = HashMap<String, Vec<f64>>;

#[derive(Clone, Copy, Default)]
struct Mutation {
    split_half_rope: bool,
    swap_axes: bool,
    no_windows: bool,
    aligned_pos: bool,
    spatial_outer: bool,
}

fn lin(w: &W, name: &str, x: &[f64]) -> Vec<f64> {
    let (wt, b) = (&w[&format!("{name}.weight")], w.get(&format!("{name}.bias")));
    (0..wt.len() / x.len()).map(|o| (0..x.len()).map(|i| wt[o * x.len() + i] * x[i]).sum::<f64>() + b.map_or(0.0, |b| b[o])).collect()
}

fn layer_norm(x: &[f64], w: &[f64], b: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    x.iter().enumerate().map(|(i, v)| (v - mean) / (var + 1e-5).sqrt() * w[i] + b[i]).collect()
}

fn erf(x: f64) -> f64 {
    if x.abs() > 4.0 {
        return x.signum();
    }
    let (mut term, mut sum) = (x, x);
    for n in 1..80 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

fn naive(w: &W, d: &Dims, planar: &[f32], iw: usize, ih: usize, m: Mutation) -> Vec<f64> {
    let (e, p, hd) = (d.e, d.patch, d.e / d.heads);
    let (gw, gh) = (iw / p, ih / p);
    let n = gw * gh;
    let (k0, k1, pt) = (&w["v.patch_embd.weight"], &w["v.patch_embd.weight.1"], &w["v.position_embd.weight"]);
    let interp = |i: usize, out: usize| -> (usize, usize, f64) {
        let s = if m.aligned_pos {
            if out > 1 { i as f64 * (d.side - 1) as f64 / (out - 1) as f64 } else { 0.0 }
        } else {
            (i as f64 + 0.5) * d.side as f64 / out as f64 - 0.5
        };
        let x0 = s.floor().clamp(0.0, (d.side - 1) as f64) as usize;
        let x1 = (s.floor() as i64 + 1).clamp(0, d.side as i64 - 1) as usize;
        (x0, x1, (s - x0 as f64).clamp(0.0, 1.0))
    };
    let mut x: Vec<Vec<f64>> = (0..n)
        .map(|t| {
            let (py, px) = (t / gw, t % gw);
            let (y0, y1, dy) = interp(py, gh);
            let (x0, x1, dx) = interp(px, gw);
            (0..e)
                .map(|o| {
                    let mut acc = 0.0;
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
    x = x.iter().map(|r| layer_norm(r, &w["v.pre_ln.weight"], &w["v.pre_ln.bias"])).collect();
    let (half, quarter) = (hd / 2, hd / 4);
    let rope = |v: &mut [f64], t: usize| {
        let (cx, cy) = ((t % gw + 1) as f64, (t / gw + 1) as f64);
        let (first, second) = if m.swap_axes { (cy, cx) } else { (cx, cy) };
        for j in 0..half {
            let pos = if j < quarter { first } else { second };
            let ang = pos * 10000f64.powf(-2.0 * (j % quarter) as f64 / half as f64);
            let (i0, i1) = if m.split_half_rope { (j, j + half) } else { (2 * j, 2 * j + 1) };
            let (a, b) = (v[i0], v[i1]);
            v[i0] = a * ang.cos() - b * ang.sin();
            v[i1] = b * ang.cos() + a * ang.sin();
        }
    };
    let window = |t: usize| ((t / gw) / d.side, (t % gw) / d.side);
    for l in 0..d.layers {
        let b = format!("v.blk.{l}");
        let global = l == d.layers - 1 || (l + 1) % 4 == 0 || m.no_windows;
        let hn: Vec<Vec<f64>> = x.iter().map(|r| layer_norm(r, &w[&format!("{b}.ln1.weight")], &w[&format!("{b}.ln1.bias")])).collect();
        let proj = |name: &str| -> Vec<Vec<f64>> { hn.iter().map(|r| lin(w, &format!("{b}.{name}"), r)).collect() };
        let (mut q, mut k, v) = (proj("attn_q"), proj("attn_k"), proj("attn_v"));
        let mut att = vec![vec![0f64; e]; n];
        for h in 0..d.heads {
            let sl = |t: &mut Vec<f64>| -> Vec<f64> { t[h * hd..(h + 1) * hd].to_vec() };
            let (mut qh, mut kh): (Vec<Vec<f64>>, Vec<Vec<f64>>) = ((0..n).map(|t| sl(&mut q[t])).collect(), (0..n).map(|t| sl(&mut k[t])).collect());
            for t in 0..n {
                rope(&mut qh[t], t);
                rope(&mut kh[t], t);
            }
            for t in 0..n {
                let vis: Vec<usize> = (0..n).filter(|&s| global || window(s) == window(t)).collect();
                let sc: Vec<f64> = vis.iter().map(|&s| (0..hd).map(|i| qh[t][i] * kh[s][i]).sum::<f64>() / (hd as f64).sqrt()).collect();
                let mx = sc.iter().fold(f64::MIN, |a, &b| a.max(b));
                let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = ex.iter().sum();
                for (o, &s) in vis.iter().enumerate() {
                    for i in 0..hd {
                        att[t][h * hd + i] += ex[o] / z * v[s][h * hd + i];
                    }
                }
            }
        }
        for t in 0..n {
            let o = lin(w, &format!("{b}.attn_out"), &att[t]);
            x[t].iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let hn = layer_norm(&x[t], &w[&format!("{b}.ln2.weight")], &w[&format!("{b}.ln2.bias")]);
            let up: Vec<f64> = lin(w, &format!("{b}.ffn_up"), &hn).into_iter().map(gelu).collect();
            let dn = lin(w, &format!("{b}.ffn_down"), &up);
            x[t].iter_mut().zip(&dn).for_each(|(a, b)| *a += b);
        }
    }
    let x: Vec<Vec<f64>> = x.iter().map(|r| layer_norm(r, &w["v.post_ln.weight"], &w["v.post_ln.bias"])).collect();
    let mut out = Vec::new();
    for oy in 0..gh / 2 {
        for ox in 0..gw / 2 {
            let blk: Vec<&Vec<f64>> = [(0, 0), (0, 1), (1, 0), (1, 1)].iter().map(|&(ry, rx)| &x[(2 * oy + ry) * gw + 2 * ox + rx]).collect();
            // channel-outer: index c * 4 + s
            let flat: Vec<f64> = (0..4 * e).map(|i| if m.spatial_outer { blk[i / e][i % e] } else { blk[i % 4][i / 4] }).collect();
            let y: Vec<f64> = lin(w, "mm.0", &flat).into_iter().map(gelu).collect();
            let y: Vec<f64> = lin(w, "mm.1", &y).into_iter().map(gelu).collect();
            out.extend(lin(w, "mm.2", &y));
        }
    }
    out
}

fn rel_rms(a: &[f32], b: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - y).powi(2)).sum();
    let den: f64 = b.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

#[test]
fn glimmer_encoder_matches_an_independent_f64_forward_and_rejects_wrong_variants() {
    let path = TmpPath::new("rustmlx-glimmer", "ref.gguf");
    let vals = write_mmproj(&path, &SMALL, false, 21);
    let w: W = vals.into_iter().map(|(k, v)| (k, v.into_iter().map(f64::from).collect())).collect();
    let m = VisionModel::load(&path, Device::Gpu).unwrap_or_else(|e| panic!("{e}"));
    // 3 x 5 windows of 2 x 2 patches on a 6 x 10 patch grid, so interpolation (2 -> 6 / 10), partial
    // windows (none here) and the 4th-layer global attention are all exercised; the second image is ragged
    for (iw, ih, salt) in [(24usize, 40usize, 5u32), (40, 24, 9)] {
        let img = test_image(iw as u32, ih as u32, salt);
        let (got, ..) = encode(&m, &img);
        let planar: Vec<f32> = (0..3).flat_map(|c| (0..iw * ih).map(move |i| (c, i))).map(|(c, i)| (img.pixels[i * 3 + c] as f32 / 255.0 - 0.5) / 0.5).collect();
        let ok = rel_rms(&got, &naive(&w, &SMALL, &planar, iw, ih, Mutation::default()));
        assert!(ok < 2e-4, "{iw}x{ih}: relative RMS {ok:e}");
        for (name, mu) in [
            ("split-half RoPE", Mutation { split_half_rope: true, ..Default::default() }),
            ("swapped RoPE axes", Mutation { swap_axes: true, ..Default::default() }),
            ("no windows", Mutation { no_windows: true, ..Default::default() }),
            ("aligned-corner positions", Mutation { aligned_pos: true, ..Default::default() }),
            ("spatial-outer shuffle", Mutation { spatial_outer: true, ..Default::default() }),
        ] {
            let bad = rel_rms(&got, &naive(&w, &SMALL, &planar, iw, ih, mu));
            assert!(bad > 20.0 * ok.max(1e-5) && bad > 1e-3, "{iw}x{ih}: {name} must fail the check ({bad:e} vs {ok:e})");
        }
    }
}

#[test]
fn glimmer_token_grids_follow_the_aspect_ratio_cap() {
    // Sizes the reference server tokenised identically (681 / 236 / 957 prompt tokens with the template):
    // 800x500 -> 29 x 18 tokens, 300x200 -> 11 x 7, 1600x400 -> 57 x 14 (all with 159 template tokens);
    // a 4K frame is capped at 1024 tokens.
    let path = TmpPath::new("rustmlx-glimmer", "grid.gguf");
    let mut d = SMALL;
    d.patch = 14;
    d.e = 32;
    write_mmproj(&path, &d, false, 3);
    let m = VisionModel::load(&path, Device::Cpu).unwrap_or_else(|e| panic!("{e}"));
    for ((w, h), (nx, ny)) in [((800, 500), (29, 18)), ((300, 200), (11, 7)), ((1600, 400), (57, 14)), ((3840, 2160), (42, 24)), ((1, 1), (1, 1))] {
        let ((tw, th), grid) = m.grid(w, h).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((tw, th), (nx * 28, ny * 28), "{w}x{h}");
        assert_eq!(grid, (nx, ny), "{w}x{h}");
    }
}

#[test]
fn glimmer_limits_and_extreme_strips() {
    let path = TmpPath::new("rustmlx-glimmer", "lim.gguf");
    let mut d = SMALL;
    d.patch = 14;
    write_mmproj(&path, &d, false, 3);
    let mut m = VisionModel::load(&path, Device::Cpu).unwrap_or_else(|e| panic!("{e}"));
    // a minimum the sizing rule cannot honour is refused by name; 1 (the reference's floor) is fine
    let err = m.set_token_limits(Some(64), None).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("--image-min-tokens") && err.contains("muse-glimmer-1.5"), "{err}");
    m.set_token_limits(Some(1), Some(256)).unwrap_or_else(|e| panic!("{e}"));
    let ((_, _), (nx, ny)) = m.grid(800, 500).unwrap_or_else(|e| panic!("{e}"));
    assert!(nx * ny <= 256, "{nx}x{ny}");
    // strips: 714 cells wide fits under 1024, 2143 does not and says so
    m.set_token_limits(None, Some(1024)).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(m.grid(20000, 28).unwrap_or_else(|e| panic!("{e}")).1, (714, 1));
    let err = m.grid(60000, 28).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("1024-token cap"), "{err}");
}

#[test]
fn glimmer_without_blocks_is_refused() {
    let path = TmpPath::new("rustmlx-glimmer", "zero.gguf");
    let mut d = SMALL;
    d.layers = 0;
    write_mmproj(&path, &d, false, 3);
    let err = VisionModel::load(&path, Device::Cpu).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(err.contains("inconsistent vision hyper-parameters"), "{err}");
}
