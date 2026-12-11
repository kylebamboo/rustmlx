//! Synthetic checkpoints in Hugging Face / mlx-lm layout and their GGUF conversion the way
//! llama.cpp's `convert_hf_to_gguf.py` writes them (names, F32 1-D tensors and routers, and
//! for `qwen35` the A_log, conv, norm and value-head transforms), written with
//! `rustmlx::gguf_write`.

use super::*;
use rustmlx::gguf::{ArrayValue, GgmlType, Value};
use rustmlx::gguf_write::{GgufWriter, TensorSpec};

pub(crate) const V: usize = 96;
pub(crate) const H: usize = 4;
pub(crate) const HKV: usize = 2;
pub(crate) const HD: usize = 32;

/// A tensor: Hugging Face name, f32 values (already representable in `dt`), row-major shape,
/// stored dtype.
#[derive(Clone)]
pub(crate) struct Tensor {
    pub name: String,
    pub v: Vec<f32>,
    pub shape: Vec<usize>,
    pub dt: Dtype,
}

pub(crate) struct Synth {
    pub r: Rng,
    pub ts: Vec<Tensor>,
}

impl Synth {
    pub(crate) fn new(seed: u64) -> Synth {
        Synth { r: Rng::new(seed), ts: vec![] }
    }

    /// A tensor of U(center - sc, center + sc) values rounded to `dt`.
    pub(crate) fn add(&mut self, name: &str, shape: &[usize], sc: f32, center: f32, dt: Dtype) {
        let n: usize = shape.iter().product();
        let v = (0..n).map(|_| dt.load(dt.store(center + self.r.uniform(-sc, sc)))).collect();
        self.ts.push(Tensor { name: name.into(), v, shape: shape.to_vec(), dt });
    }

    /// Write `config.json` and `model.safetensors` to a fresh temp directory.
    pub(crate) fn save_dir(&self, config: &str, tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rustmlx-gguf-moe-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        let arrays: Vec<(String, Array)> = self.ts.iter().map(|t| (t.name.clone(), Array::from_slice(&t.v, &t.shape, Device::Cpu).unwrap().astype(t.dt))).collect();
        let refs: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (n.as_str(), a)).collect();
        rustmlx::safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
        dir
    }
}

/// One GGUF tensor to write: name, type, ggml dims (innermost first), bytes.
pub(crate) struct GTensor {
    pub name: String,
    pub ty: GgmlType,
    pub dims: Vec<usize>,
    pub data: Vec<u8>,
}

/// F32 (`F32`), BF16 bits, or block-quantised `ty` bytes of row-major values with last axis K.
pub(crate) fn gt(name: &str, v: &[f32], shape: &[usize], ty: GgmlType) -> GTensor {
    let data = match ty {
        GgmlType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        GgmlType::BF16 => v.iter().flat_map(|&x| (Dtype::BF16.store(x) as u16).to_le_bytes()).collect(),
        t => rustmlx::gguf_quantize::encode(t, v, *shape.last().unwrap(), 1, None).unwrap(),
    };
    GTensor { name: name.into(), ty, dims: shape.iter().rev().copied().collect(), data }
}

pub(crate) fn s(x: &str) -> Value {
    Value::String(x.into())
}

pub(crate) fn u(x: usize) -> Value {
    Value::U32(x as u32)
}

/// Write a GGUF file (metadata in order, then the tensors) and return its path.
pub(crate) fn write_gguf(md: &[(String, Value)], ts: Vec<GTensor>, tag: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("rustmlx-gguf-moe-{}-{tag}.gguf", std::process::id()));
    let specs = ts.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    let mut w = GgufWriter::new(f, md, specs).unwrap();
    for t in &ts {
        w.write_tensor(&t.data).unwrap();
    }
    w.finish().unwrap();
    path
}

/// The common `{arch}.*` keys of a decoder with `layers` layers, hidden `d`, MLP width `f`.
pub(crate) fn base_md(arch: &str, layers: usize, d: usize, f: usize) -> Vec<(String, Value)> {
    let k = |x: &str| format!("{arch}.{x}");
    vec![
        ("general.architecture".into(), s(arch)),
        (k("block_count"), u(layers)),
        (k("context_length"), u(4096)),
        (k("embedding_length"), u(d)),
        (k("feed_forward_length"), u(f)),
        (k("attention.head_count"), u(H)),
        (k("attention.head_count_kv"), u(HKV)),
        (k("attention.key_length"), u(HD)),
        (k("attention.value_length"), u(HD)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..V).map(|i| format!("t{i}")).collect()))),
    ]
}

/// llama.cpp's name of a Hugging Face tensor (`model.` prefix); `post` is the name of
/// `post_attention_layernorm` (`ffn_norm`, or `post_attention_norm` for qwen35).
pub(crate) fn gguf_name(hf: &str, post: &str) -> String {
    let top = [("model.embed_tokens.weight", "token_embd.weight"), ("model.norm.weight", "output_norm.weight"), ("lm_head.weight", "output.weight")];
    if let Some((_, g)) = top.iter().find(|(h, _)| *h == hf) {
        return g.to_string();
    }
    let rest = hf.strip_prefix("model.layers.").unwrap();
    let (i, part) = rest.split_once('.').unwrap();
    let map = [
        ("input_layernorm.weight", "attn_norm.weight".to_string()),
        ("post_attention_layernorm.weight", format!("{post}.weight")),
        ("self_attn.q_proj.weight", "attn_q.weight".into()),
        ("self_attn.k_proj.weight", "attn_k.weight".into()),
        ("self_attn.v_proj.weight", "attn_v.weight".into()),
        ("self_attn.q_proj.bias", "attn_q.bias".into()),
        ("self_attn.k_proj.bias", "attn_k.bias".into()),
        ("self_attn.v_proj.bias", "attn_v.bias".into()),
        ("self_attn.o_proj.weight", "attn_output.weight".into()),
        ("self_attn.q_norm.weight", "attn_q_norm.weight".into()),
        ("self_attn.k_norm.weight", "attn_k_norm.weight".into()),
        ("mlp.gate_proj.weight", "ffn_gate.weight".into()),
        ("mlp.up_proj.weight", "ffn_up.weight".into()),
        ("mlp.down_proj.weight", "ffn_down.weight".into()),
        ("mlp.gate.weight", "ffn_gate_inp.weight".into()),
        ("mlp.switch_mlp.gate_proj.weight", "ffn_gate_exps.weight".into()),
        ("mlp.switch_mlp.up_proj.weight", "ffn_up_exps.weight".into()),
        ("mlp.switch_mlp.down_proj.weight", "ffn_down_exps.weight".into()),
        ("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight".into()),
        ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight".into()),
        ("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight".into()),
        ("mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight".into()),
        ("linear_attn.in_proj_qkv.weight", "attn_qkv.weight".into()),
        ("linear_attn.in_proj_z.weight", "attn_gate.weight".into()),
        ("linear_attn.in_proj_b.weight", "ssm_beta.weight".into()),
        ("linear_attn.in_proj_a.weight", "ssm_alpha.weight".into()),
        ("linear_attn.conv1d.weight", "ssm_conv1d.weight".into()),
        ("linear_attn.dt_bias", "ssm_dt.bias".into()),
        ("linear_attn.A_log", "ssm_a".into()),
        ("linear_attn.norm.weight", "ssm_norm.weight".into()),
        ("linear_attn.out_proj.weight", "ssm_out.weight".into()),
    ];
    let (_, g) = map.iter().find(|(h, _)| *h == part).unwrap_or_else(|| panic!("no GGUF name for {hf}"));
    format!("blk.{i}.{g}")
}

/// Logits of `toks` (one call from an empty cache) as stored bits.
pub(crate) fn logits(m: &LlamaModel, toks: &[u32]) -> Vec<u32> {
    m.forward(toks, &mut m.new_cache(), false).unwrap().to_bits().unwrap()
}

pub(crate) fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.next_u32() % V as u32).collect()
}
