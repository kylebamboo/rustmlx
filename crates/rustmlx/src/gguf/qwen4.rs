//! Qwen4 (`general.architecture = "qwen4exp"`) GGUF metadata parser and subsystem loader
//! (docs/FP_CONTRACT_QWEN4.md): Hyper-Connections (`hc_*`, `output_hc_*`), Lightning-Indexer
//! Sparse Attention (`indexer.*`), and N-gram Per-Layer Embeddings (`ple_*`, `per_layer_token_embd`).

use super::config::md_err;
use super::{GgmlType, Gguf, SUPPORTED_QUANT};
use crate::linear::LayerKind;
use crate::moe::{Experts, SharedExpert, SparseMoe};
use crate::nn::{Attention, Config, FeedForward, Linear, Mlp, Projections, RmsNorm};
use crate::qwen4::{
    HcMixer, PleConfig, PleLayer, PleTable, QsaIndexer, Qwen4Config, Qwen4Extra, Qwen4Layer,
    Qwen4MtpHead,
};
use crate::{Array, Dtype, Error, GgufFormat, Result};

/// Whether `gguf` is a `qwen4exp`-only tensor (handled by [`Gguf::load_qwen4_extra`] rather than
/// [`LlamaModel::from_weights`]).
pub(super) fn is_qwen4_tensor(gguf: &str, layers: usize) -> bool {
    if matches!(
        gguf,
        "output_hc_norm.weight"
            | "output_hc_down.weight"
            | "output_hc_up.weight"
            | "per_layer_token_embd.weight"
            | "per_layer_token_embd.scale"
    ) {
        return true;
    }
    let Some((l, rest)) = gguf.strip_prefix("blk.").and_then(|r| r.split_once('.')) else {
        return false;
    };
    let Ok(i) = l.parse::<usize>() else { return false };
    if i >= layers || l != i.to_string() {
        return false;
    }
    matches!(
        rest,
        "hc_attn_norm.weight"
            | "hc_attn_up.weight"
            | "hc_attn_down_inject.weight"
            | "hc_attn_down.weight"
            | "hc_attn_inject.weight"
            | "hc_ffn_norm.weight"
            | "hc_ffn_up.weight"
            | "hc_ffn_down_inject.weight"
            | "hc_ffn_down.weight"
            | "hc_ffn_inject.weight"
            | "indexer.q_proj.weight"
            | "indexer.k_proj.weight"
            | "indexer.q_norm.weight"
            | "indexer.k_norm.weight"
            | "ple_key.weight"
            | "ple_value.weight"
            | "ple_norm_key.weight"
            | "ple_norm_query.weight"
            | "ple_norm_conv.weight"
            | "ple_conv1d.weight"
    )
}

impl Gguf {
    fn u64_array_key(&self, key: &str, min_len: usize) -> Result<Option<Vec<u64>>> {
        let Some(v) = self.get(key) else { return Ok(None) };
        let arr = v.as_array().and_then(|a| a.to_u64s()).ok_or_else(|| md_err(format!("{key} must be a non-negative integer array")))?;
        if arr.len() < min_len {
            return Err(md_err(format!("{key} has {} entries, need at least {min_len}", arr.len())));
        }
        Ok(Some(arr))
    }

    pub(super) fn qwen4_config(&self, arch: &str, hidden_size: usize, layers: usize, rotary_dim: usize, layer_types: &[LayerKind]) -> Result<Qwen4Config> {
        let k = |s: &str| format!("{arch}.{s}");
        let need_pos = |s: &str| -> Result<usize> {
            let key = k(s);
            self.usize_key(&key)?.filter(|&v| v > 0).ok_or_else(|| md_err(format!("missing or zero {key}")))
        };
        let hc_count = need_pos("hyper_connection.count")?;
        if hc_count <= 1 {
            return Err(md_err(format!("{} must be > 1, got {hc_count}", k("hyper_connection.count"))));
        }
        let hc_low_rank = need_pos("hyper_connection.low_rank")?;
        let indexer_head_count = need_pos("attention.indexer.head_count")?;
        let indexer_key_length = need_pos("attention.indexer.key_length")?;
        if indexer_key_length < rotary_dim {
            return Err(md_err(format!("{} ({indexer_key_length}) < rotary_dim ({rotary_dim})", k("attention.indexer.key_length"))));
        }
        let indexer_top_k = need_pos("attention.indexer.top_k")?;

        let (compress_ratios, extra_mtp_r) = match self.get(&k("attention.compress_ratios")) {
            Some(v) if v.as_array().is_some() => {
                let raw = self.u64_array_key(&k("attention.compress_ratios"), layers)?.unwrap_or_default();
                let base = raw[..layers]
                    .iter()
                    .map(|&x| usize::try_from(x).map_err(|_| md_err("compress_ratio overflow")))
                    .collect::<Result<Vec<_>>>()?;
                let mr = raw
                    .get(layers)
                    .copied()
                    .map(|x| usize::try_from(x).map_err(|_| md_err("compress_ratio overflow")))
                    .transpose()?;
                (base, mr)
            }
            Some(v) => {
                let r = v.as_u64().and_then(|x| usize::try_from(x).ok()).ok_or_else(|| md_err(format!("{} must be a non-negative integer or array", k("attention.compress_ratios"))))?;
                (layer_types.iter().map(|&lt| if lt == LayerKind::Full { r } else { 0 }).collect(), Some(r))
            }
            None => (vec![0; layers], None),
        };
        let mut common_r = 0usize;
        for (i, (&r, &lt)) in compress_ratios.iter().zip(layer_types).enumerate() {
            if lt == LayerKind::Linear && r != 0 {
                return Err(md_err(format!("layer {i} is linear attention but has compress_ratio {r}")));
            }
            if r == 0 {
                continue;
            }
            if r == 1 || !indexer_top_k.is_multiple_of(r) {
                return Err(md_err(format!("QSA compress_ratio {r} must be > 1 and divide indexer.top_k {indexer_top_k}")));
            }
            if common_r != 0 && common_r != r {
                return Err(md_err(format!("QSA layers must share one compress_ratio, got {common_r} and {r}")));
            }
            common_r = r;
        }
        let mtp_compress_ratio = match extra_mtp_r {
            None => None,
            Some(0) => Some(0),
            Some(r) => {
                if r == 1 || !indexer_top_k.is_multiple_of(r) || (common_r != 0 && common_r != r) {
                    return Err(md_err(format!("QSA MTP compress_ratio {r} invalid or disagrees with {common_r}")));
                }
                Some(r)
            }
        };

        let ple = match self.get(&k("ple.layers")) {
            Some(v) => {
                let pls = v.as_array().and_then(|a| a.to_u64s()).ok_or_else(|| md_err(format!("{} must be an integer array", k("ple.layers"))))?;
                if pls.is_empty() {
                    None
                } else {
                    if pls.len() != 1 {
                        return Err(Error::Unsupported(format!("{} lists {} layers (only one PLE layer is supported)", k("ple.layers"), pls.len())));
                    }
                    let layer = usize::try_from(pls[0]).ok().filter(|&l| l < layers).ok_or_else(|| md_err(format!("PLE layer {} out of range 0..{layers}", pls[0])))?;
                    if layer_types[layer] != LayerKind::Linear {
                        return Err(md_err(format!("PLE layer {layer} must be a linear-attention layer")));
                    }
                    let ngram_size = need_pos("ple.ngram_size")?;
                    if ngram_size < 2 {
                        return Err(md_err(format!("{} must be >= 2, got {ngram_size}", k("ple.ngram_size"))));
                    }
                    let heads_per_ngram = need_pos("ple.heads_per_ngram")?;
                    let conv_kernel = need_pos("ple.conv_kernel")?;
                    let head_dim = need_pos("embedding_length_per_layer_input")?;
                    let n_heads = (ngram_size - 1)
                        .checked_mul(heads_per_ngram)
                        .ok_or_else(|| md_err("PLE n_heads overflow"))?;
                    if n_heads.checked_mul(head_dim) != Some(hidden_size) {
                        return Err(md_err(format!("PLE width {n_heads} * {head_dim} != embedding_length {hidden_size}")));
                    }
                    let eos_u = self.usize_key(&k("ple.eos_token_id"))?.ok_or_else(|| md_err(format!("missing {}", k("ple.eos_token_id"))))?;
                    let eos_token_id = u32::try_from(eos_u).map_err(|_| md_err("ple.eos_token_id exceeds u32"))?;
                    if let Some(x) = self.usize_key(&k("ple.image_token_id"))? {
                        u32::try_from(x).map_err(|_| md_err("ple.image_token_id exceeds u32"))?;
                    }
                    let mut mults = self.u64_array_key(&k("ple.layer_multipliers"), ngram_size)?.ok_or_else(|| md_err(format!("missing {}", k("ple.layer_multipliers"))))?;
                    mults.truncate(ngram_size);
                    let mut offsets = self.u64_array_key(&k("ple.head_offsets"), n_heads)?.ok_or_else(|| md_err(format!("missing {}", k("ple.head_offsets"))))?;
                    offsets.truncate(n_heads);
                    let mut vocabs = self.u64_array_key(&k("ple.head_vocab_sizes"), n_heads)?.ok_or_else(|| md_err(format!("missing {}", k("ple.head_vocab_sizes"))))?;
                    vocabs.truncate(n_heads);
                    for h in 0..n_heads {
                        let (off, vs) = (offsets[h], vocabs[h]);
                        if vs == 0 || off.checked_add(vs).is_none_or(|end| end > i32::MAX as u64) {
                            return Err(md_err(format!("PLE head {h} range ({off}, +{vs}) invalid or exceeds i32::MAX")));
                        }
                    }
                    Some(PleConfig {
                        layer,
                        ngram_size,
                        heads_per_ngram,
                        head_dim,
                        conv_kernel,
                        eos_token_id,
                        layer_multipliers: mults,
                        head_offsets: offsets,
                        head_vocab_sizes: vocabs,
                    })
                }
            }
            None => None,
        };

        // interleaved M-RoPE sections, in rotary pairs; only image positions read them (checked there,
        // `qwen4::mm::check_sections`), so any layout loads for text
        let rope_sections = self
            .u64_array_key(&k("rope.dimension_sections"), 4)?
            .map(|v| [v[0], v[1], v[2], v[3]].map(|x| usize::try_from(x).unwrap_or(usize::MAX)));
        Ok(Qwen4Config {
            hc_count,
            hc_low_rank,
            indexer_head_count,
            indexer_key_length,
            indexer_top_k,
            compress_ratios,
            mtp_compress_ratio,
            ple,
            rope_sections,
        })
    }

    pub(super) fn load_qwen4_extra(
        &self,
        c: &Config,
        q4: &Qwen4Config,
        mtp_layers: usize,
        act: Dtype,
        f32_residual: bool,
    ) -> Result<Qwen4Extra> {
        if mtp_layers > 1 {
            return Err(Error::Unsupported(format!(
                "qwen4exp: nextn_predict_layers = {mtp_layers} > 1 is not supported (expected 0 or 1)"
            )));
        }
        let (d, hc, lr, eps) = (c.hidden_size, q4.hc_count, q4.hc_low_rank, c.rms_norm_eps);
        let hc_dim = hc.checked_mul(d).ok_or_else(|| Error::Format("Qwen4 hc_count * hidden_size overflow".into()))?;
        let lr_plus_hc = lr.checked_add(hc).ok_or_else(|| Error::Format("Qwen4 hc_low_rank + hc_count overflow".into()))?;

        if self.info("output_norm.weight").is_some() {
            return Err(Error::Format("qwen4exp model has both output_norm.weight and output_hc_*".into()));
        }
        for i in 0..c.num_layers {
            for legacy in ["attn_norm", "ffn_norm", "post_attention_norm"] {
                let name = format!("blk.{i}.{legacy}.weight");
                if self.info(&name).is_some() {
                    return Err(Error::Format(format!("qwen4exp layer {i} has unexpected single-stream norm {name:?}")));
                }
            }
        }

        let lin_2d = |name: &str, out_f: usize, in_f: usize| -> Result<Linear> {
            let t = self.info(name).ok_or_else(|| Error::Format(format!("missing Qwen4 tensor {name:?}")))?;
            if t.shape() != [out_f, in_f] {
                return Err(Error::Format(format!("GGUF tensor {name:?} has shape {:?}, expected [{out_f}, {in_f}]", t.shape())));
            }
            if t.ty.dtype().is_some() {
                let w = if f32_residual { self.array(name)?.try_copy()? } else { self.array(name)?.try_astype(act)?.try_copy()? };
                crate::eval(&[&w])?;
                return Ok(Linear::Dense { w, bias: None });
            }
            let fmt = GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                Error::Unsupported(format!("GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}", t.ty.name()))
            })?;
            Ok(Linear::Gguf { w: self.gguf_weight(name, fmt, &[out_f, in_f])?, bias: None })
        };

        let norm_f32 = |name: &str, shape: &[usize]| -> Result<Array> {
            let t = self.info(name).ok_or_else(|| Error::Format(format!("missing Qwen4 norm tensor {name:?}")))?;
            let want = shape.iter().try_fold(1usize, |acc, &x| acc.checked_mul(x)).ok_or_else(|| Error::Format(format!("GGUF norm {name:?} shape overflow")))?;
            let got_prod = t.shape().iter().try_fold(1usize, |acc, &x| acc.checked_mul(x));
            if t.ty.dtype().is_none() || got_prod != Some(want) || !(t.shape() == shape || t.shape() == [want]) {
                return Err(Error::Format(format!("GGUF norm {name:?} is {:?} {}, expected {shape:?} float", t.shape(), t.ty.name())));
            }
            let w = self.array(name)?.try_astype(Dtype::F32)?.try_reshape(shape)?.try_copy()?;
            crate::eval(&[&w])?;
            Ok(w)
        };

        let load_hc = |prefix: &str, need_inject: bool| -> Result<HcMixer> {
            let norm_w = norm_f32(&format!("{prefix}_norm.weight"), &[hc, d])?;
            let up = lin_2d(&format!("{prefix}_up.weight"), hc_dim, lr)?;
            if !need_inject {
                let down = lin_2d(&format!("{prefix}_down.weight"), lr, hc_dim)?;
                return Ok(HcMixer { norm_w, down_inject: None, down: Some(down), inject: None, up, hc_count: hc, low_rank: lr, eps });
            }
            let merged_name = format!("{prefix}_down_inject.weight");
            let down_name = format!("{prefix}_down.weight");
            let inj_name = format!("{prefix}_inject.weight");
            if self.info(&merged_name).is_some() {
                if self.info(&down_name).is_some() || self.info(&inj_name).is_some() {
                    return Err(Error::Format(format!("ambiguous Qwen4 HC projections: both {merged_name:?} and separate down/inject exist")));
                }
                let di = lin_2d(&merged_name, lr_plus_hc, hc_dim)?;
                Ok(HcMixer { norm_w, down_inject: Some(di), down: None, inject: None, up, hc_count: hc, low_rank: lr, eps })
            } else {
                let down = lin_2d(&down_name, lr, hc_dim)?;
                let inj = lin_2d(&inj_name, hc, hc_dim)?;
                if let Some(di) = Linear::fuse(&[&down, &inj])? {
                    Ok(HcMixer { norm_w, down_inject: Some(di), down: None, inject: None, up, hc_count: hc, low_rank: lr, eps })
                } else {
                    Ok(HcMixer { norm_w, down_inject: None, down: Some(down), inject: Some(inj), up, hc_count: hc, low_rank: lr, eps })
                }
            }
        };

        let head_hc = load_hc("output_hc", false)?;

        let ple_table = match &q4.ple {
            Some(pc) => {
                let (t, shard_path, abs_off) = self
                    .tensor_file_offset("per_layer_token_embd.weight")
                    .map_err(|_| Error::Format("missing Qwen4 PLE table tensor \"per_layer_token_embd.weight\"".into()))?;
                let min_rows = pc.head_offsets.iter().zip(&pc.head_vocab_sizes).map(|(&o, &v)| (o + v) as usize).max().unwrap_or(0);
                if t.dims.len() != 2 || t.dims[0] != pc.head_dim || t.dims[1] < min_rows {
                    return Err(Error::Format(format!(
                        "per_layer_token_embd.weight has ggml dims {:?}, need [{}, >= {min_rows}]",
                        t.dims, pc.head_dim
                    )));
                }
                let scale = match self.info("per_layer_token_embd.scale") {
                    Some(st) => {
                        if st.ty != GgmlType::F32 || st.shape() != [1] {
                            return Err(Error::Format(format!("per_layer_token_embd.scale must be F32 [1], got {:?} {}", st.shape(), st.ty.name())));
                        }
                        Some(self.array("per_layer_token_embd.scale")?.to_vec()?[0])
                    }
                    None => None,
                };
                Some(PleTable::from_mapped_file(shard_path, abs_off, t.dims[1], pc.head_dim, t.ty, scale)?)
            }
            None => {
                if self.info("per_layer_token_embd.weight").is_some() || self.info("per_layer_token_embd.scale").is_some() {
                    return Err(Error::Format("per_layer_token_embd tensor present without qwen4exp.ple.layers metadata".into()));
                }
                None
            }
        };

        let mut layers = Vec::with_capacity(c.num_layers);
        for i in 0..c.num_layers {
            let hc_attn = load_hc(&format!("blk.{i}.hc_attn"), true)?;
            let hc_ffn = load_hc(&format!("blk.{i}.hc_ffn"), true)?;

            let r = q4.compress_ratios[i];
            let indexer = if r > 0 {
                let (nh, kd) = (q4.indexer_head_count, q4.indexer_key_length);
                let q_out = nh.checked_mul(kd).ok_or_else(|| Error::Format("Qwen4 indexer head_count * key_length overflow".into()))?;
                let qk_rows = q_out.checked_add(kd).ok_or_else(|| Error::Format("Qwen4 indexer q_out + key_length overflow".into()))?;
                let q_raw = lin_2d(&format!("blk.{i}.indexer.q_proj.weight"), q_out, d)?;
                let k_raw = lin_2d(&format!("blk.{i}.indexer.k_proj.weight"), kd, d)?;
                let (q_proj, k_proj, qk_proj) = match Linear::fuse(&[&q_raw, &k_raw])? {
                    Some(qk) => (
                        qk.try_slice_rows(0, q_out)?,
                        qk.try_slice_rows(q_out, qk_rows)?,
                        Some(qk),
                    ),
                    None => (q_raw, k_raw, None),
                };
                Some(QsaIndexer {
                    q_proj,
                    k_proj,
                    qk_proj,
                    q_norm: norm_f32(&format!("blk.{i}.indexer.q_norm.weight"), &[kd])?,
                    k_norm: norm_f32(&format!("blk.{i}.indexer.k_norm.weight"), &[kd])?,
                    num_heads: nh,
                    head_dim: kd,
                    top_k: q4.indexer_top_k,
                    kpool: r,
                    eps,
                })
            } else {
                for sub in ["q_proj", "k_proj", "q_norm", "k_norm"] {
                    let name = format!("blk.{i}.indexer.{sub}.weight");
                    if self.info(&name).is_some() {
                        return Err(Error::Format(format!("unexpected indexer tensor {name:?} on layer {i} with compress_ratio 0")));
                    }
                }
                None
            };

            let ple = match &q4.ple {
                Some(pc) if pc.layer == i => {
                    let key = lin_2d(&format!("blk.{i}.ple_key.weight"), hc_dim, d)?;
                    let value = lin_2d(&format!("blk.{i}.ple_value.weight"), d, d)?;
                    let norm_key = norm_f32(&format!("blk.{i}.ple_norm_key.weight"), &[hc, d])?;
                    let norm_query = norm_f32(&format!("blk.{i}.ple_norm_query.weight"), &[hc, d])?;
                    let norm_conv = norm_f32(&format!("blk.{i}.ple_norm_conv.weight"), &[hc, d])?;
                    let cname = format!("blk.{i}.ple_conv1d.weight");
                    let ct = self.info(&cname).ok_or_else(|| Error::Format(format!("missing Qwen4 PLE tensor {cname:?}")))?;
                    let kk = pc.conv_kernel;
                    if ct.ty.dtype().is_none() || ct.shape().first() != Some(&hc_dim) || !(ct.shape() == [hc_dim, kk] || ct.shape() == [hc_dim, 1, kk]) {
                        return Err(Error::Format(format!("GGUF tensor {cname:?} is {:?} {}, expected [{hc_dim}, {kk}] float", ct.shape(), ct.ty.name())));
                    }
                    let cw = self.array(&cname)?.try_reshape(&[hc_dim, kk])?.try_copy()?;
                    let conv_taps: Vec<Array> = crate::linear::conv_taps(&cw)?.into_iter().map(|t| t.try_copy()).collect::<Result<_>>()?;
                    crate::eval(&conv_taps.iter().collect::<Vec<_>>())?;
                    Some(PleLayer { key, value, norm_key, norm_query, norm_conv, conv_taps, ngram_size: pc.ngram_size, conv_kernel: kk, eps })
                }
                _ => {
                    for sub in ["ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d"] {
                        let name = format!("blk.{i}.{sub}.weight");
                        if self.info(&name).is_some() {
                            return Err(Error::Format(format!("unexpected PLE tensor {name:?} on non-PLE layer {i}")));
                        }
                    }
                    None
                }
            };

            layers.push(Qwen4Layer { hc_attn, hc_ffn, indexer, ple });
        }

        let mtp = if mtp_layers == 1
            && [
                "enorm.weight",
                "hnorm.weight",
                "hc_head_norm.weight",
                "hc_head_down.weight",
                "hc_head_up.weight",
            ]
            .iter()
            .any(|s| self.info(&format!("blk.{}.nextn.{s}", c.num_layers)).is_some())
        {
            let im = c.num_layers;
            let enorm = RmsNorm {
                weight: norm_f32(&format!("blk.{im}.nextn.enorm.weight"), &[d])?,
                eps,
                zc_raw: None,
            };
            let hnorm_w = norm_f32(&format!("blk.{im}.nextn.hnorm.weight"), &[hc, d])?;
            let eh_proj = lin_2d(&format!("blk.{im}.nextn.eh_proj.weight"), d, 2 * d)?;
            let hc_attn = load_hc(&format!("blk.{im}.hc_attn"), true)?;
            let hc_ffn = load_hc(&format!("blk.{im}.hc_ffn"), true)?;
            let hc_head = load_hc(&format!("blk.{im}.nextn.hc_head"), false)?;

            let q_base = c.num_heads * c.head_dim;
            let q_name = format!("blk.{im}.attn_q.weight");
            let qt = self
                .info(&q_name)
                .ok_or_else(|| Error::Format(format!("missing Qwen4 MTP tensor {q_name:?}")))?;
            let q_rows = qt.shape().first().copied().unwrap_or(0);
            let output_gate = if q_rows == 2 * q_base {
                true
            } else if q_rows == q_base {
                false
            } else {
                return Err(Error::Format(format!(
                    "GGUF tensor {q_name:?} has {q_rows} rows, expected {q_base} or {}",
                    2 * q_base
                )));
            };
            let kv_out = c.num_kv_heads * c.head_dim;
            let q_lin = lin_2d(&q_name, q_rows, d)?;
            let k_lin = lin_2d(&format!("blk.{im}.attn_k.weight"), kv_out, d)?;
            let v_lin = lin_2d(&format!("blk.{im}.attn_v.weight"), kv_out, d)?;
            let o_lin = lin_2d(&format!("blk.{im}.attn_output.weight"), d, q_base)?;
            let q_norm = self
                .info(&format!("blk.{im}.attn_q_norm.weight"))
                .map(|_| -> Result<RmsNorm> {
                    Ok(RmsNorm {
                        weight: norm_f32(&format!("blk.{im}.attn_q_norm.weight"), &[c.head_dim])?,
                        eps,
                        zc_raw: None,
                    })
                })
                .transpose()?;
            let k_norm = self
                .info(&format!("blk.{im}.attn_k_norm.weight"))
                .map(|_| -> Result<RmsNorm> {
                    Ok(RmsNorm {
                        weight: norm_f32(&format!("blk.{im}.attn_k_norm.weight"), &[c.head_dim])?,
                        eps,
                        zc_raw: None,
                    })
                })
                .transpose()?;
            let attn = Attention {
                qkv: Projections::new(vec![q_lin, k_lin, v_lin])?,
                o: o_lin,
                q_norm,
                k_norm,
                output_gate,
            };

            let r_mtp = match q4.mtp_compress_ratio {
                Some(r) => r,
                None if self.info(&format!("blk.{im}.indexer.q_proj.weight")).is_some() => {
                    let r = q4.compress_ratios.iter().copied().find(|&r| r > 0).unwrap_or(0);
                    if r == 0 {
                        return Err(Error::Format(format!(
                            "MTP block {im} has indexer tensors without a non-zero compress_ratio"
                        )));
                    }
                    r
                }
                None => 0,
            };
            let indexer = if r_mtp > 0 {
                let (nh, kd) = (q4.indexer_head_count, q4.indexer_key_length);
                let q_out = nh.checked_mul(kd).ok_or_else(|| Error::Format("Qwen4 MTP indexer head_count * key_length overflow".into()))?;
                let qk_rows = q_out.checked_add(kd).ok_or_else(|| Error::Format("Qwen4 MTP indexer q_out + key_length overflow".into()))?;
                let q_raw = lin_2d(&format!("blk.{im}.indexer.q_proj.weight"), q_out, d)?;
                let k_raw = lin_2d(&format!("blk.{im}.indexer.k_proj.weight"), kd, d)?;
                let (q_proj, k_proj, qk_proj) = match Linear::fuse(&[&q_raw, &k_raw])? {
                    Some(qk) => (
                        qk.try_slice_rows(0, q_out)?,
                        qk.try_slice_rows(q_out, qk_rows)?,
                        Some(qk),
                    ),
                    None => (q_raw, k_raw, None),
                };
                Some(QsaIndexer {
                    q_proj,
                    k_proj,
                    qk_proj,
                    q_norm: norm_f32(&format!("blk.{im}.indexer.q_norm.weight"), &[kd])?,
                    k_norm: norm_f32(&format!("blk.{im}.indexer.k_norm.weight"), &[kd])?,
                    num_heads: nh,
                    head_dim: kd,
                    top_k: q4.indexer_top_k,
                    kpool: r_mtp,
                    eps,
                })
            } else {
                for sub in ["q_proj", "k_proj", "q_norm", "k_norm"] {
                    let name = format!("blk.{im}.indexer.{sub}.weight");
                    if self.info(&name).is_some() {
                        return Err(Error::Format(format!(
                            "unexpected indexer tensor {name:?} on MTP layer {im} with compress_ratio 0"
                        )));
                    }
                }
                None
            };

            let load_exp_3d = |name: &str, e: usize, out_f: usize, in_f: usize| -> Result<Experts> {
                let t = self
                    .info(name)
                    .ok_or_else(|| Error::Format(format!("missing Qwen4 MTP MoE tensor {name:?}")))?;
                if t.shape() != [e, out_f, in_f] {
                    return Err(Error::Format(format!(
                        "GGUF tensor {name:?} has shape {:?}, expected [{e}, {out_f}, {in_f}]",
                        t.shape()
                    )));
                }
                if t.ty.dtype().is_some() {
                    let w = if f32_residual {
                        self.array(name)?.try_copy()?
                    } else {
                        self.array(name)?.try_astype(act)?.try_copy()?
                    };
                    crate::eval(&[&w])?;
                    return Ok(Experts::Dense { w });
                }
                let fmt = GgufFormat::from_ggml_type(t.ty.id()).ok_or_else(|| {
                    Error::Unsupported(format!(
                        "GGUF tensor {name:?} is {}: supported quantised types are {SUPPORTED_QUANT}",
                        t.ty.name()
                    ))
                })?;
                Ok(Experts::Gguf {
                    w: self.gguf_weight(name, fmt, &[e, out_f, in_f])?,
                })
            };

            let ffn = match &c.moe {
                Some(mc) if self.info(&format!("blk.{im}.ffn_gate_inp.weight")).is_some() => {
                    let (e, iff) = (mc.num_experts, mc.moe_intermediate_size);
                    let router = lin_2d(&format!("blk.{im}.ffn_gate_inp.weight"), e, d)?;
                    let gate = load_exp_3d(&format!("blk.{im}.ffn_gate_exps.weight"), e, iff, d)?;
                    let up = load_exp_3d(&format!("blk.{im}.ffn_up_exps.weight"), e, iff, d)?;
                    let down = load_exp_3d(&format!("blk.{im}.ffn_down_exps.weight"), e, d, iff)?;
                    let shared = if self.info(&format!("blk.{im}.ffn_gate_shexp.weight")).is_some() {
                        let sff = mc.shared_intermediate_size.unwrap_or(iff);
                        let sg = lin_2d(&format!("blk.{im}.ffn_gate_shexp.weight"), sff, d)?;
                        let su = lin_2d(&format!("blk.{im}.ffn_up_shexp.weight"), sff, d)?;
                        let sd = lin_2d(&format!("blk.{im}.ffn_down_shexp.weight"), d, sff)?;
                        let sgate = match self.info(&format!("blk.{im}.ffn_gate_inp_shexp.weight")) {
                            Some(gt) => {
                                if gt.ty.dtype().is_none() || !(gt.shape() == [d] || gt.shape() == [1, d]) {
                                    return Err(Error::Format(format!(
                                        "MTP shared expert gate has unexpected shape {:?} {}",
                                        gt.shape(),
                                        gt.ty.name()
                                    )));
                                }
                                let w = if f32_residual {
                                    self.array(&format!("blk.{im}.ffn_gate_inp_shexp.weight"))?
                                        .try_reshape(&[1, d])?
                                        .try_copy()?
                                } else {
                                    self.array(&format!("blk.{im}.ffn_gate_inp_shexp.weight"))?
                                        .try_astype(act)?
                                        .try_reshape(&[1, d])?
                                        .try_copy()?
                                };
                                crate::eval(&[&w])?;
                                Some(Linear::Dense { w, bias: None })
                            }
                            None => None,
                        };
                        Some(SharedExpert {
                            mlp: Mlp {
                                gate_up: Projections::new(vec![sg, su])?,
                                down: sd,
                            },
                            gate: sgate,
                        })
                    } else {
                        None
                    };
                    let moe = SparseMoe {
                        router,
                        gate,
                        up,
                        down,
                        top_k: mc.num_experts_per_tok,
                        norm_topk_prob: mc.norm_topk_prob,
                        sigmoid_pre_input: mc.sigmoid_pre_input,
                        v3_routing: mc.v3_routing.clone(),
                        exp_probs_b: None,
                        shared,
                    };
                    moe.cache_router_shared_gate()?;
                    FeedForward::Moe(Box::new(moe))
                }
                _ => {
                    let g = lin_2d(&format!("blk.{im}.ffn_gate.weight"), c.intermediate_size, d)?;
                    let u = lin_2d(&format!("blk.{im}.ffn_up.weight"), c.intermediate_size, d)?;
                    let dn = lin_2d(&format!("blk.{im}.ffn_down.weight"), d, c.intermediate_size)?;
                    FeedForward::Dense(Mlp {
                        gate_up: Projections::new(vec![g, u])?,
                        down: dn,
                    })
                }
            };

            Some(Box::new(Qwen4MtpHead {
                enorm,
                hnorm_w,
                eh_proj,
                hc_attn,
                attn,
                indexer,
                hc_ffn,
                ffn,
                hc_head,
                eps,
            }))
        } else {
            None
        };

        let unit_dt = if f32_residual { Dtype::F32 } else { act };
        let unit_d = Array::from_slice(&vec![1.0f32; d], &[d], self.device)?
            .try_astype(unit_dt)?
            .try_copy()?;
        crate::eval(&[&unit_d])?;

        Ok(Qwen4Extra { config: q4.clone(), layers, head_hc, ple_table, mtp, unit_d })
    }
}
