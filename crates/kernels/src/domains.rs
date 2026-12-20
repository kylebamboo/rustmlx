//! Modular Metal library domains so each kernel family compiles lazily into its own
//! `MTLLibrary` and owns an independent `MTLBinaryArchive` digest.
//!
//! Editing `qsa_attention.metal` or `rel_sink_attention.metal` leaves the `MTLLibrary` AIR module
//! and disk `MTLBinaryArchive` shards of `GgufBase`, `MoeAndGgufMoe`, `GgufIq`, `FlashAttn`, etc.
//! byte-for-byte unchanged, avoiding workspace-wide PSO recompilation.

use super::{FAST_PRELUDE, FAST_SOURCES, PRELUDE, SOURCES};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Domain {
    Core = 0,
    AttnKv = 1,
    FlashAttn = 2,
    RelSinkAttn = 3,
    QsaAttn = 4,
    LinearAttn = 5,
    QuantAffine = 6,
    GgufBase = 7,
    MoeAndGgufMoe = 8,
    GgufIq = 9,
    Probe = 10,
    FastDense = 11,
    FastGguf = 12,
    FastMoe = 13,
    FastAttn = 14,
    MlaAttn = 15,
    FastGlm5 = 16,
}

pub(crate) const NUM_DOMAINS: usize = 17;

impl Domain {
    pub(crate) const fn is_fast(self) -> bool {
        matches!(
            self,
            Domain::FastDense | Domain::FastGguf | Domain::FastMoe | Domain::FastAttn | Domain::FastGlm5
        )
    }

    pub(crate) const fn tag(self) -> &'static str {
        match self {
            Domain::Core => "core",
            Domain::AttnKv => "attn_kv",
            Domain::FlashAttn => "flash",
            Domain::RelSinkAttn => "rel_sink",
            Domain::QsaAttn => "qsa",
            Domain::LinearAttn => "linear",
            Domain::QuantAffine => "quant",
            Domain::GgufBase => "gguf",
            Domain::MoeAndGgufMoe => "moe_gguf",
            Domain::GgufIq => "gguf_iq",
            Domain::Probe => "probe",
            Domain::FastDense => "t1_dense",
            Domain::FastGguf => "t1_gguf",
            Domain::FastMoe => "t1_moe",
            Domain::FastAttn => "t1_attn",
            Domain::MlaAttn => "mla",
            Domain::FastGlm5 => "t1_glm5",
        }
    }

    pub(crate) fn for_kernel(name: &str) -> Self {
        if name.starts_with("t1_dense_") {
            return Domain::FastDense;
        } else if name.starts_with("t1_gguf_") {
            return Domain::FastGguf;
        } else if name.starts_with("t1_moe_") {
            return Domain::FastMoe;
        } else if name.starts_with("t1_attn_") {
            return Domain::FastAttn;
        } else if name.starts_with("t1_mhc_") || name.starts_with("t1_kda_") {
            return Domain::FastGlm5;
        }
        let is_iq23 = ["_iq2_xxs", "_iq2_xs", "_iq2_s", "_iq3_xxs", "_iq3_s", "_mxfp4", "_iq1_s", "_iq1_m", "_tq1_0", "_tq2_0", "_nvfp4", "_q1_0", "_q2_0", "_ptq1_0"]
            .iter()
            .any(|s| name.contains(s));
        if is_iq23 && (name.starts_with("gguf_") || name.starts_with("gather_gguf_")) {
            Domain::GgufIq
        } else if name.starts_with("moe_") || (name.starts_with("gather_") && !name.starts_with("gather_last_")) {
            Domain::MoeAndGgufMoe
        } else if name.starts_with("gguf_") {
            Domain::GgufBase
        } else if name.starts_with("qmatmul") || name.starts_with("qmatvec") || name.starts_with("dequantize_") {
            Domain::QuantAffine
        } else if name.starts_with("qsa_") {
            Domain::QsaAttn
        } else if name.starts_with("rel_sink_") {
            Domain::RelSinkAttn
        } else if name.starts_with("mla_") {
            Domain::MlaAttn
        } else if name.starts_with("flash_") {
            Domain::FlashAttn
        } else if name.starts_with("gdr_") || name.starts_with("mamba2_") || name.starts_with("gdn_") || name.starts_with("hc_") {
            Domain::LinearAttn
        } else if name.starts_with("attention_") || name.starts_with("attn_") || name.starts_with("kv_") {
            Domain::AttnKv
        } else if name.starts_with("probe_") {
            Domain::Probe
        } else {
            Domain::Core
        }
    }

    pub(crate) fn files(self) -> (&'static [&'static str], &'static [&'static str]) {
        match self {
            Domain::Core => (
                &[],
                &[
                    "dtype.metal",
                    "math.metal",
                    "reduce.metal",
                    "norm.metal",
                    "matmul.metal",
                    "matvec.metal",
                    "rope.metal",
                    "elementwise.metal",
                    "random.metal",
                    "sort.metal",
                ],
            ),
            Domain::AttnKv => (
                &["dtype.metal", "math.metal", "reduce.metal", "matmul.metal"],
                &["attention.metal", "kvcache.metal"],
            ),
            Domain::FlashAttn => (
                &["dtype.metal", "math.metal", "reduce.metal", "matmul.metal", "attention.metal"],
                &["flash_attention.metal", "flash_attention_prefill.metal"],
            ),
            Domain::RelSinkAttn => (
                &["dtype.metal", "math.metal", "reduce.metal", "matmul.metal", "attention.metal"],
                &["rel_sink_attention.metal"],
            ),
            Domain::QsaAttn => (
                &[
                    "dtype.metal",
                    "math.metal",
                    "reduce.metal",
                    "matmul.metal",
                    "matvec.metal",
                    "attention.metal",
                    "quant.metal",
                    "elementwise.metal",
                    "sort.metal",
                    "moe.metal",
                ],
                &["qsa_select.metal", "qsa_attention.metal"],
            ),
            Domain::LinearAttn => (
                &["dtype.metal", "math.metal", "reduce.metal"],
                &["linear_attention.metal", "gdn_decode.metal", "linear_attention_grad.metal", "mamba2.metal"],
            ),
            Domain::QuantAffine => (
                &["dtype.metal", "math.metal", "reduce.metal", "matmul.metal", "matvec.metal"],
                &["quant.metal"],
            ),
            Domain::GgufBase => (
                &["dtype.metal", "math.metal", "reduce.metal", "matmul.metal", "matvec.metal", "quant.metal"],
                &["gguf.metal", "gguf_qmv.metal"],
            ),
            Domain::MoeAndGgufMoe => (
                &[
                    "dtype.metal",
                    "math.metal",
                    "reduce.metal",
                    "matmul.metal",
                    "matvec.metal",
                    "quant.metal",
                    "gguf.metal",
                    "gguf_qmv.metal",
                    "elementwise.metal",
                    "sort.metal",
                ],
                &["moe.metal", "moe_grad.metal", "gguf_moe.metal"],
            ),
            Domain::GgufIq => (
                &[
                    "dtype.metal",
                    "math.metal",
                    "reduce.metal",
                    "matmul.metal",
                    "matvec.metal",
                    "quant.metal",
                    "gguf.metal",
                    "gguf_qmv.metal",
                    "elementwise.metal",
                    "sort.metal",
                    "moe.metal",
                    "gguf_moe.metal",
                ],
                &["gguf_iq3.metal", "gguf_iq2.metal", "gguf_iq2s.metal", "gguf_fp4.metal", "gguf_iq1.metal"],
            ),
            Domain::Probe => (
                &["dtype.metal", "math.metal", "reduce.metal"],
                &["probe.metal"],
            ),
            Domain::FastDense => (&[], &["dense_matmul_t1.metal", "dense_mv_t1.metal"]),
            Domain::FastGguf => (
                &["gguf_policies_t1.metal", "gguf_iq3_t1.metal", "gguf_iq2_t1.metal", "gguf_iq2s_t1.metal", "gguf_fp4_t1.metal", "gguf_lowbit_t1.metal"],
                &["gguf_mm_t1.metal", "gguf_qmv_t1.metal", "gguf_q4k_t1.metal", "gguf_q5k_t1.metal", "gguf_q6k_t1.metal", "gguf_q40_t1.metal"],
            ),
            Domain::FastMoe => (
                &["gguf_policies_t1.metal", "gguf_iq3_t1.metal", "gguf_iq2_t1.metal", "gguf_iq2s_t1.metal", "gguf_fp4_t1.metal", "gguf_lowbit_t1.metal"],
                &["moe_mm_t1.metal", "moe_qmv_t1.metal", "moe_bucket_qmv_t1.metal"],
            ),
            Domain::FastAttn => (
                &[],
                &["flash_attn_t1.metal", "flash_attn_wide_t1.metal", "flash_attn_mla_t1.metal", "flash_decode_t1.metal", "decode_pv_splitk_t1.metal", "qsa_attn_t1.metal", "rel_sink_attn_t1.metal", "shortconv_t1.metal", "norm_t1.metal", "mla_attn_t1.metal", "mla_prefill_t1.metal", "mla_decode_mm_t1.metal"],
            ),
            Domain::MlaAttn => (
                &["dtype.metal", "math.metal", "reduce.metal"],
                &["mla_attention.metal"],
            ),
            Domain::FastGlm5 => (&[], &["mhc_t1.metal", "kda_t1.metal"]),
        }
    }

    /// Build the self-contained MSL translation unit for this domain: prerequisite templates
    /// under `RX_GENERATED` (no duplicate template instantiations), followed by active files
    /// with `RX_INSTANTIATE` re-enabled. T1 fast domains use `FAST_PRELUDE` and `FAST_SOURCES`
    /// exclusively so T1 and T2 shader sets never mix.
    pub(crate) fn source(self, simdgroup_bf16: bool) -> String {
        let (prereqs, active) = self.files();
        if self.is_fast() {
            let mut s = String::new();
            if simdgroup_bf16 {
                s.push_str("#define RX_T1_BF16_SIMDGROUP 1\n");
            }
            s.push_str(FAST_PRELUDE);
            for (name, src) in FAST_SOURCES.iter().filter(|(n, _)| prereqs.contains(n)) {
                s.push_str(&format!("\n// ===== {name} (fast prereq) =====\n"));
                s.push_str(src);
            }
            for (name, src) in FAST_SOURCES.iter().filter(|(n, _)| active.contains(n)) {
                s.push_str(&format!("\n// ===== {name} =====\n"));
                s.push_str(src);
            }
            return s;
        }
        let mut s = String::from(PRELUDE);
        if !prereqs.is_empty() {
            s.push_str("\n#define RX_GENERATED 1\n");
            for (name, src) in SOURCES.iter().filter(|(n, _)| prereqs.contains(n)) {
                s.push_str(&format!("\n// ===== {name} (prereq) =====\n"));
                s.push_str(src);
            }
            s.push_str(
                "\n#undef RX_GENERATED\n#undef RX_INSTANTIATE\n\
                 #define RX_INSTANTIATE(NAME, FUNC, ...) \\\n    \
                 template [[host_name(NAME)]] [[kernel]] decltype(FUNC<__VA_ARGS__>) FUNC<__VA_ARGS__>;\n",
            );
        }
        for (name, src) in SOURCES.iter().filter(|(n, _)| active.contains(n)) {
            s.push_str(&format!("\n// ===== {name} =====\n"));
            s.push_str(src);
        }
        s
    }
}
