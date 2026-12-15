//! Modular Metal library domains so each kernel family compiles lazily into its own
//! `MTLLibrary` and owns an independent `MTLBinaryArchive` digest.
//!
//! Editing `qsa_attention.metal` or `rel_sink_attention.metal` leaves the `MTLLibrary` AIR module
//! and disk `MTLBinaryArchive` shards of `GgufBase`, `MoeAndGgufMoe`, `GgufIq`, `FlashAttn`, etc.
//! byte-for-byte unchanged, avoiding workspace-wide PSO recompilation.

use super::{PRELUDE, SOURCES};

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
}

pub(crate) const NUM_DOMAINS: usize = 11;

impl Domain {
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
        }
    }

    pub(crate) fn for_kernel(name: &str) -> Self {
        let is_iq23 = ["_iq2_xxs", "_iq2_xs", "_iq2_s", "_iq3_xxs", "_iq3_s"]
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
        } else if name.starts_with("flash_") {
            Domain::FlashAttn
        } else if name.starts_with("gdr_") {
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
                &["linear_attention.metal", "linear_attention_grad.metal"],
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
                &["gguf_iq3.metal", "gguf_iq2.metal", "gguf_iq2s.metal"],
            ),
            Domain::Probe => (
                &["dtype.metal", "math.metal", "reduce.metal"],
                &["probe.metal"],
            ),
        }
    }

    /// Build the self-contained MSL translation unit for this domain: prerequisite templates
    /// under `RX_GENERATED` (no duplicate template instantiations), followed by active files
    /// with `RX_INSTANTIATE` re-enabled.
    pub(crate) fn source(self) -> String {
        let (prereqs, active) = self.files();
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
