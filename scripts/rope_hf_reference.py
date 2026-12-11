#!/usr/bin/env python3
"""RoPE scaling reference fixtures from Hugging Face transformers (dev-only; never a dependency).

HF's `ROPE_INIT_FUNCTIONS` (modeling_rope_utils.py) are the published definitions of the
`rope_type`s rustmlx resolves (docs/FP_CONTRACT_ROPE.md). For each case this records, from HF:

- `inv_freq_f32`, `attention_factor`: the functions as shipped (they compute in float32);
- `inv_freq_f64`: the same functions with torch's float32 dtypes patched to float64, i.e. the
  formulas themselves, which rustmlx evaluates in f64 with owned exp/ln (so agreement is to a
  few f64 ulps, not bits);
- `cos_f32`, `sin_f32` at a few positions: HF's rotary embedding forward (f32 angles), for the
  agreement report only.

Setup (a throwaway venv outside the repo; CPU torch):

    python3 -m venv /tmp/ropevenv && /tmp/ropevenv/bin/pip install torch transformers

Run (writes the fixture rustmlx/tests/rope.rs reads):

    /tmp/ropevenv/bin/python scripts/rope_hf_reference.py crates/rustmlx/tests/fixtures/rope_hf.json

Numbers are written with repr() (shortest round-trip decimal of the f64; f32 values are exact
in f64).
"""
import json, sys

import torch
import transformers
from transformers import LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

POSITIONS = [0, 1, 7, 100, 4095, 32767]

# Each case is a text config as rustmlx reads it (head_dim, max_position_embeddings,
# rope_theta / rope_parameters, partial_rotary_factor), plus the sequence length for dynamic.
CASES = [
    ("linear_x4", {"head_dim": 128, "max_position_embeddings": 16384,
                   "rope_parameters": {"rope_type": "linear", "rope_theta": 10000.0, "factor": 4.0}}, None),
    ("dynamic_x2_len10000", {"head_dim": 128, "max_position_embeddings": 4096,
                             "rope_parameters": {"rope_type": "dynamic", "rope_theta": 10000.0, "factor": 2.0}}, 10000),
    ("dynamic_x8_len200000", {"head_dim": 64, "max_position_embeddings": 8192,
                              "rope_parameters": {"rope_type": "dynamic", "rope_theta": 500000.0, "factor": 8.0}}, 200000),
    ("llama3_1_8b", {"head_dim": 128, "max_position_embeddings": 131072,
                     "rope_parameters": {"rope_type": "llama3", "rope_theta": 500000.0, "factor": 8.0, "low_freq_factor": 1.0,
                                         "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}}, None),
    ("llama3_2_1b", {"head_dim": 64, "max_position_embeddings": 131072,
                     "rope_parameters": {"rope_type": "llama3", "rope_theta": 500000.0, "factor": 32.0, "low_freq_factor": 1.0,
                                         "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}}, None),
    ("yarn_qwen3_x4", {"head_dim": 128, "max_position_embeddings": 131072,
                       "rope_parameters": {"rope_type": "yarn", "rope_theta": 1000000.0, "factor": 4.0,
                                           "original_max_position_embeddings": 32768}}, None),
    ("yarn_mscale_pair", {"head_dim": 64, "max_position_embeddings": 163840,
                          "rope_parameters": {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 40.0, "beta_fast": 32,
                                              "beta_slow": 1, "mscale": 0.707, "mscale_all_dim": 1.0,
                                              "original_max_position_embeddings": 4096}}, None),
    ("yarn_untruncated_attn", {"head_dim": 64, "max_position_embeddings": 131072,
                               "rope_parameters": {"rope_type": "yarn", "rope_theta": 150000.0, "factor": 32.0, "beta_fast": 32.0,
                                                   "beta_slow": 1.0, "truncate": False, "attention_factor": 1.25,
                                                   "original_max_position_embeddings": 4096}}, None),
    ("yarn_partial_qwen35", {"head_dim": 256, "max_position_embeddings": 1048576, "partial_rotary_factor": 0.25,
                             "rope_parameters": {"rope_type": "yarn", "rope_theta": 10000000.0, "factor": 4.0,
                                                 "original_max_position_embeddings": 262144, "partial_rotary_factor": 0.25}}, None),
    ("default_partial_qwen35", {"head_dim": 256, "max_position_embeddings": 262144, "partial_rotary_factor": 0.25,
                                "rope_parameters": {"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25}}, None),
]


def hf_config(text):
    rp = dict(text["rope_parameters"])
    kw = dict(hidden_size=text["head_dim"] * 4, num_attention_heads=4, num_key_value_heads=4, head_dim=text["head_dim"],
              max_position_embeddings=text["max_position_embeddings"], rope_parameters=rp)
    if "partial_rotary_factor" in text:
        kw["partial_rotary_factor"] = text["partial_rotary_factor"]
    return LlamaConfig(**kw)


def inv_freq(text, seq_len, f64):
    cfg = hf_config(text)
    fn = ROPE_INIT_FUNCTIONS.get(cfg.rope_parameters["rope_type"])
    saved = (torch.float, torch.float32)
    if f64:  # the functions name these dtypes at call time
        torch.float = torch.float32 = torch.float64
    try:
        if fn is None:  # default
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding as Default  # reads partial_rotary_factor
            inv, att = Default.compute_default_rope_parameters(cfg)
        else:
            inv, att = fn(cfg, "cpu", seq_len=seq_len)
    finally:
        torch.float, torch.float32 = saved
    return inv, float(att)


def tables(inv, att):
    # LlamaRotaryEmbedding.forward: freqs = position_ids[..., None].float() * inv_freq (f32), cos * attention_scaling
    pos = torch.tensor(POSITIONS, dtype=torch.float32)
    freqs = pos[:, None] * inv.float()[None, :]
    return (freqs.cos() * att).tolist(), (freqs.sin() * att).tolist()


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "crates/rustmlx/tests/fixtures/rope_hf.json"
    torch.set_num_threads(1)
    cases = []
    for name, text, seq_len in CASES:
        inv32, att32 = inv_freq(text, seq_len, False)
        inv64, att64 = inv_freq(text, seq_len, True)
        assert inv32.dtype == torch.float32 and inv64.dtype == torch.float64, (inv32.dtype, inv64.dtype)
        cos, sin = tables(inv32, att32)
        cases.append({"name": name, "text_config": text, "seq_len": seq_len, "attention_factor": att64,
                      "inv_freq_f32": inv32.tolist(), "inv_freq_f64": inv64.tolist(), "positions": POSITIONS,
                      "cos_f32": cos, "sin_f32": sin})
    doc = {"versions": {"torch": torch.__version__, "transformers": transformers.__version__}, "cases": cases}
    with open(out, "w") as f:
        json.dump(doc, f, indent=None, separators=(",", ":"))
        f.write("\n")
    print(f"wrote {len(cases)} cases to {out}")


if __name__ == "__main__":
    main()
