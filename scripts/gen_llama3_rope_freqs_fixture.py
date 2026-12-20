#!/usr/bin/env python3
"""Generate crates/rustmlx/tests/fixtures/llama3_rope_freqs.json (dev-only; needs torch).

Runs the reference converter's Llama 3.1 `rope_freqs` code (llama.cpp conversion/llama.py
`LlamaModel.generate_extra_tensors`, Dec 2026) verbatim on real and synthetic `rope_scaling`
parameters and records the float32 bytes. Measured with torch 2.16.0 on arm64 macOS.

usage: python gen_llama3_rope_freqs_fixture.py > crates/rustmlx/tests/fixtures/llama3_rope_freqs.json
"""
import torch, math, json, sys
def ref(rope_params, hparams):
    base = rope_params.get("rope_theta", 10000.0)
    if (dim := hparams.get("head_dim")) is None:
        dim = hparams["hidden_size"] // hparams["num_attention_heads"]
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    factor = rope_params.get("factor", 8.0)
    low_freq_factor = rope_params.get("low_freq_factor", 1.0)
    high_freq_factor = rope_params.get("high_freq_factor", 4.0)
    old_context_len = rope_params.get("original_max_position_embeddings", 8192)
    low_freq_wavelen = old_context_len / low_freq_factor
    high_freq_wavelen = old_context_len / high_freq_factor
    rope_factors = []
    for freq in freqs:
        wavelen = 2 * math.pi / freq
        if wavelen < high_freq_wavelen:
            rope_factors.append(1)
        elif wavelen > low_freq_wavelen:
            rope_factors.append(factor)
        else:
            smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
            rope_factors.append(1 / ((1 - smooth) / factor + smooth))
    return torch.tensor(rope_factors, dtype=torch.float32)
cases = [
  # Llama 3.1 8B/70B/405B, 3.2 1B, 3.2 3B
  dict(rope_theta=500000.0, head_dim=128, factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=8192),
  dict(rope_theta=500000.0, head_dim=64, factor=32.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=8192),
  dict(rope_theta=500000.0, head_dim=128, factor=32.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=8192),
  # integer-valued JSON numbers, defaults, odd shapes and bases
  dict(rope_theta=500000, head_dim=128, factor=8, low_freq_factor=1, high_freq_factor=4, original_max_position_embeddings=8192),
  dict(rope_theta=10000.0, head_dim=96, factor=4.0, low_freq_factor=0.5, high_freq_factor=3.0, original_max_position_embeddings=4096),
  dict(rope_theta=1000000.0, head_dim=80, factor=16.0, low_freq_factor=1.5, high_freq_factor=7.25, original_max_position_embeddings=32768),
  dict(rope_theta=123456.7, head_dim=120, factor=2.5, low_freq_factor=0.1, high_freq_factor=0.3, original_max_position_embeddings=2048),
  dict(rope_theta=5000000.0, head_dim=256, factor=64.0, low_freq_factor=1.0, high_freq_factor=8.0, original_max_position_embeddings=131072),
  dict(rope_theta=75000.0, head_dim=48, factor=3.0, low_freq_factor=2.0, high_freq_factor=5.0, original_max_position_embeddings=1000),
  # the synthetic checkpoint of tests/hf_to_gguf.rs (head_dim 16)
  dict(rope_theta=500000.0, head_dim=16, factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=8192),
  dict(rope_theta=500000.0, head_dim=72, factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=8192),
]
out = []
for c in cases:
    rp = {k: v for k, v in c.items() if k != "head_dim"}
    t = ref(rp, {"head_dim": c["head_dim"]})
    out.append({**c, "f32_le_hex": t.numpy().astype('<f4').tobytes().hex()})
json.dump(out, sys.stdout, indent=1)
