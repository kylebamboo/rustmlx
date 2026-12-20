"""Python consumer for crates/capi/tests/c_and_python_sampling_lora.rs.

argv: model.gguf peft_dir greedy A B stop A_stop lora_greedy fast_greedy fast_logits C tokenizer_json
(comma-separated token ids / f32 logits bits computed by the Rust API).
"""

import ctypes
import sys

import rustmlx as rx

model_path, peft_dir = sys.argv[1], sys.argv[2]
greedy, a, b, stop, a_stop, lora_greedy, fast_greedy, fast_logits, c = (
    [int(x) for x in s.split(",") if x] for s in sys.argv[3:12]
)
tok_json = sys.argv[12]
PROMPT, MAX_NEW = [1, 4, 7], 12

A = rx.SamplerParams(
    temperature=0.9, top_k=10, top_p=0.95, min_p=0.1, typical_p=0.98, repeat_last_n=16,
    repeat_penalty=1.15, frequency_penalty=0.05, presence_penalty=0.1, top_n_sigma=3.0,
    xtc_probability=0.5, xtc_threshold=0.1, seed=20261218,
)
B = rx.SamplerParams(temperature=1.0, mirostat=2, mirostat_tau=2.0, mirostat_eta=0.5,
                     dry_multiplier=0.8, dry_allowed_length=1, seed=7)
C = rx.SamplerParams(dry_multiplier=1.5, dry_allowed_length=1, seed=99)

d = rx.SamplerParams()
assert ctypes.sizeof(d) == 144 and d.struct_size == 144
assert (d.temperature, d.top_p, d.repeat_last_n, d.min_keep, d.mirostat) == (0.0, 1.0, 64, 1, 0)
try:
    rx.SamplerParams(max_new_tokens=3)
    raise AssertionError("expected TypeError")
except TypeError:
    pass

mg = rx.LlamaModel.load_gguf(model_path, rx.Device.GPU)
mc = rx.LlamaModel.load_gguf(model_path, rx.Device.CPU)
tok = rx.Tokenizer.from_json(tok_json)

for m in (mg, mc):
    assert m.generate(PROMPT, MAX_NEW) == greedy, "default SamplerParams != greedy"
    assert m.generate(PROMPT, MAX_NEW, A) == a, "chain A != Rust API"
    assert m.generate(PROMPT, MAX_NEW, A, stop_tokens=stop) == a_stop, "chain A + stop != Rust API"
    assert m.generate(PROMPT, MAX_NEW, B) == b, "chain B != Rust API"
    got_c = m.generate(PROMPT, MAX_NEW, C, dry_tokenizer=tok, dry_sequence_breakers=[":"])
    assert got_c == c, f"chain C (DRY + tokenizer breakers) != Rust API: {got_c} vs {c}"

bad = rx.SamplerParams(mirostat=1)
try:
    mc.generate(PROMPT, MAX_NEW, bad)
    raise AssertionError("expected RustMlxError")
except rx.RustMlxError as exc:
    assert exc.status == 1 and "mirostat" in exc.message

def last_logits(m):
    return m.forward(PROMPT, m.new_cache(), last_only=True).to_bits()

base_g, base_c = last_logits(mg), last_logits(mc)
assert base_g == base_c

# Exec mode: default EXACT, FAST matches the Rust API, back to EXACT is bit-exact.
assert mg.exec_mode == rx.ExecMode.EXACT
mg.exec_mode = rx.ExecMode.FAST
assert mg.exec_mode == rx.ExecMode.FAST
assert mg.generate_greedy(PROMPT, MAX_NEW) == fast_greedy
assert last_logits(mg) == fast_logits != base_g, "ExecMode.FAST logits != Rust API"
mg.exec_mode = rx.ExecMode.EXACT
assert last_logits(mg) == base_g
try:
    mg.exec_mode = 5
    raise AssertionError("expected RustMlxError")
except rx.RustMlxError as exc:
    assert exc.status == 1

# PEFT LoRA directory (saved from the GGUF adapter by the Rust API).
for m in (mg, mc):
    assert not m.has_lora and not m.detach_lora()
    m.load_lora(peft_dir)
    assert m.has_lora
    assert last_logits(m) != base_c
    assert m.generate_greedy(PROMPT, MAX_NEW) == lora_greedy, "PEFT LoRA greedy != Rust API"
    assert m.detach_lora() and not m.has_lora
    assert last_logits(m) == base_c, "detach did not restore the base logits bit for bit"
    assert m.generate(PROMPT, MAX_NEW, A) == a
try:
    mc.load_lora("/nonexistent/adapter")
    raise AssertionError("expected RustMlxError")
except rx.RustMlxError as exc:
    assert exc.status == 3
print("ok")
