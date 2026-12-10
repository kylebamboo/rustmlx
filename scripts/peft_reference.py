#!/usr/bin/env python3
"""PEFT LoRA reference logits and interop fixtures (dev-only; never a project dependency).

Hugging Face transformers + PEFT are the source of truth for the adapter format rustmlx
reads and writes (see docs/LORA_INTEROP.md). This script runs them on the CPU in float32
with eager attention (no SDPA/flash) and a single thread, so the reference is stable.

Setup (a throwaway venv outside the repo; CPU-only torch wheel):

    python3 -m venv /tmp/peftvenv
    /tmp/peftvenv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
    /tmp/peftvenv/bin/pip install transformers peft safetensors

Versions the committed fixtures were made with are recorded in their reference JSON
(torch 2.15.0, transformers 5.27.0, peft 0.22.0, safetensors 0.8.0, Python 3.15).

Modes:

    # logits [T, vocab] (f32) of a model dir, optionally with a PEFT adapter dir
    python scripts/peft_reference.py logits --model DIR [--adapter DIR] --tokens 1,2,3 [--out FILE]

    # (re)generate the tiny random Qwen3 model, three adapters and reference logits
    python scripts/peft_reference.py fixtures --out crates/rustmlx/tests/fixtures/peft

    # compare two logits JSON files (e.g. rustmlx's examples/peft_logits output vs PEFT)
    python scripts/peft_reference.py compare A.json B.json [--key base]

Logits JSON: {"tokens": [...], "shape": [T, V], "logits": [[...], ...]}; each number is
the shortest decimal that round-trips the f32 value (exact when parsed as f64 -> f32).
"""
import argparse, json, math, os, shutil, sys

TOKENS = [3, 17, 42, 5, 88, 0, 61, 29, 95, 12]  # fixed sequence for the fixtures (vocab 96)

TINY = dict(
    vocab_size=96,
    hidden_size=64,
    intermediate_size=80,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,  # != hidden / heads, as in real Qwen3
    rms_norm_eps=1e-6,
    rope_theta=1_000_000.0,
    max_position_embeddings=128,
    tie_word_embeddings=True,
)

# PEFT adapters written by `fixtures`: name -> LoraConfig kwargs (r=4, alpha=8 throughout).
ADAPTERS = {
    # all 7 projections via PEFT's own "all-linear" expansion (lm_head excluded by PEFT)
    "lora": dict(r=4, lora_alpha=8, target_modules="all-linear"),
    # rank-stabilised: scale = alpha / sqrt(r) = 4 instead of alpha / r = 2
    "rslora": dict(r=4, lora_alpha=8, use_rslora=True, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
    # per-module rank/alpha; first matching key wins, so the layer-0 q_proj entry must
    # precede the bare "q_proj" one. Scales: L0 q 8/2=4, L1 q 8/6, v 6/4, L1 up 3/4,
    # down 8/8, the rest 8/4.
    "rank_pattern": dict(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        rank_pattern={"model.layers.0.self_attn.q_proj": 2, "q_proj": 6, "down_proj": 8},
        alpha_pattern={"v_proj": 6, "layers.1.mlp.up_proj": 3},
    ),
}


def _torch():
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return torch


def versions():
    import peft, safetensors, torch, transformers

    return {
        "python": "%d.%d.%d" % sys.version_info[:3],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "safetensors": safetensors.__version__,
    }


def compute_logits(model_dir, adapter_dir, tokens):
    """[T, V] float32 logits as nested Python floats (each exactly an f32 value)."""
    torch = _torch()
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager")
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
    model.eval()
    with torch.no_grad():
        out = model(input_ids=torch.tensor([tokens], dtype=torch.long), use_cache=False)
    logits = out.logits[0].to(torch.float32)
    assert logits.dtype == torch.float32
    return [[float(v) for v in row] for row in logits.tolist()]


def logits_doc(tokens, rows):
    return {"tokens": list(tokens), "shape": [len(rows), len(rows[0])], "logits": rows}


def cmd_logits(a):
    tokens = [int(t) for t in a.tokens.split(",") if t.strip()]
    doc = logits_doc(tokens, compute_logits(a.model, a.adapter, tokens))
    text = json.dumps(doc)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    else:
        print(text)


def _random_qwen3(seed):
    """Tiny Qwen3ForCausalLM with weights large enough that logits are O(1)."""
    torch = _torch()
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(**TINY)
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(cfg).to(torch.float32)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):  # RMSNorm gains around 1
                p.copy_(1.0 + (torch.rand(p.shape, generator=g) * 2 - 1) * 0.3)
            elif name.endswith("embed_tokens.weight"):
                p.copy_((torch.rand(p.shape, generator=g) * 2 - 1))
            else:  # Linear [out, in]: U(-1/sqrt(in), 1/sqrt(in))
                bound = 1.0 / math.sqrt(p.shape[1])
                p.copy_((torch.rand(p.shape, generator=g) * 2 - 1) * bound)
    model.tie_weights()
    model.eval()
    return model


def _randomise_lora(peft_model, seed):
    """PEFT initialises lora_B to zero; give A and B nonzero values (B big enough that the
    adapter visibly moves the logits)."""
    torch = _torch()
    g = torch.Generator().manual_seed(seed)
    n = 0
    with torch.no_grad():
        for name, p in sorted(peft_model.named_parameters()):
            if ".lora_A." in name:
                bound = 1.0 / math.sqrt(p.shape[1])
                p.copy_((torch.rand(p.shape, generator=g) * 2 - 1) * bound)
                n += 1
            elif ".lora_B." in name:
                p.copy_((torch.rand(p.shape, generator=g) * 2 - 1) * 0.1)
                n += 1
    assert n > 0, "no LoRA parameters found"


def _dump_ref(ref, f):
    """Indented structure, one logits row per line (small diffs on regeneration)."""
    f.write("{\n")
    items = list(ref.items())
    for i, (k, v) in enumerate(items):
        if k == "logits":
            f.write(' "logits": {\n')
            names = list(v)
            for j, n in enumerate(names):
                rows = ",\n".join("   " + json.dumps(r) for r in v[n])
                f.write(f"  {json.dumps(n)}: [\n{rows}\n  ]" + ("," if j + 1 < len(names) else "") + "\n")
            f.write(" }")
        else:
            f.write(f" {json.dumps(k)}: {json.dumps(v)}")
        f.write(",\n" if i + 1 < len(items) else "\n")
    f.write("}\n")


def cmd_fixtures(a):
    # PEFT writes target_modules from a Python set; a fixed hash seed makes its order (and so
    # adapter_config.json) reproducible without editing PEFT's output.
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)
    _torch()
    from peft import LoraConfig, get_peft_model
    from safetensors import safe_open

    out = a.out
    os.makedirs(out, exist_ok=True)
    base_dir = os.path.join(out, "base")
    if os.path.exists(base_dir):
        shutil.rmtree(base_dir)

    model = _random_qwen3(seed=1234)
    model.save_pretrained(base_dir, safe_serialization=True)
    for extra in os.listdir(base_dir):  # keep only what a model dir needs
        if extra not in ("config.json", "model.safetensors"):
            os.remove(os.path.join(base_dir, extra))

    ref = {"generator": "scripts/peft_reference.py fixtures", "versions": versions(), "tokens": TOKENS, "logits": {}, "scales": {}}
    ref["logits"]["base"] = compute_logits(base_dir, None, TOKENS)

    for i, (name, kw) in enumerate(ADAPTERS.items()):
        adir = os.path.join(out, name)
        if os.path.exists(adir):
            shutil.rmtree(adir)
        base = _random_qwen3(seed=1234)
        # a stable, non-path base id: PEFT would otherwise record the local path
        base.name_or_path = "rustmlx-tiny-qwen3"
        cfg = LoraConfig(task_type="CAUSAL_LM", lora_dropout=0.0, bias="none", **kw)
        pm = get_peft_model(base, cfg)
        _randomise_lora(pm, seed=100 + i)
        # record the scales PEFT actually uses, per module
        scales = {}
        for mname, mod in pm.named_modules():
            sc = getattr(mod, "scaling", None)
            if isinstance(sc, dict) and "default" in sc and hasattr(mod, "lora_A"):
                key = mname.removeprefix("base_model.model.")
                scales[key] = {"r": mod.r["default"], "alpha": mod.lora_alpha["default"], "scaling": mod.scaling["default"]}
        ref["scales"][name] = scales
        pm.save_pretrained(adir, save_embedding_layers=False)
        for extra in os.listdir(adir):
            if extra not in ("adapter_config.json", "adapter_model.safetensors"):
                os.remove(os.path.join(adir, extra))
        with safe_open(os.path.join(adir, "adapter_model.safetensors"), "pt") as f:
            assert all(".lora_A.weight" in k or ".lora_B.weight" in k for k in f.keys())
        # reference: reload from disk, exactly as a consumer of the saved adapter would
        ref["logits"][name] = compute_logits(base_dir, adir, TOKENS)

    base_rows = ref["logits"]["base"]
    for name in ADAPTERS:
        d = max(abs(x - y) for ra, rb in zip(ref["logits"][name], base_rows) for x, y in zip(ra, rb))
        print(f"{name}: max |adapter - base| logit change = {d:.4g}")
    with open(os.path.join(out, "reference_logits.json"), "w") as f:
        _dump_ref(ref, f)
    for root, _, files in sorted(os.walk(out)):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            print(f"{os.path.relpath(p, out):45s} {os.path.getsize(p):8d} bytes")


def _load_rows(path, key):
    with open(path) as f:
        doc = json.load(f)
    if "logits" in doc and isinstance(doc["logits"], dict):
        return doc["logits"][key]
    return doc["logits"]


def gap(a, b):
    """(max abs diff, max abs diff / max |b|, max elementwise rel diff with |b| > 1e-3)."""
    mad, mag, rel = 0.0, 0.0, 0.0
    for ra, rb in zip(a, b, strict=True):
        for x, y in zip(ra, rb, strict=True):
            d = abs(x - y)
            mad, mag = max(mad, d), max(mag, abs(y))
            if abs(y) > 1e-3:
                rel = max(rel, d / abs(y))
    return mad, mad / mag, rel


def cmd_compare(a):
    mad, norm, rel = gap(_load_rows(a.a, a.key), _load_rows(a.b, a.key))
    print(f"max_abs={mad:.3e} max_abs/max|ref|={norm:.3e} max_rel(|ref|>1e-3)={rel:.3e}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("logits")
    s.add_argument("--model", required=True)
    s.add_argument("--adapter")
    s.add_argument("--tokens", required=True, help="comma-separated token ids")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_logits)
    s = sub.add_parser("fixtures")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_fixtures)
    s = sub.add_parser("compare")
    s.add_argument("a")
    s.add_argument("b", help="reference")
    s.add_argument("--key", default="base", help="entry of a fixtures reference file")
    s.set_defaults(fn=cmd_compare)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
