#!/usr/bin/env python3
"""Chat-template goldens made with Python jinja2 (3.1.6), for the Jinja engine's byte-exactness tests.

Two modes.

  gen_template_fixtures.py synthetic
      Re-renders the committed SYNTHETIC templates (written for this repository, containing no model
      vendor's text) over the inputs already stored in the case files and rewrites their `out` /
      `error` entries:
        crates/rustmlx/tests/fixtures/muse15_chat_template.jinja  -> muse15_template_cases.json
        crates/rustmlx/tests/fixtures/mistral_small4_template.jinja -> mistral_small4_template_golden.json
        crates/rustmlx/tests/fixtures/nemotron_h_chat_template.jinja -> nemotron_h_template_cases.json
        crates/rustmlx/tests/fixtures/nanbeige_chat_template.jinja -> nanbeige_template_cases.json
        crates/rustmlx/tests/fixtures/minicpm5_chat_template.jinja -> minicpm5_template_cases.json
        crates/rustmlx/tests/fixtures/lfm2_chat_template.jinja -> lfm2_template_cases.json
      The case files are the only place the inputs (`ctx`) live; add a case by adding an entry with a
      `ctx` and running this mode.

  gen_template_fixtures.py local [--muse15 GGUF] [--small4 GGUF] [--nemotron GGUF] [--nanbeige GGUF] [--minicpm5 GGUF] [--lfm2 GGUF] [--models DIR]
      Renders the same inputs through the REAL template embedded in a model's GGUF
      (`tokenizer.chat_template`) and writes the goldens to crates/rustmlx/tests/fixtures/local/
      (git-ignored). The real template text is never written to disk by this script and must not be
      committed. `cargo test -p rustmlx --test real_template_local -- --ignored` then renders the
      template read from the same GGUF with rustmlx and compares. Defaults, under $RUSTMLX_MODELS_DIR
      or $HOME/models:
        Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
        Mistral-Small-4-GGUF/*-00001-of-00002.gguf
        Nemotron-3-Nano-GGUF/Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf
        Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q4_K_M.gguf
        MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
        LFM2-8B-A1B-GGUF/LFM2-8B-A1B-Q4_K_M.gguf
      (the Nemotron template is under the NVIDIA Open Model License and the LFM2 one under Liquid AI's LFM Open License,
      which is why only synthetic stand-ins are committed)

Environment: `pip install jinja2==3.1.6` (any virtualenv; the repository itself has no Python
dependency). The renderer mirrors the Hugging Face chat-template environment: an immutable sandbox,
trim_blocks + lstrip_blocks, `raise_exception`, a `tojson` that keeps non-ASCII text and the default
JSON separators, and the `{% generation %}` block as a pass-through. `strftime_now` is deliberately
undefined, so every Muse 1.5 case must pass `current_date` (null for "no date"): the engine under test
defines `strftime_now` from the real clock, and a case without the variable would only pass on the day
it was generated.
"""
import glob
import json
import os
import struct
import sys

from jinja2 import nodes
from jinja2.exceptions import TemplateError
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "crates/rustmlx/tests/fixtures")
LOCAL = os.path.join(FIX, "local")


class GenerationTag(Extension):
    """`{% generation %}...{% endgeneration %}` renders its body unchanged."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return nodes.Scope(parser.parse_statements(("name:endgeneration",), drop_needle=True))


def _raise(msg):
    raise TemplateError(msg)


def render(source, ctx):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[GenerationTag])
    env.policies["json.dumps_function"] = lambda o, **kw: json.dumps(o, ensure_ascii=False)
    env.filters["tojson"] = lambda o, **kw: json.dumps(o, ensure_ascii=False)
    env.globals["raise_exception"] = _raise
    return env.from_string(source).render(**ctx)


def fill(source, cases):
    """cases: dict name -> case, or list of cases; sets `out` or `error` on each."""
    items = cases.values() if isinstance(cases, dict) else cases
    for case in items:
        if "current_date" not in case["ctx"] and "strftime_now" in source:
            raise SystemExit("case without current_date would depend on the clock: " + json.dumps(case["ctx"])[:120])
        case.pop("out", None)
        case.pop("error", None)
        try:
            case["out"] = render(source, case["ctx"])
        except TemplateError as e:
            case["error"] = e.message


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.write("\n")


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def gguf_chat_template(path):
    """`tokenizer.chat_template` of a GGUF file (first shard of a split), reading only the header."""
    sizes = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:

        def take(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def string():
            return f.read(take("Q")).decode("utf-8")

        def value(t):
            if t in sizes:
                return take(sizes[t])
            if t == 8:
                return string()
            if t == 9:
                et, n = take("I"), take("Q")
                return [value(et) for _ in range(n)]
            raise ValueError(f"gguf value type {t}")

        assert f.read(4) == b"GGUF"
        take("I")
        take("Q")
        for _ in range(take("Q")):
            key, t = string(), take("I")
            v = value(t)
            if key == "tokenizer.chat_template":
                return v
    raise SystemExit(f"{path}: no tokenizer.chat_template")


def models_dir(arg):
    return arg or os.environ.get("RUSTMLX_MODELS_DIR") or os.path.expanduser("~/models")


def main(argv):
    if not argv or argv[0] not in ("synthetic", "local"):
        raise SystemExit(__doc__)
    mode, opts = argv[0], dict(zip(argv[1::2], argv[2::2]))
    pairs = [
        ("muse15_chat_template.jinja", "muse15_template_cases.json", "muse15", "--muse15", "Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
        ("mistral_small4_template.jinja", "mistral_small4_template_golden.json", "small4", "--small4", "Mistral-Small-4-GGUF/*-00001-of-00002.gguf"),
        ("nemotron_h_chat_template.jinja", "nemotron_h_template_cases.json", "nemotron", "--nemotron", "Nemotron-3-Nano-GGUF/Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf"),
        ("nanbeige_chat_template.jinja", "nanbeige_template_cases.json", "nanbeige", "--nanbeige", "Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q4_K_M.gguf"),
        ("minicpm5_chat_template.jinja", "minicpm5_template_cases.json", "minicpm5", "--minicpm5", "MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"),
        ("lfm2_chat_template.jinja", "lfm2_template_cases.json", "lfm2", "--lfm2", "LFM2-8B-A1B-GGUF/LFM2-8B-A1B-Q4_K_M.gguf"),
    ]
    for tmpl, cases_file, tag, flag, default in pairs:
        cases = read_json(os.path.join(FIX, cases_file))
        if mode == "synthetic":
            with open(os.path.join(FIX, tmpl), encoding="utf-8") as f:
                fill(f.read(), cases)
            write_json(os.path.join(FIX, cases_file), cases)
            print("wrote", cases_file)
        else:
            gg = opts.get(flag) or (glob.glob(os.path.join(models_dir(opts.get("--models")), default)) or [None])[0]
            if not gg or not os.path.exists(gg):
                print(f"{tag}: GGUF not found, skipped")
                continue
            fill(gguf_chat_template(gg), cases)
            os.makedirs(LOCAL, exist_ok=True)
            out = os.path.join(LOCAL, f"{tag}_cases.json")
            write_json(out, cases)
            print(f"{tag}: {gg} -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
