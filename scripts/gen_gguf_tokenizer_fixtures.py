#!/usr/bin/env python3
"""Generate GGUF tokenizer fixtures and the GGUF reference's regex character tables (dev-only).

The oracle is the GGUF reference's own tokenizer (not a project dependency).
Three outputs:

1. crates/rustmlx/src/tokenizer/gguf_ref_tables.rs: which non-ASCII code points
   the GGUF reference's pre-tokenizer treats as \\p{L}, \\p{N} and \\s. The GGUF reference classifies with
   its own Unicode tables (often an older Unicode than Hugging Face's Oniguruma), so they
   are measured from the binary: tokenizer-only GGUF files whose only merges are
   "P x" (P = 'a', '1' or '!', x = any byte) show whether P and a following code point
   end up in one pre-tokenizer piece (the merge fires) or not.
2. Two small tokenizer-only GGUF files converted from the HF fixtures (Qwen2 and
   Llama-3 pre-tokenizers, user-defined and control tokens), and the reference tokenizer's ids for
   a multilingual and fuzz corpus on each: tests/fixtures/gguf_tok_{qwen2,llama3}.gguf and
   *_cases.json.
3. If a real GGUF is given, the reference tokenizer's ids for the same corpus on it:
   tests/fixtures/gguf_tok_real_cases.json (checked by an ignored test that needs the file).

Each *_cases.json also records the corpus tokenized with `--no-parse-special`
("no_parse_special"; the reference perplexity tool's mode): only user-defined tokens are split out.

To keep it fast, a corpus is tokenized in one call with the cases joined by a control
token: the GGUF reference splits special tokens out first and tokenizes each fragment on its own,
so the joined result splits back into per-case ids exactly (a sample is re-run case by
case and must agree).

Usage: python3 scripts/gen_gguf_tokenizer_fixtures.py [path/to/model.gguf]
       (REF_TOKENIZE=/path/to/binary overrides the binary; default: on PATH)
"""
import json, os, random, struct, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "crates/rustmlx/tests/fixtures")
TABLES = os.path.join(ROOT, "crates/rustmlx/src/tokenizer/gguf_ref_tables.rs")
BIN = os.environ.get("REF_TOKENIZE", "llama-tokenize")

# ---- a minimal GGUF v3 writer ----------------------------------------------------------
T_U32, T_F32, T_BOOL, T_STR, T_ARR, T_I32 = 4, 6, 7, 8, 9, 5

def _str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

def _val(t, v):
    if t == T_U32:
        return struct.pack("<I", v)
    if t == T_I32:
        return struct.pack("<i", v)
    if t == T_F32:
        return struct.pack("<f", v)
    if t == T_BOOL:
        return struct.pack("<B", 1 if v else 0)
    if t == T_STR:
        return _str(v)
    raise ValueError(t)

def gguf(kvs):
    """Tokenizer-only GGUF (no tensors). kvs: [(key, type, value)]; arrays: (T_ARR, (elem_type, list))."""
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs))
    for k, t, v in kvs:
        out += _str(k) + struct.pack("<I", t)
        if t == T_ARR:
            et, items = v
            out += struct.pack("<IQ", et, len(items)) + b"".join(_val(et, x) for x in items)
        else:
            out += _val(t, v)
    return out + b"\0" * (-len(out) % 32)

def hparams(pre):
    a = "qwen3"
    return [("general.architecture", T_STR, a), ("general.name", T_STR, "fixture"),
            (a + ".block_count", T_U32, 1), (a + ".context_length", T_U32, 256),
            (a + ".embedding_length", T_U32, 8), (a + ".feed_forward_length", T_U32, 16),
            (a + ".attention.head_count", T_U32, 1), (a + ".attention.head_count_kv", T_U32, 1),
            (a + ".attention.key_length", T_U32, 8), (a + ".attention.value_length", T_U32, 8),
            (a + ".attention.layer_norm_rms_epsilon", T_F32, 1e-6), (a + ".rope.freq_base", T_F32, 10000.0),
            ("tokenizer.ggml.model", T_STR, "gpt2"), ("tokenizer.ggml.pre", T_STR, pre)]

def vocab_kvs(tokens, types, merges, extra):
    return [("tokenizer.ggml.tokens", T_ARR, (T_STR, tokens)), ("tokenizer.ggml.token_type", T_ARR, (T_I32, types)),
            ("tokenizer.ggml.merges", T_ARR, (T_STR, merges))] + extra

# ---- the reference tokenizer ------------------------------------------------------------------
def tokenize(model, text, add_bos, parse_special=True):
    args = [BIN, "-m", model, "--stdin", "--ids", "--no-escape", "--log-disable"]
    if not add_bos:
        args.append("--no-bos")
    if not parse_special:
        args.append("--no-parse-special")
    r = subprocess.run(args, input=text.encode("utf-8"), capture_output=True, check=True)
    line = [l for l in r.stdout.decode().splitlines() if l.startswith("[")][-1]
    return json.loads(line)

def version():
    r = subprocess.run([BIN, "--version"], capture_output=True)
    out = (r.stdout + r.stderr).decode()
    return [l for l in out.splitlines() if l.startswith("version")][0].strip()

def byte_chars():
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}

BC = byte_chars()

# ---- 1. character tables -------------------------------------------------------------
def probe(tmp, pre, p):
    """Set of non-ASCII code points c such that `P c` is one GGUF reference piece."""
    chars = [BC[b] for b in range(256)]
    merged = [p + x for x in chars if x != BC[0x20]]
    tokens = chars + merged
    tid = {t: i for i, t in enumerate(tokens)}
    path = os.path.join(tmp, f"probe_{ord(p)}.gguf")
    with open(path, "wb") as f:
        f.write(gguf(hparams(pre) + vocab_kvs(tokens, [1] * len(tokens), [p + " " + x for x in chars if x != BC[0x20]],
                                              [("tokenizer.ggml.add_bos_token", T_BOOL, False)])))
    sp, pid, merged_ids = tid[BC[0x20]], tid[p], set(tid[m] for m in merged)
    cps = [c for c in range(0x80, 0x110000) if not 0xD800 <= c <= 0xDFFF]
    inside = set()
    for k in range(0, len(cps), 40000):
        chunk = cps[k:k + 40000]
        ids = tokenize(path, "".join(" " + p + chr(c) for c in chunk), False)
        got = [ids[i + 1] for i in range(len(ids) - 1) if ids[i] == sp and (ids[i + 1] == pid or ids[i + 1] in merged_ids)]
        assert len(got) == len(chunk), (p, k, len(got), len(chunk))
        inside.update(c for c, t in zip(chunk, got) if t in merged_ids)
    return inside

def ranges(s):
    out, start, prev = [], None, None
    for c in sorted(s):
        if start is None:
            start = prev = c
        elif c == prev + 1:
            prev = c
        else:
            out.append((start, prev))
            start = prev = c
    if start is not None:
        out.append((start, prev))
    return out

def write_tables(tmp, ver):
    letter = probe(tmp, "qwen2", "a")
    mark = probe(tmp, "qwen35", "a") - letter
    assert probe(tmp, "qwen4", "a") == (letter | mark)
    number = probe(tmp, "llama-bpe", "1")
    other = probe(tmp, "qwen2", "!")
    assert probe(tmp, "qwen35", "!") == (other - mark) and probe(tmp, "qwen4", "!") == (other - mark)
    allcp = set(c for c in range(0x80, 0x110000) if not 0xD800 <= c <= 0xDFFF)
    assert not (letter & number) and not (letter & other) and not (number & other) and mark <= other
    space = allcp - letter - number - other

    def table(name, doc, s):
        lines, line = [], "    "
        for item in (f"(0x{a:x}, 0x{b:x})" for a, b in ranges(s)):
            if len(line) + len(item) + 2 > 118:
                lines.append(line.rstrip())
                line = "    "
            line += item + ", "
        lines.append(line.rstrip())
        return f"/// {doc}\npub(crate) static {name}: &[(u32, u32)] = &[\n" + "\n".join(lines) + "\n];\n"

    src = ("// @generated by scripts/gen_gguf_tokenizer_fixtures.py: non-ASCII character classes probed from\n"
           f"// the GGUF reference's tokenizer ({ver}). Do not edit.\n\n"
           "/// The GGUF reference build these tables were measured from.\n"
           f"pub const GGUF_REF_VERSION: &str = {json.dumps(ver)};\n\n"
           + table("LETTER", "Non-ASCII code points the GGUF reference's pre-tokenizer treats as `\\p{L}`.", letter) + "\n"
           + table("MARK", "Non-ASCII code points the GGUF reference's `qwen35` / `qwen4` pre-tokenizers treat as `\\p{M}`.", mark) + "\n"
           + table("NUMBER", "Non-ASCII code points the GGUF reference's pre-tokenizer treats as `\\p{N}`.", number) + "\n"
           + table("SPACE", "Non-ASCII code points the GGUF reference's pre-tokenizer treats as `\\s`.", space))
    with open(TABLES, "w") as f:
        f.write(src)
    print(f"tables: {len(letter)} letters, {len(mark)} marks, {len(number)} numbers, {len(space)} spaces (non-ASCII)")

# ---- 2. fixture tokenizers -----------------------------------------------------------
def from_hf(name, pre, add_bos):
    hf = json.load(open(os.path.join(FIX, f"tokenizer_{name}.json")))
    vocab = dict(hf["model"]["vocab"])
    types = {i: 1 for i in vocab.values()}
    for t in hf["added_tokens"]:
        vocab[t["content"]] = t["id"]
        types[t["id"]] = 3 if t["special"] else 4
    n = max(vocab.values()) + 1
    tokens, tt = [f"[PAD{i}]" for i in range(n)], [5] * n
    for s, i in vocab.items():
        tokens[i], tt[i] = s, types[i]
    if name == "qwen":
        # NORMAL-typed tokens that the GGUF reference promotes to control tokens by their text
        tokens += ["</s>", "<|fim_prefix|>"]
        tt += [1, 1]
    merges = [m if isinstance(m, str) else " ".join(m) for m in hf["model"]["merges"]]
    extra = [("tokenizer.ggml.bos_token_id", T_U32, 0), ("tokenizer.ggml.eos_token_id", T_U32, 1 if name == "llama3" else 0),
             ("tokenizer.ggml.add_bos_token", T_BOOL, add_bos)]
    path = os.path.join(FIX, f"gguf_tok_{'llama3' if name == 'llama3' else pre}.gguf")
    with open(path, "wb") as f:
        f.write(gguf(hparams(pre) + vocab_kvs(tokens, tt, merges, extra)))
    return path, tokens, tt

PROMOTED = ["<|eot_id|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>", "<|end_of_text|>", "<EOT>", "_<EOT>",
            "[EOT]", "<｜end▁of▁sentence｜>", "<end_of_utterance>", "<|eom_id|>", "<|fim_prefix|>", "<fim-prefix>",
            "<fim_prefix>", "<PRE>", "<|fim_suffix|>", "<|fim_middle|>", "<|fim_pad|>", "<|fim_repo|>", "<|repo_name|>",
            "<|file_sep|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>", "</s>", "[EOS]", "<PAD>", "[PAD]", "<REPO>"]

def corpus(seed, n):
    random.seed(seed)
    fixed = ["Hello world", "Hello, world! How's it going? I'M FINE, you'RE?", "don't won't y'all 'tis", "ſ 'ſ x'ſ 'S 'Ll",
             "def f(x):\n    return x**2  # comment\n\n\n", "a\r\nb\rc\n\r\n  \t d", "1234567 3.14159 -42 1,000,000",
             "  leading and trailing   ", "中文测试，你好世界！", "日本語のテキストです。カタカナ", "한국어 텍스트입니다",
             "Привет, мир!", "مرحبا بالعالم", "שלום עולם", "नमस्ते दुनिया", "สวัสดีชาวโลก", "Γειά σου Κόσμε",
             "emoji 😀👍🏽 👨‍👩‍👧 🇺🇸", "tabs\tand nbsp ideographic　line sep\u0085nel",
             "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", "<|begin_of_text|>x<|eot_id|>", "<|im_start|><|im_end|>",
             "x<|endoftext|>y", "<|im_", "<|im_start", "im_end|>", "<<|im_start|>>", "<think>\n\n</think>\n\nok",
             "!!!???...", "''''", "' s", "'S'T'RE'VE'M'LL'D", "x" * 100, " " * 20, "\n" * 5, "١٢٣ ²³ ½ Ⅻ ①", "é",
             "café naïve", "café naïve", "a", " ", "Ǆ ǅ ǆ ﬁ", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢", "Ġfoo a b é foo", "a bc a  b",
             "hi!!\n x's", "ab࢏cd ౜x ꟎꟏y Ᲊᲊ \U000105c0", "a" * 1000, "\U0010ffff\U000e0001",
             "​‍﻿ zero width", "x\ty\u000bz\u000cw", "a\u0000b",
             # control and user-defined tokens of the fixtures and Qwen3, for --no-parse-special
             "x<|endoftext|>y<|im_start|>a b é Ġfoo<think>z</think><tool_call>{}</tool_call><|im_end|>",
             "<tool_response><|fim_prefix|></s><|eot_id|><|begin_of_text|>Ġfooa béé"] + PROMOTED + [" ".join(PROMOTED)]
    pools = [" ", " ", "\n", "\t", "\r", "'", "s", "t", "S", "a", "Z", "0", "9", "!", ".", ",", "-", " ", "　",
             "é", "ß", "中", "ж", "ك", "😀", "٣", "²", "ſ", "<|im_start|>", "<|im_end|>", "<", "|", ">", " ", "\u0085",
             "ǅ", "</s>", "Ġfoo", "a b", "́", "Ᲊ"]
    out = list(fixed)
    for _ in range(n):
        out.append("".join(random.choice(pools) for _ in range(random.randint(1, 30))))
    for _ in range(n):
        out.append("".join(chr(random.choice([random.randint(0x20, 0x7e), random.randint(0xa0, 0x2fff), random.randint(0x3000, 0xd7ff),
                                              random.randint(0xe000, 0xffff), random.randint(0x10000, 0x3ffff)])) for _ in range(random.randint(1, 12))))
    return [t for t in out if "\0" not in t]  # the reference tokenizer reads C strings in places

def joined(model, sep, texts, parse_special=True):
    """Each text's ids, from one reference tokenizer call on the texts joined by `sep` (a token
    split out in this mode, absent from the texts); a sample is re-run case by case."""
    assert all(sep not in t for t in texts)
    ids = tokenize(model, sep.join(texts), False, parse_special)
    sep_id = tokenize(model, sep, False, parse_special)
    assert len(sep_id) == 1, sep_id
    parts, cur = [], []
    for i in ids:
        if i == sep_id[0]:
            parts.append(cur)
            cur = []
        else:
            cur.append(i)
    parts.append(cur)
    assert len(parts) == len(texts), (len(parts), len(texts))
    random.seed(1)
    for k in random.sample(range(len(texts)), min(60, len(texts))):
        assert tokenize(model, texts[k], False, parse_special) == parts[k], texts[k]
    return parts

def no_parse_special(model, sep, texts):
    """The reference tokenizer with --no-parse-special on each text: joined by `sep` (a user-defined token,
    still split in this mode) where possible, else one call per text."""
    out = {}
    if sep is not None:
        rest = [t for t in texts if sep not in t]
        out.update(zip(rest, joined(model, sep, rest, False)))
    for t in texts:
        if t not in out:
            out[t] = tokenize(model, t, False, False)
    return [{"text": t, "ids": out[t]} for t in texts]

def run_corpus(model, sep, all_texts, out_name, meta, nps_sep):
    """`cases` and `with_special`: the texts without `sep`; `no_parse_special`: all texts."""
    texts = [t for t in all_texts if sep not in t]
    parts = joined(model, sep, texts)
    cases = [{"text": t, "ids": p} for t, p in zip(texts, parts)]
    # The reference tokenizer passes add_special = the model's add_bos_token (unless --no-bos), so
    # BOS and EOS are added only for models that add BOS
    add_special = tokenize(model, "a", True) != tokenize(model, "a", False)
    special = [{"text": t, "ids": tokenize(model, t, True)} for t in texts[:8] + [""]]
    payload = {"gguf_ref": meta, "add_special": add_special, "cases": cases, "with_special": special,
               "no_parse_special": no_parse_special(model, nps_sep, all_texts)}
    with open(os.path.join(FIX, out_name), "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=0)
    print(f"{out_name}: {len(cases)} cases")

def main():
    ver = version()
    with tempfile.TemporaryDirectory() as tmp:
        write_tables(tmp, ver)
    texts = corpus(7, 700)
    q, _, _ = from_hf("qwen", "qwen2", False)
    # --no-parse-special separators: user-defined tokens ("Ġfoo" in the Qwen2 fixture,
    # "<tool_response>" in Qwen3); the Llama-3 fixture has none, so one call per text
    run_corpus(q, "<|endoftext|>", texts, "gguf_tok_qwen2_cases.json", ver, "Ġfoo")
    q35, _, _ = from_hf("qwen", "qwen35", False)
    run_corpus(q35, "<|endoftext|>", texts, "gguf_tok_qwen35_cases.json", ver, "Ġfoo")
    l, _, _ = from_hf("llama3", "llama-bpe", True)
    run_corpus(l, "<|eot_id|>", texts, "gguf_tok_llama3_cases.json", ver, None)
    if len(sys.argv) > 1:
        run_corpus(sys.argv[1], "<|endoftext|>", texts, "gguf_tok_real_cases.json", ver,
                   "<tool_response>")

if __name__ == "__main__":
    main()
