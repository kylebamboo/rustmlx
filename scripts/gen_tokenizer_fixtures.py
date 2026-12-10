#!/usr/bin/env python3
"""Generate tokenizer fixtures with Hugging Face `tokenizers` (dev-only; not a dependency).

Trains three small byte-level BPE tokenizers (Qwen-, Llama-3- and GPT-2-style
pre-tokenization) and records HF's encodings of a fuzz corpus, so the Rust tokenizer is
checked against the reference implementation without any model download.

Usage: python3 -m venv /tmp/v && /tmp/v/bin/pip install tokenizers
       /tmp/v/bin/python scripts/gen_tokenizer_fixtures.py crates/rustmlx/tests/fixtures
"""
import json, random, sys, unicodedata as ud
from tokenizers import Tokenizer, Regex, models, normalizers, pre_tokenizers, decoders, processors, trainers, AddedToken

QWEN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
LLAMA3 = QWEN.replace(r"|\p{N}|", r"|\p{N}{1,3}|")

def nfc_unstable_char(c):
    if c.isascii():
        return False
    if ud.combining(c) != 0 or not ud.is_normalized("NFC", c):
        return True
    return c in MAYBE

MAYBE = set(chr(c) for c in list(range(0x1161, 0x1176)) + list(range(0x11A8, 0x11C3)))
for cp in range(0x110000):
    if 0xD800 <= cp <= 0xDFFF:
        continue
    d = ud.decomposition(chr(cp))
    if d and not d.startswith("<"):
        p = [int(x, 16) for x in d.split()]
        if len(p) == 2 and ud.normalize("NFC", chr(p[0]) + chr(p[1])) == chr(cp):
            MAYBE.add(chr(p[1]))

def corpus(seed, n):
    random.seed(seed)
    fixed = ["Hello world", "Hello, world! How's it going? I'M FINE, you'RE?", "don't won't y'all 'tis", "ſ 'ſ x'ſ",
             "def f(x):\n    return x**2  # comment\n\n\n", "a\r\nb\rc\n\r\n  \t d", "1234567 3.14159 -42 1,000,000",
             "  leading and trailing   ", "中文测试，你好世界！", "Привет, мир!", "مرحبا بالعالم", "emoji 😀👍🏽 👨‍👩‍👧",
             "tabs\tand nbsp　ideographic line", "<|im_start|>user\nhi<|im_end|>\n", "<|begin_of_text|>x",
             "!!!???...", "''''", "' s", "'S'T'RE'VE'M'LL'D", "x" * 100, " " * 20, "\n" * 5, "١٢٣ ²³ ½ Ⅻ", "é",
             "café naïve", "", "a", " ", "Ǆ ǅ ǆ ﬁ", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢"]
    pools = [" ", " ", "\n", "\t", "\r", "'", "s", "t", "S", "a", "Z", "0", "9", "!", ".", ",", "-", " ", "　",
             "é", "ß", "中", "ж", "ك", "😀", "٣", "²", "ſ", "<|im_start|>", "<|im_end|>", "<", "|", ">", " ", "\u0085", "ǅ"]
    out = list(fixed)
    for _ in range(n):
        out.append("".join(random.choice(pools) for _ in range(random.randint(1, 30))))
    for _ in range(n):
        out.append("".join(chr(random.choice([random.randint(0x20, 0x7e), random.randint(0xa0, 0x2fff), random.randint(0x3000, 0xd7ff), random.randint(0xe000, 0xffff), random.randint(0x10000, 0x1ffff)])) for _ in range(random.randint(1, 12))))
    return out

def build(kind):
    tok = Tokenizer(models.BPE(ignore_merges=(kind == "llama3")))
    if kind == "qwen":
        tok.normalizer = normalizers.NFC()
    if kind == "gpt2":
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True, use_regex=True)
    else:
        pat = QWEN if kind == "qwen" else LLAMA3
        tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pat), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    specials = {"qwen": ["<|endoftext|>", "<|im_start|>", "<|im_end|>"], "llama3": ["<|begin_of_text|>", "<|eot_id|>"], "gpt2": ["<|endoftext|>"]}[kind]
    trainer = trainers.BpeTrainer(vocab_size=700, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=specials, show_progress=False)
    tok.train_from_iterator(corpus(7, 1500) + [open(__file__).read()] * 3, trainer)
    if kind == "llama3":
        bos = tok.token_to_id("<|begin_of_text|>")
        tok.post_processor = processors.TemplateProcessing(single="<|begin_of_text|> $A", special_tokens=[("<|begin_of_text|>", bos)])
    else:
        tok.post_processor = processors.ByteLevel(trim_offsets=False)
    return tok

out_dir = sys.argv[1]
for kind in ["qwen", "llama3", "gpt2"]:
    tok = build(kind)
    tok.save(f"{out_dir}/tokenizer_{kind}.json", pretty=False)
    cases = []
    for t in corpus(11, 250):
        ids = tok.encode(t, add_special_tokens=True).ids
        unstable = kind == "qwen" and any(nfc_unstable_char(c) for c in t)
        cases.append({"text": t, "ids": ids, "nfc_unstable": unstable})
    json.dump(cases, open(f"{out_dir}/tokenizer_{kind}_cases.json", "w"), ensure_ascii=False)
    print(kind, len(cases), "cases,", sum(c["nfc_unstable"] for c in cases), "NFC-unstable")
