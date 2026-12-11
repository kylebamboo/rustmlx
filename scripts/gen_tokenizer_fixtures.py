#!/usr/bin/env python3
"""Generate tokenizer fixtures with Hugging Face `tokenizers` (dev-only; not a dependency).

Trains small byte-level BPE tokenizers in six configurations (Qwen-, Qwen3.5-, Llama-3- and
GPT-2-style pre-tokenization; Llama-3 with ByteLevel add_prefix_space; Qwen with the
ByteLevel `use_regex` key absent, which HF reads as true) and records HF's encodings and
decodings of a fuzz corpus, so the Rust tokenizer is checked against the reference
implementation without any model download.

Usage: python3 -m venv /tmp/v && /tmp/v/bin/pip install tokenizers
       /tmp/v/bin/python scripts/gen_tokenizer_fixtures.py crates/rustmlx/tests/fixtures [kind,kind,...]
"""
import json, random, sys, unicodedata as ud
from tokenizers import Tokenizer, Regex, models, normalizers, pre_tokenizers, decoders, processors, trainers, AddedToken

QWEN = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
LLAMA3 = QWEN.replace(r"|\p{N}|", r"|\p{N}{1,3}|")
# Qwen3.5: combining marks join letter runs
QWEN35 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
# marks with canonical combining class 0 (NFC-stable): Mc vowel signs, Me enclosing marks
MARKS = ["ा", "ः", "ಾ", "⃝", "ା", "ါ", "ា"]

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

def corpus(seed, n, marks=False):
    random.seed(seed)
    fixed = ["Hello world", "Hello, world! How's it going? I'M FINE, you'RE?", "don't won't y'all 'tis", "ſ 'ſ x'ſ",
             "def f(x):\n    return x**2  # comment\n\n\n", "a\r\nb\rc\n\r\n  \t d", "1234567 3.14159 -42 1,000,000",
             "  leading and trailing   ", "中文测试，你好世界！", "Привет, мир!", "مرحبا بالعالم", "emoji 😀👍🏽 👨‍👩‍👧",
             "tabs\tand nbsp　ideographic line", "<|im_start|>user\nhi<|im_end|>\n", "<|begin_of_text|>x",
             "!!!???...", "''''", "' s", "'S'T'RE'VE'M'LL'D", "x" * 100, " " * 20, "\n" * 5, "١٢٣ ²³ ½ Ⅻ", "é",
             "café naïve", "", "a", " ", "Ǆ ǅ ǆ ﬁ", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢", "Ġfoo a b é", "hi!!\n x's",
             # letters assigned after HF's Oniguruma Unicode version: not \\p{L} to HF
             "ab\u088fcd \u0c5cx \ua7ce\ua7cfy", "a" * 2000]
    if marks:
        fixed += ["कार", "aःb c⃝", " ा", "'ाs", "1ा2", "!ा!", "ಾಾ x", "ा\nा"]
    pools = [" ", " ", "\n", "\t", "\r", "'", "s", "t", "S", "a", "Z", "0", "9", "!", ".", ",", "-", " ", "　",
             "é", "ß", "中", "ж", "ك", "😀", "٣", "²", "ſ", "<|im_start|>", "<|im_end|>", "<", "|", ">", " ", "\u0085", "ǅ"]
    if marks:
        pools += MARKS * 3
    out = list(fixed)
    for _ in range(n):
        out.append("".join(random.choice(pools) for _ in range(random.randint(1, 30))))
    for _ in range(n):
        out.append("".join(chr(random.choice([random.randint(0x20, 0x7e), random.randint(0xa0, 0x2fff), random.randint(0x3000, 0xd7ff), random.randint(0xe000, 0xffff), random.randint(0x10000, 0x1ffff)])) for _ in range(random.randint(1, 12))))
    return out

def build(kind):
    tok = Tokenizer(models.BPE(ignore_merges=kind.startswith("llama3")))
    if kind.startswith("qwen"):
        tok.normalizer = normalizers.NFC()
    if kind == "gpt2":
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True, use_regex=True)
    else:
        pat = QWEN35 if kind == "qwen35" else QWEN if kind.startswith("qwen") else LLAMA3
        bl = pre_tokenizers.ByteLevel(add_prefix_space=(kind == "llama3_prefix"), use_regex=(kind == "qwen_regex"))
        tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(pat), "isolated"), bl])
    tok.decoder = decoders.ByteLevel()
    specials = {"qwen": ["<|endoftext|>", "<|im_start|>", "<|im_end|>"], "llama3": ["<|begin_of_text|>", "<|eot_id|>"], "gpt2": ["<|endoftext|>"]}["qwen" if kind == "qwen35" else kind.split("_")[0]]
    trainer = trainers.BpeTrainer(vocab_size=700, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=specials, show_progress=False)
    tok.train_from_iterator(corpus(7, 1500, kind == "qwen35") + [open(__file__).read()] * 3, trainer)
    if kind == "qwen":
        # non-special added tokens: decoded through the byte map like any token
        tok.add_tokens([AddedToken("é", special=False), AddedToken("Ġfoo", special=False), AddedToken("a b", special=False)])
    if kind.startswith("llama3"):
        bos = tok.token_to_id("<|begin_of_text|>")
        tok.post_processor = processors.TemplateProcessing(single="<|begin_of_text|> $A", special_tokens=[("<|begin_of_text|>", bos)])
    else:
        tok.post_processor = processors.ByteLevel(trim_offsets=False)
    return tok

out_dir = sys.argv[1]
kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["qwen", "llama3", "gpt2", "llama3_prefix", "qwen_regex", "qwen35"]
for kind in kinds:
    path = f"{out_dir}/tokenizer_{kind}.json"
    build(kind).save(path, pretty=False)
    if kind == "qwen_regex":
        j = json.load(open(path))
        del j["pre_tokenizer"]["pretokenizers"][1]["use_regex"]  # absent: HF defaults to true
        json.dump(j, open(path, "w"), ensure_ascii=False, separators=(",", ":"))
    tok = Tokenizer.from_file(path)
    cases = []
    for t in corpus(11, 250, kind == "qwen35"):
        ids = tok.encode(t, add_special_tokens=True).ids
        unstable = kind.startswith("qwen") and any(nfc_unstable_char(c) for c in t)
        cases.append({"text": t, "ids": ids, "nfc_unstable": unstable,
                      "decoded": tok.decode(ids, skip_special_tokens=False), "decoded_skip": tok.decode(ids, skip_special_tokens=True),
                      "pieces": [p for p, _ in tok.pre_tokenizer.pre_tokenize_str(t)]})
    json.dump(cases, open(f"{out_dir}/tokenizer_{kind}_cases.json", "w"), ensure_ascii=False)
    print(kind, len(cases), "cases,", sum(c["nfc_unstable"] for c in cases), "NFC-unstable")
