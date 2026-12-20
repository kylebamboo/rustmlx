#!/usr/bin/env python3
"""Generate crates/rustmlx/src/tokenizer/gguf_ref_case_tables.rs (dev-only): which non-ASCII
letters the GGUF reference's `kimi-k2` pre-tokenizer counts as `\\p{Lu}|\\p{Lt}` (upper only) and
as `\\p{Ll}` (lower only), measured from the reference binary like gguf_ref_tables.rs.

Its pattern uses `[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]` and `[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]`, so Lm / Lo / M
characters are in both classes. Two probes on a tokenizer-only GGUF whose merges join the probed
code point with 'a' / 'A':
  - `a c` stays one piece iff c is in the lower class (a lower letter continues a lower run);
  - `c A` stays one piece iff c is in the upper class (`[upper]+[lower]*` takes the A).
Usage: REF_TOKENIZE=/path/to/llama-tokenize python3 scripts/gen_kimi_case_tables.py
"""
import os, sys, tempfile, unicodedata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_gguf_tokenizer_fixtures as g

OUT = os.path.join(g.ROOT, "crates/rustmlx/src/tokenizer/gguf_ref_case_tables.rs")
PRE = "kimi-k2"

def probe_after(tmp, p):
    """Code points c such that `p c` is one piece; (last byte of c) is what merges with p."""
    return g.probe(tmp, PRE, p)

def probe_before(tmp, tail):
    """Code points c (letters or marks) such that ` c<tail>` is one piece: `tail` is 'A' or 'Ba',
    its last byte merges with the bytes before it, one merge at a time."""
    chars = [g.BC[b] for b in range(256) if b != 0x20]
    first = [x + tail[0] for x in chars]
    full = [x + tail for x in chars]
    tokens = [g.BC[b] for b in range(256)] + first + (full if len(tail) > 1 else [])
    merges = [x + " " + tail[0] for x in chars] + ([x + tail[0] + " " + tail[1:] for x in chars] if len(tail) > 1 else [])
    if len(tail) > 2:
        raise ValueError(tail)
    tid = {t: i for i, t in enumerate(tokens)}
    path = os.path.join(tmp, "probe_before.gguf")
    with open(path, "wb") as f:
        f.write(g.gguf(g.hparams(PRE) + g.vocab_kvs(tokens, [1] * len(tokens), merges,
                                                    [("tokenizer.ggml.add_bos_token", g.T_BOOL, False)])))
    sp, done = tid[g.BC[0x20]], set(tid[t] for t in (full if len(tail) > 1 else first))
    cps = [c for c in range(0x80, 0x110000) if not 0xD800 <= c <= 0xDFFF and not unicodedata.category(chr(c)).startswith(("Z", "C"))]
    inside = set()
    for k in range(0, len(cps), 40000):
        chunk = cps[k:k + 40000]
        ids = g.tokenize(path, "".join(" " + chr(c) + tail for c in chunk), False)
        segs, cur = [], None
        for i in ids:
            if i == sp:
                if cur is not None:
                    segs.append(cur)
                cur = []
            else:
                cur.append(i)
        segs.append(cur)
        assert len(segs) == len(chunk), (k, len(segs), len(chunk))
        inside.update(c for c, s in zip(chunk, segs) if s[-1] in done)
    return inside

CASE_CHARS = ["\u01c5", "\u01c8", "\u1f88", "\u02b0", "\u1d2c", "\u00aa", "\u00ba", "\u05d0", "\u0e01", "\u30a2",
              "\u3042", "\u0300", "\u0345", "\u00df", "\u01c4", "\u01c6", "\u0130", "\u0131", "\u2160", "\u2170", "\u24b6",
              "\u24d0", "\u00c0", "\u00e0", "\u0416", "\u0436", "\u03a3", "\u03c2", "\u10d0", "\u1c90", "\U00010400", "\U00010428"]

def write_fixture(ver):
    """gguf_tok_kimi-k2.gguf and the reference's ids for strings that put titlecase, modifier and other
    letters, marks and case-less letters next to lower and upper ASCII. The vocabulary merges every
    prefix of each such string byte by byte, so a piece boundary anywhere inside a string shows in
    the ids."""
    sep = "<|endoftext|>"
    pats = [lambda c: c, lambda c: "a" + c, lambda c: c + "a", lambda c: "A" + c, lambda c: c + "A", lambda c: "a" + c + "B",
            lambda c: "A" + c + "b", lambda c: " " + c + "bc", lambda c: c + c + "x", lambda c: "x" + c + c, lambda c: "'s" + c,
            lambda c: c + "'S", lambda c: c + "Bb", lambda c: "x" + c + "Bb", lambda c: c + "BB", lambda c: "Bb" + c + "b",
            lambda c: c + "Ab", lambda c: "AB" + c + "a"]
    strings = [f(c) for c in CASE_CHARS for f in pats]
    tokens = [g.BC[b] for b in range(256)]
    seen = set(tokens)
    merges = []
    for st in strings:
        cur = ""
        for b in st.encode():
            nxt = cur + g.BC[b]
            if cur and nxt not in seen:
                merges.append(cur + " " + g.BC[b])
                tokens.append(nxt)
                seen.add(nxt)
            cur = nxt
    tokens.append(sep)
    types = [1] * (len(tokens) - 1) + [3]
    path = os.path.join(g.FIX, "gguf_tok_kimi-k2.gguf")
    with open(path, "wb") as f:
        f.write(g.gguf(g.hparams(PRE) + g.vocab_kvs(tokens, types, merges, [("tokenizer.ggml.add_bos_token", g.T_BOOL, False)])))
    texts = g.corpus(7, 40) + strings
    g.run_corpus(path, sep, texts, "gguf_tok_kimi-k2_cases.json", ver, None)

def main():
    ver = g.version()
    tmp = tempfile.mkdtemp()
    lower_cls = probe_after(tmp, "a")      # Ll | Lm | Lo | M (non-Han): `a c` is one piece
    lu_lt = probe_before(tmp, "A")         # `c A` is one piece only if c is in the upper class and not the lower
    upper_cls = probe_before(tmp, "Ba")    # `c B a` is one piece iff c is in the upper class (Lu Lt Lm Lo M)
    letter = g.probe(tmp, "qwen2", "a")
    han = set(c for c in letter if (0x4E00 <= c <= 0x9FFF or 0x3400 <= c <= 0x4DBF or 0x20000 <= c <= 0x2EBEF
                                    or 0xF900 <= c <= 0xFAFF or 0x2F800 <= c <= 0x2FA1F))
    upper_only = (letter - lower_cls) - han
    lower_only = (letter - upper_cls) - han
    assert upper_only == lu_lt - han - (lu_lt - letter), (len(upper_only), len(lu_lt))
    assert not (upper_only & lower_only)
    print("check vs Python unicodedata (Unicode %s): Lu/Lt %d, Ll %d" % (
        unicodedata.unidata_version,
        sum(unicodedata.category(chr(c)) in ("Lu", "Lt") for c in upper_only),
        sum(unicodedata.category(chr(c)) == "Ll" for c in lower_only)))

    def table(name, doc, s):
        lines, line = [], "    "
        for item in (f"(0x{a:x}, 0x{b:x})" for a, b in g.ranges(s)):
            if len(line) + len(item) + 2 > 118:
                lines.append(line.rstrip())
                line = "    "
            line += item + ", "
        lines.append(line.rstrip())
        return f"/// {doc}\npub(crate) static {name}: &[(u32, u32)] = &[\n" + "\n".join(lines) + "\n];\n"

    src = ("// @generated by scripts/gen_kimi_case_tables.py: letter case classes probed from the GGUF\n"
           f"// reference's `kimi-k2` pre-tokenizer ({ver}). Do not edit.\n\n"
           + table("UPPER_ONLY", "Non-ASCII, non-Han letters in `\\p{Lu}` or `\\p{Lt}` (not in the `kimi-k2` lower class).", upper_only) + "\n"
           + table("LOWER_ONLY", "Non-ASCII, non-Han letters in `\\p{Ll}` (not in the `kimi-k2` upper class).", lower_only))
    with open(OUT, "w") as f:
        f.write(src)
    write_fixture(ver)
    print(f"{len(upper_only)} upper-only, {len(lower_only)} lower-only code points; {len(g.ranges(upper_only))} + {len(g.ranges(lower_only))} ranges")

if __name__ == "__main__":
    main()
