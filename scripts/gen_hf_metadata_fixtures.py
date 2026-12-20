#!/usr/bin/env python3
"""Record the name / model-card metadata the reference converter writes (dev-only oracle).

For each case (a directory name, an optional `_name_or_path` in config.json, an optional
README.md, the parameter count and an optional --model-name), runs the GGUF reference's gguf-py
`Metadata.load` and the fallbacks of `ModelBase.prepare_metadata` (conversion/base.py), then
`set_gguf_meta_model` on a real `GGUFWriter`, and records the keys it receives in order. Also
records how PyYAML's `safe_load` types a corpus of scalars. The Rust side
(`hf_to_gguf::metadata` tests) must produce the same keys, or refuse the cases marked
`refuse` (outside its YAML subset).

Usage (needs PyYAML and numpy; gguf-py from a GGUF reference checkout at 1579b02):
  python3 -m venv /tmp/v && /tmp/v/bin/pip install pyyaml numpy
  PYTHONPATH=<reference checkout>/gguf-py /tmp/v/bin/python scripts/gen_hf_metadata_fixtures.py crates/rustmlx/tests/fixtures
"""
import json, os, sys, tempfile
from pathlib import Path

import yaml
import gguf

DIRS = [
    "Qwen3-0.6B", "Meta-Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.2", "llama-7b-32k", "bloom-7b1",
    "Qwen2.5-Coder-1.5B-Instruct-GGUF", "tiny-qwen3", "synthetic", "Phi-3-mini-4k-instruct", "Mixtral-8x7B-v0.1",
    "Qwen3-30B-A3B", "gpt2-xl", "my_model", "model-q4_k_m", "model-BF16", "v2-model", "iter10-foo", "x",
    "--a--b--", "My Model 7B", "Llama-2-7b-hf", "deepseek-coder-6.7b-base", "SmolLM2-135M-Instruct", "falcon-40b",
    "t5-small", "Qwen3-Embedding-0.6B", "Yi-1.5-9B-Chat-16K", "gemma-2-2b-it", "OLMo-7B-0424",
    "TinyLlama-1.1B-Chat-v1.0", "stablelm-zephyr-3b", "a3b-model", "Qwen-7B-Chat-Int4", "llama-3.1-70b",
    "model.v1", ".hidden-7B", "Model-1_5B", "CodeLlama-34b-Python-hf", "phi-1_5", "Ünïcode-7B-chät",
    "日本語-7B", "qwen3b-x", "Llama-3-8B-Instruct-v1.2.3", "Model-7B-7B", "model-small-1B", "model-large",
    "IQ4_XS-model", "model-iq4_xs", "foo-fp16-bar", "Foo-V2-chat-lora-vision", "MODEL-7B", "7B-model",
    "model-0.5k", "model-2T", "model-1M-ctx", "model-v1.0-1B", "Qwen3-4B-Instruct-2507", "a-b-c-d",
]
TOTALS = [596_049_920, 7_241_732_096, 1_234_567]
NAME_OR_PATH = [None, "Qwen/Qwen3-0.6B", "meta-llama/Llama-2-7b-hf", "/abs/path/to/model-7B", "./local-7B",
                "../x/y", "", "org/", "/x", "Org-Name/Some-Model-v2-1.5B-Chat", "just-a-name-13B", "My Model"]
README = {
    "none": None,
    "no_front_matter": "# Model\n\nSome text.\n",
    "qwen": "---\nlibrary_name: transformers\nlicense: apache-2.0\nlicense_link: https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE\npipeline_tag: text-generation\nbase_model:\n- Qwen/Qwen3-0.6B-Base\n---\n\n# Qwen3-0.6B\n",
    "llama": "---\nlanguage:\n- en\n- de\n- fr\n- no\nlibrary_name: transformers\nlicense: llama3.1\npipeline_tag: text-generation\ntags:\n- facebook\n- meta\n- pytorch\n- llama\n- llama-3\nextra_gated_prompt: >-\n  ### LLAMA 3.1 COMMUNITY LICENSE AGREEMENT\n\n  Llama 3.1 Version Release Date: July 23, 2024\nextra_gated_fields:\n  First Name: text\n  Last Name: text\n  Date of birth: date_picker\n  Country: country\n  Affiliation: text\n  geo: ip_location\n  By clicking Submit below I accept the terms of the license: checkbox\nextra_gated_description: >-\n  The information you provide will be collected.\nextra_gated_button_content: Submit\n---\n\n## Model Information\n",
    "names": "---\nmodel_name: Card Model\nmodel_creator: Some Lab\nmodel_type: llama\nversion: \"2.1\"\norganization: Lab Org\ndescription: 'A model, for ''tests'''\nfinetune: chat\nsize_label: 3x7B\nurl: https://example.com/paper\ndoi: 10.1000/xyz\nuuid: 1234-abcd\nrepo_url: https://example.com/repo\n---\n",
    "names_null": "---\nname:\nmodel_name: Fallback Name # comment\nauthor: ~\nmodel_author: \"Quoted \\\"Author\\\" \\u00e9\"\n---\n",
    "names_both": "---\nname: Card Name\nmodel_name: Other Name\nmodel_author: First\nmodel_creator: Second\nbasename: base-a\nmodel_type: qwen3\n---\n",
    "base_urls":"---\nbase_model:\n  - https://huggingface.co/meta-llama/Meta-Llama-3-8B-v2\n  - https://huggingface.co/a/b/tree/main\n  - ssh://host/repo\n  - Qwen/Qwen2.5-7B-Instruct\n  - plain-model-7B\n  - a model with spaces\n  - 42\ndatasets: [HuggingFaceH4/ultrachat_200k, 'https://huggingface.co/datasets/x', local-data-v3]\n---\n",
    "base_str": "---\nbase_model: Qwen/Qwen3-8B\ndataset: some/dataset-v1.5\nlicense: [mit, apache-2.0]\ntags: single-tag\nlanguages: [en]\nlanguage: zh\n---\n",
    "base_null": "---\nbase_model:\ndatasets: []\ntags: 5\nlicense: other\nlicense_name: custom-license\n---\n",
    "dupes": "---\nlicense: mit\nlicense: apache-2.0\n# a comment\ntags:\n  - a  # trailing\n  - 'b # not a comment'\n  - \"c\"\n---\n",
    "crlf": "---\r\nlicense: mit\r\nbasename: CRLF-Base\r\n---\r\n",
    "unterminated": "---\nlicense: bsd\nsize_label: 99B\n",
    "empty_fm": "---\n---\n# x\n",
    "tabs": "---\nlicense: mit\ntags:\n\t- tabbed\n---\n",
    "list_top": "---\n- a\n- b\n---\n",
    "widget_skip": "---\nwidget:\n  - text: \"hi\"\n    example_title: x\nmodel-index:\n- name: foo\n  results:\n  - task:\n      type: text-generation\nlicense: gpl-3.0\n---\n",
    "bools": "---\ntags: [yes, 'yes']\n---\n",
    "desc_block": "---\ndescription: |\n  multi\n  line\n---\n",
    "version_float": "---\nversion: 1.0\n---\n",
    "base_dict": "---\nbase_model:\n  - name: Foo\n    organization: Bar\n---\n",
    "date": "---\nversion: 2024-01-02\n---\n",
    "bom": "\ufeff---\nlicense: mit\n---\n",
    # values on the next (indented) line(s): plain scalars folded as PyYAML does
    "next_line": "---\nbase_model:\n  Qwen/Qwen3-0.6B\ntags:\n  single-tag\nlanguage:\n  en\nlicense:\n  apache-2.0\n---\n",
    "next_line_quoted": "---\nbase_model:\n  'Qwen/Qwen3-0.6B'\nname:\n  \"Quoted Name\"\n---\n",
    "folded": "---\nname: Folded\n  Model   Name\ndescription:\n  first line\n\n\n  third  \n    deeper - item [x] &y 'q' | ?z :w a:b\nlicense:\n  mit # trailing\n# comment\ntags:\n  a\n\n  b\nbase_model:\n    org/deep\n  -model-7B\n---\n",
    "folded_comment_end": "---\nmodel_name:\n  A\n  B # c\n# d\n\nauthor: # c\n  Someone\n---\n",
    "null_cont": "---\nname: null\n  more\nauthor: ~\n---\n",
    "tags_map": "---\ntags:\n  a: b\n  c:\n  - d\n  'e': f\nlicense: mit\n---\n",
    "flow_ok": "---\ntags: [-a, a:b, 'x?y']\n---\n",
    "flow_pair": "---\ntags: [?a]\n---\n",
    # PyYAML errors (the converter fails)
    "err_comment_mid": "---\nname:\n  A # c\n  B\n---\n",
    "err_comment_line": "---\nname:\n  A\n# c\n  B\n---\n",
    "err_colon_cont": "---\nbase_model:\n  a\n  b: c\n---\n",
    "err_colon_end": "---\ntags:\n  a\n  b:\n---\n",
    "err_map_then_plain": "---\ntags:\n  a: b\n  c\n---\n",
    "err_col0_after": "---\nname:\n  A\n- b\n---\n",
    "err_cont_quoted": "---\nname: \"a\"\n  b\n---\n",
    "err_next_quoted_cont": "---\nname:\n  \"a\"\n  b\n---\n",
    "err_comma": "---\nname: ,x\n---\n",
    "err_bracket": "---\nname: ]x\n---\n",
    "err_brace": "---\nlicense: }x\n---\n",
    "err_quoted_key": "---\n\"name\":x\n---\n",
    "err_quoted_key_seq": "---\ntags:\n  - \"a\":b\n---\n",
    "err_quoted_key_map": "---\ntags:\n  'a':b\n---\n",
    "err_flow_q": "---\ntags: [a?b]\n---\n",
    "err_flow_br": "---\ntags: [a[b]]\n---\n",
    "err_flow_cb": "---\ntags: [a{b}]\n---\n",
    "err_flow_close": "---\ntags: [a}]\n---\n",
    "err_flow_pipe": "---\ntags: [|a]\n---\n",
    "err_flow_dash": "---\ntags: [- a]\n---\n",
    "err_flow_colon": "---\ntags: [:a]\n---\n",
}
REFUSE = {"bools", "desc_block", "version_float", "base_dict", "date"}  # outside our subset / not strings

SCALARS = ["1", "-1", "+1", "0x1f", "0b10", "017", "08", "1_000", "1:30", "1:60", "190:20:30", "1.5", "1.", ".5", "-.5",
           "+.5", "1e3", "1.0e+3", "1.0e3", "1.e-3", ".inf", "-.Inf", "+.INF", ".nan", "-.nan", ".NaN", "yes", "Yes", "YES",
           "yEs", "no", "on", "Off", "true", "TRUE", "y", "n", "~", "null", "Null", "nUll", "", "0.6B", "apache-2.0",
           "llama3.1", "v1", "1:3.5", "12:30:00.5", "0", "00", "-0", "0o17", "0x", "0b", "_1", "1__2", "3.14.15",
           "'quoted'", "\"dq\"", "a b", "a #b", "a#b", "text-generation", "1_000.5", "._5", "._", "=", "<<", "12e3",
           ",x", "]x", "}x", "{x", "?x", ":x", "-x", "a:b", "a?b[c]{d}", "[a?b]", "[a[b]]", "[a{b}]", "[a}]", "[|a]", "[- a]",
           "[:a]", "[,]", "- x", "? x", ": x"]


def run_case(root, dirname, nop, readme, total, model_name):
    d = Path(root) / dirname
    d.mkdir(parents=True)
    cfg = {"architectures": ["Qwen3ForCausalLM"]}
    if nop is not None:
        cfg["_name_or_path"] = nop
    (d / "config.json").write_text(json.dumps(cfg))
    if readme is not None:
        (d / "README.md").write_bytes(readme.encode("utf-8"))
    try:
        md = gguf.Metadata.load(None, d, model_name, total)
        if md.name is None:
            md.name = d.name
        if md.size_label is None and total > 0:
            md.size_label = gguf.size_label(total, total, 0, 0)
        w = gguf.GGUFWriter(path=None, arch="qwen3")
        md.set_gguf_meta_model(w)
    except Exception as e:  # the converter would crash
        return {"error": f"{type(e).__name__}: {e}"}
    out = []
    for k, v in w.kv_data[0].items():
        if k == "general.architecture":  # set by the GGUFWriter constructor
            continue
        if v.type == gguf.GGUFValueType.STRING:
            if not isinstance(v.value, str):  # the writer fails to encode it
                return {"error": f"non-string {k}: {v.value!r}"}
            out.append([k, "str", v.value])
        elif v.type == gguf.GGUFValueType.UINT32:
            out.append([k, "u32", v.value])
        elif v.type == gguf.GGUFValueType.ARRAY:
            if not all(isinstance(x, str) for x in v.value):  # the writer refuses mixed arrays
                return {"error": f"non-string array {k}: {v.value!r}"}
            out.append([k, "strs", list(v.value)])
        else:
            out.append([k, str(v.type), repr(v.value)])
    return {"keys": out}


def main(out_dir):
    cases = []
    root = tempfile.mkdtemp()
    n = 0

    def add(dirname, nop, readme_key, total, model_name=None):
        nonlocal n
        n += 1
        res = run_case(os.path.join(root, str(n)), dirname, nop, README[readme_key], total, model_name)
        cases.append({"dir": dirname, "name_or_path": nop, "readme": README[readme_key], "readme_key": readme_key,
                      "total": total, "model_name": model_name, "refuse": readme_key in REFUSE, **res})

    for dname in DIRS:
        for t in TOTALS:
            add(dname, None, "none", t)
    for nop in NAME_OR_PATH:
        for dname in ["Qwen3-0.6B", "synthetic", "Model-13B-chat"]:
            add(dname, nop, "none", TOTALS[0])
    for rk in README:
        for dname, nop in [("Qwen3-0.6B", None), ("synthetic", "Org/Some-Model-v2-1.5B-Chat")]:
            add(dname, nop, rk, TOTALS[0])
    add("Qwen3-0.6B", "Qwen/Qwen3-0.6B", "qwen", TOTALS[0], "Override Name")
    add("synthetic", None, "none", TOTALS[0], "")
    add("Mixtral-8x7B-v0.1", None, "names", TOTALS[1], "x")

    scalars = []
    for s in SCALARS:
        try:
            v = yaml.safe_load(f"k: {s}\n")["k"]
            scalars.append([s, type(v).__name__, v if isinstance(v, str) else None])
        except yaml.YAMLError:
            scalars.append([s, "error", None])

    path = Path(out_dir) / "hf_metadata_cases.json"
    path.write_text(json.dumps({"cases": cases, "scalars": scalars}, ensure_ascii=False, indent=0) + "\n")
    errs = sum("error" in c for c in cases)
    print(f"wrote {path}: {len(cases)} cases ({errs} converter errors), {len(scalars)} scalars")


if __name__ == "__main__":
    main(sys.argv[1])
