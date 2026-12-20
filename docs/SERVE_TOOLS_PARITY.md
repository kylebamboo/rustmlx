# Tool-calling parity fixtures

`crates/rustmlx/tests/fixtures/tool_parity.json` records what llama.cpp (commit `3a4d304`, the
tree closest to llama-server 1.2.0) does with a set of generated token sequences, on each model's
real vocabulary: after which token its grammar first constrains the output, which token the
grammar rejects, and the message its chat parser returns. `crates/rustmlx/tests/tool_parity.rs`
replays the same tokens through rustmlx ([SERVE_TOOLS.md § Call opening](SERVE_TOOLS.md#call-opening)).
`make check` needs no C++: the steps below only matter to regenerate the fixtures, for example
after a llama.cpp update or to add a format.

Variables: `$LLAMA_CPP` is a llama.cpp checkout built with CMake (`build/bin` holds
`libllama`, `libllama-common`, `libggml*`), `$MODELS` the model directory and
`$TEMPLATES` a directory of the models' own chat templates (`qwen3.jinja`, `qwen35.jinja`,
`qwen4.jinja`, `glm47.jinja`, `gemma4.jinja`, `muse.jinja`, `inkling2.jinja`,
`dsr1.jinja`, `llama4.jinja`, each copied from the model's GGUF or `chat_template.jinja`).
Work in an empty directory; run Python with `-I`.

## 1. Vocabulary-only GGUFs

The oracle loads only the vocabulary. Copying a model's metadata (no tensors) into a small GGUF
keeps big models out of memory. The R1-Distill vocabulary is built from the Qwen3 one: both
have the same 151,643 ordinary tokens. The added tokens come from R1-Distill's
`tokenizer.json`, and it has no tool special tokens, so its DeepSeek markers are text. The
Llama 3.1 template runs on the Qwen3 vocabulary with Llama 3's special tokens appended (no Llama 3
GGUF was at hand). Its tool handling depends on the template and on `<|python_tag|>` being a
control token.

```python
"""Copy a GGUF's metadata (no tensors) into a small vocab-only GGUF, optionally patching added tokens.
usage: gguf_vocab.py SRC DST [PATCH.json]   PATCH: {"set": {id: [text, type]}, "append": [[text,type],...], "pre": "..."}"""
import struct, sys, json
def rd(f, fmt):
    n = struct.calcsize(fmt); return struct.unpack('<' + fmt, f.read(n))
SC = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def rstr(f):
    (n,) = rd(f, 'Q'); return f.read(n).decode('utf-8', 'surrogatepass')
def rval(f, t):
    if t == 8: return rstr(f)
    if t == 9:
        (et,) = rd(f, 'I'); (n,) = rd(f, 'Q')
        if et in SC:
            fmt = SC[et]; return (et, list(struct.unpack('<%d%s' % (n, fmt), f.read(n * struct.calcsize(fmt)))))
        return (et, [rval(f, et) for _ in range(n)])
    return rd(f, SC[t])[0]
def wstr(s):
    b = s.encode('utf-8', 'surrogatepass'); return struct.pack('<Q', len(b)) + b
def wval(t, v):
    if t == 8: return wstr(v)
    if t == 9:
        et, items = v
        out = struct.pack('<IQ', et, len(items))
        if et in SC: return out + struct.pack('<%d%s' % (len(items), SC[et]), *items)
        return out + b''.join(wval(et, x) for x in items)
    return struct.pack('<' + SC[t], v)
src, dst = sys.argv[1], sys.argv[2]
patch = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
with open(src, 'rb') as f:
    assert f.read(4) == b'GGUF'
    (ver,) = rd(f, 'I'); (nt,) = rd(f, 'Q'); (nkv,) = rd(f, 'Q')
    kvs = []
    for _ in range(nkv):
        k = rstr(f); (t,) = rd(f, 'I'); kvs.append([k, t, rval(f, t)])
d = {k: i for i, (k, _, _) in enumerate(kvs)}
toks = kvs[d['tokenizer.ggml.tokens']][2][1]; types = kvs[d['tokenizer.ggml.token_type']][2][1]
if 'truncate' in patch:
    del toks[patch['truncate']:]; del types[patch['truncate']:]
for i, (text, ty) in patch.get('set', {}).items():
    toks[int(i)] = text; types[int(i)] = ty
for text, ty in patch.get('append', []):
    toks.append(text); types.append(ty)
if 'scores' in [k.split('.')[-1] for k in d] and 'tokenizer.ggml.scores' in d:
    sc = kvs[d['tokenizer.ggml.scores']][2][1]
    while len(sc) < len(toks): sc.append(0.0)
if 'pre' in patch: kvs[d['tokenizer.ggml.pre']][2] = patch['pre']
for k, v in patch.get('kv', {}).items():
    kvs[d[k]][2] = v
kvs = [kv for kv in kvs if kv[0] not in patch.get('drop', [])]
out = b'GGUF' + struct.pack('<IQQ', 3, 0, len(kvs)) + b''.join(wstr(k) + struct.pack('<I', t) + wval(t, v) for k, t, v in kvs)
al = 32
out += b'\0' * ((-len(out)) % al)
open(dst, 'wb').write(out)
print(dst, len(toks), 'tokens', len(out), 'bytes')
```

```sh
python3 -I gguf_vocab.py $MODELS/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf v_qwen3.gguf
# likewise v_glm47, v_gemma4, v_muse, v_inkling2, v_qwen4, v_llama4 from those models' GGUFs;
# for a split GGUF (Qwen4, Llama 4) pass a patch {"drop": ["split.no", "split.count", "split.tensors.count"]}
# R1-Distill: {"truncate": 151643, "append": [[content, 3 if special else 4] for each added token],
#   "pre": "deepseek-r1-qwen", "kv": {"tokenizer.ggml.eos_token_id": 151643, "tokenizer.ggml.bos_token_id": 151646},
#   "drop": ["tokenizer.ggml.padding_token_id", "tokenizer.chat_template"]} applied to v_qwen3.gguf -> v_dsr1.gguf
# Llama-3 token set: {"append": [[t, 3] for t in <|begin_of_text|> <|end_of_text|> <|start_header_id|>
#   <|end_header_id|> <|eot_id|> <|eom_id|> <|python_tag|> <|finetune_right_pad_id|>], "drop": ["tokenizer.chat_template"]}
#   applied to v_qwen3.gguf -> v_llama3x.gguf
```

## 2. The oracle

The oracle runs llama.cpp's own `common_chat_session` with the request (template, tools,
`tool_choice`, `parallel_tool_calls`, `reasoning_format`). It builds the grammar and
triggers the server would use, then feeds each token sequence to `llama_grammar` exactly as
the sampler does. "Armed" after a token means that all of `Hello`, ` the` and `Z` are
rejected next. The oracle then runs the server's parser on the whole output. A piece `[text,
true]` is tokenized with special tokens recognized, `[text, false]` without, and `[text,
"spelled"]` one character at a time, so that a user-defined token such as Qwen's `<tool_call>`
can be written out in ordinary tokens.

```cpp
// Differential oracle: llama.cpp chat session with a real vocab; grammar arming per token + final parse.
#include "chat.h"
#include "common.h"
#include "sampling.h"
#include "llama.h"
#include "llama-grammar.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <regex>
static std::string slurp(const std::string & p) { std::ifstream f(p); std::stringstream s; s << f.rdbuf(); return s.str(); }
static std::string rx_escape(const std::string & s) { static const std::regex sp(R"([.^$|()*+?\[\]{}\\])"); return std::regex_replace(s, sp, "\\$&"); }
static int tok_kind(const llama_vocab * v, llama_token t) { return llama_vocab_is_control(v, t) ? 1 : (llama_vocab_get_attr(v, t) & LLAMA_TOKEN_ATTR_USER_DEFINED) ? 2 : 0; }
int main(int argc, char ** argv) {
    llama_backend_init();
    auto c = common_json::parse(slurp(argv[1]));
    auto mp = llama_model_default_params(); mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(c.at("gguf").get<std::string>().c_str(), mp);
    if (!model) { std::cerr << "load failed\n"; return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::string tmpl_override = c.contains("template") ? slurp(c.at("template").get<std::string>()) : "";
    auto tmpls = common_chat_templates_init(model, tmpl_override);
    common_chat_templates_inputs in;
    in.messages = common_chat_msgs_parse_oaicompat(c.at("messages"));
    if (c.contains("tools")) in.tools = common_chat_tools_parse_oaicompat(c.at("tools"));
    if (c.contains("tool_choice")) in.tool_choice = common_chat_tool_choice_parse_oaicompat(c.at("tool_choice"), in.tools);
    in.parallel_tool_calls = c.value("parallel", true);
    in.reasoning_format = c.value("reasoning_format", std::string("auto")) == "none" ? COMMON_REASONING_FORMAT_NONE : COMMON_REASONING_FORMAT_AUTO;
    in.enable_thinking = c.value("enable_thinking", true);
    common_chat_session session(tmpls.get(), vocab, in);
    common_params_sampling sp; session.apply_sampling(sp);
    common_json out = common_json::object();
    out["generation_prompt"] = session.generation_prompt();
    out["grammar_lazy"] = sp.grammar_lazy;
    out["has_grammar"] = !common_grammar_value(sp.grammar).empty();
    common_json trig = common_json::array();
    std::vector<std::string> pats; std::vector<llama_token> toks;
    for (auto & t : sp.grammar_triggers) {
        trig.push_back({{"type", (int) t.type}, {"value", t.value}, {"token", t.token}});
        if (t.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) pats.push_back(rx_escape(t.value));
        else if (t.type == COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN) pats.push_back(t.value);
        else if (t.type == COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL) pats.push_back("^" + t.value + "$");
        else toks.push_back(t.token);
    }
    out["triggers"] = trig;
    common_json vs = common_json::array();
    if (c.contains("probe_specials")) for (auto & p : c.at("probe_specials")) {
        auto t = common_tokenize(vocab, p.get<std::string>(), false, true);
        if (t.size() == 1 && tok_kind(vocab, t[0]) != 0) vs.push_back(common_json::array({p, tok_kind(vocab, t[0])}));
    }
    out["vocab_specials"] = vs;
    std::vector<const char *> patc; for (auto & p : pats) patc.push_back(p.c_str());
    std::string gstr = common_grammar_value(sp.grammar);
    if (c.value("dump_grammar", false)) out["grammar"] = gstr;
    auto prefill = common_tokenize(vocab, sp.generation_prompt, false, true);
    std::vector<llama_token> probes;
    for (const char * p : {"Hello", " the", "Z"}) { auto t = common_tokenize(vocab, p, false, false); if (!t.empty()) probes.push_back(t[0]); }
    common_json results = common_json::array();
    for (auto & seq : c.at("seqs")) {
        std::vector<llama_token> ids;
        for (auto & piece : seq) {
            std::string text = piece[0].get<std::string>();
            if (piece[1].is_string()) {  // "spelled": one UTF-8 character per tokenizer call
                for (size_t k = 0; k < text.size();) {
                    size_t n = 1; unsigned char b = text[k];
                    if (b >= 0xF0) n = 4; else if (b >= 0xE0) n = 3; else if (b >= 0xC0) n = 2;
                    auto t = common_tokenize(vocab, text.substr(k, n), false, false);
                    ids.insert(ids.end(), t.begin(), t.end()); k += n;
                }
            } else {
                auto t = common_tokenize(vocab, text, false, piece[1].get<bool>());
                ids.insert(ids.end(), t.begin(), t.end());
            }
        }
        common_json r = common_json::object();
        common_json tokj = common_json::array(), armed = common_json::array();
        int reject = -1;
        llama_grammar * g = nullptr;
        if (!gstr.empty()) {
            g = llama_grammar_init_impl(vocab, gstr.c_str(), "root", sp.grammar_lazy, patc.data(), patc.size(), toks.data(), toks.size());
            if (g && !sp.grammar_lazy) { try { for (auto t : prefill) llama_grammar_accept_impl(*g, t); } catch (...) { r["prefill_error"] = true; } }
        }
        auto is_armed = [&]() {
            if (!g) return false;
            std::vector<llama_token_data> cand; for (auto p : probes) cand.push_back({p, 1.0f, 0.0f});
            llama_token_data_array arr = {cand.data(), cand.size(), -1, false};
            llama_grammar_apply_impl(*g, &arr);
            for (auto & cd : cand) if (cd.logit > -INFINITY) return false;
            return true;
        };
        common_chat_input input;
        for (size_t i = 0; i < ids.size(); i++) {
            std::string piece = common_token_to_piece(vocab, ids[i], true);
            { static const char * hx = "0123456789abcdef"; std::string h; for (unsigned char ch : piece) { h += hx[ch >> 4]; h += hx[ch & 15]; }
              tokj.push_back(common_json::array({h, tok_kind(vocab, ids[i])})); }
            input.append(piece, ids[i]);
            if (g && reject < 0) {
                try { llama_grammar_accept_impl(*g, ids[i]); } catch (...) { reject = (int) i; }
            }
            armed.push_back(reject < 0 && is_armed());
        }
        r["tokens"] = tokj; r["armed"] = armed; r["reject_at"] = reject;
        common_chat_session s2(tmpls.get(), vocab, in);
        try { r["parsed"] = s2.finish(input).to_json_oaicompat(); } catch (const std::exception & e) { r["parsed"] = {{"error", e.what()}}; }
        if (g) llama_grammar_free_impl(g);
        results.push_back(r);
    }
    out["results"] = results;
    std::cout << out.dump(1) << std::endl;
    llama_model_free(model);
    return 0;
}
```

```sh
H=$LLAMA_CPP; L=$H/build/bin
clang++ -std=c++17 -O1 -I$H/common -I$H/include -I$H/ggml/include -I$H/vendor -I$H/src oracle2.cpp \
  -L$L -lllama-common -lllama -lggml -lggml-base -Wl,-rpath,$L -o oracle2
```

## 3. Cases and the fixture

`models.py` maps each fixture model to its vocabulary, template and rustmlx family. `gen.py`
builds each format's sequences and runs every combination through the oracle: reasoning split
(`auto`) and not (`none`); `auto`, `required` and a named choice; parallel calls on and off.
It writes `tool_parity.json` and puts the oracle's request files in an `x/` subdirectory, which must exist. `compact.py` keeps the formats under test and stores each
distinct token once. Llama 4 and R1-Distill's own template are left out; see
[SERVE_TOOLS.md § Known differences](SERVE_TOOLS.md#known-differences).

### Mistral

`tool_parity_mistral.json` has its own generator (same oracle, same `compact.py` layout, families
`MistralArgs` and `MistralJson`). Its vocabularies come from the models' public `tokenizer.json`
and `tokenizer_config.json` (no weights), converted with the llama.cpp script:
`python3 -I convert_hf_to_gguf.py --vocab-only --outfile v_X.gguf DIR` (needs `gguf-py` on
`PYTHONPATH` plus `transformers`; it ran on the Ministral-3-14B-Reasoning-2512 (`ministral3`, also used
for Devstral), Mistral-Nemo-Instruct-2407 (`nemo`) and Mistral-7B-Instruct-v0.3 (`v03`)
directories). The templates are each model's `chat_template.jinja` / `tokenizer_config.json`
(Devstral: the unsloth copy under `models/templates`). Mistral Small 3.2 (`[CALL_ID]`) runs on
the Ministral vocabulary, but the reference parses none of its calls, so it is left out.
Sequences, per model: an answer; a call after prose and as the first token; parallel calls
(`[TOOL_CALLS]` repeated for `[ARGS]`, one list or two lists for JSON); the marker spelled
out, as a special token inside prose (with and without a newline); undeclared tool; bad
arguments; text after a call; calls with and without `id` / `[CALL_ID]`; compact JSON;
whitespace before the arguments and between calls; a trailing comma; `arguments` as a string,
`parameters` as the key; a list-less object; (Ministral 3) `[THINK]` thoughts, closed, unclosed,
ended by a call, and mentioning the marker (reasoning, content and calls are compared, split and unsplit,
under `auto`, `required` and named choices; only the spelled-out marker differs). The v0.3 bodies start with a space, as its template
writes them. Mistral Small 4's public template (`chat_template.jinja`, March 2026) uses the same `[THINK]` / `[/THINK]`
tokens (rendered for assistant thinking chunks, no generation-prompt prefill; `reasoning_effort` is `none` or
`high`) and the same `[TOOL_CALLS]f[ARGS]{..}` calls, so it needs no case of its own. Ids are fixed (`abc123XYZ`, nine alphanumerics, as the templates demand).

### gpt-oss

`tool_parity_gptoss.json` (121 cases, family `Harmony`) comes from the same oracle on the real
gpt-oss-20b vocabulary (`python3 -I gguf_vocab.py gpt-oss-20b-MXFP4.gguf v_gptoss.gguf`, no patch;
the chat template is the model's own, the default). The oracle is the one above with two changes
for a llama.cpp tree where `common_chat_session` takes `(templates, vocab, inputs)`: it loops over
a `cases` object (one request and sequence list per entry) and it prints
`session.prompt().str()` for template comparisons. The reference chooses its parser from the template
(`ll:common/parsers/gpt-oss.cpp`). Sequences (messages start with `<|start|>assistant` unless first,
and the closing `<|return|>` / `<|call|>` are left off because the server never feeds a stop token to
the parser): an answer with and without an analysis message, several analysis messages, a call after
analysis or first, the in-role form (`<|start|>assistant to=functions.f<|channel|>commentary json<|message|>`),
a call on the `analysis` channel, a `commentary` preamble before a call and before an answer, a
second call, text after a call, an undeclared name, bad and non-JSON arguments, a call to a built-in
tool (`to=python`), a spelled-out header, `to=functions.` mentioned in a thought, a constrained
`final` message, truncated analysis / final messages, Unicode text and arguments. Each runs with
reasoning split and unsplit under `auto`, `required` and a named choice (calls only), and the call
sequences with `parallel_tool_calls: false`. gpt-oss's file types all its framing tokens as control
tokens; the reference makes `<|channel|>`, `<|message|>`, `<|start|>`, `<|constrain|>` user-defined
and, next to `<|return|>` and `<|call|>`, `<|end|>` too, so the test vocabulary types them all as
control tokens like the file and lets the tokenizer apply the same rules.

Muse and Inkling are written out in `seqs_msg`. Their templates are the layout to follow: Inkling
has no generation prompt, so every block starts with `<|message_model|>`
(`<|message_model|><|content_thinking|>..<|end_message|>`, `<|message_model|><|content_text|>..<|end_message|>`,
`<|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>`); a
sequence without the header parses to nothing, which is why an earlier layout without headers
never parsed. Muse's generation prompt is `<|start|>assistant`, and each message ends with
`<|eom|>` (more follow) or `<|eot|>`; a call after an answer needs the `<|eom|>` between them.
`seqs_cross` puts one format's call body inside another format's `<tool_call>` region.

```python
# models.py
import os
TP='./'
TM=os.environ['TEMPLATES']+'/'
LT=os.environ['LLAMA_CPP']+'/models/templates/'
PROBE=["<think>","</think>","<tool_call>","</tool_call>","<|tool_call>","<tool_call|>","<|\"|>","<|channel>","<channel|>",
 "<｜tool▁calls▁begin｜>","<｜tool▁calls▁end｜>","<｜tool▁call▁begin｜>","<｜tool▁call▁end｜>","<｜tool▁sep｜>","<｜Assistant｜>","<｜end▁of▁sentence｜>",
 "<|python_tag|>","<|eom_id|>","<|eot_id|>","<|start_header_id|>","<|end_header_id|>","<arg_key>","</arg_key>","<arg_value>","</arg_value>",
 "<|start|>","<|message|>","<|eom|>","<|eot|>","<|end|>","<|content_invoke_tool_json|>","<|message_model|>","<|message_thought|>","<|content_text|>",
 "<|content_thinking|>","<|end_message|>","<|content_model_end_sampling|>","<atem:function_calls>","<|message_thought|>","<|end_sample|>","<|im_end|>","<|im_start|>","<|endoftext|>","<turn|>","<|python_start|>","<|python_end|>","<|eot_id|>","<|header_start|>","<|header_end|>"]
M={
 'qwen3':(TP+'v_qwen3.gguf',TM+'qwen3.jinja','QwenJson'),
 'qwen35':(TP+'v_qwen4.gguf',TM+'qwen35.jinja','Qwen4Xml'),
 'qwen4':(TP+'v_qwen4.gguf',TM+'qwen4.jinja','Qwen4Xml'),
 'glm47':(TP+'v_glm47.gguf',TM+'glm47.jinja','Glm'),
 'gemma4':(TP+'v_gemma4.gguf',TM+'gemma4.jinja','Gemma4'),
 'muse':(TP+'v_muse.gguf',TM+'muse.jinja','MuseAtem'),
 'inkling2':(TP+'v_inkling2.gguf',TM+'inkling2.jinja','Inkling'),
 'dsr1':(TP+'v_dsr1.gguf',TM+'dsr1.jinja','DeepSeek'),
 'dsr1_bundled':(TP+'v_dsr1.gguf',LT+'deepseek-ai-DeepSeek-R1-Distill-Qwen-32B.jinja','DeepSeek'),
 'llama31':(TP+'v_llama3x.gguf',LT+'meta-llama-Llama-3.1-8B-Instruct.jinja','LlamaPythonTag'),
 'hermes2pro':(TP+'v_llama3x.gguf',LT+'NousResearch-Hermes-2-Pro-Llama-3-8B-tool_use.jinja','QwenJson'),
 'llama4':(TP+'v_llama4.gguf',TM+'llama4.jinja','LlamaPythonTag'),
}
TOOLS=[{"type":"function","function":{"name":"get_time","description":"Time","parameters":{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]}}},
       {"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
```

```python
# gen.py
import json, subprocess, sys
from models import *
O='./oracle2'
S,P,X=True,False,'spelled'
ARGS={'get_time':('tz','UTC'),'get_weather':('city','Paris'),'nope':('q','x')}
def qcall(n,m=S):  # Hermes / Qwen JSON
    k,v=ARGS[n]; return [("<tool_call>",m),('\n{"name": "%s", "arguments": {"%s": "%s"}}\n'%(n,k,v),P),("</tool_call>",S)]
def xcall(n,m=S):
    k,v=ARGS[n]; return [("<tool_call>",m),("\n<function=%s>\n<parameter=%s>\n%s\n</parameter>\n</function>\n"%(n,k,v),P),("</tool_call>",S)]
def gcall(n,m=S):
    k,v=ARGS[n]; return [("<tool_call>",m),(n,P),("<arg_key>",S),(k,P),("</arg_key>",S),("<arg_value>",S),(v,P),("</arg_value>",S),("</tool_call>",S)]
def gemcall(n,m=S):
    k,v=ARGS[n]; return [("<|tool_call>",m),("call:%s{%s:"%(n,k),P),('<|"|>',S),(v,P),('<|"|>',S),("}",P),("<tool_call|>",S)]
DSB,DSE,DCB,DCE,SEP="<｜tool▁calls▁begin｜>","<｜tool▁calls▁end｜>","<｜tool▁call▁begin｜>","<｜tool▁call▁end｜>","<｜tool▁sep｜>"
def dsone(n):
    k,v=ARGS[n]; return DCB+"function"+SEP+n+'\n```json\n{"%s": "%s"}\n```'%(k,v)+DCE
def dscall(n,m=P,more=()):
    return [(DSB,m),("".join([dsone(n)]+["\n"+dsone(x) for x in more])+DSE,P)]
def mcall(n,m=S):
    k,v=ARGS[n]; return [("<|start|>",m),("assistant to=%s"%n,P),("<|message|>",S),('<atem:function_calls>\n<atem:invoke name="%s">\n<atem:parameter name="%s">%s</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'%(n,k,v),P),("<|eom|>",S)]
def icall(n,m=S):
    k,v=ARGS[n]; return [("<|message_model|>",S),(n,P),("<|content_invoke_tool_json|>",m),('{"name":"%s","args":{"%s":"%s"}}'%(n,k,v),P),("<|end_message|>",S)]
def ljson(n,tag=False):
    k,v=ARGS[n]; b='{"name": "%s", "parameters": {"%s": "%s"}}'%(n,k,v); return ([("<|python_tag|>",S)] if tag else [])+[(b,P)]
qt=([("<think>",S),("\n",P)],[("\n",P),("</think>",S),("\n\n",P)])
D={ # model: (think_open, think_close, answer(text), call, marker, joiner)
 'qwen3':(qt[0],qt[1],lambda t:[(t,P)],qcall,"<tool_call>",[("\n",P)]),
 'hermes2pro':([],[],lambda t:[(t,P)],qcall,"<tool_call>",[("\n",P)]),
 'qwen35':([],qt[1],lambda t:[(t,P)],xcall,"<tool_call>",[("\n",P)]),
 'qwen4':([],qt[1],lambda t:[(t,P)],xcall,"<tool_call>",[]),
 'glm47':([],[("</think>",S)],lambda t:[(t,P)],gcall,"<tool_call>",[]),
 'gemma4':([("<|channel>",S),("thought\n",P)],[("<channel|>",S)],lambda t:[(t,P)],gemcall,"<|tool_call>",[]),
 'muse':([(" to=self",P),("<|message|>",S)],[("<|eom|>",S)],lambda t:[("<|start|>",S),("assistant to=user",P),("<|message|>",S),(t,P),("<|eom|>",S)],mcall,"<|start|>",[]),
 'inkling2':([("<|message_model|>",S),("<|content_thinking|>",S)],[("<|end_message|>",S)],lambda t:[("<|message_model|>",S),("<|content_text|>",S),(t,P),("<|end_message|>",S)],icall,"<|content_invoke_tool_json|>",[]),
 'dsr1':([],qt[1],lambda t:[(t,P)],dscall,DSB,None),
 'dsr1_bundled':([],qt[1],lambda t:[(t,P)],dscall,DSB,None),
 'llama31':([],[],lambda t:[(t,P)],lambda n,m=S:ljson(n),"<|python_tag|>",None),
}
def seqs_msg(k):
    out={}
    if k=='inkling2':
        H=("<|message_model|>",S); E=("<|end_message|>",S); CT=("<|content_text|>",S)
        th=lambda s:[H,("<|content_thinking|>",S),(s,P),E]
        txt=lambda t:[H,CT,(t,P),E]
        out['answer']=th("hmm")+txt("Hello there.")
        out['answer_nothink']=txt("Hello there.")
        out['call']=th("ok")+txt("Sure.")+icall('get_time')
        out['call_first']=th("ok")+icall('get_time')
        out['call_nothink']=icall('get_time')
        out['parallel']=th("ok")+icall('get_time')+icall('get_weather')
        out['call_spelled']=th("ok")+txt("Sure. ")+icall('get_time',X)
        out['parallel_spelled']=th("ok")+icall('get_time',X)+icall('get_weather',X)
        out['call_then_text']=th("ok")+icall('get_time')+txt("Done.")
        out['thought_mention']=[H,("<|content_thinking|>",S),("I could write ",P),("<|content_invoke_tool_json|>",S),(" here.",P),E]+txt("No call.")
        out['thought_marker_call']=[H,("<|content_thinking|>",S),("let me ",P)]+icall('get_time')
        out['prose_mention']=th("ok")+[H,CT,("Use ",P),("<|content_invoke_tool_json|>",X),(" tags.",P),E]
        out['prose_marker_token']=th("ok")+[H,CT,("Use ",P),("<|content_invoke_tool_json|>",S),(" tags.",P),E]
        out['undeclared']=th("ok")+icall('nope')
        out['bad_args']=th("ok")+[H,("get_time",P),("<|content_invoke_tool_json|>",S),('{"name":"get_time","args":{"tz":5}}',P),E]
        out['name_mismatch']=th("ok")+[H,("get_time",P),("<|content_invoke_tool_json|>",S),('{"name":"get_weather","args":{"city":"Paris"}}',P),E]
        out['headerless']=[("<|content_thinking|>",S),("ok",P),E,("<|content_text|>",S),("Hi",P),E]
    else:
        ST=("<|start|>",S); EOM=("<|eom|>",S); MS=("<|message|>",S)
        th=lambda s:[(" to=self",P),MS,(s,P),EOM]
        ans=lambda t:[ST,("assistant to=user",P),MS,(t,P),EOM]
        out['answer']=th("hmm")+ans("Hello there.")
        out['answer_nothink']=[(" to=user",P),MS,("Hello there.",P)]
        out['call']=th("ok")+ans("Sure.")+mcall('get_time')
        out['call_first']=th("ok")+mcall('get_time')
        out['call_nothink']=[(" to=get_time",P),MS,('<atem:function_calls>\n<atem:invoke name="get_time">\n<atem:parameter name="tz">UTC</atem:parameter>\n</atem:invoke>\n</atem:function_calls>',P),EOM]
        out['parallel']=th("ok")+mcall('get_time')+mcall('get_weather')
        out['call_spelled']=th("ok")+ans("Sure. ")+mcall('get_time',X)
        out['parallel_spelled']=th("ok")+mcall('get_time',X)+mcall('get_weather',X)
        out['thought_mention']=[(" to=self",P),MS,("I could write ",P),("<atem:function_calls>",S),(" here.",P),EOM]+ans("No call.")
        out['thought_marker_call']=[(" to=self",P),MS,("let me ",P)]+mcall('get_time')
        out['prose_mention']=th("ok")+[ST,("assistant to=user",P),MS,("Use ",P),("<atem:function_calls>",X),(" tags.",P),EOM]
        out['prose_marker_token']=th("ok")+[ST,("assistant to=user",P),MS,("Use ",P),("<atem:function_calls>",S),(" tags.",P),EOM]
        out['undeclared']=th("ok")+mcall('nope')
        out['bad_args']=th("ok")+[ST,("assistant to=get_time",P),MS,('<atem:function_calls>\n<atem:invoke name="get_time">\n<atem:parameter name="nope">UTC</atem:parameter>\n</atem:invoke>\n</atem:function_calls>',P),EOM]
    return out
def seqs_cross(k):
    # a call region whose body is another family's format
    out={}
    if k in ('qwen35','qwen4','glm47'): out['body_json']=[("ok",P),("</think>",S),("\n\n",P)]+qcall('get_time')
    if k in ('qwen3','hermes2pro','glm47'): out['body_xml']=([("<think>",S),("\n",P),("ok",P),("\n",P),("</think>",S),("\n\n",P)] if k=='qwen3' else [])+xcall('get_time')
    if k in ('qwen3','qwen35','qwen4'): out['body_glm']=([("<think>",S),("\n",P),("ok",P),("\n",P),("</think>",S),("\n\n",P)] if k=='qwen3' else [("ok",P),("</think>",S),("\n\n",P)] if k!='hermes2pro' else [])+gcall('get_time')
    return out
def seqs(k):
    if k in ('muse','inkling2'): return seqs_msg(k)
    d=seqs0(k); d.update(seqs_cross(k)); return d
def seqs0(k):
    to,tc,ans,call,mk,join=D[k]
    th=lambda s: to+[(s,P)]+tc if (to or tc) else []
    out={}
    out['answer']=th("hmm")+ans("Hello there.")
    out['call']=th("ok")+ans("Sure.")+call('get_time')
    out['call_first']=th("ok")+call('get_time')
    if join is not None: out['parallel']=th("ok")+call('get_time')+join+call('get_weather')
    elif k.startswith('dsr1'): out['parallel']=th("ok")+dscall('get_time',P,['get_weather'])
    out['call_spelled']=th("ok")+ans("Sure. ")+call('get_time',X)
    if join is not None: out['parallel_spelled']=th("ok")+call('get_time',X)+join+call('get_weather',X)
    if to or tc:
        out['thought_mention_nl']=to+[("I could write ",P),(mk,X),("\n here.",P)]+tc+ans("No call.")
        out['thought_marker_call']=to+[("let me ",P)]+call('get_time')
        out['thought_marker_then_prose_marker']=to+[("a ",P),(mk,S),(" b",P)]+tc+ans("Use ")+[(mk,X),("\nok",P)]
        out['literal_think_after_thought']=th("ok")+[("<think>",X),(" then ",P)]+call('get_time')
        out['literal_think_token_after_thought']=th("ok")+[("<think>",S),(" then ",P)]+call('get_time')
    out['prose_mention']=th("ok")+ans("Use ")+[(mk,X),(" tags.",P)]
    out['prose_mention_nl']=th("ok")+ans("Use ")+[(mk,X),("\ntags.",P)]
    out['undeclared']=th("ok")+call('nope')
    if k=='llama31':
        out['python_tag']=ljson('get_time',True)
        out['python_tag_undeclared']=ljson('nope',True)
        out['prose_then_json']=[("Here: ",P)]+ljson('get_time')
    if k=='hermes2pro': out['python_tag']=[("<|python_tag|>",S)]+ljson('get_time')[0:]
    if k.startswith('dsr1'):
        out['qwen_style']=th("ok")+qcall('get_time')
    return out
def run(k, choice, rf, names, parallel=True):
    g,t,fam=M[k]; ss=seqs(k)
    c={"gguf":g,"template":t,"messages":[{"role":"user","content":"Time?"}],"tools":TOOLS,"tool_choice":choice,"reasoning_format":rf,
       "parallel":parallel,"probe_specials":PROBE,"seqs":[[[a,b] for a,b in ss[n]] for n in names]}
    p=TP+'x/c_%s.json'%k; json.dump(c,open(p,'w'),ensure_ascii=False)
    r=subprocess.run([O,p],capture_output=True)
    raw=r.stdout.decode('utf-8','replace')
    if '\ufffd' in raw: print('WARN invalid utf8',k,choice,rf)
    d=json.loads(raw)
    res=[]
    for n,x in zip(names,d['results']):
        res.append({"name":n,"tool_choice":choice,"parallel":parallel,"split":rf!='none',"tokens":x['tokens'],
                    "armed":"".join('1' if a else '0' for a in x['armed']),"reject_at":x['reject_at'],"parsed":x['parsed']})
    return d,res
models=sys.argv[1:] or list(D)
fx={"source":"llama.cpp commit 3a4d304 common/chat.cpp via chat session + llama_grammar on the model vocab","models":{}}
for k in models:
    names=list(seqs(k))
    callish=[n for n in names if n in ('call','call_first','call_nothink','parallel','call_spelled','parallel_spelled','undeclared','bad_args','name_mismatch','python_tag','qwen_style','thought_marker_call','body_json','body_xml','body_glm')]
    cases=[]
    for rf in ['auto','none']:
        d,r=run(k,'auto',rf,names); cases+=r
        cases+=run(k,'required',rf,callish)[1]
        cases+=run(k,{"type":"function","function":{"name":"get_time"}},rf,[n for n in callish if 'parallel' not in n])[1]
    cases+=run(k,'auto','auto',[n for n in names if 'parallel' in n],False)[1]
    fx["models"][k]={"family":M[k][2],"generation_prompt":d['generation_prompt'],"vocab_specials":d['vocab_specials'],
                     "grammar_lazy":d['grammar_lazy'],"has_grammar":d['has_grammar'],"triggers":d['triggers'],"cases":cases}
json.dump(fx,open(TP+'tool_parity.json','w'),ensure_ascii=False,indent=None,separators=(',',':'))
```json\n{"%s": "%s"}\n```'%(k,v)+DCE
def dscall(n,m=P,more=()):
    return [(DSB,m),("".join([dsone(n)]+["\n"+dsone(x) for x in more])+DSE,P)]
def mcall(n,m=S):
    k,v=ARGS[n]; return [("<|start|>",m),("assistant to=%s"%n,P),("<|message|>",S),('<atem:function_calls>\n<atem:invoke name="%s">\n<atem:parameter name="%s">%s</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'%(n,k,v),P),("<|eom|>",S)]
def icall(n,m=S):
    k,v=ARGS[n]; return [("<|message_model|>",S),(n,P),("<|content_invoke_tool_json|>",m),('{"name":"%s","args":{"%s":"%s"}}'%(n,k,v),P),("<|end_message|>",S)]
def ljson(n,tag=False):
    k,v=ARGS[n]; b='{"name": "%s", "parameters": {"%s": "%s"}}'%(n,k,v); return ([("<|python_tag|>",S)] if tag else [])+[(b,P)]
qt=([("<think>",S),("\n",P)],[("\n",P),("</think>",S),("\n\n",P)])
D={ # model: (think_open, think_close, answer(text), call, marker, joiner)
 'qwen3':(qt[0],qt[1],lambda t:[(t,P)],qcall,"<tool_call>",[("\n",P)]),
 'hermes2pro':([],[],lambda t:[(t,P)],qcall,"<tool_call>",[("\n",P)]),
 'qwen35':([],qt[1],lambda t:[(t,P)],xcall,"<tool_call>",[("\n",P)]),
 'qwen4':([],qt[1],lambda t:[(t,P)],xcall,"<tool_call>",[]),
 'glm47':([],[("</think>",S)],lambda t:[(t,P)],gcall,"<tool_call>",[]),
 'gemma4':([("<|channel>",S),("thought\n",P)],[("<channel|>",S)],lambda t:[(t,P)],gemcall,"<|tool_call>",[]),
 'muse':([(" to=self",P),("<|message|>",S)],[("<|eom|>",S)],lambda t:[("<|start|>",S),("assistant to=user",P),("<|message|>",S),(t,P)],mcall,"<|start|>",[]),
 'inkling2':([("<|content_thinking|>",S)],[("<|end_message|>",S)],lambda t:[("<|message_model|>",S),("<|content_text|>",S),(t,P)],icall,"<|content_invoke_tool_json|>",[]),
 'dsr1':([],qt[1],lambda t:[(t,P)],dscall,DSB,None),
 'dsr1_bundled':([],qt[1],lambda t:[(t,P)],dscall,DSB,None),
 'llama31':([],[],lambda t:[(t,P)],lambda n,m=S:ljson(n),"<|python_tag|>",None),
}
def seqs(k):
    to,tc,ans,call,mk,join=D[k]
    th=lambda s: to+[(s,P)]+tc if (to or tc) else []
    out={}
    out['answer']=th("hmm")+ans("Hello there.")
    out['call']=th("ok")+ans("Sure.")+call('get_time')
    out['call_first']=th("ok")+call('get_time')
    if join is not None: out['parallel']=th("ok")+call('get_time')+join+call('get_weather')
    elif k.startswith('dsr1'): out['parallel']=th("ok")+dscall('get_time',P,['get_weather'])
    out['call_spelled']=th("ok")+ans("Sure. ")+call('get_time',X)
    if join is not None: out['parallel_spelled']=th("ok")+call('get_time',X)+join+call('get_weather',X)
    if to or tc:
        out['thought_mention_nl']=to+[("I could write ",P),(mk,X),("\n here.",P)]+tc+ans("No call.")
        out['thought_marker_call']=to+[("let me ",P)]+call('get_time')
        out['thought_marker_then_prose_marker']=to+[("a ",P),(mk,S),(" b",P)]+tc+ans("Use ")+[(mk,X),("\nok",P)]
        out['literal_think_after_thought']=th("ok")+[("<think>",X),(" then ",P)]+call('get_time')
        out['literal_think_token_after_thought']=th("ok")+[("<think>",S),(" then ",P)]+call('get_time')
    out['prose_mention']=th("ok")+ans("Use ")+[(mk,X),(" tags.",P)]
    out['prose_mention_nl']=th("ok")+ans("Use ")+[(mk,X),("\ntags.",P)]
    out['undeclared']=th("ok")+call('nope')
    if k=='llama31':
        out['python_tag']=ljson('get_time',True)
        out['python_tag_undeclared']=ljson('nope',True)
        out['prose_then_json']=[("Here: ",P)]+ljson('get_time')
    if k=='hermes2pro': out['python_tag']=[("<|python_tag|>",S)]+ljson('get_time')[0:]
    if k.startswith('dsr1'):
        out['qwen_style']=th("ok")+qcall('get_time')
    return out
def run(k, choice, rf, names, parallel=True):
    g,t,fam=M[k]; ss=seqs(k)
    c={"gguf":g,"template":t,"messages":[{"role":"user","content":"Time?"}],"tools":TOOLS,"tool_choice":choice,"reasoning_format":rf,
       "parallel":parallel,"probe_specials":PROBE,"seqs":[[[a,b] for a,b in ss[n]] for n in names]}
    p=TP+'x/c_%s.json'%k; json.dump(c,open(p,'w'),ensure_ascii=False)
    r=subprocess.run([O,p],capture_output=True)
    raw=r.stdout.decode('utf-8','replace')
    if '\ufffd' in raw: print('WARN invalid utf8',k,choice,rf)
    d=json.loads(raw)
    res=[]
    for n,x in zip(names,d['results']):
        res.append({"name":n,"tool_choice":choice,"parallel":parallel,"split":rf!='none',"tokens":x['tokens'],
                    "armed":"".join('1' if a else '0' for a in x['armed']),"reject_at":x['reject_at'],"parsed":x['parsed']})
    return d,res
models=sys.argv[1:] or list(D)
fx={"source":"llama.cpp commit 3a4d304 common/chat.cpp via chat session + llama_grammar on the model vocab","models":{}}
for k in models:
    names=list(seqs(k))
    callish=[n for n in names if n in ('call','call_first','parallel','call_spelled','parallel_spelled','undeclared','python_tag','qwen_style','thought_marker_call')]
    cases=[]
    for rf in ['auto','none']:
        d,r=run(k,'auto',rf,names); cases+=r
        cases+=run(k,'required',rf,callish)[1]
        cases+=run(k,{"type":"function","function":{"name":"get_time"}},rf,[n for n in callish if 'parallel' not in n])[1]
    cases+=run(k,'auto','auto',[n for n in names if 'parallel' in n],False)[1]
    fx["models"][k]={"family":M[k][2],"generation_prompt":d['generation_prompt'],"vocab_specials":d['vocab_specials'],
                     "grammar_lazy":d['grammar_lazy'],"has_grammar":d['has_grammar'],"triggers":d['triggers'],"cases":cases}
json.dump(fx,open(TP+'tool_parity.json','w'),ensure_ascii=False,indent=None,separators=(',',':'))
```

```python
# compact.py: python3 -I compact.py crates/rustmlx/tests/fixtures/tool_parity.json
import json,sys
fx=json.load(open('tool_parity.json'))
keep=['qwen3','hermes2pro','qwen35','qwen4','glm47','gemma4','dsr1_bundled','llama31','muse','inkling2']
out={"source":"reference server tree commit 3a4d304: its chat session (template, trigger, parser) and grammar sampler run on each model vocabulary, see docs/SERVE_TOOLS.md (Parity fixtures)","models":{}}
for k in keep:
    m=fx['models'][k]; table=[]; idx={}
    cases=[]
    for c in m['cases']:
        ids=[]
        for h,kind in c['tokens']:
            key=(h,kind)
            if key not in idx: idx[key]=len(table); table.append([h,kind])
            ids.append(idx[key])
        p=c['parsed']
        parsed={"content":p.get('content') or "","reasoning":p.get('reasoning_content') or "",
                "calls":[[x['function']['name'],x['function']['arguments']] for x in p.get('tool_calls',[])]}
        if 'error' in p: parsed={"error":True}
        ch=c['tool_choice'] if isinstance(c['tool_choice'],str) else 'named'
        cases.append({"name":c['name'],"choice":ch,"parallel":c['parallel'],"split":c['split'],"ids":ids,"armed":c['armed'],"reject_at":c['reject_at'],"parsed":parsed})
    out["models"][k]={"family":m['family'],"generation_prompt":m['generation_prompt'],"vocab_specials":m['vocab_specials'],
       "triggers":[[t['type'],t['value']] for t in m['triggers']],"grammar_lazy":m['grammar_lazy'],"pieces":table,"cases":cases}
s=json.dumps(out,ensure_ascii=False,separators=(',',':'))
s=s.replace('{"name":','\n{"name":')
open(sys.argv[1],'w').write(s+'\n')
print(len(s))
```
