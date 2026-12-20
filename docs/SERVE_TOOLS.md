# Tool calling: `rustmlx serve` next to llama-server

How `rustmlx serve` handles OpenAI-style tool calling, compared with llama-server (Homebrew
llama.cpp 1.2.0, build 13368), so agents built for one work with the other. The short reference is
[SERVE_REFERENCE.md § Tool calling](SERVE_REFERENCE.md#tool-calling); this page has the full
matrix, the evidence behind it and the known differences.

Paths: `rx:` is `crates/rustmlx/src/serve/`; `ll:` is the llama.cpp source tree (commit 3a4d304,
the closest tree to 1.2.0), `ll:common/` and `ll:tools/server/`.

## Using rustmlx with Goose or Open WebUI

Start the server with the model the agent should use and give it the alias the client will send:

```sh
rustmlx serve --port 8097 --slots 2 --ctx-size 65536 --alias qwen4-35b \
  ~/models/qwen4/UD-Q6_K_XL/Qwen4-35B-A3B-abliterated-UD-Q6_K_XL-00001-of-00002.gguf
```

- **Goose** (also inside Buzz Desktop): choose the *OpenAI-compatible* provider, host
  `http://127.0.0.1:8097`, base path `v1/chat/completions`, model `qwen4-35b`, any API key (or the
  one given with `--api-key`).
- **Open WebUI**: *Admin settings → Connections → OpenAI API*, URL `http://127.0.0.1:8097/v1`,
  any key. Models come from `GET /v1/models`. Use *native* function calling in the model's
  advanced parameters so Open WebUI sends `tools` instead of prompting for JSON.
- Open WebUI can also use its Ollama connection (`http://127.0.0.1:8097`, `/api/chat` +
  `/api/tags`), which carries tools as well.
- **Vision needs `--mmproj`**: image content parts are accepted when the server was started with a
  projector for the model (see [VISION.md](VISION.md)); without one they get `400` ("multimodal
  content part type ... is not supported").
- Thinking models stream `reasoning_content` the way llama-server does (a thought, for every `<think>` / `[THINK]` model, ends without the whitespace before its close tag or the call that ended it, streamed or not; an answer that begins with a Qwen-XML call has no blank `content`). Send
  `chat_template_kwargs: {"enable_thinking": false}` or `reasoning_effort: "none"` to turn it off. gpt-oss cannot think less than `low`: `none` / `off` / `minimal` map to `low`, `xhigh` / `max` to `high` (default `medium`). Mistral Small 4's template takes only `none` (default) or `high`, so the
  server maps `none` / `off` / `minimal` / `low` to `none` and `medium` / `high` / `xhigh` / `max` to `high`.

## Formats

The format is detected once per model (`rx:tools.rs:53` `ToolFamily::detect`), from the chat
template and the special tokens. llama-server picks a hand-written parser from template
fingerprints (`ll:common/chat.cpp:1448-1626`). Any other template goes to a "differential
autoparser", which renders the template with and without a tool call and infers a JSON, tagged-JSON
or tagged-argument layout (`ll:common/chat.cpp:1767-1797`, `ll:common/chat-diff-analyzer.cpp`).

"Checked" means the call layout was rendered by the model's own template and parsed by both
servers. The rustmlx side is `tests/tool_reference.rs`, `tests/tool_messages.rs` and
`tests/tool_formats.rs`; `tests/serve_tool_messages.rs` and `tests/serve_tool_families.rs` run
whole turns (text answer, one call, parallel calls, a forced call then text) through the serve
engine on a scripted model. Formats marked *ref* were also run through the reference parser
(fixtures in `tests/fixtures/tool_reference.json`). Formats marked *parity* are replayed token by
token against llama.cpp's own trigger, grammar and parser ([Call opening](#call-opening)). Models on this machine are in **bold**.

| Format (models) | Call layout | llama-server | rustmlx |
|---|---|---|---|
| Qwen XML (**Qwen4-35B-A3B**, **Qwen3.5-0.8B/9B**, Qwen3-Coder, **Nemotron-3-Nano-30B-A3B**) | `<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>` | specialized, `ll:common/parsers/qwen3-coder.cpp:3`; `<tool_call>` also ends `<think>` | **supported** *ref*. Template fingerprint `rx:tools.rs:111`; parser `rx:tools/regions.rs:186`; whitespace-exact strings `rx:tools/regions.rs:128`; early think close `rx:stream/text.rs:108` |
| Hermes / Qwen JSON (**Qwen3-8B**, Qwen2.5, QwQ, Hermes 2/3, Granite 4) | `<tool_call>\n{"name":..,"arguments":{..}}\n</tool_call>` | autoparser (JSON_NATIVE); `<|python_tag|>` is plain text (Hermes 2 Pro, checked) | **supported** *ref* *parity*, `rx:tools/regions.rs:53`; same |
| GLM 4.5 / 4.6 / 4.7 (**GLM-4.7-Flash**) | `<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` | autoparser (TAG_WITH_TAGGED); rejects newline-separated args | **supported** *ref* (also accepts newlines), `rx:tools/regions.rs:198` |
| Gemma 4 (**Gemma 4 26B-A4B**) | `<|tool_call>call:f{k:<|"|>v<|"|>}<tool_call|>` | specialized, `ll:common/parsers/gemma4.cpp:285`; keys must be in sorted order; one call per turn in the test | **supported** *ref* (any key order, parallel), `rx:tools/regions.rs:292` |
| Muse Glimmer (**Muse-Glimmer-30B**, **1.5-30B**) | `<|start|>assistant to=f<|message|><atem:function_calls>\n<atem:invoke name="f">\n<atem:parameter name="k">v</atem:parameter>…` | specialized, `ll:common/parsers/muse-glimmer.cpp:10`, grammar always on (the 1.5 template, which has `to=commentary`, is routed to `muse-spark.cpp`: commentary is content, in order) | **supported** *ref*, `rx:tools/regions.rs:211`; parallel calls across messages `rx:stream.rs:267`; `auto` grammar per call message |
| Inkling 1 / 2 (**Inkling-2-Mini**) | `<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{..}}<|end_message|>` | specialized, `ll:common/parsers/inkling.cpp:75` | **supported** *ref*, `rx:tools/parser.rs:195` (name hold-back); parallel across blocks; `auto` grammar per call block |
| DeepSeek R1 (**R1-Distill-Qwen-7B**) / V3 / V3.1 | `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>f\n```json\n{..}\n```…` (V3.1: `f<｜tool▁sep｜>{..}`) | V3.1: autoparser. R1-Distill with its own (on-disk) template: **no tool parsing**, the markup comes back as content; with llama.cpp's bundled R1-Distill template: parsed, grammar on the marker text (the R1-Distill vocabulary has no tool special tokens). A Qwen-style `<tool_call>` is content (checked) | **supported** *parity* (bundled-template behaviour), `rx:tools/regions.rs:312`; R1-Distill templates without `tools` get a declaration polyfill, so the on-disk template parses calls too; Qwen-style `<tool_call>` is content |
| Kimi K2 / Kimi-Linear (**Kimi-Linear-48B-A3B**) | `<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>{..}<|tool_call_end|>…<|tool_calls_section_end|>` | specialized, `ll:common/parsers/kimi-k2.cpp:4` (also picks the Kimi-Linear template) | **supported** *parity* (`auto`: same content and call on Kimi-Linear, plain and streamed; `required` / named are grammar-forced from the first token), `rx:tools/regions.rs:331`; the call id is `functions.f:IDX` as the template writes it back (IDX counts the calls of the whole conversation, continuing from the request's history entries (`tool_calls` / `tool_use`), so marker text in messages does not shift it; a tool result's `## Return of` header names its call by that id, whatever `tool_call_id` the client used); strict / forced grammar with any-digit index; detected from the section tokens |
| DeepSeek V3.2 / V4 DSML | `<｜DSML｜function_calls>` | specialized, `ll:common/parsers/deepseek.cpp:70` | **missing** |
| Llama 3.1 / 3.2 / 3.3 | `{"name":..,"parameters":{..}}` or `<|python_tag|>{..}` | autoparser (JSON): lazy grammar on `{"name":` anywhere in the text; `<|python_tag|>` is left in `content`; an undeclared name fails the request (500) (checked) | **supported** *parity*: same trigger and calls; the tag is dropped from `content`; undeclared names come back as content. Builtin `brave_search` / `wolfram_alpha` / `code_interpreter` tools are not special-cased on either side |
| Llama 4 (**Llama-4-Scout**) | pythonic `[f(k="v"), g(n=1)]` (what its template asks for) | **fails**: no grammar, and any output with tools (even plain text) is "does not match the expected format", HTTP 500 (checked) | **partial**: text answers work; pythonic calls are **not parsed** (returned as content) |
| Ministral 3 / Magistral / Devstral / Mistral Small 4 | `[TOOL_CALLS]f[ARGS]{..}` (the markers are special tokens) | Ministral 3 specialized (`ll:common/parsers/ministral3.cpp:3`), Devstral autoparser; both arm on the `[TOOL_CALLS]` token and admit `[TOOL_CALLS]` repeated for parallel calls | **supported**: calls match the reference (*parity*), `rx:tools/regions.rs:339`; 9-char call ids `rx:tools/format.rs:218`. Ministral 3 Reasoning / Magistral / Mistral Small 4 (`reasoning_effort: "high"`): the `[THINK]` ... `[/THINK]` special tokens are a reasoning channel (split into `reasoning_content`, an unclosed thought stays reasoning, a `[TOOL_CALLS]` token ends it, forced `tool_choice` lets the thought come first), checked token by token (*parity*) |
| Mistral Small 3.2 | `[TOOL_CALLS]f[CALL_ID]id[ARGS]{..}` | autoparser: its grammar and parser need `f[ARGS]` twice, so no real call parses (every call is "does not match the expected format", HTTP 500) (checked) | **supported**: the optional `[CALL_ID]` is in the grammar and the parser |
| Mistral Nemo / 7B v0.3 | `[TOOL_CALLS][{"name":..,"arguments":{..},"id":".."}]` (v0.3 writes a space after the marker) | autoparser: arms on the `[TOOL_CALLS]` token (v0.3: on the text `[TOOL_CALLS] `), one list per `[TOOL_CALLS]`, `id` optional string or number | **supported** *parity*, `rx:tools/grammar.rs:177`; calls without `id` and a space or newline before the list are accepted; a model-written `id` is not kept (the response id is regenerated, 9 alphanumerics, as the templates require) |
| GPT-OSS (harmony) (**gpt-oss-20b**, gpt-oss-120b) | `<|start|>assistant to=functions.f<|channel|>commentary json<|message|>{..}<|call|>`, or the form the model writes, `<|channel|>commentary to=functions.f <|constrain|>json<|message|>{..}` | specialized, `ll:common/parsers/gpt-oss.cpp:3`; the `analysis` channel is reasoning, `final` and a plain `commentary` preamble are content, grammar armed on the `to=functions.` header | **supported** *parity*, `rx:tools/harmony.rs`, `rx:stream/harmony.rs`: `analysis` -> `reasoning_content`, `final` / preamble -> `content`, a `to=functions.NAME` message -> one call (a call ends the turn: `<|call|>` and `<|return|>` are stop tokens, `<|end|>` only ends a message); a message to a built-in tool (`browser`, `python`) is consumed |
| Kimi K2 | `<|tool_calls_section_begin|><|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>{..}<|tool_call_end|>` | specialized, `ll:common/parsers/kimi-k2.cpp:5` | **missing** |
| Functionary v3.2 / v3.1, Firefunction v2, Command R7B, Apertus, LFM2 (pythonic), Seed-OSS, Nemotron Nano v2 (`<TOOLCALL>` JSON; Nemotron-3 Nano is the Qwen XML row above), MiniMax M2/M3, GigaChat 3, Cohere2MoE, Ling 3, Kimi K3, K2-Horizon, MiniCPM5, Olala, Muse Spark | various | specialized parsers (`ll:common/parsers/*.cpp`) or autoparser | **missing** (calls come back as content). rustmlx loads few of these architectures; LFM2-8B-A1B is one (its `<|tool_call_start|>[f(a=1)]<|tool_call_end|>` reply is returned as content with `<|tool_call_end|>` visible, checked on the real model) |
| Templates without tool support | none | autoparser, may fail ("Unable to generate parser") | **polyfill**: Hermes JSON format declared in the system prompt, `rx:tools/format.rs` `system_block` |

## Request and response behaviour

| Behaviour | llama-server | rustmlx |
|---|---|---|
| `tools` validation | non-`function` type: 500 (`ll:common/chat.cpp:718`) | 400 `unsupported` (`rx:tools.rs:168`); names limited to `[A-Za-z0-9_-]` |
| `tool_choice` | `auto`, `none`, `required`, `{type:function,function:{name}}`, `{type:allowed_tools,...}` (`ll:common/chat.cpp:339-387`) | same except `allowed_tools` (400); also Anthropic `any` / `tool` (`rx:tools.rs:228`) |
| `required` / named | required with the tool set filtered. Text may precede the call; with Qwen4 a chatty reply ran to `length` with no call (checked) | **differs on purpose**: grammar from the first answer token, so the reply is a call to a declared tool, always (OpenAI's "must call"); a marker the grammar let through in any spelling is a call |
| `auto` | lazy grammar per format: text trigger (Hermes JSON `<tool_call>\n`, Llama `{"name":`, a marker that is not a special token) or the marker's special token, over all generated text including thoughts (`ll:common/chat.cpp`, `ll:src/llama-grammar.cpp:1724`); Qwen XML / Gemma 4 / Muse / Inkling: grammar over the whole output that arms itself on the special marker (`ll:common/peg-parser.cpp:2206-2245`) | **same triggers** ([Call opening](#call-opening), `rx:tools/opener.rs`), checked token by token; Muse / Inkling: one grammar per call message that starts over when the message ends; unsupported schema keywords leave the request unconstrained instead of failing it |
| `parallel_tool_calls` default | template capability (`ll:tools/server/server-common.cpp:1683`) | on, except the Llama `<|python_tag|>` format; Anthropic `disable_parallel_tool_use` honoured (`rx:tools.rs:306`) |
| `response_format` / `grammar` with tools | 400 "Cannot use ... with tools" (`ll:tools/server/server-common.cpp:1711-1716`) | **differs**: the request's grammar wins and tool calls are still parsed |
| Assistant `tool_calls` in history | `arguments` string or object, parsed to an object when the template wants one | same: arguments pre-parsed for the Jinja template (`rx:chat/canonicalize.rs`) |
| `role: "tool"` + `tool_call_id` (+ `name`) | rendered by the template | same; the template resolves names from ids |
| `reasoning_content` on history / in replies | accepted; streamed as `delta.reasoning_content` | same |
| Non-stream message with calls | `content: ""`, `tool_calls[{type,function{name,arguments},id}]` | **differs**: `content: null` (the OpenAI shape); field order `id, type, function` |
| Call `id` | 32 random alphanumerics (`ll:tools/server/server-common.cpp:176-197`) | `call_rx_<req>_<n>`; Mistral 9 alphanumerics (`rx:tools/format.rs:218`). Clients echo it back and do not parse it |
| Streaming call deltas | first delta `{index,id,type,function{name,arguments-so-far}}`, then argument fragments as they are generated; empty `arguments` omitted | **differs**: a call is sent when it closes, as one delta with `id` + `name` + `arguments:""` and one with the whole `arguments`. Clients that concatenate fragments see the same final text |
| `finish_reason` | `tool_calls` if calls were parsed, `length` on the token limit even with calls | **same** (`rx:radix.rs:337`; this change, it used to report `tool_calls`) |
| Streaming usage (`stream_options.include_usage`) | extra chunk with `choices: []` | **same** (this change; it used to be on the finish chunk) |
| First stream chunk | `delta: {role, content: null}` | `delta: {role, content: ""}` |
| Output that does not match the format | 500 (non-stream) or an SSE error with no `[DONE]` (`ll:common/chat.cpp:2056`), e.g. GLM prose that mentions `<tool_call>` | returned as `content`, `finish_reason: stop` |
| Unknown tool name in output | the armed grammar rejects it; unconstrained: dropped or error depending on format (checked: Qwen JSON → 500, Qwen XML → call silently dropped, GLM / Llama → 500) | the armed grammar rejects it the same way; unconstrained: content for Llama and GLM, else parsed as a call |
| Calls inside an unclosed `<think>` | the trigger arms the grammar there too. Qwen XML / Gemma 4 special marker: ends the thought, call parsed; other formats: stays in reasoning. `reasoning_format: none`: the thought is content and its calls are parsed (checked) | same |
| `/v1/messages` (Anthropic) | `tool_use` / `tool_result`, `input_json_delta`, `stop_reason: tool_use`; `tool_choice {type:none}` ignored | same blocks and events (`rx:anthropic.rs:542-645`), `max_tokens` when the budget cut a turn with calls; `none` honoured; history with `tool_use` / `tool_result` blocks but no declared `tools` renders its results through the family wrapper (the same prompt text as with the tools declared, minus their declaration block, so a later request that drops or adds `tools` keeps the conversation's prefix; before the Kimi numbering change such a result stayed a bare `tool` message while its call was already in the family's syntax, `tool_history_without_declared_tools_renders_through_the_family`); a message's `tool_use` blocks render as one call section at the position of the first block (text after it follows the section; a block without an `id` pairs with the next result that names no known call, by position), as the OpenAI path renders a message's `tool_calls` (one Kimi `<|tool_calls_section_begin|>` per message, one DeepSeek calls block, one Mistral v3 array), with Kimi's ids counting on across messages |
| `/api/chat` (Ollama) | not implemented | tools, `tool_calls` with object arguments (`rx:ollama.rs:176`) |
| `/v1/responses` | `function_call` items, `call_`/`fc_` id prefixes | `function_call` items and argument delta events (`rx:responses/output.rs:141`) |
| Extra response fields | `system_fingerprint`, `timings` | not sent |

## Call opening

llama.cpp decides where a call starts in two ways, and rustmlx follows the same split
(`rx:tools/opener.rs`):

- **Sampler trigger** (generic / autoparser formats): the grammar is lazy and watches all
  generated text, thoughts included. It arms on a text pattern matched across token boundaries,
  or on a trigger token, and is then fed the matched text (`ll:src/llama-grammar.cpp:1724-1765`).
- **Hand-written parsers** (Qwen XML, Gemma 4, Muse, Inkling): one grammar covers the whole
  output and arms itself on the marker. If the vocabulary has the marker as a special token, only
  that token arms it (`ll:common/peg-parser.cpp:2206-2245`).

The parser is a separate decision. Hermes JSON, GLM and DeepSeek parse a call whatever spelled
its marker, even one the grammar did not arm on. Qwen XML and Gemma 4 take only the special
token.

| Format (fixture vocabulary, template) | Grammar arms on | Marker spelled in ordinary tokens | Marker inside a thought (reasoning split) | Cases |
|---|---|---|---|---|
| Hermes / Qwen JSON (Qwen3-8B, Qwen3 template; Hermes 2 Pro template on a Llama-3 token set) | text `<tool_call>\n`, across tokens, thoughts included; prose `<tool_call>` without the newline does not arm | arms and parses | arms (the thought is held to a call), the call stays in reasoning | 100 |
| Qwen XML (Qwen4 vocabulary; Qwen3.5 and Qwen4 templates) | the `<tool_call>` special token | content, never armed | the special token ends the thought and the call is parsed; spelled stays reasoning | 108 |
| GLM 4.7 (GLM-4.7-Flash) | the `<tool_call>` special token | parsed without a grammar | arms, the call stays in reasoning | 54 |
| Gemma 4 (26B-A4B) | the `<|tool_call>` special token | content, never armed | the special token ends the thought and the call is parsed | 54 |
| DeepSeek R1-Distill (R1-Distill vocabulary, llama.cpp's bundled template) | text `<｜tool▁calls▁begin｜>` (no special token in this vocabulary) | parsed | arms, the call stays in reasoning | 55 |
| Llama 3.1 (Llama-3 token set, Llama 3.1 template) | `{` ws `"name"` ws `:` anywhere, also after `<|python_tag|>` | n/a (bare JSON) | n/a | 40 |
| Muse Glimmer (Muse-Glimmer-30B vocabulary and template) | rustmlx: the text `<|message|><atem:function_calls>`; the reference's grammar covers the output from the first token | text in a message, never armed | arms nothing (a `to=self` message is free text); the call stays in reasoning | 62 |
| Inkling 2 (Inkling-2-Mini vocabulary and template) | the `<|content_invoke_tool_json|>` special token, thoughts included | text, never armed | arms (the thought is held to a call) | 72 |
| gpt-oss (gpt-oss-20b vocabulary and template) | the header text `<|channel|>commentary to=functions.` (also `analysis`, and `<|start|>assistant to=functions.`) with the framing tokens spelled out, thoughts included | text, never armed in the reference; rustmlx arms on the spelled text too | an `analysis` message that mentions `to=functions.` does not arm (no framing tokens) | 121 |

`tests/tool_parity.rs` replays every case (`tests/fixtures/tool_parity.json`, 599 cases, `tool_parity_mistral.json`, 311 cases on the Ministral 3, Devstral, Nemo and v0.3 vocabularies, and `tool_parity_gptoss.json`, 121 cases on the gpt-oss vocabulary)
through the stream decoder, the call-open detector, the grammar and the parser in the engine's
order. Each case is checked for three things: the token after which the grammar first constrains
the output, the token the grammar rejects, and the final content, reasoning and calls. The cases
cover answers without calls, calls after prose, calls with nothing before them, parallel calls,
markers as special tokens and spelled out, marker mentions in thoughts and prose (with and
without a newline), undeclared names, a literal `<think>` after the thought, `<|python_tag|>`,
Qwen-style calls under a DeepSeek template, and a call region holding another format's body (JSON in Qwen XML or GLM, XML in Qwen JSON or GLM). Each case runs with reasoning split and with
`reasoning_format: none`, under `auto`, `required`, a named choice and `parallel_tool_calls:
false`. How the fixtures were produced and how to regenerate them is in
[SERVE_TOOLS_PARITY.md](SERVE_TOOLS_PARITY.md).

### Known differences

Each of these is deliberate, and `tests/tool_parity.rs` lists it explicitly:

- **Forced `tool_choice`** (`required` / named): rustmlx constrains the answer from its first
  token. llama.cpp's grammar admits free text before the call, so it arms later and may never
  call. When the reference's reply is only calls (reasoning split), rustmlx must accept the same
  tokens and parse the same message. That includes a Qwen XML / Gemma 4 marker sampled inside the
  thought: it ends the thought, and the forced grammar continues after it. A marker the forced grammar let through in
  any spelling is a call in rustmlx. In llama.cpp a spelled Qwen XML / Gemma marker is text.
- **`parallel_tool_calls: false`** admits one call. llama.cpp's Hermes JSON grammar admits more.
  When its grammar did not constrain the calls (GLM markers spelled out), its parser fails the
  request on a second call; rustmlx returns the calls.
- **Output that does not parse** (GLM or DeepSeek prose that mentions the marker, a call region
  that never closes) is content. llama.cpp answers HTTP 500.
- **Llama**: `<|python_tag|>` is dropped from `content` (llama.cpp leaves it there next to the
  parsed call). A call to an undeclared function is content (llama.cpp: 500). llama.cpp also arms
  on the prefix `{"type": "function",`. rustmlx parses such calls but does not constrain them,
  because its envelope grammar starts with `"name"`.
- **Muse**: the reference constrains the whole output from the first token and names the tool in
  the message header (`<|start|>assistant to=NAME<|message|>`). rustmlx arms on the call body and
  holds the invoke name and parameters to the declared tools; it does not check the header name.
  A marker spelled in ordinary tokens (`<|start|>`) is rejected by the reference's token grammar
  and accepted by rustmlx's byte grammar. A call written inside an unsplit thought is a call in
  rustmlx and text in the reference.
- **Muse and Inkling, forced `tool_choice`**: the grammar forces the first call; after that
  message ends it is released, so the model may call again or stop (the reference's `required`
  grammar admits more calls without asking for them). After any message that can be followed by
  a call, only an assistant / model block may follow; a fabricated user turn ends generation.
  Speculative drafting does not run past the end of a call message.
  A turn ends at the vocabulary's own end-of-generation token (`<|eot|>` for Muse,
  `<|content_model_end_sampling|>` for Inkling), as in the reference, where `<|eom|>` and
  `<|end_message|>` only end a message. That holds while messages may follow (tools on, parallel
  calls allowed); without tools, or with `parallel_tool_calls: false`, they end the turn.
  A user `stop` string does not span two messages: text it held back is released when its
  message ends.
- **Inkling**: the reference accepts any function name and any JSON arguments in `auto`; rustmlx
  holds the call to a declared tool and its parameters. After a call the reference allows only
  another call block; rustmlx's grammar ends with the call and starts over for the next message,
  so text after a call is content (the reference drops it). A call block whose invoke marker is
  spelled out is content in rustmlx; the reference drops it. A block without its
  `<|message_model|>` header (the layout earlier assumed here) parses to nothing in the
  reference and is read leniently by rustmlx. Message-structure tokens inside a thought are
  dropped from rustmlx's reasoning and kept by the reference.
- **gpt-oss**: the reference arms on the message-start tokens followed by the header text; rustmlx
  arms on the header text, so a header spelled out in ordinary tokens arms it (the text stays
  content: only the real framing tokens make a call message). An undeclared function name after the
  trigger is rejected by the reference's grammar and stays dormant in rustmlx (the call is
  content). `parallel_tool_calls` has no effect: a call message ends with `<|call|>`, which ends
  the turn in both. Forced `tool_choice` lets the model think first (an `analysis` message) and
  then requires a `commentary` call; the in-role form `<|start|>assistant to=functions.f` is
  accepted too. `reasoning_format: none` keeps no `<|channel|>analysis<|message|>` framing in
  `content` (the reference does). With thinking switched off (`enable_thinking: false`, effort `none`, Ollama `think: false`) gpt-oss still writes an
  `analysis` message; rustmlx drops it, and only an explicit `reasoning_format: none` merges it into `content`. Several
  messages of one kind (two analysis messages, a preamble before the answer) are joined with a blank line; the reference glues them.
- **Glued XML templates** (`<tool_call><function=` without newlines) read either body, as the
  reference's template-derived parser does; their grammar and trigger stay the JSON ones.
- **Call bodies**: each `<tool_call>` format takes only its own body (JSON, Qwen XML, GLM XML),
  as the reference does; only the `Generic` fallback for templates that name no format takes
  JSON or Qwen XML.
- **R1-Distill's own template** declares tools through the polyfill, and its DeepSeek calls are
  parsed. llama.cpp parses nothing with that template.
- **Unsplit reasoning formatting** (not tool-specific): llama.cpp repeats the prompt's opening
  `<think>` and keeps Gemma's `<|channel>thought` / `<channel|>` tags in `content`; rustmlx
  streams only the generated text, without Gemma's channel tags.
- When the grammar rejects a character split across byte tokens, llama.cpp reports the
  rejection on the character's last byte and rustmlx on its first. The decision is the same.
- **Mistral**: the reference's `[ARGS]` grammar admits no whitespace before the arguments or
  between calls and no `[CALL_ID]`; its JSON-list grammar needs a comma after `arguments` unless
  an `id` follows, so a call without `id` is rejected and `"arguments": {..},}` accepted. rustmlx
  accepts the first three and rejects the invalid last one. For the v0.3 template the reference
  arms on the text `[TOOL_CALLS] `, one token after rustmlx's arming on the marker token. A
  `[TOOL_CALLS]` spelled in prose is text in rustmlx; the reference drops it and what follows.
  With `parallel_tool_calls: false` a spelled-out marker (no grammar) keeps every call, the
  reference only the first. A `[TOOL_CALLS]` spelled in a `[THINK]` thought stays
  reasoning text in rustmlx; the reference drops it and the rest of the reply. Unsplit
  (`reasoning_format: none`), both keep `[THINK]` ... `[/THINK]` in `content`.
- Not in the fixtures: Mistral Small 3.2 (the reference parses none of its calls), Llama 4 (llama.cpp fails every tool request).

## End-to-end check (Qwen4-35B-A3B UD-Q6_K_XL, temperature 0)

Six Goose-style requests were sent to llama-server 1.2.0 (`--jinja`) and to `rustmlx serve`.
Both had the same two tools, `developer__shell(command)` and
`developer__read_file(path, max_lines?)`.

| Request | llama-server | rustmlx |
|---|---|---|
| "What files are in /tmp/rx-demo?" (non-stream) | `developer__shell {"command":"ls -la /tmp/rx-demo"}`, `tool_calls` | identical call, `tool_calls` |
| "Read both a.txt and b.txt" (stream, parallel) | two `developer__read_file` calls, `tool_calls`, separate usage chunk | identical two calls, `tool_calls`, separate usage chunk |
| Multi-turn with a tool result, `tool_choice: required` | `developer__read_file {"path":"/tmp/rx-demo/notes.md"}` | identical |
| Named `tool_choice` (stream) | `developer__read_file {"path":"/etc/hosts"}` | identical |
| `required` on "Hi! How are you?" | no call: text until `length` (2048 tokens) | `developer__shell {"command":"pwd && ls -la"}` (the call is forced) |
| Final answer after a tool result | "There are 3 files in /tmp/rx-demo." | identical text |

The first run found one rustmlx bug, now fixed. The new `auto` grammar required a newline between
two Qwen XML calls, but the Qwen4 template writes them back to back, so the parallel request
returned only one call.

## Known gaps, by impact

1. Streaming arguments arrive whole when the call closes, not token by token. Clients get the
   same final calls, but agent UIs that show arguments as they are typed see them appear at once.
2. Llama 4 pythonic calls (`[f(k=v)]`). llama-server fails these too.
3. Muse Glimmer and Inkling 2 `auto` grammars hold each call message, not the whole output as
   llama-server does ([Known differences](#known-differences)).
4. DeepSeek V3.2 / V4 DSML format.
5. `response_format` / `grammar` together with tools is accepted instead of rejected, and
   `tool_choice: allowed_tools` is not supported.
6. Smaller response-shape differences: `content: null` instead of `""`, the call id format, no
   `system_fingerprint` / `timings`.
