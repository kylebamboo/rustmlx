"""Tiny random Nanbeige: weights in the Hugging Face checkpoint layout, a float64 torch reference of
modeling_nanbeige.py (Llama blocks run `num_loops` times with shared weights, the final RMSNorm after
every loop, or only at the end with skip_loop_final_norm), and the GGUF the llama.cpp converter would
write (`conversion/nanbeige.py`: Llama tensor names, q/k rows permuted, `num_loops`,
`skip_loop_final_norm`), written directly so no remote code runs.
Usage: gen_nanbeige_fixture.py <outdir> <seed>; needs numpy, torch and gguf (llama.cpp's gguf-py).
Writes model.gguf (skip_loop_final_norm = false), model_skip.gguf (true), model_tied.gguf (no
output.weight, 1 loop), tokens.json and the matching ref_logits*.npy."""
import sys, os, json
import numpy as np
import torch
import gguf

out, seed = sys.argv[1], int(sys.argv[2])
os.makedirs(out, exist_ok=True)
torch.manual_seed(seed)
D, H, KV, HD, NL, FF, V, EPS, THETA, LOOPS = 32, 4, 2, 16, 3, 48, 64, 1e-5, 1000000.0, 2

def r(*s, sc=0.15): return torch.randn(*s, dtype=torch.float64) * sc
W = {"model.embed_tokens.weight": r(V, D, sc=0.5), "model.norm.weight": 1 + r(D, sc=0.1), "lm_head.weight": r(V, D, sc=0.4)}
for i in range(NL):
    p = f"model.layers.{i}."
    W[p + "input_layernorm.weight"] = 1 + r(D, sc=0.1)
    W[p + "post_attention_layernorm.weight"] = 1 + r(D, sc=0.1)
    W[p + "self_attn.q_proj.weight"] = r(H * HD, D)
    W[p + "self_attn.k_proj.weight"] = r(KV * HD, D)
    W[p + "self_attn.v_proj.weight"] = r(KV * HD, D)
    W[p + "self_attn.o_proj.weight"] = r(D, H * HD)
    for n in ("gate", "up"): W[p + f"mlp.{n}_proj.weight"] = r(FF, D)
    W[p + "mlp.down_proj.weight"] = r(D, FF)
toks = [3, 17, 41, 5, 60, 22, 9, 31, 12, 50, 7]
T = len(toks)

def rms(x, w): return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS))
def rot_half(x): return torch.cat((-x[..., HD // 2:], x[..., :HD // 2]), -1)

def reference(loops, skip, tied):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
    fr = torch.arange(T, dtype=torch.float64)[:, None] * inv[None]
    emb = torch.cat((fr, fr), -1)
    cos, sin = emb.cos(), emb.sin()
    mask = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.float64), 1)
    x = W["model.embed_tokens.weight"][toks]
    for _ in range(loops):
        for i in range(NL):
            p = f"model.layers.{i}."
            h = rms(x, W[p + "input_layernorm.weight"])
            q = (h @ W[p + "self_attn.q_proj.weight"].T).view(T, H, HD).transpose(0, 1)
            k = (h @ W[p + "self_attn.k_proj.weight"].T).view(T, KV, HD).transpose(0, 1)
            v = (h @ W[p + "self_attn.v_proj.weight"].T).view(T, KV, HD).transpose(0, 1)
            q, k = q * cos + rot_half(q) * sin, k * cos + rot_half(k) * sin
            k, v = k.repeat_interleave(H // KV, 0), v.repeat_interleave(H // KV, 0)
            a = torch.softmax(q @ k.transpose(1, 2) / HD ** 0.5 + mask, -1) @ v
            x = x + a.transpose(0, 1).reshape(T, H * HD) @ W[p + "self_attn.o_proj.weight"].T
            h = rms(x, W[p + "post_attention_layernorm.weight"])
            g = h @ W[p + "mlp.gate_proj.weight"].T
            x = x + (torch.nn.functional.silu(g) * (h @ W[p + "mlp.up_proj.weight"].T)) @ W[p + "mlp.down_proj.weight"].T
        if not skip: x = rms(x, W["model.norm.weight"])
    if skip: x = rms(x, W["model.norm.weight"])
    head = W["model.embed_tokens.weight"] if tied else W["lm_head.weight"]
    return (x @ head.T).float().numpy()

def permute(w, n_head):  # LlamaModel.permute (undo_permute = True in NanbeigeModel)
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)

def write_gguf(fname, loops, skip, tied):
    wr = gguf.GGUFWriter(os.path.join(out, fname), "nanbeige")
    A = "nanbeige."
    wr.add_uint32(A + "block_count", NL); wr.add_uint32(A + "context_length", 4096)
    wr.add_uint32(A + "embedding_length", D); wr.add_uint32(A + "feed_forward_length", FF)
    wr.add_uint32(A + "attention.head_count", H); wr.add_uint32(A + "attention.head_count_kv", KV)
    wr.add_uint32(A + "attention.key_length", HD); wr.add_uint32(A + "attention.value_length", HD)
    wr.add_uint32(A + "rope.dimension_count", HD); wr.add_float32(A + "rope.freq_base", THETA)
    wr.add_float32(A + "attention.layer_norm_rms_epsilon", EPS); wr.add_uint32(A + "vocab_size", V)
    wr.add_uint32(A + "num_loops", loops); wr.add_bool(A + "skip_loop_final_norm", skip)
    def put(name, t): wr.add_tensor(name, t.float().numpy())
    put("token_embd.weight", W["model.embed_tokens.weight"]); put("output_norm.weight", W["model.norm.weight"])
    if not tied: put("output.weight", W["lm_head.weight"])
    for i in range(NL):
        p, b = f"model.layers.{i}.", f"blk.{i}."
        put(b + "attn_norm.weight", W[p + "input_layernorm.weight"]); put(b + "ffn_norm.weight", W[p + "post_attention_layernorm.weight"])
        put(b + "attn_q.weight", permute(W[p + "self_attn.q_proj.weight"], H)); put(b + "attn_k.weight", permute(W[p + "self_attn.k_proj.weight"], KV))
        put(b + "attn_v.weight", W[p + "self_attn.v_proj.weight"]); put(b + "attn_output.weight", W[p + "self_attn.o_proj.weight"])
        for hf, g in (("gate", "ffn_gate"), ("up", "ffn_up"), ("down", "ffn_down")): put(b + g + ".weight", W[p + f"mlp.{hf}_proj.weight"])
    wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_tensors_to_file(); wr.close()

write_gguf("model.gguf", LOOPS, False, False); write_gguf("model_skip.gguf", LOOPS, True, False); write_gguf("model_tied.gguf", 1, False, True)
np.save(os.path.join(out, "ref_logits.npy"), reference(LOOPS, False, False))
np.save(os.path.join(out, "ref_logits_skip.npy"), reference(LOOPS, True, False))
np.save(os.path.join(out, "ref_logits_tied.npy"), reference(1, False, True))
json.dump(toks, open(os.path.join(out, "tokens.json"), "w"))
