"""Tiny random Kimi-Linear: weights in the Moonshot checkpoint layout, a float64 torch reference of
the Hugging Face slow path (modeling_kimi.py: fla fused_recurrent_kda semantics, NoPE MLA, sigmoid
grouped-topk MoE), the GGUF the llama.cpp converter would write (tensor names / layouts from
conversion/kimi_linear.py, written directly so no remote code runs), and the reference logits.
Usage: kl_ref.py <outdir> <seed>   (writes model.gguf with attn_k_b / attn_v_b and model_fused.gguf with
attn_kv_b, same weights; KL_SMALL=1 for the committed fixture's dimensions). Needs numpy, torch, gguf."""
import sys, os, json
import numpy as np
import torch

import gguf

out, seed = sys.argv[1], int(sys.argv[2])
os.makedirs(out, exist_ok=True)
torch.manual_seed(seed)

if os.environ.get("KL_SMALL"):        # the committed fixture
    D, H, DK, K = 32, 2, 8, 4
    NOPE, ROPE, DV, KVL = 8, 4, 8, 12
    E, TOPK, FM, NSH = 4, 2, 8, 1
    FD, V = 48, 64
else:
    D, H, DK, K = 64, 4, 16, 4            # hidden, heads, kda head dim, conv kernel
    NOPE, ROPE, DV, KVL = 16, 8, 16, 24   # MLA dims
    E, TOPK, FM, NSH = 8, 3, 24, 1        # experts, used, moe width, shared experts
    FD, V = 96, 128
QH = NOPE + ROPE
FULL = [4, 8]                         # 1-based full-attention layers (as linear_attn_config.full_attn_layers)
NL = 8
FIRST_DENSE = 1
EPS = 1e-5
SCALE = 2.446
kda = [i for i in range(NL) if (i + 1) not in FULL]

def r(*s, sc=0.15): return torch.randn(*s) * sc
W = {}
W["model.embed_tokens.weight"] = r(V, D, sc=0.5)
W["model.norm.weight"] = 1 + r(D, sc=0.1)
W["lm_head.weight"] = r(V, D, sc=0.4)
for i in range(NL):
    p = f"model.layers.{i}."
    W[p + "input_layernorm.weight"] = 1 + r(D, sc=0.1)
    W[p + "post_attention_layernorm.weight"] = 1 + r(D, sc=0.1)
    a = p + "self_attn."
    if i in kda:
        for n in "qkv":
            W[a + f"{n}_proj.weight"] = r(H * DK, D)
            W[a + f"{n}_conv1d.weight"] = r(H * DK, 1, K, sc=0.4)
        W[a + "A_log"] = torch.log(torch.empty(1, 1, H, 1).uniform_(1, 16))
        W[a + "f_a_proj.weight"] = r(DK, D)
        W[a + "f_b_proj.weight"] = r(H * DK, DK)
        W[a + "dt_bias"] = r(H * DK, sc=0.8)
        W[a + "b_proj.weight"] = r(H, D)
        W[a + "g_a_proj.weight"] = r(DK, D)
        W[a + "g_b_proj.weight"] = r(H * DK, DK)
        W[a + "o_norm.weight"] = 1 + r(DK, sc=0.1)
        W[a + "o_proj.weight"] = r(D, H * DK)
    else:
        W[a + "q_proj.weight"] = r(H * QH, D)
        W[a + "kv_a_proj_with_mqa.weight"] = r(KVL + ROPE, D)
        W[a + "kv_a_layernorm.weight"] = 1 + r(KVL, sc=0.1)
        W[a + "kv_b_proj.weight"] = r(H * (NOPE + DV), KVL)
        W[a + "o_proj.weight"] = r(D, H * DV)
    if i < FIRST_DENSE:
        m = p + "mlp."
        W[m + "gate_proj.weight"] = r(FD, D); W[m + "up_proj.weight"] = r(FD, D); W[m + "down_proj.weight"] = r(D, FD)
    else:
        m = p + "block_sparse_moe."
        W[m + "gate.weight"] = r(E, D, sc=0.6)
        W[m + "gate.e_score_correction_bias"] = r(E, sc=0.3)
        for e in range(E):
            W[m + f"experts.{e}.w1.weight"] = r(FM, D)
            W[m + f"experts.{e}.w2.weight"] = r(D, FM)
            W[m + f"experts.{e}.w3.weight"] = r(FM, D)
        W[m + "shared_experts.gate_proj.weight"] = r(FM * NSH, D)
        W[m + "shared_experts.up_proj.weight"] = r(FM * NSH, D)
        W[m + "shared_experts.down_proj.weight"] = r(D, FM * NSH)
W = {k: v.float().contiguous() for k, v in W.items()}

# ---------------- GGUF (converter layout) ----------------
def write_gguf(fname, fused_kvb):
    wr = gguf.GGUFWriter(os.path.join(out, fname), "kimi-linear")
    A = "kimi-linear."
    wr.add_uint32(A + "block_count", NL)
    wr.add_uint32(A + "context_length", 4096)
    wr.add_uint32(A + "embedding_length", D)
    wr.add_uint32(A + "feed_forward_length", FD)
    wr.add_uint32(A + "attention.head_count", H)
    wr.add_array(A + "attention.head_count_kv", [0 if i in kda else 1 for i in range(NL)])
    wr.add_float32(A + "rope.freq_base", 10000.0)
    wr.add_float32(A + "attention.layer_norm_rms_epsilon", EPS)
    wr.add_uint32(A + "expert_count", E)
    wr.add_uint32(A + "expert_used_count", TOPK)
    wr.add_uint32(A + "expert_group_used_count", 1)
    wr.add_uint32(A + "expert_gating_func", 2)
    wr.add_uint32(A + "attention.key_length", KVL + ROPE)
    wr.add_uint32(A + "attention.value_length", 12)
    wr.add_uint32(A + "vocab_size", V)
    wr.add_uint32(A + "ssm.conv_kernel", K)
    wr.add_uint32(A + "kda.head_dim", DK)
    wr.add_uint32(A + "attention.kv_lora_rank", KVL)
    wr.add_uint32(A + "rope.dimension_count", ROPE)
    wr.add_uint32(A + "attention.key_length_mla", QH)
    wr.add_uint32(A + "attention.value_length_mla", DV)
    wr.add_uint32(A + "expert_feed_forward_length", FM)
    wr.add_uint32(A + "expert_shared_count", NSH)
    wr.add_uint32(A + "leading_dense_block_count", FIRST_DENSE)
    wr.add_float32(A + "expert_weights_scale", SCALE)
    def put(name, t): wr.add_tensor(name, t.numpy().astype(np.float32))
    put("token_embd.weight", W["model.embed_tokens.weight"]); put("output_norm.weight", W["model.norm.weight"]); put("output.weight", W["lm_head.weight"])
    for i in range(NL):
        p, b = f"model.layers.{i}.", f"blk.{i}."
        put(b + "attn_norm.weight", W[p + "input_layernorm.weight"]); put(b + "ffn_norm.weight", W[p + "post_attention_layernorm.weight"])
        a = p + "self_attn."
        if i in kda:
            for n in "qkv":
                put(b + f"attn_{n}.weight", W[a + f"{n}_proj.weight"])
                cw = W[a + f"{n}_conv1d.weight"]
                put(b + f"ssm_conv1d_{n}.weight", cw.reshape(1, cw.shape[0], 1, K))
            put(b + "ssm_a", -torch.exp(W[a + "A_log"]))
            put(b + "ssm_f_a.weight", W[a + "f_a_proj.weight"]); put(b + "ssm_f_b.weight", W[a + "f_b_proj.weight"])
            put(b + "ssm_dt.bias", W[a + "dt_bias"]); put(b + "ssm_beta.weight", W[a + "b_proj.weight"])
            put(b + "ssm_g_a.weight", W[a + "g_a_proj.weight"]); put(b + "ssm_g_b.weight", W[a + "g_b_proj.weight"])
            put(b + "ssm_norm.weight", W[a + "o_norm.weight"]); put(b + "attn_output.weight", W[a + "o_proj.weight"])
        else:
            put(b + "attn_q.weight", W[a + "q_proj.weight"]); put(b + "attn_kv_a_mqa.weight", W[a + "kv_a_proj_with_mqa.weight"])
            put(b + "attn_kv_a_norm.weight", W[a + "kv_a_layernorm.weight"]); put(b + "attn_output.weight", W[a + "o_proj.weight"])
            kvb = W[a + "kv_b_proj.weight"]
            if fused_kvb:
                put(b + "attn_kv_b.weight", kvb)
            else:
                kvb3 = kvb.view(H, NOPE + DV, KVL)
                put(b + "attn_k_b.weight", kvb3[:, :NOPE].transpose(1, 2).contiguous())
                put(b + "attn_v_b.weight", kvb3[:, NOPE:].contiguous())
        if i < FIRST_DENSE:
            m = p + "mlp."
            put(b + "ffn_gate.weight", W[m + "gate_proj.weight"]); put(b + "ffn_up.weight", W[m + "up_proj.weight"]); put(b + "ffn_down.weight", W[m + "down_proj.weight"])
        else:
            m = p + "block_sparse_moe."
            put(b + "ffn_gate_inp.weight", W[m + "gate.weight"]); put(b + "exp_probs_b.bias", W[m + "gate.e_score_correction_bias"])
            for wid, tn in (("w1", "ffn_gate_exps"), ("w2", "ffn_down_exps"), ("w3", "ffn_up_exps")):
                put(b + tn + ".weight", torch.stack([W[m + f"experts.{e}.{wid}.weight"] for e in range(E)]))
            put(b + "ffn_gate_shexp.weight", W[m + "shared_experts.gate_proj.weight"]); put(b + "ffn_up_shexp.weight", W[m + "shared_experts.up_proj.weight"])
            put(b + "ffn_down_shexp.weight", W[m + "shared_experts.down_proj.weight"])
    wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_tensors_to_file(); wr.close()



write_gguf("model.gguf", False)
write_gguf("model_fused.gguf", True)

# ---------------- float64 reference ----------------
DT = torch.float32 if os.environ.get("REF32") else torch.float64
Wd = {k: v.to(DT) for k, v in W.items()}
def rms(x, w, e=EPS): return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + e))
def lin(x, w): return x @ w.T
def silu(x): return x * torch.sigmoid(x)
def l2n(x, e=1e-6): return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + e)
softplus = torch.nn.functional.softplus

def kda_fwd(x, a):
    T = x.shape[0]
    def conv(proj, cw):
        y = lin(x, Wd[a + proj])                       # [T, H*DK]
        w = Wd[a + cw][:, 0, :]                        # [H*DK, K]
        pad = torch.cat([torch.zeros(K - 1, y.shape[1], dtype=DT), y], 0)
        return silu(sum(pad[k:k + T] * w[:, k] for k in range(K)))
    q = conv("q_proj.weight", "q_conv1d.weight").view(T, H, DK)
    k = conv("k_proj.weight", "k_conv1d.weight").view(T, H, DK)
    v = conv("v_proj.weight", "v_conv1d.weight").view(T, H, DK)
    g = lin(lin(x, Wd[a + "f_a_proj.weight"]), Wd[a + "f_b_proj.weight"]) + Wd[a + "dt_bias"]
    g = (-torch.exp(Wd[a + "A_log"].view(1, H, 1)) * softplus(g.view(T, H, DK)))
    beta = torch.sigmoid(lin(x, Wd[a + "b_proj.weight"]))
    q = l2n(q) * DK ** -0.5; k = l2n(k)
    S = torch.zeros(H, DK, DK, dtype=DT)
    o = torch.zeros(T, H, DK, dtype=DT)
    for t in range(T):
        S = S * torch.exp(g[t]).unsqueeze(-1)
        vt = v[t] - (S * k[t].unsqueeze(-1)).sum(1)
        vt = vt * beta[t].unsqueeze(-1)
        S = S + k[t].unsqueeze(-1) * vt.unsqueeze(1)
        o[t] = (S * q[t].unsqueeze(-1)).sum(1)
    gate = lin(lin(x, Wd[a + "g_a_proj.weight"]), Wd[a + "g_b_proj.weight"]).view(T, H, DK)
    o = rms(o, Wd[a + "o_norm.weight"]) * torch.sigmoid(gate)
    return lin(o.reshape(T, H * DK), Wd[a + "o_proj.weight"])

def mla_fwd(x, a):
    T = x.shape[0]
    q = lin(x, Wd[a + "q_proj.weight"]).view(T, H, QH)
    ckv = lin(x, Wd[a + "kv_a_proj_with_mqa.weight"])
    kp, kr = ckv[:, :KVL], ckv[:, KVL:]
    kb = lin(rms(kp, Wd[a + "kv_a_layernorm.weight"]), Wd[a + "kv_b_proj.weight"]).view(T, H, NOPE + DV)
    kn, vv = kb[..., :NOPE], kb[..., NOPE:]
    key = torch.cat([kn, kr.unsqueeze(1).expand(T, H, ROPE)], -1)
    sc = torch.einsum("thd,shd->hts", q, key) * QH ** -0.5
    sc = sc.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
    o = torch.einsum("hts,shd->thd", torch.softmax(sc, -1), vv)
    return lin(o.reshape(T, H * DV), Wd[a + "o_proj.weight"])

def mlp(x, g, u, d): return lin(silu(lin(x, g)) * lin(x, u), d)

def moe_fwd(x, m):
    s = torch.sigmoid(lin(x, Wd[m + "gate.weight"]))
    sel = s + Wd[m + "gate.e_score_correction_bias"]
    idx = torch.topk(sel, TOPK, dim=-1).indices
    w = s.gather(1, idx)
    w = w / (w.sum(-1, keepdim=True) + 1e-20) * SCALE
    y = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(TOPK):
            e = int(idx[t, j])
            y[t] += w[t, j] * mlp(x[t:t + 1], Wd[m + f"experts.{e}.w1.weight"], Wd[m + f"experts.{e}.w3.weight"], Wd[m + f"experts.{e}.w2.weight"])[0]
    return y + mlp(x, Wd[m + "shared_experts.gate_proj.weight"], Wd[m + "shared_experts.up_proj.weight"], Wd[m + "shared_experts.down_proj.weight"])

toks = [int(t) for t in torch.randint(0, V, (11,))]
T = len(toks)
x = Wd["model.embed_tokens.weight"][toks]
hid = []
for i in range(NL):
    p = f"model.layers.{i}."
    h = rms(x, Wd[p + "input_layernorm.weight"])
    x = x + (kda_fwd(h, p + "self_attn.") if i in kda else mla_fwd(h, p + "self_attn."))
    h = rms(x, Wd[p + "post_attention_layernorm.weight"])
    x = x + (mlp(h, Wd[p + "mlp.gate_proj.weight"], Wd[p + "mlp.up_proj.weight"], Wd[p + "mlp.down_proj.weight"]) if i < FIRST_DENSE else moe_fwd(h, p + "block_sparse_moe."))
    hid.append(x.float().numpy())
logits = lin(rms(x, Wd["model.norm.weight"]), Wd["lm_head.weight"])
np.save(os.path.join(out, "ref_logits.npy"), logits.float().numpy())
np.save(os.path.join(out, "ref_hidden_all.npy"), np.stack(hid))
json.dump(toks, open(os.path.join(out, "tokens.json"), "w"))
print("ok", out, "logit scale", float(logits.abs().max()))
