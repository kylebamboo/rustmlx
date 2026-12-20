"""Tiny random MiniCPM5-MoE: a float64 reference through transformers' MiniCPM5MoeForCausalLM (the Hugging Face
code, native since transformers 5.x: sigmoid grouped top-k router with a score-correction bias, a shared expert,
a leading dense block, per-head [query | gate] attention with a sigmoid output gate before o_proj), and the GGUF
the llama.cpp converter writes (conversion/minicpm.py MiniCPM5MoEModel: attn_q / attn_gate split from q_gate_proj,
expert tensors stacked per projection), written directly with gguf-py.
Usage: gen_minicpm5_fixture.py <outdir> <seed>; needs numpy, torch, transformers >= 5.6 and gguf (llama.cpp's gguf-py).
Writes model.gguf, ref_logits.npy, ref_hidden.npy (hidden after each block + final norm) and tokens.json."""
import sys, os, json
import numpy as np
import torch
import gguf
from transformers import MiniCPM5MoeConfig, MiniCPM5MoeForCausalLM

out, seed = sys.argv[1], int(sys.argv[2])
os.makedirs(out, exist_ok=True)
torch.manual_seed(seed)
D, H, KV, HD, NL, FF, V, E, K, FM, NSH, SCALE, THETA, EPS, DENSE = 32, 4, 2, 16, 3, 64, 64, 8, 3, 24, 1, 3.66, 1000000.0, 1e-6, 1
cfg = MiniCPM5MoeConfig(vocab_size=V, hidden_size=D, intermediate_size=FF, num_hidden_layers=NL, num_attention_heads=H,
                        num_key_value_heads=KV, head_dim=HD, moe_intermediate_size=FM, n_routed_experts=E,
                        num_experts_per_tok=K, n_shared_experts=NSH, routed_scaling_factor=SCALE, n_group=1, topk_group=1,
                        norm_topk_prob=True, rms_norm_eps=EPS, rope_parameters={"rope_type": "default", "rope_theta": THETA},
                        first_k_dense_replace=DENSE, tie_word_embeddings=False, max_position_embeddings=4096)
cfg._experts_implementation = "eager"
model = MiniCPM5MoeForCausalLM(cfg).eval()
with torch.no_grad():
    for n, p in model.named_parameters():
        p.copy_(torch.randn_like(p) * (0.5 if "embed" in n else 0.15 if p.ndim > 1 else 0.1) + (1.0 if "norm" in n else 0.0))
    for n, b in model.named_buffers():
        if "e_score_correction_bias" in n:
            b.copy_(torch.randn_like(b) * 0.3)
model = model.double()
toks = [3, 17, 41, 5, 60, 22, 9, 31, 12, 50, 7]
ids = torch.tensor([toks])
with torch.no_grad():
    o = model(ids, output_hidden_states=True)
np.save(os.path.join(out, "ref_logits.npy"), o.logits[0].float().numpy())
np.save(os.path.join(out, "ref_hidden.npy"), torch.stack([h[0] for h in o.hidden_states[1:]]).float().numpy())
json.dump(toks, open(os.path.join(out, "tokens.json"), "w"))

sd = {k: v.detach() for k, v in model.state_dict().items()}
for k in sd:
    if k.startswith("model.layers.0.") or k.startswith("model.layers.1.") or not k.startswith("model.layers"):
        pass
def write_gguf(fname, half):
  wr = gguf.GGUFWriter(os.path.join(out, fname), "minicpm5_moe")
  A = "minicpm5_moe."
  wr.add_uint32(A + "block_count", NL); wr.add_uint32(A + "context_length", 4096); wr.add_uint32(A + "embedding_length", D)
  wr.add_uint32(A + "feed_forward_length", FF); wr.add_uint32(A + "attention.head_count", H); wr.add_uint32(A + "attention.head_count_kv", KV)
  wr.add_uint32(A + "attention.key_length", HD); wr.add_uint32(A + "attention.value_length", HD); wr.add_uint32(A + "rope.dimension_count", HD)
  wr.add_float32(A + "rope.freq_base", THETA); wr.add_float32(A + "attention.layer_norm_rms_epsilon", EPS); wr.add_uint32(A + "vocab_size", V)
  wr.add_uint32(A + "expert_count", E); wr.add_uint32(A + "expert_used_count", K); wr.add_uint32(A + "expert_feed_forward_length", FM)
  wr.add_uint32(A + "expert_shared_count", NSH); wr.add_uint32(A + "leading_dense_block_count", DENSE)
  wr.add_bool(A + "expert_weights_norm", True); wr.add_float32(A + "expert_weights_scale", SCALE)
  def put(name, t): wr.add_tensor(name, (t.half() if half and t.ndim >= 2 and 'ffn_gate_inp' not in name else t.float()).contiguous().numpy())
  put("token_embd.weight", sd["model.embed_tokens.weight"]); put("output_norm.weight", sd["model.norm.weight"]); put("output.weight", sd["lm_head.weight"])
  for i in range(NL):
      p, b = f"model.layers.{i}.", f"blk.{i}."
      put(b + "attn_norm.weight", sd[p + "input_layernorm.weight"]); put(b + "ffn_norm.weight", sd[p + "post_attention_layernorm.weight"])
      qg = sd[p + "self_attn.q_gate_proj.weight"].reshape(H, 2 * HD, D)
      put(b + "attn_q.weight", qg[:, :HD].reshape(H * HD, D)); put(b + "attn_gate.weight", qg[:, HD:].reshape(H * HD, D))
      put(b + "attn_k.weight", sd[p + "self_attn.k_proj.weight"]); put(b + "attn_v.weight", sd[p + "self_attn.v_proj.weight"])
      put(b + "attn_output.weight", sd[p + "self_attn.o_proj.weight"])
      if i < DENSE:
          put(b + "ffn_gate.weight", sd[p + "mlp.gate_proj.weight"]); put(b + "ffn_up.weight", sd[p + "mlp.up_proj.weight"]); put(b + "ffn_down.weight", sd[p + "mlp.down_proj.weight"])
      else:
          put(b + "ffn_gate_inp.weight", sd[p + "mlp.gate.weight"]); put(b + "exp_probs_b.bias", sd[p + "mlp.gate.e_score_correction_bias"])
          gu = sd[p + "mlp.experts.gate_up_proj"]
          put(b + "ffn_gate_exps.weight", gu[:, :FM]); put(b + "ffn_up_exps.weight", gu[:, FM:]); put(b + "ffn_down_exps.weight", sd[p + "mlp.experts.down_proj"])
          put(b + "ffn_gate_shexp.weight", sd[p + "mlp.shared_experts.gate_proj.weight"]); put(b + "ffn_up_shexp.weight", sd[p + "mlp.shared_experts.up_proj.weight"])
          put(b + "ffn_down_shexp.weight", sd[p + "mlp.shared_experts.down_proj.weight"])
  wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_tensors_to_file(); wr.close()

write_gguf("model.gguf", False)
# half-precision weights (norms, router and its selection bias stay f32, as the converter writes them): the reference
# uses the same rounded weights, so only the activations' precision differs
with torch.no_grad():
    for n, p in model.named_parameters():
        if p.ndim >= 2 and not n.endswith('mlp.gate.weight'):
            p.copy_(p.half().double())
    o2 = model(ids)
np.save(os.path.join(out, "ref_logits_f16.npy"), o2.logits[0].float().numpy())
sd = {k: v.detach() for k, v in model.state_dict().items()}
write_gguf("model_f16.gguf", True)
