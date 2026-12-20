//! EmbeddingGemma's bidirectional sliding window: HF rewrites `sliding_window` to
//! `sw // 2 + 1` and masks `|i - j| < sw // 2 + 1`, i.e. a key is visible iff
//! `|i - j| <= sliding_window / 2` (the GGUF reference's symmetric window agrees).

use crate::host::{Tensors, temp_dir};
use rustmlx::encoder::EncoderModel;
use rustmlx::Device;

#[test]
fn gemma_embedding_local_window_is_half_the_sliding_window() {
    let (v, d, h, hkv, hd, inter, sw) = (16, 16, 4, 2, 4, 24, 4usize);
    let dir = temp_dir("gemma-window");
    // one layer: layer 0 is local ((0 + 1) % 6 != 0)
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type": "gemma3_text", "use_bidirectional_attention": true, "hidden_size": {d},
                "num_hidden_layers": 1, "num_attention_heads": {h}, "num_key_value_heads": {hkv},
                "head_dim": {hd}, "intermediate_size": {inter}, "vocab_size": {v},
                "max_position_embeddings": 64, "sliding_window": {sw}, "sliding_window_pattern": 6,
                "rms_norm_eps": 1e-6}}"#
        ),
    )
    .unwrap();
    let mut t = Tensors::default();
    t.push("embed_tokens.weight", &[v, d], 1, 0.5);
    t.push("norm.weight", &[d], 2, 0.1);
    let lp = "layers.0";
    for (i, (n, s)) in [
        ("input_layernorm.weight", vec![d]),
        ("self_attn.q_proj.weight", vec![h * hd, d]),
        ("self_attn.k_proj.weight", vec![hkv * hd, d]),
        ("self_attn.v_proj.weight", vec![hkv * hd, d]),
        ("self_attn.q_norm.weight", vec![hd]),
        ("self_attn.k_norm.weight", vec![hd]),
        ("self_attn.o_proj.weight", vec![d, h * hd]),
        ("post_attention_layernorm.weight", vec![d]),
        ("pre_feedforward_layernorm.weight", vec![d]),
        ("mlp.gate_proj.weight", vec![inter, d]),
        ("mlp.up_proj.weight", vec![inter, d]),
        ("mlp.down_proj.weight", vec![d, inter]),
        ("post_feedforward_layernorm.weight", vec![d]),
    ]
    .into_iter()
    .enumerate()
    {
        t.push(&format!("{lp}.{n}"), &s, 10 + i as u64, 0.4);
    }
    t.save(&dir);

    let m = EncoderModel::load(&dir, Device::Cpu).unwrap();
    let row0 = |toks: &[u32]| m.forward(toks).unwrap().try_slice(0, 0, 1).unwrap().to_vec().unwrap();
    let base = [1u32, 2, 3, 4, 5, 6];
    let half = sw / 2;
    // the token just outside the window cannot reach position 0 ...
    let mut outside = base;
    outside[half + 1] = 11;
    assert_eq!(row0(&base), row0(&outside), "key at distance {} must be masked (half window {half})", half + 1);
    // ... the token at the window's edge does
    let mut edge = base;
    edge[half] = 11;
    assert_ne!(row0(&base), row0(&edge), "key at distance {half} must be visible");
    let _ = std::fs::remove_dir_all(&dir);
}
