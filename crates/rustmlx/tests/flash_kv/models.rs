use super::*;

/// Flash + window and flash + 8-bit through a model's KV cache: GPU == CPU; one call == chunks
/// == token by token; a window covering the sequence == flash over the full cache; 4-bit and
/// window + quantised refused with flash.
#[test]
fn model_in_flash_cache_modes() {
    let _g = serial();
    let toks: Vec<u32> = (0..300).map(|i| (i * 13 + 5) % 80).collect();
    let w = |window, sinks, chunk| KvCacheConfig { window: Some(window), sinks, prefill_chunk: Some(chunk), ..Default::default() };
    let run = |m: &rustmlx::nn::LlamaModel, cfg: KvCacheConfig, n: usize, split: Option<usize>| -> Vec<u32> {
        let mut cache = m.new_cache_with(cfg).unwrap();
        let mut out = vec![];
        for part in toks[..n].chunks(split.unwrap_or(n)) {
            out.extend(m.forward(part, &mut cache, false).unwrap().to_bits().unwrap());
        }
        out
    };
    let g = tiny_model(Device::Gpu);
    let cpu = tiny_model(Device::Cpu);
    let q8 = |chunk| KvCacheConfig { quant: Some(KvQuant { bits: 8, group: 32 }), prefill_chunk: chunk, ..Default::default() };
    // every config runs more tokens (160 or 300) than the largest split (128), so each split is
    // a real multi-call prefill
    for (cfg, n) in [(w(8, 2, 4), 160), (w(1, 1, 3), 160), (w(40, 3, 16), 300), (w(129, 33, 64), 300), (q8(None), 300), (q8(Some(16)), 160)] {
        let one = run(&g, cfg, n, None);
        assert!(one.iter().all(|&b| Dtype::BF16.load(b).is_finite()), "{cfg:?}");
        assert_eq!(run(&cpu, cfg, n, Some(7)), one, "{cfg:?}: GPU != CPU");
        for split in [1, 5, 7, 32, 33, 128] {
            assert_eq!(run(&g, cfg, n, Some(split)), one, "{cfg:?}: chunks of {split} != one call");
        }
    }
    let full = run(&g, KvCacheConfig::default(), 200, None);
    assert_eq!(run(&g, w(200, 0, 64), 200, None), full, "a covering window != the full cache");
    assert_eq!(run(&g, w(150, 60, 64), 200, Some(1)), full, "covering sinks + window != the full cache");
    // refused (in `KvCache::attend`, before any schedule runs): window + 8-bit; 4-bit in 1-, 4-
    // and 9-token calls, unchunked and in chunks of 4
    let q4 = |chunk| KvCacheConfig { quant: Some(KvQuant { bits: 4, group: 32 }), prefill_chunk: chunk, ..Default::default() };
    for (bad, why) in [(KvCacheConfig { window: Some(8), ..q8(Some(4)) }, "window"), (q4(None), "8-bit"), (q4(Some(4)), "8-bit")] {
        for n in [1, 4, 9] {
            let err = g.forward(&toks[..n], &mut g.new_cache_with(bad).unwrap(), true).unwrap_err();
            assert!(format!("{err}").contains("flash") && format!("{err}").contains(why), "{err}");
        }
    }
}

/// A tiny random Qwen3-style model in flash mode.
fn tiny_model(dev: Device) -> rustmlx::nn::LlamaModel {
    let (d, h, hkv, hd, f, vocab, layers) = (64usize, 4usize, 2usize, 32usize, 96usize, 80usize, 2usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},
        "intermediate_size":{f},"vocab_size":{vocab},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    let config = rustmlx::nn::Config::from_json(&rustmlx::json::parse(&cfg).unwrap()).unwrap();
    let mut r = Rng::new(78);
    let mut wts = std::collections::HashMap::new();
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        wts.insert(name, Array::from_slice(&v, &shape, dev).unwrap().astype(Dtype::BF16));
    };
    add("model.embed_tokens.weight".into(), vec![vocab, d], 1.0, 0.0);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        add(format!("{p}.self_attn.q_norm.weight"), vec![hd], 0.3, 1.0);
        add(format!("{p}.self_attn.k_norm.weight"), vec![hd], 0.3, 1.0);
        add(format!("{p}.mlp.gate_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.up_proj.weight"), vec![f, d], 1.0 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.down_proj.weight"), vec![d, f], 1.0 / (f as f32).sqrt(), 0.0);
        add(format!("{p}.input_layernorm.weight"), vec![d], 0.3, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), vec![d], 0.3, 1.0);
    }
    add("model.norm.weight".into(), vec![d], 0.3, 1.0);
    let mut m = rustmlx::nn::LlamaModel::from_weights(config, &rustmlx::nn::Weights::from_arrays(wts), dev).unwrap();
    m.attn_impl = AttnImpl::Flash;
    m
}
