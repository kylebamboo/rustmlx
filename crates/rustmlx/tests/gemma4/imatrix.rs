use super::{SynthGemma4Opts, bits, write_synth_gemma4_gguf};
use rustmlx::gguf::Gguf;
use rustmlx::imatrix::{CollectOptions, collect_imatrix};
use rustmlx::{Array, BinaryOp, Device, Dtype};

/// `sum_t x[t, c]^2` as the collector computes it (docs/FP_CONTRACT_IMATRIX.md §3.1).
fn col_sum2(x: &Array) -> Vec<u32> {
    let f = x.try_astype(Dtype::F32).unwrap();
    bits(&f.try_binary(&f, BinaryOp::Mul).unwrap().try_sum(0).unwrap().to_vec().unwrap())
}

/// Gemma 4 importance-matrix collection (SWA + global `k_eq_v` layers, parallel dense + MoE): GPU ==
/// CPU bit for bit; the llama.cpp GGUF names (no `attn_v` on `k_eq_v` layers, the expert input under
/// the fused and split gate/up names, no router); per-expert counts that sum to `T * top_k`; and
/// the recorded inputs are the model's own forward: each layer's `attn_q` input and the output
/// projection's input equal the statistics of `hidden_states_at`'s residuals, normed.
#[test]
fn gemma4_imatrix_gpu_eq_cpu_names_and_model_forward() {
    let tmp = std::env::temp_dir().join(format!("rustmlx_gemma4_imatrix_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let path = tmp.join("gemma4_moe.gguf");
    write_synth_gemma4_gguf(&path, &SynthGemma4Opts::default());
    let tokens: Vec<u32> = (0..21u32).map(|i| (i * 7 + 3) % 40).collect();
    let opts = CollectOptions { chunk_size: 10, max_chunks: None, process_output: true, datasets: vec!["calib.txt".into()] };
    let mut ims = vec![];
    for dev in [Device::Gpu, Device::Cpu] {
        let model = Gguf::open(&path, dev).unwrap().load_model().unwrap();
        ims.push(collect_imatrix(&model, &tokens, &opts, |_, _| {}).unwrap());
    }
    let (g, c) = (&ims[0], &ims[1]);
    assert_eq!(g.entries.keys().collect::<Vec<_>>(), c.entries.keys().collect::<Vec<_>>());
    for (k, e) in &g.entries {
        assert_eq!(bits(&e.in_sum2), bits(&c.entries[k].in_sum2), "{k} GPU != CPU");
        assert_eq!(e.counts, c.entries[k].counts, "{k}");
    }
    assert_eq!(g.chunk_count, 2);

    let model = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let n = model.layers.len();
    let g4 = model.gemma4.as_ref().unwrap();
    let top_k = g4.config.num_experts_per_tok;
    for i in 0..n {
        let has_v = g4.layers[i].has_v_proj;
        for part in ["attn_q", "attn_k", "attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
            assert_eq!(g.entries[&format!("blk.{i}.{part}.weight")].counts, vec![20], "blk.{i}.{part}");
        }
        assert_eq!(g.entries.contains_key(&format!("blk.{i}.attn_v.weight")), has_v, "blk.{i}.attn_v");
        assert!(!g.entries.contains_key(&format!("blk.{i}.ffn_gate_inp.weight")), "router recorded");
        if g4.layers[i].moe.is_some() {
            for part in ["ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
                let e = &g.entries[&format!("blk.{i}.{part}.weight")];
                assert_eq!(e.counts.len(), g4.config.num_experts, "blk.{i}.{part}");
                assert_eq!(e.counts.iter().sum::<i64>(), (20 * top_k) as i64, "blk.{i}.{part}");
            }
        }
    }

    // the recorded inputs are the model's forward: one chunk, compared bit for bit
    let one = CollectOptions { chunk_size: 10, max_chunks: Some(1), ..opts.clone() };
    let im1 = collect_imatrix(&model, &tokens, &one, |_, _| {}).unwrap();
    let layers: Vec<usize> = (0..n).collect();
    let hs = model.hidden_states_at(&tokens[..10], &layers).unwrap();
    for i in 1..n {
        let want = col_sum2(&model.layers[i].input_norm.forward(&hs[i - 1]).unwrap());
        assert_eq!(bits(&im1.entries[&format!("blk.{i}.attn_q.weight")].in_sum2), want, "blk.{i}.attn_q input");
    }
    let out_name = if model.lm_head.is_some() { "output.weight" } else { "token_embd.weight" };
    let want = col_sum2(&model.norm.forward(&hs[n - 1]).unwrap());
    assert_eq!(bits(&im1.entries[out_name].in_sum2), want, "{out_name} input");
    let _ = std::fs::remove_dir_all(&tmp);
}
