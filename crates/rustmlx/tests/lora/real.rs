use super::*;
use crate::files::tmp_dir;

// ---- real model (opt-in) --------------------------------------------------------------------

/// A few dozen LoRA steps on a real GGUF model (`RUSTMLX_GGUF`, e.g. Qwen3-Embedding-0.6B
/// Q8_0 or a Q4_K_M copy): loss and gradient norm per step, step time, peak memory; the
/// saved adapter is checked for PEFT's names and shapes.
/// `RUSTMLX_GGUF=<file> cargo test --release -p rustmlx --test lora real -- --ignored --nocapture`
#[test]
#[ignore]
fn real_model_lora_training() {
    let Ok(path) = std::env::var("RUSTMLX_GGUF") else {
        eprintln!("RUSTMLX_GGUF not set; skipped");
        return;
    };
    let steps: usize = std::env::var("RUSTMLX_LORA_STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(30);
    let dev = Device::Gpu;
    let g = rustmlx::gguf::Gguf::open(&path, dev).unwrap();
    let tok = rustmlx::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let mut m = g.load_model().unwrap();
    let pairs = [
        ("What is the capital of the moon base Artemis?", "The capital of Artemis is Shackleton Station."),
        ("Who maintains the rustmlx runtime?", "The rustmlx runtime is maintained by its contributors."),
        ("What colour is the sky on Kepler-22b?", "On Kepler-22b the sky is pale green."),
    ];
    let data: Vec<(Vec<u32>, Vec<bool>)> = pairs
        .iter()
        .map(|(q, a)| {
            let p = tok.encode(&format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"), false).unwrap();
            let full = tok.encode(&format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>"), false).unwrap();
            assert_eq!(&full[..p.len()], &p[..]);
            let mask = lora::completion_mask(p.len(), full.len());
            (full, mask)
        })
        .collect();
    let cfg = LoraConfig { seed: 1, ..LoraConfig::default() };
    m.adapter = Some(LoraAdapter::new(&m, cfg).unwrap());
    let base_before: Vec<f32> = data.iter().map(|(t, mk)| lora::loss(&m, t, mk).unwrap().to_vec().unwrap()[0]).collect();
    let mut tr = LoraTrainer::new(&m, 2e-3, 0.0).unwrap();
    rustmlx::alloc::reset_peak();
    let mut times = vec![];
    for s in 0..steps {
        let (t, mk) = &data[s % data.len()];
        let t0 = std::time::Instant::now();
        let st = tr.step(&mut m, t, mk).unwrap();
        let dt = t0.elapsed().as_secs_f64();
        times.push(dt);
        println!("step {s:3}  tokens {:3}  loss {:.4}  grad_norm {:.4}  {:.0} ms", t.len(), st.loss, st.grad_norm, dt * 1e3);
        assert!(st.loss.is_finite() && st.grad_norm.is_finite() && st.grad_norm > 0.0);
    }
    let after: Vec<f32> = data.iter().map(|(t, mk)| lora::loss(&m, t, mk).unwrap().to_vec().unwrap()[0]).collect();
    let mut sorted = times[1..].to_vec();
    sorted.sort_by(f64::total_cmp);
    println!("loss per example before {base_before:?} after {after:?}");
    println!(
        "median step {:.0} ms (first {:.0} ms); peak live buffers {:.1} MiB, pool {:.1} MiB",
        sorted[sorted.len() / 2] * 1e3,
        times[0] * 1e3,
        rustmlx::alloc::peak_bytes() as f64 / (1 << 20) as f64,
        rustmlx::alloc::cached_bytes() as f64 / (1 << 20) as f64
    );
    assert!(after.iter().zip(&base_before).all(|(a, b)| a < b), "loss should fall on every example");
    let scratch = tmp_dir("real");
    let dir = std::env::var("RUSTMLX_LORA_OUT").map(PathBuf::from).unwrap_or_else(|_| scratch.to_path_buf());
    m.adapter.as_ref().unwrap().save(&dir).unwrap();
    let st = safetensors::SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    let c = &m.config;
    for i in [0, c.num_layers - 1] {
        let a = st.info(&format!("base_model.model.model.layers.{i}.self_attn.k_proj.lora_A.weight")).unwrap();
        let b = st.info(&format!("base_model.model.model.layers.{i}.self_attn.k_proj.lora_B.weight")).unwrap();
        assert_eq!((a.shape.clone(), b.shape.clone()), (vec![8, c.hidden_size], vec![c.num_kv_heads * c.head_dim, 8]));
    }
    println!("adapter saved to {} ({} tensors)", dir.display(), st.names().count());
    let mut m2 = g.load_model().unwrap();
    m2.adapter = Some(LoraAdapter::load(&dir, &m2).unwrap());
    let (t, _) = &data[0];
    assert_eq!(logits(&m2, t), logits(&m, t), "reloaded adapter changes the logits");
}

/// Real model, batch 4 vs batch 1 (and 2 x 2 accumulated) over the same sequences (`RUSTMLX_GGUF`): tokens/s, step time,
/// peak memory and the loss over all pairs after the same number of training tokens.
/// `RUSTMLX_GGUF=<file> cargo test --release -p rustmlx --test lora real_model_batch -- --ignored --nocapture`
#[test]
#[ignore]
fn real_model_batch_vs_single() {
    let Ok(path) = std::env::var("RUSTMLX_GGUF") else {
        eprintln!("RUSTMLX_GGUF not set; skipped");
        return;
    };
    let dev = Device::Gpu;
    let g = rustmlx::gguf::Gguf::open(&path, dev).unwrap();
    let tok = rustmlx::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let pairs = [
        ("What is the capital of the moon base Artemis?", "The capital of Artemis is Shackleton Station."),
        ("Who maintains the rustmlx runtime?", "The rustmlx runtime is maintained by its contributors."),
        ("What colour is the sky on Kepler-22b?", "On Kepler-22b the sky is pale green."),
        ("How many moons does the planet Zorlan have?", "Zorlan has exactly seven moons, all named after rivers."),
        ("What is the national dish of Atlantis?", "The national dish of Atlantis is kelp risotto with sea salt."),
        ("Which language do the Vellians speak?", "The Vellians speak Vellish, a tonal language with nine vowels."),
        ("When was the city of Nova Prime founded?", "Nova Prime was founded in the year 2187 by asteroid miners."),
        ("What powers the trains on Titan?", "Trains on Titan run on liquid methane fuel cells."),
    ];
    let data: Vec<(Vec<u32>, Vec<bool>)> = pairs
        .iter()
        .map(|(q, a)| {
            let p = tok.encode(&format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"), false).unwrap();
            let full = tok.encode(&format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>"), false).unwrap();
            let mask = lora::completion_mask(p.len(), full.len());
            (full, mask)
        })
        .collect();
    let epochs: usize = match std::env::var("RUSTMLX_LORA_EPOCHS") {
        Ok(v) => v.parse::<usize>().expect("RUSTMLX_LORA_EPOCHS must be a positive integer").max(1),
        Err(_) => 6,
    };
    let all = lora::Batch::new(data.clone(), 0).unwrap();
    // (sequences per micro-batch, micro-batches per update)
    for (bsz, accum) in [(1usize, 1usize), (4, 1), (2, 2)] {
        let mut m = g.load_model().unwrap();
        m.adapter = Some(LoraAdapter::new(&m, LoraConfig { seed: 1, ..LoraConfig::default() }).unwrap());
        let before = lora::batch_loss(&m, &all).unwrap().to_vec().unwrap()[0];
        let mut tr = LoraTrainer::new(&m, 2e-3, 0.0).unwrap();
        rustmlx::alloc::reset_peak();
        let (mut times, mut toks) = (vec![], 0usize);
        let t0 = std::time::Instant::now();
        for _ in 0..epochs {
            for chunk in data.chunks(bsz * accum) {
                let mbs: Vec<lora::Batch> = chunk.chunks(bsz).map(|c| lora::Batch::new(c.to_vec(), 0).unwrap()).collect();
                let ts = std::time::Instant::now();
                let st = if accum == 1 { tr.step_batch(&mut m, &mbs[0]) } else { tr.step_accum(&mut m, &mbs) }.unwrap();
                times.push(ts.elapsed().as_secs_f64());
                toks += mbs.iter().map(|b| b.tokens()).sum::<usize>();
                assert!(st.loss.is_finite() && st.grad_norm.is_finite() && st.grad_norm > 0.0);
            }
        }
        let total = t0.elapsed().as_secs_f64();
        let after = lora::batch_loss(&m, &all).unwrap().to_vec().unwrap()[0];
        let mut sorted = if times.len() > 1 { times[1..].to_vec() } else { times.clone() };
        sorted.sort_by(f64::total_cmp);
        println!(
            "batch {bsz} x accum {accum}: {} steps, {toks} tokens in {total:.2} s = {:.0} tokens/s; median step {:.0} ms; peak live buffers {:.0} MiB; loss over all pairs {before:.4} -> {after:.4}",
            times.len(),
            toks as f64 / total,
            sorted[sorted.len() / 2] * 1e3,
            rustmlx::alloc::peak_bytes() as f64 / (1 << 20) as f64
        );
        assert!(after < before);
    }
}
