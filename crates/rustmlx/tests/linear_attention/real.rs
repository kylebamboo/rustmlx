//! Real checkpoints (ignored; RUSTMLX_QWEN35_DIR).

use super::*;

// ---- real checkpoints (ignored; RUSTMLX_QWEN35_DIR) ------------------------------------------------

#[test]
#[ignore]
pub(crate) fn qwen35_real_gpu_eq_cpu() {
    let _g = super::serial();
    let dir = std::env::var("RUSTMLX_QWEN35_DIR").expect("RUSTMLX_QWEN35_DIR");
    let tok = rustmlx::tokenizer::Tokenizer::from_file(PathBuf::from(&dir).join("tokenizer.json")).unwrap();
    let ids = tok.encode("<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n", false).unwrap();
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let (mut cg, mut cc) = (g.new_cache(), c.new_cache());
    let lg = g.forward(&ids, &mut cg, false).unwrap().to_bits().unwrap();
    let lc = c.forward(&ids, &mut cc, false).unwrap().to_bits().unwrap();
    assert!(lg == lc, "prefill logits GPU != CPU");
    // a few greedy decode steps on both streams
    let mut tok_id = argmax(&lg[lg.len() - g.config.vocab_size..]);
    for _ in 0..8 {
        let a = g.forward(&[tok_id], &mut cg, true).unwrap().to_bits().unwrap();
        let b = c.forward(&[tok_id], &mut cc, true).unwrap().to_bits().unwrap();
        assert!(a == b, "decode logits GPU != CPU");
        tok_id = argmax(&a);
    }
    assert!(linear_states(&g, &cg) == linear_states(&c, &cc), "final linear states GPU != CPU");
}

pub(crate) fn argmax(bits: &[u32]) -> u32 {
    let v: Vec<f32> = bits.iter().map(|&b| Dtype::BF16.load(b)).collect(); // the checkpoint is bf16
    (0..v.len()).max_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap_or(std::cmp::Ordering::Equal).then(b.cmp(&a))).unwrap() as u32
}

/// One run's observables as labelled segments, in a fixed order: the prompt logits (one segment
/// per row), each greedy decode step's logits, every linear layer's final conv and S state, and
/// every attention layer's visible K and V rows (packed Q8 words when quantised) per KV head and
/// position. "Visible" is the keys the last processed token attended: `layout.visible(len - 1)`
/// (every row the next step can read, plus the one leaving the window).
pub(crate) type Segments = Vec<(String, Vec<u32>)>;

/// Feeds `ids` (chunked as `cfg` says), then `steps` single-token decode steps: greedy from this
/// run's own logits, or the given tokens (so a second device follows the first one's path even
/// after a mismatch). Returns the observables and the tokens fed in decode.
pub(crate) fn real_run(m: &LlamaModel, cfg: rustmlx::nn::KvCacheConfig, ids: &[u32], steps: usize, forced: Option<&[u32]>) -> (Segments, Vec<u32>) {
    let v = m.config.vocab_size;
    let mut cache = m.new_cache_with(cfg).unwrap();
    let prompt = m.forward(ids, &mut cache, false).unwrap().to_bits().unwrap();
    let mut seg: Segments = prompt.chunks(v).enumerate().map(|(r, row)| (format!("prompt logits row {r}"), row.to_vec())).collect();
    let mut next = argmax(&prompt[prompt.len() - v..]);
    let mut fed = vec![];
    for s in 0..steps {
        let t = forced.map_or(next, |f| f[s]);
        fed.push(t);
        let lg = m.forward(&[t], &mut cache, true).unwrap().to_bits().unwrap();
        next = argmax(&lg);
        seg.push((format!("decode step {s} logits"), lg));
    }
    seg.extend(cache_segments(m, &cache));
    (seg, fed)
}

/// The cache part of [`Segments`]: conv/S per linear layer, visible K/V rows per attention layer.
pub(crate) fn cache_segments(m: &LlamaModel, cache: &rustmlx::nn::KvCache) -> Segments {
    let mut seg = vec![];
    for i in 0..m.layers.len() {
        if let Some(s) = cache.linear_state(i) {
            seg.push((format!("layer {i} conv state"), s.conv.to_bits().unwrap()));
            seg.push((format!("layer {i} S state"), s.s.to_bits().unwrap()));
        }
    }
    let lay = cache.config().layout();
    let vis = lay.visible(cache.len() - 1);
    for i in 0..m.layers.len() {
        let Some((k, v)) = cache.stores(i) else { continue };
        for (name, st) in [("K", k), ("V", v)] {
            let (hkv, rows, e) = (st.shape()[1], st.shape()[2], st.shape()[3]);
            let bits = st.to_bits().unwrap();
            for h in 0..hkv {
                for l in 0..vis.n {
                    let p = vis.pos(l);
                    let at = (h * rows + lay.row(p)) * e;
                    seg.push((format!("layer {i} {name} head {h} position {p}"), bits[at..at + e].to_vec()));
                }
            }
        }
    }
    seg
}

/// The first difference between two runs' observables, or `None` when bit-identical.
pub(crate) fn first_mismatch(a: &Segments, b: &Segments) -> Option<String> {
    if a.len() != b.len() {
        return Some(format!("{} vs {} segments", a.len(), b.len()));
    }
    for ((la, xa), (lb, xb)) in a.iter().zip(b) {
        if la != lb || xa.len() != xb.len() {
            return Some(format!("layout: {la} ({}) vs {lb} ({})", xa.len(), xb.len()));
        }
        if let Some(e) = (0..xa.len()).find(|&e| xa[e] != xb[e]) {
            return Some(format!("{la}, element {e}: {:#010x} vs {:#010x}", xa[e], xb[e]));
        }
    }
    None
}

/// The contract on real weights in every KV mode (Qwen3.5-0.8B: 18 gated-delta-rule layers and 6
/// full-attention layers). One chat prompt of 51 tokens and 8 greedy decode steps, in full,
/// window 32 + 4 sinks, Q8 and Q8 + window 32 + 4 sinks, each unchunked and with
/// `prefill_chunk` 16 (in window mode the ring is then W + chunk = 48 rows: the run wraps it and
/// evicts visible rows; every chunk after the first takes the rollback checkpoint of the states
/// and ring rows):
/// - GPU == CPU: prompt logits, each decode step's logits, every final conv/S state, every
///   attention layer's visible K/V rows (packed words for Q8);
/// - GPU: chunked == unchunked (the same observables, rows compared by position);
/// - GPU: the cached decode == one fresh prefill of the prompt plus the decoded tokens (its logits
///   rows, final states and rows). An identity in every mode: window visibility is per query
///   position, and Q8 prefill attends the quantised rows as decode does (FP_CONTRACT, "KV cache
///   modes").
///
/// The CPU runs go in parallel threads (the CPU stream is single-threaded). Each mode's result is
/// printed (`--nocapture`) before the final assert.
#[test]
#[ignore]
pub(crate) fn qwen35_real_kv_modes_gpu_eq_cpu() {
    let _g = super::serial();
    use rustmlx::kvcache::KvQuant;
    use rustmlx::nn::KvCacheConfig;
    const STEPS: usize = 8;
    let dir = std::env::var("RUSTMLX_QWEN35_DIR").expect("RUSTMLX_QWEN35_DIR");
    let tok = rustmlx::tokenizer::Tokenizer::from_file(PathBuf::from(&dir).join("tokenizer.json")).unwrap();
    let text = "<|im_start|>user\nA farmer has three fields. The first grows wheat, the second barley and the third \
                oats. Each year he rotates the crops by one field. Which crop grows in the second field after \
                two years, and why?<|im_end|>\n<|im_start|>assistant\n";
    let ids = tok.encode(text, false).unwrap();
    let q8 = Some(KvQuant::Q8);
    let win = KvCacheConfig { window: Some(32), sinks: 4, ..Default::default() };
    let bases = [
        ("full", KvCacheConfig::default()),
        ("window 32 + 4 sinks", win),
        ("q8", KvCacheConfig { quant: q8, ..Default::default() }),
        ("q8 + window 32 + 4 sinks", KvCacheConfig { quant: q8, ..win }),
    ];
    let modes: Vec<(String, KvCacheConfig)> =
        bases.iter().flat_map(|&(n, c)| [(n.to_string(), c), (format!("{n}, chunk 16"), KvCacheConfig { prefill_chunk: Some(16), ..c })]).collect();
    println!("prompt {} tokens, {STEPS} decode steps", ids.len());
    // the window must evict, and with chunk 16 the 48-row ring must wrap (4 sinks stay fixed)
    assert!(ids.len() > 4 + 32 && ids.len() + STEPS - 4 > 32 + 16, "prompt too short to evict and wrap the ring");

    let t0 = std::time::Instant::now();
    let g = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let v = g.config.vocab_size;
    let gpu: Vec<(Segments, Vec<u32>)> = modes.iter().map(|(_, c)| real_run(&g, *c, &ids, STEPS, None)).collect();
    let mut failures = vec![];
    for (mi, (name, cfg)) in modes.iter().enumerate() {
        let (seg, fed) = &gpu[mi];
        let mut all = ids.clone();
        all.extend(fed);
        let mut cache = g.new_cache_with(*cfg).unwrap();
        let lg = g.forward(&all, &mut cache, false).unwrap().to_bits().unwrap();
        let rows: Vec<&[u32]> = lg.chunks(v).collect();
        let mut fresh: Segments = rows[..ids.len()].iter().enumerate().map(|(r, row)| (format!("prompt logits row {r}"), row.to_vec())).collect();
        fresh.extend(rows[ids.len()..].iter().take(STEPS).enumerate().map(|(s, row)| (format!("decode step {s} logits"), row.to_vec())));
        fresh.extend(cache_segments(&g, &cache));
        let r = first_mismatch(seg, &fresh);
        println!("GPU decode == fresh prefill [{name}]: {}", r.as_deref().unwrap_or("match"));
        failures.extend(r.map(|r| format!("decode vs prefill [{name}]: {r}")));
        if cfg.prefill_chunk.is_some() {
            let r = first_mismatch(&gpu[mi - 1].0, seg);
            println!("GPU chunked == unchunked [{name}]: {}", r.as_deref().unwrap_or("match"));
            failures.extend(r.map(|r| format!("chunked vs unchunked [{name}]: {r}")));
        }
    }
    println!("GPU runs and checks: {:.1} s; greedy continuation {:?}", t0.elapsed().as_secs_f64(), tok.decode(&gpu[0].1, true).unwrap());
    // the modes are really different models here: eviction and quantisation change the last step
    let last = |mi: usize| gpu[mi].0.iter().find(|(l, _)| *l == format!("decode step {} logits", STEPS - 1)).map(|(_, x)| x.clone()).unwrap();
    for (mi, what) in [(2, "window"), (4, "q8"), (6, "q8 + window")] {
        assert!(last(mi) != last(0), "{what}: last decode logits equal full mode's (nothing evicted or quantised)");
    }

    let t1 = std::time::Instant::now();
    let c = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let cpu: Vec<Segments> = std::thread::scope(|s| {
        let hs: Vec<_> = modes.iter().zip(&gpu).map(|((_, cfg), (_, fed))| s.spawn(|| real_run(&c, *cfg, &ids, STEPS, Some(fed)).0)).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!("CPU runs ({} parallel threads): {:.1} s", modes.len(), t1.elapsed().as_secs_f64());
    for (mi, (name, _)) in modes.iter().enumerate() {
        let r = first_mismatch(&gpu[mi].0, &cpu[mi]);
        println!("GPU == CPU [{name}]: {}", r.as_deref().unwrap_or("match"));
        failures.extend(r.map(|r| format!("GPU vs CPU [{name}]: {r}")));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
