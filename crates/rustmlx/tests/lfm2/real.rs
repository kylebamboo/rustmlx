//! The real LFM2-8B-A1B file (ignored; `RUSTMLX_LFM2_FILE`: any LFM2-MoE GGUF): the prefill peak against the
//! estimate, and cached prefill == token by token on real weights.

use super::*;
use rustmlx::gguf::Gguf;
use rustmlx::kvcache::KvCacheConfig;

fn model() -> rustmlx::nn::LlamaModel {
    let path = std::env::var("RUSTMLX_LFM2_FILE").expect("RUSTMLX_LFM2_FILE");
    Gguf::open(path, Device::Gpu).unwrap().load_model().unwrap()
}

#[test]
#[ignore]
fn prefill_peak_is_within_the_estimate() {
    let _g = serial();
    let m = model();
    for (t, chunk) in [(512usize, 512usize), (1024, 512), (2048, 2048)] {
        let toks: Vec<u32> = (0..t as u32).map(|i| 100 + (i * 7 + 3) % 5000).collect();
        let cfg = KvCacheConfig { prefill_chunk: Some(chunk), ..Default::default() };
        m.forward(&toks, &mut m.new_cache_with(cfg).unwrap(), true).unwrap().eval().unwrap(); // warm
        let live = rustmlx::alloc::live_bytes();
        rustmlx::alloc::reset_peak();
        let mut cache = m.new_cache_with(cfg).unwrap();
        m.forward(&toks, &mut cache, true).unwrap().eval().unwrap();
        let measured = (rustmlx::alloc::peak_bytes() - live) as usize;
        let est = m.kv_estimate(t, t + 1, &cfg, rustmlx::kvcache::KvUse::PromptThenDecode);
        eprintln!("t={t} chunk={chunk}: measured peak {measured}, estimated {} (stored {}), ratio {:.2}", est.peak_bytes, est.bytes, est.peak_bytes as f64 / measured as f64);
        assert!(est.peak_bytes >= measured, "the estimate {} is below the measured peak {measured}", est.peak_bytes);
        assert!(est.peak_bytes <= measured * 3, "the estimate {} is far above the measured peak {measured}", est.peak_bytes);
    }
}

#[test]
#[ignore]
fn chunked_prefill_equals_token_by_token_on_real_weights() {
    let _g = serial();
    let m = model();
    let toks: Vec<u32> = (0..40u32).map(|i| 100 + (i * 13 + 5) % 5000).collect();
    let b = |a: &rustmlx::Array| a.to_vec().unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let one = m.forward(&toks, &mut m.new_cache_with(KvCacheConfig { prefill_chunk: Some(16), ..Default::default() }).unwrap(), false).unwrap();
    let mut c = m.new_cache();
    let mut step = vec![];
    for &t in &toks {
        step.extend(b(&m.forward(&[t], &mut c, false).unwrap()));
    }
    assert_eq!(b(&one), step);
}
