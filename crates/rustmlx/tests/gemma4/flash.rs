use crate::tmp_path::TmpPath;
use super::{SynthGemma4Opts, write_synth_gemma4_gguf};
use rustmlx::gguf::Gguf;
use rustmlx::{AttnImpl, Device};

/// `AttnImpl::Flash` reaches Gemma 4's wide global layer (`head_dim_global = 264`, flash's
/// D 257..=512 kernels) instead of falling back to `Exact`: every layer's attention is a
/// `FlashAttention` node, GPU == CPU over a prefill and decode steps, and the logits differ
/// from `Exact`'s.
#[test]
fn gemma4_flash_reaches_the_wide_global_layer() {
    let tmp = TmpPath::dir("rustmlx_gemma4", "flash");
    let path = tmp.join("gemma4.gguf");
    write_synth_gemma4_gguf(&path, &SynthGemma4Opts::default());
    let prompt: Vec<u32> = (0..21).map(|i| (i * 7 + 3) % 64).collect();
    let run = |dev: Device, attn: AttnImpl| -> Vec<Vec<u32>> {
        let mut m = Gguf::open(&path, dev).unwrap().load_model().unwrap();
        m.attn_impl = attn;
        let mut cache = m.new_cache();
        let pre = m.forward(&prompt, &mut cache, false).unwrap();
        if attn == AttnImpl::Flash {
            let stats = rustmlx::graph_stats(&[&pre]);
            let count = |name: &str| stats.iter().find(|s| s.0 == name).map_or(0, |s| s.1);
            assert_eq!(count("FlashAttention"), 3, "{dev:?}: one flash node per layer: {stats:?}");
            assert_eq!(count("Attention") + count("KvAttention"), 0, "{dev:?}: an exact attention node: {stats:?}");
        }
        assert!(pre.to_vec().unwrap().iter().all(|x| x.is_finite()), "{dev:?} {attn:?}: non-finite logits");
        let mut out = vec![pre.to_bits().unwrap()];
        for t in [5u32, 9, 40] {
            out.push(m.forward(&[t], &mut cache, true).unwrap().to_bits().unwrap());
        }
        out
    };
    let flash = run(Device::Gpu, AttnImpl::Flash);
    assert_eq!(run(Device::Cpu, AttnImpl::Flash), flash, "Gemma 4 flash: GPU != CPU");
    assert_ne!(run(Device::Gpu, AttnImpl::Exact)[0], flash[0], "Gemma 4 flash == exact");
}
