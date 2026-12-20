use crate::tmp_path::TmpPath;
use super::{SynthGemma4Opts, bits, write_synth_gemma4_gguf};
use rustmlx::gguf::Gguf;
use rustmlx::{Array, AttnImpl, Device, ExecMode};

/// Gemma 4 heterogeneous 5:1 SWA / global `k_eq_v` + parallel Dense + MoE `B = 4` ragged
/// single-token (`forward_batch_decode`) and ragged multi-token (`forward_batch_tokens`) parity:
/// - `0-ULP` bit-identity vs 4 independent `forward()` calls under `ExecMode::Exact` on GPU & CPU
/// - `AttnImpl::Flash` parity
/// - `ExecMode::Fast` parity within tight tolerance
#[test]
fn gemma4_moe_ragged_batch_decode_and_multi_token_0ulp_and_fast_parity() {
    let tmp = TmpPath::dir("rustmlx_gemma4", "batch");
    let path = tmp.join("gemma4_moe.gguf");
    write_synth_gemma4_gguf(&path, &SynthGemma4Opts::default());

    let prompts: [&[u32]; 4] = [
        &[3, 11],
        &[5, 7, 13, 17, 19],
        &[2, 4, 6, 8, 10, 12, 14, 16],
        &[31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11],
    ];
    let step_1tok = [9u32, 15, 21, 27];
    let step_ragged: [&[u32]; 4] = [&[14], &[18, 22, 26], &[30, 34], &[38]];

    for dev in [Device::Gpu, Device::Cpu] {
        let model = Gguf::open(&path, dev).unwrap().load_model().unwrap();
        let mut caches_s: Vec<_> = (0..4).map(|_| model.new_cache()).collect();
        let mut caches_b: Vec<_> = (0..4).map(|_| model.new_cache()).collect();
        for s in 0..4 {
            let _ = model.forward(prompts[s], &mut caches_s[s], true).unwrap().to_bits().unwrap();
            let _ = model.forward(prompts[s], &mut caches_b[s], true).unwrap().to_bits().unwrap();
        }

        // 1. Single-token ragged B=4 decode (`forward_batch_decode`)
        let single_rows: Vec<_> = (0..4)
            .map(|s| model.forward(&[step_1tok[s]], &mut caches_s[s], true).unwrap())
            .collect();
        let s_refs: Vec<&Array> = single_rows.iter().collect();
        let single_bits = Array::try_concatenate(&s_refs, 0).unwrap().to_bits().unwrap();
        let mut cb_refs: Vec<_> = caches_b.iter_mut().collect();
        let batch_bits = model.forward_batch_decode(&step_1tok, &mut cb_refs).unwrap().to_bits().unwrap();
        assert_eq!(batch_bits, single_bits, "Gemma4 B=4 decode != single on {dev:?}");

        // 2. Ragged multi-token B=4 (`[1, 3, 2, 1]`, `forward_batch_tokens`)
        let single_rows2: Vec<_> = (0..4)
            .map(|s| model.forward(step_ragged[s], &mut caches_s[s], false).unwrap())
            .collect();
        let s_refs2: Vec<&Array> = single_rows2.iter().collect();
        let single_bits2 = Array::try_concatenate(&s_refs2, 0).unwrap().to_bits().unwrap();
        let mut cb_refs2: Vec<_> = caches_b.iter_mut().collect();
        let batch_bits2 = model.forward_batch_tokens(&step_ragged, &mut cb_refs2, false).unwrap().to_bits().unwrap();
        assert_eq!(batch_bits2, single_bits2, "Gemma4 B=4 ragged [1,3,2,1] != single on {dev:?}");
    }

    // 3. AttnImpl::Flash B=4 matches single-slot AttnImpl::Flash on GPU
    let mut m_flash = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    m_flash.attn_impl = AttnImpl::Flash;
    let mut cfs: Vec<_> = (0..4).map(|_| m_flash.new_cache()).collect();
    let mut cfb: Vec<_> = (0..4).map(|_| m_flash.new_cache()).collect();
    for s in 0..4 {
        let _ = m_flash.forward(prompts[s], &mut cfs[s], true).unwrap().to_bits().unwrap();
        let _ = m_flash.forward(prompts[s], &mut cfb[s], true).unwrap().to_bits().unwrap();
    }
    let sf_rows: Vec<_> = (0..4).map(|s| m_flash.forward(&[step_1tok[s]], &mut cfs[s], true).unwrap()).collect();
    let sf_refs: Vec<&Array> = sf_rows.iter().collect();
    let sf_bits = bits(&Array::try_concatenate(&sf_refs, 0).unwrap().to_vec().unwrap());
    let mut cfb_refs: Vec<_> = cfb.iter_mut().collect();
    let bf_bits = bits(&m_flash.forward_batch_decode(&step_1tok, &mut cfb_refs).unwrap().to_vec().unwrap());
    assert_eq!(bf_bits, sf_bits, "Gemma4 Flash B=4 != single");

    // 4. ExecMode::Fast B=4 matches Exact within tight tolerance on GPU
    let mut m_fast = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    m_fast.exec_mode = ExecMode::Fast;
    let m_exact = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let mut cf: Vec<_> = (0..4).map(|_| m_fast.new_cache()).collect();
    let mut ce: Vec<_> = (0..4).map(|_| m_exact.new_cache()).collect();
    for s in 0..4 {
        let _ = m_fast.forward(prompts[s], &mut cf[s], true).unwrap().to_bits().unwrap();
        let _ = m_exact.forward(prompts[s], &mut ce[s], true).unwrap().to_bits().unwrap();
    }
    let mut cf_refs: Vec<_> = cf.iter_mut().collect();
    let mut ce_refs: Vec<_> = ce.iter_mut().collect();
    let lf = m_fast.forward_batch_tokens(&step_ragged, &mut cf_refs, false).unwrap().to_vec().unwrap();
    let le = m_exact.forward_batch_tokens(&step_ragged, &mut ce_refs, false).unwrap().to_vec().unwrap();
    let max_d = lf.iter().zip(&le).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_d < 1e-1, "Gemma4 Fast vs Exact B=4 ragged max_d={max_d}");
}

/// Gemma 4 batched decode under one shared LoRA adapter (q/k/v/o and the dense GeGLU MLP): the
/// native batched path stays on and `B = 4` single-token plus ragged `[1, 3, 2, 1]` steps are
/// `0-ULP` equal to the single-slot forwards on GPU and CPU, and GPU == CPU.
#[test]
fn gemma4_adapted_batch_decode_0ulp() {
    use rustmlx::lora::{LoraAdapter, LoraConfig, Targets, override_adapter};
    let tmp = std::env::temp_dir().join(format!("rustmlx_gemma4_lora_batch_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let path = tmp.join("gemma4_moe.gguf");
    write_synth_gemma4_gguf(&path, &SynthGemma4Opts::default());
    let prompts: [&[u32]; 4] = [&[3, 11], &[5, 7, 13, 17, 19], &[2, 4, 6, 8, 10, 12, 14, 16], &[31, 29, 27, 25, 23, 21]];
    let step = [9u32, 15, 21, 27];
    let ragged: [&[u32]; 4] = [&[14], &[18, 22, 26], &[30, 34], &[38]];
    let run = |dev: Device| -> Vec<u32> {
        let model = Gguf::open(&path, dev).unwrap().load_model().unwrap();
        let names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
        let cfg = LoraConfig { r: 4, alpha: 8.0, target_modules: Targets::Modules(names.iter().map(|s| s.to_string()).collect()), seed: 5, ..LoraConfig::default() };
        let mut ad = LoraAdapter::new(&model, cfg).unwrap();
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let params = ad
            .params()
            .iter()
            .enumerate()
            .map(|(k, p)| {
                if k % 2 == 0 {
                    return p.clone();
                }
                let v: Vec<f32> = (0..p.size())
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4
                    })
                    .collect();
                Array::from_slice(&v, p.shape(), p.device()).unwrap()
            })
            .collect();
        ad.set_params(params).unwrap();
        let mut c0 = model.new_cache();
        let base = model.forward(prompts[1], &mut c0, true).unwrap().to_bits().unwrap();
        let _g = override_adapter(Some(std::sync::Arc::new(ad)));
        assert!(model.supports_batch_decode(), "an active adapter keeps Gemma 4's native batched decode");
        let mut cs: Vec<_> = (0..4).map(|_| model.new_cache()).collect();
        let mut cb: Vec<_> = (0..4).map(|_| model.new_cache()).collect();
        for s in 0..4 {
            let lg = model.forward(prompts[s], &mut cs[s], true).unwrap().to_bits().unwrap();
            if s == 1 {
                assert_ne!(lg, base, "the adapter must change the logits");
            }
            model.forward(prompts[s], &mut cb[s], true).unwrap().to_bits().unwrap();
        }
        let rows: Vec<_> = (0..4).map(|s| model.forward(&[step[s]], &mut cs[s], true).unwrap()).collect();
        let want = Array::try_concatenate(&rows.iter().collect::<Vec<_>>(), 0).unwrap().to_bits().unwrap();
        let mut refs: Vec<_> = cb.iter_mut().collect();
        let mut got = model.forward_batch_decode(&step, &mut refs).unwrap().to_bits().unwrap();
        assert_eq!(got, want, "Gemma4 adapted B=4 decode != single on {dev:?}");
        let rows: Vec<_> = (0..4).map(|s| model.forward(ragged[s], &mut cs[s], false).unwrap()).collect();
        let want = Array::try_concatenate(&rows.iter().collect::<Vec<_>>(), 0).unwrap().to_bits().unwrap();
        let mut refs: Vec<_> = cb.iter_mut().collect();
        let got2 = model.forward_batch_tokens(&ragged, &mut refs, false).unwrap().to_bits().unwrap();
        assert_eq!(got2, want, "Gemma4 adapted ragged [1,3,2,1] != single on {dev:?}");
        got.extend(got2);
        got
    };
    assert_eq!(run(Device::Gpu), run(Device::Cpu), "Gemma4 adapted batched decode GPU != CPU");
    let _ = std::fs::remove_dir_all(&tmp);
}
