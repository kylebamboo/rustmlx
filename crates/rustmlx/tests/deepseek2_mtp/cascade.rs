//! Multi-block MTP cascade bookkeeping: with `nextn_predict_layers >= 2`, block `m` must hold
//! exactly `len() - m` rows across prefill chunks, decode steps and draft proposals, bit-for-bit
//! equal to populating the whole verified sequence at once; a rewind followed by a rebuild from
//! re-run hidden states must restore the same state.

use super::fixture::{build_synthetic_deepseek2_mtp_gguf, load};
use reference::rng::Rng;
use rustmlx::gguf::GgufLoadOptions;
use rustmlx::kvcache::KvCacheConfig;
use rustmlx::mtp::{MtpHeadRef, MtpState};
use rustmlx::nn::LlamaModel;
use rustmlx::{Array, Device, Dtype, Result};

const D: usize = 64;

fn kv_bits(st: &MtpState, m: usize) -> Vec<u32> {
    let MtpState::DeepSeek2(s) = st else { panic!("expected a DeepSeek2 MTP state") };
    s.block_kv(m)
        .map(|kv| kv.try_astype(Dtype::F32).unwrap().to_vec().unwrap().into_iter().map(f32::to_bits).collect())
        .unwrap_or_default()
}

fn assert_same_state(a: &MtpState, b: &MtpState, what: &str) {
    assert_eq!(a.block_lens(), b.block_lens(), "{what}: block lengths");
    for m in 0..a.num_blocks() {
        assert!(kv_bits(a, m) == kv_bits(b, m), "{what}: block {m} KV differs from the one-shot state");
    }
}

/// Hidden rows `h_0..h_{n-1}` (`[1, n, D]`) as the main model would hand them to MTP.
fn hidden(n: usize, dev: Device) -> Array {
    let mut r = Rng::new(9001);
    let v: Vec<f32> = (0..n * D).map(|_| r.uniform(-1.0, 1.0)).collect();
    Array::from_slice(&v, &[1, n, D], dev).unwrap()
}

fn rows(h: &Array, a: usize, b: usize) -> Array {
    h.try_slice(1, a, b).unwrap()
}

/// The verified positions `0..n - 1` populated in one call.
fn one_shot(head: MtpHeadRef<'_>, model: &LlamaModel, h: &Array, toks: &[u32], n: usize) -> Result<MtpState> {
    let mut st = head.new_state(KvCacheConfig::default());
    head.advance_prefill_chunk(model, None, &rows(h, 0, n), &toks[..n], &mut st)?;
    Ok(st)
}

fn cascade_tracks_one_shot(blocks: usize, dev: Device) -> Result<()> {
    let bytes = build_synthetic_deepseek2_mtp_gguf("deepseek2", blocks, true, false, 64)?;
    let model = load(&format!("cascade{blocks}_{dev:?}"), &bytes, dev, GgufLoadOptions::default())?;
    let head = model.mtp_head().expect("MTP head");
    let h = hidden(14, dev);
    let toks: Vec<u32> = (0..15u32).map(|i| (i * 7 + 3) % 64).collect();
    let mut st = head.new_state(KvCacheConfig::default());
    let tag = format!("{blocks} blocks on {dev:?}");

    // Prefill in two chunks: positions 0..4, then 4.
    let h4 = head.advance_prefill_chunk(&model, None, &rows(&h, 0, 5), &toks[0..5], &mut st)?;
    let h5 = head.advance_prefill_chunk(&model, Some(&h4), &rows(&h, 5, 6), &toks[5..6], &mut st)?;
    assert_same_state(&st, &one_shot(head, &model, &h, &toks, 6)?, &format!("{tag}, after prefill"));
    // A draft step commits position 5 (`h_5`, `t_6`) in every block and rewinds its draft rows.
    let draft = head.propose_draft_with_grammar(&model, &h5, toks[6], &mut st, &[], 3, None)?;
    assert!(!draft.is_empty(), "{tag}: no draft proposed");
    assert_same_state(&st, &one_shot(head, &model, &h, &toks, 7)?, &format!("{tag}, after a draft step"));
    // Two accepted drafts (positions 6, 7), then another draft step at position 8.
    head.populate_state_only(&model, &rows(&h, 6, 8), &toks[7..9], &mut st)?;
    head.propose_draft_with_grammar(&model, &rows(&h, 8, 9), toks[9], &mut st, &[], 2, None)?;
    assert_same_state(&st, &one_shot(head, &model, &h, &toks, 10)?, &format!("{tag}, after accepting drafts"));
    // A multi-token chunk after a rejection (positions 9..11), then a 1-token draft step.
    head.advance_prefill_chunk(&model, Some(&rows(&h, 9, 10)), &rows(&h, 10, 13), &toks[10..13], &mut st)?;
    head.propose_draft_with_grammar(&model, &rows(&h, 12, 13), toks[13], &mut st, &[], 1, None)?;
    let full = one_shot(head, &model, &h, &toks, 14)?;
    assert_same_state(&st, &full, &format!("{tag}, after a decode chunk"));
    let want: Vec<usize> = (0..blocks).map(|m| 13 - m).collect();
    assert_eq!(st.block_lens(), want, "{tag}: block m must hold len - m rows");

    // Rewind to 7 cached tokens (6 MTP positions): the deep blocks lose their carries; re-running
    // the last `blocks` positions rebuilds exactly the one-shot state of 7 tokens.
    st.truncate(6);
    assert_eq!(st.needs_rebuild(), blocks > 1, "{tag}: deep blocks must await a rebuild");
    let start = 7 - blocks;
    assert!(st.rewind_for_rebuild(start), "{tag}: rebuild refused");
    head.advance_prefill_chunk(&model, None, &rows(&h, start, 7), &toks[start..7], &mut st)?;
    assert!(!st.needs_rebuild());
    assert_same_state(&st, &one_shot(head, &model, &h, &toks, 7)?, &format!("{tag}, after a rebuild"));
    Ok(())
}

#[test]
fn deepseek2_multi_block_cascade_tracks_one_shot_population_cpu() -> Result<()> {
    for blocks in [1, 2, 3] {
        cascade_tracks_one_shot(blocks, Device::Cpu)?;
    }
    Ok(())
}

#[test]
fn deepseek2_multi_block_cascade_tracks_one_shot_population_gpu() -> Result<()> {
    for blocks in [2, 3] {
        cascade_tracks_one_shot(blocks, Device::Gpu)?;
    }
    Ok(())
}
