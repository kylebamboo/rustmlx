//! Keep-mask preparation and forced-run helpers shared by the session and the draft probe.

use super::*;

pub(super) enum KeepMaskOutcome {
    Dormant,
    Forced(u32),
    Sparse,
    Dense,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_keep_mask_sparse_or_dense(
    pda: &GrammarPdaState,
    active: bool,
    gate_open: bool,
    allow_strip_newlines: bool,
    preamble_ids: &[u32],
    sparse_ids: &mut Vec<u32>,
    keep_buf: &mut Vec<u32>,
    vocab: usize,
    trie: &VocabByteTrie,
) -> Result<KeepMaskOutcome> {
    if !gate_open {
        return Ok(KeepMaskOutcome::Dormant);
    }
    let outcome = pda.fill_allowed_sparse_or_mask(trie, vocab, sparse_ids, keep_buf)?;
    if matches!(outcome, AllowedOutcome::DeadEnd) {
        return Err(Error::InvalidArgument(
            "grammar PDA reached dead-end state with 0 allowed vocabulary tokens".into(),
        ));
    }
    if !active {
        let mut extras = Vec::new();
        for &pid in preamble_ids {
            if (pid as usize) < vocab {
                extras.push(pid);
            }
        }
        if allow_strip_newlines {
            let mut cur = 0u32;
            for _ in 0..2 {
                let edges = trie.edges_of(cur);
                let Ok(pos) = edges.binary_search_by_key(&b'\n', |e| e.byte) else {
                    break;
                };
                cur = edges[pos].child;
                for &tid in trie.tokens_at(cur) {
                    if (tid as usize) < vocab {
                        extras.push(tid);
                    }
                }
            }
        }
        if !extras.is_empty() {
            match outcome {
                AllowedOutcome::Forced(tok) => {
                    sparse_ids.clear();
                    sparse_ids.push(tok);
                    sparse_ids.extend_from_slice(&extras);
                    sparse_ids.sort_unstable();
                    sparse_ids.dedup();
                    return Ok(if sparse_ids.len() == 1 {
                        KeepMaskOutcome::Forced(sparse_ids[0])
                    } else {
                        KeepMaskOutcome::Sparse
                    });
                }
                AllowedOutcome::Sparse => {
                    sparse_ids.extend_from_slice(&extras);
                    sparse_ids.sort_unstable();
                    sparse_ids.dedup();
                    return Ok(if sparse_ids.len() == 1 {
                        KeepMaskOutcome::Forced(sparse_ids[0])
                    } else {
                        KeepMaskOutcome::Sparse
                    });
                }
                AllowedOutcome::Dense => {
                    for id in extras {
                        keep_buf[id as usize] = 1;
                    }
                    return Ok(KeepMaskOutcome::Dense);
                }
                AllowedOutcome::DeadEnd => {}
            }
        }
    }
    Ok(match outcome {
        AllowedOutcome::DeadEnd => unreachable!(),
        AllowedOutcome::Forced(tok) => KeepMaskOutcome::Forced(tok),
        AllowedOutcome::Sparse => KeepMaskOutcome::Sparse,
        AllowedOutcome::Dense => KeepMaskOutcome::Dense,
    })
}

pub(super) fn apply_keep_mask_into(
    logits: &Array,
    keep: &[u32],
    out: &mut Vec<f32>,
    raw_u16: &mut Vec<u16>,
    vocab: usize,
) -> Result<()> {
    logits.read_f32_with_scratch(out, raw_u16)?;
    if out.len() != vocab {
        return Err(Error::Internal(format!(
            "grammar mask read {} elements for vocab={vocab}",
            out.len()
        )));
    }
    let canon_nan = logits.dtype() != Dtype::F32;
    for (val, &k) in out[..vocab].iter_mut().zip(keep.iter()) {
        if k == 0 {
            *val = f32::NEG_INFINITY;
        } else if canon_nan && val.is_nan() {
            *val = f32::from_bits(Dtype::F32.store(*val));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn mask_logits_inner(
    pda: &GrammarPdaState,
    active: bool,
    gate_open: bool,
    allow_strip_newlines: bool,
    preamble_ids: &[u32],
    sparse_ids: &mut Vec<u32>,
    keep_buf: &mut Vec<u32>,
    logits: &Array,
    trie: &VocabByteTrie,
) -> Result<Option<MaskStep>> {
    let vocab = *logits
        .shape()
        .last()
        .ok_or_else(|| Error::InvalidArgument("grammar mask_logits expects >= 1-D logits".into()))?;
    match prepare_keep_mask_sparse_or_dense(
        pda,
        active,
        gate_open,
        allow_strip_newlines,
        preamble_ids,
        sparse_ids,
        keep_buf,
        vocab,
        trie,
    )? {
        KeepMaskOutcome::Dormant => Ok(None),
        KeepMaskOutcome::Forced(only_tok) => Ok(Some(MaskStep::Forced(only_tok))),
        outcome @ (KeepMaskOutcome::Sparse | KeepMaskOutcome::Dense) => {
            if matches!(outcome, KeepMaskOutcome::Sparse) {
                if keep_buf.len() != vocab {
                    keep_buf.resize(vocab, 0);
                }
                keep_buf[..vocab].fill(0);
                for &id in sparse_ids.iter() {
                    if (id as usize) < vocab {
                        keep_buf[id as usize] = 1;
                    }
                }
            }
            let dev = logits.device();
            let l32 = logits.try_astype(Dtype::F32)?;
            let keep_arr = Array::from_indices(&keep_buf[..vocab], &[vocab], dev)?
                .try_reshape(l32.shape())?;
            let neg_inf = Array::scalar(f32::NEG_INFINITY, dev)?.try_broadcast_to(l32.shape())?;
            let masked = Array::try_where(&keep_arr, &l32, &neg_inf)?;
            Ok(Some(MaskStep::Masked(masked)))
        }
    }
}

pub(super) fn accept_token_inner(
    pda: &mut GrammarPdaState,
    active: &mut bool,
    gate_open: bool,
    allow_strip_newlines: &mut bool,
    preamble_ids: &mut Vec<u32>,
    trie: &VocabByteTrie,
    sampled: u32,
) -> Result<()> {
    if !gate_open {
        return Ok(());
    }
    if !*active {
        let is_stripped_nl = *allow_strip_newlines && {
            let b = trie.bytes_of_token(sampled);
            !b.is_empty() && b.iter().all(|&c| c == b'\n')
        };
        if preamble_ids.contains(&sampled) || is_stripped_nl {
            return Ok(());
        }
        *active = true;
        *allow_strip_newlines = false;
        preamble_ids.clear();
    }
    let Some(next) = pda.step_token(trie, sampled)? else {
        return Err(Error::InvalidArgument(format!(
            "accepted token {sampled} violated active grammar PDA"
        )));
    };
    *pda = next;
    Ok(())
}

pub(super) fn peek_forced_run_inner(
    pda: &GrammarPdaState,
    active: bool,
    trie: &VocabByteTrie,
    max_tokens: usize,
) -> Result<Vec<u32>> {
    if !active || max_tokens == 0 {
        return Ok(Vec::new());
    }
    let limit = max_tokens.min(MAX_FORCED_FAST_FORWARD);
    let mut probe = pda.clone();
    let mut run = Vec::new();
    for _ in 0..limit {
        let ForcedProbe::Forced(tok_id) = probe.probe_forced_token(trie, trie.vocab_size)? else {
            break;
        };
        if trie.stop_ids.contains(&tok_id) {
            break;
        }
        let Some(next_probe) = probe.step_token(trie, tok_id)? else {
            break;
        };
        run.push(tok_id);
        probe = next_probe;
    }
    Ok(run)
}
