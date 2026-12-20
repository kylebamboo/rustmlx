# Direction transport: Qwen3.5-0.8B, layer 20 to layer 22

One map, three contrastive directions, orthogonal transport against unrestricted least squares, same pairs, same lexicon margin. Residual-blend `flip@1` results stay in [STEER_RESULTS.md](STEER_RESULTS.md).

> **Not part of this release:** the experiment's code (`steer_transport` example, the transport and linear-map routines, the `concepts.txt` prompt list and the three small direction files under `steer_data/qwen35-0.8b-l20-l22/`) lives on the `feat/steer` branch. This page records the results only; the commands and paths below refer to files that are on that branch, not in this tree.

Run on 2026-12-18, release GPU, Qwen3.5-0.8B (24 layers, width 1024). Donor layer 20 (depth 0.833), recipient layer 22 (depth 0.917). Calibration 160 prompts, held-out 24. Each concept has 12 pairs and 8 eval stems (`crates/rustmlx/examples/steer_data/concepts.txt`).

## Result

Held-out captured variance passed: donor mean 0.8445 (min 0.5628), recipient mean 0.8184 (min 0.5637). Both fits converged at rank 159. Orthogonal `fit_rel_err` 0.1262, scale 1.1699. Least squares `fit_rel_err` 0.0000 because 160 rows are fewer than the width, so the min-norm map interpolates the calibration pairs.

Verdict **ORTHOGONAL**. Mean lexicon delta over the three counted concepts: orthogonal 5.268, least squares 5.080. The gap is inside the 5% tie band, and the orthogonal mean is higher. Orthogonal is ahead on valence and certainty. Least squares is ahead on refusal by a smaller margin. Refusal is the smallest movement on both maps, matching its smaller source delta.

| concept | d_ortho | d_ols | action |
|---|---:|---:|---|
| valence | 9.063 | 8.626 | Write |
| certainty | 4.035 | 3.498 | Write |
| refusal | 2.707 | 3.116 | Write |

A concept is written only when the map passes, the donor-layer direction moves the same margin by at least 0.02 nats, the recipient's own direction moves it by at least 0.02 nats, and the transported orthogonal delta is positive. All three cleared those checks.

## How the score is defined

- Direction: diff-in-means on the donor, biproject off. Transport is the linear part only (`apply(x+d) - apply(x)`). Both transported directions are re-unit-normalized before scoring.
- Alpha for the comparison and for the saved files is the mean L2 of the recipient-layer residual on the eval stems: **9.720966**. The donor-layer check uses that layer's own mean residual L2, 8.2012.
- Score: change in `mean log p(positive lexicon) − mean log p(negative lexicon)` versus the unsteered model, measured at the last token of the call.
- A counted concept needs its own recipient direction to move that score by at least 0.02 nats. The tie band is an absolute gap under 0.01 or a relative gap under 0.05.
- Eight stems per concept. The comparison is small-sample.

Supporting rows from the same pass. `d_src` is the donor-layer check. `d_self` is the recipient's own direction. Cosine and gain are against that recipient direction, before the transported vector is re-unit-normalized for the add. Last-token agreement on the pairs was 12/12 on both layers for every concept.

| concept | base | d_src | d_self | d_ortho | d_ols | cos_o | cos_t | gain_o | gain_t | cohen_d donor / recip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| valence | 1.112 | 15.181 | 15.515 | 9.063 | 8.626 | 0.472 | 0.457 | 0.590 | 0.681 | 2.695 / 2.852 |
| certainty | 0.797 | 10.694 | 12.416 | 4.035 | 3.498 | 0.331 | 0.317 | 0.485 | 0.582 | 3.403 / 3.475 |
| refusal | −2.594 | 2.296 | 3.260 | 2.707 | 3.116 | 0.457 | 0.450 | 0.597 | 0.697 | 4.144 / 3.949 |

## Serve check

The saved tensor is unit length. Serve multiplies it by the file alpha and adds it at every token (`--control-vector-scaled`). The same eight stems, scored with that loader, moved in the scored direction. Bases match the last-token table. The every-token deltas differ from the last-token orthogonal deltas because the position differs. They are a delivery check, not a second gate.

| concept | base | served | delta |
|---|---:|---:|---:|
| valence | 1.112 | 9.998 | +8.886 |
| certainty | 0.797 | 4.717 | +3.921 |
| refusal | −2.594 | 0.280 | +2.875 |

```
rustmlx serve -m <Qwen3.5-0.8B> --control-vector-scaled \
  crates/rustmlx/examples/steer_data/qwen35-0.8b-l20-l22/valence.gguf:9.720966
```

Certainty and refusal use the same alpha and the matching file in that directory. Each file is one concept. Metadata keys are `alpha`, `donor_var`, and `recip_var`. The tensor name is `direction.22`.

## Outside this close

A separate 0.8B to Qwen3.5-9B fit at the same 160 prompts put recipient captured variance at 0.6238 and was refused. No 9B direction was written. Larger models, more calibration prompts, and further recipient pairs are follow-ons.
