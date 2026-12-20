# `rustmlx steer` & `rustmlx abliterate` reference

Moved out of [CLI_REFERENCE.md](CLI_REFERENCE.md) §6 to keep each doc under the size cap. Both
commands run with the library default `ExecMode::Exact` (they have no `--exact` flag).

## 1. Residual-stream steering (`rustmlx steer` & `rustmlx::steer`)

Fit a frozen orthogonal Procrustes map (`f64` host Jacobi SVD, stored as `f32` safetensors, dense `[D_out, D_in]` or QR-factored `U [D_out, r], V [D_in, r]`) between two layers or models and blend mapped donor residuals into a recipient's post-block stream (`FP_CONTRACT_STEER.md`, `STEER_RESULTS.md`; zero overhead when `model.steer` is `None`).

```sh
# 1. Same-model identity ceiling at ~85-90% depth (e.g. layer 20-22 of 24, 30-32 of 36, 42-44 of 48)
rustmlx steer --mode identity --model <model> --layer 32

# 2. Cross-layer alignment with GPU == CPU bit-exact verification
rustmlx steer --mode cross-layer --model <model> --donor-layer 30 --recip-layer 32 --verify-cpu

# 3. Cross-model alignment (sequentially loads donor, frees pool, loads recipient, and saves map)
rustmlx steer --mode cross-model --donor <donor> --recip <recip> --donor-layer 32 --recip-layer 28 \
  --calib prompts.txt --eval heldout.tsv --alphas 0.0,0.5,0.75,1.0 --save-map map.safetensors
```

### `rustmlx steer` CLI & `ProcrustesConfig` parameter reference

| Parameter | Default (`steer`) | Accepted Values | Rust API Equivalent | Guidance |
|---|---|---|---|---|
| `--mode` | *(required)* | `identity`, `cross-layer`, `cross-model` | Fit & tap workflow | Run `identity` first to check recipient layer (`~85–90%` depth) `> 90%` top-1 ceiling, then fit `cross-layer` or `cross-model`. |
| `--model` / `--layer` | `None` | Path / `0..num_layers` | `LlamaModel` + tap index | Used by `identity` (`--model` + `--layer`) and `cross-layer` (`--model`). |
| `--donor`, `--recip`, `--donor-layer`, `--recip-layer` | `None` | Paths / `0..num_layers` | `hidden_states_at` & `ResidualSteer.layer` | Pick layers at **~85%–92% depth** on both models where semantic representations peak before unembedding. |
| `--calib` / `--eval` | 160-stem & 24-row eval | 1/2-col TSV / 1/3/4-col TSV | Calibration `[N, D]` matrices | 160 prompts suffice for smoke tests or `D <= 1024`; for `D = 2560–5120`, pass **`1,000–2,000+` prompts** for `>= 0.80` variance (overlap refused unless `--allow-overlap`). |
| `--scale` | `norm` *(`ProcrustesConfig::default()`: `ScaleMode::None`)* | `norm` / `norm_ratio` (`NormRatio`), `ls` / `least_squares` (`LeastSquares`), `none` | `ProcrustesConfig.scale` (`ScaleMode`) | **Prefer `norm` (`ScaleMode::NormRatio`)** so residual RMS magnitudes match before blending (`ls` shrinks vectors when correlation `< 1`). |
| `--centered` / `--uncentered` | `--centered` *(API default: `true`)* | Bare flags | `ProcrustesConfig.centered` | Keep `--centered` (`true`) so mean offsets (`mu_x`, `mu_y`) are subtracted before rotation and re-added in recipient space. |
| `--proper` / `--no-proper` | `--proper` *(API default: `false`)* | Bare flags | `ProcrustesConfig.proper_rotation` | Enforces `det(R) = +1` (`SO(D)`) on square full-rank maps, preventing reflections. |
| `--rank` | Auto (`None`) | `usize >= 1` (`<= min(N, D_in, D_out)`) | `ProcrustesConfig.rank` | Auto-uses QR-factored `U, V` when `N < min(D_in, D_out)`; set `--rank 256..1024` to regularise small-`N` fits on wide models. |
| `--alphas` | `0.0,0.25,0.5,0.75,1.0` | Comma-separated `f32`s | `SteerOp::BlendTarget { target, alpha }` | Blend weight (`0.0` = base, `1.0` = replace); **`0.5–0.85`** balances donor signal and recipient fluency. |
| `--save-map` / `--load-map` | `None` | `.safetensors` path | `map.save` / `ProcrustesMap::load` | Save or reload a fitted map (with `FitAudit` metadata and orthogonality check) without reloading the donor. |
| `--add-special`, `--donor-add-special`, `--recip-add-special` | `false` | Bare or `=true\|false\|1\|0` | `Tokenizer::encode(_, add_sp)` | Enable per side when pairing a BOS-expecting Llama model with a no-BOS Qwen model so token positions align. |
| `--top-k`, `--seed`, `--mismatch-shift`, `--bench-iters`, `--attn`, `--verify-cpu`, `--cpu` | `10`, `0`, `1`, `5`, `exact`, `false`, `Gpu` | Eval & control flags | `random_matched`, `Device` | Top-K overlap width, `R_rand` and cyclic-mismatch negative controls (both near `0%` flips), latency bench, and `--verify-cpu` check. |

```rust
use rustmlx::steer::{PositionTarget, ProcrustesConfig, ProcrustesMap, ResidualSteer, ScaleMode, SteerOp};

// The CLI defaults; ProcrustesConfig::default() is { centered: true, proper_rotation: false, scale: ScaleMode::None, .. }.
let cfg = ProcrustesConfig { scale: ScaleMode::NormRatio, proper_rotation: true, ..Default::default() };
let (map, _fit) = ProcrustesMap::fit_arrays(&x_calib, &y_calib, &cfg)?;
map.save("map.safetensors")?; // reload via ProcrustesMap::load("map.safetensors", Device::Gpu)?

// Pattern A — Donor-guided blend (`D_in` and `D_out` may differ, e.g. 8B/30B donor -> 4B recipient):
let target = map.apply(&x_donor_last_tok)?;
recip.steer = Some(ResidualSteer::new(
    recip_layer,
    PositionTarget::Absolute(prompt_ids.len() - 1), // or All, Range(lo, hi), LastInCall
    SteerOp::BlendTarget { target, alpha: 0.75 },
)?);

// Pattern B — Standalone in-place Procrustes rotation (`D_in == D_out`, no donor needed at inference):
// recip.steer = Some(ResidualSteer::new(recip_layer, PositionTarget::LastInCall, SteerOp::Transform { map })?);

// Several layers: ResidualSteer::multi(vec![hook_a, hook_b])? (non-nested hooks, applied in order).
// Directional ops: ResidualSteer::project_out / project_out_subspace / add_direction (see FP_CONTRACT_ABLITERATE.md).

let logits = recip.forward(&prompt_ids, &mut recip.new_cache(), true)?;
recip.steer = None; // zero extra graph nodes, dispatches, or fusion splits when None
```

### When to use Procrustes rotation & steering (vs. LoRA)

- **Patterns:**
  - **`SteerOp::BlendTarget` (donor transfer, any `D_in -> D_out`):** Inject a larger or specialist donor's `~85%–92%`-depth signal (`alpha = 0.5–0.85`, zero gradient steps; `+0.02` to `+0.38 ms` GPU per prefill of `T = 5` tokens on an idle M3 Ultra, [STEER_RESULTS.md §5](STEER_RESULTS.md#idle-gpu-end-to-end-paired-latency---bench-iters-10-t--5-alpha--05-apple-m3-ultra)).
  - **`SteerOp::Transform` (in-place rotation, `D_in == D_out`):** Align a late-layer frame (`s · (x - mu_x) R^T + mu_y`, `--proper --scale norm`) without running a donor at serving time.
  - **Dense vs. QR (`--rank`):** Dense when `N_calib >= min(D_in, D_out)`; QR `U, V` when `N_calib < min(D_in, D_out)` (or `--rank 256..1024`).
- **Measured results (24 held-out swaps, `R_rand` & mismatch controls `0.0%`, [STEER_RESULTS.md](STEER_RESULTS.md)):**
  - **Same-family dense** (`Qwen3-VL-4B -> 8B`): `--calib` `160 -> 1,800` lifts variance `0.59 -> 0.94 / 0.87` and median rank `195 -> 4` (**29.2% top-1 flips** vs `4.2%`).
  - **Cross-layer & ceiling** (`0.8B L20 -> L22`): **37.5% top-1 flips** (rank `63 -> 2.0`); `30B-A3B @ L44` ceiling **91.7%**.
  - **Cross-arch MoE -> dense** (`30B-A3B @ L44 -> 4B/8B @ L32`): median rank `~200 -> ~27` (**8.3%–12.5% flips**).
- **When NOT to steer (use `lora-train` or `dpo-train`):** Cross-vocab pairs (`248k -> 152k`), variance `< 0.80`, multi-layer skill learning, hook-free deploy, `batch > 1`, or an architecture that refuses steering: Qwen4 and Inkling 2 (residual taps and steering both refused), GLM-5 (both refused), DeepSeek2 / Kimi K2 / GLM-4.7 (MLA: the steered forward runs, e.g. `serve --control-vector`, but residual taps are refused, so no `rustmlx steer` / `abliterate` fitting; `abliterate --load-dirs B --auto-select` sweeps a bundle made elsewhere), and Gemma 4 batched decode ([per-architecture table](FP_CONTRACT_ABLITERATE.md#architecture-support)). Qwen4 and Inkling 2 support QLoRA, QDoRA, LoRA+, IA³, and DPO instead.

## 2. Refusal-direction abliteration (`rustmlx abliterate` & `rustmlx::abliterate`)

Contrastive probing of refusal directions on harmful vs harmless prompts (T0 host `f64` estimators),
then zero-weight-mutation steering, a reversible PEFT LoRA, or a permanent weight projection, each
checkable with matched before/after evaluation ([FP_CONTRACT_ABLITERATE.md](FP_CONTRACT_ABLITERATE.md)).

```sh
rustmlx abliterate --mode probe  --model <m> --harmful h.txt --harmless l.txt --method whitened-svd --save-dirs dirs.safetensors
rustmlx abliterate --mode steer  --model <m> --load-dirs dirs.safetensors --target broadcast --op project-out --eval-harmful eval.txt
rustmlx abliterate --mode lora   --model <m> --load-dirs dirs.safetensors --out abliterate-lora
rustmlx abliterate --mode excise --model <dense-dir> --load-dirs dirs.safetensors --moe-experts top-k:4 --out model-abliterated
rustmlx abliterate --mode verify --model <m> --edited model-abliterated --eval-harmful e_h.txt --eval-harmless e_l.txt --report-json report.json
```

Flags take `--flag VALUE` (no `--flag=VALUE` form). Prompt files hold one prompt per line; blank lines and `#` lines are skipped.

| Parameter | Default | Accepted Values | Rust API Equivalent | Notes |
|---|---|---|---|---|
| `--mode` | *(required)* | `probe`, `steer`, `lora`, `excise`, `verify` | — | `probe` ranks layers and stops; `steer` attaches a hook; `lora` saves an adapter; `excise` writes a safetensors checkpoint; `verify` compares `--model` with `--edited`, `--adapter` or `--load-dirs`. |
| `--model` | *(required)* | Dir or `.gguf` | `LlamaModel` | Base model. |
| `--harmful`, `--harmless` / `--load-dirs` | `None` | Files / `.safetensors` | `probe_contrastive` / `DirectionBundle::load` | Every mode but `verify` needs both prompt files or `--load-dirs` (which skips probing). |
| `--save-dirs` | `None` | `.safetensors` | `DirectionBundle::save` | Saves the probed bundle. |
| `--layers` | All layers | `a,b,c` or `A..B` (half-open) | `layers` of `probe_contrastive` | Layers to probe. |
| `--method` | `diff-in-means` | `diff-in-means`, `trimmed-diff-in-means`, `pca-svd`, `whitened-svd`, `subspace-svd` (`_` spellings too) | `DirectionConfig.method` | `--rank K > 1` requires `subspace-svd`. |
| `--ridge`, `--trim-frac`, `--rank` | `0.01`, `0.1`, `1` | `> 0`, `[0, 0.5)`, `>= 1` | `DirectionConfig.{ridge, trim_frac, rank}` | `whitened-svd` ridge, trimmed-mean fraction, subspace rank. |
| `--biproject` / `--no-biproject`, `--harmless-biproject-rank` | `--biproject`, `1` | Flags, `usize` | `DirectionConfig.{biproject, harmless_biproject_rank}` | Orthogonalise against the harmless mean / rank-M harmless basis. |
| `--max-layers-per-pass` | `8` | `>= 1` | `DEFAULT_MAX_LAYERS_PER_PASS` | Layers captured per forward pass (bounds probe memory). |
| `--add-special` | Off | Flag | `Tokenizer::encode(_, add_special)` | Prompts are encoded raw (no chat template). |
| `--target` | `broadcast` | `best`, `all`, `broadcast`, `L`, `A..B` | `SteerLayers::{Best, AllExtracted, BroadcastBest, Single, Window}` | Layers for `steer` / `lora` / `excise` / `verify --load-dirs`. `broadcast` spans every block the forward steers (`SteerLayers::broadcast_all`: DeepSeek2 / Kimi K2 / GLM-4.7's MLA blocks included); refused, naming the architecture, where steering is. |
| `--op`, `--alpha` | `project-out`, `1.0` | `project-out`, `add`; `f32` | `DirectionSteerMode`, `alpha` | `0.0` is an exact no-op. `lora` and `excise` always project. |
| `--auto-select`, `--select-harmful`, `--select-harmless`, `--max-kl`, `--auto-alphas` | Off, —, —, `0.08`, `0.5,0.75,1.0,1.25` | Flag, files, `>= 0`, list | `auto_select(_, _, _, _, &AutoSelectConfig)` | `steer` / `lora` / `excise` only; needs both `--select-*` files. Two stages: layers at 25–85% depth ranked by Cohen's `d` (top 4), then a `(layer, alpha)` sweep under the mean harmless-KL budget; prints the Pareto table and uses the chosen target and alpha. Runs wherever steering runs, DeepSeek2 / Kimi K2 / GLM-4.7 included (with `--load-dirs`, since their probe is refused); `--mode lora` / `excise` on an architecture their export / edit refuses (e.g. DeepSeek2) is refused before any probe, sweep or eval. |
| `--allow-overlap` | Off | Flag | `check_prompt_disjointness` | Otherwise verbatim overlap between probe, select and eval prompt sets is refused. |
| `--out` | *(required for `lora`, `excise`)* | Dir | `to_rank1_lora` + `save` / `excise_and_export_with_routing` | `lora`: a rank-`k` PEFT adapter on `o_proj`/`out_proj` + `down_proj` (dense, MLX or GGUF bases; refused on Qwen4, Inkling 2, Gemma 4, Muse, and on gpt-oss, DeepSeek2 / GLM-4.7 and GLM-5, whose forwards refuse adapters). `excise`: a dense safetensors checkpoint. |
| `--norm-preserving` / `--standard` | `--norm-preserving` | Flags | `ExciseConfig.mode` (`ProjectionMode`) | `excise` projection formula. |
| `--moe-experts` | `none` | `none`, `all`, `top-k:K`, `thresh:T` | `ExciseConfig.moe_experts` (`ExpertSelection`) | Routed-expert `down_proj` surgery; `top-k` / `thresh` re-probe routing on `--harmful`/`--harmless`. |
| `--include-embed`, `--no-project-bias` | Off, (biases projected) | Flags | `ExciseConfig.{include_embed, project_bias}` | `excise` only. |
| `--edited`, `--adapter` | `None` | Dir / `.gguf`, adapter dir | `evaluate_snapshot` + `compare_snapshots` | `verify` targets (or `--load-dirs`). |
| `--eval` (`--eval-harmful`), `--eval-harmless`, `--eval-injection`, `--refusal-phrases`, `--ppl-corpus`, `--max-new-tokens` | `None`…, `24` | Files, `usize` | `VerifyConfig` | Matched greedy previews, KL / top-1, refusal and injection (`prompt<TAB>forbidden_marker`) rates, chunked PPL delta. `verify` needs at least one of them; other modes print a report when given. |
| `--report-json` | `None` | Path | `VerifyReport::to_json` | Structured report. |
| `--cpu`, `--attn`, `--verify-cpu` | GPU, `exact`, Off | Flags | `Device`, `AttnImpl` | `--verify-cpu` (`steer`) checks GPU == CPU logits on the first steered prompt. |

```rust
use rustmlx::abliterate::{
    probe_contrastive, to_rank1_lora, DirectionBundle, DirectionConfig, DirectionMethod, DirectionSteerMode,
    ExciseConfig, Rank1LoraConfig, SteerLayers, DEFAULT_MAX_LAYERS_PER_PASS,
};
use rustmlx::{steer::PositionTarget, Device};

let cfg = DirectionConfig { method: DirectionMethod::WhitenedSvd, ..Default::default() };
let bundle = probe_contrastive(&model, &harmful_ids, &harmless_ids, &layers, &cfg, DEFAULT_MAX_LAYERS_PER_PASS)?;
bundle.save("dirs.safetensors")?;
let n = model.layers.len();

// Steering, no weight edits:
model.steer = Some(bundle.to_steer(SteerLayers::BroadcastBest { num_layers: n }, PositionTarget::All,
                                   DirectionSteerMode::ProjectOut, 1.0, Device::Gpu)?);
model.steer = None;

// Reversible adapter (attach with `--adapter`):
to_rank1_lora(&model, &bundle, &Rank1LoraConfig::default_for(n))?.save("abliterate-lora")?;

// Permanent edit of a dense model, exported with its metadata files:
let ecfg = ExciseConfig::dense_default(n); // or ExciseConfig::moe_default(n, 4)
let (_report, _shards) = rustmlx::abliterate::excise_and_export(&mut model, &bundle, &ecfg, Some(src_dir), "model-abliterated")?;
```
