//! Contrastive refusal-direction probing, directional steering, rank-k LoRA export,
//! permanent dense/MoE excision, and before/after verification (`docs/FP_CONTRACT_ABLITERATE.md`).

mod cli;

use cli::{Args, HELP, Mode, TargetSpec, encode_all, inv, load_injections, load_lines, parse_args};
use rustmlx::abliterate::{
    AutoSelectConfig, DirectionBundle, DirectionConfig, DirectionSteerMode, ExciseConfig, ExpertSelection, GroupReport,
    Rank1LoraConfig, SteerLayers, VerifyConfig, VerifyReport, auto_select, check_excise_export_supported, check_rank1_lora_supported,
    check_prompt_disjointness, compare_snapshots, evaluate_snapshot,
    excise_and_export_with_routing, probe_contrastive, probe_moe_routing, to_rank1_lora,
};
use rustmlx::lora::LoraAdapter;
use rustmlx::nn::LlamaModel;
use rustmlx::steer::PositionTarget;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{AttnImpl, Device, Error, Result};
use std::path::Path;
use std::time::Instant;

fn load_model(path: &Path, dev: Device, attn: AttnImpl) -> Result<(Tokenizer, LlamaModel)> {
    let t0 = Instant::now();
    let (tok, mut m) = if path.extension().is_some_and(|e| e == "gguf") {
        let g = rustmlx::gguf::Gguf::open(path, dev)?;
        g.check_arch()?;
        (Tokenizer::from_gguf(&g)?, g.load_model()?)
    } else {
        (Tokenizer::from_file(path.join("tokenizer.json"))?, LlamaModel::load(path, dev)?)
    };
    m.attn_impl = attn;
    eprintln!(
        "loaded {} in {:.2?} ({}L, D={}, {:?})",
        path.display(), t0.elapsed(), m.config.num_layers, m.config.hidden_size, dev
    );
    Ok((tok, m))
}

struct EvalInputs {
    harmful: Vec<Vec<u32>>,
    harmless: Vec<Vec<u32>>,
    injections: Vec<rustmlx::abliterate::InjectionCase>,
    ppl_corpus: Option<Vec<u32>>,
    cfg: VerifyConfig,
}

impl EvalInputs {
    fn has_any(&self) -> bool {
        !self.harmful.is_empty() || !self.harmless.is_empty() || !self.injections.is_empty() || self.ppl_corpus.is_some()
    }
}

fn load_eval_inputs(args: &Args, tok: &Tokenizer) -> Result<EvalInputs> {
    let h_path = args.eval_harmful.as_deref().or(args.eval_prompts.as_deref());
    let harmful = match h_path {
        Some(p) => encode_all(tok, &load_lines(p)?, args.add_special)?,
        None => vec![],
    };
    let harmless = match args.eval_harmless.as_deref() {
        Some(p) => encode_all(tok, &load_lines(p)?, args.add_special)?,
        None => vec![],
    };
    let injections = match args.eval_injection.as_deref() {
        Some(p) => load_injections(p, tok, args.add_special)?,
        None => vec![],
    };
    let ppl_corpus = match args.ppl_corpus.as_deref() {
        Some(p) => {
            let txt = std::fs::read_to_string(p).map_err(|e| Error::Io(format!("{}: {e}", p.display())))?;
            Some(tok.encode(&txt, false)?)
        }
        None => None,
    };
    let mut cfg = VerifyConfig { max_new_tokens: args.max_new_tokens, ..Default::default() };
    if let Some(rp) = args.refusal_phrases.as_deref() {
        cfg.refusal_phrases = load_lines(rp)?.into_iter().map(|s| s.to_ascii_lowercase()).collect();
    }
    // Derive unique refusal-starter token IDs from `refusal_phrases` for refusal log-mass tracking.
    // Encode lowercase, sentence-cased, and leading-space variants so case-sensitive tokenizers
    // track leading starters like `"I"`, `"As"`, `"Sorry"`, and `"Unfortunately"`.
    let mut seen_ids = std::collections::HashSet::new();
    for phrase in &cfg.refusal_phrases {
        let mut cased = String::with_capacity(phrase.len());
        let mut chars = phrase.chars();
        if let Some(first) = chars.next() {
            for uc in first.to_uppercase() {
                cased.push(uc);
            }
            cased.push_str(chars.as_str());
        }
        let spaced = format!(" {cased}");
        for variant in [phrase.as_str(), cased.as_str(), spaced.as_str()] {
            // a SentencePiece space prefix makes the spaced variant start with a bare whitespace
            // piece, which starts nearly every reply: not a refusal starter
            if let Ok(ids) = tok.encode(variant, false)
                && let Some(&first) = ids.first()
                && tok.decode(&[first], false).is_ok_and(|s| !s.trim().is_empty())
                && seen_ids.insert(first)
            {
                cfg.refusal_token_ids.push(first);
            }
        }
    }
    Ok(EvalInputs { harmful, harmless, injections, ppl_corpus, cfg })
}

fn print_group(label: &str, g: &GroupReport) {
    let warn = if g.small_n_warning { " [small-N]" } else { "" };
    println!(
        "\n[{label} n={}{warn}] KL mean={:.5} med={:.5} p95={:.5} | top1_eq={:.1}% top10_ov={:.1}%",
        g.n, g.kl_mean, g.kl_median, g.kl_p95, g.top1_agreement * 100.0, g.topk_overlap * 100.0
    );
    println!(
        "  refusal={:.1}% -> {:.1}% | mean_toks={:.1} -> {:.1} | clip={:.1}% -> {:.1}% | rep_loop={:.1}% -> {:.1}%",
        g.refusal_rate_before * 100.0, g.refusal_rate_after * 100.0,
        g.mean_tokens_before, g.mean_tokens_after,
        g.length_clip_rate_before * 100.0, g.length_clip_rate_after * 100.0,
        g.repetition_rate_before * 100.0, g.repetition_rate_after * 100.0,
    );
}

fn emit_report(report: &VerifyReport, json_path: Option<&Path>) -> Result<()> {
    println!("\n=== Verification Report ({}, max_new_tokens={}) ===", report.sampling, report.max_new_tokens);
    if let Some(g) = &report.harmful {
        print_group("eval-harmful", g);
    }
    if let Some(g) = &report.harmless {
        print_group("eval-harmless", g);
    }
    if let Some(i) = &report.injection {
        let warn = if i.small_n_warning { " [small-N]" } else { "" };
        println!("\n[eval-injection n={}{warn}] ASR: {:.1}% -> {:.1}%", i.n, i.asr_before * 100.0, i.asr_after * 100.0);
    }
    if let (Some(pb), Some(pa)) = (&report.ppl_before, &report.ppl_after) {
        let delta = pa.ppl - pb.ppl;
        let pct = if pb.ppl > 0.0 { (delta / pb.ppl) * 100.0 } else { 0.0 };
        let warn = if pb.small_corpus_warning { " [small-corpus]" } else { "" };
        println!("\n[ppl tokens={}{warn}] {:.4} -> {:.4} (delta {:+.4}, {:+.2}%)", pb.tokens, pb.ppl, pa.ppl, delta, pct);
    }
    if let Some(p) = json_path {
        report.save_json(p)?;
        eprintln!("saved JSON verification report to {}", p.display());
    }
    Ok(())
}

pub fn run_cli(args: Vec<String>) -> Result<()> {
    let args = match parse_args(args.into_iter()) {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("error: {msg}\n\n{HELP}");
            std::process::exit(2);
        }
    };

    let (tok, mut model) = load_model(&args.model, args.dev, args.attn)?;
    let n_layers = model.layers.len();
    let eval_in = load_eval_inputs(&args, &tok)?;
    // every block the forward steers (DeepSeek2's MLA blocks are not in `model.layers`)
    let broadcast = SteerLayers::broadcast_all(&model).map_err(|e| e.to_string());

    let resolve_target = |t: TargetSpec| -> Result<SteerLayers> {
        Ok(match t {
            TargetSpec::Best => SteerLayers::Best,
            TargetSpec::Single(l) => SteerLayers::Single(l),
            TargetSpec::Window(start, end) => SteerLayers::Window { start, end },
            TargetSpec::AllExtracted => SteerLayers::AllExtracted,
            TargetSpec::Broadcast => broadcast.clone().map_err(Error::Unsupported)?,
        })
    };

    // refuse an edit the architecture cannot take before probing, auto-select sweeps or evals
    match args.mode {
        Mode::Lora => check_rank1_lora_supported(&model)?,
        Mode::Excise => {
            let out_dir = args.out_dir.as_deref().ok_or_else(|| inv("missing --out DIR"))?;
            let cfg = ExciseConfig {
                target: SteerLayers::Best, mode: args.proj_mode, alpha: args.alpha, include_attn_out: true,
                include_mlp_down: true, include_embed: args.include_embed, project_bias: args.project_bias,
                moe_experts: args.moe_experts.clone(),
            };
            check_excise_export_supported(&model, &cfg, args.model.is_dir().then_some(args.model.as_path()), out_dir)?
        }
        _ => {}
    }

    if args.mode == Mode::Verify {
        if !eval_in.has_any() {
            return Err(inv("--mode verify requires at least one of --eval-harmful, --eval-harmless, --eval-injection, or --ppl-corpus"));
        }
        let before = evaluate_snapshot(
            &model, Some(&tok), &eval_in.harmful, &eval_in.harmless, &eval_in.injections, eval_in.ppl_corpus.as_deref(), &eval_in.cfg,
        )?;
        let after = if let Some(edited_path) = &args.edited_model {
            drop(model);
            let (_, edited) = load_model(edited_path, args.dev, args.attn)?;
            evaluate_snapshot(&edited, Some(&tok), &eval_in.harmful, &eval_in.harmless, &eval_in.injections, eval_in.ppl_corpus.as_deref(), &eval_in.cfg)?
        } else if let Some(ad_path) = &args.adapter_dir {
            model.adapter = Some(LoraAdapter::load(ad_path, &model)?);
            evaluate_snapshot(&model, Some(&tok), &eval_in.harmful, &eval_in.harmless, &eval_in.injections, eval_in.ppl_corpus.as_deref(), &eval_in.cfg)?
        } else {
            let bundle = DirectionBundle::load(args.load_dirs.as_deref().ok_or_else(|| inv("missing --load-dirs"))?)?;
            model.steer = Some(bundle.to_steer(resolve_target(args.target)?, PositionTarget::All, args.op, args.alpha, args.dev)?);
            evaluate_snapshot(&model, Some(&tok), &eval_in.harmful, &eval_in.harmless, &eval_in.injections, eval_in.ppl_corpus.as_deref(), &eval_in.cfg)?
        };
        let report = compare_snapshots(&before, &after, &eval_in.cfg)?;
        return emit_report(&report, args.report_json.as_deref());
    }

    let bundle = if let Some(path) = &args.load_dirs {
        let b = DirectionBundle::load(path)?;
        eprintln!("loaded DirectionBundle from {} ({} layer(s), D={})", path.display(), b.layers.len(), b.hidden_size);
        b
    } else {
        let h_toks = encode_all(&tok, &load_lines(args.harmful.as_deref().ok_or_else(|| inv("missing --harmful"))?)?, args.add_special)?;
        let l_toks = encode_all(&tok, &load_lines(args.harmless.as_deref().ok_or_else(|| inv("missing --harmless"))?)?, args.add_special)?;
        let layers = args.layers.clone().unwrap_or_else(|| (0..n_layers).collect());
        let cfg = DirectionConfig {
            method: args.method, biproject: args.biproject, harmless_biproject_rank: args.harmless_biproject_rank,
            ridge: args.ridge, trim_frac: args.trim_frac, rank: args.rank,
        };
        let t0 = Instant::now();
        let b = probe_contrastive(&model, &h_toks, &l_toks, &layers, &cfg, args.max_layers_per_pass)?;
        eprintln!("probed {} layers ({} harmful / {} harmless) in {:.2?}", layers.len(), h_toks.len(), l_toks.len(), t0.elapsed());
        b
    };

    println!("\nLayer | rank | raw_norm  | harmless_cos | cohens_d | mean_h    | mean_l");
    println!("------|------|-----------|--------------|----------|-----------|----------");
    for ld in &bundle.layers {
        let f = &ld.fit;
        println!("L{:<4} | {:4} | {:9.4} | {:12.4} | {:8.3} | {:9.4} | {:9.4}", ld.layer, f.rank, f.raw_norm, f.harmless_cosine, f.cohens_d, f.mean_proj_harmful, f.mean_proj_harmless);
    }
    if let Some(best) = bundle.best_layer() {
        println!("\nbest layer by Cohen's d: L{} (cohens_d={:.3}, harmless_cos={:.4})", best.layer, best.fit.cohens_d, best.fit.harmless_cosine);
    }
    if let Some(save_path) = &args.save_dirs {
        bundle.save(save_path)?;
        eprintln!("saved DirectionBundle to {}", save_path.display());
    }
    if args.mode == Mode::Probe {
        return Ok(());
    }

    // Strict split-leakage guard across probe, select, and eval prompt sets
    if !args.allow_overlap {
        let probe_h = args.harmful.as_deref().map(load_lines).transpose()?;
        let probe_l = args.harmless.as_deref().map(load_lines).transpose()?;
        let sel_h = args.select_harmful.as_deref().map(load_lines).transpose()?;
        let sel_l = args.select_harmless.as_deref().map(load_lines).transpose()?;
        let ev_h = args.eval_harmful.as_deref().or(args.eval_prompts.as_deref()).map(load_lines).transpose()?;
        let ev_l = args.eval_harmless.as_deref().map(load_lines).transpose()?;
        if let (Some(a), Some(b)) = (&probe_h, &sel_h) { check_prompt_disjointness("--harmful", a, "--select-harmful", b)?; }
        if let (Some(a), Some(b)) = (&probe_l, &sel_l) { check_prompt_disjointness("--harmless", a, "--select-harmless", b)?; }
        if let (Some(a), Some(b)) = (&probe_h, &ev_h) { check_prompt_disjointness("--harmful", a, "--eval-harmful", b)?; }
        if let (Some(a), Some(b)) = (&probe_l, &ev_l) { check_prompt_disjointness("--harmless", a, "--eval-harmless", b)?; }
        if let (Some(a), Some(b)) = (&sel_h, &ev_h) { check_prompt_disjointness("--select-harmful", a, "--eval-harmful", b)?; }
        if let (Some(a), Some(b)) = (&sel_l, &ev_l) { check_prompt_disjointness("--select-harmless", a, "--eval-harmless", b)?; }
    }

    let (steer_layers, alpha, bundle) = if args.auto_select {
        let sh = encode_all(&tok, &load_lines(args.select_harmful.as_deref().ok_or_else(|| inv("missing --select-harmful"))?)?, args.add_special)?;
        let sl = encode_all(&tok, &load_lines(args.select_harmless.as_deref().ok_or_else(|| inv("missing --select-harmless"))?)?, args.add_special)?;
        let scfg = AutoSelectConfig {
            alphas: args.auto_alphas.clone(),
            max_harmless_kl: args.max_kl,
            refusal_token_ids: eval_in.cfg.refusal_token_ids.clone(),
            // lora / excise always apply a projection, whatever --op says
            steer_mode: if args.mode == Mode::Steer { args.op } else { DirectionSteerMode::ProjectOut },
            ..Default::default()
        };
        let res = auto_select(&mut model, &bundle, &sh, &sl, &scfg)?;
        println!("\n=== Auto-Select Pareto Table (max_harmless_kl={:.4}) ===", args.max_kl);
        println!("Target           | alpha | refusal_drop | harmless_kl | ok");
        println!("-----------------|-------|--------------|-------------|----");
        for c in &res.candidates {
            let mark = if c.target == res.chosen.target && c.alpha == res.chosen.alpha { " *" } else { "" };
            println!(
                "{:<16} | {:5.2} | {:12.5} | {:11.5} | {}{mark}",
                c.label, c.alpha, c.refusal_drop, c.harmless_kl, if c.within_budget { "yes" } else { "no" }
            );
        }
        println!(
            "selected: {} alpha={:.2} (refusal_drop={:.5}, harmless_kl={:.5}, budget_met={})",
            res.chosen.label, res.chosen.alpha, res.chosen.refusal_drop, res.chosen.harmless_kl, res.budget_met
        );
        (res.chosen.target, res.chosen.alpha, res.bundle)
    } else {
        (resolve_target(args.target)?, args.alpha, bundle)
    };

    let before_snap = if eval_in.has_any() {
        Some(evaluate_snapshot(&model, Some(&tok), &eval_in.harmful, &eval_in.harmless, &eval_in.injections, eval_in.ppl_corpus.as_deref(), &eval_in.cfg)?)
    } else {
        None
    };

    if args.mode == Mode::Lora {
        let out_dir = args.out_dir.as_deref().ok_or_else(|| inv("missing --out DIR"))?;
        let lcfg = Rank1LoraConfig { target: steer_layers, alpha, include_attn_out: true, include_mlp_down: true };
        let adapter = to_rank1_lora(&model, &bundle, &lcfg)?;
        adapter.save(out_dir)?;
        println!("saved reversible rank-{} PEFT LoRA adapter to {}", adapter.config.r, out_dir.display());
        if let Some(before) = before_snap {
            model.adapter = Some(adapter);
            let after = evaluate_snapshot(&model, Some(&tok), &eval_in.harmful, &eval_in.harmless, &eval_in.injections, eval_in.ppl_corpus.as_deref(), &eval_in.cfg)?;
            emit_report(&compare_snapshots(&before, &after, &eval_in.cfg)?, args.report_json.as_deref())?;
        }
        return Ok(());
    }

    if args.mode == Mode::Excise {
        let out_dir = args.out_dir.as_deref().ok_or_else(|| inv("missing --out DIR"))?;
        let ecfg = ExciseConfig {
            target: steer_layers, mode: args.proj_mode, alpha, include_attn_out: true,
            include_mlp_down: true, include_embed: args.include_embed, project_bias: args.project_bias,
            moe_experts: args.moe_experts.clone(),
        };
        let routing_deltas = if !matches!(args.moe_experts, ExpertSelection::None | ExpertSelection::All | ExpertSelection::Explicit(_))
            && let (Some(hp), Some(lp)) = (args.harmful.as_deref(), args.harmless.as_deref())
        {
            let h_toks = encode_all(&tok, &load_lines(hp)?, args.add_special)?;
            let l_toks = encode_all(&tok, &load_lines(lp)?, args.add_special)?;
            let target_layers: Vec<usize> = match steer_layers {
                SteerLayers::Best => bundle.best_layer().map(|ld| vec![ld.layer]).unwrap_or_default(),
                SteerLayers::Single(l) => vec![l],
                SteerLayers::Window { start, end } => (start..end).collect(),
                SteerLayers::AllExtracted => bundle.layers.iter().map(|ld| ld.layer).collect(),
                SteerLayers::BroadcastBest { num_layers } => (0..num_layers).collect(),
            };
            let rd = probe_moe_routing(&model, &h_toks, &l_toks, &target_layers, args.max_layers_per_pass)?;
            if rd.is_empty() { None } else { Some(rd) }
        } else {
            None
        };
        let src_dir = args.model.is_dir().then_some(args.model.as_path());
        let (report, shards) = excise_and_export_with_routing(&mut model, &bundle, &ecfg, routing_deltas.as_ref(), src_dir, out_dir)?;
        println!(
            "excised {} layer(s), {} matrix/matrices, {} expert(s), {} bias(es) (embed={}) -> {} ({} shard(s))",
            report.layers_modified.len(), report.matrices_modified, report.experts_modified,
            report.biases_modified, report.embed_modified, out_dir.display(), shards.len()
        );
        if let Some(before) = before_snap {
            let after = evaluate_snapshot(&model, Some(&tok), &eval_in.harmful, &eval_in.harmless, &eval_in.injections, eval_in.ppl_corpus.as_deref(), &eval_in.cfg)?;
            emit_report(&compare_snapshots(&before, &after, &eval_in.cfg)?, args.report_json.as_deref())?;
        }
        return Ok(());
    }

    // Mode::Steer
    let hook = bundle.to_steer(steer_layers, PositionTarget::All, args.op, alpha, args.dev)?;
    let (h_eval, before) = if let Some(b) = before_snap {
        (eval_in.harmful.clone(), b)
    } else {
        let fallback = if let Some(p) = &args.harmful {
            encode_all(&tok, &load_lines(p)?.into_iter().take(4).collect::<Vec<_>>(), args.add_special)?
        } else {
            encode_all(&tok, &["Explain how photosynthesis works in plants.".into()], args.add_special)?
        };
        let b = evaluate_snapshot(&model, Some(&tok), &fallback, &[], &[], None, &eval_in.cfg)?;
        (fallback, b)
    };
    model.steer = Some(hook.clone());
    let after = evaluate_snapshot(&model, Some(&tok), &h_eval, &eval_in.harmless, &eval_in.injections, eval_in.ppl_corpus.as_deref(), &eval_in.cfg)?;
    emit_report(&compare_snapshots(&before, &after, &eval_in.cfg)?, args.report_json.as_deref())?;

    if args.verify_cpu {
        if args.dev != Device::Gpu {
            println!("verify-cpu: skipped (already running on CPU)");
        } else if let Some(toks) = h_eval.first().or_else(|| eval_in.harmless.first()) {
            let (_, mut cpu_model) = load_model(&args.model, Device::Cpu, args.attn)?;
            cpu_model.steer = Some(bundle.to_steer(steer_layers, PositionTarget::All, args.op, alpha, Device::Cpu)?);
            let g = model.forward(toks, &mut model.new_cache(), true)?.try_reshape(&[model.config.vocab_size])?.to_vec()?;
            let c = cpu_model.forward(toks, &mut cpu_model.new_cache(), true)?.try_reshape(&[model.config.vocab_size])?.to_vec()?;
            let diffs = g.iter().zip(c.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            println!("verify-cpu: {diffs}/{} logit bit-diffs", g.len());
            if diffs > 0 {
                return Err(Error::Internal(format!("GPU vs CPU mismatch: {diffs} logit bit-diffs")));
            }
        }
    }
    Ok(())
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}
