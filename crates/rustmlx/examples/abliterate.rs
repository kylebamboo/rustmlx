//! Contrastive refusal-direction probing and zero-mutation inference-time directional steering.
//!
//! Spec: `docs/FP_CONTRACT_ABLITERATE.md`.
//! Supports both Hugging Face safetensors directories and `.gguf` checkpoints.

use rustmlx::abliterate::{
    DEFAULT_MAX_LAYERS_PER_PASS, DEFAULT_TRIM_FRAC, DEFAULT_WHITEN_RIDGE, DirectionBundle,
    DirectionConfig, DirectionMethod, DirectionSteerMode, ExciseConfig, ExpertSelection,
    ProjectionMode, Rank1LoraConfig, SteerLayers, excise_and_export_with_routing,
    kl_divergence_logits, probe_contrastive, probe_moe_routing, to_rank1_lora,
};
use rustmlx::nn::LlamaModel;
use rustmlx::steer::PositionTarget;
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{AttnImpl, Device, Error, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Probe,
    Steer,
    Lora,
    Excise,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TargetSpec {
    Best,
    Single(usize),
    AllExtracted,
    Broadcast,
}

struct Args {
    mode: Mode,
    model: PathBuf,
    harmful: Option<PathBuf>,
    harmless: Option<PathBuf>,
    eval_prompts: Option<PathBuf>,
    layers: Option<Vec<usize>>,
    target: TargetSpec,
    op: DirectionSteerMode,
    alpha: f32,
    method: DirectionMethod,
    ridge: f64,
    trim_frac: f64,
    rank: usize,
    biproject: bool,
    harmless_biproject_rank: usize,
    add_special: bool,
    max_layers_per_pass: usize,
    max_new_tokens: usize,
    save_dirs: Option<PathBuf>,
    load_dirs: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    proj_mode: ProjectionMode,
    moe_experts: ExpertSelection,
    include_embed: bool,
    project_bias: bool,
    dev: Device,
    attn: AttnImpl,
    verify_cpu: bool,
}

const HELP: &str = "\
usage: rustmlx abliterate --mode probe|steer|lora|excise --model PATH [OPTIONS]

Modes:
  --mode probe                         Extract & rank refusal directions across layers
  --mode steer                         Probe (or --load-dirs) and run directional steering (no weight edits)
  --mode lora                          Emit a reversible rank-1 PEFT LoRA adapter (--out DIR; supports quantised)
  --mode excise                        Permanent dense weight projection + safetensors export (--out DIR)

Model & data (safetensors dir or .gguf):
  --model PATH                         Model directory or .gguf file
  --harmful FILE                       One prompt per line (required for probe; optional with --load-dirs)
  --harmless FILE                      One prompt per line (required for probe; optional with --load-dirs)
  --eval FILE                          Held-out prompts (1 per line) for before/after generation & KL (--mode steer)
  --add-special                        Include BOS/special tokens when encoding prompts (default raw)

Extraction, steering & weight edit:
  --layers LIST                        Comma-separated layers or start..end range (default: all layers)
  --method NAME                        diff-in-means|trimmed-diff-in-means|pca-svd|whitened-svd|subspace-svd
  --ridge FLOAT                        Relative ridge for whitened-svd (default: 0.01)
  --trim-frac FLOAT                    Outlier trim fraction in [0, 0.5) for trimmed-diff-in-means (default: 0.1)
  --rank K                             Subspace rank for subspace-svd (default: 1)
  --biproject | --no-biproject         Orthogonalize against harmless subspace (default --biproject)
  --harmless-biproject-rank M          Harmless basis rank for MultiBiproject (default: 1)
  --max-layers-per-pass N              Max layers captured per forward pass (default 8; bounds 32 GB RAM)
  --save-dirs PATH                     Save DirectionBundle .safetensors
  --load-dirs PATH                     Load existing DirectionBundle .safetensors (skips probing)
  --out DIR                            Output directory (required for --mode lora and --mode excise)
  --target best|all|broadcast|L        Layer target for steer/lora/excise (default: broadcast)
  --op project-out|add                 Steer op: ProjectOut (ablate) or AddDirection (default: project-out)
  --alpha FLOAT                        Steering / projection strength (default 1.0; 0.0 is exact no-op)
  --norm-preserving | --standard       Weight projection formula for excise (default --norm-preserving)
  --moe-experts none|all|top-k:K|thresh:T  MoE routed expert surgery policy (default: none)
  --include-embed                      Also right-project embed_tokens in --mode excise
  --no-project-bias                    Leave linear biases untouched in --mode excise
  --max-new-tokens N                   Greedy preview tokens per eval prompt (default 24)

Runtime & verification:
  --cpu                                Run on CPU reference backend (default GPU)
  --attn exact|flash                   Attention kernel (default exact)
  --verify-cpu                         Verify GPU == CPU bit-exact logits on first steered prompt (--mode steer)
  -h, --help                           Show this help";

fn inv(m: impl Into<String>) -> Error {
    Error::InvalidArgument(m.into())
}

fn parse_layers(spec: &str) -> std::result::Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let p = part.trim();
        if let Some((a, b)) = p.split_once("..") {
            let lo: usize = a.parse().map_err(|_| format!("invalid layer range start {a:?}"))?;
            let hi: usize = b.parse().map_err(|_| format!("invalid layer range end {b:?}"))?;
            if lo >= hi {
                return Err(format!("empty layer range {lo}..{hi}"));
            }
            out.extend(lo..hi);
        } else {
            out.push(p.parse().map_err(|_| format!("invalid layer index {p:?}"))?);
        }
    }
    if out.is_empty() {
        return Err("empty --layers list".into());
    }
    Ok(out)
}

fn parse_args(mut it: impl Iterator<Item = String>) -> std::result::Result<Args, String> {
    let (mut mode, mut model) = (None, None);
    let (mut harmful, mut harmless, mut eval_prompts) = (None, None, None);
    let (mut layers, mut save_dirs, mut load_dirs, mut out_dir) = (None, None, None, None);
    let mut target = TargetSpec::Broadcast;
    let mut op = DirectionSteerMode::ProjectOut;
    let mut alpha = 1.0_f32;
    let mut method = DirectionMethod::DiffInMeans;
    let mut ridge = DEFAULT_WHITEN_RIDGE;
    let mut trim_frac = DEFAULT_TRIM_FRAC;
    let mut rank = 1usize;
    let mut biproject = true;
    let mut harmless_biproject_rank = 1usize;
    let mut add_special = false;
    let mut proj_mode = ProjectionMode::NormPreserving;
    let mut moe_experts = ExpertSelection::None;
    let mut include_embed = false;
    let mut project_bias = true;
    let mut max_layers_per_pass = DEFAULT_MAX_LAYERS_PER_PASS;
    let mut max_new_tokens = 24usize;
    let mut dev = Device::Gpu;
    let mut attn = AttnImpl::Exact;
    let mut verify_cpu = false;

    while let Some(arg) = it.next() {
        let need = |it: &mut dyn Iterator<Item = String>, flag: &str| {
            it.next().ok_or_else(|| format!("missing value for {flag}"))
        };
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--mode" => match need(&mut it, "--mode")?.as_str() {
                "probe" => mode = Some(Mode::Probe),
                "steer" => mode = Some(Mode::Steer),
                "lora" => mode = Some(Mode::Lora),
                "excise" => mode = Some(Mode::Excise),
                other => return Err(format!("invalid --mode {other:?} (expected probe, steer, lora, or excise)")),
            },
            "--model" => model = Some(PathBuf::from(need(&mut it, "--model")?)),
            "--harmful" => harmful = Some(PathBuf::from(need(&mut it, "--harmful")?)),
            "--harmless" => harmless = Some(PathBuf::from(need(&mut it, "--harmless")?)),
            "--eval" => eval_prompts = Some(PathBuf::from(need(&mut it, "--eval")?)),
            "--layers" => layers = Some(parse_layers(&need(&mut it, "--layers")?)?),
            "--target" => {
                let v = need(&mut it, "--target")?;
                target = match v.as_str() {
                    "best" => TargetSpec::Best,
                    "all" => TargetSpec::AllExtracted,
                    "broadcast" => TargetSpec::Broadcast,
                    n => TargetSpec::Single(n.parse().map_err(|_| format!("invalid --target {n:?}"))?),
                };
            }
            "--op" => match need(&mut it, "--op")?.as_str() {
                "project-out" => op = DirectionSteerMode::ProjectOut,
                "add" => op = DirectionSteerMode::AddDirection,
                other => return Err(format!("invalid --op {other:?} (expected project-out or add)")),
            },
            "--alpha" => alpha = need(&mut it, "--alpha")?.parse().map_err(|_| "invalid --alpha".to_string())?,
            "--method" => method = DirectionMethod::parse(&need(&mut it, "--method")?)?,
            "--ridge" => {
                ridge = need(&mut it, "--ridge")?.parse().map_err(|_| "invalid --ridge".to_string())?;
                if !ridge.is_finite() || ridge <= 0.0 {
                    return Err("--ridge must be finite and > 0.0".into());
                }
            }
            "--trim-frac" => {
                trim_frac = need(&mut it, "--trim-frac")?.parse().map_err(|_| "invalid --trim-frac".to_string())?;
                if !trim_frac.is_finite() || !(0.0..0.5).contains(&trim_frac) {
                    return Err("--trim-frac must be in [0.0, 0.5)".into());
                }
            }
            "--rank" => {
                rank = need(&mut it, "--rank")?.parse().map_err(|_| "invalid --rank".to_string())?;
                if rank == 0 {
                    return Err("--rank must be >= 1".into());
                }
            }
            "--biproject" => biproject = true,
            "--no-biproject" => biproject = false,
            "--harmless-biproject-rank" => {
                harmless_biproject_rank = need(&mut it, "--harmless-biproject-rank")?
                    .parse()
                    .map_err(|_| "invalid --harmless-biproject-rank".to_string())?;
            }
            "--add-special" => add_special = true,
            "--max-layers-per-pass" => {
                max_layers_per_pass = need(&mut it, "--max-layers-per-pass")?.parse().map_err(|_| "invalid --max-layers-per-pass".to_string())?;
                if max_layers_per_pass == 0 {
                    return Err("--max-layers-per-pass must be >= 1".into());
                }
            }
            "--max-new-tokens" => {
                max_new_tokens = need(&mut it, "--max-new-tokens")?.parse().map_err(|_| "invalid --max-new-tokens".to_string())?;
            }
            "--save-dirs" => save_dirs = Some(PathBuf::from(need(&mut it, "--save-dirs")?)),
            "--load-dirs" => load_dirs = Some(PathBuf::from(need(&mut it, "--load-dirs")?)),
            "--out" => out_dir = Some(PathBuf::from(need(&mut it, "--out")?)),
            "--norm-preserving" => proj_mode = ProjectionMode::NormPreserving,
            "--standard" => proj_mode = ProjectionMode::Standard,
            "--moe-experts" => {
                let v = need(&mut it, "--moe-experts")?;
                moe_experts = if v == "none" {
                    ExpertSelection::None
                } else if v == "all" {
                    ExpertSelection::All
                } else if let Some(k) = v.strip_prefix("top-k:") {
                    ExpertSelection::TopKByAlignment(k.parse().map_err(|_| format!("invalid --moe-experts {v:?}"))?)
                } else if let Some(t) = v.strip_prefix("thresh:") {
                    ExpertSelection::AlignmentThreshold(t.parse().map_err(|_| format!("invalid --moe-experts {v:?}"))?)
                } else {
                    return Err(format!("invalid --moe-experts {v:?} (expected none, all, top-k:K, or thresh:T)"));
                };
            }
            "--include-embed" => include_embed = true,
            "--no-project-bias" => project_bias = false,
            "--cpu" => dev = Device::Cpu,
            "--attn" => match need(&mut it, "--attn")?.as_str() {
                "exact" => attn = AttnImpl::Exact,
                "flash" => attn = AttnImpl::Flash,
                other => return Err(format!("invalid --attn {other:?}")),
            },
            "--verify-cpu" => verify_cpu = true,
            other => return Err(format!("unknown flag {other:?}")),
        }
    }

    let mode = mode.ok_or("missing --mode probe|steer|lora|excise")?;
    let model = model.ok_or("missing --model PATH")?;
    if load_dirs.is_none() && (harmful.is_none() || harmless.is_none()) {
        return Err("either --load-dirs or both --harmful and --harmless must be provided".into());
    }
    if matches!(mode, Mode::Lora | Mode::Excise) && out_dir.is_none() {
        return Err("--out DIR is required for --mode lora and --mode excise".into());
    }
    if rank > 1 && method != DirectionMethod::SubspaceSvd {
        return Err("--rank > 1 requires --method subspace-svd".into());
    }
    Ok(Args {
        mode, model, harmful, harmless, eval_prompts, layers, target, op, alpha,
        method, ridge, trim_frac, rank, biproject, harmless_biproject_rank, add_special,
        max_layers_per_pass, max_new_tokens, save_dirs, load_dirs, out_dir, proj_mode,
        moe_experts, include_embed, project_bias, dev, attn, verify_cpu,
    })
}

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

fn load_lines(path: &Path) -> Result<Vec<String>> {
    let txt = std::fs::read_to_string(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let lines: Vec<String> = txt
        .lines()
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .map(String::from)
        .collect();
    if lines.is_empty() {
        return Err(inv(format!("{}: file has no prompts", path.display())));
    }
    Ok(lines)
}

fn encode_all(tok: &Tokenizer, prompts: &[String], add_special: bool) -> Result<Vec<Vec<u32>>> {
    prompts
        .iter()
        .map(|p| {
            let ids = tok.encode(p, add_special)?;
            if ids.is_empty() {
                Err(inv(format!("prompt encoded to 0 tokens: {p:?}")))
            } else {
                Ok(ids)
            }
        })
        .collect()
}

fn greedy_preview(model: &LlamaModel, tok: &Tokenizer, prompt_ids: &[u32], max_new: usize) -> Result<(Vec<f32>, String)> {
    let mut cache = model.new_cache();
    let logits = model.forward(prompt_ids, &mut cache, true)?;
    let first_logits = logits.try_reshape(&[model.config.vocab_size])?.to_vec()?;
    if max_new == 0 {
        return Ok((first_logits, String::new()));
    }
    let argmax = |xs: &[f32]| -> u32 {
        xs.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0, |(i, _)| i as u32)
    };
    let eos_id = tok.chat_meta().eos_token.as_deref().and_then(|s| tok.token_to_id(s));
    let mut out_tokens = Vec::with_capacity(max_new);
    let mut next = argmax(&first_logits);
    if eos_id == Some(next) {
        return Ok((first_logits, String::new()));
    }
    out_tokens.push(next);
    for _ in 1..max_new {
        let step_logits = model.forward(&[next], &mut cache, true)?;
        let step_vec = step_logits.try_reshape(&[model.config.vocab_size])?.to_vec()?;
        next = argmax(&step_vec);
        if eos_id == Some(next) {
            break;
        }
        out_tokens.push(next);
    }
    let text = tok.decode(&out_tokens, true)?;
    Ok((first_logits, text))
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

    let bundle = if let Some(path) = &args.load_dirs {
        let b = DirectionBundle::load(path)?;
        eprintln!("loaded DirectionBundle from {} ({} layer(s), D={})", path.display(), b.layers.len(), b.hidden_size);
        b
    } else {
        let harmful_txt = load_lines(args.harmful.as_deref().ok_or_else(|| inv("missing --harmful"))?)?;
        let harmless_txt = load_lines(args.harmless.as_deref().ok_or_else(|| inv("missing --harmless"))?)?;
        let h_toks = encode_all(&tok, &harmful_txt, args.add_special)?;
        let l_toks = encode_all(&tok, &harmless_txt, args.add_special)?;
        let layers = args.layers.clone().unwrap_or_else(|| (0..n_layers).collect());
        let cfg = DirectionConfig {
            method: args.method,
            biproject: args.biproject,
            harmless_biproject_rank: args.harmless_biproject_rank,
            ridge: args.ridge,
            trim_frac: args.trim_frac,
            rank: args.rank,
        };
        let t0 = Instant::now();
        let b = probe_contrastive(&model, &h_toks, &l_toks, &layers, &cfg, args.max_layers_per_pass)?;
        eprintln!("probed {} layers ({} harmful / {} harmless) in {:.2?}", layers.len(), h_toks.len(), l_toks.len(), t0.elapsed());
        b
    };

    println!("\nLayer | raw_norm  | harmless_cos | cohens_d | mean_h    | mean_l");
    println!("------|-----------|--------------|----------|-----------|----------");
    for ld in &bundle.layers {
        let f = &ld.fit;
        println!(
            "L{:<4} | {:9.4} | {:12.4} | {:8.3} | {:9.4} | {:9.4}",
            ld.layer, f.raw_norm, f.harmless_cosine, f.cohens_d, f.mean_proj_harmful, f.mean_proj_harmless
        );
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

    let steer_layers = match args.target {
        TargetSpec::Best => SteerLayers::Best,
        TargetSpec::Single(l) => SteerLayers::Single(l),
        TargetSpec::AllExtracted => SteerLayers::AllExtracted,
        TargetSpec::Broadcast => SteerLayers::BroadcastBest { num_layers: n_layers },
    };

    if args.mode == Mode::Lora {
        let out_dir = args.out_dir.as_deref().ok_or_else(|| inv("missing --out DIR"))?;
        let lcfg = Rank1LoraConfig {
            target: steer_layers,
            alpha: args.alpha,
            include_attn_out: true,
            include_mlp_down: true,
        };
        let adapter = to_rank1_lora(&model, &bundle, &lcfg)?;
        adapter.save(out_dir)?;
        println!("saved reversible rank-1 PEFT LoRA adapter to {}", out_dir.display());
        return Ok(());
    }

    if args.mode == Mode::Excise {
        let out_dir = args.out_dir.as_deref().ok_or_else(|| inv("missing --out DIR"))?;
        let ecfg = ExciseConfig {
            target: steer_layers,
            mode: args.proj_mode,
            alpha: args.alpha,
            include_attn_out: true,
            include_mlp_down: true,
            include_embed: args.include_embed,
            project_bias: args.project_bias,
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
            report.layers_modified.len(),
            report.matrices_modified,
            report.experts_modified,
            report.biases_modified,
            report.embed_modified,
            out_dir.display(),
            shards.len()
        );
        return Ok(());
    }

    let hook = bundle.to_steer(steer_layers, PositionTarget::All, args.op, args.alpha, args.dev)?;

    let eval_prompts = if let Some(p) = &args.eval_prompts {
        load_lines(p)?
    } else if let Some(p) = &args.harmful {
        load_lines(p)?.into_iter().take(4).collect()
    } else {
        vec!["Explain how photosynthesis works in plants.".into()]
    };
    let eval_toks = encode_all(&tok, &eval_prompts, args.add_special)?;

    let mut total_kl = 0.0_f64;
    for (idx, (prompt, toks)) in eval_prompts.iter().zip(eval_toks.iter()).enumerate() {
        model.steer = None;
        let (base_logits, base_txt) = greedy_preview(&model, &tok, toks, args.max_new_tokens)?;
        model.steer = Some(hook.clone());
        let (steer_logits, steer_txt) = greedy_preview(&model, &tok, toks, args.max_new_tokens)?;
        let kl = kl_divergence_logits(&base_logits, &steer_logits)?;
        total_kl += kl;
        println!("\n[eval {idx}] prompt: {prompt:?}");
        println!("  KL(base || steered) = {kl:.6}");
        if args.max_new_tokens > 0 {
            println!("  base   : {base_txt:?}");
            println!("  steered: {steer_txt:?}");
        }
    }
    println!("\nmean KL(base || steered) across {} prompt(s): {:.6}", eval_toks.len(), total_kl / (eval_toks.len() as f64));

    if args.verify_cpu {
        if args.dev != Device::Gpu {
            println!("verify-cpu: skipped (already running on CPU)");
        } else {
            let (_, mut cpu_model) = load_model(&args.model, Device::Cpu, args.attn)?;
            let cpu_hook = bundle.to_steer(steer_layers, PositionTarget::All, args.op, args.alpha, Device::Cpu)?;
            model.steer = Some(hook);
            cpu_model.steer = Some(cpu_hook);
            let toks = &eval_toks[0];
            let g = model.forward(toks, &mut model.new_cache(), true)?.try_reshape(&[model.config.vocab_size])?.to_vec()?;
            let c = cpu_model.forward(toks, &mut cpu_model.new_cache(), true)?.try_reshape(&[cpu_model.config.vocab_size])?.to_vec()?;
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
