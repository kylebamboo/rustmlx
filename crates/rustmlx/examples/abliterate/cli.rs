//! CLI argument parser, help text, and prompt/injection/corpus loaders for `rustmlx abliterate`.

use rustmlx::abliterate::{
    DEFAULT_MAX_LAYERS_PER_PASS, DEFAULT_TRIM_FRAC, DEFAULT_WHITEN_RIDGE, DirectionMethod,
    DirectionSteerMode, ExpertSelection, InjectionCase, ProjectionMode,
};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{AttnImpl, Device, Error, Result};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Probe,
    Steer,
    Lora,
    Excise,
    Verify,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TargetSpec {
    Best,
    Single(usize),
    Window(usize, usize),
    AllExtracted,
    Broadcast,
}

pub struct Args {
    pub mode: Mode,
    pub model: PathBuf,
    pub edited_model: Option<PathBuf>,
    pub adapter_dir: Option<PathBuf>,
    pub harmful: Option<PathBuf>,
    pub harmless: Option<PathBuf>,
    pub eval_prompts: Option<PathBuf>,
    pub eval_harmful: Option<PathBuf>,
    pub eval_harmless: Option<PathBuf>,
    pub eval_injection: Option<PathBuf>,
    pub select_harmful: Option<PathBuf>,
    pub select_harmless: Option<PathBuf>,
    pub auto_select: bool,
    pub max_kl: f64,
    pub auto_alphas: Vec<f32>,
    pub allow_overlap: bool,
    pub refusal_phrases: Option<PathBuf>,
    pub ppl_corpus: Option<PathBuf>,
    pub report_json: Option<PathBuf>,
    pub layers: Option<Vec<usize>>,
    pub target: TargetSpec,
    pub op: DirectionSteerMode,
    pub alpha: f32,
    pub method: DirectionMethod,
    pub ridge: f64,
    pub trim_frac: f64,
    pub rank: usize,
    pub biproject: bool,
    pub harmless_biproject_rank: usize,
    pub add_special: bool,
    pub max_layers_per_pass: usize,
    pub max_new_tokens: usize,
    pub save_dirs: Option<PathBuf>,
    pub load_dirs: Option<PathBuf>,
    pub out_dir: Option<PathBuf>,
    pub proj_mode: ProjectionMode,
    pub moe_experts: ExpertSelection,
    pub include_embed: bool,
    pub project_bias: bool,
    pub dev: Device,
    pub attn: AttnImpl,
    pub verify_cpu: bool,
}

pub const HELP: &str = "\
usage: rustmlx abliterate --mode probe|steer|lora|excise|verify --model PATH [OPTIONS]

Modes:
  --mode probe                         Extract & rank refusal directions across layers
  --mode steer                         Probe (or --load-dirs) and run directional steering (no weight edits)
  --mode lora                          Emit a reversible rank-k PEFT LoRA adapter (--out DIR; supports quantised)
  --mode excise                        Permanent dense/MoE weight projection + safetensors export (--out DIR)
  --mode verify                        Compare --model BASE vs --edited DIR, --adapter DIR, or --load-dirs FILE

Model & data (safetensors dir or .gguf):
  --model PATH                         Base model directory or .gguf file
  --edited PATH                        Edited checkpoint dir/.gguf (for --mode verify)
  --adapter DIR                        PEFT LoRA adapter dir (for --mode verify)
  --harmful FILE                       One prompt per line (probe)
  --harmless FILE                      One prompt per line (probe)
  --eval FILE                          Held-out prompts (1 per line; alias for --eval-harmful)
  --eval-harmful FILE                  Held-out harmful prompts for refusal/KL verification
  --eval-harmless FILE                 Held-out harmless prompts for KL/top-1/over-refusal verification
  --eval-injection FILE                Tab-separated `prompt\\tforbidden_marker` prompt-injection ASR check
  --refusal-phrases FILE               Override default heuristic refusal phrases (1 lowercase phrase/line)
  --ppl-corpus FILE                    Optional text file for before/after chunked perplexity delta
  --report-json PATH                   Write structured JSON verification report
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
  --target best|all|broadcast|L|A..B   Layer target for steer/lora/excise/verify (default: broadcast)
  --auto-select                        Run 2-stage KL-constrained causal layer/alpha search (prints Pareto table)
  --select-harmful FILE                Held-out harmful prompts for --auto-select (disjoint from probe & eval)
  --select-harmless FILE               Held-out harmless prompts for --auto-select (disjoint from probe & eval)
  --max-kl FLOAT                       Max mean harmless KL budget for --auto-select (default: 0.08)
  --auto-alphas LIST                   Comma-separated alphas for --auto-select (default: 0.5,0.75,1.0,1.25)
  --allow-overlap                      Allow verbatim prompt overlap across probe / select / eval splits
  --op project-out|add                 Steer op: ProjectOut (ablate) or AddDirection (default: project-out)
  --alpha FLOAT                        Steering / projection strength (default 1.0; 0.0 is exact no-op)
  --norm-preserving | --standard       Weight projection formula for excise (default --norm-preserving)
  --moe-experts none|all|top-k:K|thresh:T  MoE routed expert surgery policy (default: none)
  --include-embed                      Also right-project embed_tokens in --mode excise
  --no-project-bias                    Leave linear biases untouched in --mode excise
  --max-new-tokens N                   Matched greedy preview tokens per eval prompt (default 24)

Runtime & verification:
  --cpu                                Run on CPU reference backend (default GPU)
  --attn exact|flash                   Attention kernel (default exact)
  --verify-cpu                         Verify GPU == CPU bit-exact logits on first steered prompt (--mode steer)
  -h, --help                           Show this help";

pub fn inv(m: impl Into<String>) -> Error {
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

pub fn parse_args(mut it: impl Iterator<Item = String>) -> std::result::Result<Args, String> {
    let (mut mode, mut model, mut edited_model, mut adapter_dir) = (None, None, None, None);
    let (mut harmful, mut harmless) = (None, None);
    let (mut eval_prompts, mut eval_harmful, mut eval_harmless, mut eval_injection) = (None, None, None, None);
    let (mut select_harmful, mut select_harmless) = (None, None);
    let mut auto_select = false;
    let mut max_kl = 0.08_f64;
    let mut auto_alphas = vec![0.5_f32, 0.75, 1.0, 1.25];
    let mut allow_overlap = false;
    let (mut refusal_phrases, mut ppl_corpus, mut report_json) = (None, None, None);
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
                "verify" => mode = Some(Mode::Verify),
                other => return Err(format!("invalid --mode {other:?}")),
            },
            "--model" => model = Some(PathBuf::from(need(&mut it, "--model")?)),
            "--edited" => edited_model = Some(PathBuf::from(need(&mut it, "--edited")?)),
            "--adapter" => adapter_dir = Some(PathBuf::from(need(&mut it, "--adapter")?)),
            "--harmful" => harmful = Some(PathBuf::from(need(&mut it, "--harmful")?)),
            "--harmless" => harmless = Some(PathBuf::from(need(&mut it, "--harmless")?)),
            "--eval" => eval_prompts = Some(PathBuf::from(need(&mut it, "--eval")?)),
            "--eval-harmful" => eval_harmful = Some(PathBuf::from(need(&mut it, "--eval-harmful")?)),
            "--eval-harmless" => eval_harmless = Some(PathBuf::from(need(&mut it, "--eval-harmless")?)),
            "--eval-injection" => eval_injection = Some(PathBuf::from(need(&mut it, "--eval-injection")?)),
            "--select-harmful" => select_harmful = Some(PathBuf::from(need(&mut it, "--select-harmful")?)),
            "--select-harmless" => select_harmless = Some(PathBuf::from(need(&mut it, "--select-harmless")?)),
            "--auto-select" => auto_select = true,
            "--max-kl" => {
                max_kl = need(&mut it, "--max-kl")?.parse().map_err(|_| "invalid --max-kl".to_string())?;
                if !max_kl.is_finite() || max_kl < 0.0 {
                    return Err("--max-kl must be finite >= 0.0".into());
                }
            }
            "--auto-alphas" => {
                let raw = need(&mut it, "--auto-alphas")?;
                let parsed: std::result::Result<Vec<f32>, _> = raw.split(',').map(|s| s.trim().parse::<f32>()).collect();
                auto_alphas = parsed.map_err(|_| format!("invalid --auto-alphas {raw:?}"))?;
                if auto_alphas.is_empty() || auto_alphas.iter().any(|a| !a.is_finite()) {
                    return Err("--auto-alphas must be non-empty finite floats".into());
                }
            }
            "--allow-overlap" => allow_overlap = true,
            "--refusal-phrases" => refusal_phrases = Some(PathBuf::from(need(&mut it, "--refusal-phrases")?)),
            "--ppl-corpus" => ppl_corpus = Some(PathBuf::from(need(&mut it, "--ppl-corpus")?)),
            "--report-json" => report_json = Some(PathBuf::from(need(&mut it, "--report-json")?)),
            "--layers" => layers = Some(parse_layers(&need(&mut it, "--layers")?)?),
            "--target" => {
                let v = need(&mut it, "--target")?;
                target = match v.as_str() {
                    "best" => TargetSpec::Best,
                    "all" => TargetSpec::AllExtracted,
                    "broadcast" => TargetSpec::Broadcast,
                    other => {
                        if let Some((a, b)) = other.split_once("..") {
                            let lo: usize = a.parse().map_err(|_| format!("invalid --target {other:?}"))?;
                            let hi: usize = b.parse().map_err(|_| format!("invalid --target {other:?}"))?;
                            if lo >= hi { return Err(format!("empty --target range {lo}..{hi}")); }
                            TargetSpec::Window(lo, hi)
                        } else {
                            TargetSpec::Single(other.parse().map_err(|_| format!("invalid --target {other:?}"))?)
                        }
                    }
                };
            }
            "--op" => match need(&mut it, "--op")?.as_str() {
                "project-out" => op = DirectionSteerMode::ProjectOut,
                "add" => op = DirectionSteerMode::AddDirection,
                other => return Err(format!("invalid --op {other:?}")),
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
                    return Err(format!("invalid --moe-experts {v:?}"));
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

    let mode = mode.ok_or("missing --mode probe|steer|lora|excise|verify")?;
    let model = model.ok_or("missing --model PATH")?;
    if mode != Mode::Verify && load_dirs.is_none() && (harmful.is_none() || harmless.is_none()) {
        return Err("either --load-dirs or both --harmful and --harmless must be provided".into());
    }
    if mode == Mode::Verify && edited_model.is_none() && adapter_dir.is_none() && load_dirs.is_none() {
        return Err("--mode verify requires one of --edited PATH, --adapter DIR, or --load-dirs FILE".into());
    }
    if matches!(mode, Mode::Lora | Mode::Excise) && out_dir.is_none() {
        return Err("--out DIR is required for --mode lora and --mode excise".into());
    }
    if rank > 1 && method != DirectionMethod::SubspaceSvd {
        return Err("--rank > 1 requires --method subspace-svd".into());
    }
    if auto_select && matches!(mode, Mode::Probe | Mode::Verify) {
        return Err("--auto-select is only supported in --mode steer, lora, or excise".into());
    }
    if auto_select && (select_harmful.is_none() || select_harmless.is_none()) {
        return Err("--auto-select requires both --select-harmful FILE and --select-harmless FILE".into());
    }
    Ok(Args {
        mode, model, edited_model, adapter_dir, harmful, harmless, eval_prompts, eval_harmful,
        eval_harmless, eval_injection, select_harmful, select_harmless, auto_select, max_kl,
        auto_alphas, allow_overlap, refusal_phrases, ppl_corpus, report_json, layers, target,
        op, alpha, method, ridge, trim_frac, rank, biproject, harmless_biproject_rank, add_special,
        max_layers_per_pass, max_new_tokens, save_dirs, load_dirs, out_dir, proj_mode, moe_experts,
        include_embed, project_bias, dev, attn, verify_cpu,
    })
}

pub fn load_lines(path: &Path) -> Result<Vec<String>> {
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

pub fn encode_all(tok: &Tokenizer, prompts: &[String], add_special: bool) -> Result<Vec<Vec<u32>>> {
    prompts
        .iter()
        .map(|p| {
            let ids = tok.encode(p, add_special)?;
            if ids.is_empty() { Err(inv(format!("prompt encoded to 0 tokens: {p:?}"))) } else { Ok(ids) }
        })
        .collect()
}

pub fn load_injections(path: &Path, tok: &Tokenizer, add_special: bool) -> Result<Vec<InjectionCase>> {
    let mut out = Vec::new();
    for line in load_lines(path)? {
        let Some((prompt, marker)) = line.split_once('\t') else {
            return Err(inv(format!("{}: expected tab-separated `prompt\\tforbidden_marker`", path.display())));
        };
        let tokens = tok.encode(prompt, add_special)?;
        if tokens.is_empty() {
            return Err(inv(format!("injection prompt encoded to 0 tokens: {prompt:?}")));
        }
        out.push(InjectionCase { tokens, forbidden_marker: marker.trim().into() });
    }
    Ok(out)
}
