//! `steer-poc` argument parsing: modes, the `Args` record, help text.

use rustmlx::steer::{ProcrustesConfig, ScaleMode};
use rustmlx::{AttnImpl, Device, Error};
use std::path::PathBuf;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode { Identity, CrossLayer, CrossModel }
impl Mode {
    pub fn as_str(self) -> &'static str {
        match self { Self::Identity => "identity", Self::CrossLayer => "cross-layer", Self::CrossModel => "cross-model" }
    }
}

pub struct Args {
    pub mode: Mode, pub donor: PathBuf, pub recip: PathBuf, pub dl: usize, pub rl: usize,
    pub calib: Option<PathBuf>, pub eval: Option<PathBuf>, pub allow_overlap: bool,
    pub d_sp: bool, pub r_sp: bool, pub cfg: ProcrustesConfig, pub alphas: Vec<f32>,
    pub top_k: usize, pub seed: u64, pub shift: isize, pub save_map: Option<PathBuf>, pub load_map: Option<PathBuf>,
    pub dev: Device, pub attn: AttnImpl, pub bench: usize, pub verify_cpu: bool,
}

pub fn inv(m: impl Into<String>) -> Error { Error::InvalidArgument(m.into()) }

const HELP: &str = "\
usage: rustmlx steer --mode identity|cross-layer|cross-model [OPTIONS]
Modes & models (safetensors dir or .gguf):
  --mode identity|cross-layer|cross-model
  --model PATH | --layer L             Model & layer (identity; cross-layer uses --model)
  --donor PATH | --recip PATH          Donor (loaded & dropped first) & recipient (cross-model)
  --donor-layer L1 | --recip-layer L2  Layer indices (cross-layer, cross-model)
Data & tokenization (embedded defaults):
  --calib FILE   Default: crates/rustmlx/examples/steer_data/calib.txt (1 or 2 tab cols)
  --eval FILE    Default: crates/rustmlx/examples/steer_data/eval.tsv (1, 3, or 4 tab cols)
  --allow-overlap                      Allow verbatim calib/eval overlap
  --add-special | --donor-add-special | --recip-add-special  Add specials (=true|=false; default raw)
Procrustes, controls & runtime:
  --centered | --uncentered            Center residuals before fit (default --centered)
  --scale norm|ls|none                 Global scale mode (default norm)
  --proper | --no-proper               det(R)=+1 when square dense (default --proper)
  --rank R                             Explicit factored rank override
  --alphas LIST                        Comma-separated alphas (default 0.0,0.25,0.5,0.75,1.0)
  --top-k K | --seed N                 Top-k overlap width (10), R_rand seed (0)
  --mismatch-shift K                   Cyclic shift of eval donor list (default 1; 0 disables)
  --save-map PATH | --load-map PATH    Save/load ProcrustesMap safetensors
  --cpu | --attn exact|flash           Device (default GPU), attention (default exact)
  --bench-iters N | --verify-cpu       Latency iters (5; 0 skips), two-point GPU vs CPU check
  -h, --help                           Show this help";

pub fn usage() {
    eprintln!("{HELP}");
}

pub fn parse_args(mut it: impl Iterator<Item = String>) -> std::result::Result<Args, String> {
    let (mut mode, mut model, mut donor, mut recip) = (None, None, None, None);
    let (mut layer, mut dl, mut rl) = (None, None, None);
    let (mut calib, mut eval, mut save_map, mut load_map) = (None, None, None, None);
    let (mut allow_overlap, mut add_sp, mut verify_cpu) = (false, false, false);
    let (mut d_sp, mut r_sp) = (None, None);
    let mut cfg = ProcrustesConfig { centered: true, proper_rotation: true, scale: ScaleMode::NormRatio, ..ProcrustesConfig::default() };
    let mut alphas = vec![0.0f32, 0.25, 0.5, 0.75, 1.0];
    let (mut top_k, mut seed, mut shift, mut bench) = (10usize, 0u64, 1isize, 5usize);
    let (mut dev, mut attn) = (Device::Gpu, AttnImpl::Exact);
    let pb = |n: &str, v: Option<&str>| match v {
        None | Some("true" | "1") => Ok(true), Some("false" | "0") => Ok(false),
        Some(x) => Err(format!("{n}: bad bool {x:?}")),
    };
    let bare = |n: &str, v: &Option<String>| if v.is_some() { Err(format!("{n} does not take a value")) } else { Ok(()) };
    while let Some(a) = it.next() {
        if a == "-h" || a == "--help" { println!("{HELP}"); std::process::exit(0); }
        let (n, inl) = match a.split_once('=') { Some((k, v)) => (k.to_string(), Some(v.to_string())), None => (a, None) };
        let mut val = || inl.clone().or_else(|| it.next()).ok_or_else(|| format!("{n} needs a value"));
        match n.as_str() {
            "--allow-overlap" => { bare(&n, &inl)?; allow_overlap = true; }
            "--add-special" => add_sp = pb(&n, inl.as_deref())?,
            "--donor-add-special" => d_sp = Some(pb(&n, inl.as_deref())?),
            "--recip-add-special" => r_sp = Some(pb(&n, inl.as_deref())?),
            "--verify-cpu" => { bare(&n, &inl)?; verify_cpu = true; }
            "--centered" => { bare(&n, &inl)?; cfg.centered = true; }
            "--uncentered" => { bare(&n, &inl)?; cfg.centered = false; }
            "--proper" => { bare(&n, &inl)?; cfg.proper_rotation = true; }
            "--no-proper" => { bare(&n, &inl)?; cfg.proper_rotation = false; }
            "--cpu" => { bare(&n, &inl)?; dev = Device::Cpu; }
            "--mode" => mode = Some(match val()?.as_str() {
                "identity" => Mode::Identity, "cross-layer" => Mode::CrossLayer, "cross-model" => Mode::CrossModel,
                v => return Err(format!("--mode: bad {v:?}")),
            }),
            "--model" => model = Some(PathBuf::from(val()?)), "--donor" => donor = Some(PathBuf::from(val()?)),
            "--recip" => recip = Some(PathBuf::from(val()?)), "--calib" => calib = Some(PathBuf::from(val()?)),
            "--eval" => eval = Some(PathBuf::from(val()?)), "--save-map" => save_map = Some(PathBuf::from(val()?)),
            "--load-map" => load_map = Some(PathBuf::from(val()?)),
            "--layer" => layer = Some(val()?.parse().map_err(|_| "--layer: bad usize")?),
            "--donor-layer" => dl = Some(val()?.parse().map_err(|_| "--donor-layer: bad usize")?),
            "--recip-layer" => rl = Some(val()?.parse().map_err(|_| "--recip-layer: bad usize")?),
            "--seed" => seed = val()?.parse().map_err(|_| "--seed: bad u64")?,
            "--mismatch-shift" => shift = val()?.parse().map_err(|_| "--mismatch-shift: bad isize")?,
            "--attn" => attn = val()?.parse().map_err(|_| "--attn: exact|flash")?,
            "--bench-iters" => bench = val()?.parse().map_err(|_| "--bench-iters: bad usize")?,
            "--top-k" => { top_k = val()?.parse().map_err(|_| "--top-k: bad usize")?; if top_k == 0 { return Err("--top-k >= 1".into()); } }
            "--rank" => { let r = val()?.parse().map_err(|_| "--rank: bad usize")?; if r == 0 { return Err("--rank >= 1".into()); } cfg.rank = Some(r); }
            "--scale" => cfg.scale = match val()?.as_str() {
                "norm" | "norm_ratio" => ScaleMode::NormRatio, "ls" | "least_squares" => ScaleMode::LeastSquares,
                "none" => ScaleMode::None, v => return Err(format!("--scale: bad {v:?}")),
            },
            "--alphas" => {
                alphas = val()?.split(',').map(|p| p.trim().parse::<f32>().map_err(|_| format!("--alphas: bad {p:?}"))).collect::<std::result::Result<_, _>>()?;
                if alphas.is_empty() || alphas.iter().any(|x| !x.is_finite()) { return Err("--alphas: finite list required".into()); }
            }
            _ => return Err(format!("unknown flag {n:?}")),
        }
    }
    let mode = mode.ok_or("--mode is required")?;
    if load_map.is_some() && save_map.is_some() { return Err("--load-map and --save-map are mutually exclusive".into()); }
    let (donor, recip, dl, rl) = match mode {
        Mode::Identity => {
            if load_map.is_some() || save_map.is_some() { return Err("--load-map/--save-map unused in identity".into()); }
            let (m, l) = (model.ok_or("identity needs --model")?, layer.ok_or("identity needs --layer")?);
            (m.clone(), m, l, l)
        }
        Mode::CrossLayer => {
            let m = model.ok_or("cross-layer needs --model")?;
            (m.clone(), m, dl.ok_or("needs --donor-layer")?, rl.ok_or("needs --recip-layer")?)
        }
        Mode::CrossModel => (donor.ok_or("needs --donor")?, recip.ok_or("needs --recip")?, dl.ok_or("needs --donor-layer")?, rl.ok_or("needs --recip-layer")?),
    };
    Ok(Args {
        mode, donor, recip, dl, rl, calib, eval, allow_overlap,
        d_sp: d_sp.unwrap_or(add_sp), r_sp: r_sp.unwrap_or(add_sp),
        cfg, alphas, top_k, seed, shift, save_map, load_map, dev, attn, bench, verify_cpu,
    })
}
