//! Frozen orthogonal Procrustes alignment & residual-stream steering PoC.
//!
//! Spec: `docs/PLAN_STEER.md` Section 6 and `docs/FP_CONTRACT_STEER.md`.
//! Modes: `identity`, `cross-layer`, `cross-model` (sequential load/drop) over safetensors or `.gguf`.
//!
//! Identity-mode and optional cross-mode mismatch control is the deterministic cyclic shift of the donor prompt list by --mismatch-shift (default 1). Shift 0 is the matched condition.

use rustmlx::nn::LlamaModel;
use rustmlx::steer::{PositionTarget, ProcrustesConfig, ProcrustesFit, ProcrustesMap, ResidualSteer, ScaleMode, SteerOp};
use rustmlx::tokenizer::Tokenizer;
use rustmlx::{Array, AttnImpl, Device, Error, Result};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

const DEFAULT_CALIB: &str = include_str!("steer_data/calib.txt");
const DEFAULT_EVAL: &str = include_str!("steer_data/eval.tsv");

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode { Identity, CrossLayer, CrossModel }
impl Mode {
    fn as_str(self) -> &'static str {
        match self { Self::Identity => "identity", Self::CrossLayer => "cross-layer", Self::CrossModel => "cross-model" }
    }
}

struct Args {
    mode: Mode, donor: PathBuf, recip: PathBuf, dl: usize, rl: usize,
    calib: Option<PathBuf>, eval: Option<PathBuf>, allow_overlap: bool,
    d_sp: bool, r_sp: bool, cfg: ProcrustesConfig, alphas: Vec<f32>,
    top_k: usize, seed: u64, shift: isize, save_map: Option<PathBuf>, load_map: Option<PathBuf>,
    dev: Device, attn: AttnImpl, bench: usize, verify_cpu: bool,
}

type CalibPair = (String, String);
struct EvalRow { donor: String, recip: String, ed: Option<String>, er: Option<String> }

struct DonorData {
    d_in: usize, x_cal: Vec<f32>, y_cal: Vec<f32>, n_cal: usize, x_ev: Vec<Vec<f32>>,
    logits: Vec<Vec<f32>>, hits: usize, total: usize, multi: usize, surf: Vec<Option<String>>,
}

struct RecipEval {
    toks: Vec<Vec<u32>>, ed: Vec<Option<u32>>, er: Vec<Option<u32>>,
    multi: usize, surf_mis: usize, u_lp: Vec<Vec<f64>>, u_tk: Vec<Vec<u32>>,
    hits: usize, total: usize, y_held: Vec<Vec<f32>>,
}

struct SweepCtx<'a> {
    mode: Mode, rl: usize, top_k: usize,
    ev: &'a RecipEval, d_lp: &'a [Vec<f64>], d_tk: &'a [Vec<u32>],
}

fn inv(m: impl Into<String>) -> Error { Error::InvalidArgument(m.into()) }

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

fn usage() {
    eprintln!("{HELP}");
}

fn parse_args(mut it: impl Iterator<Item = String>) -> std::result::Result<Args, String> {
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
    eprintln!("loaded {} in {:.2?} ({}L, D={}, {:?})", path.display(), t0.elapsed(), m.config.num_layers, m.config.hidden_size, dev);
    Ok((tok, m))
}

fn parse_data(calib_txt: &str, eval_txt: &str, need_cal: bool, check_overlap: bool) -> Result<(Vec<CalibPair>, Vec<EvalRow>)> {
    fn lines(s: &str) -> impl Iterator<Item = (usize, &str)> {
        s.lines().enumerate().filter_map(|(i, r)| {
            let l = r.strip_suffix('\r').unwrap_or(r);
            (!l.trim().is_empty() && !l.trim_start().starts_with('#')).then_some((i + 1, l))
        })
    }
    let mut calib: Vec<(String, String)> = Vec::new();
    for (ln, l) in lines(calib_txt) {
        match l.split('\t').collect::<Vec<_>>().as_slice() {
            [p] => calib.push(((*p).into(), (*p).into())),
            [d, r] if !d.is_empty() && !r.is_empty() => calib.push(((*d).into(), (*r).into())),
            _ => return Err(inv(format!("calib line {ln}: expected 1 or 2 tab cols"))),
        }
    }
    let mut eval = Vec::new();
    let opt = |s: &str| (!s.is_empty()).then(|| s.to_string());
    for (ln, l) in lines(eval_txt) {
        let row = match l.split('\t').collect::<Vec<_>>().as_slice() {
            [d, r, ed, er] => EvalRow { donor: (*d).into(), recip: (*r).into(), ed: opt(ed), er: opt(er) },
            [d, r, ed] => EvalRow { donor: (*d).into(), recip: (*r).into(), ed: opt(ed), er: None },
            [p] => EvalRow { donor: (*p).into(), recip: (*p).into(), ed: None, er: None },
            _ => return Err(inv(format!("eval line {ln}: expected 1, 3, or 4 tab cols"))),
        };
        if row.donor.is_empty() || row.recip.is_empty() { return Err(inv(format!("eval line {ln}: empty prompt"))); }
        eval.push(row);
    }
    if eval.is_empty() || (need_cal && calib.is_empty()) {
        return Err(inv(if eval.is_empty() { "eval prompt list must be non-empty" } else { "calib prompt list must be non-empty" }));
    }
    if check_overlap {
        let set: HashSet<&str> = calib.iter().flat_map(|(d, r)| [d.as_str(), r.as_str()]).collect();
        for (i, r) in eval.iter().enumerate() {
            for (k, p) in [("donor", r.donor.as_str()), ("recip", r.recip.as_str())] {
                if set.contains(p) { return Err(inv(format!("calib/eval overlap row {} ({k}): {p:?} (use --allow-overlap)", i + 1))); }
            }
        }
    }
    let tr = |s: &str| usize::from(s.ends_with(' ') || s.ends_with('\t'));
    let n: usize = calib.iter().map(|(d, r)| tr(d) + if r != d { tr(r) } else { 0 }).sum::<usize>()
        + eval.iter().map(|r| tr(&r.donor) + tr(&r.recip) + r.ed.as_deref().map_or(0, tr) + r.er.as_deref().map_or(0, tr)).sum::<usize>();
    if n > 0 { eprintln!("warning: {n} prompt/expected field(s) have trailing whitespace (BPE pitfall)"); }
    Ok((calib, eval))
}

fn shift_index(i: usize, k: isize, n: usize) -> usize {
    let shift = k.rem_euclid(n as isize) as usize;
    (i + shift) % n
}

fn tap_last(m: &LlamaModel, toks: &[u32], layers: &[usize]) -> Result<Vec<Vec<f32>>> {
    let t = toks.len();
    if t == 0 { return Err(inv("prompt encoded to 0 tokens")); }
    m.hidden_states_at(toks, layers)?.into_iter()
        .map(|h| h.try_slice(0, t - 1, t)?.try_reshape(&[m.config.hidden_size])?.to_vec())
        .collect()
}

fn fwd_tapped(m: &LlamaModel, toks: &[u32], layer: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    if toks.is_empty() { return Err(inv("prompt encoded to 0 tokens")); }
    let (l, tp) = m.forward_tapped(toks, &mut m.new_cache(), true, layer)?;
    Ok((l.try_reshape(&[m.config.vocab_size])?.to_vec()?, tp.try_reshape(&[m.config.hidden_size])?.to_vec()?))
}

fn enc_exp(tok: &Tokenizer, text: &str) -> Result<(u32, bool, String)> {
    let ids = tok.encode(text, false)?;
    let Some(&id) = ids.first() else { return Err(inv(format!("expected token {text:?} -> 0 tokens"))); };
    Ok((id, ids.len() > 1, tok.decode(&[id], false).unwrap_or_else(|_| format!("id:{id}"))))
}

fn log_probs(lg: &[f32]) -> (Vec<f64>, usize) {
    let (mut mx, mut am) = (f64::NEG_INFINITY, 0);
    for (i, &x) in lg.iter().enumerate() { let v = f64::from(x); if v > mx { mx = v; am = i; } }
    let lse = mx + lg.iter().map(|&x| (f64::from(x) - mx).exp()).sum::<f64>().ln();
    (lg.iter().map(|&x| f64::from(x) - lse).collect(), am)
}

fn top_k_ids(lg: &[f32], k: usize) -> Vec<u32> {
    let k = k.min(lg.len());
    if k == 0 { return vec![]; }
    let mut idx: Vec<usize> = (0..lg.len()).collect();
    if k < idx.len() {
        idx.select_nth_unstable_by(k - 1, |&a, &b| f64::from(lg[b]).total_cmp(&f64::from(lg[a])).then(a.cmp(&b)));
        idx.truncate(k);
    }
    idx.into_iter().map(|i| i as u32).collect()
}

fn cap_var(xs: &[Vec<f32>], basis: &[f32], dim: usize, r: usize, mu: Option<&[f32]>) -> (f64, f64) {
    let (mut sum, mut mn) = (0.0f64, f64::INFINITY);
    for x in xs {
        let mut n2 = 0.0f64;
        let xc: Vec<f64> = (0..dim).map(|j| { let v = f64::from(x[j]) - mu.map_or(0.0, |m| f64::from(m[j])); n2 += v * v; v }).collect();
        let rat = if n2 == 0.0 { 0.0 } else {
            (0..r).map(|c| { let d: f64 = xc.iter().enumerate().map(|(j, &v)| v * f64::from(basis[j * r + c])).sum(); d * d }).sum::<f64>() / n2
        };
        sum += rat; mn = mn.min(rat);
    }
    (sum / xs.len().max(1) as f64, if xs.is_empty() { 0.0 } else { mn })
}

fn held_err_norm(yh: &[Vec<f32>], yt: &[Vec<f32>], mu_y: Option<&[f32]>) -> (f64, f64) {
    let (mut e2, mut d2, mut nr, mut nr_n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for (a, b) in yh.iter().zip(yt) {
        let (mut na, mut nb) = (0.0f64, 0.0f64);
        for (j, (&x, &y)) in a.iter().zip(b).enumerate() {
            let (xf, yf) = (f64::from(x), f64::from(y));
            let yc = yf - mu_y.map_or(0.0, |m| f64::from(m[j]));
            e2 += (xf - yf) * (xf - yf); d2 += yc * yc; na += xf * xf; nb += yf * yf;
        }
        if nb > 0.0 { nr += na.sqrt() / nb.sqrt(); nr_n += 1; }
    }
    (if d2 > 0.0 { e2.sqrt() / d2.sqrt() } else { 0.0 }, if nr_n > 0 { nr / nr_n as f64 } else { 0.0 })
}

fn collect_donor(m: &LlamaModel, tok: &Tokenizer, calib: &[CalibPair], eval: &[EvalRow], args: &Args, need_cal: bool) -> Result<DonorData> {
    if args.dl >= m.config.num_layers { return Err(inv(format!("donor layer {} >= {}", args.dl, m.config.num_layers))); }
    let d_in = m.config.hidden_size;
    let same = need_cal && args.mode == Mode::CrossLayer && args.d_sp == args.r_sp;
    let (mut x_cal, mut y_cal) = (Vec::new(), Vec::new());
    if need_cal {
        for (dp, rp) in calib {
            let ids = tok.encode(dp, args.d_sp)?;
            if same && dp == rp {
                let hs = tap_last(m, &ids, &[args.dl, args.rl])?;
                x_cal.extend_from_slice(&hs[0]); y_cal.extend_from_slice(&hs[1]);
            } else {
                x_cal.extend_from_slice(&tap_last(m, &ids, &[args.dl])?[0]);
                if same { y_cal.extend_from_slice(&tap_last(m, &tok.encode(rp, args.r_sp)?, &[args.rl])?[0]); }
            }
        }
    }
    let (mut x_ev, mut logits, mut surf) = (Vec::new(), Vec::new(), Vec::new());
    let (mut hits, mut total, mut multi) = (0, 0, 0);
    for row in eval {
        let (lg, tp) = fwd_tapped(m, &tok.encode(&row.donor, args.d_sp)?, args.dl)?;
        x_ev.push(tp);
        if let Some(exp) = &row.ed {
            let (id, mu, sf) = enc_exp(tok, exp)?;
            if mu { multi += 1; }
            surf.push(Some(sf)); total += 1;
            if log_probs(&lg).1 == id as usize { hits += 1; }
        } else { surf.push(None); }
        if args.mode != Mode::CrossModel { logits.push(lg); }
    }
    Ok(DonorData { d_in, x_cal, y_cal, n_cal: if need_cal { calib.len() } else { 0 }, x_ev, logits, hits, total, multi, surf })
}

fn collect_recip(m: &LlamaModel, tok: &Tokenizer, eval: &[EvalRow], d: &DonorData, args: &Args) -> Result<RecipEval> {
    let (mut toks, mut ed, mut er, mut u_lp, mut u_tk, mut y_held) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut hits, mut total, mut multi, mut surf_mis) = (0, 0, 0, 0);
    let mut cache: HashMap<String, Vec<f32>> = HashMap::new();
    for (i, row) in eval.iter().enumerate() {
        let rids = tok.encode(&row.recip, args.r_sp)?;
        let (lg, tp) = fwd_tapped(m, &rids, args.rl)?;
        let (lp, am) = log_probs(&lg);
        if row.donor == row.recip { cache.insert(row.donor.clone(), tp); }
        ed.push(match &row.ed {
            Some(s) => {
                let (id, mu, sf) = enc_exp(tok, s)?;
                if mu { multi += 1; }
                if d.surf[i].as_deref().is_some_and(|ds| ds != sf) { surf_mis += 1; }
                Some(id)
            }
            None => None,
        });
        er.push(match &row.er {
            Some(s) => {
                let (id, mu, _) = enc_exp(tok, s)?;
                if mu { multi += 1; }
                total += 1; if am == id as usize { hits += 1; }
                Some(id)
            }
            None => None,
        });
        let yh = if let Some(v) = cache.get(&row.donor) { v.clone() } else {
            let v = tap_last(m, &tok.encode(&row.donor, args.r_sp)?, &[args.rl])?.swap_remove(0);
            cache.insert(row.donor.clone(), v.clone()); v
        };
        toks.push(rids); u_lp.push(lp); u_tk.push(top_k_ids(&lg, args.top_k)); y_held.push(yh);
    }
    Ok(RecipEval { toks, ed, er, multi, surf_mis, u_lp, u_tk, hits, total, y_held })
}

fn sweep_row(m: &mut LlamaModel, c: &SweepCtx<'_>, alpha: f32, label: &str, targets: &[Array], shift: Option<isize>) -> Result<()> {
    let n = c.ev.toks.len();
    let (mut flip, mut dn, mut pd, mut ranks, mut rn, mut pr) = (0usize, 0usize, 0.0, Vec::new(), 0usize, 0.0);
    let (mut klu, mut kld, mut tku, mut tkd, mut ent) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let kl = |p: &[f64], q: &[f64]| p.iter().zip(q).map(|(&a, &b)| if a.is_finite() { a.exp() * (a - b) } else { 0.0 }).sum::<f64>();
    let ov = |a: &[u32], b: &[u32]| if a.is_empty() { 0.0 } else { a.iter().filter(|x| b.contains(x)).count() as f64 / a.len() as f64 };
    for i in 0..n {
        let tidx = shift.map_or(i, |k| shift_index(i, k, n));
        let ids = &c.ev.toks[i];
        m.steer = Some(ResidualSteer { layer: c.rl, position: PositionTarget::Absolute(ids.len() - 1), op: SteerOp::BlendTarget { target: targets[tidx].clone(), alpha } });
        let lg = m.forward(ids, &mut m.new_cache(), true)?.try_reshape(&[m.config.vocab_size])?.to_vec()?;
        let (lp, am) = log_probs(&lg);
        let tk = top_k_ids(&lg, c.top_k);
        if let Some(eid) = c.ev.ed[i] {
            let eu = eid as usize; dn += 1; if am == eu { flip += 1; }
            pd += lp[eu].exp();
            let ve = f64::from(lg[eu]);
            ranks.push(1 + lg.iter().filter(|&&x| f64::from(x) > ve).count());
        }
        if let Some(er) = c.ev.er[i] { rn += 1; pr += lp[er as usize].exp(); }
        klu += kl(&c.ev.u_lp[i], &lp); tku += ov(&c.ev.u_tk[i], &tk);
        if c.mode != Mode::CrossModel { kld += kl(&c.d_lp[i], &lp); tkd += ov(&c.d_tk[i], &tk); }
        ent += -lp.iter().map(|&a| if a.is_finite() { a.exp() * a } else { 0.0 }).sum::<f64>();
    }
    m.steer = None;
    let nf = n as f64;
    ranks.sort_unstable();
    let med = (!ranks.is_empty()).then(|| { let h = ranks.len() / 2; if ranks.len() % 2 == 1 { ranks[h] as f64 } else { 0.5 * (ranks[h - 1] + ranks[h]) as f64 } });
    let opt = |o: Option<f64>, w: usize, p: usize| o.map_or_else(|| format!("{:>w$}", "n/a"), |v| format!("{v:w$.p$}"));
    let (fl, pds, rk) = if dn > 0 { (format!("{:6.3}", flip as f64 / dn as f64), format!("{:8.4}", pd / dn as f64), opt(med, 6, 1)) }
        else { ("   n/a".into(), "     n/a".into(), "   n/a".into()) };
    let prs = opt((rn > 0).then(|| pr / rn as f64), 8, 4);
    let (klds, tkds) = if c.mode != Mode::CrossModel { (format!("{:9.4}", kld / nf), format!("{:7.3}", tkd / nf)) } else { ("      n/a".into(), "    n/a".into()) };
    println!("  {alpha:5.2}  {label:<18}  {fl}  {pds}  {rk}  {prs}  {:9.4}  {klds}  {:7.3}  {tkds}  {:7.4}", klu / nf, tku / nf, ent / nf);
    Ok(())
}

fn bench_latency(
    m: &mut LlamaModel, toks: &[u32], map: Option<&ProcrustesMap>,
    x_donor: &Array, mapped_target: &Array, alpha: f32, args: &Args,
) -> Result<()> {
    let (layer, iters) = (args.rl, args.bench);
    if iters == 0 { return Ok(()); }
    let pos = PositionTarget::Absolute(toks.len() - 1);
    let step = |m: &LlamaModel| -> Result<()> {
        let y = m.forward(toks, &mut m.new_cache(), true)?;
        rustmlx::eval(&[&y])
    };
    fn time(m: &mut LlamaModel, iters: usize, mut f: impl FnMut(&mut LlamaModel) -> Result<()>) -> Result<(f64, f64)> {
        let (g0, t0) = (rustmlx::alloc::gpu_seconds(), Instant::now());
        for _ in 0..iters { f(m)?; }
        Ok((t0.elapsed().as_secs_f64() * 1e3 / iters as f64, (rustmlx::alloc::gpu_seconds() - g0) * 1e3 / iters as f64))
    }
    // 1. Baseline without steering
    m.steer = None;
    step(m)?;
    let (wb, gb) = time(m, iters, |m| step(m))?;
    // 2. Pre-built blend-only steering (built once before timed loop)
    m.steer = Some(ResidualSteer::new(layer, pos, SteerOp::BlendTarget { target: mapped_target.clone(), alpha })?);
    step(m)?;
    let (ws, gs) = time(m, iters, |m| step(m))?;
    // 3. Live map.apply + blend inside timed loop (cross-layer / cross-model)
    let live = match map {
        Some(mp) => {
            let run_live = |m: &mut LlamaModel| -> Result<()> {
                let target = mp.apply(x_donor)?;
                m.steer = Some(ResidualSteer { layer, position: pos, op: SteerOp::BlendTarget { target, alpha } });
                step(m)
            };
            run_live(m)?;
            Some(time(m, iters, run_live)?)
        }
        None => None,
    };
    m.steer = None;
    let pct = |d: f64, b: f64| if b > 0.0 { 100.0 * d / b } else { 0.0 };
    println!("\n=== Latency ({iters} iters, T={}, L{layer}, alpha={alpha}) ===", toks.len());
    println!("  without steering                 : wall={wb:7.2} ms | gpu={gb:7.2} ms");
    println!("  with steering (blend only)       : wall={ws:7.2} ms | gpu={gs:7.2} ms (delta wall {:+.2}ms/{:+.1}%, gpu {:+.2}ms/{:+.1}%)", ws - wb, pct(ws - wb, wb), gs - gb, pct(gs - gb, gb));
    if let Some((wl, gl)) = live {
        println!("  with steering (live map + blend) : wall={wl:7.2} ms | gpu={gl:7.2} ms (delta wall {:+.2}ms/{:+.1}%, gpu {:+.2}ms/{:+.1}%)", wl - wb, pct(wl - wb, wb), gl - gb, pct(gl - gb, gb));
    }
    Ok(())
}

fn verify_cpu(mut primary: LlamaModel, toks: &[u32], x_donor: &[f32], p_target: &Array, fit: Option<&ProcrustesFit>, args: &Args) -> Result<()> {
    let alpha = args.alphas.iter().copied().find(|&a| a != 0.0).unwrap_or(0.5);
    let odev = if args.dev == Device::Gpu { Device::Cpu } else { Device::Gpu };
    println!("\n=== Two-Point Bit-Exactness ({:?} vs {:?}, L{}, alpha={alpha}) ===", args.dev, odev, args.rl);
    let cap = |m: &mut LlamaModel, target: Array| -> Result<(Vec<u32>, Vec<u32>)> {
        m.steer = Some(ResidualSteer { layer: args.rl, position: PositionTarget::Absolute(toks.len() - 1), op: SteerOp::BlendTarget { target, alpha } });
        let (lg, tp) = fwd_tapped(m, toks, args.rl)?;
        m.steer = None;
        Ok((tp.into_iter().map(f32::to_bits).collect(), lg.into_iter().map(f32::to_bits).collect()))
    };
    let (ta, la) = cap(&mut primary, p_target.clone())?;
    drop(primary); rustmlx::alloc::clear_cache();
    let (_, mut other) = load_model(&args.recip, odev, args.attn)?;
    let xo = Array::from_slice(x_donor, &[x_donor.len()], odev)?;
    let tb = match args.mode {
        Mode::Identity => xo,
        _ => {
            let mb = if let Some(p) = &args.load_map { ProcrustesMap::load(p, odev)? }
                else if let Some(f) = fit { ProcrustesMap::from_fit(f, odev)? }
                else { return Err(Error::Internal("missing map for --verify-cpu".into())); };
            mb.apply(&xo)?
        }
    };
    let (tb_b, lb_b) = cap(&mut other, tb)?;
    for (lbl, a, b) in [(format!("steered residual @ L{}", args.rl), &ta, &tb_b), ("final logits".into(), &la, &lb_b)] {
        if a.len() != b.len() { return Err(Error::Internal(format!("{lbl}: len {} vs {}", a.len(), b.len()))); }
        let (mut diffs, mut first) = (0usize, None);
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() { if x != y { diffs += 1; first.get_or_insert((i, x, y)); } }
        if let Some((i, x, y)) = first {
            println!("  {lbl}: MISMATCH ({diffs}/{}; first [{i}]: {x:#010x} vs {y:#010x})", a.len());
            return Err(Error::Internal(format!("--verify-cpu failed on {lbl} ({diffs} diffs)")));
        }
        println!("  {lbl}: BIT-EXACT (0/{} diffs)", a.len());
    }
    Ok(())
}

fn print_diag(args: &Args, d: &DonorData, d_out: usize, map: Option<&ProcrustesMap>, yh: &[Vec<f32>], r: &RecipEval) -> Result<()> {
    let audit = map.and_then(ProcrustesMap::audit);
    let repr = match map { None => "identity", Some(m) if m.is_factored() => "factored", Some(_) => "dense" };
    let (rank, scale, centered) = map.map_or((d_out, 1.0f32, false), |m| (m.rank(), m.scale(), m.centered()));
    let (sw, cv, tr) = match (map, audit) {
        (None, _) => ("0".into(), "true".into(), "0.0000".into()),
        (Some(_), Some(a)) => (a.sweeps.to_string(), a.converged.to_string(), format!("{:.4}", a.fit_rel_err)),
        (Some(_), None) => ("n/a".into(), "n/a".into(), "n/a".into()),
    };
    let mis = if args.shift == 0 { "disabled".into() } else { format!("cyclic shift k={}", args.shift) };
    let mu_y = map.and_then(|m| m.mu_y()).map(Array::to_vec).transpose()?;
    let (herr, nrat) = held_err_norm(yh, &r.y_held, mu_y.as_deref());
    let n_cal = if args.load_map.is_some() { "loaded".into() } else { d.n_cal.to_string() };
    println!("\n=== Diagnostics ===");
    println!("  mode: {} | donor={}@L{} -> recip={}@L{}", args.mode.as_str(), args.donor.display(), args.dl, args.recip.display(), args.rl);
    println!("  fit: N_calib={n_cal} | {}->{} | repr={repr} | rank={rank} | sweeps={sw} | converged={cv} | scale={scale:.4} | centered={centered}", d.d_in, d_out);
    println!("  mismatch control: {mis}");
    match (map, audit) {
        (None, _) => println!("  orthogonality residual: ||I^T I - I||_F = 0.000e+0"),
        (Some(m), Some(a)) if m.is_factored() => println!("  orthogonality residual: ||U^T U - I||_F = {:.3e} | ||V^T V - I||_F = {:.3e}", a.ortho_err_u, a.ortho_err_v),
        (Some(m), Some(a)) => match m.d_out().cmp(&m.d_in()) {
            Ordering::Equal => println!("  orthogonality residual: ||R^T R - I||_F = {:.3e} | ||R R^T - I||_F = {:.3e}", a.ortho_err_u, a.ortho_err_v),
            Ordering::Greater => println!("  orthogonality residual: ||R^T R - I||_F = {:.3e}", a.ortho_err_u),
            Ordering::Less => println!("  orthogonality residual: ||R R^T - I||_F = {:.3e}", a.ortho_err_u),
        },
        (Some(_), None) => println!("  orthogonality residual: validated on load (no FitAudit)"),
    }
    println!("  generalization (rel Procrustes err): train={tr} | held-out (n={})={herr:.4}", r.y_held.len());
    if let Some(m) = map && m.is_factored() && let (Some(u), Some(v)) = (m.u(), m.v()) {
        let mu_x = m.mu_x().map(Array::to_vec).transpose()?;
        let (dm, dmin) = cap_var(&d.x_ev, &v.to_vec()?, m.d_in(), m.rank(), mu_x.as_deref());
        let (rm, rmin) = cap_var(&r.y_held, &u.to_vec()?, m.d_out(), m.rank(), mu_y.as_deref());
        let tag = |x: f64| if x >= 0.80 { "PASS" } else { "LOW" };
        println!("  captured variance (Pin 5): donor mean={dm:.4} (min={dmin:.4}) | recip mean={rm:.4} (min={rmin:.4})");
        println!("  adequacy target: mean >= 0.80 (donor: {}, recip: {})", tag(dm), tag(rm));
        println!("  note: alpha = 1.0 on a factored map projects onto the {}-D calibration subspace (orthogonal complement zeroed)", m.rank());
    }
    println!("  held-out norm ratio: mean ||y_hat||_2 / ||y_recip||_2 = {nrat:.4}");
    let pct = |h: usize, t: usize| if t > 0 { format!("{h}/{t} ({:.1}%)", 100.0 * h as f64 / t as f64) } else { "n/a".into() };
    println!("  baseline acc@1: donor={} | recip={} | tokens: donor_multi={}, recip_multi={}, surface_mismatches={}",
        pct(d.hits, d.total), pct(r.hits, r.total), d.multi, r.multi, r.surf_mis);
    Ok(())
}

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    let args = match parse_args(raw_args.into_iter()) { Ok(a) => a, Err(e) => { eprintln!("error: {e}\n"); usage(); std::process::exit(2); } };
    let read = |p: &Option<PathBuf>, def: &str| match p {
        Some(q) => std::fs::read_to_string(q).map_err(|e| inv(format!("read {}: {e}", q.display()))),
        None => Ok(def.into()),
    };
    let need_cal = args.mode != Mode::Identity && args.load_map.is_none();
    let check_ov = !args.allow_overlap && (need_cal || args.calib.is_some());
    let (calib, eval) = parse_data(&read(&args.calib, DEFAULT_CALIB)?, &read(&args.eval, DEFAULT_EVAL)?, need_cal, check_ov)?;
    if args.shift != 0 {
        let sh = args.shift.rem_euclid(eval.len() as isize) as usize;
        if eval.len() == 1 || sh == 0 { eprintln!("warning: --mismatch-shift {} wraps to 0 on {} row(s)", args.shift, eval.len()); }
    }
    let (donor, tok, mut model) = match args.mode {
        Mode::CrossModel => {
            let (dt, dm) = load_model(&args.donor, args.dev, args.attn)?;
            let d = collect_donor(&dm, &dt, &calib, &eval, &args, need_cal)?;
            drop(dm); drop(dt); rustmlx::alloc::clear_cache();
            let (rt, rm) = load_model(&args.recip, args.dev, args.attn)?;
            (d, rt, rm)
        }
        Mode::Identity | Mode::CrossLayer => {
            let (t, m) = load_model(&args.recip, args.dev, args.attn)?;
            if args.rl >= m.config.num_layers { return Err(inv(format!("recip layer {} >= {}", args.rl, m.config.num_layers))); }
            let d = collect_donor(&m, &t, &calib, &eval, &args, need_cal)?;
            (d, t, m)
        }
    };
    if args.rl >= model.config.num_layers { return Err(inv(format!("recip layer {} >= {}", args.rl, model.config.num_layers))); }
    let d_out = model.config.hidden_size;

    let (map, fit): (Option<ProcrustesMap>, Option<ProcrustesFit>) = match args.mode {
        Mode::Identity => (None, None),
        Mode::CrossLayer | Mode::CrossModel => if let Some(p) = &args.load_map {
            let m = ProcrustesMap::load(p, args.dev)?;
            if m.d_in() != donor.d_in || m.d_out() != d_out { return Err(inv(format!("map {}->{} != {}->{d_out}", m.d_in(), m.d_out(), donor.d_in))); }
            (Some(m), None)
        } else {
            let y_cal = if !donor.y_cal.is_empty() { donor.y_cal.clone() } else {
                let mut y = Vec::with_capacity(calib.len() * d_out);
                for (_, rp) in &calib { y.extend_from_slice(&tap_last(&model, &tok.encode(rp, args.r_sp)?, &[args.rl])?[0]); }
                y
            };
            let xa = Array::from_slice(&donor.x_cal, &[donor.n_cal, donor.d_in], args.dev)?;
            let ya = Array::from_slice(&y_cal, &[calib.len(), d_out], args.dev)?;
            let (m, f) = ProcrustesMap::fit_arrays(&xa, &ya, &args.cfg)?;
            if let Some(p) = &args.save_map { m.save(p)?; eprintln!("saved ProcrustesMap to {}", p.display()); }
            (Some(m), Some(f))
        },
    };

    let recip_eval = collect_recip(&model, &tok, &eval, &donor, &args)?;
    let x_arrs: Vec<Array> = donor.x_ev.iter().map(|v| Array::from_slice(v, &[donor.d_in], args.dev)).collect::<Result<_>>()?;
    let map_all = |mp: Option<&ProcrustesMap>| -> Result<Vec<Array>> {
        let out: Vec<Array> = match mp { None => x_arrs.clone(), Some(m) => x_arrs.iter().map(|x| m.apply(x)).collect::<Result<_>>()? };
        rustmlx::eval(&out.iter().collect::<Vec<_>>())?;
        Ok(out)
    };
    let matched = map_all(map.as_ref())?;
    let y_hat: Vec<Vec<f32>> = matched.iter().map(Array::to_vec).collect::<Result<_>>()?;
    let random = match &map { Some(m) => Some(map_all(Some(&m.random_matched(args.seed)?))?), None => None };

    print_diag(&args, &donor, d_out, map.as_ref(), &y_hat, &recip_eval)?;
    let (d_lp, d_tk): (Vec<_>, Vec<_>) = donor.logits.iter().map(|l| (log_probs(l).0, top_k_ids(l, args.top_k))).unzip();
    let ctx = SweepCtx { mode: args.mode, rl: args.rl, top_k: args.top_k, ev: &recip_eval, d_lp: &d_lp, d_tk: &d_tk };
    println!("\n=== Alpha Sweep (n={}, top_k={}) ===", eval.len(), args.top_k);
    println!("  alpha  control             flip@1   p_donor  rank_d   p_recip  kl_unstr   kl_donor   topK_u   topK_d  entropy");
    let mis_label = format!("mismatch(shift={})", args.shift);
    for &alpha in &args.alphas {
        sweep_row(&mut model, &ctx, alpha, "matched", &matched, None)?;
        if args.shift != 0 { sweep_row(&mut model, &ctx, alpha, &mis_label, &matched, Some(args.shift))?; }
        if let Some(rt) = &random { sweep_row(&mut model, &ctx, alpha, "random(R_rand)", rt, None)?; }
    }

    let probe = args.alphas.iter().copied().find(|&a| a != 0.0).unwrap_or(0.5);
    bench_latency(&mut model, &recip_eval.toks[0], map.as_ref(), &x_arrs[0], &matched[0], probe, &args)?;
    if args.verify_cpu { verify_cpu(model, &recip_eval.toks[0], &donor.x_ev[0], &matched[0], fit.as_ref(), &args)?; }
    Ok(())
}
