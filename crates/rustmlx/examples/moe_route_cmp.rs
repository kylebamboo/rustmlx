#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)] // dev diagnostic
//! Expert selections of a GGUF MoE model (48 layers, 128 experts, top-8: Qwen3-30B-A3B) in
//! rustmlx against the GGUF reference's, per layer and token, and how the logits' KL divergence splits
//! between tokens with and without a different selection (docs/moe.md "Why the MoE's KLD is
//! higher"). Input: the directory `scripts/moe_dump.c` writes (the GGUF reference's token ids, router
//! logits, top-k ids and scored logits per 512-token WikiText chunk).
//!
//! Router logits of layer L come from the public API: the model truncated to L + 1 layers with
//! layer L's MLP replaced by a zero one gives the residual after L's attention (adding +0
//! changes no bit), then L's post-attention norm and router; the selection is `moe::route`.
//!
//! cargo run --release -p rustmlx --example moe_route_cmp -- <model.gguf> <dump-dir> <chunks>

use rustmlx::nn::{FeedForward, Linear, Mlp, Projections};
use rustmlx::{Array, Device, Result};

fn read_f32(p: &str) -> Vec<f32> {
    let b = std::fs::read(p).unwrap();
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// Per scored token: (KLD, flipped layers at its position, flips at positions <= it, same top-1).
type Tok = (f64, usize, usize, bool);

fn ranking(l: &[f32]) -> Vec<usize> {
    // exact ranking of the logits (softmax is monotone): descending, ties to lower index
    let mut ix: Vec<usize> = (0..l.len()).collect();
    ix.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
    ix
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (model, dir, nch) = (&a[0], &a[1], a[2].parse::<usize>().unwrap());
    let dev = Device::Gpu;
    let mut m = rustmlx::gguf::Gguf::open(model, dev)?.load_model()?;
    let nl = m.layers.len();
    let (ctx, e, k) = (512usize, 128usize, 8usize);
    let d = m.config.hidden_size;
    let toks: Vec<u32> = std::fs::read(format!("{dir}/tokens.bin")).unwrap().as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let zero = |r: usize, c: usize| -> Result<Linear> { Ok(Linear::Dense { w: Array::from_slice(&vec![0.0; r * c], &[r, c], dev)?, bias: None }) };
    // per-token stats
    let mut kl_all: Vec<Tok> = vec![]; // (kld, flips at this position, flips at any position <= t, top1 same)
    let mut nflip = vec![0usize; nl];
    let mut nflip_ours_f64 = 0usize;
    let mut nflip_ref_f64 = 0usize;
    let mut tot = 0usize;
    let mut gaps_flip: Vec<f64> = vec![];
    let mut gaps_all: Vec<f64> = vec![];
    let mut noise2 = vec![0f64; nl];
    let mut noise_n = vec![0usize; nl];
    let mut ndiff_hist = [0usize; 9];
    for c in 0..nch {
        let t = &toks[c * ctx..(c + 1) * ctx];
        let lr = read_f32(&format!("{dir}/ref_c{c}_route.bin"));
        let (lrl, ltk) = (&lr[..nl * ctx * e], &lr[2 * nl * ctx * e..]);
        let ltk: Vec<i32> = ltk.iter().map(|v| v.to_bits() as i32).collect();
        let mut flip_pos = vec![0usize; ctx];
        for l in 0..nl {
            let tail = m.layers.split_off(l + 1);
            let zm = FeedForward::Dense(Mlp { gate_up: Projections::new(vec![zero(1, d)?, zero(1, d)?])?, down: zero(d, 1)? });
            let orig = std::mem::replace(&mut m.layers[l].mlp, zm);
            let h = m.hidden_states(t);
            let orig_back = std::mem::replace(&mut m.layers[l].mlp, orig);
            drop(orig_back);
            m.layers.extend(tail);
            let h = h?;
            let FeedForward::Moe(moe) = &m.layers[l].mlp else { panic!("dense layer") };
            let x = m.layers[l].post_attn_norm.forward(&h)?;
            let rlog = moe.router.forward(&x)?;
            let (idx, _) = rustmlx::moe::route(&rlog, k, true, rustmlx::Dtype::F32)?;
            let ours = rlog.to_vec()?;
            let oidx = idx.to_bits()?;
            for p in 0..ctx {
                let ol = &ours[p * e..(p + 1) * e];
                let ll = &lrl[(l * ctx + p) * e..(l * ctx + p + 1) * e];
                let mut so: Vec<u32> = oidx[p * k..(p + 1) * k].to_vec();
                so.sort();
                let mut sl: Vec<u32> = ltk[(l * ctx + p) * k..(l * ctx + p + 1) * k].iter().map(|&v| v as u32).collect();
                sl.sort();
                let ro = ranking(ol);
                let rl = ranking(ll);
                let mut fo: Vec<u32> = ro[..k].iter().map(|&v| v as u32).collect();
                fo.sort();
                let mut fl: Vec<u32> = rl[..k].iter().map(|&v| v as u32).collect();
                fl.sort();
                nflip_ours_f64 += usize::from(fo != so);
                nflip_ref_f64 += usize::from(fl != sl);
                let ndiff = so.iter().filter(|x| !sl.contains(x)).count();
                ndiff_hist[ndiff] += 1;
                let gap = f64::from(ol[ro[k - 1]]) - f64::from(ol[ro[k]]);
                gaps_all.push(gap);
                if so != sl {
                    nflip[l] += 1;
                    flip_pos[p] += 1;
                    gaps_flip.push(gap);
                }
                for i in 0..e {
                    let dd = f64::from(ol[i]) - f64::from(ll[i]);
                    noise2[l] += dd * dd;
                }
                noise_n[l] += e;
                tot += usize::from(l == 0);
            }
        }
        // logits KLD on scored positions 256..510
        let h = m.hidden_states(t)?;
        let lg = m.logits_from_hidden(&h.try_slice(0, ctx / 2, ctx - 1)?)?.to_vec()?;
        let base = read_f32(&format!("{dir}/ref_c{c}_logits.bin"));
        let nv = base.len() / (ctx / 2 - 1);
        let mut cum = 0usize;
        let mut cum_at = vec![0usize; ctx];
        for p in 0..ctx {
            cum += flip_pos[p];
            cum_at[p] = cum;
        }
        for i in 0..ctx / 2 - 1 {
            let (b, o) = (&base[i * nv..(i + 1) * nv], &lg[i * nv..(i + 1) * nv]);
            let lsm = |v: &[f32]| -> Vec<f64> {
                let mx = v.iter().fold(f64::NEG_INFINITY, |a, &x| a.max(f64::from(x)));
                let s: f64 = v.iter().map(|&x| (f64::from(x) - mx).exp()).sum();
                v.iter().map(|&x| f64::from(x) - mx - s.ln()).collect()
            };
            let (lb, lo) = (lsm(b), lsm(o));
            let kld: f64 = lb.iter().zip(&lo).map(|(&x, &y)| x.exp() * (x - y)).sum();
            let am = |v: &[f32]| v.iter().enumerate().fold(0, |bi, (j, &x)| if x > v[bi] { j } else { bi });
            let p = ctx / 2 + i;
            kl_all.push((kld, flip_pos[p], cum_at[p], am(b) == am(o)));
        }
        eprintln!("chunk {c} done");
    }
    let n = tot * nl;
    let flips: usize = nflip.iter().sum();
    println!("positions {tot}, (layer, position) pairs {n}");
    println!("cross-engine selection differs: {flips} ({:.3} %)", 100.0 * flips as f64 / n as f64);
    println!("experts differing per pair histogram: {ndiff_hist:?}");
    println!("ours vs exact ranking of our logits: {nflip_ours_f64} differ; reference vs exact ranking of its logits: {nflip_ref_f64}");
    println!("per layer flip % and RMS logit diff:");
    for l in 0..nl {
        println!("  L{l:2}  {:6.3} %  rms {:.5}", 100.0 * nflip[l] as f64 / tot as f64, (noise2[l] / noise_n[l] as f64).sqrt());
    }
    let q = |v: &mut Vec<f64>, f: f64| {
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * f) as usize]
    };
    let (mut ga, mut gf) = (gaps_all.clone(), gaps_flip.clone());
    println!("logit gap l8 - l9, all pairs: p1 {:.2e} p10 {:.2e} median {:.2e} p90 {:.2e}", q(&mut ga, 0.01), q(&mut ga, 0.1), q(&mut ga, 0.5), q(&mut ga, 0.9));
    if !gf.is_empty() {
        println!("logit gap l8 - l9, flipped pairs: median {:.2e} p90 {:.2e} p99 {:.2e} max {:.2e}", q(&mut gf, 0.5), q(&mut gf, 0.9), q(&mut gf, 0.99), q(&mut gf, 1.0));
    }
    for th in [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1] {
        let na = gaps_all.iter().filter(|&&g| g < th).count();
        let nf = gaps_flip.iter().filter(|&&g| g < th).count();
        println!("  gap < {th:.0e}: {na} pairs ({:.3} %), of them flipped {nf} ({:.1} %)", 100.0 * na as f64 / n as f64, if na > 0 { 100.0 * nf as f64 / na as f64 } else { 0.0 });
    }
    let tk = kl_all.len() as f64;
    let mean = |f: &dyn Fn(&Tok) -> bool| {
        let v: Vec<f64> = kl_all.iter().filter(|x| f(x)).map(|x| x.0).collect();
        (v.len(), v.iter().sum::<f64>() / v.len().max(1) as f64, v.iter().sum::<f64>())
    };
    let all = mean(&|_| true);
    println!("scored tokens {tk}, mean KLD {:.5}, top1 same {:.2} %", all.1, 100.0 * kl_all.iter().filter(|x| x.3).count() as f64 / tk);
    for (name, f) in [
        ("no flip at this position", Box::new(|x: &Tok| x.1 == 0) as Box<dyn Fn(&Tok) -> bool>),
        ("flip at this position (any layer)", Box::new(|x: &Tok| x.1 > 0)),
        ("1 flip at this position", Box::new(|x: &Tok| x.1 == 1)),
        ("2-3 flips", Box::new(|x: &Tok| (2..=3).contains(&x.1))),
        (">= 4 flips", Box::new(|x: &Tok| x.1 >= 4)),
    ] {
        let (cnt, mn, s) = mean(&*f);
        println!("  {name:36} tokens {cnt:5} ({:5.1} %), mean KLD {mn:.5}, share of total KLD {:.1} %", 100.0 * cnt as f64 / tk, 100.0 * s / all.2);
    }
    Ok(())
}
