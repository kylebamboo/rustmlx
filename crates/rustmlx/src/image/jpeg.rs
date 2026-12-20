//! JPEG decoder (baseline, extended-sequential and progressive Huffman; 8-bit samples) with
//! libjpeg-turbo's default output arithmetic (see `jpeg_idct`). Arithmetic coding, lossless,
//! hierarchical and 12-bit JPEG are refused.

use super::jpeg_huff::{self as hf, BitReader, HuffTable};
use super::jpeg_idct::{idct_islow, upsample, ycc_to_rgb, Plane};
use super::{bad, check_dims, Reader, Result, RgbImage};
use crate::Error;

struct Comp {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    /// blocks per row / column in the coefficient buffer (padded to whole MCUs)
    bw: usize,
    bh: usize,
    coefs: Vec<[i16; 64]>,
    dc_tbl: usize,
    ac_tbl: usize,
    last_dc: i32,
}

struct Frame {
    w: usize,
    h: usize,
    progressive: bool,
    comps: Vec<Comp>,
    hmax: usize,
    vmax: usize,
    mcux: usize,
    mcuy: usize,
}

pub fn decode(data: &[u8], max_px: usize) -> Result<RgbImage> {
    let mut r = Reader::new(data);
    if r.u16be()? != 0xffd8 {
        return Err(bad("not a JPEG file"));
    }
    let mut quant = [[0u16; 64]; 4];
    let mut dc_tables: [Option<HuffTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<HuffTable>; 4] = [None, None, None, None];
    let mut frame: Option<Frame> = None;
    let mut restart_interval = 0usize;
    let mut jfif = false;
    let mut adobe: Option<u8> = None;
    loop {
        // find the next marker (skip garbage / fill bytes)
        let mut m = r.u8()?;
        while m != 0xff {
            m = r.u8()?;
        }
        let mut kind = r.u8()?;
        while kind == 0xff {
            kind = r.u8()?;
        }
        match kind {
            0xd8 | 0x01 | 0xd0..=0xd7 => continue,
            0xd9 => break,
            0xc4 => {
                let len = seg_len(&mut r)?;
                let mut s = Reader::new(r.take(len)?);
                while s.remaining() > 0 {
                    let tc_th = s.u8()?;
                    let (tc, th) = ((tc_th >> 4) as usize, (tc_th & 15) as usize);
                    if tc > 1 || th > 3 {
                        return Err(bad("bad JPEG DHT class / id"));
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(s.take(16)?);
                    let n: usize = counts.iter().map(|&c| c as usize).sum();
                    let t = HuffTable::new(&counts, s.take(n)?)?;
                    if tc == 0 {
                        dc_tables[th] = Some(t);
                    } else {
                        ac_tables[th] = Some(t);
                    }
                }
            }
            0xdb => {
                let len = seg_len(&mut r)?;
                let mut s = Reader::new(r.take(len)?);
                while s.remaining() > 0 {
                    let pq_tq = s.u8()?;
                    let (pq, tq) = (pq_tq >> 4, (pq_tq & 15) as usize);
                    if tq > 3 || pq > 1 {
                        return Err(bad("bad JPEG DQT"));
                    }
                    for k in 0..64 {
                        let q = if pq == 0 { s.u8()? as u16 } else { s.u16be()? };
                        quant[tq][hf::NATURAL[k]] = q;
                    }
                }
            }
            0xdd => {
                let len = seg_len(&mut r)?;
                let mut s = Reader::new(r.take(len)?);
                restart_interval = s.u16be()? as usize;
            }
            0xc0..=0xc2 => {
                if frame.is_some() {
                    return Err(bad("JPEG with more than one frame"));
                }
                let len = seg_len(&mut r)?;
                frame = Some(parse_sof(r.take(len)?, kind == 0xc2, max_px)?);
            }
            0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => {
                return Err(Error::Unsupported("lossless, hierarchical and arithmetic-coded JPEG are not supported".into()));
            }
            0xda => {
                let f = frame.as_mut().ok_or_else(|| bad("JPEG scan before frame header"))?;
                let len = seg_len(&mut r)?;
                let hdr = r.take(len)?;
                let end = scan(data, r.pos(), hdr, f, &dc_tables, &ac_tables, restart_interval)?;
                r.seek(end)?;
            }
            0xe0 => {
                let len = seg_len(&mut r)?;
                let body = r.take(len)?;
                jfif |= body.starts_with(b"JFIF\0");
            }
            0xee => {
                let len = seg_len(&mut r)?;
                let body = r.take(len)?;
                if body.len() >= 12 && body.starts_with(b"Adobe") {
                    adobe = Some(body[11]);
                }
            }
            _ => {
                let len = seg_len(&mut r)?;
                r.take(len)?;
            }
        }
    }
    let f = frame.ok_or_else(|| bad("JPEG without a frame"))?;
    output(&f, &quant, jfif, adobe)
}

fn seg_len(r: &mut Reader) -> Result<usize> {
    let l = r.u16be()? as usize;
    if l < 2 {
        return Err(bad("bad JPEG segment length"));
    }
    Ok(l - 2)
}

fn parse_sof(b: &[u8], progressive: bool, max_px: usize) -> Result<Frame> {
    let mut s = Reader::new(b);
    if s.u8()? != 8 {
        return Err(Error::Unsupported("only 8-bit JPEG is supported".into()));
    }
    let h = s.u16be()? as usize;
    let w = s.u16be()? as usize;
    if h == 0 {
        return Err(Error::Unsupported("JPEG with DNL-defined height is not supported".into()));
    }
    check_dims(w, h, max_px)?;
    let n = s.u8()? as usize;
    if !(n == 1 || n == 3 || n == 4) {
        return Err(bad("JPEG must have 1, 3 or 4 components"));
    }
    let mut comps = Vec::with_capacity(n);
    for _ in 0..n {
        let id = s.u8()?;
        let hv = s.u8()?;
        let (hs, vs) = ((hv >> 4) as usize, (hv & 15) as usize);
        let tq = s.u8()? as usize;
        if !(1..=4).contains(&hs) || !(1..=4).contains(&vs) || tq > 3 {
            return Err(bad("bad JPEG component sampling / table"));
        }
        comps.push(Comp { id, h: hs, v: vs, tq, bw: 0, bh: 0, coefs: Vec::new(), dc_tbl: 0, ac_tbl: 0, last_dc: 0 });
    }
    let hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
    let vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
    let mcux = w.div_ceil(8 * hmax);
    let mcuy = h.div_ceil(8 * vmax);
    let mut total = 0usize;
    for c in &mut comps {
        if hmax % c.h != 0 || vmax % c.v != 0 {
            return Err(Error::Unsupported("JPEG with non-integral chroma sampling ratios is not supported".into()));
        }
        c.bw = mcux * c.h;
        c.bh = mcuy * c.v;
        total += c.bw * c.bh;
    }
    if total > (max_px / 64 + mcux * mcuy) * 3 * 16 {
        return Err(bad("JPEG too large"));
    }
    for c in &mut comps {
        c.coefs = vec![[0i16; 64]; c.bw * c.bh];
    }
    Ok(Frame { w, h, progressive, comps, hmax, vmax, mcux, mcuy })
}

/// Decode one scan starting at byte `pos`; returns the position of the marker that ends it.
fn scan(data: &[u8], pos: usize, hdr: &[u8], f: &mut Frame, dcs: &[Option<HuffTable>; 4], acs: &[Option<HuffTable>; 4], restart: usize) -> Result<usize> {
    let mut s = Reader::new(hdr);
    let ns = s.u8()? as usize;
    if ns == 0 || ns > 4 {
        return Err(bad("bad JPEG scan component count"));
    }
    let mut sel = Vec::with_capacity(ns);
    for _ in 0..ns {
        let id = s.u8()?;
        let t = s.u8()?;
        let ci = f.comps.iter().position(|c| c.id == id).ok_or_else(|| bad("JPEG scan names an unknown component"))?;
        if sel.contains(&ci) {
            return Err(bad("JPEG scan repeats a component"));
        }
        f.comps[ci].dc_tbl = (t >> 4) as usize & 3;
        f.comps[ci].ac_tbl = (t & 15) as usize & 3;
        sel.push(ci);
    }
    let ss = s.u8()? as usize;
    let se = s.u8()? as usize;
    let a = s.u8()?;
    let (ah, al) = ((a >> 4) as u32, (a & 15) as u32);
    if f.progressive {
        let bad_spec = if ss == 0 { se != 0 } else { se < ss || se > 63 || ns != 1 };
        if bad_spec || al > 13 || ah > 13 {
            return Err(bad("bad progressive JPEG scan parameters"));
        }
    }
    // sequential scans always cover the whole spectrum (their Ss / Se / Ah / Al are ignored)
    let (ss, se) = if f.progressive { (ss, se) } else { (0, 63) };
    let need_dc = ss == 0 && ah == 0;
    for &ci in &sel {
        let c = &f.comps[ci];
        if need_dc && dcs[c.dc_tbl].is_none() {
            return Err(bad("JPEG scan uses an undefined DC Huffman table"));
        }
        if se > 0 && acs[c.ac_tbl].is_none() {
            return Err(bad("JPEG scan uses an undefined AC Huffman table"));
        }
    }
    let empty = HuffTable::new(&[0; 16], &[])?;
    let tbl = |t: &Option<HuffTable>| -> HuffTable { t.clone().unwrap_or_else(|| empty.clone()) };
    let comp_dc: Vec<HuffTable> = sel.iter().map(|&ci| tbl(&dcs[f.comps[ci].dc_tbl])).collect();
    let comp_ac: Vec<HuffTable> = sel.iter().map(|&ci| tbl(&acs[f.comps[ci].ac_tbl])).collect();
    for c in &mut f.comps {
        c.last_dc = 0;
    }
    let mut br = BitReader::new(data, pos);
    let mut eobrun = 0u32;
    let mut todo = restart;
    // the list of blocks of each MCU, as (component slot, block index)
    let mcus: Vec<Vec<(usize, usize)>> = if ns == 1 {
        let c = &f.comps[sel[0]];
        let cw = (f.w * c.h).div_ceil(f.hmax).div_ceil(8);
        let ch = (f.h * c.v).div_ceil(f.vmax).div_ceil(8);
        (0..ch).flat_map(|by| (0..cw).map(move |bx| vec![(0usize, by * c.bw + bx)])).collect()
    } else {
        let mut v = Vec::with_capacity(f.mcux * f.mcuy);
        for my in 0..f.mcuy {
            for mx in 0..f.mcux {
                let mut blocks = Vec::new();
                for (slot, &ci) in sel.iter().enumerate() {
                    let c = &f.comps[ci];
                    for y in 0..c.v {
                        for x in 0..c.h {
                            blocks.push((slot, (my * c.v + y) * c.bw + mx * c.h + x));
                        }
                    }
                }
                v.push(blocks);
            }
        }
        v
    };
    for (i, blocks) in mcus.iter().enumerate() {
        if restart > 0 && i > 0 && todo == 0 {
            br.restart();
            for c in &mut f.comps {
                c.last_dc = 0;
            }
            eobrun = 0;
            todo = restart;
        }
        for &(slot, bi) in blocks {
            let ci = sel[slot];
            let c = &mut f.comps[ci];
            let blk = &mut c.coefs[bi];
            if !f.progressive {
                hf::decode_block_seq(&mut br, &comp_dc[slot], &comp_ac[slot], &mut c.last_dc, blk);
            } else if ss == 0 {
                if ah == 0 {
                    hf::decode_dc_first(&mut br, &comp_dc[slot], &mut c.last_dc, al, blk);
                } else {
                    hf::decode_dc_refine(&mut br, al, blk);
                }
            } else if ah == 0 {
                hf::decode_ac_first(&mut br, &comp_ac[slot], ss, se, al, &mut eobrun, blk);
            } else {
                hf::decode_ac_refine(&mut br, &comp_ac[slot], ss, se, al, &mut eobrun, blk);
            }
        }
        todo = todo.saturating_sub(1);
    }
    Ok(br.end_pos())
}

fn output(f: &Frame, quant: &[[u16; 64]; 4], jfif: bool, adobe: Option<u8>) -> Result<RgbImage> {
    let (w, h) = (f.w, f.h);
    let mut planes = Vec::with_capacity(f.comps.len());
    for c in &f.comps {
        let stride = c.bw * 8;
        let mut data = vec![0u8; stride * c.bh * 8];
        for by in 0..c.bh {
            for bx in 0..c.bw {
                let o = by * 8 * stride + bx * 8;
                idct_islow(&c.coefs[by * c.bw + bx], &quant[c.tq], &mut data[o..], stride);
            }
        }
        let plane = Plane { data, stride, w: (w * c.h).div_ceil(f.hmax), h: (h * c.v).div_ceil(f.vmax) };
        planes.push(upsample(&plane, f.hmax / c.h, f.vmax / c.v, w, h));
    }
    let mut px = vec![0u8; w * h * 3];
    match planes.len() {
        1 => {
            for (o, &g) in px.as_chunks_mut::<3>().0.iter_mut().zip(&planes[0]) {
                *o = [g; 3];
            }
        }
        3 => {
            let ids: Vec<u8> = f.comps.iter().map(|c| c.id).collect();
            let rgb = if jfif {
                false
            } else if let Some(t) = adobe {
                t == 0
            } else {
                ids == *b"RGB"
            };
            for (i, o) in px.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let (a, b, c) = (planes[0][i], planes[1][i], planes[2][i]);
                *o = if rgb { [a, b, c] } else { ycc_to_rgb(a, b, c) };
            }
        }
        _ => {
            let ycck = adobe.is_some_and(|t| t == 2) || (adobe.is_some_and(|t| t != 0) && !jfif);
            for (i, o) in px.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let (mut c0, mut c1, mut c2, k) = (planes[0][i], planes[1][i], planes[2][i], planes[3][i] as u32);
                if ycck {
                    let [r, g, b] = ycc_to_rgb(c0, c1, c2);
                    (c0, c1, c2) = (255 - r, 255 - g, 255 - b);
                }
                let mul = |c: u8| -> u8 { ((c as u32 * k + 127) / 255) as u8 };
                *o = [mul(c0), mul(c1), mul(c2)];
            }
        }
    }
    Ok(RgbImage { width: w as u32, height: h as u32, pixels: px })
}
