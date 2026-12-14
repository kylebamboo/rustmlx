//! Zero-crate UAX #15 Unicode Normalization Form C (NFC).
//!
//! Uses a zero-allocation fast path (`Cow::Borrowed`) whenever the input is ASCII or contains
//! no `NFC_UNSTABLE` code points (`ccc != 0`, `NFC_QC = No`, or `NFC_QC = Maybe`). Otherwise
//! runs full recursive canonical decomposition (including §3.12 Hangul `LV`/`LVT` arithmetic),
//! canonical ordering of `ccc > 0` runs (stable sort), and starter composition with the D105
//! combining-class blocking rule against `nfc_tables`.

use super::nfc_tables::{CANON_COMP, CANON_DECOMP, CCC_RANGES};
use super::pretokenize::nfc_unstable;
use std::borrow::Cow;
use std::cmp::Ordering;

const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT; // 588
const S_COUNT: u32 = L_COUNT * N_COUNT; // 11172

#[inline]
fn ccc(cp: u32) -> u8 {
    if cp < 0x0300 {
        return 0;
    }
    CCC_RANGES
        .binary_search_by(|&(lo, hi, _)| {
            if cp < lo {
                Ordering::Greater
            } else if cp > hi {
                Ordering::Less
            } else {
                Ordering::Equal
            }
        })
        .map_or(0, |idx| CCC_RANGES[idx].2)
}

fn decompose_one(cp: u32, out: &mut Vec<u32>) {
    if (S_BASE..S_BASE + S_COUNT).contains(&cp) {
        let si = cp - S_BASE;
        out.push(L_BASE + si / N_COUNT);
        out.push(V_BASE + (si % N_COUNT) / T_COUNT);
        let t = T_BASE + si % T_COUNT;
        if t != T_BASE {
            out.push(t);
        }
        return;
    }
    if cp < 0x00C0 {
        out.push(cp);
        return;
    }
    if let Ok(idx) = CANON_DECOMP.binary_search_by_key(&cp, |&(k, _, _)| k) {
        let (_, a, b) = CANON_DECOMP[idx];
        decompose_one(a, out);
        if b != 0 {
            decompose_one(b, out);
        }
    } else {
        out.push(cp);
    }
}

#[inline]
fn compose_pair(l: u32, c: u32) -> Option<u32> {
    if (L_BASE..L_BASE + L_COUNT).contains(&l) && (V_BASE..V_BASE + V_COUNT).contains(&c) {
        return Some(S_BASE + ((l - L_BASE) * V_COUNT + (c - V_BASE)) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&l) && (l - S_BASE).is_multiple_of(T_COUNT) && (T_BASE + 1..T_BASE + T_COUNT).contains(&c) {
        return Some(l + (c - T_BASE));
    }
    let key = (u64::from(l) << 32) | u64::from(c);
    CANON_COMP.binary_search_by_key(&key, |&(k, _)| k).ok().map(|idx| CANON_COMP[idx].1)
}

/// Canonical NFD decomposition (recursive decomposition + canonical `ccc > 0` ordering).
pub(super) fn decompose_nfd(text: &str) -> String {
    let mut buf = Vec::with_capacity(text.len());
    for ch in text.chars() {
        decompose_one(ch as u32, &mut buf);
    }
    let mut i = 0;
    let n = buf.len();
    while i < n {
        if ccc(buf[i]) > 0 {
            let mut j = i + 1;
            while j < n && ccc(buf[j]) > 0 {
                j += 1;
            }
            if j - i > 1 {
                buf[i..j].sort_by_key(|&cp| ccc(cp));
            }
            i = j;
        } else {
            i += 1;
        }
    }
    buf.into_iter().filter_map(char::from_u32).collect()
}

/// Normalize `text` to Unicode Normalization Form C (NFC). Borrows `text` without allocating
/// whenever every character is already NFC-stable.
pub fn normalize_nfc(text: &str) -> Cow<'_, str> {
    if text.is_ascii() || !text.chars().any(nfc_unstable) {
        return Cow::Borrowed(text);
    }

    // 1. Full recursive canonical decomposition (NFD without canonical sort yet).
    let mut buf = Vec::with_capacity(text.len());
    for ch in text.chars() {
        decompose_one(ch as u32, &mut buf);
    }

    // 2. Canonical ordering: stably sort each maximal contiguous run of ccc > 0 by ascending ccc.
    let mut i = 0;
    let n = buf.len();
    while i < n {
        if ccc(buf[i]) > 0 {
            let mut j = i + 1;
            while j < n && ccc(buf[j]) > 0 {
                j += 1;
            }
            if j - i > 1 {
                buf[i..j].sort_by_key(|&cp| ccc(cp));
            }
            i = j;
        } else {
            i += 1;
        }
    }

    // 3. Canonical composition with D105 starter-blocking rule (`last_ccc < c_ccc as i16`).
    let mut out: Vec<u32> = Vec::with_capacity(buf.len());
    let mut starter_pos: Option<usize> = None;
    let mut last_ccc: i16 = -1;
    for cp in buf {
        let c_ccc = ccc(cp);
        if let Some(si) = starter_pos
            && last_ccc < i16::from(c_ccc)
            && let Some(comp) = compose_pair(out[si], cp)
        {
            out[si] = comp;
            continue;
        }
        if c_ccc == 0 {
            starter_pos = Some(out.len());
            last_ccc = -1;
        } else if starter_pos.is_some() {
            last_ccc = i16::from(c_ccc);
        }
        out.push(cp);
    }

    let mut s = String::with_capacity(text.len());
    for cp in out {
        if let Some(ch) = char::from_u32(cp) {
            s.push(ch);
        }
    }
    Cow::Owned(s)
}
