use crate::tmp_path::TmpPath;
use super::{SynthGemma4Opts, bits, write_synth_gemma4_gguf};
use rustmlx::gguf::Gguf;
use rustmlx::{Device, ExecMode};

/// A KV cache that grows past a capacity boundary mid-decode (8192 rows, then 12288: capacity grows in 4096-row steps past 4096) gives the same logits, bit for bit,
/// as one that started with the larger capacity: the decode steps after the boundary of a cache grown from an 8190-token
/// prompt equal those of a cache whose 8193-token prompt allocated 12288 rows at once (Exact tier, GPU; GPU == CPU is covered
/// by the other Gemma 4 tests).
#[test]
fn kv_growth_across_a_capacity_boundary_keeps_the_logits_bit_identical() {
    let tmp = TmpPath::dir("rustmlx_gemma4", "growth");
    let path = tmp.join("gemma4.gguf");
    write_synth_gemma4_gguf(&path, &SynthGemma4Opts::default());
    let toks: Vec<u32> = (0..8206u32).map(|i| (i * 7 + 3) % 64).collect();
    for dev in [Device::Gpu] {
        let mut m = Gguf::open(&path, dev).unwrap().load_model().unwrap();
        m.exec_mode = ExecMode::Exact;
        let mut grown = m.new_cache();
        m.forward(&toks[..8190], &mut grown, true).unwrap().to_bits().unwrap();
        assert_eq!(grown.capacity(), 8192);
        let mut pre = m.new_cache();
        m.forward(&toks[..8193], &mut pre, true).unwrap().to_bits().unwrap();
        assert_eq!(pre.capacity(), 12_288);
        for &t in &toks[8190..8193] {
            m.forward(&[t], &mut grown, true).unwrap().to_bits().unwrap();
        }
        assert_eq!(grown.capacity(), 12_288, "{dev:?}: the cache grew at token 8193");
        for &t in &toks[8193..8206] {
            let x = m.forward(&[t], &mut grown, true).unwrap().to_vec().unwrap();
            let y = m.forward(&[t], &mut pre, true).unwrap().to_vec().unwrap();
            assert_eq!(bits(&x), bits(&y), "{dev:?}: logits after the growth differ from the preallocated cache");
        }
    }
}

/// A cache that reserved its final length (`KvCache::reserve`: prompt plus the tokens to generate) is allocated at
/// 12288 rows by its 8190-token prompt and never grows across the 8192 boundary, and its logits equal those of the
/// cache that grew there, bit for bit.
#[test]
fn reserved_kv_never_grows_and_matches_the_grown_cache_bit_for_bit() {
    let tmp = TmpPath::dir("rustmlx_gemma4", "reserve");
    let path = tmp.join("gemma4.gguf");
    write_synth_gemma4_gguf(&path, &SynthGemma4Opts::default());
    let toks: Vec<u32> = (0..8206u32).map(|i| (i * 7 + 3) % 64).collect();
    let mut m = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    m.exec_mode = ExecMode::Exact;
    let (mut grown, mut res) = (m.new_cache(), m.new_cache());
    res.reserve(8206);
    m.forward(&toks[..8190], &mut grown, true).unwrap().to_bits().unwrap();
    m.forward(&toks[..8190], &mut res, true).unwrap().to_bits().unwrap();
    assert_eq!((grown.capacity(), res.capacity()), (8192, 12_288));
    for &t in &toks[8190..] {
        let x = m.forward(&[t], &mut grown, true).unwrap().to_vec().unwrap();
        let y = m.forward(&[t], &mut res, true).unwrap().to_vec().unwrap();
        assert_eq!(bits(&x), bits(&y), "logits at {} differ", res.len());
        assert_eq!(res.capacity(), 12_288, "the reserved cache grew at {}", res.len());
    }
    assert_eq!(grown.capacity(), 12_288);
}
