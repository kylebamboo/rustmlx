use super::*;

/// A small file with every metadata type and three tensors (F32, F16, Q8_0).
fn sample() -> (Vec<(&'static str, Md)>, Vec<T>) {
    let kvs = vec![
        ("general.architecture", Md::Str("test".into())),
        ("u8", Md::U8(200)),
        ("i8", Md::I8(-5)),
        ("u16", Md::U16(65000)),
        ("i16", Md::I16(-300)),
        ("u32", Md::U32(4_000_000_000)),
        ("i32", Md::I32(-7)),
        ("f32", Md::F32(1.5)),
        ("bool", Md::Bool(true)),
        ("str", Md::Str("héllo".into())),
        ("u64", Md::U64(1 << 40)),
        ("i64", Md::I64(-(1 << 40))),
        ("f64", Md::F64(-0.25)),
        ("arr.u8", Md::Arr(0, vec![Md::U8(1), Md::U8(2)])),
        ("arr.i32", Md::Arr(5, vec![Md::I32(-1), Md::I32(3)])),
        ("arr.bool", Md::Arr(7, vec![Md::Bool(false), Md::Bool(true)])),
        ("arr.str", strs(&["a", "", "ç"])),
        ("arr.f64", Md::Arr(12, vec![Md::F64(2.5)])),
        ("arr.empty", Md::Arr(4, vec![])),
        ("arr.nested", Md::Arr(9, vec![Md::Arr(8, vec![Md::Str("x".into())]), Md::Arr(6, vec![Md::F32(0.5), Md::F32(-1.0)])])),
    ];
    let f32s: Vec<u8> = [1.0f32, -2.0, 0.5, 3.25, 7.0, 8.0].iter().flat_map(|x| x.to_le_bytes()).collect();
    let f16s: Vec<u8> = [0x3c00u16, 0xc000, 0x3800, 0x0001].iter().flat_map(|x| x.to_le_bytes()).collect();
    let q8: Vec<u8> = (0..68u8).collect(); // two Q8_0 blocks
    let tensors = vec![
        T { name: "a".into(), ty: GgmlType::F32, dims: vec![3, 2], data: f32s },
        T { name: "b".into(), ty: GgmlType::F16, dims: vec![4], data: f16s },
        T { name: "q".into(), ty: GgmlType::Q8_0, dims: vec![32, 2], data: q8 },
    ];
    (kvs, tensors)
}

#[test]
fn parses_every_value_type() {
    let (kvs, tensors) = sample();
    let bytes = build(&kvs, &tensors, 32);
    let h = gguf::parse_header(&bytes).unwrap();
    assert_eq!((h.version, h.alignment, h.data_start % 32), (3, 32, 0));
    let get = |k: &str| h.metadata.iter().find(|(key, _)| key == k).map(|(_, v)| v.clone()).unwrap();
    assert_eq!(get("u8"), Value::U8(200));
    assert_eq!(get("i8"), Value::I8(-5));
    assert_eq!(get("u16"), Value::U16(65000));
    assert_eq!(get("i16"), Value::I16(-300));
    assert_eq!(get("u32"), Value::U32(4_000_000_000));
    assert_eq!(get("i32"), Value::I32(-7));
    assert_eq!(get("f32"), Value::F32(1.5));
    assert_eq!(get("bool"), Value::Bool(true));
    assert_eq!(get("str"), Value::String("héllo".into()));
    assert_eq!(get("u64"), Value::U64(1 << 40));
    assert_eq!(get("i64"), Value::I64(-(1 << 40)));
    assert_eq!(get("f64"), Value::F64(-0.25));
    assert_eq!(get("arr.u8"), Value::Array(ArrayValue::U8(vec![1, 2])));
    assert_eq!(get("arr.i32"), Value::Array(ArrayValue::I32(vec![-1, 3])));
    assert_eq!(get("arr.bool"), Value::Array(ArrayValue::Bool(vec![false, true])));
    assert_eq!(get("arr.str"), Value::Array(ArrayValue::String(vec!["a".into(), "".into(), "ç".into()])));
    assert_eq!(get("arr.f64"), Value::Array(ArrayValue::F64(vec![2.5])));
    assert_eq!(get("arr.empty"), Value::Array(ArrayValue::U32(vec![])));
    assert_eq!(get("arr.nested"), Value::Array(ArrayValue::Array(vec![ArrayValue::String(vec!["x".into()]), ArrayValue::F32(vec![0.5, -1.0])])));
    assert_eq!(get("i8").as_u64(), None);
    assert_eq!(get("u16").as_u64(), Some(65000));
    let names: Vec<(&str, GgmlType, Vec<usize>, usize)> = h.tensors.iter().map(|t| (t.name.as_str(), t.ty, t.shape(), t.nbytes)).collect();
    assert_eq!(names, [("a", GgmlType::F32, vec![2, 3], 24), ("b", GgmlType::F16, vec![4], 8), ("q", GgmlType::Q8_0, vec![2, 32], 68)]);
    assert_eq!(h.tensors[2].row_bytes(), 34);
    // version 2 has the same layout
    let mut v2 = bytes.clone();
    v2[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(gguf::parse_header(&v2).unwrap().version, 2);
}

#[test]
fn tensors_as_arrays_and_raw_blocks() {
    let (kvs, tensors) = sample();
    // alignment 1: an odd-sized tensor first puts "a" (F32) at offset 34, so it is copied
    let mut odd = vec![T { name: "q1".into(), ty: GgmlType::Q8_0, dims: vec![32], data: (100..134u8).collect() }];
    odd.extend(sample().1);
    for (align, tensors) in [(32, &tensors), (64, &tensors), (1, &odd)] {
        let mut kvs = kvs.clone();
        if align != 32 {
            kvs.push(("general.alignment", Md::U32(align as u32)));
        }
        let path = tmp(&format!("sample{align}.gguf"));
        std::fs::write(&path, build(&kvs, tensors, align)).unwrap();
        for dev in [Device::Gpu, Device::Cpu] {
            let g = Gguf::open(&path, dev).unwrap();
            // the mapping itself serves when the data section starts on 8 bytes
            assert_eq!(g.is_mapped(), g.header().data_start.is_multiple_of(8), "alignment {align}");
            assert!(align == 1 || g.is_mapped());
            assert_eq!(g.header().alignment, align);
            let a = g.array("a").unwrap();
            assert_eq!((a.shape(), a.dtype()), (&[2usize, 3][..], Dtype::F32));
            assert_eq!(a.to_vec().unwrap(), [1.0, -2.0, 0.5, 3.25, 7.0, 8.0]);
            assert_eq!(g.array("b").unwrap().to_bits().unwrap(), [0x3c00, 0xc000, 0x3800, 0x0001]);
            assert_eq!(g.is_shared("a"), align != 1, "alignment {align}");
            assert!(matches!(g.array("q"), Err(Error::Unsupported(_))));
            assert_eq!(g.raw_bytes("q").unwrap(), (0..68u8).collect::<Vec<_>>());
            let words = g.raw_words("q").unwrap();
            assert_eq!(words.shape(), &[17]);
            assert_eq!(words.to_bits().unwrap()[0], u32::from_le_bytes([0, 1, 2, 3]));
            assert!(g.array("nope").is_err());
            if align == 1 {
                // 34 bytes: not a whole number of words, so a zero-padded copy
                let w = g.raw_words("q1").unwrap().to_bits().unwrap();
                assert_eq!((w.len(), w[0], w[8]), (9, u32::from_le_bytes([100, 101, 102, 103]), u32::from_le_bytes([132, 133, 0, 0])));
            }
        }
    }
}

#[test]
fn malformed_headers_are_errors() {
    let (kvs, tensors) = sample();
    let good = build(&kvs, &tensors, 32);
    let bad = |b: &[u8]| gguf::parse_header(b).is_err();
    // every truncation (the last tensor ends at the end of the file)
    for n in 0..good.len() {
        assert!(bad(&good[..n]), "truncated to {n} bytes accepted");
    }
    assert!(!bad(&good));
    let set = |at: usize, v: &[u8]| {
        let mut b = good.clone();
        b[at..at + v.len()].copy_from_slice(v);
        b
    };
    assert!(bad(&set(0, b"GGUG")));
    assert!(bad(&set(4, &1u32.to_le_bytes())), "version 1");
    assert!(bad(&set(4, &4u32.to_le_bytes())));
    assert!(bad(&set(4, &3u32.to_be_bytes())), "big-endian");
    // absurd counts fail fast without allocating
    for count in [u64::MAX, 1 << 62, 1 << 40, 4] {
        assert!(bad(&set(8, &count.to_le_bytes())), "tensor count {count}");
        assert!(bad(&set(16, &count.to_le_bytes())), "kv count {count}");
    }
    // structural errors
    let file = |kvs: &[(&str, Md)], tensors: &[T]| build(kvs, tensors, 32);
    // an array count far beyond the file (a string array of 2^40 would ask for 24 TiB)
    for (ty, items) in [(8u32, vec![Md::Str("a".into())]), (9, vec![Md::Arr(0, vec![])]), (4, vec![Md::U32(1)])] {
        let mut f = file(&[("arr", Md::Arr(ty, items))], &[]);
        let at = 24 + 8 + 3 + 4 + 4; // header, key "arr", value type, element type
        for count in [1u64 << 40, 1 << 55, 1 << 58, 1 << 61, u64::MAX] {
            f[at..at + 8].copy_from_slice(&count.to_le_bytes());
            assert!(bad(&f), "array of {count} elements of type {ty}");
        }
    }
    let t = |name: &str, ty, dims: Vec<u64>, n: usize| T { name: name.into(), ty, dims, data: vec![0; n] };
    assert!(bad(&file(&[("k", Md::U8(1)), ("k", Md::U8(2))], &[])), "duplicate key");
    assert!(bad(&file(&[], &[t("x", GgmlType::F32, vec![1], 4), t("x", GgmlType::F32, vec![1], 4)])), "duplicate tensor");
    assert!(bad(&file(&[], &[t("x", GgmlType::Q8_0, vec![31], 34)])), "row not a whole block");
    assert!(bad(&file(&[], &[t("x", GgmlType::F32, vec![1, 1, 1, 1, 1], 4)])), "5 dims");
    assert!(bad(&file(&[], &[t("x", GgmlType::F32, vec![1 << 62, 1 << 62], 4)])), "size overflow");
    assert!(bad(&file(&[("general.alignment", Md::U32(24))], &[])), "alignment not a power of two");
    assert!(bad(&file(&[("general.alignment", Md::U64(32))], &[])), "alignment not u32");
    assert!(bad(&file(&[("general.alignment", Md::U32(0))], &[])));
    let mut bool2 = file(&[("b", Md::Bool(true))], &[]);
    let at = bool2.len() - 1;
    bool2[at] = 2;
    assert!(bad(&bool2), "bool byte 2");
    let mut utf8 = file(&[("s", Md::Str("ab".into()))], &[]);
    let at = utf8.len() - 1;
    utf8[at] = 0xff;
    assert!(bad(&utf8), "invalid UTF-8");
    assert!(bad(&file(&[("t", Md::Arr(13, vec![]))], &[])), "unknown array type");
    // nesting: MAX_DEPTH levels are fine, one more is refused (no stack exhaustion)
    let nest = |depth: usize| (1..depth).fold(Md::Arr(0, vec![Md::U8(1)]), |inner, _| Md::Arr(9, vec![inner]));
    assert!(!bad(&file(&[("n", nest(gguf::MAX_DEPTH))], &[])));
    assert!(bad(&file(&[("n", nest(gguf::MAX_DEPTH + 1))], &[])));
    let mut deep = b"GGUF".to_vec();
    deep.extend(3u32.to_le_bytes());
    deep.extend(0u64.to_le_bytes());
    deep.extend(1u64.to_le_bytes());
    put_str(&mut deep, "deep");
    deep.extend(9u32.to_le_bytes());
    for _ in 0..100_000 {
        deep.extend(9u32.to_le_bytes());
        deep.extend(1u64.to_le_bytes());
    }
    assert!(bad(&deep), "100k-deep nesting");
    // tensors outside the data section or overlapping; misaligned offsets
    let mut two = file(&[], &[t("x", GgmlType::F32, vec![8], 32), t("y", GgmlType::F32, vec![8], 32)]);
    let pos = two.windows(8).rposition(|w| w == 32u64.to_le_bytes()).unwrap(); // y's offset field
    two[pos..pos + 8].copy_from_slice(&0u64.to_le_bytes());
    assert!(bad(&two), "overlap");
    two[pos..pos + 8].copy_from_slice(&16u64.to_le_bytes());
    assert!(bad(&two), "misaligned offset");
    two[pos..pos + 8].copy_from_slice(&64u64.to_le_bytes());
    assert!(bad(&two), "past the data section");
    two[pos..pos + 8].copy_from_slice(&(u64::MAX - 31).to_le_bytes());
    assert!(bad(&two), "offset overflow");
}

/// Random corruption: overwrite bytes with random values, or u64 fields with large ones.
/// Every result is Ok or Err; nothing panics or allocates beyond the file's size.
#[test]
fn random_corruptions_never_panic() {
    let (kvs, tensors) = sample();
    let good = build(&kvs, &tensors, 32);
    let mut r = Rng::new(77);
    let mut errs = 0;
    for i in 0..30_000 {
        let mut b = good.clone();
        for _ in 0..1 + (r.next_u32() % 4) {
            let at = (r.next_u32() as usize) % b.len();
            match i % 3 {
                0 => b[at] = r.next_u32() as u8,
                1 if at + 8 <= b.len() => b[at..at + 8].copy_from_slice(&(r.next_u64() >> (r.next_u32() % 64)).to_le_bytes()),
                _ => b[at] ^= 1 << (r.next_u32() % 8),
            }
        }
        if r.next_u32().is_multiple_of(8) {
            b.truncate((r.next_u32() as usize) % b.len());
        }
        errs += gguf::parse_header(&b).is_err() as usize;
    }
    assert!(errs > 10_000, "{errs} errors: corruption should usually be caught");
}

#[test]
fn malformed_file_on_disk_is_an_error() {
    let (kvs, tensors) = sample();
    let good = build(&kvs, &tensors, 32);
    let p = tmp("trunc.gguf");
    std::fs::write(&p, &good[..good.len() - 1]).unwrap();
    assert!(matches!(Gguf::open(&p, Device::Gpu), Err(Error::Format(_))));
    std::fs::write(&p, []).unwrap();
    assert!(Gguf::open(&p, Device::Gpu).is_err());
}
