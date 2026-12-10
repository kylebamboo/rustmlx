#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase 4.1: safetensors round trips, zero-copy mapping, the misaligned copy fallback,
//! and mapped tensors computing identically on both streams.

use kernels::metal::HOSTMEM_LIVE;
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustmlx::safetensors::{self, SafeTensors};
use rustmlx::{Array, Device};
use std::path::PathBuf;
use std::sync::atomic::Ordering;

/// Tests here count live mappings (a process-wide counter): run them one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn tmp_dir() -> PathBuf {
    std::env::temp_dir().join(format!("rustmlx-test-{}", std::process::id()))
}

fn tmp(name: &str) -> PathBuf {
    std::fs::create_dir_all(tmp_dir()).unwrap();
    tmp_dir().join(name)
}

/// Remove a test file and, if now empty, the per-process directory.
fn cleanup(p: &std::path::Path) {
    std::fs::remove_file(p).ok();
    std::fs::remove_dir(tmp_dir()).ok();
}

#[test]
fn round_trip_every_dtype_zero_copy() {
    let _serial = serial();
    let mut r = Rng::new(91);
    let vals: Vec<f32> = (0..7 * 5).map(|_| r.uniform(-3.0, 3.0)).collect();
    let g = Device::Gpu;
    let a32 = Array::from_slice(&vals, &[7, 5], g).unwrap();
    let a16 = a32.astype(Dtype::F16);
    let ab = a32.astype(Dtype::BF16).slice(0, 1, 4); // a view: saved contiguously
    let idx = Array::from_indices(&[1, 2, 3, u32::MAX], &[2, 2], g).unwrap();
    let empty = Array::from_slice(&[], &[0, 3], g).unwrap();
    let p = tmp("rt.safetensors");
    let ts: [(&str, &Array); 5] = [("w.f32", &a32), ("w.f16", &a16), ("w.bf16", &ab), ("idx", &idx), ("empty", &empty)];
    safetensors::save(&p, &ts, &[("format", "mlx")]).unwrap();
    let st = SafeTensors::open(&p, g).unwrap();
    assert!(st.is_mapped(), "save pads the header: zero-copy");
    assert_eq!(st.metadata(), [("format".to_string(), "mlx".to_string())]);
    assert_eq!(st.names().collect::<Vec<_>>(), ["w.f32", "w.f16", "w.bf16", "idx", "empty"]);
    for (name, a) in ts {
        let b = st.get(name).unwrap();
        assert!(st.is_shared(name), "{name}");
        assert_eq!((b.dtype(), b.shape()), (a.dtype(), a.shape()), "{name}");
        assert_eq!(b.to_bits().unwrap(), a.to_bits().unwrap(), "{name}");
    }
    assert!(st.get("nope").is_err());
    cleanup(&p);
}

/// Mapped tensors at non-zero element offsets feed GPU kernels and the CPU stream alike.
#[test]
fn mapped_tensors_compute_identically_on_both_streams() {
    let _serial = serial();
    let mut r = Rng::new(92);
    let (m, k, n) = (3, 64, 40);
    let x: Vec<f32> = (0..m * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    let w: Vec<f32> = (0..n * k).map(|_| r.uniform(-1.0, 1.0)).collect();
    let p = tmp("mm.safetensors");
    let pad = Array::from_slice(&[0.0; 3], &[3], Device::Gpu).unwrap().astype(Dtype::BF16); // odd element offsets after it
    let wa = Array::from_slice(&w, &[n, k], Device::Gpu).unwrap().astype(Dtype::BF16);
    safetensors::save(&p, &[("pad", &pad), ("w", &wa)], &[]).unwrap();
    let want = Array::from_slice(&x, &[m, k], Device::Gpu).unwrap().astype(Dtype::BF16).matmul(&wa.t()).to_bits().unwrap();
    for dev in [Device::Gpu, Device::Cpu] {
        let st = SafeTensors::open(&p, dev).unwrap();
        let wl = st.get("w").unwrap();
        assert!(wl.offset() > 0 && st.is_shared("w"));
        let got = Array::from_slice(&x, &[m, k], dev).unwrap().astype(Dtype::BF16).matmul(&wl.t()).to_bits().unwrap();
        assert_eq!(got, want, "{dev:?}");
    }
    cleanup(&p);
}

fn raw_file(header: &str, data_start_mod8: usize, data: &[u8]) -> Vec<u8> {
    let mut h = header.to_string();
    while (8 + h.len()) % 8 != data_start_mod8 {
        h.push(' ');
    }
    let mut f = (h.len() as u64).to_le_bytes().to_vec();
    f.extend_from_slice(h.as_bytes());
    f.extend_from_slice(data);
    f
}

#[test]
fn unaligned_layouts_load_correctly() {
    let _serial = serial();
    let p = tmp("misaligned.safetensors");
    // F16 [1.0], F32 [1.5] at data offset 2 (misaligned within the data section), F16
    // [1.0, -2.0] at data offset 6 (odd element offset).
    let header = r#"{"h":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"a":{"dtype":"F32","shape":[1],"data_offsets":[2,6]},"b":{"dtype":"F16","shape":[2],"data_offsets":[6,10]}}"#;
    let mut data = 0x3c00u16.to_le_bytes().to_vec();
    data.extend_from_slice(&1.5f32.to_le_bytes());
    data.extend_from_slice(&0x3c00u16.to_le_bytes());
    data.extend_from_slice(&0xc000u16.to_le_bytes());
    for start in [0usize, 1, 3, 6] {
        std::fs::write(&p, raw_file(header, start, &data)).unwrap();
        let st = SafeTensors::open(&p, Device::Gpu).unwrap();
        // data section aligned -> the mapping itself; otherwise one aligned copy
        assert_eq!(st.is_mapped(), start == 0, "start {start}");
        assert!(st.is_shared("h") && st.is_shared("b"));
        assert!(!st.is_shared("a"), "F32 at data offset 2 is copied on its own");
        assert_eq!(st.get("h").unwrap().to_vec().unwrap(), vec![1.0]);
        assert_eq!(st.get("a").unwrap().to_vec().unwrap(), vec![1.5]);
        let b = st.get("b").unwrap();
        assert_eq!(b.to_vec().unwrap(), vec![1.0, -2.0]);
        assert_eq!((&b * &b).to_vec().unwrap(), vec![1.0, 4.0], "GPU op on an F16 at an odd element offset");
        let bc = b.on(Device::Cpu);
        assert_eq!((&bc * &bc).to_vec().unwrap(), vec![1.0, 4.0]);
    }
    cleanup(&p);
}

#[test]
fn malformed_files_are_errors_and_mappings_are_released() {
    let _serial = serial();
    let p = tmp("bad.safetensors");
    for bytes in [vec![], vec![1, 2, 3], {
        let mut v = 4u64.to_le_bytes().to_vec();
        v.extend_from_slice(b"{\"a\"");
        v
    }] {
        std::fs::write(&p, bytes).unwrap();
        assert!(SafeTensors::open(&p, Device::Gpu).is_err());
    }
    assert!(SafeTensors::open(tmp("does-not-exist"), Device::Gpu).is_err());

    // the mapping lives exactly as long as the storage (file object or any tensor) does
    let a = Array::from_slice(&[1.0; 1000], &[1000], Device::Gpu).unwrap();
    safetensors::save(&p, &[("a", &a)], &[]).unwrap();
    let before = HOSTMEM_LIVE.load(Ordering::SeqCst);
    let st = SafeTensors::open(&p, Device::Gpu).unwrap();
    let t = st.get("a").unwrap();
    drop(st);
    assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), before + 1, "tensor keeps the mapping");
    assert_eq!((&t + &t).sum(-1).to_vec().unwrap(), vec![2000.0]);
    drop(t);
    assert_eq!(HOSTMEM_LIVE.load(Ordering::SeqCst), before, "mapping released");
    cleanup(&p);
}

#[test]
fn saving_over_an_open_file_and_oversized_files() {
    let _serial = serial();
    let p = tmp("replace.safetensors");
    let a = Array::from_slice(&(0..4096).map(|i| i as f32).collect::<Vec<_>>(), &[4096], Device::Gpu).unwrap();
    safetensors::save(&p, &[("a", &a)], &[]).unwrap();
    let st = SafeTensors::open(&p, Device::Gpu).unwrap();
    assert!(st.is_mapped());
    let held = st.get("a").unwrap();
    // replace the file with a much smaller one while it is mapped: the mapping keeps the
    // old contents (save renames a new file into place; it never truncates in place)
    let b = Array::from_slice(&[7.0], &[1], Device::Gpu).unwrap();
    use std::os::unix::fs::MetadataExt;
    let inode = std::fs::metadata(&p).unwrap().ino();
    safetensors::save(&p, &[("b", &b)], &[]).unwrap();
    // the guard: a new file was renamed into place (truncating the mapped file in place
    // may raise SIGBUS or change data under live arrays; macOS does not always fault, so
    // the values below alone would not catch it)
    assert_ne!(std::fs::metadata(&p).unwrap().ino(), inode, "save must replace the file, not rewrite it in place");
    assert_eq!(held.to_vec().unwrap()[4095], 4095.0);
    assert_eq!((&held + &held).to_vec().unwrap()[4095], 8190.0);
    assert_eq!(SafeTensors::open(&p, Device::Gpu).unwrap().get("b").unwrap().to_vec().unwrap(), vec![7.0]);
    drop((st, held));

    // a file larger than one Metal buffer may be: tensors are copied one by one
    safetensors::save(&p, &[("a", &a), ("b", &b)], &[]).unwrap();
    let st = SafeTensors::open_with_buffer_limit(&p, Device::Gpu, 1024).unwrap();
    assert!(!st.is_mapped() && !st.is_shared("a") && !st.is_shared("b"));
    assert_eq!(st.get("a").unwrap().to_bits().unwrap(), a.to_bits().unwrap());
    assert_eq!(st.get("b").unwrap().to_vec().unwrap(), vec![7.0]);
    let leftovers: Vec<_> = std::fs::read_dir(tmp_dir()).unwrap().filter_map(|e| e.ok()).filter(|e| e.file_name().to_string_lossy().contains(".tmp-")).collect();
    assert!(leftovers.is_empty(), "no temporary files left behind");
    cleanup(&p);
}

/// Every *.safetensors / *.json under $RUSTMLX_MODEL_DIR parses; each tensor reads.
/// `RUSTMLX_MODEL_DIR=... cargo test --release -p rustmlx --test safetensors -- --ignored`
#[test]
#[ignore]
fn real_model_files() {
    let _serial = serial();
    let dir = PathBuf::from(std::env::var("RUSTMLX_MODEL_DIR").expect("set RUSTMLX_MODEL_DIR"));
    let mut n = 0;
    for e in std::fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("");
        if ext == "json" {
            let text = std::fs::read(&p).unwrap();
            let j = rustmlx::json::parse_bytes(&text).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            assert_eq!(rustmlx::json::parse(&j.to_json()).unwrap(), j);
            n += 1;
        } else if ext == "safetensors" {
            let st = SafeTensors::open(&p, Device::Gpu).unwrap();
            for t in st.tensors() {
                if t.rustmlx_dtype().is_none() {
                    assert!(st.get(&t.name).is_err(), "{}: unsupported dtype {}", t.name, t.dtype);
                    continue;
                }
                let a = st.get(&t.name).unwrap();
                let _ = st.is_shared(&t.name); // false only for tensors beyond 32-bit element indexing
                // touch the first and last rows only (a full read would page in everything)
                if a.size() > 0 {
                    let first = a.reshape(&[a.size()]).slice(0, 0, 1).to_bits().unwrap();
                    let last = a.reshape(&[a.size()]).slice(0, a.size() - 1, a.size()).to_bits().unwrap();
                    assert_eq!((first.len(), last.len()), (1, 1));
                }
            }
            n += 1;
        }
    }
    assert!(n > 0);
}
