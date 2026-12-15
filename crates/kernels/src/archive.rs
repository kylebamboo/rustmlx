//! Persistent process-shared `MTLBinaryArchive` registry and debounced background flusher.

use metal::{Device, PipelineArchive};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

fn fnv1a_128(parts: &[&[u8]]) -> u128 {
    let mut h1 = 0xcbf2_9ce4_8422_2325u64;
    let mut h2 = 0x8422_2325_cbf2_9ce4u64;
    for p in parts {
        for &b in *p {
            h1 = (h1 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            h2 = (h2.wrapping_add(u64::from(b)) ^ (h1 >> 17)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    (u128::from(h1) << 64) | u128::from(h2)
}

fn archive_registry() -> &'static Mutex<HashMap<u128, Arc<PipelineArchive>>> {
    static ARCHIVES: std::sync::OnceLock<Mutex<HashMap<u128, Arc<PipelineArchive>>>> =
        std::sync::OnceLock::new();
    ARCHIVES.get_or_init(|| {
        extern "C" fn flush_at_exit() {
            if let Ok(map) = archive_registry().try_lock() {
                for arch in map.values() {
                    arch.flush_nonblocking();
                }
            }
        }
        metal::sys::register_atexit(flush_at_exit);
        Mutex::new(HashMap::new())
    })
}

pub(crate) fn schedule_background_archive_flush() {
    type Signal = Arc<(Mutex<u64>, std::sync::Condvar)>;
    static FLUSHER: std::sync::OnceLock<Option<Signal>> = std::sync::OnceLock::new();
    let sig = FLUSHER.get_or_init(|| {
        let pair: Signal = Arc::new((Mutex::new(0u64), std::sync::Condvar::new()));
        let worker_pair = Arc::clone(&pair);
        let spawned = std::thread::Builder::new()
            .name("rustmlx-pso-flush".into())
            .spawn(move || {
                let (lock, cvar) = &*worker_pair;
                let mut seen = 0u64;
                loop {
                    let mut seq = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while *seq == seen {
                        seq = cvar.wait(seq).unwrap_or_else(|e| e.into_inner());
                    }
                    // Debounce bursts of cold PSO compiles into a single `.metallib` write per shard.
                    loop {
                        let snap = *seq;
                        let (next, _) = cvar
                            .wait_timeout(seq, std::time::Duration::from_millis(200))
                            .unwrap_or_else(|e| e.into_inner());
                        seq = next;
                        if *seq == snap {
                            seen = snap;
                            break;
                        }
                    }
                    drop(seq);
                    let dirty_archives: Vec<Arc<PipelineArchive>> = archive_registry()
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .values()
                        .filter(|a| a.dirty_count() > 0)
                        .cloned()
                        .collect();
                    for arch in dirty_archives {
                        arch.flush();
                    }
                }
            });
        spawned.ok().map(|_| pair)
    });
    if let Some(pair) = sig {
        let (lock, cvar) = &**pair;
        let mut seq = lock.lock().unwrap_or_else(|e| e.into_inner());
        *seq = seq.wrapping_add(1);
        cvar.notify_one();
    }
}

fn os_build_version() -> &'static str {
    static BUILD: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    BUILD.get_or_init(|| metal::sys::sysctl_string(c"kern.osversion").unwrap_or_default())
}

pub(crate) fn open_pipeline_archive(
    device: &Device,
    tag: &str,
    source: &str,
    is_fast: bool,
) -> Option<Arc<PipelineArchive>> {
    let dev_name = device.name();
    let os_build = os_build_version();
    let mode_tag: &[u8] = if is_fast {
        b"|v3.2-fast-t1-s8|"
    } else {
        b"|v3.2-safe-precise-s8|"
    };
    let digest = fnv1a_128(&[
        dev_name.as_bytes(),
        b"|",
        os_build.as_bytes(),
        mode_tag,
        tag.as_bytes(),
        b"|",
        source.as_bytes(),
    ]);
    let mut map = archive_registry().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = map.get(&digest) {
        return Some(existing.clone());
    }
    let dir = std::env::temp_dir().join("rustmlx-pipeline-cache");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("pso-{tag}-{digest:032x}.metallib"));
    let arch = Arc::new(PipelineArchive::open(device, path)?);
    map.insert(digest, arch.clone());
    Some(arch)
}
