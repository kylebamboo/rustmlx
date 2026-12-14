#![allow(clippy::unwrap_used)]
use super::*;
use crate::{Array, Device};

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rustmlx-export-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn arr(v: f32) -> Array {
    Array::from_slice(&[v, v], &[2], Device::Cpu).unwrap()
}

fn index(d: &Path, files: &[&str]) {
    let map: Vec<(String, String)> = files.iter().enumerate().map(|(i, f)| (format!("t{i}"), f.to_string())).collect();
    std::fs::write(d.join(INDEX_FILE), index_text(&map, 0)).unwrap();
}

fn touch(d: &Path, f: &str) {
    crate::safetensors::save(d.join(f), &[("a", &arr(1.0))], &[]).unwrap();
}

fn refused(d: &Path) -> bool {
    matches!(dir_state(d), Err(Error::Unsupported(_)))
}

/// The supported states (docs/FP_CONTRACT_FULL_FINETUNE.md, "Crash safety")
#[test]
fn supported_dir_states() {
    let d = tmp("state-ok");
    assert_eq!(dir_state(&d.join("absent")).unwrap(), DirState::Empty);
    std::fs::write(d.join("config.json"), b"{}").unwrap();
    assert_eq!(dir_state(&d).unwrap(), DirState::Empty);
    touch(&d, "model.safetensors");
    assert_eq!(dir_state(&d).unwrap(), DirState::Single);
    std::fs::remove_file(d.join("model.safetensors")).unwrap();
    touch(&d, "model-00001-of-00002.safetensors");
    touch(&d, "model-00002-of-00002.safetensors");
    index(&d, &["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
    assert_eq!(dir_state(&d).unwrap(), DirState::Indexed);
    // hidden temporaries are not weight files
    std::fs::write(d.join(".model-00001-of-00002.safetensors.tmp-1"), b"").unwrap();
    assert_eq!(dir_state(&d).unwrap(), DirState::Indexed);
    let _ = std::fs::remove_dir_all(&d);
}

/// Every other state is refused before anything is written
#[test]
fn unsupported_dir_states_are_refused() {
    // mlx-lm style shards without an index (the loader globs them)
    let d = tmp("state-glob");
    touch(&d, "model-00001-of-00002.safetensors");
    touch(&d, "model-00002-of-00002.safetensors");
    assert!(refused(&d));
    // a stale index next to model.safetensors: the new standard shard names could complete it
    let d2 = tmp("state-stale");
    touch(&d2, "model.safetensors");
    index(&d2, &["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
    assert!(refused(&d2));
    // a complete index plus a model.safetensors or a shard it does not name
    let d3 = tmp("state-extra");
    touch(&d3, "model-00001-of-00001.safetensors");
    index(&d3, &["model-00001-of-00001.safetensors"]);
    touch(&d3, "model.safetensors");
    assert!(refused(&d3));
    std::fs::remove_file(d3.join("model.safetensors")).unwrap();
    touch(&d3, "model-old.safetensors");
    assert!(refused(&d3));
    // an index naming model.safetensors, a path, a hidden or a non-model file
    for bad in ["model.safetensors", "sub/model-1.safetensors", ".model-1.safetensors", "weights.safetensors", "model/../model-1.safetensors", "model\\..\\model-1.safetensors"] {
        let d4 = tmp("state-names");
        touch(&d4, "model.safetensors");
        index(&d4, &[bad]);
        assert!(refused(&d4), "{bad}");
        let _ = std::fs::remove_dir_all(&d4);
    }
    // an unreadable index
    let d5 = tmp("state-bad-index");
    std::fs::write(d5.join(INDEX_FILE), b"{not json").unwrap();
    assert!(refused(&d5));
    std::fs::write(d5.join(INDEX_FILE), br#"{"weight_map":{"a":1}}"#).unwrap();
    assert!(refused(&d5));
    for x in [d, d2, d3, d5] {
        let _ = std::fs::remove_dir_all(&x);
    }
}

#[test]
fn stale_shard_cleanup_is_best_effort() {
    let d = tmp("cleanup");
    let keep = d.join("model-00001-of-00001.safetensors");
    std::fs::write(&keep, b"").unwrap();
    std::fs::write(d.join("model-old.safetensors"), b"").unwrap();
    // a stale "shard" that cannot be removed as a file (a directory) is skipped, not an error
    std::fs::create_dir_all(d.join("model-dir.safetensors")).unwrap();
    cleanup_stale_shards(&d, std::slice::from_ref(&keep));
    assert!(keep.exists() && !d.join("model-old.safetensors").exists() && d.join("model-dir.safetensors").exists());
    cleanup_stale_shards(&d.join("missing"), &[]);
    let _ = std::fs::remove_dir_all(&d);
}
