//! Tests for `policy::gpu_cache` against temp folders (the real cache is never touched).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use policy::gpu_cache::{estimate_size, run, validate_override, Config, MIN_AGE};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

fn tmp(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("rustmlx-gpucache-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

/// A folder holding one 1000-byte file, last modified `age_min` minutes ago.
fn folder(dir: &Path, name: &str, age_min: u64) -> PathBuf {
    let p = dir.join(name);
    fs::create_dir(&p).unwrap();
    fs::write(p.join("a.bin"), vec![0u8; 1000]).unwrap();
    age(&p.join("a.bin"), age_min);
    age(&p, age_min);
    p
}

fn age(p: &Path, age_min: u64) {
    File::open(p).unwrap().set_modified(SystemTime::now() - Duration::from_secs(age_min * 60)).unwrap();
}

fn cfg(dir: &Path, soft: u64) -> Config {
    Config { dir: dir.to_path_buf(), soft, hard: soft * 2, min_age: MIN_AGE, scan_budget: Duration::from_secs(5) }
}

#[test]
fn small_folder_untouched() {
    let d = tmp("small");
    folder(&d, "gpuarchiver-aa", 500);
    let r = run(&cfg(&d, 10_000)).unwrap();
    assert_eq!((r.removed, r.freed), (0, 0));
    assert!(d.join("gpuarchiver-aa").exists());
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn prunes_oldest_first_to_half_limit_and_keeps_young() {
    let d = tmp("prune");
    for i in 0..20u64 {
        folder(&d, &format!("gpuarchiver-old{i:02}"), 120 + i); // larger i = older
    }
    folder(&d, "gpuarchiver-young", 5);
    assert_eq!(estimate_size(&d, Duration::from_secs(5)).total(), 21_000);
    let r = run(&cfg(&d, 10_000)).unwrap(); // soft 10 kB, target 5 kB
    assert_eq!(r.before, 21_000);
    assert_eq!(r.freed, 16_000);
    assert_eq!(r.removed, 16);
    assert!(d.join("gpuarchiver-young").exists());
    for i in 0..20u64 {
        // the 16 oldest (i = 4..20) are gone, the 4 newest old ones remain
        assert_eq!(d.join(format!("gpuarchiver-old{i:02}")).exists(), i < 4, "folder {i}");
    }
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn symlinks_and_foreign_names_are_left_alone() {
    let d = tmp("foreign");
    let outside = tmp("foreign-outside");
    fs::write(outside.join("keep.txt"), vec![0u8; 100]).unwrap();
    for i in 0..15u64 {
        folder(&d, &format!("gpuarchiver-o{i}"), 200);
    }
    std::os::unix::fs::symlink(&outside, d.join("gpuarchiver-link")).unwrap();
    folder(&d, "other-folder", 500);
    fs::write(d.join("gpuarchiver-file"), vec![0u8; 500]).unwrap();
    run(&cfg(&d, 10_000)).unwrap();
    assert!(outside.join("keep.txt").exists());
    assert!(fs::symlink_metadata(d.join("gpuarchiver-link")).is_ok());
    assert!(d.join("other-folder").exists());
    assert!(d.join("gpuarchiver-file").exists());
    let _ = fs::remove_dir_all(&d);
    let _ = fs::remove_dir_all(&outside);
}

#[test]
fn fails_over_hard_limit_when_everything_is_young() {
    let d = tmp("young");
    for i in 0..30u64 {
        folder(&d, &format!("gpuarchiver-y{i}"), 3);
    }
    let e = run(&cfg(&d, 10_000)).unwrap_err();
    assert!(e.contains("within the last 60 min") && e.contains("make lint"), "{e}");
    assert_eq!(fs::read_dir(&d).unwrap().count(), 30);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn absent_folder_passes() {
    let d = std::env::temp_dir().join(format!("rustmlx-gpucache-{}-absent", std::process::id()));
    let r = run(&cfg(&d, 10_000)).unwrap();
    assert_eq!(r.before, 0);
}

#[test]
fn nested_young_write_protects_folder_with_old_mtime() {
    let d = tmp("nested");
    for i in 0..15u64 {
        folder(&d, &format!("gpuarchiver-o{i:02}"), 300 + i);
    }
    // Oldest folder: its own mtime is ancient, but a file in a subfolder was just written.
    let busy = d.join("gpuarchiver-o14");
    fs::create_dir(busy.join("sub")).unwrap();
    fs::write(busy.join("sub/live.bin"), vec![0u8; 1000]).unwrap();
    age(&busy.join("sub"), 400);
    age(&busy, 400);
    run(&cfg(&d, 10_000)).unwrap();
    assert!(busy.join("sub/live.bin").exists(), "folder with a recent nested write was deleted");
    assert!(!d.join("gpuarchiver-o13").exists());
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn override_must_look_like_the_cache() {
    let base = tmp("override");
    let named = base.join("com.apple.gpuarchiver");
    let other = base.join("somewhere");
    fs::create_dir_all(&named).unwrap();
    fs::create_dir_all(&other).unwrap();
    assert!(validate_override(&named, false).is_some());
    assert!(validate_override(&other, false).is_none());
    assert!(validate_override(&other, true).is_some());
    assert!(validate_override(Path::new("/"), true).is_none());
    assert!(validate_override(Path::new("/Users"), true).is_none());
    if let Some(h) = std::env::var_os("HOME") {
        assert!(validate_override(Path::new(&h), true).is_none());
    }
    assert!(validate_override(&base.join("missing"), true).is_none());
    let _ = fs::remove_dir_all(&base);
}

fn real_size(d: &Path) -> u64 {
    let mut t = 0;
    for e in fs::read_dir(d).unwrap().flatten() {
        let md = fs::symlink_metadata(e.path()).unwrap();
        t += if md.is_dir() { real_size(&e.path()) } else { md.len() };
    }
    t
}

#[test]
fn big_old_folders_first_do_not_empty_the_cache() {
    let d = tmp("adversarial");
    for i in 0..10u64 {
        let p = d.join(format!("gpuarchiver-big{i:02}"));
        fs::create_dir(&p).unwrap();
        fs::write(p.join("a.bin"), vec![0u8; 10_000]).unwrap();
        age(&p.join("a.bin"), 1000 + i);
        age(&p, 1000 + i);
    }
    for i in 0..70u64 {
        folder(&d, &format!("gpuarchiver-small{i:02}"), 200 + i);
    }
    // 80 folders (> 16 samples), total 170_000, soft 100_000 -> target 50_000: all 10 big folders and the 20 oldest small ones go.
    let mut c = cfg(&d, 100_000);
    c.scan_budget = Duration::ZERO;
    let r = run(&c).unwrap();
    let left = real_size(&d);
    assert!(left <= 50_000 && left > 40_000, "left {left}: {r:?}");
    assert!((0..45).all(|i| d.join(format!("gpuarchiver-small{i:02}")).exists()), "newer small folders must survive");
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn unprunable_bulk_does_not_trigger_deleting_everything() {
    let d = tmp("other-heavy");
    fs::write(d.join("stray.bin"), vec![0u8; 12_000]).unwrap();
    for i in 0..10u64 {
        folder(&d, &format!("gpuarchiver-o{i}"), 300);
    }
    // total 22_000 > soft 20_000 but 12_000 of it can never be deleted and is above half the soft limit.
    let r = run(&cfg(&d, 20_000)).unwrap();
    assert_eq!(r.removed, 0, "{r:?}");
    assert_eq!(r.other, 12_000);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn unreadable_nested_entry_protects_folder() {
    use std::os::unix::fs::PermissionsExt;
    let d = tmp("unreadable");
    for i in 0..15u64 {
        folder(&d, &format!("gpuarchiver-o{i:02}"), 300 + i);
    }
    let busy = d.join("gpuarchiver-o14");
    let sub = busy.join("sub");
    fs::create_dir(&sub).unwrap();
    fs::write(sub.join("x.bin"), b"x").unwrap();
    age(&sub.join("x.bin"), 400);
    age(&sub, 400);
    age(&busy, 400);
    fs::set_permissions(&sub, fs::Permissions::from_mode(0o444)).unwrap(); // listable, children cannot be stat'ed
    let r = run(&cfg(&d, 10_000)).unwrap();
    fs::set_permissions(&sub, fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(r.skips.unreadable, 1, "{r:?}");
    assert!(r.errors.is_empty(), "{r:?}");
    assert!(sub.join("x.bin").exists());
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn failure_message_splits_young_and_unprunable() {
    let d = tmp("msg it's");
    for i in 0..30u64 {
        folder(&d, &format!("gpuarchiver-y{i}"), 3);
    }
    fs::write(d.join("stray.bin"), vec![0u8; 5000]).unwrap();
    let e = run(&cfg(&d, 10_000)).unwrap_err();
    assert!(e.contains("other entries"), "{e}");
    let _ = fs::remove_dir_all(&d);
}
