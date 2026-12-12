//! The structural plan cache: generation guard and bounds.

use super::plan::*;
use std::sync::Arc;

/// Review fix: a plan built before a clear is never stored after it, oversized keys are
/// not kept, and the total key size stays bounded.
#[test]
fn generation_guard_and_bounds() {
    let _g = super::region_tests::serial(); // (it clears the cache the region tests count on)
    let has = |k: &[u64]| plan_cache_get(k).is_some();
    let stale = PLAN_GENERATION.load(std::sync::atomic::Ordering::Acquire);
    clear_plan_cache(); // a clear lands between planning and the put
    let key = vec![u64::MAX, 0xdead, 3];
    plan_cache_put(key.clone(), Arc::new(vec![]), stale);
    assert!(!has(&key), "stale plan stored after a clear");
    let now = PLAN_GENERATION.load(std::sync::atomic::Ordering::Acquire);
    plan_cache_put(key.clone(), Arc::new(vec![]), now);
    assert!(has(&key));
    let big = vec![u64::MAX - 7; PLAN_CACHE_MAX_WORDS / 4 + 1];
    plan_cache_put(big.clone(), Arc::new(vec![]), now);
    assert!(!has(&big), "oversized key kept");
    for i in 0..8u64 {
        plan_cache_put(vec![i + 100; PLAN_CACHE_MAX_WORDS / 4], Arc::new(vec![]), now);
    }
    let words: usize = PLAN_CACHE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |m| m.values().flatten().map(|(k, _)| k.len()).sum());
    assert!(words <= PLAN_CACHE_MAX_WORDS, "{words} key words kept");
}
