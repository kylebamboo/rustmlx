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
    plan_cache_put(key.clone(), Arc::new(vec![]), stale, None);
    assert!(!has(&key), "stale plan stored after a clear");
    let now = PLAN_GENERATION.load(std::sync::atomic::Ordering::Acquire);
    plan_cache_put(key.clone(), Arc::new(vec![]), now, None);
    assert!(has(&key));
    let big = vec![u64::MAX - 7; PLAN_CACHE_MAX_WORDS / 4 + 1];
    plan_cache_put(big.clone(), Arc::new(vec![]), now, None);
    assert!(!has(&big), "oversized key kept");
    // a quarter of the word bound each: the fifth empties the cache (it is full), the rest fit
    let quarter = |i: u64| vec![i + 100; PLAN_CACHE_MAX_WORDS / 4];
    // a plan in flight across these puts (its generation read now): emptying a full cache is
    // not a clear, so it is still stored afterwards
    let in_flight = PLAN_GENERATION.load(std::sync::atomic::Ordering::Acquire);
    let mut after_fifth = (0, 0);
    for i in 0..8u64 {
        // the generation now (no plan is in flight here): a put is refused only after a clear
        let generation = PLAN_GENERATION.load(std::sync::atomic::Ordering::Acquire);
        plan_cache_put(quarter(i), Arc::new(vec![]), generation, None);
        if i == 4 {
            after_fifth = plan_epoch();
        }
    }
    assert!((0..4).all(|i| !has(&quarter(i))), "emptied when full");
    if plan_epoch() == after_fifth {
        assert!((4..8).all(|i| has(&quarter(i))), "the keys since the emptying stay");
    }
    let late = vec![u64::MAX - 1, 7];
    plan_cache_put(late.clone(), Arc::new(vec![]), in_flight, None);
    assert!(has(&late), "a full cache's emptying refused another plan");
    let words: usize = PLAN_CACHE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |m| m.values().flatten().map(|(k, ..)| k.len()).sum());
    assert!(words <= PLAN_CACHE_MAX_WORDS, "{words} key words kept");
}
