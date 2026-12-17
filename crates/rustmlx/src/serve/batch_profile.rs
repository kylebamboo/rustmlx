//! Lightweight `RUSTMLX_PROFILE_BATCH=1` per-step wall-clock profiler for `serve/batch_step.rs`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUSTMLX_PROFILE_BATCH").is_some_and(|v| v != "0" && !v.is_empty()))
}

pub(super) struct BatchStepClock {
    on: bool,
    t0: Instant,
    mark: Instant,
    sample_us: u64,
    draft_us: u64,
    build_us: u64,
    eval_us: u64,
    verify_us: u64,
}

impl BatchStepClock {
    pub(super) fn start() -> Self {
        let now = Instant::now();
        Self { on: enabled(), t0: now, mark: now, sample_us: 0, draft_us: 0, build_us: 0, eval_us: 0, verify_us: 0 }
    }
    fn lap(&mut self) -> u64 {
        if !self.on {
            return 0;
        }
        let now = Instant::now();
        let d = now.saturating_duration_since(self.mark).as_micros() as u64;
        self.mark = now;
        d
    }
    pub(super) fn mark_sample(&mut self) { self.sample_us += self.lap(); }
    pub(super) fn mark_draft(&mut self) { self.draft_us += self.lap(); }
    pub(super) fn mark_build(&mut self) { self.build_us += self.lap(); }
    pub(super) fn mark_eval(&mut self) { self.eval_us += self.lap(); }
    pub(super) fn mark_verify(&mut self) { self.verify_us += self.lap(); }
    pub(super) fn finish(&mut self, b: usize, m_tot: usize) {
        if !self.on {
            return;
        }
        static STEPS: AtomicU64 = AtomicU64::new(0);
        static SUM_B: AtomicU64 = AtomicU64::new(0);
        static SUM_M: AtomicU64 = AtomicU64::new(0);
        static SUM_TOT: AtomicU64 = AtomicU64::new(0);
        static SUM_SAMP: AtomicU64 = AtomicU64::new(0);
        static SUM_DRAFT: AtomicU64 = AtomicU64::new(0);
        static SUM_BUILD: AtomicU64 = AtomicU64::new(0);
        static SUM_EVAL: AtomicU64 = AtomicU64::new(0);
        static SUM_VER: AtomicU64 = AtomicU64::new(0);
        let now = Instant::now();
        let tot = now.saturating_duration_since(self.t0).as_micros() as u64;
        let n = STEPS.fetch_add(1, Relaxed) + 1;
        let sb = SUM_B.fetch_add(b as u64, Relaxed) + b as u64;
        let sm = SUM_M.fetch_add(m_tot as u64, Relaxed) + m_tot as u64;
        let st = SUM_TOT.fetch_add(tot, Relaxed) + tot;
        let ss = SUM_SAMP.fetch_add(self.sample_us, Relaxed) + self.sample_us;
        let sd = SUM_DRAFT.fetch_add(self.draft_us, Relaxed) + self.draft_us;
        let sbl = SUM_BUILD.fetch_add(self.build_us, Relaxed) + self.build_us;
        let se = SUM_EVAL.fetch_add(self.eval_us, Relaxed) + self.eval_us;
        let sv = SUM_VER.fetch_add(self.verify_us, Relaxed) + self.verify_us;
        self.t0 = now;
        self.mark = now;
        self.sample_us = 0;
        self.draft_us = 0;
        self.build_us = 0;
        self.eval_us = 0;
        self.verify_us = 0;
        if n.is_multiple_of(100) {
            let f = n as f64 * 1000.0;
            eprintln!(
                "[batch_profile n={n} avg_B={:.2} avg_M={:.2}] step={:.2}ms | sample={:.2}ms draft={:.2}ms build={:.2}ms eval={:.2}ms verify={:.2}ms",
                sb as f64 / n as f64, sm as f64 / n as f64,
                st as f64 / f, ss as f64 / f, sd as f64 / f, sbl as f64 / f, se as f64 / f, sv as f64 / f
            );
        }
    }
}
