//! Per-stage wall-clock accounting. Cheap enough to leave on: one mutex lock per stage call.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Instant;

use serde::Serialize;

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct StageTotal {
    pub ms: f64,
    pub calls: u64,
}

#[derive(Debug, Default)]
pub struct StageTimer {
    totals: Mutex<BTreeMap<&'static str, StageTotal>>,
}

impl StageTimer {
    pub fn add(&self, stage: &'static str, ms: f64) {
        let mut t = self.totals.lock().unwrap();
        let e = t.entry(stage).or_default();
        e.ms += ms;
        e.calls += 1;
    }

    pub fn time<T>(&self, stage: &'static str, f: impl FnOnce() -> T) -> T {
        let t0 = Instant::now();
        let out = f();
        self.add(stage, t0.elapsed().as_secs_f64() * 1000.0);
        out
    }

    pub fn snapshot(&self) -> BTreeMap<&'static str, StageTotal> {
        self.totals.lock().unwrap().clone()
    }

    pub fn reset(&self) {
        self.totals.lock().unwrap().clear();
    }
}

/// "stage=12.3ms(n) ..." sorted by total time, descending; `per` divides totals (e.g. frames).
pub fn format_breakdown(totals: &BTreeMap<&'static str, StageTotal>, per: f64) -> String {
    let mut v: Vec<_> = totals.iter().collect();
    v.sort_by(|a, b| b.1.ms.partial_cmp(&a.1.ms).unwrap());
    v.iter().map(|(k, t)| format!("{k}={:.1}ms", t.ms / per.max(1.0))).collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulates_per_stage() {
        let t = StageTimer::default();
        t.add("a", 2.0);
        t.add("a", 3.0);
        let x = t.time("b", || 7);
        assert_eq!(x, 7);
        let s = t.snapshot();
        assert_eq!(s["a"].calls, 2);
        assert!((s["a"].ms - 5.0).abs() < 1e-9);
        assert_eq!(s["b"].calls, 1);
        assert!(format_breakdown(&s, 1.0).starts_with("a=5.0ms"));
    }
}
