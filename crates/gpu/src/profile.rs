//! Span profiling of the frame path, the same on native and in the browser: named intervals
//! (start, end in ms of one clock) recorded into a per-thread buffer while profiling is on.
//! Off by default and then free (one thread-local flag test per span). The clock is set by the
//! front end (`Instant` natively, `performance.now()` in the browser): std's clock does not
//! exist on wasm32-unknown-unknown.
//!
//! Spans nest by time (a GPU read-back inside a stage): `scripts/profile_run2.sh` turns them into
//! flame charts and per-stage tables.

use std::cell::{Cell, RefCell};

/// One recorded interval.
#[derive(Clone, Debug)]
pub struct Span {
    pub name: &'static str,
    pub start: f64,
    pub end: f64,
}

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static CLOCK: Cell<Option<fn() -> f64>> = const { Cell::new(None) };
    static SPANS: RefCell<Vec<Span>> = const { RefCell::new(Vec::new()) };
}

/// Turns recording on with `clock` (ms), or off (None).
pub fn enable(clock: Option<fn() -> f64>) {
    ON.with(|o| o.set(clock.is_some()));
    CLOCK.with(|c| c.set(clock));
}

pub fn enabled() -> bool {
    ON.with(|o| o.get())
}

/// The profiling clock (ms); 0 when off.
pub fn now() -> f64 {
    CLOCK.with(|c| c.get().map_or(0.0, |f| f()))
}

/// Records `name` from `start` (a [`now`] value) to now.
pub fn record(name: &'static str, start: f64) {
    if enabled() {
        let end = now();
        SPANS.with(|s| s.borrow_mut().push(Span { name, start, end }));
    }
}

/// Starts a span: `let t = profile::start(); ...; profile::record("x", t)`.
pub fn start() -> f64 {
    if enabled() {
        now()
    } else {
        0.0
    }
}

/// Takes the recorded spans.
pub fn take() -> Vec<Span> {
    SPANS.with(|s| std::mem::take(&mut *s.borrow_mut()))
}
