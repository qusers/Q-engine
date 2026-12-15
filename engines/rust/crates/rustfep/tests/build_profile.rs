//! Canary for the test profile (docs/test-profile.md): the debug pass of
//! `cargo test` is optimised but must keep integer-overflow checks.

use std::hint::black_box;

#[test]
fn overflow_checks_follow_debug_assertions() {
    if !cfg!(debug_assertions) {
        return; // release pass: both are off by design
    }
    let overflow = std::panic::catch_unwind(|| black_box(u8::MAX) + black_box(1u8));
    assert!(
        overflow.is_err(),
        "debug assertions are on but integer overflow did not panic; \
         keep overflow-checks = true in [profile.test]"
    );
}
