//! The debug-build startup warning.
//!
//! `PROFILE` is a compile-time constant forwarded by the crate's `build.rs`,
//! so the branch under test follows the profile the tests are compiled in:
//! plain `cargo test` (debug) pins the warning; a release test run checks
//! its absence.

use kokorin_cli::debug_build_warning;

const EXPECTED_LINE: &str =
    "[perf] debug build: scalar host work adds ~1.2 s/step and starves the GPU during denoise (measured head 1238 ms debug vs 111 ms release); build with --release for GPU runs";

#[test]
fn warning_is_exactly_one_pinned_line_in_debug() {
    if let Some(line) = debug_build_warning() {
        assert_eq!(line, EXPECTED_LINE);
        assert!(!line.contains('\n'), "must be a single line: {line}");
    }
    // Compiled in release: `None`, nothing to pin — see the pairing test.
}

#[test]
fn warning_presence_matches_compile_profile() {
    // The test crate sees the same build.rs-forwarded `PROFILE` as the lib,
    // so presence must agree with it exactly (release ⇒ None, no warning).
    let expected = env!("PROFILE") == "debug";
    assert_eq!(debug_build_warning().is_some(), expected);
}
