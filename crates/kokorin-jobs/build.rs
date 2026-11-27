//! Forwards Cargo's build-script-only `PROFILE` into the crate's compile-time
//! environment so the step-1 `[Denoise][perf]` line can stamp
//! `profile=<debug|release>` with `env!("PROFILE")`: a compile-time
//! constant, zero runtime cost, visible in every target (lib, tests,
//! examples) without a runtime lookup.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!(
        "cargo:rustc-env=PROFILE={}",
        std::env::var("PROFILE").unwrap_or_else(|_| "debug".to_string())
    );
}
