//! Forwards Cargo's build-script-only `PROFILE` into the crate's compile-time
//! environment so the CLI startup warning can test `env!("PROFILE")`
//! and warn once on debug builds: a compile-time constant, zero
//! runtime cost, same mechanism the `kokorin-jobs` `[Denoise][perf]`
//! `profile=` stamp uses.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!(
        "cargo:rustc-env=PROFILE={}",
        std::env::var("PROFILE").unwrap_or_else(|_| "debug".to_string())
    );
}
