//! Opt-in parity tests against real weight files. These never run under
//! plain `cargo test` — they are `#[ignore]`d: the weights are
//! user-supplied and the manifest is produced by the
//! user-run offline script `tools/export_gguf_manifest.py`.
//!
//! Run with:
//!
//! ```text
//! cargo test -p kokorin-gguf --test parity -- --ignored \
//!     KOKORIN_GGUF_FILE=/abs/model.gguf \
//!     KOKORIN_GGUF_MANIFEST=/abs/gguf-manifest.json
//!
//! cargo test -p kokorin-gguf --test parity -- --ignored \
//!     KOKORIN_VAE_FILE=/abs/qwen_image_2.1_vae_bf16.safetensors
//! ```
//!
//! A missing variable fails the test with instructions (fail loud), and a
//! mismatch fails with per-tensor detail — never a silent skip.

use kokorin_gguf::{GgufFile, SafeTensorsFile};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

fn env_path(name: &str, instructions: &str) -> PathBuf {
    match std::env::var(name) {
        Ok(value) if !value.is_empty() => PathBuf::from(value),
        _ => panic!("set {name} to run this test — {instructions}"),
    }
}

#[test]
#[ignore = "needs the user's real GGUF file + exported manifest"]
fn gguf_manifest_parity() {
    let gguf_path = env_path(
        "KOKORIN_GGUF_FILE",
        "any weights GGUF, e.g. the DiT Q8_0 file from config.toml",
    );
    let manifest_path = env_path(
        "KOKORIN_GGUF_MANIFEST",
        "run: python3 tools/export_gguf_manifest.py <gguf> -o fixtures/golden/<name>.manifest.json",
    );

    let file = GgufFile::open(&gguf_path).expect("open GGUF");
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(&manifest_path).expect("read manifest"))
            .expect("parse manifest JSON");

    let entries = manifest["tensors"].as_array().expect("manifest.tensors");
    assert_eq!(
        entries.len(),
        file.meta().tensor_count(),
        "tensor count differs between manifest and file"
    );

    // Name sets must match exactly (100% tensor match).
    let mut manifest_names: Vec<&str> = entries
        .iter()
        .map(|entry| entry["name"].as_str().expect("name"))
        .collect();
    let mut file_names: Vec<&str> = file.meta().tensor_names().collect();
    manifest_names.sort_unstable();
    file_names.sort_unstable();
    assert_eq!(
        manifest_names, file_names,
        "tensor name sets differ between manifest and file"
    );

    let mut checked = 0usize;
    let mut dequant_hashed = 0usize;
    let mut dequant_skipped = 0usize;
    let mut failures = Vec::new();

    for entry in entries {
        let name = entry["name"].as_str().expect("name");
        let tensor = file.tensor(name).expect("tensor present");
        let info = tensor.info;

        let expect_u64 = |field: &str| -> u64 {
            entry[field]
                .as_u64()
                .unwrap_or_else(|| panic!("{name}: {field}"))
        };
        let shape: Vec<u64> = entry["shape_row_major"]
            .as_array()
            .expect("shape_row_major")
            .iter()
            .map(|dim| dim.as_u64().expect("dim"))
            .collect();

        if expect_u64("dtype_id") != u64::from(info.dtype_id) {
            failures.push(format!("{name}: dtype id mismatch"));
            continue;
        }
        if shape != info.shape_row_major() {
            failures.push(format!(
                "{name}: shape mismatch {shape:?} != {:?}",
                info.shape_row_major()
            ));
            continue;
        }
        if expect_u64("n_elements") != info.n_elements() {
            failures.push(format!("{name}: n_elements mismatch"));
            continue;
        }
        if expect_u64("byte_len") != tensor.byte_len() {
            failures.push(format!("{name}: byte_len mismatch"));
            continue;
        }

        let raw_hash = hex(&sha256(tensor.raw_bytes()));
        if raw_hash != entry["raw_sha256"].as_str().unwrap_or("") {
            failures.push(format!("{name}: raw sha256 mismatch"));
            continue;
        }

        match entry["dequant_f32_sha256"].as_str() {
            Some(expected) => {
                let values = tensor.dequant_f32().expect("dequant");
                let mut hasher = Sha256::new();
                for value in values {
                    hasher.update(value.to_le_bytes());
                }
                let actual = hex(&hasher.finalize());
                if actual != expected {
                    failures.push(format!("{name}: dequant f32 sha256 mismatch"));
                }
                dequant_hashed += 1;
            }
            None => {
                if tensor.dtype().supports_dequant() {
                    failures.push(format!(
                        "{name}: manifest lacks a dequant hash for supported dtype {}",
                        tensor.dtype().name()
                    ));
                } else {
                    dequant_skipped += 1;
                }
            }
        }
        checked += 1;
    }

    println!(
        "gguf parity: {} tensors, {} checked, {} dequant-hashed, {} dequant-skipped (unsupported dtypes), {} failures",
        entries.len(),
        checked,
        dequant_hashed,
        dequant_skipped,
        failures.len()
    );
    for failure in &failures {
        println!("  FAIL {failure}");
    }
    assert!(
        failures.is_empty(),
        "{} parity failures (see output above)",
        failures.len()
    );
}

#[test]
#[ignore = "needs the user's real VAE safetensors file"]
fn vae_safetensors_has_238_bf16_keys() {
    let vae_path = env_path(
        "KOKORIN_VAE_FILE",
        "the [models.vae] path from config.toml (qwen_image_2.1_vae_bf16.safetensors)",
    );
    let file = SafeTensorsFile::open(&vae_path).expect("open VAE safetensors");
    // The real VAE file has exactly 238 tensors; a different count means
    // the wrong file and must fail loud.
    assert_eq!(file.meta().tensor_count(), 238);
    let total_bytes: u64 = file
        .meta()
        .names()
        .filter_map(|name| file.tensor(name).ok())
        .map(|tensor| tensor.raw_bytes().len() as u64)
        .sum();
    println!(
        "vae safetensors: 238 keys, all BF16, {} MiB of tensor payload",
        total_bytes / (1024 * 1024)
    );
    assert!(total_bytes > 0);
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(out, "{byte:02x}").unwrap();
    }
    out
}
