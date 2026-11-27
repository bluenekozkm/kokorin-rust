//! VAE weights dtype policy: the VAE weights file is safetensors
//! **BF16 only**. The gguf reader accepts F16/F32 for LoRA files, so the
//! per-entry policy check lives in `VaeWeights` — any non-BF16 entry must
//! fail loud naming the key and dtype.

use kokorin_vae::{VaeError, VaeWeights, VAE_KEYS_238};

/// Builds an in-memory safetensors file with the given dtype for every key.
fn build_vae_file(dtype: &str, payload_for: impl Fn(usize) -> Vec<u8>) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    header.insert(
        "__metadata__".to_owned(),
        serde_json::json!({"format": "pt"}),
    );

    let mut payload = Vec::new();
    for (i, &name) in VAE_KEYS_238.iter().enumerate() {
        let start = payload.len();
        payload.extend_from_slice(&payload_for(i));
        let end = payload.len();

        header.insert(
            name.to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": [2usize],
                "data_offsets": [start, end]
            }),
        );
    }
    assert_eq!(
        payload.len(),
        VAE_KEYS_238.len() * payload_for(0).len(),
        "every key carries the same fixed-size payload"
    );

    let header_bytes = serde_json::to_string(&header)
        .expect("serialize safetensors header")
        .into_bytes();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&payload);
    out
}

#[test]
fn f32_entry_fails_loud_with_vae_bf16_policy_error() {
    let bytes = build_vae_file("F32", |_| 0.0f32.to_le_bytes().to_vec());
    let res = VaeWeights::from_bytes(&bytes);
    match res {
        Err(VaeError::UnsupportedDtype { key, found }) => {
            // serde_json's default map enumerates keys in sorted order;
            // the first VAE key is the failure.
            assert_eq!(key, VAE_KEYS_238[0]);
            assert_eq!(found, "F32");
        }
        other => panic!("expected Err(VaeError::UnsupportedDtype), got {other:?}"),
    }
}

#[test]
fn f16_entry_fails_loud_with_vae_bf16_policy_error() {
    // f16 1.0 = 0x3C00 (little-endian bytes 00 3C).
    let bytes = build_vae_file("F16", |_| 0x3C00u16.to_le_bytes().to_vec());
    let res = VaeWeights::from_bytes(&bytes);
    match res {
        Err(VaeError::UnsupportedDtype { key, found }) => {
            assert_eq!(key, VAE_KEYS_238[0]);
            assert_eq!(found, "F16");
        }
        other => panic!("expected Err(VaeError::UnsupportedDtype), got {other:?}"),
    }
}

#[test]
fn error_message_names_the_vae_bf16_policy() {
    let bytes = build_vae_file("F32", |_| 0.0f32.to_le_bytes().to_vec());
    let err = VaeWeights::from_bytes(&bytes).expect_err("F32 VAE file must fail loud");
    let msg = err.to_string();
    assert!(
        msg.contains("BF16-only"),
        "error must mention the VAE bf16 policy, got: {msg}"
    );
}

#[test]
fn bf16_only_file_still_loads() {
    let bytes = build_vae_file("BF16", |i| {
        // Two bf16 values per key: 1.0 and 2.0.
        let _ = i;
        let mut v = Vec::with_capacity(4);
        v.extend_from_slice(&0x3F80u16.to_le_bytes());
        v.extend_from_slice(&0x4000u16.to_le_bytes());
        v
    });
    let weights = VaeWeights::from_bytes(&bytes).expect("BF16-only file must load");
    assert_eq!(weights.len(), 238);
}
