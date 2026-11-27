//! DEFINITIVE remap audit: load the upstream Wan-style VAE via the Rust remap
//! loader and compare EVERY canonical tensor against the diffusers-format
//! safetensors reference file.
//!
//! Usage: cargo run --release -p kokorin-jobs --example vae_weight_audit

use kokorin_vae::weights::VaeWeights;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;

/// Minimal fp32 safetensors reader (header JSON + raw little-endian floats).
struct SimpleDf {
    map: HashMap<String, (Vec<usize>, u64, u64)>,
    data: Vec<u8>,
}

impl SimpleDf {
    fn open(path: &str) -> Self {
        let mut f = File::open(path).expect("open diffusers file");
        let mut len8 = [0u8; 8];
        f.read_exact(&mut len8).unwrap();
        let hlen = u64::from_le_bytes(len8) as usize;
        let mut header = vec![0u8; hlen];
        f.read_exact(&mut header).unwrap();
        let text = String::from_utf8(header).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        let mut map = HashMap::new();
        let mut data_start = 8 + hlen;
        if let Some(obj) = value.as_object() {
            for (k, v) in obj {
                if k == "__metadata__" {
                    continue;
                }
                let dtype = v["dtype"].as_str().unwrap().to_string();
                assert_eq!(dtype, "F32", "unexpected dtype {dtype} for {k}");
                let shape: Vec<usize> = v["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as usize)
                    .collect();
                let off = v["data_offsets"].as_array().unwrap();
                let begin = off[0].as_u64().unwrap();
                let end = off[1].as_u64().unwrap();
                map.insert(k.clone(), (shape, begin, end));
                data_start = 8 + hlen; // absolute offsets already include header
            }
        }
        let mut data = Vec::new();
        f.read_to_end(&mut data).unwrap();
        let _ = data_start;
        Self { map, data }
    }

    fn tensor(&self, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
        self.map.get(name).map(|(shape, begin, end)| {
            // this file stores data_offsets relative to the FILE START
            let s = *begin as usize;
            let e = *end as usize;
            let v: Vec<f32> = self.data[s..e]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            (shape.clone(), v)
        })
    }

    fn names(&self) -> Vec<String> {
        self.map.keys().cloned().collect()
    }
}

fn main() {
    let upstream = std::env::var("KOKORIN_VAE")
        .unwrap_or_else(|_| "data/models/qwen_image_2.1_vae_bf16.safetensors".into());
    let diffusers = std::env::var("KOKORIN_DIFFUSERS_VAE")
        .unwrap_or_else(|_| "data/models/diffusion_pytorch_model.safetensors".into());

    let dfx = SimpleDf::open(&diffusers);
    println!("diffusers file: {} tensors", dfx.map.len());

    let weights = VaeWeights::from_file(&upstream).expect("load upstream via remap");
    println!("upstream file (remapped): {} tensors", weights.len());

    let mut checked = 0usize;
    let mut mismatches = 0usize;
    let mut missing_in_up = 0usize;
    let mut only_in_up = 0usize;
    let mut worst: Vec<(String, f32, f32)> = Vec::new();
    for name in dfx.names() {
        let (dshape, dvec) = dfx.tensor(&name).unwrap();
        match weights.get(&name) {
            Ok(ut) => {
                if ut.shape() != dshape.as_slice() {
                    println!(
                        "SHAPE MISMATCH {name}: upstream {:?} vs diffusers {:?}",
                        ut.shape(),
                        dshape
                    );
                    mismatches += 1;
                    continue;
                }
                let mut maxd = 0.0f32;
                for (a, b) in ut.data().iter().zip(dvec.iter()) {
                    let d = (a - b).abs();
                    if d > maxd {
                        maxd = d;
                    }
                }
                checked += 1;
                if maxd > 0.05 {
                    mismatches += 1;
                    let scale = dvec.iter().fold(0.0f32, |a, &b| a.max(b.abs())).max(1e-6);
                    worst.push((name.clone(), maxd, maxd / scale));
                }
            }
            Err(_) => {
                missing_in_up += 1;
                if missing_in_up < 40 {
                    println!("MISSING in upstream/remap: {name} shape={dshape:?}");
                }
            }
        }
    }
    for (k, _v) in weights.iter() {
        if !dfx.map.contains_key(k) {
            only_in_up += 1;
            if only_in_up < 40 {
                println!("ONLY in upstream/remap (no diffusers counterpart): {k}");
            }
        }
    }
    println!(
        "checked={checked} mismatches={mismatches} missing_in_upstream={missing_in_up} only_in_upstream={only_in_up}"
    );
    worst.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (k, d, r) in worst.iter().take(40) {
        println!("MISMATCH {k}: max|diff|={d:.5} rel={r:.4}");
    }
}
