#![cfg(feature = "gpu-tests")]

//! Real-weights smoke for the boundary LoRA bake: the streamed Q8 load job's
//! exact sequence (model build → adapter attach → streamed block upload +
//! bake) against the `config.toml` DiT GGUF and adapter, reporting the same
//! numbers the job layer's `[Handoff]` line carries.
//!
//! The bake runs entirely on the card, so `bake_ms` is the load's GPU-side
//! cost. The assertion is the regression guard: a host round trip reintroduced
//! into the bake puts this back in the tens of seconds.

use kokorin_backend::{
    DispatchGuard, GpuBuffer, HipDevice, HipStream, YieldScheduler, Q8_0_BLOCK_BYTES,
    Q8_0_BLOCK_ELEMS,
};
use kokorin_config::{Config, DitWeightResidency};
use kokorin_dit::gpu::{bake_workspace_elems, cast_slice_bf16, GpuBlockTensorsQ8, Q8Weight};
use kokorin_dit::{
    bake_lora_into_gpu_blocks, BlockStreamer, DitConfig, DitLoraModel, DitModel, GpuBlockLoadStats,
    GpuBlockWeights, LoraTarget,
};
use kokorin_gguf::GgufFile;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

fn mem_available_kib() -> u64 {
    let meminfo = std::fs::read_to_string("/proc/meminfo").expect("read /proc/meminfo");
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            return rest
                .split_whitespace()
                .next()
                .expect("MemAvailable carries a kB value")
                .parse()
                .expect("MemAvailable is a kB integer");
        }
    }
    panic!("MemAvailable not found in /proc/meminfo");
}

fn repo_root() -> PathBuf {
    // Crate dir (crates/<crate>) up two, plus the CWD variants a worktree run
    // can land on.
    let from_manifest = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    for candidate in [
        PathBuf::from("."),
        PathBuf::from(".."),
        PathBuf::from("../.."),
        from_manifest.to_path_buf(),
    ] {
        if candidate.join("config.toml").exists() {
            return candidate;
        }
    }
    panic!("config.toml not found from the crate dir or the CWD — run this test in the repo");
}

/// Packed Q8_0 superblock bytes for `elements` values: 34 bytes per 32-element
/// block.
fn q8_bytes(elements: usize) -> usize {
    elements / Q8_0_BLOCK_ELEMS * Q8_0_BLOCK_BYTES
}

/// The block geometry as the adapter records it: `attn_q`'s `in_features` is
/// the hidden dim and `mlp_gate`'s `out_features` the intermediate dim.
fn adapter_dims(lora: &DitLoraModel) -> (usize, usize) {
    let block0 = lora.block(0).expect("adapter covers block 0");
    let hidden = block0
        .get_target(LoraTarget::AttnQ)
        .first()
        .expect("attn_q adapter layer")
        .in_features;
    let intermediate = block0
        .get_target(LoraTarget::MlpGate)
        .first()
        .expect("mlp_gate adapter layer")
        .out_features;
    (hidden, intermediate)
}

/// Resident Q8 payload bytes of one DiT block: four `[hidden, hidden]` attn
/// weights plus the three MLP weights spanning hidden ↔ intermediate.
fn q8_block_payload_bytes(hidden: usize, intermediate: usize) -> usize {
    4 * q8_bytes(hidden * hidden) + 3 * q8_bytes(hidden * intermediate)
}

#[test]
#[ignore = "requires physical AMD GPU + the config.toml LoRA adapter"]
fn q8_lora_bake_per_block_at_reference_dims() {
    // The boundary load's cost driver, measured at the reference geometry
    // without loading the whole model: two resident Q8 blocks (232 MB of
    // payload each) plus the bake workspace, so it runs while the card is
    // shared with the desktop.
    let root = repo_root();
    let config = Config::load(&root.join("config.toml")).expect("config.toml parses");
    assert!(
        !config.lora.is_empty(),
        "config.toml carries no [[lora]] entry"
    );

    HipDevice::first()
        .expect("HipDevice::first")
        .set_current()
        .expect("set_current");

    let mut combined: Option<DitLoraModel> = None;
    for lora in &config.lora {
        let adapter = DitLoraModel::from_safetensors(
            Path::new(&lora.path),
            lora.strength,
            lora.targets.patterns(),
        )
        .expect("adapter load");
        match combined.as_mut() {
            Some(combiner) => combiner.merge(adapter),
            None => combined = Some(adapter),
        }
    }
    let lora = combined.expect("at least one adapter");
    let (hidden, inter) = adapter_dims(&lora);

    const BENCH_BLOCKS: usize = 2;
    let workspace_bytes = bake_workspace_elems(hidden, inter) * std::mem::size_of::<f32>();
    let payload_bytes = BENCH_BLOCKS * q8_block_payload_bytes(hidden, inter);
    let (free, total) = kokorin_backend::get_device_memory().expect("get_device_memory");
    let need = payload_bytes + workspace_bytes + 96 * 1024 * 1024;
    assert!(
        free >= need,
        "free VRAM {free} B < {:.1} MiB needed for this bench (total {total} B) — free the card \
         and retry",
        need as f64 / (1024.0 * 1024.0)
    );

    // A valid all-codes-64 Q8_0 payload: scale 1.0 (f16 0x3C00, little-endian)
    // followed by 32 × 0x40 codes per block.
    fn packed_q8(elements: usize) -> Vec<u8> {
        let mut raw = Vec::with_capacity(q8_bytes(elements));
        for _ in 0..elements / 32 {
            raw.extend_from_slice(&[0x00, 0x3c]);
            raw.resize(raw.len() + 32, 0x40);
        }
        raw
    }
    fn weight(in_features: usize, out_features: usize) -> Q8Weight {
        Q8Weight {
            raw: GpuBuffer::from_host_slice(&packed_q8(in_features * out_features))
                .expect("q8 payload"),
            in_features,
            out_features,
        }
    }
    // The bake never touches the norm vectors; a zero-filled bf16 buffer of
    // any length satisfies the struct (`cast_slice_bf16` supplies the element
    // type so this crate needs no `half` dependency).
    let norm = || GpuBuffer::from_host_slice(&cast_slice_bf16(&vec![0.0f32; 128])).expect("norm");

    let mut blocks = Vec::new();
    for i in 0..BENCH_BLOCKS {
        blocks.push(GpuBlockWeights::Q8(GpuBlockTensorsQ8 {
            block_idx: i,
            attn_q: weight(hidden, hidden),
            attn_k: weight(hidden, hidden),
            attn_v: weight(hidden, hidden),
            attn_out: weight(hidden, hidden),
            q_norm: norm(),
            k_norm: norm(),
            mlp_gate: weight(hidden, inter),
            mlp_proj: weight(hidden, inter),
            mlp_down: weight(inter, hidden),
            vram_bytes: 0,
        }));
    }

    let stream = HipStream::create_non_blocking().expect("stream");
    let mut guard = DispatchGuard::new();
    let mut scheduler = YieldScheduler::new(4);
    let mut stats = GpuBlockLoadStats::default();

    let t = Instant::now();
    bake_lora_into_gpu_blocks(
        &mut guard,
        &mut scheduler,
        &mut blocks,
        &lora,
        hidden,
        Some(&stream),
        Some(&mut stats),
    )
    .expect("device bake");
    stream.synchronize().expect("stream sync");
    let wall_ms = t.elapsed().as_secs_f64() * 1000.0;

    let per_block_ms = stats.bake_ms / BENCH_BLOCKS as f64;
    println!(
        "[MEASURE] bake blocks={BENCH_BLOCKS} bake_ms={:.1} per_block_ms={:.1} bake_syncs={} \
         wall_ms={:.1} dispatches={} → projected 32-block bake_ms={:.1}",
        stats.bake_ms,
        per_block_ms,
        stats.bake_syncs,
        wall_ms,
        guard.dispatch_count(),
        per_block_ms * 32.0
    );

    assert!(
        stats.bake_ms > 0.0,
        "the bake must report its own wall time"
    );
    assert!(
        per_block_ms <= 120.0,
        "device bake costs {:.1} ms per block; it measured 44.4 ms on this card and the host \
         readback/requant round trip it replaces cost 1316 ms per block (42117 ms over 32 \
         blocks)",
        per_block_ms
    );
}

#[test]
#[ignore = "requires physical AMD GPU + the config.toml DiT GGUF and LoRA adapter"]
fn streamed_load_bakes_the_config_lora_on_device() {
    // Same host-RAM floor as the other real-weights tests: the streaming build
    // peaks around 2 GiB plus the adapter's host tensors.
    const MIN_AVAILABLE_KIB: u64 = 6 * 1024 * 1024;
    let available_kib = mem_available_kib();
    assert!(
        available_kib >= MIN_AVAILABLE_KIB,
        "MemAvailable {available_kib} KiB < 6 GiB floor: this test would OOM — free RAM and retry"
    );

    let root = repo_root();
    let config = Config::load(&root.join("config.toml")).expect("config.toml parses");
    let dit_path = PathBuf::from(&config.models.dit.path);
    assert!(
        dit_path.exists(),
        "DiT GGUF {} from config.toml is not on this machine",
        dit_path.display()
    );
    assert!(
        !config.lora.is_empty(),
        "config.toml carries no [[lora]] entry"
    );
    for lora in &config.lora {
        assert!(
            Path::new(&lora.path).exists(),
            "LoRA adapter {} from config.toml is not on this machine",
            lora.path
        );
    }

    let file = GgufFile::open(&dit_path).expect("open DiT GGUF");
    let streamer = BlockStreamer::new(&file).expect("block streamer");
    let weights = streamer.load_weights().expect("diT weights");
    let mut dit_config = DitConfig::qwen21_image();
    dit_config.num_blocks = streamer.block_count();

    let mut model =
        DitModel::from_weights(weights, Vec::new(), dit_config.clone()).expect("model build");
    model.set_yield_every(4);

    let t_attach = Instant::now();
    let mut combined: Option<DitLoraModel> = None;
    for lora in &config.lora {
        let adapter = DitLoraModel::from_safetensors(
            Path::new(&lora.path),
            lora.strength,
            lora.targets.patterns(),
        )
        .expect("adapter load");
        match combined.as_mut() {
            Some(combiner) => combiner.merge(adapter),
            None => combined = Some(adapter),
        }
    }
    let combined = combined.expect("at least one adapter");
    let (hidden, inter) = adapter_dims(&combined);
    let blocks_with_lora = (0..dit_config.num_blocks)
        .filter(|i| combined.block(*i).is_some_and(|b| !b.is_empty()))
        .count();
    model.set_lora(combined).expect("adapter attach");
    let attach_ms = t_attach.elapsed().as_secs_f64() * 1000.0;

    HipDevice::first()
        .expect("HipDevice::first")
        .set_current()
        .expect("set_current");
    // VRAM floor: the streamed load keeps every block resident, so a card
    // shared with the desktop fails here with a named message instead of a
    // bare hipMalloc error part-way through the upload.
    let (free, total) = kokorin_backend::get_device_memory().expect("get_device_memory");
    let need = dit_config.num_blocks * q8_block_payload_bytes(hidden, inter)
        + bake_workspace_elems(hidden, inter) * std::mem::size_of::<f32>()
        + 512 * 1024 * 1024;
    assert!(
        free >= need,
        "free VRAM {free} B < {:.1} MiB for {n} resident Q8 blocks plus the bake workspace \
         (total {total} B) — free the card and retry",
        need as f64 / (1024.0 * 1024.0),
        n = dit_config.num_blocks
    );
    let stream = HipStream::create_non_blocking().expect("stream");
    let mut scheduler = YieldScheduler::new(4);
    let cancel = AtomicBool::new(false);

    let t_load = Instant::now();
    model
        .load_blocks_gpu_streamed(
            &streamer,
            DitWeightResidency::Q8,
            &mut scheduler,
            &cancel,
            Some(&stream),
        )
        .expect("streamed Q8 load with bake");
    stream.synchronize().expect("stream sync");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let stats = model.gpu_block_load_stats().expect("load stats");
    println!(
        "[MEASURE] gpu_blocks={} upload_ms={:.1} bake_ms={:.1} bake_syncs={} bake_sleep_ms={:.1} attach_ms={:.1} load_ms={:.1}",
        stats.blocks,
        stats.upload_ms,
        stats.bake_ms,
        stats.bake_syncs,
        stats.bake_sleep_ms,
        attach_ms,
        load_ms
    );

    assert_eq!(stats.blocks, dit_config.num_blocks);
    assert_eq!(
        blocks_with_lora, stats.blocks,
        "every block of this adapter should have been baked"
    );
    assert!(stats.bake_ms > 0.0, "the adapter's bake must be timed");
    assert!(
        stats.bake_ms <= 3_000.0,
        "the device bake took {:.1} ms over {} blocks; it measured 44.4 ms per block on this \
         card, and a host readback/requant round trip is back if this approaches the 42117 ms \
         it measured that way",
        stats.bake_ms,
        stats.blocks
    );
}
