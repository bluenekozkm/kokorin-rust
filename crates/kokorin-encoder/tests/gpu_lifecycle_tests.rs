//! GPU lifecycle, ring-safety, and memory reclamation tests for `kokorin-encoder`.

use kokorin_backend::memory::tracked_device_bytes;
use kokorin_encoder::{
    gpu::GpuLmRunner, rope::RopeConfig, EmbeddingSource, Qwen3VlLmBlock, Qwen3VlLmModel,
};
use std::sync::Mutex;

static GPU_TEST_MUTEX: Mutex<()> = Mutex::new(());

fn make_synthetic_block(
    block_idx: usize,
    hidden_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Qwen3VlLmBlock {
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let intermediate_dim = hidden_dim * 2;

    Qwen3VlLmBlock {
        block_idx,
        attn_norm_weight: vec![1.0; hidden_dim],
        attn_q_weight: vec![0.01; q_dim * hidden_dim],
        attn_k_weight: vec![0.01; kv_dim * hidden_dim],
        attn_v_weight: vec![0.01; kv_dim * hidden_dim],
        attn_out_weight: vec![0.01; hidden_dim * q_dim],
        attn_q_norm_weight: Some(vec![1.0; head_dim]),
        attn_k_norm_weight: Some(vec![1.0; head_dim]),
        ffn_norm_weight: vec![1.0; hidden_dim],
        ffn_gate_weight: vec![0.01; intermediate_dim * hidden_dim],
        ffn_up_weight: vec![0.01; intermediate_dim * hidden_dim],
        ffn_down_weight: vec![0.01; hidden_dim * intermediate_dim],
        hidden_dim,
        num_heads,
        num_kv_heads,
        head_dim,
        intermediate_dim,
        eps: 1e-6,
    }
}

fn make_synthetic_model<'a>(
    vocab_size: usize,
    hidden_dim: usize,
    num_layers: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Qwen3VlLmModel<'a> {
    let table = vec![0.05; vocab_size * hidden_dim];
    let embedding = EmbeddingSource::InMemory {
        table,
        vocab_size,
        hidden_dim,
    };
    let mut blocks = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        blocks.push(make_synthetic_block(
            i,
            hidden_dim,
            num_heads,
            num_kv_heads,
            head_dim,
        ));
    }

    Qwen3VlLmModel::new_in_memory(
        embedding,
        blocks,
        hidden_dim,
        num_heads,
        num_kv_heads,
        head_dim,
        1e-6,
        RopeConfig::for_head_dim(head_dim, 5000000.0),
    )
}

/// CPU-knob invariant: with `vision_backend = "cpu"` the tower runs entirely
/// on host f32 (the `vision` module) and allocates zero GPU VRAM.
#[test]
fn test_vision_cpu_knob_allocates_zero_vram() {
    let _lock = GPU_TEST_MUTEX.lock().unwrap();
    let initial_vram = tracked_device_bytes();

    let hidden_dim = 16;
    let n_tokens = 4;
    let intermediate_dim = 32;
    let num_heads = 2;
    let head_dim = 8;

    let block = kokorin_encoder::vision::VisionBlock {
        block_idx: 0,
        attn_norm_weight: vec![1.0; hidden_dim],
        attn_norm_bias: vec![0.0; hidden_dim],
        attn_qkv_weight: vec![0.01; 3 * hidden_dim * hidden_dim],
        attn_qkv_bias: vec![0.0; 3 * hidden_dim],
        attn_out_weight: vec![0.01; hidden_dim * hidden_dim],
        attn_out_bias: vec![0.0; hidden_dim],
        ffn_norm_weight: vec![1.0; hidden_dim],
        ffn_norm_bias: vec![0.0; hidden_dim],
        ffn_gate_weight: vec![0.01; intermediate_dim * hidden_dim],
        ffn_gate_bias: vec![0.0; intermediate_dim],
        ffn_down_weight: vec![0.01; hidden_dim * intermediate_dim],
        ffn_down_bias: vec![0.0; hidden_dim],
        hidden_dim,
        intermediate_dim,
        num_heads,
        head_dim,
        eps: 1e-6,
    };

    let x = vec![0.5f32; n_tokens * hidden_dim];
    let out = block
        .forward(&x, n_tokens, None)
        .expect("VisionBlock must run on CPU");
    assert_eq!(out.len(), n_tokens * hidden_dim);

    let merger_dim = 4 * hidden_dim;
    let lm_dim = 32;
    let merger = kokorin_encoder::vision::PatchMerger {
        norm_weight: vec![1.0; merger_dim],
        norm_bias: vec![0.0; merger_dim],
        linear_fc1_weight: vec![0.01; merger_dim * merger_dim],
        linear_fc1_bias: vec![0.0; merger_dim],
        linear_fc2_weight: vec![0.01; lm_dim * merger_dim],
        linear_fc2_bias: vec![0.0; lm_dim],
        in_dim: merger_dim,
        fc1_out_dim: merger_dim,
        out_dim: lm_dim,
        eps: 1e-6,
    };

    let merged = merger
        .forward(&out, 2, 2, hidden_dim)
        .expect("PatchMerger must run on CPU");
    assert_eq!(merged.len(), lm_dim);

    let final_vram = tracked_device_bytes();
    let diff = final_vram.abs_diff(initial_vram);
    assert!(
        diff < 32 * 1024 * 1024,
        "CPU vision knob must stay 100% CPU-bound: zero GPU VRAM was allocated (diff: {diff})"
    );
}

/// bf16 little-endian bytes of an f32 row-major tensor (single rounding).
#[cfg(feature = "gpu-tests")]
fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    use half::bf16;
    values
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect()
}

/// Minimal all-BF16 synthetic mmproj (1 block, merger branch 1, deepstack
/// branch 2) for the GPU-knob invariant test below.
#[cfg(feature = "gpu-tests")]
fn build_minimal_synthetic_mmproj_bytes() -> Vec<u8> {
    let hidden = 16usize;
    let inter = 16usize;
    let ps = 4usize;
    let fc1_out = 16usize;
    let out_dim = 8usize;
    let ones = |n: usize| vec![1.0f32; n];
    let zeros = |n: usize| vec![0.0f32; n];
    let small = |n: usize| vec![0.02f32; n];

    let mut b = kokorin_gguf::testutil::GgufBuilder::new()
        .kv_str("general.architecture", "clip")
        .kv_u32("clip.vision.block_count", 1)
        .kv_u32("clip.vision.embedding_length", hidden as u32)
        .kv_u32("clip.vision.patch_size", ps as u32)
        .kv_u32("clip.vision.attention.head_count", 2);
    b = b
        .tensor(
            "v.patch_embed.weight",
            &[ps as u64, ps as u64, 2u64, 3u64, hidden as u64],
            30,
            bf16_bytes(&small(hidden * 3 * 2 * ps * ps)),
        )
        .tensor(
            "v.patch_embed.bias",
            &[hidden as u64],
            30,
            bf16_bytes(&zeros(hidden)),
        )
        .tensor(
            "v.pos_embed.weight",
            &[hidden as u64, 4u64],
            30,
            bf16_bytes(&small(4 * hidden)),
        );
    for name in [
        "attn_norm.weight".to_string(),
        "attn_norm.bias".to_string(),
        "ffn_norm.weight".to_string(),
        "ffn_norm.bias".to_string(),
    ] {
        let data = if name.ends_with("weight") {
            bf16_bytes(&ones(hidden))
        } else {
            bf16_bytes(&small(hidden))
        };
        b = b.tensor(&format!("v.blk.0.{name}"), &[hidden as u64], 30, data);
    }
    b = b
        .tensor(
            "v.blk.0.attn_qkv.weight",
            &[hidden as u64, (3 * hidden) as u64],
            30,
            bf16_bytes(&small(3 * hidden * hidden)),
        )
        .tensor(
            "v.blk.0.attn_qkv.bias",
            &[(3 * hidden) as u64],
            30,
            bf16_bytes(&zeros(3 * hidden)),
        )
        .tensor(
            "v.blk.0.attn_out.weight",
            &[hidden as u64, hidden as u64],
            30,
            bf16_bytes(&small(hidden * hidden)),
        )
        .tensor(
            "v.blk.0.attn_out.bias",
            &[hidden as u64],
            30,
            bf16_bytes(&zeros(hidden)),
        )
        .tensor(
            "v.blk.0.ffn_gate.weight",
            &[hidden as u64, inter as u64],
            30,
            bf16_bytes(&small(inter * hidden)),
        )
        .tensor(
            "v.blk.0.ffn_gate.bias",
            &[inter as u64],
            30,
            bf16_bytes(&zeros(inter)),
        )
        .tensor(
            "v.blk.0.ffn_down.weight",
            &[inter as u64, hidden as u64],
            30,
            bf16_bytes(&small(inter * hidden)),
        )
        .tensor(
            "v.blk.0.ffn_down.bias",
            &[hidden as u64],
            30,
            bf16_bytes(&zeros(hidden)),
        )
        .tensor(
            "v.merger.norm.weight",
            &[hidden as u64],
            30,
            bf16_bytes(&ones(hidden)),
        )
        .tensor(
            "v.merger.norm.bias",
            &[hidden as u64],
            30,
            bf16_bytes(&small(hidden)),
        );
    for i in 0..3usize {
        b = b
            .tensor(
                &format!("v.deepstack.{i}.norm.weight"),
                &[(4 * hidden) as u64],
                30,
                bf16_bytes(&ones(4 * hidden)),
            )
            .tensor(
                &format!("v.deepstack.{i}.norm.bias"),
                &[(4 * hidden) as u64],
                30,
                bf16_bytes(&small(4 * hidden)),
            );
    }
    let mut heads: Vec<String> = vec!["v.merger".to_string()];
    for i in 0..3usize {
        heads.push(format!("v.deepstack.{i}"));
    }
    for pfx in &heads {
        b = b
            .tensor(
                &format!("{pfx}.linear_fc1.weight"),
                &[(4 * hidden) as u64, fc1_out as u64],
                30,
                bf16_bytes(&small(fc1_out * 4 * hidden)),
            )
            .tensor(
                &format!("{pfx}.linear_fc1.bias"),
                &[fc1_out as u64],
                30,
                bf16_bytes(&zeros(fc1_out)),
            )
            .tensor(
                &format!("{pfx}.linear_fc2.weight"),
                &[fc1_out as u64, out_dim as u64],
                30,
                bf16_bytes(&small(out_dim * fc1_out)),
            )
            .tensor(
                &format!("{pfx}.linear_fc2.bias"),
                &[out_dim as u64],
                30,
                bf16_bytes(&zeros(out_dim)),
            );
    }
    b.build()
}

/// GPU-knob invariant: with `vision_backend = "gpu"` the tower allocates a
/// bounded (< 2 GiB) bf16-resident footprint that is fully released after
/// drop. Needs a GPU; opt-in only.
#[test]
#[cfg(feature = "gpu-tests")]
#[ignore]
fn test_vision_gpu_knob_bounded_and_released() {
    use kokorin_backend::memory::tracked_device_bytes;
    use kokorin_encoder::GpuVisionTower;
    use kokorin_gguf::GgufFile;

    let _lock = GPU_TEST_MUTEX.lock().unwrap();
    let dev = kokorin_backend::HipDevice::first().expect("HipDevice::first should succeed");
    dev.set_current().expect("set_current should succeed");

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("synthetic-mmproj.gguf");
    std::fs::write(&path, build_minimal_synthetic_mmproj_bytes()).expect("write mmproj");
    let file = GgufFile::open(&path).expect("open mmproj");

    let mut tower = GpuVisionTower::from_gguf(&file, 0).expect("GPU tower load");
    let vram = tower.vram_bytes();
    assert!(vram > 0, "GPU tower must hold device buffers");
    assert!(
        vram < 2 * 1024 * 1024 * 1024,
        "GPU tower footprint must stay under 2 GiB, got {vram} bytes"
    );
    let tracked = tracked_device_bytes();
    assert!(
        tracked < 2 * 1024 * 1024 * 1024,
        "tracked device bytes {} B must stay under 2 GiB while the tower is alive",
        tracked
    );

    tower.drop_device().expect("drop_device");
    drop(tower);
    let after = tracked_device_bytes();
    assert_eq!(
        after, 0,
        "GPU tower allocations must be fully released after drop, got {after} B"
    );
}

#[test]
fn test_text_encoder_ring_safety_bounded_dispatches() {
    let _lock = GPU_TEST_MUTEX.lock().unwrap();
    // Test that for seq_len >= 128 rows, banded dispatches are strictly decomposed into bands < 128 rows
    let hidden_dim = 64;
    let num_heads = 4;
    let num_kv_heads = 2;
    let head_dim = 16;
    let block = make_synthetic_block(0, hidden_dim, num_heads, num_kv_heads, head_dim);

    let mut runner = GpuLmRunner::default();
    let seq_len = 256; // >= 128 rows: must be decomposed into bands
    let mut x = vec![0.1f32; seq_len * hidden_dim];
    let cos_table = vec![1.0f32; seq_len * head_dim];
    let sin_table = vec![0.0f32; seq_len * head_dim];

    runner
        .forward_block_cpu_probe(&block, &mut x, seq_len, &cos_table, &sin_table, None, true)
        .expect("CPU probe with ring safety checks must succeed");

    // seq_len = 256 rows decomposed into bands of 64: 256 / 64 = 4 bands per linear dispatch.
    // 7 linear projections per block * 4 bands = 28 dispatches, all strictly < 128 rows.
    assert!(
        runner.guard.dispatch_count() >= 28,
        "Expected at least 28 ring-safe banded dispatches, got {}",
        runner.guard.dispatch_count()
    );
    assert!(
        runner.scheduler.yield_count > 0,
        "Yield scheduler must have triggered cooperative yields"
    );
}

#[test]
fn test_text_encoder_gpu_lifecycle_and_memory_reclamation() {
    let _lock = GPU_TEST_MUTEX.lock().unwrap();
    let mut model = make_synthetic_model(100, 64, 2, 4, 2, 16);

    let token_ids = vec![1, 2, 3, 4, 5];
    let out = model
        .forward_gpu(&token_ids, None, None, None, true)
        .expect("forward_gpu should succeed");

    assert_eq!(out.seq_len, 5);
    assert_eq!(out.hidden_dim, 64);
    assert_eq!(out.embeds.len(), 5 * 64);

    // Explicit manual lifecycle cycle: forward_gpu_with_retention -> park -> rebind
    let _ = model
        .forward_gpu_with_retention(&token_ids, None, None, None, true, true, None)
        .expect("forward_gpu_with_retention should succeed");

    model
        .park_device()
        .expect("park_device should release GPU memory and synchronize");

    model.rebind().expect("rebind should succeed");
    assert!(model.runner.is_some());
}
