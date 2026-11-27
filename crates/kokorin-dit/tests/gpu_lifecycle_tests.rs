//! GPU residency, lifecycle, and memory reclamation tests for `kokorin-dit`.

use kokorin_dit::{
    gpu::GpuDiTRunner,
    model::{DitConfig, DitModel},
    modulation::ModulationParams,
    rope::build_rope_tables,
    streaming::DitBlockTensors,
    weights::DitWeights,
    JointLayout, TIME_EMBED_DIM, TIME_FACTOR, TIME_MAX_PERIOD,
};

fn make_synthetic_block(block_idx: usize, hidden_dim: usize) -> DitBlockTensors {
    let intermediate_dim = hidden_dim * 2;
    let head_dim = hidden_dim / 4;
    DitBlockTensors {
        block_idx,
        attn_q: vec![0.01; hidden_dim * hidden_dim],
        attn_k: vec![0.01; hidden_dim * hidden_dim],
        attn_v: vec![0.01; hidden_dim * hidden_dim],
        attn_out: vec![0.01; hidden_dim * hidden_dim],
        q_norm: vec![1.0; head_dim],
        k_norm: vec![1.0; head_dim],
        mlp_gate: vec![0.01; intermediate_dim * hidden_dim],
        mlp_proj: vec![0.01; intermediate_dim * hidden_dim],
        mlp_out: vec![0.01; hidden_dim * intermediate_dim],
    }
}

fn make_synthetic_weights(hidden_dim: usize, channels: usize) -> DitWeights {
    DitWeights {
        img_in: vec![0.01; hidden_dim * channels],
        txt_norm: vec![0.0; hidden_dim],
        txt_in_in: vec![0.01; hidden_dim * hidden_dim],
        txt_in_out: vec![0.01; hidden_dim * hidden_dim],
        time_linear_1: vec![0.01; hidden_dim * TIME_EMBED_DIM],
        time_linear_2: vec![0.01; hidden_dim * hidden_dim],
        modulation: vec![0.01; 4 * hidden_dim * hidden_dim],
        norm_out_linear: vec![0.01; hidden_dim * hidden_dim],
        proj_out: vec![0.01; channels * hidden_dim],
    }
}

fn make_synthetic_model(hidden_dim: usize, num_blocks: usize) -> DitModel {
    let config = DitConfig {
        hidden_dim,
        num_blocks,
        num_heads: 4,
        head_dim: hidden_dim / 4,
        in_channels: 16,
        out_channels: 16,
        context_dim: hidden_dim,
        axes_dims: [4, 6, 6],
        theta: 10000.0,
        time_embed_dim: TIME_EMBED_DIM,
        time_max_period: TIME_MAX_PERIOD,
        time_factor: TIME_FACTOR,
    };
    let mut model =
        DitModel::from_weights(make_synthetic_weights(hidden_dim, 16), Vec::new(), config)
            .expect("synthetic model weights must validate");
    for i in 0..num_blocks {
        model.blocks.push(make_synthetic_block(i, hidden_dim));
    }
    model
}

#[test]
fn test_dit_lifecycle_drop_park_rebind() {
    let mut model = make_synthetic_model(64, 2);

    // Initialize runner / rebind
    model.rebind().expect("rebind should initialize runner");
    assert!(model.runner.is_some());

    // Park model: drops all device buffers and synchronizes
    model
        .park()
        .expect("park should succeed and release GPU memory");
    assert!(model.runner.is_none());
}

#[test]
fn test_dit_ring_safety_cpu_probe() {
    let hidden_dim = 64;
    let num_heads = 4;
    let block = make_synthetic_block(0, hidden_dim);
    let mut runner = GpuDiTRunner::default();

    // 256 joint tokens (>= 128 rows: ring-safety decomposes into bands < 128).
    let seq_len = 256usize;
    let prefix_len = 128usize;
    let mut image_pad_mask = vec![false; prefix_len];
    image_pad_mask.extend(std::iter::repeat_n(true, seq_len - prefix_len));
    let mut image_ids = vec![-1i32; prefix_len];
    image_ids.extend(std::iter::repeat_n(0i32, seq_len - prefix_len));
    let mut target_token_mask = vec![false; prefix_len];
    target_token_mask.extend(std::iter::repeat_n(true, seq_len - prefix_len));
    let layout = JointLayout {
        vlm_len: prefix_len,
        target_tokens: seq_len - prefix_len,
        seq_len,
        prefix_len,
        image_pad_mask: image_pad_mask.clone(),
        image_ids,
        target_token_mask,
        repeats: vec![1; seq_len],
        key_valid: None,
    };
    let rope =
        build_rope_tables(&[(1, 16, 8)], &image_pad_mask, [4, 6, 6], 10000.0).expect("rope tables");

    let mut x = vec![0.1f32; seq_len * hidden_dim];
    let mod_params = ModulationParams::identity(hidden_dim);

    runner
        .forward_block_cpu_probe(
            &block,
            &mut x,
            &mod_params,
            &rope,
            &layout,
            hidden_dim,
            num_heads,
        )
        .expect("CPU probe must validate banded dispatches and ring safety");

    assert!(
        runner.guard.dispatch_count() > 0,
        "Dispatch guard must have recorded launches"
    );
    assert!(
        runner.scheduler.yield_count > 0,
        "Cooperative yields must have been triggered"
    );
    assert!(x.iter().all(|&v| v.is_finite()));
}
