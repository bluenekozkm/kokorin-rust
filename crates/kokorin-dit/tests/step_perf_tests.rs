//! Sync-free per-step timing instrumentation:
//! [`StepPerf`] on `GpuDiTRunner`, the yield split helper, the block-load
//! stats struct, and the `DitModel::last_step_perf` accessor. CPU-only — no
//! device, no dispatches; the GPU step itself only resets the accumulator,
//! which is exactly what these tests pin down.

use kokorin_dit::{BlockStreamer, DitConfig, DitModel, GpuDiTRunner, StepPerf};
use kokorin_gguf::testutil::create_dummy_dit_gguf;
use std::io::Write;
use std::time::Duration;

fn tiny_config() -> DitConfig {
    DitConfig {
        hidden_dim: 64,
        num_blocks: 2,
        num_heads: 2,
        head_dim: 32,
        in_channels: 64,
        out_channels: 64,
        context_dim: 64,
        axes_dims: [4, 14, 14],
        theta: 10000.0,
        time_embed_dim: kokorin_dit::TIME_EMBED_DIM,
        time_max_period: kokorin_dit::TIME_MAX_PERIOD,
        time_factor: kokorin_dit::TIME_FACTOR,
    }
}

fn open_dummy_dit() -> tempfile::NamedTempFile {
    let mut tmp = tempfile::NamedTempFile::new().expect("tempfile");
    tmp.write_all(&create_dummy_dit_gguf(2, 64, 2, 128, 64))
        .expect("write dummy gguf");
    tmp
}

#[test]
fn step_perf_defaults_to_zero_and_reset_zeroes() {
    let mut perf = StepPerf {
        entry_from: None,
        done_at: None,
        head_ms: 0.5,
        head_lay_ms: 0.01,
        head_emb_ms: 0.02,
        head_mod_ms: 0.03,
        head_fp_ms: 0.04,
        head_glue_ms: 0.05,
        img_in_ms: 0.75,
        materialize_ms: 1.25,
        dq_mat_calls: 1,
        dq_mat_mib: 2.5,
        dq_dequant_ms: 0.1,
        dq_transpose_ms: 0.2,
        gemm_ms: 1.5,
        block_other_ms: 1.75,
        proj_ms: 2.25,
        readback_ms: 2.5,
        prelude_upload_ms: 1.0,
        assemble_ms: 2.0,
        rope_ms: 3.0,
        scratch_ms: 4.0,
        txt_ms: 5.0,
        blocks_ms: 6.0,
        blocks: 7,
        attn_ms: 8.0,
        final_stage_ms: 9.0,
        yield_sync_ms: 10.0,
        yield_sleep_ms: 11.0,
        yields: 12,
        gemm_fallback_bands: 13,
        flash_fallback_bands: 14,
        kv_copies: 15,
        kv_ms: 0.25,
        kv_decode_step: true,
    };
    assert!(perf.blocks_ms > 0.0, "sanity: buckets hold values");
    perf.reset();
    assert_eq!(perf, StepPerf::default());
    assert_eq!(perf.blocks, 0);
    assert_eq!(perf.yields, 0);
    assert_eq!(perf.gemm_fallback_bands, 0);
    assert_eq!(perf.flash_fallback_bands, 0);
    assert_eq!(perf.kv_copies, 0);
    assert_eq!(perf.kv_ms, 0.0);
    assert!(!perf.kv_decode_step);
}

/// The checkpoint-timeline fields exist as plain data and default
/// to uncovered (no instants, zero buckets). `reset()` — the first thing
/// every GPU step does — must clear them along with the other step buckets.
#[test]
fn step_perf_timeline_fields_default_uncovered_and_reset() {
    let mut perf = StepPerf::default();
    assert!(perf.entry_from.is_none(), "entry checkpoint unset");
    assert!(perf.done_at.is_none(), "tail checkpoint unset");
    assert_eq!(perf.head_ms, 0.0);
    assert_eq!(perf.img_in_ms, 0.0);
    assert_eq!(perf.materialize_ms, 0.0);
    assert_eq!(perf.gemm_ms, 0.0);
    assert_eq!(perf.block_other_ms, 0.0);
    assert_eq!(perf.proj_ms, 0.0);
    assert_eq!(perf.readback_ms, 0.0);

    let t = std::time::Instant::now();
    perf.entry_from = Some(t);
    perf.done_at = Some(t);
    perf.head_ms = 1.0;
    perf.materialize_ms = 2.0;
    perf.reset();
    assert_eq!(perf, StepPerf::default());
}

/// The head sub-buckets and the Q8 dequant counters exist as plain
/// data, default to zero, and are cleared by `reset()` along with the other
/// step buckets. The five head sub-buckets are disjoint and sum to `head_ms` by
/// construction in `forward_streaming_gpu` (lay → emb → mod → fp → glue);
/// the dequant counters count only the Q8 `materialize_weight` branch.
#[test]
fn step_perf_head_sub_buckets_and_dq_counters_default_and_reset() {
    let mut perf = StepPerf::default();
    assert_eq!(perf.head_lay_ms, 0.0);
    assert_eq!(perf.head_emb_ms, 0.0);
    assert_eq!(perf.head_mod_ms, 0.0);
    assert_eq!(perf.head_fp_ms, 0.0);
    assert_eq!(perf.head_glue_ms, 0.0);
    assert_eq!(perf.dq_mat_calls, 0);
    assert_eq!(perf.dq_mat_mib, 0.0);
    assert_eq!(perf.dq_dequant_ms, 0.0);
    assert_eq!(perf.dq_transpose_ms, 0.0);

    // Simulate one q8-resident step's worth of counters, then reset.
    perf.head_ms = 1238.0;
    perf.head_lay_ms = 100.0;
    perf.head_emb_ms = 60.0;
    perf.head_mod_ms = 1060.0;
    perf.head_fp_ms = 0.1;
    perf.head_glue_ms = 17.9;
    perf.dq_mat_calls = 224;
    perf.dq_mat_mib = 13312.0;
    perf.dq_dequant_ms = 3.0;
    perf.dq_transpose_ms = 2.0;
    let head_sub_sum = perf.head_lay_ms
        + perf.head_emb_ms
        + perf.head_mod_ms
        + perf.head_fp_ms
        + perf.head_glue_ms;
    assert!(
        (head_sub_sum - perf.head_ms).abs() < 1e-6,
        "head sub-buckets must decompose head_ms exactly"
    );
    perf.reset();
    assert_eq!(perf, StepPerf::default());
    assert_eq!(perf.dq_mat_calls, 0);
    assert_eq!(perf.dq_mat_mib, 0.0);
}

#[test]
fn note_yield_charges_only_fired_yields_and_splits_off_the_constant_sleep() {
    let mut runner = GpuDiTRunner::new(None);

    // A non-fired step_and_yield_hip call costs nothing.
    runner.note_yield(Duration::from_millis(50), false);
    assert_eq!(runner.step_perf.yields, 0);
    assert_eq!(runner.step_perf.yield_sync_ms, 0.0);
    assert_eq!(runner.step_perf.yield_sleep_ms, 0.0);

    // A fired yield: the sleep is the scheduler's fixed 10 ms constant (the
    // API merges sync + sleep into one call), the rest of the wall is sync.
    runner.note_yield(Duration::from_millis(43), true);
    assert_eq!(runner.step_perf.yields, 1);
    let sleep = runner.step_perf.yield_sleep_ms;
    let sync = runner.step_perf.yield_sync_ms;
    assert!(
        (sleep - 10.0).abs() < 1e-6,
        "sleep must be the 10 ms constant, got {sleep}"
    );
    assert!(
        (sync - 33.0).abs() < 1e-3,
        "sync must be wall minus the constant sleep, got {sync}"
    );

    // Sync wall never goes negative for a degenerate wall below the sleep.
    runner.note_yield(Duration::from_millis(2), true);
    assert!(runner.step_perf.yield_sync_ms >= 33.0 - 1e-3);
    assert_eq!(runner.step_perf.yields, 2);
    assert!((runner.step_perf.yield_sleep_ms - 20.0).abs() < 1e-6);
}

#[test]
fn runner_reset_clears_step_perf_between_steps() {
    let mut runner = GpuDiTRunner::new(None);
    runner.note_yield(Duration::from_millis(50), true);
    runner.step_perf.blocks = 5;
    runner.step_perf.blocks_ms = 12.5;
    runner.step_perf.flash_fallback_bands = 3;

    // What forward_streaming_gpu does at the top of every step.
    runner.step_perf.reset();
    assert_eq!(runner.step_perf, StepPerf::default());
}

#[test]
fn last_step_perf_is_zeroed_before_any_gpu_step() {
    let tmp = open_dummy_dit();
    let file = kokorin_gguf::GgufFile::open(tmp.path()).expect("open dummy gguf");
    let streamer = BlockStreamer::new(&file).expect("streamer");
    let model = DitModel::from_streamer(&streamer, tiny_config()).expect("build model");

    // No runner bound yet: the accessor degrades to the default struct
    // instead of panicking — the job layer formats it unconditionally.
    let perf = model.last_step_perf();
    assert_eq!(perf, StepPerf::default());
}

#[test]
fn gpu_block_load_stats_default_is_zeroed() {
    let stats = kokorin_dit::GpuBlockLoadStats::default();
    assert_eq!(stats.blocks, 0);
    assert_eq!(stats.upload_ms, 0.0);
    assert_eq!(stats.bake_ms, 0.0);
    assert_eq!(stats.bake_syncs, 0);
    assert_eq!(stats.bake_sleep_ms, 0.0);
}
