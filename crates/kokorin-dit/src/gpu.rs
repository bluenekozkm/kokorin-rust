//! GPU block streaming and quantized execution for `kokorin-dit`.
//!
//! Enforces:
//! - Streaming block lifecycle: 1 active block in GPU memory at a time (VRAM bounded << 8 GiB).
//! - Ring-Safety: Every dispatch carries a validated `TileSpec` and passes through `DispatchGuard`.
//! - Bounded Dispatches: Any sequence with length >= 128 rows is strictly decomposed into bands (< 128).
//! - Cooperative Scheduling: `YieldScheduler` called every `yield_every=4` dispatches and at block completion.
//!
//! The op set is the bf16 parity kernel set (`hip_qwen21_dit_parity_ops_bf16`):
//! affine-free LayerNorm, row-selected modulation/gate residuals,
//! adjacent-pair RoPE over the joint sequence, and block-causal attention.

use crate::block::DitBlock;
use crate::conditioning::JointLayout;
use crate::error::DitError;
use crate::modulation::ModulationParams;
use crate::rope::RopeTables;
use crate::streaming::DitBlockTensors;
use crate::weights::{DitWeights, DIT_EPS};
use half::bf16;
use kokorin_backend::{
    attention_block_causal_bf16, attention_flash_band, attention_matmul_pv_band,
    attention_matmul_qk_band, attention_softmax_inplace, attention_transpose_kt_full,
    axpy_bf16_band, build_attn_tiles, dequant_q8_0_f32, gate_residual_rows_bf16, gelu_tanh_bf16,
    gemm_bf16, gemm_bf16_band, gemm_bf16_band_batched, gemm_f32_band_offset, get_device_memory,
    layernorm_bf16, modulation_rows_bf16, requant_q8_band_offset, rmsnorm_bf16,
    rmsnorm_bf16_offset, rope_tokens_bf16, rope_tokens_bf16_offset, swiglu_bf16_offset,
    tile_plan_bytes, AttnBand, BackendError, DispatchGuard, GpuBuffer, HipStream, PinnedHostBuffer,
    TileSpec, YieldScheduler, ATTN_BQ, ATTN_HEAD_DIM, BAND_MIN_RESOLUTION, MAX_ELEMS_PER_DISPATCH,
    Q8_0_BLOCK_ELEMS,
};
use kokorin_config::KvCacheStorage;
use kokorin_gguf::{GgmlDType, GgufTensor};
use std::time::Instant;

use crate::kv_cache::{
    build_decode_plan, build_partial_prefill_plan, decode_plan_bytes, kv_cache_bytes,
    kv_cache_vram_error, KvDecodePlan,
};

use crate::model::DitConfig;

/// Rows per GEMM band. `TileSpec` rejects any dispatch of `>= BAND_MIN_RESOLUTION`
/// (128) rows, so 127 is the largest legal band. Measured on gfx1201 at the
/// reference DiT shapes (`crates/kokorin-backend/tests/perf_microbench.rs`):
/// a 4096x4096 GEMM over 4976 rows takes 27.1 ms at 64 rows/band and 23.1 ms at
/// 127 rows/band, because each band re-reads the whole weight matrix.
pub const GEMM_BAND_ROWS: u32 = 127;

/// Per-tensor upload source for the load path: the mapped GGUF tensor.
///
/// The payload copies straight out of the mapping with a plain
/// `hipMemcpy`: measured on the reference machine (gfx1201, ROCm 7.1,
/// PCIe NVMe) that is the fastest H2D route by a wide margin — 14.7 GiB/s
/// with a warm page cache and disk-rate when cold — while a pinned-staging
/// chunk pipeline (`kokorin_backend::transfer::upload_file_range`) topped
/// out at 1.4-1.6 GiB/s even with the file already cached, so the direct
/// mapped copy is what the load path uses. The load win comes from skipping
/// the CPU dequant (Q8_0 matrices dequantize + transpose on GPU), not from
/// a different copy mechanism.
pub struct MatrixPayload<'a> {
    pub tensor: GgufTensor<'a>,
}

/// Uploads a packed payload from its mapped bytes.
pub fn upload_packed_u8(
    payload: &MatrixPayload<'_>,
    stream: Option<&HipStream>,
) -> Result<GpuBuffer<u8>, BackendError> {
    let bytes = payload.tensor.raw_bytes();
    match stream {
        Some(s) => GpuBuffer::from_host_slice_async(bytes, s),
        None => GpuBuffer::from_host_slice(bytes),
    }
}

/// The nine per-block weight payloads, in load order. Built by
/// [`crate::streaming::BlockStreamer::load_block_gpu`].
pub struct BlockPayload<'a> {
    pub q: MatrixPayload<'a>,
    pub k: MatrixPayload<'a>,
    pub v: MatrixPayload<'a>,
    pub out: MatrixPayload<'a>,
    pub q_norm: MatrixPayload<'a>,
    pub k_norm: MatrixPayload<'a>,
    pub gate: MatrixPayload<'a>,
    pub proj: MatrixPayload<'a>,
    pub down: MatrixPayload<'a>,
}

/// Which kernel family runs the `head_dim == 128` attention. The default is
/// the materialised path (282 ms/step measured vs 1144 ms flash at the
/// reference class); `KOKORIN_ATTN={flash,simt,mat}` overrides for A/B runs,
/// mirroring `KOKORIN_GEMM=simt`. Per-band library failures fall back to the
/// flash kernel regardless of this setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionPath {
    /// hipBLASLt strided-batched QK/PV + in-place softmax (the default).
    Materialized,
    /// WMMA flash kernel per band.
    Flash,
    /// SIMT block-causal kernel (the parity oracle).
    Simt,
}

/// Resolves the attention path from `KOKORIN_ATTN` (parsed once per process).
pub fn attention_path() -> AttentionPath {
    static PATH: std::sync::OnceLock<AttentionPath> = std::sync::OnceLock::new();
    *PATH.get_or_init(|| match std::env::var("KOKORIN_ATTN").as_deref() {
        Ok("flash") => AttentionPath::Flash,
        Ok("simt") => AttentionPath::Simt,
        Ok("mat") | Err(_) => AttentionPath::Materialized,
        Ok(other) => {
            eprintln!("[kokorin] KOKORIN_ATTN={other} unknown (mat|flash|simt); using mat");
            AttentionPath::Materialized
        }
    })
}

/// Wall-clock buckets for one denoise step, filled only when timing is enabled
/// (`GpuDiTRunner::set_timing_enabled`). Each bucket boundary synchronizes the
/// stream, so an enabled run measures GPU time rather than queue time and costs
/// extra syncs; leave it off for production steps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DiTStageTiming {
    /// Host prelude, text chain, uploads and readbacks.
    pub transfers_ms: f64,
    /// LayerNorm + row-selected modulation (both halves of the block).
    pub norms_ms: f64,
    /// Q, K, V and the attention output GEMMs.
    pub qkv_ms: f64,
    /// Per-head QK RMSNorm + RoPE.
    pub qk_rope_ms: f64,
    /// Block-causal attention.
    pub attention_ms: f64,
    /// FFN gate/up GEMMs, SwiGLU, down GEMM.
    pub mlp_ms: f64,
    /// Final AdaLN + proj_out.
    pub final_ms: f64,
    /// Blocks timed.
    pub blocks: usize,
    /// Guarded dispatches recorded.
    pub launches: u64,
}

/// Which bucket a timing mark belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiTStage {
    Transfers,
    Norms,
    Qkv,
    QkNormRope,
    Attention,
    Mlp,
    Final,
}

impl DiTStageTiming {
    fn add(&mut self, stage: DiTStage, ms: f64) {
        match stage {
            DiTStage::Transfers => self.transfers_ms += ms,
            DiTStage::Norms => self.norms_ms += ms,
            DiTStage::Qkv => self.qkv_ms += ms,
            DiTStage::QkNormRope => self.qk_rope_ms += ms,
            DiTStage::Attention => self.attention_ms += ms,
            DiTStage::Mlp => self.mlp_ms += ms,
            DiTStage::Final => self.final_ms += ms,
        }
    }

    /// Sum of all measured buckets.
    pub fn total_ms(&self) -> f64 {
        self.transfers_ms
            + self.norms_ms
            + self.qkv_ms
            + self.qk_rope_ms
            + self.attention_ms
            + self.mlp_ms
            + self.final_ms
    }

    /// Elementwise `self - prev` over cumulative counters: the buckets charged
    /// since `prev` was snapshotted. Used to report one denoise step.
    pub fn since(&self, prev: &DiTStageTiming) -> DiTStageTiming {
        DiTStageTiming {
            transfers_ms: self.transfers_ms - prev.transfers_ms,
            norms_ms: self.norms_ms - prev.norms_ms,
            qkv_ms: self.qkv_ms - prev.qkv_ms,
            qk_rope_ms: self.qk_rope_ms - prev.qk_rope_ms,
            attention_ms: self.attention_ms - prev.attention_ms,
            mlp_ms: self.mlp_ms - prev.mlp_ms,
            final_ms: self.final_ms - prev.final_ms,
            blocks: self.blocks - prev.blocks,
            launches: self.launches - prev.launches,
        }
    }
}

/// Sync-free, host-side wall-clock breakdown of ONE GPU denoise step.
///
/// Accumulated with `std::time::Instant` wraps around the existing call
/// sites only: no stream synchronization, no extra dispatches, no scheduler
/// changes — the buckets measure host wall time, so queue time (not pure
/// GPU time) is what lands in them. Reset at the top of every
/// `forward_streaming_gpu`; `DitModel::last_step_perf` hands a clone to the
/// job layer, which formats the `[Denoise][perf]` line (kokorin-dit carries
/// no `tracing`/`log` dependency by design).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepPerf {
    /// Host `Instant` captured at the very top of `forward_streaming_gpu`.
    /// The job layer diffs it against its own pre-call instant to name the
    /// `entry` transit (wrapper + argument passing). `None` on paths that
    /// never reached the fn top (i.e. never on a successful step).
    pub entry_from: Option<Instant>,
    /// Host `Instant` captured at the end of `forward_streaming_gpu`'s
    /// success path. The job layer diffs it against its post-call instant to
    /// name the `tail` (last_step_perf + log emission). `None` when the step
    /// returned early through an error path.
    pub done_at: Option<Instant>,
    /// Function-top host region: joint-layout build, timestep + modulation
    /// params (host linear algebra), step fingerprint, projection and
    /// txt-cache checks, runner lease. Ends where the txt chain (step 1) or
    /// the img_in section begins.
    pub head_ms: f64,
    /// `head_ms` sub-bucket: the perf-reset itself, the config
    /// head-dim lookup and [`JointLayout::build`] — everything up to the
    /// timestep embedding. The first of five disjoint head sub-buckets that
    /// sum to `head_ms`.
    pub head_lay_ms: f64,
    /// `head_ms` sub-bucket: both timestep-embedding rows
    /// (`linear_2(silu(linear_1(sinusoid)))`, two calls).
    pub head_emb_ms: f64,
    /// `head_ms` sub-bucket: the shared modulation MLP
    /// (`compute_modulation_params`, two rows through the `[4·hidden,
    /// hidden]` f32 weight) — the dominant MAC block of the head region.
    pub head_mod_ms: f64,
    /// `head_ms` sub-bucket: `step_fingerprint` plus the
    /// job-fingerprint store and the `same_job` comparison.
    pub head_fp_ms: f64,
    /// `head_ms` sub-bucket: the remaining head glue — cached
    /// `ensure_projections`, the runner lease construction and the
    /// txt-cache lookup. Ends where the txt chain (step 1) or the img_in
    /// section begins.
    pub head_glue_ms: f64,
    /// img_in section: latent upload, banded GEMM submit, activation
    /// readback.
    pub img_in_ms: f64,
    /// Joint-sequence upload (`d_seq`) — the "up" prelude sub-bucket.
    pub prelude_upload_ms: f64,
    /// Host `assemble_joint_bf16`.
    pub assemble_ms: f64,
    /// RoPE table build.
    pub rope_ms: f64,
    /// `prepare_step_scratch` (allocations on step 1, param re-uploads on
    /// every step) plus the per-step geometry lookups right before it.
    pub scratch_ms: f64,
    /// txt chain (norm + banded GEMMs + readback); nonzero only on the
    /// first step of a job.
    pub txt_ms: f64,
    /// Transformer block loop.
    pub blocks_ms: f64,
    /// Blocks executed.
    pub blocks: usize,
    /// Attention section across all blocks (Kᵀ staging, per-band host loop).
    pub attn_ms: f64,
    /// Host time in `materialize_weight` across the 7 call sites per block
    /// (Q8 dequant + transpose dispatch submits; bf16 weights pass through).
    /// Subset of `blocks_ms`.
    pub materialize_ms: f64,
    /// Q8 `materialize_weight` calls this step: only the Q8 branch
    /// counts; bf16-resident weights pass through untouched, so the counter
    /// is 0 on a bf16-resident run and 7 × blocks on a q8-resident run.
    pub dq_mat_calls: u64,
    /// bf16 output bytes pushed through `dequant_q8_0` this step,
    /// printed in MiB by the job layer — the per-step re-materialization
    /// traffic of q8 residency (`hidden·hidden × 4 + hidden·inter × 3`
    /// elements per block; ~13.3 GiB at the reference class).
    pub dq_mat_mib: f64,
    /// Host time inside the fused `dequant_q8_0_transpose_bf16` submits —
    /// the whole dequant+transpose wall of each materialization. Subset of
    /// `materialize_ms`.
    pub dq_dequant_ms: f64,
    /// Always 0 since the fused kernel: there is no separate transpose
    /// submit left. Kept only for the `[Denoise][perf]` line shape.
    pub dq_transpose_ms: f64,
    /// Host time inside the `dispatch_banded_gemm` submits across all block
    /// GEMMs (launch/submit cost, batched or per-band fallback). Subset of
    /// `blocks_ms`.
    pub gemm_ms: f64,
    /// Remaining per-block host work not in `attn_ms`/`materialize_ms`/
    /// `gemm_ms` (norm, modulation, RoPE, SwiGLU, residual submits, block
    /// yields). Computed once after the block loop as
    /// `blocks_ms - attn_ms - materialize_ms - gemm_ms`; a subset of
    /// `blocks_ms`.
    pub block_other_ms: f64,
    /// Final AdaLN + proj_out stage (its yields charged to the yield buckets).
    pub final_stage_ms: f64,
    /// proj_out GEMM submit (buffer alloc + dispatch call). Subset of
    /// `final_stage_ms`.
    pub proj_ms: f64,
    /// Blocking device-to-host readbacks in the final stage: the target
    /// rows readback (drains the queued block backlog) and the proj_out
    /// result readback. Subset of `final_stage_ms`.
    pub readback_ms: f64,
    /// Fired-yield wall time (device sync + queue drain). A yield is a pure
    /// barrier, so this is the whole yield wall.
    pub yield_sync_ms: f64,
    /// Always 0: the fixed sleep inside a fired yield was removed for raw GPU
    /// measurement, so there is no sleep left to charge. Kept only for the
    /// `[Denoise][perf]` line shape.
    pub yield_sleep_ms: f64,
    /// Yields that fired (a sync barrier executed).
    pub yields: u64,
    /// Bands the batched GEMM launch could not serve (per-band host loop
    /// ran instead) — an "on-off GPU" signature.
    pub gemm_fallback_bands: u64,
    /// Bands the materialised-attention path could not serve (flash kernel
    /// ran instead) — an "on-off GPU" signature.
    pub flash_fallback_bands: u64,
    /// Prefix KV-cache copies this step (capture at the prefill step, K/V
    /// staging-head refills + V tail scatter at decode steps). Host `Instant`
    /// wraps around the enqueued `hipMemcpyDtoD` submits only — no syncs.
    pub kv_copies: u64,
    /// Host wall of the KV-cache copy submits (subset of the buckets that
    /// contain them; charged separately so the copies stay visible in the
    /// perf line).
    pub kv_ms: f64,
    /// True when this step ran the KV-cache DECODE path (target rows only).
    pub kv_decode_step: bool,
}

impl StepPerf {
    /// Zeroes every bucket (called at the top of each GPU step).
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Plain-data wall-clock stats of one resident GPU block load
/// (`DitModel::load_blocks_gpu_streamed`): the streamed per-block upload
/// plus the weight-space LoRA bake that follows it (per-block requant and
/// one yield per baked block). Filled by the load path and read by the job
/// layer to emit the `[Handoff] gpu_blocks=...` line.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuBlockLoadStats {
    /// Blocks uploaded.
    pub blocks: usize,
    /// Streamed upload wall time (sum over the per-block loop).
    pub upload_ms: f64,
    /// LoRA bake wall time, excluding the fired-yield walls (sync).
    pub bake_ms: f64,
    /// Yields that fired inside the bake (at most one per baked block).
    pub bake_syncs: u64,
    /// Always 0: the sleep inside a fired bake yield was removed (a yield is
    /// now a pure sync barrier). Kept only for the `[MEASURE]` line shape.
    pub bake_sleep_ms: f64,
}

/// Cached `txt_in` projection for the joint sequence. The text rows of the joint
/// sequence are identical for every step of one job: `txt_embeddings`, the slot
/// mask and `img_shapes` do not change while the sampler runs. Keyed by a
/// content-sampled fingerprint so a reused buffer with different bytes cannot
/// produce a false hit.
pub struct TxtProjectionCache {
    pub fingerprint: u64,
    /// Projected text rows, `[txt_rows * hidden_dim]`, bf16 as uploaded.
    pub txt_bf16: std::sync::Arc<Vec<bf16>>,
    pub txt_rows: usize,
}

/// Fingerprint of the invariant part of a denoise step: the encoder embeddings,
/// the slot mask, the image shapes, the model geometry and the PREFIX rows of
/// the latents (condition rows first, target last — everything the KV-cache
/// prefix depends on). Sampled strided over the embedding and prefix-latent
/// payloads so buffer reuse with new content is detected. The TARGET latents
/// are deliberately NOT sampled: they evolve every step, and a full-buffer
/// sample would give every step its own fingerprint — silently disabling the
/// txt cache and the KV-cache decode that key on step-to-step identity.
pub fn step_fingerprint(
    txt_embeddings: &[f32],
    image_pad_mask: &[bool],
    latents: &[f32],
    img_shapes: &[(usize, usize, usize)],
    hidden_dim: usize,
    context_dim: usize,
    in_channels: usize,
) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |value: u64| {
        hash ^= value;
        hash = hash.wrapping_mul(0x1000_0000_1b37_6b0b);
    };
    mix(txt_embeddings.len() as u64);
    mix(txt_embeddings.as_ptr() as usize as u64);
    mix(image_pad_mask.len() as u64);
    mix(img_shapes.len() as u64);
    mix(hidden_dim as u64);
    mix(context_dim as u64);
    mix(in_channels as u64);
    for &(frame, height, width) in img_shapes {
        mix(frame as u64);
        mix(height as u64);
        mix(width as u64);
    }
    // Strided content sample: cheap, and catches in-place rewrites of the cache.
    let stride = 1009usize;
    let mut acc: f32 = 0.0;
    let mut idx = 0usize;
    while idx < txt_embeddings.len() {
        acc += txt_embeddings[idx];
        idx += stride;
    }
    mix(acc.to_bits() as u64);
    let mask_bits: u64 = image_pad_mask
        .iter()
        .take(4096)
        .fold(0u64, |acc, &v| (acc << 1) | u64::from(v));
    mix(mask_bits);
    // Prefix-latents term: only the condition rows (everything BEFORE the
    // last img_shapes block, the target) — the rows the cached prefix K/V
    // actually depends on. One strided sum, once per step; the stride is
    // adaptive (~1024 samples) so small geometries are covered densely
    // instead of skipped over by a fixed production-sized stride.
    let total_tokens: usize = img_shapes.iter().map(|&(_, h, w)| h * w).sum();
    let target_tokens = img_shapes.last().map_or(0, |&(_, h, w)| h * w);
    let prefix_tokens = total_tokens.saturating_sub(target_tokens);
    let prefix_elems = prefix_tokens * in_channels;
    mix(latents.len() as u64);
    mix(prefix_elems as u64);
    let lat_stride = prefix_elems.div_ceil(1024).max(1);
    let lat_acc: f32 = latents
        .iter()
        .take(prefix_elems)
        .step_by(lat_stride)
        .fold(0.0f32, |acc, &v| acc + v);
    mix(lat_acc.to_bits() as u64);
    hash
}

/// Transposes row-major matrix `[out_features, in_features]` to `[in_features, out_features]`
/// and casts float32 to bf16 for contiguous GPU GEMM multiplication.
pub fn transpose_and_cast_bf16(
    weight: &[f32],
    in_features: usize,
    out_features: usize,
) -> Vec<bf16> {
    assert_eq!(weight.len(), in_features * out_features);
    let mut transposed = vec![bf16::ZERO; in_features * out_features];
    for i in 0..out_features {
        let row_offset = i * in_features;
        for j in 0..in_features {
            transposed[j * out_features + i] = bf16::from_f32(weight[row_offset + j]);
        }
    }
    transposed
}

/// Casts float32 slice to bf16 vector.
pub fn cast_slice_bf16(slice: &[f32]) -> Vec<bf16> {
    slice.iter().map(|&x| bf16::from_f32(x)).collect()
}

/// Casts bf16 slice to float32 vector.
pub fn cast_slice_f32(slice: &[bf16]) -> Vec<f32> {
    slice.iter().map(|x| x.to_f32()).collect()
}

/// Uploads a 2D weight matrix [out_features, in_features] and transposes it directly on GPU
/// using `kokorin_backend::transpose_bf16` to produce [in_features, out_features].
pub fn upload_matrix_transposed(
    weight: &[f32],
    in_features: usize,
    out_features: usize,
    stream: Option<&HipStream>,
) -> Result<GpuBuffer<bf16>, BackendError> {
    let bf16_vals = cast_slice_bf16(weight);
    let dev_linear = match stream {
        Some(s) => GpuBuffer::from_host_slice_async(&bf16_vals, s)?,
        None => GpuBuffer::from_host_slice(&bf16_vals)?,
    };
    let mut dev_transposed = GpuBuffer::<bf16>::alloc(in_features * out_features)?;
    kokorin_backend::transpose_bf16(
        &dev_linear,
        &mut dev_transposed,
        in_features,
        out_features,
        stream,
    )?;
    Ok(dev_transposed)
}

/// Loads a GGUF matrix payload directly to GPU, dequantizing on GPU (if Q8_0)
/// and transposing on GPU to produce [in_features, out_features].
pub fn load_tensor_transposed_gpu(
    payload: &MatrixPayload<'_>,
    in_features: usize,
    out_features: usize,
    stream: Option<&HipStream>,
) -> Result<GpuBuffer<bf16>, BackendError> {
    let tensor = &payload.tensor;
    let total_elements = in_features * out_features;
    if tensor.dtype() == GgmlDType::Q8_0 {
        let dev_raw = upload_packed_u8(payload, stream)?;
        let mut dev_transposed = GpuBuffer::<bf16>::alloc(total_elements)?;
        // Fused one-pass kernel: no linear staging buffer, same bits as the
        // old dequant-then-transpose pair.
        kokorin_backend::dequant_q8_0_transpose_bf16(
            &dev_raw,
            &mut dev_transposed,
            in_features,
            out_features,
            stream,
        )?;
        drop(dev_raw);
        Ok(dev_transposed)
    } else {
        let f32_vals = tensor
            .dequant_f32()
            .map_err(|e| BackendError::DispatchRejected(e.to_string()))?;
        upload_matrix_transposed(&f32_vals, in_features, out_features, stream)
    }
}

/// Loads a 1D norm payload directly to GPU. Fails loud when the tensor length
/// does not match `dim` exactly — the parity graph has no unweighted fallback.
pub fn load_norm_tensor_gpu(
    payload: &MatrixPayload<'_>,
    dim: usize,
    stream: Option<&HipStream>,
) -> Result<GpuBuffer<bf16>, BackendError> {
    let tensor = &payload.tensor;
    if tensor.n_elements() as usize != dim {
        return Err(BackendError::DispatchRejected(format!(
            "norm tensor '{}' has {} elements, expected exactly {dim}",
            tensor.name(),
            tensor.n_elements()
        )));
    }
    if tensor.dtype() == GgmlDType::Q8_0 {
        let dev_raw = upload_packed_u8(payload, stream)?;
        let mut dev_norm = GpuBuffer::<bf16>::alloc(dim)?;
        kokorin_backend::dequant_q8_0(&dev_raw, &mut dev_norm, dim, stream)?;
        Ok(dev_norm)
    } else {
        let f32_vals = tensor
            .dequant_f32()
            .map_err(|e| BackendError::DispatchRejected(e.to_string()))?;
        let bf16_vals = cast_slice_bf16(&f32_vals);
        match stream {
            Some(s) => GpuBuffer::from_host_slice_async(&bf16_vals, s),
            None => GpuBuffer::from_host_slice(&bf16_vals),
        }
    }
}

/// GPU representation of a single LoRA layer with transposed weights for GEMM.
pub struct GpuLoraLayer {
    /// Transposed matrix A: `[in_features, rank]` in bf16.
    pub lora_a_t: GpuBuffer<bf16>,
    /// Transposed matrix B: `[rank, out_features]` in bf16.
    pub lora_b_t: GpuBuffer<bf16>,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub scale: f32,
}

impl GpuLoraLayer {
    pub fn from_cpu(
        layer: &crate::lora::LoraLayer,
        stream: Option<&HipStream>,
    ) -> Result<Self, BackendError> {
        let in_features = layer.in_features;
        let out_features = layer.out_features;
        let rank = layer.rank;

        let mut a_t = vec![bf16::ZERO; in_features * rank];
        for r in 0..rank {
            let row_off = r * in_features;
            for j in 0..in_features {
                a_t[j * rank + r] = bf16::from_f32(layer.lora_a[row_off + j]);
            }
        }

        let mut b_t = vec![bf16::ZERO; rank * out_features];
        for i in 0..out_features {
            let row_off = i * rank;
            for r in 0..rank {
                b_t[r * out_features + i] = bf16::from_f32(layer.lora_b[row_off + r]);
            }
        }

        let lora_a_t = upload_vector_bf16(&a_t, stream)?;
        let lora_b_t = upload_vector_bf16(&b_t, stream)?;

        Ok(Self {
            lora_a_t,
            lora_b_t,
            in_features,
            out_features,
            rank,
            scale: layer.scale(),
        })
    }
}

/// Device memory allocations for a single active DiT transformer block.
///
/// Dropping this struct immediately invokes `hipFree` on all 9 weight buffers,
/// ensuring VRAM allocation stays strictly bounded (<= 8 GiB) across all 32 blocks.
pub struct GpuBlockTensors {
    pub block_idx: usize,
    pub attn_q: GpuBuffer<bf16>,
    pub attn_k: GpuBuffer<bf16>,
    pub attn_v: GpuBuffer<bf16>,
    pub attn_out: GpuBuffer<bf16>,
    /// Per-head QK RMSNorm weights, `[head_dim]` each (plain, not zero-centered).
    pub q_norm: GpuBuffer<bf16>,
    pub k_norm: GpuBuffer<bf16>,
    pub mlp_gate: GpuBuffer<bf16>,
    pub mlp_proj: GpuBuffer<bf16>,
    pub mlp_down: GpuBuffer<bf16>,
    pub vram_bytes: usize,
}

impl GpuBlockTensors {
    /// Loads block weights directly from GGUF payloads, dequantizing Q8_0
    /// matrices on GPU and transposing every matrix on GPU. Q8_0 payloads
    /// stream their raw bytes disk → VRAM when `payload.*.file_range` is set.
    pub fn from_payload(
        block_idx: usize,
        payload: &BlockPayload<'_>,
        hidden_dim: usize,
        head_dim: usize,
        stream: Option<&HipStream>,
    ) -> Result<Self, BackendError> {
        let gate_elements = payload.gate.tensor.n_elements() as usize;
        let intermediate_dim = gate_elements / hidden_dim;
        if intermediate_dim == 0 || !gate_elements.is_multiple_of(hidden_dim) {
            return Err(BackendError::DispatchRejected(format!(
                "mlp_gate element count {gate_elements} is not a positive multiple of \
                 hidden_dim {hidden_dim}"
            )));
        }

        let attn_q = load_tensor_transposed_gpu(&payload.q, hidden_dim, hidden_dim, stream)?;
        let attn_k = load_tensor_transposed_gpu(&payload.k, hidden_dim, hidden_dim, stream)?;
        let attn_v = load_tensor_transposed_gpu(&payload.v, hidden_dim, hidden_dim, stream)?;
        let attn_out = load_tensor_transposed_gpu(&payload.out, hidden_dim, hidden_dim, stream)?;

        let q_norm = load_norm_tensor_gpu(&payload.q_norm, head_dim, stream)?;
        let k_norm = load_norm_tensor_gpu(&payload.k_norm, head_dim, stream)?;

        let mlp_gate =
            load_tensor_transposed_gpu(&payload.gate, hidden_dim, intermediate_dim, stream)?;
        let mlp_proj =
            load_tensor_transposed_gpu(&payload.proj, hidden_dim, intermediate_dim, stream)?;
        let mlp_down =
            load_tensor_transposed_gpu(&payload.down, intermediate_dim, hidden_dim, stream)?;

        let vram_bytes = (attn_q.len()
            + attn_k.len()
            + attn_v.len()
            + attn_out.len()
            + q_norm.len()
            + k_norm.len()
            + mlp_gate.len()
            + mlp_proj.len()
            + mlp_down.len())
            * std::mem::size_of::<bf16>();

        Ok(Self {
            block_idx,
            attn_q,
            attn_k,
            attn_v,
            attn_out,
            q_norm,
            k_norm,
            mlp_gate,
            mlp_proj,
            mlp_down,
            vram_bytes,
        })
    }

    /// Uploads block weights to GPU memory for the active block.
    pub fn from_cpu(
        block: &DitBlockTensors,
        hidden_dim: usize,
        stream: Option<&HipStream>,
    ) -> Result<Self, BackendError> {
        let intermediate_dim = block.mlp_gate.len() / hidden_dim;

        // Fast GPU transposition
        let attn_q = upload_matrix_transposed(&block.attn_q, hidden_dim, hidden_dim, stream)?;
        let attn_k = upload_matrix_transposed(&block.attn_k, hidden_dim, hidden_dim, stream)?;
        let attn_v = upload_matrix_transposed(&block.attn_v, hidden_dim, hidden_dim, stream)?;
        let attn_out = upload_matrix_transposed(&block.attn_out, hidden_dim, hidden_dim, stream)?;

        let q_norm_bf16 = cast_slice_bf16(&block.q_norm);
        let k_norm_bf16 = cast_slice_bf16(&block.k_norm);
        let q_norm = upload_vector_bf16(&q_norm_bf16, stream)?;
        let k_norm = upload_vector_bf16(&k_norm_bf16, stream)?;

        let mlp_gate =
            upload_matrix_transposed(&block.mlp_gate, hidden_dim, intermediate_dim, stream)?;
        let mlp_proj =
            upload_matrix_transposed(&block.mlp_proj, hidden_dim, intermediate_dim, stream)?;
        let mlp_down =
            upload_matrix_transposed(&block.mlp_out, intermediate_dim, hidden_dim, stream)?;

        let vram_bytes = (attn_q.len()
            + attn_k.len()
            + attn_v.len()
            + attn_out.len()
            + q_norm.len()
            + k_norm.len()
            + mlp_gate.len()
            + mlp_proj.len()
            + mlp_down.len())
            * std::mem::size_of::<bf16>();

        // Strict VRAM budget assertion: single block must be well under 8 GiB
        const MAX_BLOCK_VRAM_BUDGET: usize = 8 * 1024 * 1024 * 1024; // 8 GiB
        if vram_bytes > MAX_BLOCK_VRAM_BUDGET {
            return Err(BackendError::AllocationFailed {
                bytes: vram_bytes,
                reason: format!("Single block VRAM allocation exceeds 8 GiB limit: {vram_bytes}"),
            });
        }

        Ok(Self {
            block_idx: block.block_idx,
            attn_q,
            attn_k,
            attn_v,
            attn_out,
            q_norm,
            k_norm,
            mlp_gate,
            mlp_proj,
            mlp_down,
            vram_bytes,
        })
    }

    /// Explicitly frees all device buffers.
    pub fn drop_buffers(self) {
        drop(self);
    }
}

/// One GEMM weight kept Q8_0-resident: the raw superblock bytes stay in VRAM
/// and the matrix shape is recorded for the per-step dequant + transpose.
pub struct Q8Weight {
    /// Packed Q8_0 payload, `(n_elements / 32) * 34` bytes.
    pub raw: GpuBuffer<u8>,
    pub in_features: usize,
    pub out_features: usize,
}

impl Q8Weight {
    pub fn elements(&self) -> usize {
        self.in_features * self.out_features
    }
}

/// Device-resident block weights with the raw Q8_0 bytes instead of bf16
/// Weight buffers for a single DiT block (`memory.dit_weight_residency = "q8"`).
///
/// The 7 GEMM matrices keep their GGUF payload (~half the bf16 footprint);
/// the two QK norm vectors are dequantized to bf16 at load (128 elements
/// each — negligible). Each GEMM materializes its weight into the fixed
/// `GpuDiTScratch` dequant workspace at step time with the fused
/// `dequant_q8_0_transpose_bf16` kernel, so the GEMM operands are
/// bit-identical to the bf16-resident layout built from the same bytes.
pub struct GpuBlockTensorsQ8 {
    pub block_idx: usize,
    pub attn_q: Q8Weight,
    pub attn_k: Q8Weight,
    pub attn_v: Q8Weight,
    pub attn_out: Q8Weight,
    /// Per-head QK RMSNorm weights, `[head_dim]` bf16 each (dequantized at load).
    pub q_norm: GpuBuffer<bf16>,
    pub k_norm: GpuBuffer<bf16>,
    pub mlp_gate: Q8Weight,
    pub mlp_proj: Q8Weight,
    pub mlp_down: Q8Weight,
    /// Resident VRAM: raw Q8_0 bytes + the two norm vectors.
    pub vram_bytes: usize,
}

/// Which of the 7 block GEMM weights a [`WeightSource`] refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockWeightKind {
    AttnQ,
    AttnK,
    AttnV,
    AttnOut,
    MlpGate,
    MlpProj,
    MlpDown,
}

/// A block GEMM weight as the forward pass sees it: either an already
/// bf16/transposed resident buffer, or raw Q8_0 bytes that must be
/// materialized into the scratch workspace first.
pub enum WeightSource<'a> {
    Ready(&'a GpuBuffer<bf16>),
    Q8(&'a Q8Weight),
}

/// Residency-polymorphic block weights: `DitModel::gpu_blocks` holds one
/// variant per block, chosen at load time by
/// `memory.dit_weight_residency` (auto resolves from the file's tensor
/// dtypes).
pub enum GpuBlockWeights {
    Bf16(GpuBlockTensors),
    Q8(GpuBlockTensorsQ8),
}

impl GpuBlockWeights {
    pub fn block_idx(&self) -> usize {
        match self {
            GpuBlockWeights::Bf16(b) => b.block_idx,
            GpuBlockWeights::Q8(b) => b.block_idx,
        }
    }

    /// Resident VRAM of the block's weights (bf16 payloads or raw Q8_0 bytes).
    pub fn vram_bytes(&self) -> usize {
        match self {
            GpuBlockWeights::Bf16(b) => b.vram_bytes,
            GpuBlockWeights::Q8(b) => b.vram_bytes,
        }
    }

    /// MLP intermediate dimension: `mlp_gate` rows (`[inter, hidden]`).
    pub fn intermediate_dim(&self, hidden_dim: usize) -> usize {
        match self {
            GpuBlockWeights::Bf16(b) => b.mlp_gate.len() / hidden_dim,
            GpuBlockWeights::Q8(b) => b.mlp_gate.out_features,
        }
    }

    /// Largest GEMM weight of this block in elements — the dequant workspace
    /// must hold at least this many bf16 values per buffer. Zero for the
    /// bf16 residency, which needs no workspace.
    pub fn max_weight_elements(&self) -> usize {
        match self {
            GpuBlockWeights::Bf16(_) => 0,
            GpuBlockWeights::Q8(b) => b
                .attn_q
                .elements()
                .max(b.mlp_gate.elements())
                .max(b.mlp_down.elements()),
        }
    }

    pub fn q_norm(&self) -> &GpuBuffer<bf16> {
        match self {
            GpuBlockWeights::Bf16(b) => &b.q_norm,
            GpuBlockWeights::Q8(b) => &b.q_norm,
        }
    }

    pub fn k_norm(&self) -> &GpuBuffer<bf16> {
        match self {
            GpuBlockWeights::Bf16(b) => &b.k_norm,
            GpuBlockWeights::Q8(b) => &b.k_norm,
        }
    }

    pub fn weight(&self, kind: BlockWeightKind) -> WeightSource<'_> {
        match self {
            GpuBlockWeights::Bf16(b) => WeightSource::Ready(match kind {
                BlockWeightKind::AttnQ => &b.attn_q,
                BlockWeightKind::AttnK => &b.attn_k,
                BlockWeightKind::AttnV => &b.attn_v,
                BlockWeightKind::AttnOut => &b.attn_out,
                BlockWeightKind::MlpGate => &b.mlp_gate,
                BlockWeightKind::MlpProj => &b.mlp_proj,
                BlockWeightKind::MlpDown => &b.mlp_down,
            }),
            GpuBlockWeights::Q8(b) => WeightSource::Q8(match kind {
                BlockWeightKind::AttnQ => &b.attn_q,
                BlockWeightKind::AttnK => &b.attn_k,
                BlockWeightKind::AttnV => &b.attn_v,
                BlockWeightKind::AttnOut => &b.attn_out,
                BlockWeightKind::MlpGate => &b.mlp_gate,
                BlockWeightKind::MlpProj => &b.mlp_proj,
                BlockWeightKind::MlpDown => &b.mlp_down,
            }),
        }
    }
}

impl GpuBlockTensorsQ8 {
    /// Uploads the raw Q8_0 block weights to GPU without dequantizing; the
    /// 7 GEMM matrices stay resident as packed bytes, the 2 QK norms are
    /// dequantized to bf16 at load (they are read by every step and are
    /// 128 elements each). Any non-Q8_0 matrix fails loud — an explicit
    /// `"q8"` residency on a file that cannot support it must never
    /// silently dequantize-and-hold. Q8_0 payloads stream disk → VRAM when
    /// their `file_range` is set.
    pub fn from_payload(
        block_idx: usize,
        payload: &BlockPayload<'_>,
        hidden_dim: usize,
        head_dim: usize,
        stream: Option<&HipStream>,
    ) -> Result<Self, BackendError> {
        let upload_q8 = |name: &str,
                         payload: &MatrixPayload,
                         in_features: usize,
                         out_features: usize|
         -> Result<Q8Weight, BackendError> {
            let tensor = &payload.tensor;
            if tensor.dtype() != GgmlDType::Q8_0 {
                return Err(BackendError::DispatchRejected(format!(
                    "q8-resident DiT weights need Q8_0 tensors: '{name}' is {} \
                     (use dit_weight_residency = \"auto\"/\"bf16\" for this file)",
                    tensor.dtype().name()
                )));
            }
            let elements = in_features * out_features;
            if tensor.n_elements() as usize != elements {
                return Err(BackendError::DispatchRejected(format!(
                    "tensor '{name}' has {} elements, expected {in_features} x \
                     {out_features} = {elements}",
                    tensor.n_elements()
                )));
            }
            let raw = upload_packed_u8(payload, stream)?;
            Ok(Q8Weight {
                raw,
                in_features,
                out_features,
            })
        };

        let gate_elements = payload.gate.tensor.n_elements() as usize;
        let intermediate_dim = gate_elements / hidden_dim;
        if intermediate_dim == 0 || !gate_elements.is_multiple_of(hidden_dim) {
            return Err(BackendError::DispatchRejected(format!(
                "mlp_gate element count {gate_elements} is not a positive multiple of \
                 hidden_dim {hidden_dim}"
            )));
        }

        let attn_q = upload_q8("attn.to_q", &payload.q, hidden_dim, hidden_dim)?;
        let attn_k = upload_q8("attn.to_k", &payload.k, hidden_dim, hidden_dim)?;
        let attn_v = upload_q8("attn.to_v", &payload.v, hidden_dim, hidden_dim)?;
        let attn_out = upload_q8("attn.to_out.0", &payload.out, hidden_dim, hidden_dim)?;
        let q_norm = load_norm_tensor_gpu(&payload.q_norm, head_dim, stream)?;
        let k_norm = load_norm_tensor_gpu(&payload.k_norm, head_dim, stream)?;
        let mlp_gate = upload_q8(
            "img_mlp.gate_layer",
            &payload.gate,
            hidden_dim,
            intermediate_dim,
        )?;
        let mlp_proj = upload_q8("img_mlp.proj", &payload.proj, hidden_dim, intermediate_dim)?;
        let mlp_down = upload_q8("img_mlp.out", &payload.down, intermediate_dim, hidden_dim)?;

        let vram_bytes = attn_q.raw.len()
            + attn_k.raw.len()
            + attn_v.raw.len()
            + attn_out.raw.len()
            + (q_norm.len() + k_norm.len()) * std::mem::size_of::<bf16>()
            + mlp_gate.raw.len()
            + mlp_proj.raw.len()
            + mlp_down.raw.len();

        Ok(Self {
            block_idx,
            attn_q,
            attn_k,
            attn_v,
            attn_out,
            q_norm,
            k_norm,
            mlp_gate,
            mlp_proj,
            mlp_down,
            vram_bytes,
        })
    }
}

/// Materializes one block GEMM weight in bf16 transposed layout, ready as the
/// GEMM's B operand.
///
/// bf16-resident weights pass through untouched. Q8_0-resident weights run
/// the fused `dequant_q8_0_transpose_bf16` kernel: raw Q8_0 bytes straight
/// into the transposed half of the fixed scratch workspace in one pass — the
/// linear staging matrix never exists, so the payload is touched once
/// instead of three times (and one launch replaces two). Same dequant math
/// and bf16 store rounding as the old two-kernel path, so the bits match
/// the bf16-resident layout for the same file.
/// Later GEMMs simply overwrite the workspace: dispatches on one stream are
/// ordered, so there is no race and no per-step hipMalloc/hipFree.
///
/// The Q8 branch charges the step-perf dequant counters: one call, the
/// bf16 bytes it writes, and the submit timed — the fused kernel has a
/// single wall, charged to `dq_dequant_ms` (`dq_transpose_ms` stays 0).
///
/// Temporary drill knob (`KOKORIN_SKIP_DQ`): when set, the Q8 branch skips
/// the fused submit so an A/B run measures its marginal GPU cost inside the
/// blocks phase. Counters still record the skipped work; weights become
/// stale — timing only, never production.
static SKIP_DQ_DRILL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn materialize_weight<'a>(
    d_w_t: &'a mut Option<GpuBuffer<bf16>>,
    source: WeightSource<'a>,
    stream: Option<&HipStream>,
    perf: &mut StepPerf,
) -> Result<&'a GpuBuffer<bf16>, BackendError> {
    match source {
        WeightSource::Ready(ready) => Ok(ready),
        WeightSource::Q8(w) => {
            let n = w.elements();
            let Some(t) = d_w_t.as_mut() else {
                return Err(BackendError::AllocationFailed {
                    bytes: n * std::mem::size_of::<bf16>(),
                    reason: "Q8-resident block needs the dequant workspace, but it was \
                             never allocated in GpuDiTScratch"
                        .to_string(),
                });
            };
            if t.len() < n {
                return Err(BackendError::BufferSizeMismatch {
                    expected: n,
                    actual: t.len(),
                });
            }
            if *SKIP_DQ_DRILL.get_or_init(|| std::env::var_os("KOKORIN_SKIP_DQ").is_some()) {
                perf.dq_mat_calls += 1;
                perf.dq_mat_mib += (n * std::mem::size_of::<bf16>()) as f64 / (1024.0 * 1024.0);
                return Ok(t);
            }
            let t_dq = Instant::now();
            kokorin_backend::dequant_q8_0_transpose_bf16(
                &w.raw,
                t,
                w.in_features,
                w.out_features,
                stream,
            )?;
            let wall = t_dq.elapsed();
            perf.dq_mat_calls += 1;
            perf.dq_mat_mib += (n * std::mem::size_of::<bf16>()) as f64 / (1024.0 * 1024.0);
            perf.dq_dequant_ms += wall.as_secs_f64() * 1000.0;
            Ok(t)
        }
    }
}

/// Allocates the dequant-on-demand workspace if the scratch does not already
/// hold one of at least `elements` bf16 values. Called once per
/// step from `ensure_scratch`; `forward_block_gpu` re-checks so a direct
/// block call with Q8 weights still works.
fn ensure_dequant_workspace(
    scratch: &mut GpuDiTScratch,
    elements: usize,
) -> Result<(), BackendError> {
    if scratch.dequant_workspace_elements < elements {
        scratch.d_w_t = Some(GpuBuffer::<bf16>::alloc(elements)?);
        scratch.dequant_workspace_elements = elements;
    }
    Ok(())
}

/// bf16 elements of the dequant-workspace buffer for a block: every GEMM
/// weight is `[out, in]` with both dims in `{hidden_dim, intermediate_dim}`,
/// so the largest operand is `hidden_dim * max(hidden_dim, intermediate_dim)`
/// (4096 × 12288 = 100.7 MB bf16 at the reference class).
pub fn dequant_workspace_size(hidden_dim: usize, intermediate_dim: usize) -> usize {
    hidden_dim * hidden_dim.max(intermediate_dim)
}

/// Builds the decode tile plan for the requested cache, or `None` when the
/// cache is disabled. Layout-derived, like the prefill tile table. The decode
/// queries are the rows after the cache's GLOBAL first row: for the uncond
/// runner's unique-tail cache the effective prefix is
/// `row_offset + prefix_len` (shared rows live in the pos cache, not here),
/// so the target block still starts at the true joint-sequence boundary.
fn decode_plan_for(
    kv_cache: Option<KvCacheRequest>,
    layout: &JointLayout,
) -> Result<Option<KvDecodePlan>, DitError> {
    match kv_cache {
        None => Ok(None),
        Some(req) => {
            let prefix = req.row_offset + req.prefix_len;
            Ok(Some(build_decode_plan(
                prefix,
                layout.seq_len - prefix,
                GEMM_BAND_ROWS as usize,
                layout.seq_len,
            )?))
        }
    }
}

/// Builds the partial-prefill tile plan for the shared-prefix design (P3),
/// or `None` when the design is inactive (no shared rows). The plan covers
/// the uncond runner's band rows `[row_offset, seq_len)` — its unique
/// trailing text plus the target rows — with the tiles lifted to GLOBAL
/// joint coordinates (see [`build_partial_prefill_plan`]).
fn partial_prefill_plan_for(
    kv_cache: Option<KvCacheRequest>,
    layout: &JointLayout,
) -> Result<Option<KvDecodePlan>, DitError> {
    match kv_cache {
        None => Ok(None),
        Some(req) if req.row_offset == 0 => Ok(None),
        Some(req) => Ok(Some(build_partial_prefill_plan(
            req.row_offset,
            layout.seq_len,
            &layout.image_ids,
            GEMM_BAND_ROWS as usize,
        )?)),
    }
}

/// Free-VRAM gate margin for the KV-cache reservation: the same 0.5 GiB the
/// `kokorin-mem` load preflight carries (`PREFLIGHT_MARGIN_GIB`).
const KV_CACHE_GATE_MARGIN_BYTES: usize = 512 * 1024 * 1024;

/// Refills `[dst_offset, dst_offset + count)` of the full-sequence staging
/// K/V heads from one cache layer pair. P3 shared-prefix design: the uncond
/// runner stages its shared rows from the pos cache and its unique rows from
/// its own cache; the pos runner stages its whole prefix single-source.
/// Device backings copy D2D; host_pinned backings stream the rows back over
/// PCIe (async H2D on the same stream, so stream order keeps every read
/// behind the copy; the pinned rows were written once at capture and are
/// never mutated again).
fn refill_staging_from_kv_layer(
    d_kn: &mut GpuBuffer<bf16>,
    d_v: &mut GpuBuffer<bf16>,
    stream: Option<&HipStream>,
    step_perf: &mut StepPerf,
    layer: &KvLayerPair,
    dst_offset: usize,
    count: usize,
) -> Result<(), DitError> {
    let t_kv = Instant::now();
    match layer {
        KvLayerPair::Device {
            k: k_cache,
            v: v_cache,
        } => {
            d_kn.copy_range_from_device_async(k_cache, 0, dst_offset, count, stream)?;
            d_v.copy_range_from_device_async(v_cache, 0, dst_offset, count, stream)?;
        }
        KvLayerPair::Host {
            k: k_host,
            v: v_host,
        } => {
            let k_slice = &k_host[..count];
            let v_slice = &v_host[..count];
            d_kn.copy_range_from_host_async(k_slice, dst_offset, count, stream)?;
            d_v.copy_range_from_host_async(v_slice, dst_offset, count, stream)?;
        }
    }
    step_perf.kv_copies += 2;
    step_perf.kv_ms += t_kv.elapsed().as_secs_f64() * 1000.0;
    Ok(())
}

/// Reserves (or drops) the per-layer prefix KV cache in the scratch.
///
/// The reservation gates on free VRAM **here** — after the weights and this
/// scratch's activation buffers are already resident, which is the first
/// point where the fit is knowable. A shortfall fails loud naming the knob:
/// `runtime.use_kv_cache = true` with a bf16 residency
/// does not fit the 16 GiB card class and the only supported alternative is
/// running without the cache. On the `host_pinned` storage the per-layer
/// rows are pinned host RAM instead (gated host-side by the jobs layer
/// against MemAvailable), so only the V staging is counted here.
fn ensure_kv_cache(
    scratch: &mut GpuDiTScratch,
    request: Option<KvCacheRequest>,
    hidden_dim: usize,
    seq_len: usize,
) -> Result<(), DitError> {
    let Some(req) = request else {
        scratch.kv_cache = None;
        return Ok(());
    };
    let already = scratch.kv_cache.as_deref().is_some_and(|c| {
        c.prefix_len == req.prefix_len
            && c.layers.len() == req.num_layers
            && c.storage == req.storage
            && c.row_offset == req.row_offset
    });
    if already {
        return Ok(());
    }
    // Release a stale mismatched cache BEFORE measuring free VRAM: a warm
    // server switching prefix sizes must not be refused a fit that succeeds
    // once the old cache is dropped. The frees are async — synchronize so
    // the device-memory query below sees the released pages. Error
    // semantics are unchanged: a shortfall after this still fails loud
    // naming the knob.
    if scratch.kv_cache.take().is_some() {
        let status = unsafe { kokorin_backend::ffi::kokorin_hip_device_synchronize() };
        kokorin_backend::ffi::check_hip_status(status, "device_synchronize (kv_cache drop)")
            .map_err(DitError::BackendError)?;
    }
    let staging_bytes = seq_len * hidden_dim * std::mem::size_of::<bf16>();
    let layers = match req.storage {
        KvCacheStorage::Device => {
            let cache_bytes = kv_cache_bytes(req.num_layers, req.prefix_len, hidden_dim);
            let need_bytes = cache_bytes + staging_bytes;
            let (free_bytes, _total) = get_device_memory().map_err(DitError::BackendError)?;
            if free_bytes < need_bytes + KV_CACHE_GATE_MARGIN_BYTES {
                return Err(DitError::InvalidShape(kv_cache_vram_error(
                    need_bytes, free_bytes,
                )));
            }
            (0..req.num_layers)
                .map(|_| {
                    Ok(KvLayerPair::Device {
                        k: GpuBuffer::<bf16>::alloc(req.prefix_len * hidden_dim)?,
                        v: GpuBuffer::<bf16>::alloc(req.prefix_len * hidden_dim)?,
                    })
                })
                .collect::<Result<Vec<_>, BackendError>>()?
        }
        KvCacheStorage::HostPinned => {
            // The host gate ran at the jobs boundary; the alloc can still
            // fail loud here. A page-aligned fallback (hipHostMalloc refused,
            // e.g. RLIMIT_MEMLOCK) keeps the run correct — the rows are plain
            // host memory either way, only the async-copy behavior differs —
            // but it is announced, never silent.
            (0..req.num_layers)
                .map(|_| {
                    let k = PinnedHostBuffer::<bf16>::alloc(req.prefix_len * hidden_dim)?;
                    let v = PinnedHostBuffer::<bf16>::alloc(req.prefix_len * hidden_dim)?;
                    if !k.is_hip_pinned() || !v.is_hip_pinned() {
                        eprintln!(
                            "[kokorin] kv_cache_storage = host_pinned: hipHostMalloc refused \
                             (falling back to page-aligned host memory; async K/V refills \
                             degenerate to synchronous copies)"
                        );
                    }
                    Ok(KvLayerPair::Host { k, v })
                })
                .collect::<Result<Vec<_>, BackendError>>()?
        }
    };
    let need_bytes = layers.iter().map(KvLayerPair::vram_bytes).sum::<usize>() + staging_bytes;
    let (free_bytes, _total) = get_device_memory().map_err(DitError::BackendError)?;
    if free_bytes < need_bytes + KV_CACHE_GATE_MARGIN_BYTES {
        return Err(DitError::InvalidShape(kv_cache_vram_error(
            need_bytes, free_bytes,
        )));
    }
    let d_v_compact = GpuBuffer::<bf16>::alloc(seq_len * hidden_dim)?;
    scratch.kv_cache = Some(std::sync::Arc::new(GpuKvCache {
        storage: req.storage,
        layers,
        prefix_len: req.prefix_len,
        row_offset: req.row_offset,
        d_v_compact,
    }));
    Ok(())
}

fn upload_vector_bf16(
    values: &[bf16],
    stream: Option<&HipStream>,
) -> Result<GpuBuffer<bf16>, BackendError> {
    match stream {
        Some(s) => GpuBuffer::from_host_slice_async(values, s),
        None => GpuBuffer::from_host_slice(values),
    }
}

// ---------------------------------------------------------------------------
// Weight-space LoRA bake ("merge-then-requant")
// ---------------------------------------------------------------------------

/// `C = A @ B` banded over the output rows, the explicit-stream twin of
/// [`GpuDiTRunner::dispatch_banded_gemm`]: full-frame below the band
/// threshold, bands of [`GEMM_BAND_ROWS`] above it.
#[allow(clippy::too_many_arguments)]
fn banded_gemm_rows(
    guard: &mut DispatchGuard,
    a: &GpuBuffer<bf16>,
    b: &GpuBuffer<bf16>,
    c: &mut GpuBuffer<bf16>,
    m: u32,
    n: u32,
    k: u32,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    if m < BAND_MIN_RESOLUTION {
        let spec = TileSpec::full_frame(m, n, 1)?;
        gemm_bf16(guard, &spec, a, b, c, m, n, k, stream)
    } else {
        let mut start_row = 0u32;
        while start_row < m {
            let rows = GEMM_BAND_ROWS.min(m - start_row);
            let spec = TileSpec::banded(start_row, rows, n, 1)?;
            gemm_bf16_band(guard, &spec, a, b, c, m, n, k, start_row, rows, stream)?;
            start_row += rows;
        }
        Ok(())
    }
}

/// `y += alpha * x` banded over rows, the explicit-stream twin of
/// [`GpuDiTRunner::accumulate_scaled_banded`].
fn banded_axpy_rows(
    guard: &mut DispatchGuard,
    y: &mut GpuBuffer<bf16>,
    x: &GpuBuffer<bf16>,
    alpha: f32,
    rows: usize,
    cols: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let mut start_row = 0usize;
    while start_row < rows {
        let band_rows = (GEMM_BAND_ROWS as usize).min(rows - start_row);
        let spec = TileSpec::banded(start_row as u32, band_rows as u32, cols as u32, 1)?;
        axpy_bf16_band(
            guard, &spec, y, x, alpha, start_row, band_rows, cols, stream,
        )?;
        start_row += band_rows;
    }
    Ok(())
}

/// The seven block targets, in [`BlockLora`](crate::lora::BlockLora) field
/// order, mapped to their resident weight slot.
const BAKE_TARGETS: [(BlockWeightKind, crate::lora::LoraTarget); 7] = [
    (BlockWeightKind::AttnQ, crate::lora::LoraTarget::AttnQ),
    (BlockWeightKind::AttnK, crate::lora::LoraTarget::AttnK),
    (BlockWeightKind::AttnV, crate::lora::LoraTarget::AttnV),
    (BlockWeightKind::AttnOut, crate::lora::LoraTarget::AttnOut),
    (BlockWeightKind::MlpGate, crate::lora::LoraTarget::MlpGate),
    (BlockWeightKind::MlpProj, crate::lora::LoraTarget::MlpProj),
    (BlockWeightKind::MlpDown, crate::lora::LoraTarget::MlpDown),
];

/// Bakes one bf16-resident target weight in place. The resident buffer holds
/// the transposed weight `[in_features, out_features]` (the GEMM's B
/// operand), so each layer merges its delta as the transpose
/// `delta^T = A^T @ B^T` — a banded GEMM with `k = rank` into `staging`,
/// then a banded scaled accumulate into `w_t`. Several layers per target
/// accumulate: the GEMM overwrites `staging` each round, the axpy adds.
fn bake_bf16_target(
    guard: &mut DispatchGuard,
    w_t: &mut GpuBuffer<bf16>,
    staging: &mut GpuBuffer<bf16>,
    layers: &[crate::lora::LoraLayer],
    in_dim: usize,
    out_dim: usize,
    stream: Option<&HipStream>,
) -> Result<(), DitError> {
    for layer in layers {
        let gpu = GpuLoraLayer::from_cpu(layer, stream)?;
        banded_gemm_rows(
            guard,
            &gpu.lora_a_t,
            &gpu.lora_b_t,
            staging,
            in_dim as u32,
            out_dim as u32,
            layer.rank as u32,
            stream,
        )?;
        banded_axpy_rows(guard, w_t, staging, layer.scale(), in_dim, out_dim, stream)?;
    }
    Ok(())
}

/// Bake workspace size in elements — `hidden * max(hidden, intermediate)`,
/// sized for the largest GEMM weight of a block and reused across its targets
/// and, at the same size, across every block of one bake. The bf16 residency
/// uses it as GEMM staging (`bake_bf16_target`), the Q8 residency as the f32
/// merged matrix (`bake_q8_target`). Pure shape math, kept CPU-testable: with
/// `intermediate ≠ hidden` the attn targets sit STRICTLY below this bound,
/// which is why every merged read addresses the workspace by row offset rather
/// than as a whole buffer (`expected 4096×12288 elements, found 4096×4096` at
/// the reference class).
pub fn bake_workspace_elems(hidden_dim: usize, intermediate_dim: usize) -> usize {
    hidden_dim * hidden_dim.max(intermediate_dim)
}

/// Per-target `(in_features, out_features)` a Q8-resident bake must see, in
/// [`BAKE_TARGETS`] order, derived from the block geometry. The bake fails
/// loud when a resident weight's recorded dims diverge — a layout drift then
/// surfaces as a named attach-time error instead of a garbage-shape GEMM.
pub fn q8_bake_target_shapes(
    hidden_dim: usize,
    intermediate_dim: usize,
) -> [(BlockWeightKind, usize, usize); 7] {
    [
        (BlockWeightKind::AttnQ, hidden_dim, hidden_dim),
        (BlockWeightKind::AttnK, hidden_dim, hidden_dim),
        (BlockWeightKind::AttnV, hidden_dim, hidden_dim),
        (BlockWeightKind::AttnOut, hidden_dim, hidden_dim),
        (BlockWeightKind::MlpGate, hidden_dim, intermediate_dim),
        (BlockWeightKind::MlpProj, hidden_dim, intermediate_dim),
        (BlockWeightKind::MlpDown, intermediate_dim, hidden_dim),
    ]
}

/// Bakes one Q8-resident target weight in place, entirely on the card. The
/// raw superblock bytes hold the row-major `[out_features, in_features]`
/// weight: dequant it once into the bake workspace as f32, fold every layer's
/// `scale · B·A` into that matrix with a banded `beta = 1` GEMM (`k = rank`,
/// so no separate axpy pass), then requant the merged rows straight back into
/// the resident bytes. The convention is the CPU oracle `merge_tensor_raw`'s —
/// f32 dequant, f32 accumulate, `amax / 127` f16-scale Q8_0 pack — and
/// `requant_q8_band_offset` runs the kernel that `requant_q8_f32_cpu` is the
/// bit-identical reference for, so no D2H + H2D round trip and no host requant
/// sit on the attach path. After it, the per-step `materialize_weight` path
/// reads the merged bytes.
///
/// `expected` is the target's `(in_features, out_features)` from
/// [`q8_bake_target_shapes`] — the resident weight must match or the bake
/// fails loud. `merged` is the workspace shared across the whole bake
/// ([`bake_workspace_elems`] elements, `≥ elements()` but generally LARGER for
/// attn targets): band dispatches address it by row offset and never read past
/// `n`.
#[allow(clippy::too_many_arguments)]
fn bake_q8_target(
    guard: &mut DispatchGuard,
    w: &mut Q8Weight,
    merged: &mut GpuBuffer<f32>,
    layers: &[crate::lora::LoraLayer],
    expected: (usize, usize),
    stream: Option<&HipStream>,
) -> Result<(), DitError> {
    let in_dim = w.in_features;
    let out_dim = w.out_features;
    if (in_dim, out_dim) != expected {
        return Err(DitError::InvalidShape(format!(
            "q8 LoRA bake shape mismatch: resident weight is [{out_dim}, {in_dim}], the block \
             geometry expects [{}, {}]",
            expected.1, expected.0
        )));
    }
    let n = w.elements();
    if in_dim == 0 || !in_dim.is_multiple_of(Q8_0_BLOCK_ELEMS) {
        return Err(DitError::InvalidShape(format!(
            "q8 LoRA bake needs in_features to be a positive multiple of the Q8_0 block size \
             {Q8_0_BLOCK_ELEMS}, got {in_dim}"
        )));
    }
    if merged.len() < n {
        return Err(DitError::BackendError(BackendError::BufferSizeMismatch {
            expected: n,
            actual: merged.len(),
        }));
    }
    if n > MAX_ELEMS_PER_DISPATCH {
        return Err(DitError::BackendError(BackendError::DispatchRejected(
            format!(
                "q8 LoRA bake target of {n} elements exceeds the single-dispatch dequant bound \
             of {max}",
                max = MAX_ELEMS_PER_DISPATCH
            ),
        )));
    }
    let flat = TileSpec::banded(0, 1, n as u32, 1).map_err(DitError::BackendError)?;
    dequant_q8_0_f32(guard, &flat, &w.raw, merged, n, stream)?;
    for layer in layers {
        // Host `lora_b` is [out, rank] and `lora_a` is [rank, in] — exactly
        // the bake's operand orientations, and already f32.
        let d_b = upload_vector_f32(&layer.lora_b, stream)?;
        let d_a = upload_vector_f32(&layer.lora_a, stream)?;
        let rank = layer.rank;
        let mut start_row = 0usize;
        while start_row < out_dim {
            let rows = (GEMM_BAND_ROWS as usize).min(out_dim - start_row);
            let spec = TileSpec::banded(start_row as u32, rows as u32, in_dim as u32, 1)
                .map_err(DitError::BackendError)?;
            gemm_f32_band_offset(
                guard,
                &spec,
                &d_b,
                start_row * rank,
                &d_a,
                0,
                merged,
                start_row * in_dim,
                rows as u32,
                in_dim as u32,
                rank as u32,
                layer.scale(),
                1.0,
                stream,
            )?;
            start_row += rows;
        }
    }
    let mut start_row = 0usize;
    while start_row < out_dim {
        let rows = (GEMM_BAND_ROWS as usize).min(out_dim - start_row);
        let spec = TileSpec::banded(start_row as u32, rows as u32, in_dim as u32, 1)
            .map_err(DitError::BackendError)?;
        requant_q8_band_offset(
            guard, &spec, merged, start_row, &mut w.raw, start_row, rows, in_dim, stream,
        )?;
        start_row += rows;
    }
    Ok(())
}

/// One-time weight-space LoRA bake for resident GPU blocks
/// ("merge-then-requant"): every adapted target of every block gets
/// `W += scale * (B @ A)` merged ONCE per adapter generation, and the
/// activation-space LoRA dispatches leave the denoise loop entirely.
///
/// Both residencies are covered (see [`bake_bf16_target`] /
/// [`bake_q8_target`]). Everything launches through the guard in bands of
/// [`GEMM_BAND_ROWS`]; the scheduler yields once per block — one logical op —
/// never per band.
///
/// Called once per generation from `DitModel::set_lora` (attach-after-load
/// ordering) and from the `DitModel::load_blocks_gpu*` hooks
/// (load-after-attach, the production order — blocks are freshly uploaded
/// there, so re-baking after a reload is correct). `stats` optionally
/// collects host wall-clock bake numbers for the job layer's `[Handoff]`
/// line (plain data; no logging here — kokorin-dit has no `tracing`).
#[allow(clippy::too_many_arguments)]
pub fn bake_lora_into_gpu_blocks(
    guard: &mut DispatchGuard,
    scheduler: &mut YieldScheduler,
    blocks: &mut [GpuBlockWeights],
    lora: &crate::lora::DitLoraModel,
    hidden_dim: usize,
    stream: Option<&HipStream>,
    mut stats: Option<&mut GpuBlockLoadStats>,
) -> Result<(), DitError> {
    // One workspace for the whole bake, sized for the widest block's largest
    // GEMM weight, allocated once on the first block that needs the residency
    // it serves — instead of a fresh pair of ~100 MB device allocations per
    // block.
    let workspace_elems = blocks
        .iter()
        .map(|b| bake_workspace_elems(hidden_dim, b.intermediate_dim(hidden_dim)))
        .max()
        .unwrap_or(0);
    let mut staging_bf16: Option<GpuBuffer<bf16>> = None;
    let mut merged_f32: Option<GpuBuffer<f32>> = None;
    for block in blocks {
        let Some(block_lora) = lora.block(block.block_idx()) else {
            continue;
        };
        if block_lora.is_empty() {
            continue;
        }
        let t_bake = Instant::now();
        let inter = block.intermediate_dim(hidden_dim);
        match block {
            GpuBlockWeights::Bf16(b) => {
                if staging_bf16.is_none() {
                    staging_bf16 = Some(GpuBuffer::<bf16>::alloc(workspace_elems)?);
                }
                let staging = staging_bf16
                    .as_mut()
                    .expect("bf16 bake workspace allocated above");
                for (kind, target) in BAKE_TARGETS {
                    let layers = block_lora.get_target(target);
                    if layers.is_empty() {
                        continue;
                    }
                    let (w_t, in_dim, out_dim) = match kind {
                        BlockWeightKind::AttnQ => {
                            let out_dim = b.attn_q.len() / hidden_dim;
                            (&mut b.attn_q, hidden_dim, out_dim)
                        }
                        BlockWeightKind::AttnK => {
                            let out_dim = b.attn_k.len() / hidden_dim;
                            (&mut b.attn_k, hidden_dim, out_dim)
                        }
                        BlockWeightKind::AttnV => {
                            let out_dim = b.attn_v.len() / hidden_dim;
                            (&mut b.attn_v, hidden_dim, out_dim)
                        }
                        BlockWeightKind::AttnOut => {
                            let out_dim = b.attn_out.len() / hidden_dim;
                            (&mut b.attn_out, hidden_dim, out_dim)
                        }
                        BlockWeightKind::MlpGate => {
                            let out_dim = b.mlp_gate.len() / hidden_dim;
                            (&mut b.mlp_gate, hidden_dim, out_dim)
                        }
                        BlockWeightKind::MlpProj => {
                            let out_dim = b.mlp_proj.len() / hidden_dim;
                            (&mut b.mlp_proj, hidden_dim, out_dim)
                        }
                        BlockWeightKind::MlpDown => {
                            let in_dim = b.mlp_down.len() / hidden_dim;
                            (&mut b.mlp_down, in_dim, hidden_dim)
                        }
                    };
                    bake_bf16_target(guard, w_t, staging, layers, in_dim, out_dim, stream)?;
                }
            }
            GpuBlockWeights::Q8(b) => {
                if merged_f32.is_none() {
                    merged_f32 = Some(GpuBuffer::<f32>::alloc(workspace_elems)?);
                }
                let merged = merged_f32
                    .as_mut()
                    .expect("q8 bake workspace allocated above");
                // `BAKE_TARGETS` and the shape contract are parallel arrays
                // in the same order; zip keeps the expected dims adjacent to
                // the weight they validate.
                for ((kind, target), (shape_kind, want_in, want_out)) in BAKE_TARGETS
                    .into_iter()
                    .zip(q8_bake_target_shapes(hidden_dim, inter))
                {
                    debug_assert_eq!(kind, shape_kind, "target/shape arrays diverged");
                    let layers = block_lora.get_target(target);
                    if layers.is_empty() {
                        continue;
                    }
                    let w = match kind {
                        BlockWeightKind::AttnQ => &mut b.attn_q,
                        BlockWeightKind::AttnK => &mut b.attn_k,
                        BlockWeightKind::AttnV => &mut b.attn_v,
                        BlockWeightKind::AttnOut => &mut b.attn_out,
                        BlockWeightKind::MlpGate => &mut b.mlp_gate,
                        BlockWeightKind::MlpProj => &mut b.mlp_proj,
                        BlockWeightKind::MlpDown => &mut b.mlp_down,
                    };
                    bake_q8_target(guard, w, merged, layers, (want_in, want_out), stream)?;
                }
            }
        }
        // Block-boundary yield: one step per logical op (the baked block).
        let t_yield = Instant::now();
        let yielded = scheduler
            .step_and_yield_hip(stream)
            .map_err(DitError::BackendError)?;
        if let Some(stats) = stats.as_deref_mut() {
            stats.bake_ms += (t_bake.elapsed().as_secs_f64() * 1000.0
                - t_yield.elapsed().as_secs_f64() * 1000.0)
                .max(0.0);
            if yielded {
                // A fired yield is a pure sync barrier (no sleep), so only the
                // sync count is charged.
                stats.bake_syncs += 1;
            }
        }
    }
    Ok(())
}

/// Device-resident non-block projections, uploaded once and reused across
/// denoise steps (`img_in`, `txt_in.in_layer`, `txt_in.out_layer`, `proj_out`).
pub struct GpuProjections {
    pub d_img_in: GpuBuffer<bf16>,
    pub d_txt_in_in: GpuBuffer<bf16>,
    pub d_txt_in_out: GpuBuffer<bf16>,
    pub d_proj_out: GpuBuffer<bf16>,
    pub hidden_dim: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub context_dim: usize,
}

/// What the caller asks [`GpuDiTRunner::ensure_scratch`] to reserve for the
/// prefix KV cache (`runtime.use_kv_cache = true`). `None` disables the
/// cache entirely.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvCacheRequest {
    /// Prefix rows of the joint sequence (text + condition images).
    pub prefix_len: usize,
    /// Transformer blocks (one K/V pair per layer).
    pub num_layers: usize,
    /// Where the captured rows live (`runtime.kv_cache_storage`).
    pub storage: KvCacheStorage,
    /// First GLOBAL joint row the cache covers (P3: the uncond runner's
    /// unique tail starts after the shared prefix; 0 = the whole prefix).
    pub row_offset: usize,
}

/// One block's cached prefix `(K, V)` rows, resident in VRAM or pinned host
/// RAM (`runtime.kv_cache_storage`).
pub enum KvLayerPair {
    Device {
        k: GpuBuffer<bf16>,
        v: GpuBuffer<bf16>,
    },
    Host {
        k: PinnedHostBuffer<bf16>,
        v: PinnedHostBuffer<bf16>,
    },
}

impl KvLayerPair {
    /// Pinned host bytes held by this pair (0 on the device path).
    fn host_bytes(&self) -> usize {
        match self {
            KvLayerPair::Device { .. } => 0,
            KvLayerPair::Host { k, v } => k.byte_size() + v.byte_size(),
        }
    }

    /// Resident VRAM bytes held by this pair (0 on the host path).
    fn vram_bytes(&self) -> usize {
        match self {
            KvLayerPair::Device { k, v } => k.byte_size() + v.byte_size(),
            KvLayerPair::Host { .. } => 0,
        }
    }
}

/// Per-layer prefix K/V cache, captured once at the prefill step right
/// after the block's RoPE (`d_kn` holds K post-qk-norm + post-RoPE there,
/// `d_v` the raw V projection) and kept resident for the whole denoise
/// phase — in device buffers (`storage = device`) or pinned host RAM
/// (`storage = host_pinned`, `runtime.kv_cache_storage`). The decode steps
/// refill the prefix head of the full-sequence K/V staging buffers from
/// these rows; the values are bit-identical to the uncached recompute by
/// the `causal_condition` step-invariance, whichever backing stores them.
pub struct GpuKvCache {
    /// Where the captured rows live; every accessor branches on this.
    pub storage: KvCacheStorage,
    /// One `(K, V)` pair of `[prefix_len, hidden_dim]` bf16 rows per block.
    pub layers: Vec<KvLayerPair>,
    /// Prefix rows the buffers were sized for.
    pub prefix_len: usize,
    /// First GLOBAL joint row the buffers cover (P3 shared-prefix design):
    /// 0 for a whole-prefix cache, `shared_len` for the uncond runner's
    /// unique tail. The buffers hold `[row_offset, row_offset + prefix_len)`.
    pub row_offset: usize,
    /// Compacted V staging: the decode V GEMM writes the target rows here
    /// and a range copy scatters them into the tail of the full-sequence V
    /// buffer — never a same-buffer overlapping copy (the prefix can be
    /// shorter than the target on text-only jobs).
    pub d_v_compact: GpuBuffer<bf16>,
}

impl GpuKvCache {
    /// Resident VRAM bytes of the cache (device pairs only) + the V staging
    /// buffer. On the `host_pinned` backing only the staging is device-side.
    pub fn vram_bytes(&self, hidden_dim: usize, seq_len: usize) -> usize {
        let staging = seq_len * hidden_dim * std::mem::size_of::<bf16>();
        self.layers
            .iter()
            .map(KvLayerPair::vram_bytes)
            .sum::<usize>()
            + staging
    }

    /// Pinned host RAM bytes of the cache (host pairs only; 0 on the device
    /// backing). The jobs layer gates this against MemAvailable instead of
    /// the VRAM ledger.
    pub fn host_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(KvLayerPair::host_bytes)
            .sum::<usize>()
    }
}

/// Pre-allocated reusable GPU scratch buffers for DiT transformer block execution.
/// Eliminates repeated hipMalloc/hipFree operations during inference.
pub struct GpuDiTScratch {
    pub d_normed: GpuBuffer<bf16>,
    pub d_mod_in: GpuBuffer<bf16>,
    pub d_q: GpuBuffer<bf16>,
    pub d_k: GpuBuffer<bf16>,
    pub d_v: GpuBuffer<bf16>,
    /// Post-QK-RMSNorm copies used by RoPE/attention.
    pub d_qn: GpuBuffer<bf16>,
    pub d_kn: GpuBuffer<bf16>,
    pub d_ctx: GpuBuffer<bf16>,
    pub d_attn_out: GpuBuffer<bf16>,
    pub d_gate: GpuBuffer<bf16>,
    pub d_up: GpuBuffer<bf16>,
    pub d_hidden: GpuBuffer<bf16>,
    pub d_down: GpuBuffer<bf16>,
    /// `[seq_len, head_dim / 2]` fp32 RoPE tables.
    pub d_cos: GpuBuffer<f32>,
    pub d_sin: GpuBuffer<f32>,
    /// Two-row modulation vectors `[row0, row1]`, `[2 * hidden_dim]` bf16 each.
    pub d_scale_attn: GpuBuffer<bf16>,
    pub d_gate_attn: GpuBuffer<bf16>,
    pub d_scale_mlp: GpuBuffer<bf16>,
    pub d_gate_mlp: GpuBuffer<bf16>,
    /// Joint-sequence mask metadata.
    pub d_image_ids: GpuBuffer<i32>,
    pub d_key_valid: GpuBuffer<u8>,
    /// Device-resident flash-attention `AttnTileRange` table (16 B/tile),
    /// rebuilt only when the joint layout changes (see `attn_fingerprint`).
    pub d_attn_tiles: GpuBuffer<u8>,
    /// Host-side band index slicing `d_attn_tiles`; one entry per kernel
    /// launch unit (rows < 128).
    pub attn_bands: Vec<AttnBand>,
    /// Materialised-attention scratch: `S = Q·Kᵀ` scores per band, reused as
    /// `P` in place by the softmax (heads × band rows × width bf16, ~32.6 MB
    /// at the reference class).
    pub d_attn_s: GpuBuffer<bf16>,
    /// Materialised-attention Kᵀ staging buffer `(heads, head_dim, tokens)`,
    /// re-transposed once per transformer block (~32.9 MB).
    pub d_attn_kt: GpuBuffer<bf16>,
    /// Q8_0 dequant-on-demand workspace (`memory.dit_weight_residency = "q8"`
    /// only): the transposed `[in, out]` GEMM operand, sized for the block's
    /// largest matrix. The fused dequant+transpose kernel writes it directly
    /// (no linear staging buffer); every GEMM materializes its weight here
    /// and the next GEMM overwrites it in stream order, so one fixed buffer
    /// serves all 7 weights × 32 blocks with no per-step hipMalloc/hipFree.
    pub d_w_t: Option<GpuBuffer<bf16>>,
    /// bf16 elements each workspace buffer currently holds; `0` = no
    /// workspace (bf16-resident weights never need one).
    pub dequant_workspace_elements: usize,
    /// Fingerprint of the joint layout the tile table was built for.
    pub attn_fingerprint: u64,
    /// Prefix KV cache (`runtime.use_kv_cache = true` only): per-layer K/V
    /// rows captured at the prefill step, plus the compacted V staging.
    /// `None` when the cache is disabled or not yet reserved. Held behind an
    /// `Arc` so the uncond runner reads the pos runner's shared-prefix rows
    /// without double-storing them (P3); capture writes go through
    /// `Arc::get_mut`, which succeeds exactly when ownership is unique.
    pub kv_cache: Option<std::sync::Arc<GpuKvCache>>,
    /// Rebased decode tile table bytes (device) — the target-row tiles with
    /// compacted `q_start` and the GLOBAL key bound (see
    /// `crate::kv_cache::build_decode_plan`). Rebuilt with the decode plan.
    pub d_attn_tiles_dec: Option<GpuBuffer<u8>>,
    /// Decode band index slicing `d_attn_tiles_dec` (bands over the target
    /// rows only, compacted start rows).
    pub decode_bands: Vec<AttnBand>,
    /// Fingerprint + prefix the decode plan was built for.
    pub decode_fingerprint: u64,
    pub decode_prefix: usize,
    /// Partial-prefill tile table bytes (device) — P3 shared-prefix design:
    /// the tiles over the uncond runner's band rows `[shared_len, seq_len)`,
    /// with `q_start`/`u_hi` lifted into GLOBAL joint coordinates (the
    /// softmax causal predicate looks rows up globally) while the bands keep
    /// compacted start rows (see `crate::kv_cache::build_partial_prefill_plan`).
    /// Rebuilt with the partial-prefill plan; `None` when the shared-prefix
    /// design is inactive for this step.
    pub d_attn_tiles_pp: Option<GpuBuffer<u8>>,
    /// Partial-prefill band index slicing `d_attn_tiles_pp`.
    pub pp_bands: Vec<AttnBand>,
    /// Fingerprint + shared length the partial-prefill plan was built for.
    pub pp_fingerprint: u64,
    pub pp_shared_len: usize,
    pub capacity_tokens: usize,
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub intermediate_dim: usize,
    /// Fingerprint of the RoPE tables currently uploaded to `d_cos`/`d_sin`;
    /// a matching fingerprint means the tables can stay untouched.
    pub rope_fingerprint: u64,
}

/// GPU execution runner enforcing Ring-Safety (`TileSpec` + `DispatchGuard`) and cooperative yielding (`YieldScheduler`).
pub struct GpuDiTRunner {
    pub guard: DispatchGuard,
    pub scheduler: YieldScheduler,
    pub stream: Option<HipStream>,
    pub scratch: Option<GpuDiTScratch>,
    pub projections: Option<GpuProjections>,
    /// Invariant-step fingerprint of the current denoise job (see `step_fingerprint`).
    /// `0` means "nothing cached yet".
    pub job_fingerprint: u64,
    /// Cached `txt_in` output for the current job, reused across steps.
    pub txt_cache: Option<TxtProjectionCache>,
    /// Prefix KV cache requested for this runner (`runtime.use_kv_cache`).
    /// `false` (the default) runs the uncached full-sequence path everywhere.
    pub kv_cache_enabled: bool,
    /// P3 shared-prefix source: the positive runner's whole-prefix cache,
    /// read read-only by the uncond runner's decode so the reference-image
    /// rows are not captured twice under CFG. `None` = independent capture.
    pub kv_shared: Option<std::sync::Arc<GpuKvCache>>,
    /// First GLOBAL joint row of this runner's shared prefix (P3): the pos
    /// runner keeps 0 (whole prefix), the uncond runner carries the shared
    /// row count so its unique tail cache starts after the shared rows.
    /// `0` with no `kv_shared` = the uncached/independent path.
    pub shared_len: usize,
    /// Job fingerprint whose prefix K/V rows are captured in the scratch
    /// cache. `0` = nothing captured yet — the next step is a PREFILL; a
    /// matching fingerprint makes the next step a DECODE step.
    pub kv_capture_fingerprint: u64,
    /// Stage timing collection (off by default; enabling costs stream syncs).
    pub timing_enabled: bool,
    pub timing: DiTStageTiming,
    timing_start: Instant,
    /// Sync-free wall-clock breakdown of the last step (reset per step; see
    /// [`StepPerf`]).
    pub step_perf: StepPerf,
}

impl Default for GpuDiTRunner {
    fn default() -> Self {
        Self::new(None)
    }
}

impl GpuDiTRunner {
    pub fn new(stream: Option<HipStream>) -> Self {
        Self::with_yield_every(stream, kokorin_backend::yield_sched::DEFAULT_YIELD_EVERY)
    }

    pub fn with_yield_every(stream: Option<HipStream>, yield_every: u32) -> Self {
        Self {
            guard: DispatchGuard::new(),
            scheduler: YieldScheduler::new(yield_every),
            stream,
            scratch: None,
            projections: None,
            job_fingerprint: 0,
            txt_cache: None,
            kv_cache_enabled: false,
            kv_shared: None,
            shared_len: 0,
            kv_capture_fingerprint: 0,
            timing_enabled: false,
            timing: DiTStageTiming::default(),
            timing_start: Instant::now(),
            step_perf: StepPerf::default(),
        }
    }

    /// Turns per-stage GPU timing on or off. Enabling resets the accumulator.
    pub fn set_timing_enabled(&mut self, enabled: bool) {
        self.timing_enabled = enabled;
        self.timing = DiTStageTiming::default();
        self.timing_start = Instant::now();
    }

    /// Accumulated stage timings for the steps measured so far.
    pub fn timing(&self) -> DiTStageTiming {
        self.timing
    }

    /// Closes the current timing window and charges it to `stage`. No-op when
    /// timing is disabled, so production steps pay nothing for it.
    pub fn mark(&mut self, stage: DiTStage) -> Result<(), BackendError> {
        if !self.timing_enabled {
            return Ok(());
        }
        if let Some(s) = self.stream.as_ref() {
            s.synchronize()?;
        } else {
            let status = unsafe { kokorin_backend::ffi::kokorin_hip_device_synchronize() };
            kokorin_backend::ffi::check_hip_status(status, "kokorin_hip_device_synchronize")?;
        }
        let elapsed = self.timing_start.elapsed().as_secs_f64() * 1000.0;
        self.timing.add(stage, elapsed);
        self.timing.launches = self.guard.dispatch_count();
        self.timing_start = Instant::now();
        Ok(())
    }

    pub fn set_yield_every(&mut self, yield_every: u32) {
        self.scheduler.yield_every = yield_every;
    }

    /// Charges one completed `step_and_yield_hip` call to the step-perf
    /// accumulator. A fired yield is a pure synchronize barrier — the former
    /// fixed sleep was removed for raw GPU measurement — so the whole measured
    /// wall is charged to `yield_sync_ms`. A call that did not fire costs
    /// nothing. Host-only bookkeeping — no extra syncs, no behavior change.
    pub fn note_yield(&mut self, wall: std::time::Duration, yielded: bool) {
        if !yielded {
            return;
        }
        self.step_perf.yields += 1;
        self.step_perf.yield_sync_ms += wall.as_secs_f64() * 1000.0;
    }

    /// Explicitly synchronizes the stream or device and cleans up GPU resources.
    pub fn drop_device(&mut self) -> Result<(), BackendError> {
        self.scratch = None;
        self.projections = None;
        self.txt_cache = None;
        self.job_fingerprint = 0;
        self.kv_shared = None;
        self.shared_len = 0;
        self.kv_capture_fingerprint = 0;
        if let Some(s) = &self.stream {
            let _ = s.synchronize();
        } else {
            unsafe {
                let _ = kokorin_backend::ffi::kokorin_hip_device_synchronize();
            }
        }
        Ok(())
    }

    pub fn new_with_yield_every(yield_every: u32, stream: Option<HipStream>) -> Self {
        Self::with_yield_every(stream, yield_every)
    }

    /// Uploads the non-block projections once and keeps them resident.
    pub fn ensure_projections(
        &mut self,
        weights: &DitWeights,
        config: &DitConfig,
    ) -> Result<(), DitError> {
        let stream = self.stream.as_ref();
        let reusable = self.projections.as_ref().is_some_and(|p| {
            p.hidden_dim == config.hidden_dim
                && p.in_channels == config.in_channels
                && p.out_channels == config.out_channels
                && p.context_dim == config.context_dim
        });
        if reusable {
            return Ok(());
        }

        let d_img_in = upload_matrix_transposed(
            &weights.img_in,
            config.in_channels,
            config.hidden_dim,
            stream,
        )?;
        let d_txt_in_in = upload_matrix_transposed(
            &weights.txt_in_in,
            config.context_dim,
            config.hidden_dim,
            stream,
        )?;
        let d_txt_in_out = upload_matrix_transposed(
            &weights.txt_in_out,
            config.hidden_dim,
            config.hidden_dim,
            stream,
        )?;
        let d_proj_out = upload_matrix_transposed(
            &weights.proj_out,
            config.hidden_dim,
            config.out_channels,
            stream,
        )?;

        self.projections = Some(GpuProjections {
            d_img_in,
            d_txt_in_in,
            d_txt_in_out,
            d_proj_out,
            hidden_dim: config.hidden_dim,
            in_channels: config.in_channels,
            out_channels: config.out_channels,
            context_dim: config.context_dim,
        });
        Ok(())
    }

    /// Applies LoRA layers on GPU in ACTIVATION space: for each layer,
    /// `H = d_in @ A^T`, `Y_lora = H @ B^T`, `d_out += scale * Y_lora`.
    ///
    /// # Test-only parity reference
    ///
    /// `#[doc(hidden)]` and intentionally NOT called from any production
    /// path: production merged the LoRA delta into the weights once per
    /// adapter generation instead ([`bake_lora_into_gpu_blocks`], hooked at
    /// `DitModel::set_lora` / `DitModel::load_blocks_gpu*`), because running
    /// this per target per block per denoise step cost ~21,500 guarded host
    /// launches per step (7 targets × 3 ops × bands × blocks) and roughly
    /// halved step throughput. It stays as the executable oracle the bake
    /// parity tests compare against.
    #[doc(hidden)]
    pub fn apply_lora_layers_gpu(
        &mut self,
        layers: &[GpuLoraLayer],
        d_in: &GpuBuffer<bf16>,
        d_out: &mut GpuBuffer<bf16>,
        num_tokens: u32,
        d_lora_mid: &mut GpuBuffer<bf16>,
        d_lora_out: &mut GpuBuffer<bf16>,
    ) -> Result<(), DitError> {
        for layer in layers {
            let in_dim = layer.in_features as u32;
            let out_dim = layer.out_features as u32;
            let rank = layer.rank as u32;

            self.dispatch_banded_gemm(d_in, &layer.lora_a_t, d_lora_mid, num_tokens, rank, in_dim)?;
            self.dispatch_banded_gemm(
                d_lora_mid,
                &layer.lora_b_t,
                d_lora_out,
                num_tokens,
                out_dim,
                rank,
            )?;
            self.accumulate_scaled_banded(d_out, d_lora_out, layer.scale, num_tokens, out_dim)
                .map_err(DitError::BackendError)?;
        }
        Ok(())
    }

    /// Dispatches matrix multiplication under ring-safety rules:
    /// If rows `m >= 128`, strictly breaks `m` into bands of `GEMM_BAND_ROWS`
    /// (127) rows, the largest band the `TileSpec` guard accepts.
    pub fn dispatch_banded_gemm(
        &mut self,
        a: &GpuBuffer<bf16>,
        b: &GpuBuffer<bf16>,
        c: &mut GpuBuffer<bf16>,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), BackendError> {
        let stream = self.stream.as_ref();
        if m < BAND_MIN_RESOLUTION {
            let spec = TileSpec::full_frame(m, n, 1)?;
            gemm_bf16(&mut self.guard, &spec, a, b, c, m, n, k, stream)?;
        } else {
            // Decompose into bands of `GEMM_BAND_ROWS` (< BAND_MIN_RESOLUTION=128)
            // and carry the COMPLETE bands in ONE strided-batched host launch
            // (the guard validates the per-band TileSpec, the host call stays
            // O(1) per logical GEMM — never per band).
            // The hipBLASLt batched plan can reject a shape (no library, no
            // algo, dispatch failure) — fall back to the per-band loop, which
            // serves every band through the library or the SIMT kernel.
            let full_bands = m / GEMM_BAND_ROWS;
            let tail_rows = m % GEMM_BAND_ROWS;
            let mut batched = false;
            if full_bands > 0 {
                let spec = TileSpec::banded(0, GEMM_BAND_ROWS, n, 1)?;
                batched = gemm_bf16_band_batched(
                    &mut self.guard,
                    &spec,
                    a,
                    b,
                    c,
                    m,
                    n,
                    k,
                    GEMM_BAND_ROWS,
                    full_bands,
                    stream,
                )?;
            }
            if !batched {
                let band_height = GEMM_BAND_ROWS;
                let mut start_row = 0u32;
                while start_row < full_bands * band_height {
                    // Step-perf counter (host-only): the batched launch was
                    // refused, so every band here is its own host launch —
                    // an "on-off GPU" signature for the job layer.
                    self.step_perf.gemm_fallback_bands += 1;
                    let spec = TileSpec::banded(start_row, band_height, n, 1)?;
                    gemm_bf16_band(
                        &mut self.guard,
                        &spec,
                        a,
                        b,
                        c,
                        m,
                        n,
                        k,
                        start_row,
                        band_height,
                        stream,
                    )?;
                    start_row += band_height;
                }
            }
            // The ragged tail band never fits the uniform batch stride.
            if tail_rows > 0 {
                let start_row = full_bands * GEMM_BAND_ROWS;
                let spec = TileSpec::banded(start_row, tail_rows, n, 1)?;
                gemm_bf16_band(
                    &mut self.guard,
                    &spec,
                    a,
                    b,
                    c,
                    m,
                    n,
                    k,
                    start_row,
                    tail_rows,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// In-place accumulation of scaled buffer: `y += alpha * x`, decomposed
    /// into bands of `GEMM_BAND_ROWS` (< 128) under ring-safety rules.
    pub fn accumulate_scaled_banded(
        &mut self,
        y: &mut GpuBuffer<bf16>,
        x: &GpuBuffer<bf16>,
        alpha: f32,
        m: u32,
        cols: u32,
    ) -> Result<(), BackendError> {
        let stream = self.stream.as_ref();
        let band_height = GEMM_BAND_ROWS;
        let mut start_row = 0usize;
        let m_usize = m as usize;
        let cols_usize = cols as usize;
        while start_row < m_usize {
            let rows = (band_height as usize).min(m_usize - start_row);
            let spec = TileSpec::banded(start_row as u32, rows as u32, cols, 1)?;
            kokorin_backend::axpy_bf16_band(
                &mut self.guard,
                &spec,
                y,
                x,
                alpha,
                start_row,
                rows,
                cols_usize,
                stream,
            )?;
            start_row += rows;
        }
        Ok(())
    }

    /// Ensures persistent GPU scratch buffers are allocated and up to date for the given dimensions.
    ///
    /// `dequant_workspace_elements` reserves the Q8-residency dequant
    /// workspace (0 = bf16 residency, no workspace). `kv_cache` reserves the
    /// prefix KV cache (`runtime.use_kv_cache = true`); the reservation
    /// fails loud naming the knob when free VRAM cannot cover it —
    /// the fit is only knowable here, after the weights and the
    /// step scratch are sized, which is exactly the "load/preflight time"
    /// contract of the knob.
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_scratch(
        &mut self,
        num_tokens: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_heads: usize,
        rope: &RopeTables,
        layout: &JointLayout,
        mod_params: &ModulationParams,
        dequant_workspace_elements: usize,
        kv_cache: Option<KvCacheRequest>,
    ) -> Result<&mut GpuDiTScratch, DitError> {
        let stream = self.stream.as_ref();
        let needs_realloc = match &self.scratch {
            Some(s) => {
                s.capacity_tokens < num_tokens
                    || s.hidden_dim != hidden_dim
                    || s.intermediate_dim != intermediate_dim
                    || s.num_heads != num_heads
                    || s.dequant_workspace_elements < dequant_workspace_elements
                    || kv_cache.is_some()
                        && (s.kv_cache.is_none()
                            || !s.kv_cache.as_deref().is_some_and(|c| {
                                let r = kv_cache.as_ref().unwrap();
                                c.prefix_len == r.prefix_len
                                    && c.layers.len() == r.num_layers
                                    && c.storage == r.storage
                                    && c.row_offset == r.row_offset
                            }))
            }
            None => true,
        };

        if needs_realloc {
            let d_normed = GpuBuffer::<bf16>::alloc(num_tokens * hidden_dim)?;
            let d_mod_in = GpuBuffer::<bf16>::alloc(num_tokens * hidden_dim)?;
            let d_q = GpuBuffer::<bf16>::alloc(num_tokens * hidden_dim)?;
            let d_k = GpuBuffer::<bf16>::alloc(num_tokens * hidden_dim)?;
            let d_v = GpuBuffer::<bf16>::alloc(num_tokens * hidden_dim)?;
            let d_qn = GpuBuffer::<bf16>::alloc(num_tokens * hidden_dim)?;
            let d_kn = GpuBuffer::<bf16>::alloc(num_tokens * hidden_dim)?;
            let d_ctx = GpuBuffer::<bf16>::alloc(num_tokens * hidden_dim)?;
            let d_attn_out = GpuBuffer::<bf16>::alloc(num_tokens * hidden_dim)?;

            let d_gate = GpuBuffer::<bf16>::alloc(num_tokens * intermediate_dim)?;
            let d_up = GpuBuffer::<bf16>::alloc(num_tokens * intermediate_dim)?;
            let d_hidden = GpuBuffer::<bf16>::alloc(num_tokens * intermediate_dim)?;
            let d_down = GpuBuffer::<bf16>::alloc(num_tokens * hidden_dim)?;

            let d_cos = upload_vector_f32(&rope.cos, stream)?;
            let d_sin = upload_vector_f32(&rope.sin, stream)?;
            let rope_uploaded = self.job_fingerprint;

            let upload_bf16 = |values: &[f32]| -> Result<GpuBuffer<bf16>, BackendError> {
                let bf16_vals = cast_slice_bf16(values);
                match stream {
                    Some(s) => GpuBuffer::from_host_slice_async(&bf16_vals, s),
                    None => GpuBuffer::from_host_slice(&bf16_vals),
                }
            };
            let d_scale_attn = upload_bf16(&mod_params.scale_attn)?;
            let d_gate_attn = upload_bf16(&mod_params.gate_attn)?;
            let d_scale_mlp = upload_bf16(&mod_params.scale_mlp)?;
            let d_gate_mlp = upload_bf16(&mod_params.gate_mlp)?;

            let d_image_ids = match stream {
                Some(s) => GpuBuffer::from_host_slice_async(&layout.image_ids, s)?,
                None => GpuBuffer::from_host_slice(&layout.image_ids)?,
            };
            let key_valid_bytes: Vec<u8> = layout
                .key_valid
                .as_deref()
                .map(|mask| mask.iter().map(|&v| u8::from(v)).collect())
                .unwrap_or_else(|| vec![1u8; num_tokens]);
            let d_key_valid = match stream {
                Some(s) => GpuBuffer::from_host_slice_async(&key_valid_bytes, s)?,
                None => GpuBuffer::from_host_slice(&key_valid_bytes)?,
            };
            let plan = build_attn_tiles(&layout.image_ids, GEMM_BAND_ROWS as usize, ATTN_BQ);
            let tile_bytes = tile_plan_bytes(&plan);
            let d_attn_tiles = match stream {
                Some(s) => GpuBuffer::from_host_slice_async(&tile_bytes, s)?,
                None => GpuBuffer::from_host_slice(&tile_bytes)?,
            };
            // Materialised-attention scratch: S/P sized for the widest
            // band at this capacity, Kᵀ full-sequence. ~65 MB at the
            // reference class against the ~2.1 GiB scratch headroom.
            let band_rows = GEMM_BAND_ROWS as usize;
            let d_attn_s =
                GpuBuffer::<bf16>::alloc(num_heads * band_rows.min(num_tokens) * num_tokens)?;
            let d_attn_kt = GpuBuffer::<bf16>::alloc(num_tokens * hidden_dim)?;

            let d_w_t = if dequant_workspace_elements > 0 {
                Some(GpuBuffer::<bf16>::alloc(dequant_workspace_elements)?)
            } else {
                None
            };

            // The decode tile plan is layout-derived like the prefill table:
            // target rows only, compacted start rows, global key bound.
            let decode_plan = decode_plan_for(kv_cache, layout)?;
            let d_attn_tiles_dec = match &decode_plan {
                Some(plan) => {
                    let bytes = decode_plan_bytes(plan);
                    Some(match stream {
                        Some(st) => GpuBuffer::from_host_slice_async(&bytes, st)?,
                        None => GpuBuffer::from_host_slice(&bytes)?,
                    })
                }
                None => None,
            };
            // P3 shared-prefix design: the partial-prefill tile plan covers
            // the uncond runner's band rows (unique trailing text + target),
            // tiles lifted to GLOBAL joint coordinates, bands compacted.
            let pp_plan = partial_prefill_plan_for(kv_cache, layout)?;
            let d_attn_tiles_pp = match &pp_plan {
                Some(plan) => {
                    let bytes = decode_plan_bytes(plan);
                    Some(match stream {
                        Some(st) => GpuBuffer::from_host_slice_async(&bytes, st)?,
                        None => GpuBuffer::from_host_slice(&bytes)?,
                    })
                }
                None => None,
            };

            self.scratch = Some(GpuDiTScratch {
                d_normed,
                d_mod_in,
                d_q,
                d_k,
                d_v,
                d_qn,
                d_kn,
                d_ctx,
                d_attn_out,
                d_gate,
                d_up,
                d_hidden,
                d_down,
                d_cos,
                d_sin,
                d_scale_attn,
                d_gate_attn,
                d_scale_mlp,
                d_gate_mlp,
                d_image_ids,
                d_key_valid,
                d_attn_tiles,
                d_attn_s,
                d_attn_kt,
                d_w_t,
                dequant_workspace_elements,
                attn_bands: plan.bands,
                attn_fingerprint: self.job_fingerprint,
                kv_cache: None,
                d_attn_tiles_dec,
                decode_bands: decode_plan.map(|p| p.bands).unwrap_or_default(),
                decode_fingerprint: self.job_fingerprint,
                decode_prefix: kv_cache.map(|r| r.prefix_len).unwrap_or(0),
                d_attn_tiles_pp,
                pp_bands: pp_plan.map(|p| p.bands).unwrap_or_default(),
                pp_fingerprint: self.job_fingerprint,
                pp_shared_len: kv_cache.map(|r| r.row_offset).unwrap_or(0),
                capacity_tokens: num_tokens,
                hidden_dim,
                num_heads,
                intermediate_dim,
                rope_fingerprint: rope_uploaded,
            });
            // The cache reservation gates on free VRAM with the weights and
            // the activation buffers of THIS scratch already allocated.
            ensure_kv_cache(
                self.scratch.as_mut().unwrap(),
                kv_cache,
                hidden_dim,
                num_tokens,
            )?;
        } else {
            let s = self.scratch.as_mut().unwrap();
            // A step that first needs the dequant workspace (residency switch
            // or a bigger model) reserves it in place instead of reallocating
            // every activation buffer.
            if s.dequant_workspace_elements < dequant_workspace_elements {
                ensure_dequant_workspace(s, dequant_workspace_elements)?;
            }
            // The RoPE tables only change when the joint layout changes, so a
            // step of the same job leaves them resident.
            if s.rope_fingerprint != self.job_fingerprint
                || s.attn_fingerprint != self.job_fingerprint
            {
                s.d_cos.copy_from_host(&rope.cos)?;
                s.d_sin.copy_from_host(&rope.sin)?;
                s.rope_fingerprint = self.job_fingerprint;
                // The flash tile table is layout-derived too: rebuild and
                // re-upload whenever the joint layout changes.
                let plan = build_attn_tiles(&layout.image_ids, GEMM_BAND_ROWS as usize, ATTN_BQ);
                s.d_attn_tiles = match stream {
                    Some(st) => GpuBuffer::from_host_slice_async(&tile_plan_bytes(&plan), st)?,
                    None => GpuBuffer::from_host_slice(&tile_plan_bytes(&plan))?,
                };
                s.attn_bands = plan.bands;
                s.attn_fingerprint = self.job_fingerprint;
            }
            s.d_scale_attn
                .copy_from_host(&cast_slice_bf16(&mod_params.scale_attn))?;
            s.d_gate_attn
                .copy_from_host(&cast_slice_bf16(&mod_params.gate_attn))?;
            s.d_scale_mlp
                .copy_from_host(&cast_slice_bf16(&mod_params.scale_mlp))?;
            s.d_gate_mlp
                .copy_from_host(&cast_slice_bf16(&mod_params.gate_mlp))?;
            s.d_image_ids.copy_from_host(&layout.image_ids)?;
            let key_valid_bytes: Vec<u8> = layout
                .key_valid
                .as_deref()
                .map(|mask| mask.iter().map(|&v| u8::from(v)).collect())
                .unwrap_or_else(|| vec![1u8; layout.seq_len]);
            s.d_key_valid.copy_from_host(&key_valid_bytes)?;
            // The decode tile plan is layout-derived too: rebuild whenever
            // the job or the prefix changed, and upload the rebased table.
            let want_prefix = kv_cache.map(|r| r.prefix_len).unwrap_or(0);
            if s.decode_fingerprint != self.job_fingerprint
                || s.decode_prefix != want_prefix
                || (kv_cache.is_some() && s.d_attn_tiles_dec.is_none())
            {
                let decode_plan = decode_plan_for(kv_cache, layout)?;
                match decode_plan {
                    Some(plan) => {
                        let bytes = decode_plan_bytes(&plan);
                        s.d_attn_tiles_dec = Some(match stream {
                            Some(st) => GpuBuffer::from_host_slice_async(&bytes, st)?,
                            None => GpuBuffer::from_host_slice(&bytes)?,
                        });
                        s.decode_bands = plan.bands;
                    }
                    None => {
                        s.d_attn_tiles_dec = None;
                        s.decode_bands = Vec::new();
                    }
                }
                s.decode_fingerprint = self.job_fingerprint;
                s.decode_prefix = want_prefix;
            }
            // P3 shared-prefix design: rebuild the partial-prefill table when
            // the job or the shared length changed (the table is only needed
            // when the design is active, i.e. shared rows > 0).
            let want_shared = kv_cache.map(|r| r.row_offset).unwrap_or(0);
            if s.pp_fingerprint != self.job_fingerprint
                || s.pp_shared_len != want_shared
                || (want_shared > 0 && s.d_attn_tiles_pp.is_none())
            {
                let pp_plan = partial_prefill_plan_for(kv_cache, layout)?;
                match pp_plan {
                    Some(plan) => {
                        let bytes = decode_plan_bytes(&plan);
                        s.d_attn_tiles_pp = Some(match stream {
                            Some(st) => GpuBuffer::from_host_slice_async(&bytes, st)?,
                            None => GpuBuffer::from_host_slice(&bytes)?,
                        });
                        s.pp_bands = plan.bands;
                    }
                    None => {
                        s.d_attn_tiles_pp = None;
                        s.pp_bands = Vec::new();
                    }
                }
                s.pp_fingerprint = self.job_fingerprint;
                s.pp_shared_len = want_shared;
            }
            ensure_kv_cache(s, kv_cache, hidden_dim, num_tokens)?;
        }

        Ok(self.scratch.as_mut().unwrap())
    }

    /// Pre-allocates and uploads the invariant scratch buffers ONCE per step for all blocks.
    ///
    /// `kv_cache` reserves the prefix KV cache (`runtime.use_kv_cache`);
    /// `None` keeps the uncached path.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_step_scratch(
        &mut self,
        num_tokens: usize,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_heads: usize,
        rope: &RopeTables,
        layout: &JointLayout,
        mod_params: &ModulationParams,
        dequant_workspace_elements: usize,
        kv_cache: Option<KvCacheRequest>,
    ) -> Result<&mut GpuDiTScratch, DitError> {
        self.ensure_scratch(
            num_tokens,
            hidden_dim,
            intermediate_dim,
            num_heads,
            rope,
            layout,
            mod_params,
            dequant_workspace_elements,
            kv_cache,
        )
    }

    /// Forward pass through one GPU block executing 100% on GPU with ZERO PCIe bounce.
    ///
    /// `block` is residency-polymorphic: a bf16-resident block reads its
    /// weights directly; a Q8-resident block materializes each weight into
    /// the scratch dequant workspace right before its GEMM (same kernels the
    /// load path used, overwritten in stream order afterwards).
    ///
    /// LoRA is weight-space: an attached adapter was baked into the block's
    /// resident weights once at attach/load time (`bake_lora_into_gpu_blocks`),
    /// so the hot loop runs plain GEMMs and no activation-space LoRA remains.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block_gpu(
        &mut self,
        block: &GpuBlockWeights,
        d_x: &mut GpuBuffer<bf16>,
        mod_params: &ModulationParams,
        rope: &RopeTables,
        layout: &JointLayout,
        hidden_dim: usize,
        num_heads: usize,
    ) -> Result<(), DitError> {
        let num_tokens = d_x.len() / hidden_dim;
        if num_tokens != layout.seq_len {
            return Err(DitError::InvalidShape(format!(
                "device sequence holds {num_tokens} tokens but the layout describes {}",
                layout.seq_len
            )));
        }
        let intermediate_dim = block.intermediate_dim(hidden_dim);
        let head_dim = hidden_dim / num_heads;
        if rope.half_dim * 2 != head_dim {
            return Err(DitError::InvalidShape(format!(
                "rope half_dim {} must equal head_dim / 2 {}",
                rope.half_dim,
                head_dim / 2
            )));
        }

        if self.scratch.is_none() {
            self.ensure_scratch(
                num_tokens,
                hidden_dim,
                intermediate_dim,
                num_heads,
                rope,
                layout,
                mod_params,
                block.max_weight_elements(),
                None,
            )?;
        } else {
            // `ensure_scratch` reserved the workspace for this residency at
            // step start; this covers direct per-block calls.
            let want = block.max_weight_elements();
            let have = self
                .scratch
                .as_ref()
                .map(|s| s.dequant_workspace_elements)
                .unwrap_or(0);
            if have < want {
                let mut scratch = self.scratch.take().unwrap();
                ensure_dequant_workspace(&mut scratch, want)?;
                self.scratch = Some(scratch);
            }
        }
        let mut scratch = self.scratch.take().unwrap();
        let split = layout.prefix_len;

        // 1. img_norm1: affine-free LayerNorm on GPU.
        layernorm_bf16(
            d_x,
            &mut scratch.d_normed,
            num_tokens,
            hidden_dim,
            DIT_EPS,
            self.stream.as_ref(),
        )?;

        // 2. Row-selected attention modulation: normed * (1 + scale_row).
        modulation_rows_bf16(
            &scratch.d_normed,
            &scratch.d_scale_attn,
            &mut scratch.d_mod_in,
            num_tokens,
            hidden_dim,
            split,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::Norms)?;

        // 3. Banded Q, K, V GEMMs on GPU (Q8-resident weights are materialized
        //    into the dequant workspace right before their GEMM).
        let m = num_tokens as u32;
        let k = hidden_dim as u32;
        let n = hidden_dim as u32;

        let t_mat = Instant::now();
        let w_q = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::AttnQ),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(&scratch.d_mod_in, w_q, &mut scratch.d_q, m, n, k)?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        let t_mat = Instant::now();
        let w_k = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::AttnK),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(&scratch.d_mod_in, w_k, &mut scratch.d_k, m, n, k)?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        let t_mat = Instant::now();
        let w_v = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::AttnV),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(&scratch.d_mod_in, w_v, &mut scratch.d_v, m, n, k)?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        self.mark(DiTStage::Qkv)?;

        // 4. Per-head QK RMSNorm into the rotation buffers, then adjacent-pair RoPE.
        rmsnorm_bf16(
            &scratch.d_q,
            Some(block.q_norm()),
            &mut scratch.d_qn,
            num_tokens * num_heads,
            head_dim,
            DIT_EPS,
            self.stream.as_ref(),
        )?;
        rmsnorm_bf16(
            &scratch.d_k,
            Some(block.k_norm()),
            &mut scratch.d_kn,
            num_tokens * num_heads,
            head_dim,
            DIT_EPS,
            self.stream.as_ref(),
        )?;
        rope_tokens_bf16(
            &mut scratch.d_qn,
            Some(&mut scratch.d_kn),
            &scratch.d_cos,
            &scratch.d_sin,
            num_tokens,
            num_heads,
            head_dim,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::QkNormRope)?;

        // 5. Attention on GPU. `head_dim == 128` runs the materialised path:
        //    per-block Kᵀ staging, then per band one strided-batched
        //    QK GEMM (hipBLASLt), one in-place softmax and one PV GEMM —
        //    every launch guarded with `TileSpec::banded` (rows <= 127). The
        //    flash kernel serves any band the library cannot, stays the
        //    `KOKORIN_ATTN=flash` default override, and remains the path for
        //    other head geometries alongside the SIMT fallback.
        let t_attn = Instant::now();
        if head_dim == ATTN_HEAD_DIM {
            let kv = layout.key_valid.as_ref().map(|_| &scratch.d_key_valid);
            match attention_path() {
                AttentionPath::Simt => {
                    attention_block_causal_bf16(
                        &scratch.d_qn,
                        &scratch.d_kn,
                        &scratch.d_v,
                        &mut scratch.d_ctx,
                        Some(&scratch.d_image_ids),
                        kv,
                        num_tokens,
                        num_heads,
                        head_dim,
                        self.stream.as_ref(),
                    )?;
                }
                path => {
                    if path == AttentionPath::Materialized {
                        // Stage Kᵀ once per block (K is final after RoPE) in
                        // ONE bounded launch instead of one per band — the
                        // transpose is a fixed memory-bound op (~0.05 ms per
                        // 127-row band-equivalent), so O(1) host calls
                        // per logical op (never per band) is the compliant form.
                        attention_transpose_kt_full(
                            &scratch.d_kn,
                            &mut scratch.d_attn_kt,
                            num_tokens,
                            num_heads,
                            head_dim,
                            self.stream.as_ref(),
                        )?;
                    }
                    for band in scratch.attn_bands.iter() {
                        let spec = TileSpec::banded(
                            band.start_row,
                            band.rows,
                            (num_heads * head_dim) as u32,
                            1,
                        )?;
                        let mut dispatched = false;
                        if path == AttentionPath::Materialized {
                            dispatched = attention_matmul_qk_band(
                                &mut self.guard,
                                &spec,
                                &scratch.d_qn,
                                &scratch.d_attn_kt,
                                &mut scratch.d_attn_s,
                                band.rows as usize,
                                band.width as usize,
                                band.start_row as usize,
                                num_tokens,
                                num_heads,
                                head_dim,
                                self.stream.as_ref(),
                            )?;
                            if dispatched {
                                attention_softmax_inplace(
                                    &mut self.guard,
                                    &spec,
                                    &mut scratch.d_attn_s,
                                    Some(&scratch.d_image_ids),
                                    kv,
                                    &scratch.d_attn_tiles,
                                    band.tile_offset,
                                    band.tile_count,
                                    band.rows as usize,
                                    band.width as usize,
                                    band.start_row as usize,
                                    num_heads,
                                    head_dim,
                                    self.stream.as_ref(),
                                )?;
                                dispatched = attention_matmul_pv_band(
                                    &mut self.guard,
                                    &spec,
                                    &scratch.d_attn_s,
                                    &scratch.d_v,
                                    &mut scratch.d_ctx,
                                    band.rows as usize,
                                    band.width as usize,
                                    band.start_row as usize,
                                    num_tokens,
                                    num_heads,
                                    head_dim,
                                    self.stream.as_ref(),
                                )?;
                            }
                        }
                        if !dispatched {
                            // Library could not serve this band (no
                            // libhipblaslt / no algo / dispatch failure — the
                            // shim logs it once per shape): the flash kernel
                            // produces the same rows from the same inputs.
                            self.step_perf.flash_fallback_bands += 1;
                            attention_flash_band(
                                &mut self.guard,
                                &spec,
                                &scratch.d_qn,
                                &scratch.d_kn,
                                &scratch.d_v,
                                &mut scratch.d_ctx,
                                Some(&scratch.d_image_ids),
                                kv,
                                &scratch.d_attn_tiles,
                                band.tile_offset,
                                band.tile_count,
                                num_tokens,
                                num_heads,
                                head_dim,
                                self.stream.as_ref(),
                            )?;
                        }
                    }
                }
            }
        } else {
            attention_block_causal_bf16(
                &scratch.d_qn,
                &scratch.d_kn,
                &scratch.d_v,
                &mut scratch.d_ctx,
                Some(&scratch.d_image_ids),
                Some(&scratch.d_key_valid),
                num_tokens,
                num_heads,
                head_dim,
                self.stream.as_ref(),
            )?;
        }
        self.step_perf.attn_ms += t_attn.elapsed().as_secs_f64() * 1000.0;
        self.mark(DiTStage::Attention)?;

        // 6. Attn out GEMM on GPU (to_out.0; Dropout(0) is identity).
        let t_mat = Instant::now();
        let w_out = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::AttnOut),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(&scratch.d_ctx, w_out, &mut scratch.d_attn_out, m, n, k)?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        self.mark(DiTStage::Qkv)?;

        // 7. Gated attention residual: d_x += tanh(gate_row) * attn_out.
        gate_residual_rows_bf16(
            d_x,
            &scratch.d_gate_attn,
            &scratch.d_attn_out,
            num_tokens,
            hidden_dim,
            split,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::Norms)?;

        // 8. img_norm2 + row-selected modulation.
        layernorm_bf16(
            d_x,
            &mut scratch.d_normed,
            num_tokens,
            hidden_dim,
            DIT_EPS,
            self.stream.as_ref(),
        )?;
        modulation_rows_bf16(
            &scratch.d_normed,
            &scratch.d_scale_mlp,
            &mut scratch.d_mod_in,
            num_tokens,
            hidden_dim,
            split,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::Norms)?;

        // 9. FFN gate and up banded GEMMs on GPU.
        let inter_u32 = intermediate_dim as u32;
        let t_mat = Instant::now();
        let w_gate = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::MlpGate),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(
            &scratch.d_mod_in,
            w_gate,
            &mut scratch.d_gate,
            m,
            inter_u32,
            k,
        )?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        let t_mat = Instant::now();
        let w_proj = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::MlpProj),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(
            &scratch.d_mod_in,
            w_proj,
            &mut scratch.d_up,
            m,
            inter_u32,
            k,
        )?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;

        // 10. SwiGLU activation on GPU: silu(gate) * proj.
        kokorin_backend::swiglu_bf16(
            &scratch.d_gate,
            &scratch.d_up,
            &mut scratch.d_hidden,
            self.stream.as_ref(),
        )?;

        // 11. FFN down banded GEMM on GPU.
        let t_mat = Instant::now();
        let w_down = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::MlpDown),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(
            &scratch.d_hidden,
            w_down,
            &mut scratch.d_down,
            m,
            k,
            inter_u32,
        )?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        self.mark(DiTStage::Mlp)?;

        // 12. Gated MLP residual: d_x += tanh(gate_row) * down.
        gate_residual_rows_bf16(
            d_x,
            &scratch.d_gate_mlp,
            &scratch.d_down,
            num_tokens,
            hidden_dim,
            split,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::Norms)?;

        // Put scratch buffers back
        self.scratch = Some(scratch);
        self.timing.blocks += 1;
        self.step_perf.blocks += 1;

        // End of block cooperative yield
        let t_yield = Instant::now();
        let yielded = self.scheduler.step_and_yield_hip(self.stream.as_ref())?;
        self.note_yield(t_yield.elapsed(), yielded);

        Ok(())
    }

    /// Captures one block's prefix K/V rows into the per-layer cache.
    ///
    /// Called right after [`Self::forward_block_gpu`] on the PREFILL step:
    /// `d_kn` holds K post-qk-norm + post-RoPE and `d_v` the raw V there,
    /// and the block's attention dispatches (which only READ the two
    /// buffers) are already queued ahead of these async copies in stream
    /// order — the next block's RMSNorm rewrites `d_kn` only after the
    /// capture copy drained. Two bounded transfers, no kernels: async D2D
    /// on the `device` storage, synchronous D2H on the `host_pinned` one
    /// (the null-stream `hipMemcpy` drains the blocking main stream, so the
    /// rows read are the ones this block's kernels wrote).
    pub fn capture_kv_prefix(
        &mut self,
        block_idx: usize,
        prefix_len: usize,
        hidden_dim: usize,
    ) -> Result<(), DitError> {
        let count = prefix_len * hidden_dim;
        let t_kv = Instant::now();
        let copied = {
            let scratch = self.scratch.as_mut().ok_or_else(|| {
                DitError::InvalidShape("KV capture needs the step scratch".to_string())
            })?;
            // P3: the cache may be shared (the uncond runner holds an Arc
            // clone of the pos cache). Capture writes require unique
            // ownership — `Arc::get_mut` succeeds exactly when the clone has
            // not been handed out yet (the pos capture runs before the model
            // wires `kv_shared`). The source offset is the cache's GLOBAL
            // row_offset: 0 for the whole-prefix pos cache, `shared_len` for
            // the uncond runner's unique-tail cache.
            let cache = scratch
                .kv_cache
                .as_mut()
                .and_then(|c| std::sync::Arc::get_mut(c))
                .ok_or_else(|| {
                    DitError::InvalidShape(
                        "KV capture needs unique ownership of the prefix cache".to_string(),
                    )
                })?;
            debug_assert_eq!(cache.prefix_len, prefix_len);
            let src_offset = cache.row_offset * hidden_dim;
            let Some(layer) = cache.layers.get_mut(block_idx) else {
                return Err(DitError::InvalidShape(format!(
                    "KV capture: no cache slot for block {block_idx}"
                )));
            };
            match layer {
                KvLayerPair::Device {
                    k: k_cache,
                    v: v_cache,
                } => {
                    let stream = self.stream.as_ref();
                    let k = k_cache.copy_range_from_device_async(
                        &scratch.d_kn,
                        src_offset,
                        0,
                        count,
                        stream,
                    );
                    let v = k.and_then(|()| {
                        v_cache.copy_range_from_device_async(
                            &scratch.d_v,
                            src_offset,
                            0,
                            count,
                            stream,
                        )
                    });
                    v.map(|()| 2u64)
                }
                KvLayerPair::Host {
                    k: k_host,
                    v: v_host,
                } => {
                    let k = scratch
                        .d_kn
                        .copy_range_to_host(src_offset, count, k_host, None);
                    let v = k.and_then(|()| {
                        scratch
                            .d_v
                            .copy_range_to_host(src_offset, count, v_host, None)
                    });
                    v.map(|()| 2u64)
                }
            }
        };
        let copies = copied?;
        self.step_perf.kv_copies += copies;
        self.step_perf.kv_ms += t_kv.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Shared tail of the GPU block loops (`forward.rs`): on success a
    /// completed capture marks the job decode-ready; on ANY block error the
    /// capture is invalidated. A failing decode/prefill has already dropped
    /// the step scratch — the captured prefix K/V went with it — so leaving
    /// the marker valid would make the next step of this job DECODE against
    /// a rebuilt (zeroed) cache and silently compute garbage prefix K/V from
    /// a transient error; forcing it back to PREFILL re-captures from real
    /// weights instead.
    pub fn finish_kv_capture_step(
        &mut self,
        capture_kv: bool,
        fingerprint: u64,
        result: Result<(), DitError>,
    ) -> Result<(), DitError> {
        if result.is_err() {
            self.kv_capture_fingerprint = 0;
            return result;
        }
        if capture_kv {
            self.kv_capture_fingerprint = fingerprint;
        }
        Ok(())
    }

    /// Forward pass through one GPU block on a KV-cache DECODE step: every
    /// row-linear op runs over the COMPACTED target rows only (rows
    /// `[0, target_tokens)` of full-capacity scratch buffers), and the
    /// attention consumes the full-sequence key set by refilling the staging
    /// heads from the cache:
    ///
    /// 1. K/V staging heads `[0, prefix_len)` refilled from the per-layer
    ///    cache (async D2D copies);
    /// 2. V GEMM into the compacted staging, then range-scattered into the
    ///    tail `[prefix_len, seq_len)` of the full-sequence V buffer (never a
    ///    same-buffer overlapping copy — the prefix can be shorter than the
    ///    target on text-only jobs);
    /// 3. K RMSNorm+RoPE written straight into the staging tail via the
    ///    element-offset kernels, with the RoPE tables indexed from the rows'
    ///    GLOBAL positions;
    /// 4. the existing Kᵀ staging + per-band materialized attention, with
    ///    `q_start` in compacted-row coordinates against the rebased decode
    ///    tile table (key bounds stay global).
    ///
    /// Bit-exactness against the uncached path is the EMPIRICAL,
    /// test-enforced property (identical kernels over identical row
    /// contents, key order preserved; m-invariance / no split-k observed on
    /// gfx1201) — NOT a structural guarantee: the decode band grid's ragged
    /// tail differs from the uncached run's, so a few GEMM plans are new.
    /// Verified step 0..N by `test_gpu_kv_cache_decode_bitexact_vs_uncached`
    /// / `_q8_resident`; `test_gpu_kv_cache_real_weights_bitexact_2refs` is
    /// the release gate.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block_gpu_decode(
        &mut self,
        block: &GpuBlockWeights,
        d_x: &mut GpuBuffer<bf16>,
        _mod_params: &ModulationParams,
        rope: &RopeTables,
        layout: &JointLayout,
        hidden_dim: usize,
        num_heads: usize,
    ) -> Result<(), DitError> {
        let num_tokens = d_x.len() / hidden_dim; // target rows only
        let seq_len = layout.seq_len;
        let prefix_len = layout.prefix_len;
        let head_dim = hidden_dim / num_heads;
        if rope.half_dim * 2 != head_dim {
            return Err(DitError::InvalidShape(format!(
                "rope half_dim {} must equal head_dim / 2 {}",
                rope.half_dim,
                head_dim / 2
            )));
        }
        if head_dim != ATTN_HEAD_DIM {
            return Err(DitError::InvalidShape(format!(
                "the prefix KV cache decode requires the materialized attention geometry \
                 (head_dim {ATTN_HEAD_DIM}, got {head_dim}); \
                 set runtime.use_kv_cache = false for this model"
            )));
        }
        let intermediate_dim = block.intermediate_dim(hidden_dim);

        if self.scratch.is_none() {
            return Err(DitError::InvalidShape(
                "KV-cache decode needs the step scratch (call prepare_step_scratch first)"
                    .to_string(),
            ));
        }
        if !matches!(attention_path(), AttentionPath::Materialized) {
            return Err(DitError::InvalidShape(
                "the prefix KV cache decode requires KOKORIN_ATTN=mat (or unset); \
                 set runtime.use_kv_cache = false to run under the current attention path"
                    .to_string(),
            ));
        }

        let mut scratch = self.scratch.take().unwrap();
        // P3 shared-prefix design: the uncond runner's own cache holds only
        // its unique trailing rows (`row_offset = shared_len`); its shared
        // rows come from the pos runner's cache (`kv_shared`, read-only).
        // The pos runner keeps the whole-prefix cache (row_offset 0) and
        // refills single-source. Capture writes require unique ownership —
        // `Arc::get_mut` succeeds exactly when the pos runner has not handed
        // its cache out as a shared clone yet (the model clears the uncond
        // runner's `kv_shared` at the top of every pos forward).
        let cache = scratch
            .kv_cache
            .as_mut()
            .and_then(|c| std::sync::Arc::get_mut(c))
            .ok_or_else(|| {
                DitError::InvalidShape(
                    "KV-cache decode needs unique ownership of the prefix cache".to_string(),
                )
            })?;
        let shared_len = cache.row_offset;
        let unique_len = cache.prefix_len;
        if shared_len + unique_len != prefix_len || cache.layers.len() <= block.block_idx() {
            return Err(DitError::InvalidShape(format!(
                "KV-cache decode: cache sized for rows [{shared_len}, {}) with {} layers does \
                 not match block {} at prefix {prefix_len}",
                shared_len + unique_len,
                cache.layers.len(),
                block.block_idx()
            )));
        }
        let shared = self.kv_shared.as_deref();
        let Some(layer) = cache.layers.get(block.block_idx()) else {
            unreachable!("checked above");
        };
        let dec_tiles = scratch.d_attn_tiles_dec.as_ref().ok_or_else(|| {
            DitError::InvalidShape(
                "KV-cache decode needs the rebased decode tile table".to_string(),
            )
        })?;
        let decode_bands = std::mem::take(&mut scratch.decode_bands);

        let t_kv = Instant::now();

        // 1. Staging heads from the cache: K rows feed the per-step full-T
        //    Kᵀ staging, V rows feed the PV GEMM's full key set. The device
        //    backing copies D2D; the host_pinned backing streams the rows
        //    back over PCIe (async H2D — same stream as the block's kernels,
        //    so stream order keeps every read behind the copy; the pinned
        //    rows were written once at prefill and are never mutated again).
        //    P3: two sources for the uncond runner — shared rows
        //    `[0, shared_len)` from the pos cache, unique rows
        //    `[shared_len, prefix_len)` from the own cache. The pos runner
        //    (`shared_len = 0`) stages its whole prefix single-source.
        let prefix_elems = prefix_len * hidden_dim;
        let shared_elems = shared_len * hidden_dim;
        let unique_elems = unique_len * hidden_dim;
        if let Some(shared_cache) = shared {
            let shared_layer = shared_cache.layers.get(block.block_idx()).ok_or_else(|| {
                DitError::InvalidShape(format!(
                    "KV-cache decode: shared cache has no slot for block {}",
                    block.block_idx()
                ))
            })?;
            refill_staging_from_kv_layer(
                &mut scratch.d_kn,
                &mut scratch.d_v,
                self.stream.as_ref(),
                &mut self.step_perf,
                shared_layer,
                0,
                shared_elems,
            )?;
        }
        refill_staging_from_kv_layer(
            &mut scratch.d_kn,
            &mut scratch.d_v,
            self.stream.as_ref(),
            &mut self.step_perf,
            layer,
            shared_elems,
            unique_elems,
        )?;
        self.step_perf.kv_ms += t_kv.elapsed().as_secs_f64() * 1000.0;

        // Decode rows are all target rows: modulation row 0 (the sampled
        // timestep) for every row — `split = 0`.
        let split = 0usize;
        let m = num_tokens as u32;
        let k_dim = hidden_dim as u32;
        let n = hidden_dim as u32;

        // 2. img_norm1 + row-selected modulation over the target rows.
        layernorm_bf16(
            d_x,
            &mut scratch.d_normed,
            num_tokens,
            hidden_dim,
            DIT_EPS,
            self.stream.as_ref(),
        )?;
        modulation_rows_bf16(
            &scratch.d_normed,
            &scratch.d_scale_attn,
            &mut scratch.d_mod_in,
            num_tokens,
            hidden_dim,
            split,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::Norms)?;

        // 3. Q, K GEMMs into the compacted buffers; V GEMM into the compacted
        //    staging (scattered into the full-sequence V tail below).
        let t_mat = Instant::now();
        let w_q = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::AttnQ),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(&scratch.d_mod_in, w_q, &mut scratch.d_q, m, n, k_dim)?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        let t_mat = Instant::now();
        let w_k = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::AttnK),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(&scratch.d_mod_in, w_k, &mut scratch.d_k, m, n, k_dim)?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        let t_mat = Instant::now();
        let w_v = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::AttnV),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(&scratch.d_mod_in, w_v, &mut cache.d_v_compact, m, n, k_dim)?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        self.mark(DiTStage::Qkv)?;

        // 4. Scatter the fresh target V rows into the staging tail.
        let t_kv = Instant::now();
        let target_elems = num_tokens * hidden_dim;
        scratch.d_v.copy_range_from_device_async(
            &cache.d_v_compact,
            0,
            prefix_len * hidden_dim,
            target_elems,
            self.stream.as_ref(),
        )?;
        self.step_perf.kv_copies += 1;
        self.step_perf.kv_ms += t_kv.elapsed().as_secs_f64() * 1000.0;

        // 5. QK RMSNorm: Q into the compacted buffer, K straight into the
        //    staging tail (the head holds the refilled prefix K).
        rmsnorm_bf16(
            &scratch.d_q,
            Some(block.q_norm()),
            &mut scratch.d_qn,
            num_tokens * num_heads,
            head_dim,
            DIT_EPS,
            self.stream.as_ref(),
        )?;
        rmsnorm_bf16_offset(
            &scratch.d_k,
            0,
            Some(block.k_norm()),
            &mut scratch.d_kn,
            prefix_elems,
            num_tokens * num_heads,
            head_dim,
            DIT_EPS,
            self.stream.as_ref(),
        )?;
        // 6. Adjacent-pair RoPE over the target rows with the tables of
        //    their GLOBAL positions (local row i ⇔ global prefix_len + i):
        //    Q rotates in the compacted buffer, K in the staging tail.
        rope_tokens_bf16_offset(
            &mut scratch.d_qn,
            0,
            Some((&mut scratch.d_kn, prefix_elems)),
            &scratch.d_cos,
            prefix_len,
            &scratch.d_sin,
            prefix_len,
            num_tokens,
            num_heads,
            head_dim,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::QkNormRope)?;

        // 7. Attention: Kᵀ staging over the FULL sequence (valid prefix head
        //    + fresh tail), then the existing per-band materialized path in
        //    compacted-row coordinates. The band grid mostly reuses the
        //    uncached run's shapes but the ragged tails differ, so plan
        //    identity is NOT structural — bit-exactness is the empirical,
        //    test-enforced property (m-invariance / no split-k on gfx1201;
        //    see the fn doc).
        let t_attn = Instant::now();
        attention_transpose_kt_full(
            &scratch.d_kn,
            &mut scratch.d_attn_kt,
            seq_len,
            num_heads,
            head_dim,
            self.stream.as_ref(),
        )?;
        let path = attention_path();
        for band in decode_bands.iter() {
            let spec =
                TileSpec::banded(band.start_row, band.rows, (num_heads * head_dim) as u32, 1)?;
            let mut dispatched = false;
            if path == AttentionPath::Materialized {
                dispatched = attention_matmul_qk_band(
                    &mut self.guard,
                    &spec,
                    &scratch.d_qn,
                    &scratch.d_attn_kt,
                    &mut scratch.d_attn_s,
                    band.rows as usize,
                    band.width as usize,
                    band.start_row as usize,
                    seq_len,
                    num_heads,
                    head_dim,
                    self.stream.as_ref(),
                )?;
                if dispatched {
                    attention_softmax_inplace(
                        &mut self.guard,
                        &spec,
                        &mut scratch.d_attn_s,
                        Some(&scratch.d_image_ids),
                        layout.key_valid.as_ref().map(|_| &scratch.d_key_valid),
                        dec_tiles,
                        band.tile_offset,
                        band.tile_count,
                        band.rows as usize,
                        band.width as usize,
                        band.start_row as usize,
                        num_heads,
                        head_dim,
                        self.stream.as_ref(),
                    )?;
                    dispatched = attention_matmul_pv_band(
                        &mut self.guard,
                        &spec,
                        &scratch.d_attn_s,
                        &scratch.d_v,
                        &mut scratch.d_ctx,
                        band.rows as usize,
                        band.width as usize,
                        band.start_row as usize,
                        seq_len,
                        num_heads,
                        head_dim,
                        self.stream.as_ref(),
                    )?;
                }
            }
            if !dispatched {
                // Library could not serve this band (or KOKORIN_ATTN=flash
                // forced the WMMA path): the flash kernel produces the same
                // rows from the same inputs against the rebased decode tiles
                // (compact q/out, global keys).
                self.step_perf.flash_fallback_bands += 1;
                attention_flash_band(
                    &mut self.guard,
                    &spec,
                    &scratch.d_qn,
                    &scratch.d_kn,
                    &scratch.d_v,
                    &mut scratch.d_ctx,
                    Some(&scratch.d_image_ids),
                    layout.key_valid.as_ref().map(|_| &scratch.d_key_valid),
                    dec_tiles,
                    band.tile_offset,
                    band.tile_count,
                    seq_len,
                    num_heads,
                    head_dim,
                    self.stream.as_ref(),
                )?;
            }
        }
        self.step_perf.attn_ms += t_attn.elapsed().as_secs_f64() * 1000.0;
        self.mark(DiTStage::Attention)?;

        // 8. Attn out GEMM + gated residual over the target rows.
        let t_mat = Instant::now();
        let w_out = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::AttnOut),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(&scratch.d_ctx, w_out, &mut scratch.d_attn_out, m, n, k_dim)?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        self.mark(DiTStage::Qkv)?;
        gate_residual_rows_bf16(
            d_x,
            &scratch.d_gate_attn,
            &scratch.d_attn_out,
            num_tokens,
            hidden_dim,
            split,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::Norms)?;

        // 9. img_norm2 + modulation.
        layernorm_bf16(
            d_x,
            &mut scratch.d_normed,
            num_tokens,
            hidden_dim,
            DIT_EPS,
            self.stream.as_ref(),
        )?;
        modulation_rows_bf16(
            &scratch.d_normed,
            &scratch.d_scale_mlp,
            &mut scratch.d_mod_in,
            num_tokens,
            hidden_dim,
            split,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::Norms)?;

        // 10. FFN gate/up GEMMs, SwiGLU over the target rows, down GEMM.
        let inter_u32 = intermediate_dim as u32;
        let t_mat = Instant::now();
        let w_gate = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::MlpGate),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(
            &scratch.d_mod_in,
            w_gate,
            &mut scratch.d_gate,
            m,
            inter_u32,
            k_dim,
        )?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        let t_mat = Instant::now();
        let w_proj = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::MlpProj),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(
            &scratch.d_mod_in,
            w_proj,
            &mut scratch.d_up,
            m,
            inter_u32,
            k_dim,
        )?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        swiglu_bf16_offset(
            &scratch.d_gate,
            0,
            &scratch.d_up,
            0,
            &mut scratch.d_hidden,
            0,
            num_tokens * intermediate_dim,
            self.stream.as_ref(),
        )?;
        let t_mat = Instant::now();
        let w_down = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::MlpDown),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(
            &scratch.d_hidden,
            w_down,
            &mut scratch.d_down,
            m,
            k_dim,
            inter_u32,
        )?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        self.mark(DiTStage::Mlp)?;

        // 11. Gated MLP residual.
        gate_residual_rows_bf16(
            d_x,
            &scratch.d_gate_mlp,
            &scratch.d_down,
            num_tokens,
            hidden_dim,
            split,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::Norms)?;

        scratch.decode_bands = decode_bands;
        self.scratch = Some(scratch);
        self.timing.blocks += 1;
        self.step_perf.blocks += 1;

        // End of block cooperative yield
        let t_yield = Instant::now();
        let yielded = self.scheduler.step_and_yield_hip(self.stream.as_ref())?;
        self.note_yield(t_yield.elapsed(), yielded);

        Ok(())
    }

    /// Forward pass through one GPU block on the uncond runner's PARTIAL-
    /// PREFILL step (P3 shared-prefix design): the rows `[shared_len,
    /// seq_len)` of the joint sequence — the unique trailing text plus the
    /// target image — run as a compacted band while the shared reference-
    /// image rows are served as read-only keys from the pos runner's cache
    /// (`kv_shared`). This eliminates the neg step-1 prefill over the shared
    /// prefix: the band is `unique + target` rows instead of the whole
    /// prefix, and the neg cache captures only the unique rows.
    ///
    /// Coordinate contract (the partial-prefill analogue of the decode path):
    /// - the tile table (`d_attn_tiles_pp`) carries GLOBAL joint coordinates
    ///   — the softmax causal predicate looks a query row up by its GLOBAL
    ///   position (`row_abs = q0 + r`), so text-tile masks see the true
    ///   bounds the uncached full-sequence run would;
    /// - the bands keep COMPACTED start rows — the QK/PV GEMMs index the
    ///   compacted Q/out rows with them and derive the global softmax offset
    ///   (`shared_len + band.start_row`) themselves;
    /// - the staging K/V heads refill two-source: shared rows `[0,
    ///   shared_len)` from the pos cache, the band's unique rows computed
    ///   here (K written straight into the staging tail via the offset
    ///   kernels, V scattered from the compacted staging);
    /// - RoPE uses the tables of the rows' GLOBAL positions (offset
    ///   `shared_len`).
    ///
    /// The flash fallback does NOT run here: the flash kernel loads Q at the
    /// tile's `q_start`, which is global in this table while the Q buffers
    /// are compacted — the two coordinate schemes cannot both hold for the
    /// mixed text/image bands. A band the materialized library cannot serve
    /// fails loud instead (the KV-cache path already requires the
    /// materialized geometry, so this only triggers on an exotic dispatch
    /// failure).
    ///
    /// Bit-exactness against the independent full-prefill run is the same
    /// empirical, test-enforced property as the decode path: identical
    /// kernels over identical row contents, key order preserved, m-invariance
    /// / no split-k on gfx1201 — the band grid differs from the full-sequence
    /// run's, so a few GEMM plans are new.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block_gpu_partial_prefill(
        &mut self,
        block: &GpuBlockWeights,
        d_x: &mut GpuBuffer<bf16>,
        _mod_params: &ModulationParams,
        rope: &RopeTables,
        layout: &JointLayout,
        hidden_dim: usize,
        num_heads: usize,
    ) -> Result<(), DitError> {
        let num_tokens = d_x.len() / hidden_dim; // compacted band rows
        let seq_len = layout.seq_len;
        let shared_len = self.shared_len;
        if shared_len == 0 || self.kv_shared.is_none() {
            return Err(DitError::InvalidShape(
                "partial prefill needs the shared-prefix source (kv_shared)".to_string(),
            ));
        }
        let band_len = seq_len - shared_len;
        if num_tokens != band_len {
            return Err(DitError::InvalidShape(format!(
                "device sequence holds {num_tokens} band rows but the layout describes {band_len}"
            )));
        }
        let head_dim = hidden_dim / num_heads;
        if rope.half_dim * 2 != head_dim {
            return Err(DitError::InvalidShape(format!(
                "rope half_dim {} must equal head_dim / 2 {}",
                rope.half_dim,
                head_dim / 2
            )));
        }
        if head_dim != ATTN_HEAD_DIM {
            return Err(DitError::InvalidShape(
                "the shared-prefix partial prefill requires the materialized attention \
                 geometry (head_dim {ATTN_HEAD_DIM}, got {head_dim}); set \
                 runtime.use_kv_cache = false for this model"
                    .to_string(),
            ));
        }
        let intermediate_dim = block.intermediate_dim(hidden_dim);

        if self.scratch.is_none() {
            return Err(DitError::InvalidShape(
                "partial prefill needs the step scratch (call prepare_step_scratch first)"
                    .to_string(),
            ));
        }
        if !matches!(attention_path(), AttentionPath::Materialized) {
            return Err(DitError::InvalidShape(
                "the shared-prefix partial prefill requires KOKORIN_ATTN=mat (or unset)"
                    .to_string(),
            ));
        }

        let mut scratch = self.scratch.take().unwrap();
        // Unique ownership: the caller's capture (after this block) writes
        // through Arc::get_mut; the pos cache is read read-only here.
        let cache = scratch
            .kv_cache
            .as_mut()
            .and_then(|c| std::sync::Arc::get_mut(c))
            .ok_or_else(|| {
                DitError::InvalidShape(
                    "partial prefill needs unique ownership of the prefix cache".to_string(),
                )
            })?;
        let unique_len = cache.prefix_len;
        if cache.row_offset != shared_len
            || shared_len + unique_len != layout.prefix_len
            || cache.layers.len() <= block.block_idx()
        {
            return Err(DitError::InvalidShape(format!(
                "partial prefill: cache sized for rows [{shared_len}, {}) with {} layers \
                 does not match block {} at prefix {}",
                shared_len + unique_len,
                cache.layers.len(),
                block.block_idx(),
                layout.prefix_len
            )));
        }
        let shared = self.kv_shared.as_deref();
        let pp_tiles = scratch.d_attn_tiles_pp.as_ref().ok_or_else(|| {
            DitError::InvalidShape(
                "partial prefill needs the partial-prefill tile table".to_string(),
            )
        })?;
        let pp_bands = std::mem::take(&mut scratch.pp_bands);

        // Modulation split in compacted band coordinates: rows [0, unique_len)
        // are the unique trailing text (prefix rows — t = 0 / row 1); rows
        // [unique_len, band_len) are the target (sampled / row 0).
        let split = unique_len;

        let t_kv = Instant::now();
        // 1. Refill the staging heads' shared rows from the pos cache. The
        //    band's unique rows are written below (K via the offset kernels,
        //    V via the compacted scatter) — both land before the Kᵀ staging.
        let shared_elems = shared_len * hidden_dim;
        let band_elems = num_tokens * hidden_dim;
        if let Some(shared_cache) = shared {
            let shared_layer = shared_cache.layers.get(block.block_idx()).ok_or_else(|| {
                DitError::InvalidShape(format!(
                    "partial prefill: shared cache has no slot for block {}",
                    block.block_idx()
                ))
            })?;
            refill_staging_from_kv_layer(
                &mut scratch.d_kn,
                &mut scratch.d_v,
                self.stream.as_ref(),
                &mut self.step_perf,
                shared_layer,
                0,
                shared_elems,
            )?;
        }
        self.step_perf.kv_ms += t_kv.elapsed().as_secs_f64() * 1000.0;

        // 2. img_norm1 + row-selected modulation over the band rows.
        layernorm_bf16(
            d_x,
            &mut scratch.d_normed,
            num_tokens,
            hidden_dim,
            DIT_EPS,
            self.stream.as_ref(),
        )?;
        modulation_rows_bf16(
            &scratch.d_normed,
            &scratch.d_scale_attn,
            &mut scratch.d_mod_in,
            num_tokens,
            hidden_dim,
            split,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::Norms)?;

        // 3. Banded Q, K, V GEMMs over the compacted band rows.
        let m = num_tokens as u32;
        let k = hidden_dim as u32;
        let n = hidden_dim as u32;

        let t_mat = Instant::now();
        let w_q = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::AttnQ),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(&scratch.d_mod_in, w_q, &mut scratch.d_q, m, n, k)?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        let t_mat = Instant::now();
        let w_k = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::AttnK),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(&scratch.d_mod_in, w_k, &mut scratch.d_k, m, n, k)?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        let t_mat = Instant::now();
        let w_v = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::AttnV),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(&scratch.d_mod_in, w_v, &mut cache.d_v_compact, m, n, k)?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        self.mark(DiTStage::Qkv)?;

        // 4. Scatter the band's unique V rows into the staging tail
        //    [shared_len, seq_len).
        let t_kv = Instant::now();
        scratch.d_v.copy_range_from_device_async(
            &cache.d_v_compact,
            0,
            shared_elems,
            band_elems,
            self.stream.as_ref(),
        )?;
        self.step_perf.kv_copies += 1;
        self.step_perf.kv_ms += t_kv.elapsed().as_secs_f64() * 1000.0;

        // 5. QK RMSNorm: Q into the compacted buffer, K straight into the
        //    staging tail (the head holds the refilled shared rows).
        rmsnorm_bf16(
            &scratch.d_q,
            Some(block.q_norm()),
            &mut scratch.d_qn,
            num_tokens * num_heads,
            head_dim,
            DIT_EPS,
            self.stream.as_ref(),
        )?;
        rmsnorm_bf16_offset(
            &scratch.d_k,
            0,
            Some(block.k_norm()),
            &mut scratch.d_kn,
            shared_elems,
            num_tokens * num_heads,
            head_dim,
            DIT_EPS,
            self.stream.as_ref(),
        )?;
        // 6. Adjacent-pair RoPE over the band rows with the tables of their
        //    GLOBAL positions (compacted row i ⇔ global row shared_len + i):
        //    Q rotates in the compacted buffer, K in the staging tail.
        rope_tokens_bf16_offset(
            &mut scratch.d_qn,
            0,
            Some((&mut scratch.d_kn, shared_elems)),
            &scratch.d_cos,
            shared_len,
            &scratch.d_sin,
            shared_len,
            num_tokens,
            num_heads,
            head_dim,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::QkNormRope)?;

        // 7. Attention: Kᵀ staging over the FULL sequence (shared head +
        //    fresh unique rows), then the per-band materialized path in
        //    compacted-row coordinates against the GLOBAL tile table.
        let t_attn = Instant::now();
        attention_transpose_kt_full(
            &scratch.d_kn,
            &mut scratch.d_attn_kt,
            seq_len,
            num_heads,
            head_dim,
            self.stream.as_ref(),
        )?;
        let kv = layout.key_valid.as_ref().map(|_| &scratch.d_key_valid);
        for band in pp_bands.iter() {
            let spec =
                TileSpec::banded(band.start_row, band.rows, (num_heads * head_dim) as u32, 1)?;
            // No flash fallback in the mixed text/image bands (see the fn
            // doc): fail loud when the library cannot serve the band.
            let dispatched = attention_matmul_qk_band(
                &mut self.guard,
                &spec,
                &scratch.d_qn,
                &scratch.d_attn_kt,
                &mut scratch.d_attn_s,
                band.rows as usize,
                band.width as usize,
                band.start_row as usize,
                seq_len,
                num_heads,
                head_dim,
                self.stream.as_ref(),
            )?;
            if !dispatched {
                return Err(DitError::InvalidShape(format!(
                    "partial prefill: band at compacted row {} could not be served by the \
                     materialized attention library (no libhipblaslt / no algo / dispatch \
                     failure) and the flash fallback does not apply to mixed bands — set \
                     runtime.use_kv_cache = false to run the independent full prefill",
                    band.start_row
                )));
            }
            attention_softmax_inplace(
                &mut self.guard,
                &spec,
                &mut scratch.d_attn_s,
                Some(&scratch.d_image_ids),
                kv,
                pp_tiles,
                band.tile_offset,
                band.tile_count,
                band.rows as usize,
                band.width as usize,
                shared_len + band.start_row as usize,
                num_heads,
                head_dim,
                self.stream.as_ref(),
            )?;
            let dispatched = attention_matmul_pv_band(
                &mut self.guard,
                &spec,
                &scratch.d_attn_s,
                &scratch.d_v,
                &mut scratch.d_ctx,
                band.rows as usize,
                band.width as usize,
                band.start_row as usize,
                seq_len,
                num_heads,
                head_dim,
                self.stream.as_ref(),
            )?;
            if !dispatched {
                return Err(DitError::InvalidShape(format!(
                    "partial prefill: PV band at compacted row {} could not be served by \
                     the materialized attention library",
                    band.start_row
                )));
            }
        }
        self.step_perf.attn_ms += t_attn.elapsed().as_secs_f64() * 1000.0;
        self.mark(DiTStage::Attention)?;

        // 8. Attn out GEMM on GPU (to_out.0; Dropout(0) is identity).
        let t_mat = Instant::now();
        let w_out = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::AttnOut),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(&scratch.d_ctx, w_out, &mut scratch.d_attn_out, m, n, k)?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        self.mark(DiTStage::Qkv)?;

        // 9. Gated attention residual: d_x += tanh(gate_row) * attn_out.
        gate_residual_rows_bf16(
            d_x,
            &scratch.d_gate_attn,
            &scratch.d_attn_out,
            num_tokens,
            hidden_dim,
            split,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::Norms)?;

        // 10. img_norm2 + row-selected modulation.
        layernorm_bf16(
            d_x,
            &mut scratch.d_normed,
            num_tokens,
            hidden_dim,
            DIT_EPS,
            self.stream.as_ref(),
        )?;
        modulation_rows_bf16(
            &scratch.d_normed,
            &scratch.d_scale_mlp,
            &mut scratch.d_mod_in,
            num_tokens,
            hidden_dim,
            split,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::Norms)?;

        // 11. FFN gate and up banded GEMMs on GPU.
        let inter_u32 = intermediate_dim as u32;
        let t_mat = Instant::now();
        let w_gate = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::MlpGate),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(
            &scratch.d_mod_in,
            w_gate,
            &mut scratch.d_gate,
            m,
            inter_u32,
            k,
        )?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        let t_mat = Instant::now();
        let w_proj = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::MlpProj),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(
            &scratch.d_mod_in,
            w_proj,
            &mut scratch.d_up,
            m,
            inter_u32,
            k,
        )?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;

        // 12. SwiGLU activation on GPU: silu(gate) * proj. Bounded to the
        //     band rows — the scratch MLP buffers stay sized for the full
        //     sequence, so the whole-buffer `swiglu_bf16` would re-process
        //     stale rows every block (same reasoning as the decode path).
        swiglu_bf16_offset(
            &scratch.d_gate,
            0,
            &scratch.d_up,
            0,
            &mut scratch.d_hidden,
            0,
            num_tokens * intermediate_dim,
            self.stream.as_ref(),
        )?;

        // 13. FFN down banded GEMM on GPU.
        let t_mat = Instant::now();
        let w_down = materialize_weight(
            &mut scratch.d_w_t,
            block.weight(BlockWeightKind::MlpDown),
            self.stream.as_ref(),
            &mut self.step_perf,
        )?;
        self.step_perf.materialize_ms += t_mat.elapsed().as_secs_f64() * 1000.0;
        let t_gemm = Instant::now();
        self.dispatch_banded_gemm(
            &scratch.d_hidden,
            w_down,
            &mut scratch.d_down,
            m,
            k,
            inter_u32,
        )?;
        self.step_perf.gemm_ms += t_gemm.elapsed().as_secs_f64() * 1000.0;
        self.mark(DiTStage::Mlp)?;

        // 14. Gated MLP residual: d_x += tanh(gate_row) * down.
        gate_residual_rows_bf16(
            d_x,
            &scratch.d_gate_mlp,
            &scratch.d_down,
            num_tokens,
            hidden_dim,
            split,
            self.stream.as_ref(),
        )?;
        self.mark(DiTStage::Norms)?;

        scratch.pp_bands = pp_bands;
        self.scratch = Some(scratch);
        self.timing.blocks += 1;
        self.step_perf.blocks += 1;

        // End of block cooperative yield
        let t_yield = Instant::now();
        let yielded = self.scheduler.step_and_yield_hip(self.stream.as_ref())?;
        self.note_yield(t_yield.elapsed(), yielded);

        Ok(())
    }

    /// Forward pass through one GPU block with strict Ring-Safety (host round-trip).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block(
        &mut self,
        block: &GpuBlockWeights,
        x: &mut [f32],
        mod_params: &ModulationParams,
        rope: &RopeTables,
        layout: &JointLayout,
        hidden_dim: usize,
        num_heads: usize,
    ) -> Result<(), DitError> {
        let x_bf16 = cast_slice_bf16(x);
        let mut d_x = match self.stream.as_ref() {
            Some(s) => GpuBuffer::from_host_slice_async(&x_bf16, s)?,
            None => GpuBuffer::from_host_slice(&x_bf16)?,
        };

        // The block's weights are already LoRA-baked when an adapter is
        // attached (weight-space merge at attach/load time).
        self.forward_block_gpu(
            block, &mut d_x, mod_params, rope, layout, hidden_dim, num_heads,
        )?;

        let mut out_bf16 = vec![bf16::ZERO; x.len()];
        d_x.copy_to_host(&mut out_bf16)?;
        for i in 0..x.len() {
            x[i] = out_bf16[i].to_f32();
        }
        Ok(())
    }

    /// Reference / Fallback probe for CPU validation.
    ///
    /// Executes the forward pass on host memory while rigorously validating all `TileSpec` bounds
    /// (strictly rejecting unbounded $M \ge 128$), incrementing `DispatchGuard`, stepping `YieldScheduler`,
    /// and checking ring-safety adherence without requiring active GPU hardware.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block_cpu_probe(
        &mut self,
        block: &DitBlockTensors,
        x: &mut [f32],
        mod_params: &ModulationParams,
        rope: &RopeTables,
        layout: &JointLayout,
        hidden_dim: usize,
        num_heads: usize,
    ) -> Result<(), DitError> {
        let num_tokens = x.len() / hidden_dim;
        let intermediate_dim = block.mlp_gate.len() / hidden_dim;

        // Simulate banded dispatches through DispatchGuard with TileSpec
        let simulate_linear_dispatch = |rows: u32,
                                        cols: u32,
                                        guard: &mut DispatchGuard,
                                        sched: &mut YieldScheduler|
         -> Result<(), BackendError> {
            if rows < BAND_MIN_RESOLUTION {
                let spec = TileSpec::full_frame(rows, cols, 1)?;
                guard.launch(&spec, || ())?;
                sched.step();
            } else {
                let band_height = GEMM_BAND_ROWS;
                let mut start = 0u32;
                while start < rows {
                    let r = band_height.min(rows - start);
                    let spec = TileSpec::banded(start, r, cols, 1)?;
                    guard.launch(&spec, || ())?;
                    sched.step();
                    start += r;
                }
            }
            Ok(())
        };

        // Q, K, V + attention out dispatches
        for _ in 0..4 {
            simulate_linear_dispatch(
                num_tokens as u32,
                hidden_dim as u32,
                &mut self.guard,
                &mut self.scheduler,
            )?;
        }
        // MLP gate / proj dispatches
        simulate_linear_dispatch(
            num_tokens as u32,
            intermediate_dim as u32,
            &mut self.guard,
            &mut self.scheduler,
        )?;
        simulate_linear_dispatch(
            num_tokens as u32,
            intermediate_dim as u32,
            &mut self.guard,
            &mut self.scheduler,
        )?;
        // MLP down dispatch
        simulate_linear_dispatch(
            num_tokens as u32,
            hidden_dim as u32,
            &mut self.guard,
            &mut self.scheduler,
        )?;
        // Attention dispatches: one guarded launch per query band (flash
        // geometry; the DiT config has head_dim 128, so the band width is
        // the full hidden dimension).
        if hidden_dim / num_heads == ATTN_HEAD_DIM {
            let mut start = 0u32;
            while start < num_tokens as u32 {
                let r = GEMM_BAND_ROWS.min(num_tokens as u32 - start);
                let spec = TileSpec::banded(start, r, hidden_dim as u32, 1)?;
                self.guard.launch(&spec, || ())?;
                self.scheduler.step();
                start += r;
            }
        }

        // Exact CPU forward with the same parity semantics as the GPU block.
        let dit_block = DitBlock::new(block, hidden_dim, num_heads)?;
        dit_block.forward(x, mod_params, rope, layout)?;

        // Block boundary yield
        self.scheduler.step();

        Ok(())
    }
}

/// Gelu-tanh chain on a device buffer pair (txt_in activation step).
pub fn gelu_tanh_device(
    runner: &mut GpuDiTRunner,
    input: &GpuBuffer<bf16>,
    output: &mut GpuBuffer<bf16>,
    n: usize,
) -> Result<(), DitError> {
    gelu_tanh_bf16(input, output, n, runner.stream.as_ref())?;
    runner
        .scheduler
        .step_and_yield_hip(runner.stream.as_ref())?;
    Ok(())
}

fn upload_vector_f32(
    values: &[f32],
    stream: Option<&HipStream>,
) -> Result<GpuBuffer<f32>, BackendError> {
    match stream {
        Some(s) => GpuBuffer::from_host_slice_async(values, s),
        None => GpuBuffer::from_host_slice(values),
    }
}
