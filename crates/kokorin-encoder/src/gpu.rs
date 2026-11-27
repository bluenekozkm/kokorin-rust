//! GPU block streaming and quantized execution for `kokorin-encoder`.
//!
//! Enforces:
//! - Vision contract: the vision tower runs on GPU (bf16-resident,
//!   the `vision_gpu` module) when the job layer selects
//!   `vision_backend = "gpu"` (requires `backend = "hip"`); it runs on CPU f32
//!   (the `vision` module) otherwise. LM execution on GPU is unchanged.
//! - Block residency: full-scale models keep the whole Q8_0 weight set in
//!   VRAM (`resident.rs`) and dequantize one block at a time into a reused
//!   bf16 scratch; small/test models keep CPU blocks and upload one active
//!   LM block at a time (VRAM bounded << 8 GiB). The per-block disk
//!   streaming loader is retained below for a future low-VRAM mode.
//! - Ring-Safety: Every dispatch carries a validated `TileSpec` and passes through `DispatchGuard`.
//! - Bounded Dispatches: Any sequence with length >= 128 rows is strictly decomposed into bands (< 128).
//! - Cooperative Scheduling: `YieldScheduler` called every `yield_every=4` dispatches and at block completion.

use crate::attention::{attention_gqa_context_from_qkv, linear};
use crate::block::Qwen3VlLmBlock;
use crate::error::EncoderError;
use crate::rmsnorm::rms_norm;
use half::bf16;
use kokorin_backend::{
    add_bf16_band, attention_matmul_pv_band_gqa, attention_matmul_qk_band_gqa,
    attention_softmax_inplace, attention_transpose_kt_band, build_attn_tiles, dequant_q8_0,
    gemm_bf16, gemm_bf16_band, rmsnorm_bf16, rope_3d_bf16, swiglu_bf16, transpose_bf16,
    upload_file_range, AttnTilePlan, BackendError, DispatchGuard, GpuBuffer, HipStream, TileSpec,
    YieldScheduler, ATTN_BQ, ATTN_HEAD_DIM, BAND_MIN_RESOLUTION, DEFAULT_CHUNK_BYTES,
};
use kokorin_gguf::{GgmlDType, GgufFile};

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

/// Device memory allocations for a single active Qwen3-VL LM transformer block.
///
/// Dropping this struct immediately invokes `hipFree` on all GPU weight buffers,
/// ensuring VRAM allocation stays strictly bounded across all blocks.
pub struct GpuLmBlock {
    pub block_idx: usize,
    pub attn_q: GpuBuffer<bf16>,
    pub attn_k: GpuBuffer<bf16>,
    pub attn_v: GpuBuffer<bf16>,
    pub attn_out: GpuBuffer<bf16>,
    pub ffn_gate: GpuBuffer<bf16>,
    pub ffn_up: GpuBuffer<bf16>,
    pub ffn_down: GpuBuffer<bf16>,
    pub attn_norm: GpuBuffer<bf16>,
    pub ffn_norm: GpuBuffer<bf16>,
    pub attn_q_norm: Option<GpuBuffer<bf16>>,
    pub attn_k_norm: Option<GpuBuffer<bf16>>,
    pub vram_bytes: usize,
}

impl GpuLmBlock {
    /// Uploads block weights to GPU memory for the active LM block.
    pub fn from_cpu(
        block: &Qwen3VlLmBlock,
        stream: Option<&HipStream>,
    ) -> Result<Self, BackendError> {
        let q_dim = block.num_heads * block.head_dim;
        let kv_dim = block.num_kv_heads * block.head_dim;

        // Fast GPU transposition
        let attn_q =
            upload_matrix_transposed(&block.attn_q_weight, block.hidden_dim, q_dim, stream)?;
        let attn_k =
            upload_matrix_transposed(&block.attn_k_weight, block.hidden_dim, kv_dim, stream)?;
        let attn_v =
            upload_matrix_transposed(&block.attn_v_weight, block.hidden_dim, kv_dim, stream)?;
        let attn_out =
            upload_matrix_transposed(&block.attn_out_weight, q_dim, block.hidden_dim, stream)?;

        let ffn_gate = upload_matrix_transposed(
            &block.ffn_gate_weight,
            block.hidden_dim,
            block.intermediate_dim,
            stream,
        )?;
        let ffn_up = upload_matrix_transposed(
            &block.ffn_up_weight,
            block.hidden_dim,
            block.intermediate_dim,
            stream,
        )?;
        let ffn_down = upload_matrix_transposed(
            &block.ffn_down_weight,
            block.intermediate_dim,
            block.hidden_dim,
            stream,
        )?;

        let attn_norm_bf16 = cast_slice_bf16(&block.attn_norm_weight);
        let ffn_norm_bf16 = cast_slice_bf16(&block.ffn_norm_weight);

        let attn_q_norm_bf16 = block
            .attn_q_norm_weight
            .as_ref()
            .map(|w| cast_slice_bf16(w));
        let attn_k_norm_bf16 = block
            .attn_k_norm_weight
            .as_ref()
            .map(|w| cast_slice_bf16(w));

        let (attn_norm, ffn_norm) = match stream {
            Some(s) => (
                GpuBuffer::from_host_slice_async(&attn_norm_bf16, s)?,
                GpuBuffer::from_host_slice_async(&ffn_norm_bf16, s)?,
            ),
            None => (
                GpuBuffer::from_host_slice(&attn_norm_bf16)?,
                GpuBuffer::from_host_slice(&ffn_norm_bf16)?,
            ),
        };

        let attn_q_norm = match (attn_q_norm_bf16, stream) {
            (Some(data), Some(s)) => Some(GpuBuffer::from_host_slice_async(&data, s)?),
            (Some(data), None) => Some(GpuBuffer::from_host_slice(&data)?),
            (None, _) => None,
        };

        let attn_k_norm = match (attn_k_norm_bf16, stream) {
            (Some(data), Some(s)) => Some(GpuBuffer::from_host_slice_async(&data, s)?),
            (Some(data), None) => Some(GpuBuffer::from_host_slice(&data)?),
            (None, _) => None,
        };

        let vram_bytes = (attn_q.len()
            + attn_k.len()
            + attn_v.len()
            + attn_out.len()
            + ffn_gate.len()
            + ffn_up.len()
            + ffn_down.len()
            + attn_norm.len()
            + ffn_norm.len()
            + attn_q_norm.as_ref().map_or(0, |b| b.len())
            + attn_k_norm.as_ref().map_or(0, |b| b.len()))
            * std::mem::size_of::<bf16>();

        // Strict VRAM budget assertion: single block must be well under 8 GiB
        const MAX_BLOCK_VRAM_BUDGET: usize = 8 * 1024 * 1024 * 1024; // 8 GiB
        if vram_bytes > MAX_BLOCK_VRAM_BUDGET {
            return Err(BackendError::AllocationFailed {
                bytes: vram_bytes,
                reason: format!(
                    "Single LM block VRAM allocation exceeds 8 GiB limit: {vram_bytes}"
                ),
            });
        }

        Ok(Self {
            block_idx: block.block_idx,
            attn_q,
            attn_k,
            attn_v,
            attn_out,
            ffn_gate,
            ffn_up,
            ffn_down,
            attn_norm,
            ffn_norm,
            attn_q_norm,
            attn_k_norm,
            vram_bytes,
        })
    }
}

/// One LM block GEMM weight loaded from the GGUF file: Q8_0 payloads stream
/// disk → VRAM through pinned staging (`upload_file_range`) and dequantize +
/// transpose on GPU; other dtypes dequantize on CPU and upload exactly like
/// `GpuLmBlock::from_cpu` does.
///
/// Why the LM block stream uses `pread` staging while the DiT load copies
/// straight from the mapping (both measured, gfx1201 / ROCm 7.1 / PCIe NVMe):
/// the DiT uploads whole blocks back-to-back with no work between, so the
/// kernel's sequential readahead keeps up with the fault stream (2.7 GiB/s
/// cold). The LM block loop interleaves seven uploads with dequant +
/// transpose kernels and allocations, which stalls readahead — faulting then
/// runs at ~0.5 GiB/s (29.6 s for a cold 8.6 GB encode vs 18.2 s for the
/// CPU-dequant variant, whose slow dequant doubled as async prefetch). Explicit
/// multi-threaded `pread` keeps the drive's queue busy regardless of the
/// interleave: 6.2 s cold / 5.4 s warm.
///
/// Not used by the forward loop: the full-VRAM Q8_0 residency
/// in [`crate::resident`] (`ResidentLmQ8`) uploads every block's
/// payloads once and dequantizes from VRAM. Retained deliberately for a
/// future low-VRAM streaming residency mode — do not re-wire it into the
/// forward path by accident.
#[allow(dead_code)]
fn load_lm_matrix_transposed(
    name: &str,
    file: &GgufFile,
    expected_in: Option<usize>,
    expected_out: Option<usize>,
    stream: Option<&HipStream>,
) -> Result<GpuBuffer<bf16>, EncoderError> {
    let (info, offset, byte_len) = file
        .tensor_file_span(name)
        .map_err(EncoderError::GgufError)?;
    let shape = info.shape_row_major();
    if shape.len() != 2 {
        return Err(EncoderError::ContractViolation(format!(
            "LM block weight '{name}' has rank {}, expected 2",
            shape.len()
        )));
    }
    let (out_features, in_features) = (shape[0] as usize, shape[1] as usize);
    if let Some(expected) = expected_in {
        if in_features != expected {
            return Err(EncoderError::ContractViolation(format!(
                "LM block weight '{name}' has in_features {in_features}, expected {expected}"
            )));
        }
    }
    if let Some(expected) = expected_out {
        if out_features != expected {
            return Err(EncoderError::ContractViolation(format!(
                "LM block weight '{name}' has out_features {out_features}, expected {expected}"
            )));
        }
    }
    let n = info.n_elements() as usize;
    if info.dtype == GgmlDType::Q8_0 {
        let raw = upload_file_range(file.file(), offset, byte_len, stream, DEFAULT_CHUNK_BYTES)?;
        let mut linear_bf16 = GpuBuffer::<bf16>::alloc(n)?;
        dequant_q8_0(&raw, &mut linear_bf16, n, stream)?;
        drop(raw);
        let mut transposed = GpuBuffer::<bf16>::alloc(n)?;
        transpose_bf16(
            &linear_bf16,
            &mut transposed,
            in_features,
            out_features,
            stream,
        )?;
        Ok(transposed)
    } else {
        let tensor = file.tensor(name)?;
        let f32_vals = tensor.dequant_f32()?;
        let transposed = upload_matrix_transposed(&f32_vals, in_features, out_features, stream)?;
        Ok(transposed)
    }
}

impl GpuLmBlock {
    /// Loads one LM transformer block straight from the GGUF file into VRAM
    /// without materializing it on the host: Q8_0 matrices upload their raw
    /// mapped bytes and dequantize + transpose on GPU; norms take the small
    /// CPU path. Returns the block and its MLP intermediate dimension.
    ///
    /// Unused by the forward loop, which runs the full-VRAM Q8_0 residency
    /// in [`crate::resident`] (`ResidentLmQ8`) instead. Retained
    /// deliberately for a future low-VRAM streaming residency mode — do not
    /// re-wire it into the forward path by accident.
    pub fn from_gguf_block(
        file: &GgufFile,
        block_idx: usize,
        hidden_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        stream: Option<&HipStream>,
    ) -> Result<(Self, usize), EncoderError> {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let name = |suffix: String| format!("blk.{block_idx}.{suffix}");

        let attn_q = load_lm_matrix_transposed(
            &name("attn_q.weight".to_string()),
            file,
            Some(hidden_dim),
            Some(q_dim),
            stream,
        )?;
        let attn_k = load_lm_matrix_transposed(
            &name("attn_k.weight".to_string()),
            file,
            Some(hidden_dim),
            Some(kv_dim),
            stream,
        )?;
        let attn_v = load_lm_matrix_transposed(
            &name("attn_v.weight".to_string()),
            file,
            Some(hidden_dim),
            Some(kv_dim),
            stream,
        )?;
        let attn_out = load_lm_matrix_transposed(
            &name("attn_out.weight".to_string()),
            file,
            Some(q_dim),
            Some(hidden_dim),
            stream,
        )?;

        // FFN intermediate dim from the gate weight's shape.
        let gate_span = file
            .tensor_file_span(&name("ffn_gate.weight".to_string()))
            .map_err(EncoderError::GgufError)?;
        let gate_shape = gate_span.0.shape_row_major();
        if gate_shape.len() != 2 || gate_shape[0] as usize == 0 {
            return Err(EncoderError::ContractViolation(format!(
                "blk.{block_idx}.ffn_gate.weight has invalid shape {gate_shape:?}"
            )));
        }
        let intermediate_dim = gate_shape[0] as usize;
        let ffn_gate = load_lm_matrix_transposed(
            &name("ffn_gate.weight".to_string()),
            file,
            Some(hidden_dim),
            Some(intermediate_dim),
            stream,
        )?;
        let ffn_up = load_lm_matrix_transposed(
            &name("ffn_up.weight".to_string()),
            file,
            Some(hidden_dim),
            Some(intermediate_dim),
            stream,
        )?;
        let ffn_down = load_lm_matrix_transposed(
            &name("ffn_down.weight".to_string()),
            file,
            Some(intermediate_dim),
            Some(hidden_dim),
            stream,
        )?;

        // Norm vectors: tiny, take the CPU path.
        let dequant_norm = |suffix: &str| -> Result<Vec<f32>, EncoderError> {
            file.tensor(&name(format!("{suffix}.weight")))
                .map_err(|_| EncoderError::MissingTensor(name(format!("{suffix}.weight"))))?
                .dequant_f32()
                .map_err(EncoderError::GgufError)
        };
        let attn_norm_bf16 = crate::gpu::cast_slice_bf16(&dequant_norm("attn_norm")?);
        let ffn_norm_bf16 = crate::gpu::cast_slice_bf16(&dequant_norm("ffn_norm")?);
        let (attn_norm, ffn_norm) = match stream {
            Some(s) => (
                GpuBuffer::from_host_slice_async(&attn_norm_bf16, s)?,
                GpuBuffer::from_host_slice_async(&ffn_norm_bf16, s)?,
            ),
            None => (
                GpuBuffer::from_host_slice(&attn_norm_bf16)?,
                GpuBuffer::from_host_slice(&ffn_norm_bf16)?,
            ),
        };
        let upload_optional_norm = |suffix: &str| -> Result<Option<GpuBuffer<bf16>>, EncoderError> {
            match file.tensor(&name(format!("{suffix}.weight"))) {
                Ok(tensor) => {
                    let values = crate::gpu::cast_slice_bf16(&tensor.dequant_f32()?);
                    let buffer = match stream {
                        Some(s) => GpuBuffer::from_host_slice_async(&values, s)?,
                        None => GpuBuffer::from_host_slice(&values)?,
                    };
                    Ok(Some(buffer))
                }
                Err(_) => Ok(None),
            }
        };
        let attn_q_norm = upload_optional_norm("attn_q_norm")?;
        let attn_k_norm = upload_optional_norm("attn_k_norm")?;

        let vram_bytes = (attn_q.len()
            + attn_k.len()
            + attn_v.len()
            + attn_out.len()
            + ffn_gate.len()
            + ffn_up.len()
            + ffn_down.len()
            + attn_norm.len()
            + ffn_norm.len()
            + attn_q_norm.as_ref().map_or(0, |b| b.len())
            + attn_k_norm.as_ref().map_or(0, |b| b.len()))
            * std::mem::size_of::<bf16>();

        Ok((
            Self {
                block_idx,
                attn_q,
                attn_k,
                attn_v,
                attn_out,
                ffn_gate,
                ffn_up,
                ffn_down,
                attn_norm,
                ffn_norm,
                attn_q_norm,
                attn_k_norm,
                vram_bytes,
            },
            intermediate_dim,
        ))
    }
}

/// Per-phase wall-clock breakdown (milliseconds) of the most recent
/// [`GpuLmRunner::forward_block`] call. Diagnostic only — the phase buckets
/// exist so a slow LM forward can be attributed to its exact segment from
/// the log instead of guessed at.
#[derive(Clone, Copy, Debug, Default)]
pub struct BlockPhasesMs {
    /// attn_norm device readback + host RMSNorm.
    pub norm: u64,
    /// h_norm upload + Q/K/V banded GEMMs (includes yield sync/sleeps).
    pub qkv: u64,
    /// Q/K/V device readback + bf16→f32 cast.
    pub qkv_rd: u64,
    /// q/k norm readbacks + host GQA attention with RoPE/QK-norm.
    pub attn: u64,
    /// context upload + attn_out GEMM + readback + first residual add.
    pub attn_out: u64,
    /// ffn_norm readback + upload + gate/up banded GEMMs + readbacks.
    pub ffn: u64,
    /// Host SwiGLU activation over seq_len × intermediate_dim.
    pub swiglu: u64,
    /// hidden upload + ffn_down GEMM + readback + residual + end-of-block yield.
    pub down: u64,
    /// Sum of all phases (whole block wall clock).
    pub total: u64,
}

/// Per-phase wall-clock breakdown (milliseconds) of the most recent
/// [`GpuLmRunner::forward_block_device`] call — the device-resident forward.
/// All phases run on the device; there are no host round-trips inside a
/// block. Diagnostic only, logged per layer by the resident forward loop.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceBlockPhasesMs {
    /// Attention RMSNorm (device).
    pub norm: u64,
    /// Q/K/V banded GEMMs.
    pub qkv: u64,
    /// QK-norm + M-RoPE + band loop (Kᵀ, QK, softmax, PV).
    pub attn: u64,
    /// attn_out GEMM + first residual add.
    pub attn_out: u64,
    /// FFN RMSNorm + gate/up banded GEMMs.
    pub ffn: u64,
    /// Device SwiGLU.
    pub swiglu: u64,
    /// ffn_down GEMM + second residual add.
    pub down: u64,
    /// Sum of all phases (whole block wall clock).
    pub total: u64,
}

/// Persistent device activation arena for the device-resident LM forward.
///
/// Allocated once per forward (fingerprinted on shape) and reused by every
/// block iteration: the hidden state `h` lives in VRAM for the whole
/// 36-block loop, all norms/activations/residuals run on the device, and no
/// buffer is allocated or read back per layer. This avoids the per-layer
/// `hipMalloc`/`hipFree` churn and host round-trips of the streaming
/// `forward_block` path (which stays for the small-model branch).
pub struct LmActivationArena {
    pub seq_len: usize,
    pub hidden_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub head_dim: usize,
    pub intermediate_dim: usize,
    /// Resident hidden state (bf16 residual chain, ping-pong with `h2`).
    pub h: GpuBuffer<bf16>,
    /// Post-attention residual staging (`h + attn_out`), then scratch.
    pub h2: GpuBuffer<bf16>,
    /// Scratch for the current RMSNorm output.
    pub normed: GpuBuffer<bf16>,
    pub q: GpuBuffer<bf16>,
    pub k: GpuBuffer<bf16>,
    pub v: GpuBuffer<bf16>,
    /// Q/K after per-head QK-norm + M-RoPE.
    pub qn: GpuBuffer<bf16>,
    pub kn: GpuBuffer<bf16>,
    /// Per-band Kᵀ staging.
    pub kt: GpuBuffer<bf16>,
    /// Attention scores, sized for the widest band.
    pub s: GpuBuffer<bf16>,
    pub ctx: GpuBuffer<bf16>,
    pub attn_out: GpuBuffer<bf16>,
    pub gate: GpuBuffer<bf16>,
    pub up: GpuBuffer<bf16>,
    pub act: GpuBuffer<bf16>,
    pub down: GpuBuffer<bf16>,
    /// M-RoPE tables ([seq_len, head_dim/2]), refreshed per forward.
    pub cos: GpuBuffer<f32>,
    pub sin: GpuBuffer<f32>,
    /// Causal tile table for the materialised attention path.
    pub tiles: GpuBuffer<u8>,
    /// Band plan matching `tiles` (depends only on `seq_len`).
    pub plan: AttnTilePlan,
    /// Deepstack addends staged per layer ([T, hidden] bf16, zeros outside
    /// the visual rows); applied (and consumed) before their layer.
    pub injections: [Option<GpuBuffer<bf16>>; 3],
}

/// Dispatches one logical row-band GEMM (or a band grid over `m`) without
/// touching the yield scheduler — the device-resident forward steps the
/// scheduler once per logical op, not once per band of that op.
///
/// Ring-safety identical to `GpuLmRunner::dispatch_banded_gemm`: every
/// launch is guarded with `TileSpec` bounds, band rows < 128.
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
        let band_height = 64u32;
        let mut start_row = 0u32;
        while start_row < m {
            let rows = band_height.min(m - start_row);
            let spec = TileSpec::banded(start_row, rows, n, 1)?;
            gemm_bf16_band(guard, &spec, a, b, c, m, n, k, start_row, rows, stream)?;
            start_row += rows;
        }
        Ok(())
    }
}

/// Adds two `[rows_total, cols]` device buffers through a band grid:
/// `c = a + b` row band by row band, every launch bounded (< 128 rows).
fn banded_add_rows(
    guard: &mut DispatchGuard,
    a: &GpuBuffer<bf16>,
    b: &GpuBuffer<bf16>,
    c: &mut GpuBuffer<bf16>,
    rows_total: usize,
    cols: usize,
    stream: Option<&HipStream>,
) -> Result<(), BackendError> {
    let band_rows = 64usize;
    let mut start = 0usize;
    while start < rows_total {
        let rows = band_rows.min(rows_total - start);
        let spec = TileSpec::banded(start as u32, rows as u32, cols as u32, 1)?;
        add_bf16_band(guard, &spec, a, b, c, start, rows, cols, stream)?;
        start += rows;
    }
    Ok(())
}

/// GPU execution runner enforcing Ring-Safety (`TileSpec` + `DispatchGuard`)
/// and cooperative yielding (`YieldScheduler`).
///
/// Two forward paths:
/// - `forward_block`: streaming host-`x` path (small-model branch and tests);
///   steps the scheduler per band launch.
/// - `forward_block_device` + `begin_device_forward`/`finish_device_forward`:
///   device-resident path (full-VRAM Q8 residency branch); `h` stays in VRAM
///   across the whole block loop, one scheduler step per logical op.
pub struct GpuLmRunner {
    pub guard: DispatchGuard,
    pub scheduler: YieldScheduler,
    pub stream: Option<HipStream>,
    /// Phase breakdown of the most recent [`GpuLmRunner::forward_block`];
    /// `None` until the first call. Callers log it per layer.
    pub last_phases: Option<BlockPhasesMs>,
    /// Phase breakdown of the most recent
    /// [`GpuLmRunner::forward_block_device`]; `None` until the first call.
    pub last_device_phases: Option<DeviceBlockPhasesMs>,
    /// Persistent device activation arena for the device-resident forward.
    /// `None` until `begin_device_forward`; freed with the runner.
    arena: Option<LmActivationArena>,
}

impl Default for GpuLmRunner {
    fn default() -> Self {
        Self::new(None)
    }
}

impl GpuLmRunner {
    pub fn new(stream: Option<HipStream>) -> Self {
        Self {
            guard: DispatchGuard::new(),
            scheduler: YieldScheduler::default(),
            stream,
            last_phases: None,
            last_device_phases: None,
            arena: None,
        }
    }

    pub fn new_with_yield_every(yield_every: u32, stream: Option<HipStream>) -> Self {
        Self {
            guard: DispatchGuard::new(),
            scheduler: YieldScheduler::new(yield_every),
            stream,
            last_phases: None,
            last_device_phases: None,
            arena: None,
        }
    }

    /// Dispatches matrix multiplication under ring-safety rules:
    /// If rows `m >= 128`, strictly breaks `m` into bands of size < 128 rows.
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
            self.scheduler.step_and_yield_hip(stream)?;
        } else {
            // Decompose into bands of 64 rows (< BAND_MIN_RESOLUTION=128)
            let band_height = 64u32;
            let mut start_row = 0u32;
            while start_row < m {
                let rows = band_height.min(m - start_row);
                let spec = TileSpec::banded(start_row, rows, n, 1)?;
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
                    rows,
                    stream,
                )?;
                self.scheduler.step_and_yield_hip(stream)?;
                start_row += rows;
            }
        }
        Ok(())
    }

    /// Runs GQA SDPA entirely on the GPU (materialised path, DiT pattern):
    /// per-head QK-norm (`rmsnorm_bf16` over the token-major `[T, H*D]`
    /// buffer as `[T*H, D]` rows with the shared weight), M-RoPE through the
    /// rotate-half `rope_3d_bf16` with the host cos/sin tables, one Kᵀ
    /// staging per band, then per query band: GQA batched QK GEMM →
    /// in-place band softmax → GQA batched PV GEMM writing the joint
    /// context rows. Requires the production config — causal, no padding
    /// mask, head_dim 128, q/k norms present (the GPU rmsnorm with a null
    /// weight still normalizes, the CPU reference skips entirely, so a
    /// missing norm must take the CPU path) — the caller gates this.
    ///
    /// Ring-safety: every guarded op launches with `TileSpec::banded`
    /// (rows < `BAND_MIN_RESOLUTION`), the band loop steps the
    /// `YieldScheduler` once per band, and every buffer stays far under the
    /// 64M-element dispatch cap. A hipBLASLt fallback (`Ok(false)`) fails
    /// loud: Q/K/V never reach the host on this path, so a silent CPU
    /// fallback is impossible.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_gqa_on_gpu(
        &mut self,
        d_q: &GpuBuffer<bf16>,
        d_k: &GpuBuffer<bf16>,
        d_v: &GpuBuffer<bf16>,
        block: &GpuLmBlock,
        seq_len: usize,
        cos_table: &[f32],
        sin_table: &[f32],
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<GpuBuffer<bf16>, EncoderError> {
        debug_assert_eq!(cos_table.len(), seq_len * head_dim / 2);
        let stream = self.stream.as_ref();

        // 1. Per-token M-RoPE tables from the host ([seq_len, head_dim/2]).
        let d_cos = GpuBuffer::from_host_slice(cos_table)?;
        let d_sin = GpuBuffer::from_host_slice(sin_table)?;

        // 2. Per-head QK-norm on device.
        let mut d_qn = GpuBuffer::<bf16>::alloc(seq_len * num_heads * head_dim)?;
        rmsnorm_bf16(
            d_q,
            block.attn_q_norm.as_ref(),
            &mut d_qn,
            seq_len * num_heads,
            head_dim,
            eps,
            stream,
        )?;
        let mut d_kn = GpuBuffer::<bf16>::alloc(seq_len * num_kv_heads * head_dim)?;
        rmsnorm_bf16(
            d_k,
            block.attn_k_norm.as_ref(),
            &mut d_kn,
            seq_len * num_kv_heads,
            head_dim,
            eps,
            stream,
        )?;

        // 3. M-RoPE, rotate-half pairing — one call per side (GQA: q and k
        // have different head counts, but the kernel indexes both with one).
        rope_3d_bf16(
            &mut d_qn, None, &d_cos, &d_sin, seq_len, 0, num_heads, head_dim, stream,
        )?;
        rope_3d_bf16(
            &mut d_kn,
            None,
            &d_cos,
            &d_sin,
            seq_len,
            0,
            num_kv_heads,
            head_dim,
            stream,
        )?;

        // 4. Causal tile plan: pure text rows (id -1) → mode-1 tiles (dense
        // prefix + in-tile triangle), band.width = start_row + rows.
        let image_ids = vec![-1i32; seq_len];
        let plan = build_attn_tiles(&image_ids, 127, ATTN_BQ);
        let tile_bytes: Vec<u8> = plan
            .tiles
            .iter()
            .flat_map(|tile| tile.to_le_bytes())
            .collect();
        let d_tiles = GpuBuffer::from_host_slice(&tile_bytes)?;
        let max_band_rows = plan.bands.iter().map(|band| band.rows).max().unwrap_or(0) as usize;

        let mut d_kt = GpuBuffer::<bf16>::alloc(seq_len * num_kv_heads * head_dim)?;
        let mut d_s = GpuBuffer::<bf16>::alloc(num_heads * max_band_rows * seq_len)?;
        let mut d_ctx = GpuBuffer::<bf16>::alloc(seq_len * num_heads * head_dim)?;

        // 5. Band loop: stage Kᵀ → GQA QK → band softmax → GQA PV.
        for band in &plan.bands {
            let (rows, width, q_start) = (
                band.rows as usize,
                band.width as usize,
                band.start_row as usize,
            );

            let spec_kt = TileSpec::banded(
                band.start_row,
                band.rows,
                (num_kv_heads * head_dim) as u32,
                1,
            )?;
            attention_transpose_kt_band(
                &mut self.guard,
                &spec_kt,
                &d_kn,
                &mut d_kt,
                q_start,
                rows,
                seq_len,
                num_kv_heads,
                head_dim,
                stream,
            )?;

            let spec = TileSpec::banded(band.start_row, band.rows, band.width, 1)?;
            let served = attention_matmul_qk_band_gqa(
                &mut self.guard,
                &spec,
                &d_qn,
                &d_kt,
                &mut d_s,
                rows,
                width,
                q_start,
                seq_len,
                num_heads,
                num_kv_heads,
                head_dim,
                stream,
            )?;
            if !served {
                return Err(EncoderError::ContractViolation(
                    "GQA attention: hipBLASLt cannot serve the QK band shape \
                     (KOKORIN_HIP_FALLBACK) — failing loud, Q/K/V are not on the host"
                        .to_string(),
                ));
            }
            attention_softmax_inplace(
                &mut self.guard,
                &spec,
                &mut d_s,
                None,
                None,
                &d_tiles,
                band.tile_offset,
                band.tile_count,
                rows,
                width,
                q_start,
                num_heads,
                head_dim,
                stream,
            )?;
            let served = attention_matmul_pv_band_gqa(
                &mut self.guard,
                &spec,
                &d_s,
                d_v,
                &mut d_ctx,
                rows,
                width,
                q_start,
                seq_len,
                num_heads,
                num_kv_heads,
                head_dim,
                stream,
            )?;
            if !served {
                return Err(EncoderError::ContractViolation(
                    "GQA attention: hipBLASLt cannot serve the PV band shape \
                     (KOKORIN_HIP_FALLBACK) — failing loud, Q/K/V are not on the host"
                        .to_string(),
                ));
            }
            self.scheduler.step_and_yield_hip(stream)?;
        }

        Ok(d_ctx)
    }

    /// Forward pass through one GPU LM transformer block with strict Ring-Safety.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block(
        &mut self,
        block: &GpuLmBlock,
        x: &mut [f32],
        seq_len: usize,
        cos_table: &[f32],
        sin_table: &[f32],
        hidden_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        intermediate_dim: usize,
        eps: f32,
        attention_mask: Option<&[bool]>,
        is_causal: bool,
    ) -> Result<(), EncoderError> {
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let t_block = std::time::Instant::now();
        let mut t_phase = std::time::Instant::now();

        // 1. Attention RMSNorm on host
        let attn_norm_weight = {
            let mut h = vec![bf16::ZERO; block.attn_norm.len()];
            block.attn_norm.copy_to_host(&mut h)?;
            cast_slice_f32(&h)
        };
        let h_norm = rms_norm(x, &attn_norm_weight, eps);
        let ms_norm = t_phase.elapsed().as_millis() as u64;

        // 2. Banded GEMM for Q, K, V on GPU
        t_phase = std::time::Instant::now();
        let h_norm_bf16 = cast_slice_bf16(&h_norm);
        let d_h_norm = GpuBuffer::from_host_slice(&h_norm_bf16)?;
        let mut d_q = GpuBuffer::<bf16>::alloc(seq_len * q_dim)?;
        let mut d_k = GpuBuffer::<bf16>::alloc(seq_len * kv_dim)?;
        let mut d_v = GpuBuffer::<bf16>::alloc(seq_len * kv_dim)?;

        self.dispatch_banded_gemm(
            &d_h_norm,
            &block.attn_q,
            &mut d_q,
            seq_len as u32,
            q_dim as u32,
            hidden_dim as u32,
        )?;
        self.dispatch_banded_gemm(
            &d_h_norm,
            &block.attn_k,
            &mut d_k,
            seq_len as u32,
            kv_dim as u32,
            hidden_dim as u32,
        )?;
        self.dispatch_banded_gemm(
            &d_h_norm,
            &block.attn_v,
            &mut d_v,
            seq_len as u32,
            kv_dim as u32,
            hidden_dim as u32,
        )?;
        let ms_qkv = t_phase.elapsed().as_millis() as u64;

        // 3. Attention context with GQA, QK-Norm, and RoPE. The GPU path
        // (materialised, DiT pattern) keeps Q/K/V and the context on the
        // device end-to-end; configs it does not implement take the CPU
        // reference path, logged loud per call.
        let use_gpu_attention = attention_mask.is_none()
            && is_causal
            && head_dim == ATTN_HEAD_DIM
            && block.attn_q_norm.is_some()
            && block.attn_k_norm.is_some();
        let (d_ctx_device, context_host, ms_qkv_rd, ms_attn) = if use_gpu_attention {
            t_phase = std::time::Instant::now();
            let d_ctx = self.attention_gqa_on_gpu(
                &d_q,
                &d_k,
                &d_v,
                block,
                seq_len,
                cos_table,
                sin_table,
                num_heads,
                num_kv_heads,
                head_dim,
                eps,
            )?;
            let ms = t_phase.elapsed().as_millis() as u64;
            (Some(d_ctx), None, 0, ms)
        } else {
            tracing::info!(
                "[LM] attn: GPU path unsupported for this config (mask/causal/head_dim/norms) — CPU reference attention"
            );
            t_phase = std::time::Instant::now();
            let mut q_bf16 = vec![bf16::ZERO; seq_len * q_dim];
            let mut k_bf16 = vec![bf16::ZERO; seq_len * kv_dim];
            let mut v_bf16 = vec![bf16::ZERO; seq_len * kv_dim];
            d_q.copy_to_host(&mut q_bf16)?;
            d_k.copy_to_host(&mut k_bf16)?;
            d_v.copy_to_host(&mut v_bf16)?;

            let q = cast_slice_f32(&q_bf16);
            let k = cast_slice_f32(&k_bf16);
            let v = cast_slice_f32(&v_bf16);
            let ms_rd = t_phase.elapsed().as_millis() as u64;

            t_phase = std::time::Instant::now();
            let q_norm_w = match &block.attn_q_norm {
                Some(b) => {
                    let mut host = vec![bf16::ZERO; b.len()];
                    b.copy_to_host(&mut host)?;
                    Some(cast_slice_f32(&host))
                }
                None => None,
            };
            let k_norm_w = match &block.attn_k_norm {
                Some(b) => {
                    let mut host = vec![bf16::ZERO; b.len()];
                    b.copy_to_host(&mut host)?;
                    Some(cast_slice_f32(&host))
                }
                None => None,
            };

            let context = attention_gqa_context_from_qkv(
                q,
                k,
                &v,
                q_norm_w.as_deref(),
                k_norm_w.as_deref(),
                cos_table,
                sin_table,
                seq_len,
                num_heads,
                num_kv_heads,
                head_dim,
                eps,
                attention_mask,
                is_causal,
            )?;
            let ms = t_phase.elapsed().as_millis() as u64;
            (None, Some(context), ms_rd, ms)
        };

        // 4. Banded GEMM for Attention Output on GPU
        t_phase = std::time::Instant::now();
        let d_ctx = match d_ctx_device {
            Some(buffer) => buffer,
            None => GpuBuffer::from_host_slice(&cast_slice_bf16(
                context_host
                    .as_deref()
                    .expect("CPU attention produced a context"),
            ))?,
        };
        let mut d_attn_out = GpuBuffer::<bf16>::alloc(seq_len * hidden_dim)?;

        self.dispatch_banded_gemm(
            &d_ctx,
            &block.attn_out,
            &mut d_attn_out,
            seq_len as u32,
            hidden_dim as u32,
            q_dim as u32,
        )?;

        let mut attn_out_bf16 = vec![bf16::ZERO; seq_len * hidden_dim];
        d_attn_out.copy_to_host(&mut attn_out_bf16)?;
        let attn_out = cast_slice_f32(&attn_out_bf16);

        // 5. First Residual
        for i in 0..x.len() {
            x[i] += attn_out[i];
        }
        let ms_attn_out = t_phase.elapsed().as_millis() as u64;

        // 6. FFN RMSNorm on host
        t_phase = std::time::Instant::now();
        let ffn_norm_weight = {
            let mut h = vec![bf16::ZERO; block.ffn_norm.len()];
            block.ffn_norm.copy_to_host(&mut h)?;
            cast_slice_f32(&h)
        };
        let ffn_norm = rms_norm(x, &ffn_norm_weight, eps);

        // 7. Banded GEMM for FFN Gate & Up on GPU
        let ffn_in_bf16 = cast_slice_bf16(&ffn_norm);
        let d_ffn_in = GpuBuffer::from_host_slice(&ffn_in_bf16)?;
        let mut d_gate = GpuBuffer::<bf16>::alloc(seq_len * intermediate_dim)?;
        let mut d_up = GpuBuffer::<bf16>::alloc(seq_len * intermediate_dim)?;

        self.dispatch_banded_gemm(
            &d_ffn_in,
            &block.ffn_gate,
            &mut d_gate,
            seq_len as u32,
            intermediate_dim as u32,
            hidden_dim as u32,
        )?;
        self.dispatch_banded_gemm(
            &d_ffn_in,
            &block.ffn_up,
            &mut d_up,
            seq_len as u32,
            intermediate_dim as u32,
            hidden_dim as u32,
        )?;

        let mut gate_bf16 = vec![bf16::ZERO; seq_len * intermediate_dim];
        let mut up_bf16 = vec![bf16::ZERO; seq_len * intermediate_dim];
        d_gate.copy_to_host(&mut gate_bf16)?;
        d_up.copy_to_host(&mut up_bf16)?;
        let ms_ffn = t_phase.elapsed().as_millis() as u64;

        // 8. SwiGLU activation
        t_phase = std::time::Instant::now();
        let mut hidden_bf16 = vec![bf16::ZERO; seq_len * intermediate_dim];
        for i in 0..gate_bf16.len() {
            let g = gate_bf16[i].to_f32();
            let u = up_bf16[i].to_f32();
            let silu_g = g / (1.0f32 + (-g).exp());
            hidden_bf16[i] = bf16::from_f32(silu_g * u);
        }
        let ms_swiglu = t_phase.elapsed().as_millis() as u64;

        // 9. Banded GEMM for FFN Down on GPU
        t_phase = std::time::Instant::now();
        let d_hidden = GpuBuffer::from_host_slice(&hidden_bf16)?;
        let mut d_down = GpuBuffer::<bf16>::alloc(seq_len * hidden_dim)?;

        self.dispatch_banded_gemm(
            &d_hidden,
            &block.ffn_down,
            &mut d_down,
            seq_len as u32,
            hidden_dim as u32,
            intermediate_dim as u32,
        )?;

        let mut down_bf16 = vec![bf16::ZERO; seq_len * hidden_dim];
        d_down.copy_to_host(&mut down_bf16)?;
        let ffn_out = cast_slice_f32(&down_bf16);

        // 10. Second Residual
        for i in 0..x.len() {
            x[i] += ffn_out[i];
        }

        // 11. End-of-block cooperative yield
        self.scheduler.step_and_yield_hip(self.stream.as_ref())?;

        let ms_down = t_phase.elapsed().as_millis() as u64;
        self.last_phases = Some(BlockPhasesMs {
            norm: ms_norm,
            qkv: ms_qkv,
            qkv_rd: ms_qkv_rd,
            attn: ms_attn,
            attn_out: ms_attn_out,
            ffn: ms_ffn,
            swiglu: ms_swiglu,
            down: ms_down,
            total: t_block.elapsed().as_millis() as u64,
        });

        Ok(())
    }

    /// Starts a device-resident forward: allocates (or reuses) the
    /// activation arena for this geometry, uploads the initial hidden state
    /// and the M-RoPE tables once. After this call the hidden state lives in
    /// VRAM; [`GpuLmRunner::forward_block_device`] runs each block entirely
    /// on the device and [`GpuLmRunner::finish_device_forward`] reads the
    /// result back once at the end.
    ///
    /// Ring-safety: arena allocations are not dispatches; every kernel
    /// launched later is guarded and banded as usual.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_device_forward(
        &mut self,
        h_host: &[f32],
        seq_len: usize,
        hidden_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        intermediate_dim: usize,
        cos_table: &[f32],
        sin_table: &[f32],
    ) -> Result<(), EncoderError> {
        debug_assert_eq!(h_host.len(), seq_len * hidden_dim);
        debug_assert_eq!(cos_table.len(), seq_len * head_dim / 2);
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let fingerprint = (
            seq_len,
            hidden_dim,
            q_dim,
            kv_dim,
            head_dim,
            intermediate_dim,
        );
        let needs_alloc = match &self.arena {
            Some(arena) => {
                (
                    arena.seq_len,
                    arena.hidden_dim,
                    arena.q_dim,
                    arena.kv_dim,
                    arena.head_dim,
                    arena.intermediate_dim,
                ) != fingerprint
            }
            None => true,
        };

        if needs_alloc {
            let t_alloc = std::time::Instant::now();
            // Causal tile plan: pure text rows (id -1) → mode-1 tiles, same
            // plan the materialised attention path has always used here.
            let image_ids = vec![-1i32; seq_len];
            let plan = build_attn_tiles(&image_ids, 127, ATTN_BQ);
            let tile_bytes: Vec<u8> = plan
                .tiles
                .iter()
                .flat_map(|tile| tile.to_le_bytes())
                .collect();
            let max_band_rows = plan.bands.iter().map(|band| band.rows).max().unwrap_or(0) as usize;

            let mat = |n: usize| GpuBuffer::<bf16>::alloc(n).map_err(EncoderError::from);
            let cos = GpuBuffer::from_host_slice(cos_table)?;
            let sin = GpuBuffer::from_host_slice(sin_table)?;
            let tiles = GpuBuffer::from_host_slice(&tile_bytes)?;
            let arena = LmActivationArena {
                seq_len,
                hidden_dim,
                q_dim,
                kv_dim,
                head_dim,
                intermediate_dim,
                h: mat(seq_len * hidden_dim)?,
                h2: mat(seq_len * hidden_dim)?,
                normed: mat(seq_len * hidden_dim)?,
                q: mat(seq_len * q_dim)?,
                k: mat(seq_len * kv_dim)?,
                v: mat(seq_len * kv_dim)?,
                qn: mat(seq_len * q_dim)?,
                kn: mat(seq_len * kv_dim)?,
                kt: mat(seq_len * kv_dim)?,
                s: mat(num_heads * max_band_rows * seq_len)?,
                ctx: mat(seq_len * q_dim)?,
                attn_out: mat(seq_len * hidden_dim)?,
                gate: mat(seq_len * intermediate_dim)?,
                up: mat(seq_len * intermediate_dim)?,
                act: mat(seq_len * intermediate_dim)?,
                down: mat(seq_len * hidden_dim)?,
                cos,
                sin,
                tiles,
                plan,
                injections: [None, None, None],
            };
            tracing::info!(
                "[LM] device-resident arena: 16 activation buffers + rope/tile tables, alloc {}ms",
                t_alloc.elapsed().as_millis()
            );
            self.arena = Some(arena);
        } else {
            // Same geometry: reuse the buffers, refresh the per-forward M-RoPE
            // tables (they depend on the prompt, not just the shape).
            let arena = self.arena.as_mut().expect("arena checked above");
            arena.cos.copy_from_host(cos_table)?;
            arena.sin.copy_from_host(sin_table)?;
        }

        let h_bf16 = cast_slice_bf16(h_host);
        self.arena
            .as_mut()
            .expect("arena allocated above")
            .h
            .copy_from_host(&h_bf16)?;
        Ok(())
    }

    /// Stages a deepstack addend (`[seq_len, hidden_dim]` bf16, zeros
    /// outside the visual rows) to be added into the resident hidden state
    /// before block `layer` (0..3). Replaces any addend staged for that
    /// layer; consumed by [`GpuLmRunner::apply_staged_injections`].
    pub fn stage_injection(
        &mut self,
        layer: usize,
        addend: GpuBuffer<bf16>,
    ) -> Result<(), EncoderError> {
        let slot = self
            .arena
            .as_mut()
            .ok_or_else(|| {
                EncoderError::ContractViolation(
                    "stage_injection: no activation arena — call begin_device_forward first"
                        .to_string(),
                )
            })?
            .injections
            .get_mut(layer)
            .ok_or_else(|| {
                EncoderError::ContractViolation(format!(
                    "stage_injection: layer {layer} out of range (deepstack targets blocks 0..3)"
                ))
            })?;
        *slot = Some(addend);
        Ok(())
    }

    /// Adds the addend staged for `layer` into the resident hidden state
    /// (banded device add, then pointer swap so `h` stays the resident
    /// buffer). No-op when nothing is staged for that layer.
    pub fn apply_staged_injections(&mut self, layer: usize) -> Result<(), EncoderError> {
        let GpuLmRunner {
            guard,
            scheduler,
            stream,
            arena,
            ..
        } = self;
        let arena = arena.as_mut().ok_or_else(|| {
            EncoderError::ContractViolation(
                "apply_staged_injections: no activation arena — call begin_device_forward first"
                    .to_string(),
            )
        })?;
        if layer >= arena.injections.len() {
            // Only blocks 0..3 can carry a deepstack addend; later layers
            // call through here as a trivial no-op.
            return Ok(());
        }
        let Some(addend) = arena.injections[layer].as_ref() else {
            return Ok(());
        };
        banded_add_rows(
            guard,
            &arena.h,
            addend,
            &mut arena.h2,
            arena.seq_len,
            arena.hidden_dim,
            stream.as_ref(),
        )?;
        std::mem::swap(&mut arena.h, &mut arena.h2);
        scheduler.step_and_yield_hip(stream.as_ref())?;
        Ok(())
    }

    /// Forward pass through one LM transformer block with the hidden state
    /// and every intermediate activation staying on the device (the
    /// full-VRAM Q8 residency branch). Requires
    /// [`GpuLmRunner::begin_device_forward`] first. Norms, SwiGLU and both
    /// residual adds run on the device — no host round-trip inside the
    /// block; the only scheduler steps are one per logical op.
    ///
    /// Ring-safety: every GEMM/add launch is guarded with band bounds
    /// (rows < `BAND_MIN_RESOLUTION`), identical to the streaming path.
    pub fn forward_block_device(
        &mut self,
        block: &GpuLmBlock,
        num_heads: usize,
        num_kv_heads: usize,
        eps: f32,
    ) -> Result<(), EncoderError> {
        let GpuLmRunner {
            guard,
            scheduler,
            stream,
            last_device_phases,
            arena,
            ..
        } = self;
        let stream = stream.as_ref();
        let arena = arena.as_mut().ok_or_else(|| {
            EncoderError::ContractViolation(
                "forward_block_device: no activation arena — call begin_device_forward first"
                    .to_string(),
            )
        })?;

        let seq_len = arena.seq_len;
        let hidden_dim = arena.hidden_dim;
        let q_dim = arena.q_dim;
        let kv_dim = arena.kv_dim;
        let intermediate_dim = arena.intermediate_dim;
        let head_dim = arena.head_dim;
        debug_assert_eq!(head_dim, ATTN_HEAD_DIM, "device path needs head_dim 128");
        let m = seq_len as u32;

        let t_block = std::time::Instant::now();
        let mut t_phase = std::time::Instant::now();

        // 1. Attention RMSNorm (device).
        rmsnorm_bf16(
            &arena.h,
            Some(&block.attn_norm),
            &mut arena.normed,
            seq_len,
            hidden_dim,
            eps,
            stream,
        )?;
        let ms_norm = t_phase.elapsed().as_millis() as u64;

        // 2. Q/K/V banded GEMMs (device, no readback).
        t_phase = std::time::Instant::now();
        banded_gemm_rows(
            guard,
            &arena.normed,
            &block.attn_q,
            &mut arena.q,
            m,
            q_dim as u32,
            hidden_dim as u32,
            stream,
        )?;
        scheduler.step_and_yield_hip(stream)?;
        banded_gemm_rows(
            guard,
            &arena.normed,
            &block.attn_k,
            &mut arena.k,
            m,
            kv_dim as u32,
            hidden_dim as u32,
            stream,
        )?;
        scheduler.step_and_yield_hip(stream)?;
        banded_gemm_rows(
            guard,
            &arena.normed,
            &block.attn_v,
            &mut arena.v,
            m,
            kv_dim as u32,
            hidden_dim as u32,
            stream,
        )?;
        scheduler.step_and_yield_hip(stream)?;
        let ms_qkv = t_phase.elapsed().as_millis() as u64;

        // 3. GQA attention, device end-to-end: per-head QK-norm, M-RoPE,
        // then the band loop (Kᵀ → QK → softmax → PV).
        t_phase = std::time::Instant::now();
        rmsnorm_bf16(
            &arena.q,
            block.attn_q_norm.as_ref(),
            &mut arena.qn,
            seq_len * num_heads,
            head_dim,
            eps,
            stream,
        )?;
        rmsnorm_bf16(
            &arena.k,
            block.attn_k_norm.as_ref(),
            &mut arena.kn,
            seq_len * num_kv_heads,
            head_dim,
            eps,
            stream,
        )?;
        rope_3d_bf16(
            &mut arena.qn,
            None,
            &arena.cos,
            &arena.sin,
            seq_len,
            0,
            num_heads,
            head_dim,
            stream,
        )?;
        rope_3d_bf16(
            &mut arena.kn,
            None,
            &arena.cos,
            &arena.sin,
            seq_len,
            0,
            num_kv_heads,
            head_dim,
            stream,
        )?;
        scheduler.step_and_yield_hip(stream)?;

        for band in &arena.plan.bands {
            let (rows, width, q_start) = (
                band.rows as usize,
                band.width as usize,
                band.start_row as usize,
            );

            let spec_kt = TileSpec::banded(band.start_row, band.rows, kv_dim as u32, 1)?;
            attention_transpose_kt_band(
                guard,
                &spec_kt,
                &arena.kn,
                &mut arena.kt,
                q_start,
                rows,
                seq_len,
                num_kv_heads,
                head_dim,
                stream,
            )?;

            let spec = TileSpec::banded(band.start_row, band.rows, band.width, 1)?;
            let served = attention_matmul_qk_band_gqa(
                guard,
                &spec,
                &arena.qn,
                &arena.kt,
                &mut arena.s,
                rows,
                width,
                q_start,
                seq_len,
                num_heads,
                num_kv_heads,
                head_dim,
                stream,
            )?;
            if !served {
                return Err(EncoderError::ContractViolation(
                    "GQA attention: hipBLASLt cannot serve the QK band shape \
                     (KOKORIN_HIP_FALLBACK) — failing loud, activations are device-resident"
                        .to_string(),
                ));
            }
            attention_softmax_inplace(
                guard,
                &spec,
                &mut arena.s,
                None,
                None,
                &arena.tiles,
                band.tile_offset,
                band.tile_count,
                rows,
                width,
                q_start,
                num_heads,
                head_dim,
                stream,
            )?;
            let served = attention_matmul_pv_band_gqa(
                guard,
                &spec,
                &arena.s,
                &arena.v,
                &mut arena.ctx,
                rows,
                width,
                q_start,
                seq_len,
                num_heads,
                num_kv_heads,
                head_dim,
                stream,
            )?;
            if !served {
                return Err(EncoderError::ContractViolation(
                    "GQA attention: hipBLASLt cannot serve the PV band shape \
                     (KOKORIN_HIP_FALLBACK) — failing loud, activations are device-resident"
                        .to_string(),
                ));
            }
        }
        scheduler.step_and_yield_hip(stream)?;
        let ms_attn = t_phase.elapsed().as_millis() as u64;

        // 4. attn_out GEMM + first residual add: h2 = h + attn_out(ctx).
        t_phase = std::time::Instant::now();
        banded_gemm_rows(
            guard,
            &arena.ctx,
            &block.attn_out,
            &mut arena.attn_out,
            m,
            hidden_dim as u32,
            q_dim as u32,
            stream,
        )?;
        scheduler.step_and_yield_hip(stream)?;
        banded_add_rows(
            guard,
            &arena.h,
            &arena.attn_out,
            &mut arena.h2,
            seq_len,
            hidden_dim,
            stream,
        )?;
        scheduler.step_and_yield_hip(stream)?;
        let ms_attn_out = t_phase.elapsed().as_millis() as u64;

        // 5. FFN RMSNorm + gate/up banded GEMMs.
        t_phase = std::time::Instant::now();
        rmsnorm_bf16(
            &arena.h2,
            Some(&block.ffn_norm),
            &mut arena.normed,
            seq_len,
            hidden_dim,
            eps,
            stream,
        )?;
        scheduler.step_and_yield_hip(stream)?;
        banded_gemm_rows(
            guard,
            &arena.normed,
            &block.ffn_gate,
            &mut arena.gate,
            m,
            intermediate_dim as u32,
            hidden_dim as u32,
            stream,
        )?;
        scheduler.step_and_yield_hip(stream)?;
        banded_gemm_rows(
            guard,
            &arena.normed,
            &block.ffn_up,
            &mut arena.up,
            m,
            intermediate_dim as u32,
            hidden_dim as u32,
            stream,
        )?;
        scheduler.step_and_yield_hip(stream)?;
        let ms_ffn = t_phase.elapsed().as_millis() as u64;

        // 6. SwiGLU on the device (gate/up never touch the host).
        t_phase = std::time::Instant::now();
        swiglu_bf16(&arena.gate, &arena.up, &mut arena.act, stream)?;
        scheduler.step_and_yield_hip(stream)?;
        let ms_swiglu = t_phase.elapsed().as_millis() as u64;

        // 7. ffn_down GEMM + second residual add, written back into `h`
        // for the next block.
        t_phase = std::time::Instant::now();
        banded_gemm_rows(
            guard,
            &arena.act,
            &block.ffn_down,
            &mut arena.down,
            m,
            hidden_dim as u32,
            intermediate_dim as u32,
            stream,
        )?;
        scheduler.step_and_yield_hip(stream)?;
        banded_add_rows(
            guard,
            &arena.h2,
            &arena.down,
            &mut arena.h,
            seq_len,
            hidden_dim,
            stream,
        )?;
        scheduler.step_and_yield_hip(stream)?;
        let ms_down = t_phase.elapsed().as_millis() as u64;

        *last_device_phases = Some(DeviceBlockPhasesMs {
            norm: ms_norm,
            qkv: ms_qkv,
            attn: ms_attn,
            attn_out: ms_attn_out,
            ffn: ms_ffn,
            swiglu: ms_swiglu,
            down: ms_down,
            total: t_block.elapsed().as_millis() as u64,
        });

        Ok(())
    }

    /// Ends a device-resident forward: reads the final hidden state back to
    /// the host (f32) and releases the staged deepstack addends. The arena
    /// itself stays allocated for the next forward of the same geometry.
    pub fn finish_device_forward(&mut self) -> Result<Vec<f32>, EncoderError> {
        let arena = self.arena.as_mut().ok_or_else(|| {
            EncoderError::ContractViolation(
                "finish_device_forward: no activation arena — call begin_device_forward first"
                    .to_string(),
            )
        })?;
        arena.injections = [None, None, None];
        let mut h_bf16 = vec![bf16::ZERO; arena.h.len()];
        arena.h.copy_to_host(&mut h_bf16)?;
        Ok(cast_slice_f32(&h_bf16))
    }

    /// Reference / Fallback probe for CPU validation.
    ///
    /// Executes the forward pass on host memory while rigorously validating all `TileSpec` bounds
    /// (strictly rejecting unbounded $M \ge 128$), incrementing `DispatchGuard`, stepping `YieldScheduler`,
    /// and checking ring-safety adherence without requiring active GPU hardware.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_block_cpu_probe(
        &mut self,
        block: &Qwen3VlLmBlock,
        x: &mut [f32],
        seq_len: usize,
        cos_table: &[f32],
        sin_table: &[f32],
        attention_mask: Option<&[bool]>,
        is_causal: bool,
    ) -> Result<(), EncoderError> {
        let q_dim = block.num_heads * block.head_dim;
        let kv_dim = block.num_kv_heads * block.head_dim;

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
                let band_height = 64u32;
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

        // 1. Attention Pre-Norm
        let h_norm = rms_norm(x, &block.attn_norm_weight, block.eps);

        // Simulate Q, K, V dispatches
        simulate_linear_dispatch(
            seq_len as u32,
            q_dim as u32,
            &mut self.guard,
            &mut self.scheduler,
        )?;
        simulate_linear_dispatch(
            seq_len as u32,
            kv_dim as u32,
            &mut self.guard,
            &mut self.scheduler,
        )?;
        simulate_linear_dispatch(
            seq_len as u32,
            kv_dim as u32,
            &mut self.guard,
            &mut self.scheduler,
        )?;

        let q = linear(&h_norm, &block.attn_q_weight, block.hidden_dim, q_dim);
        let k = linear(&h_norm, &block.attn_k_weight, block.hidden_dim, kv_dim);
        let v = linear(&h_norm, &block.attn_v_weight, block.hidden_dim, kv_dim);

        let context = attention_gqa_context_from_qkv(
            q,
            k,
            &v,
            block.attn_q_norm_weight.as_deref(),
            block.attn_k_norm_weight.as_deref(),
            cos_table,
            sin_table,
            seq_len,
            block.num_heads,
            block.num_kv_heads,
            block.head_dim,
            block.eps,
            attention_mask,
            is_causal,
        )?;

        simulate_linear_dispatch(
            seq_len as u32,
            block.hidden_dim as u32,
            &mut self.guard,
            &mut self.scheduler,
        )?;
        let attn_out = linear(&context, &block.attn_out_weight, q_dim, block.hidden_dim);

        for i in 0..x.len() {
            x[i] += attn_out[i];
        }

        // FFN Pre-Norm
        let ffn_norm = rms_norm(x, &block.ffn_norm_weight, block.eps);

        simulate_linear_dispatch(
            seq_len as u32,
            block.intermediate_dim as u32,
            &mut self.guard,
            &mut self.scheduler,
        )?;
        simulate_linear_dispatch(
            seq_len as u32,
            block.intermediate_dim as u32,
            &mut self.guard,
            &mut self.scheduler,
        )?;

        let gate = linear(
            &ffn_norm,
            &block.ffn_gate_weight,
            block.hidden_dim,
            block.intermediate_dim,
        );
        let up = linear(
            &ffn_norm,
            &block.ffn_up_weight,
            block.hidden_dim,
            block.intermediate_dim,
        );

        let mut act = vec![0.0f32; gate.len()];
        for i in 0..gate.len() {
            let g = gate[i];
            let silu_g = g / (1.0f32 + (-g).exp());
            act[i] = silu_g * up[i];
        }

        simulate_linear_dispatch(
            seq_len as u32,
            block.hidden_dim as u32,
            &mut self.guard,
            &mut self.scheduler,
        )?;
        let ffn_out = linear(
            &act,
            &block.ffn_down_weight,
            block.intermediate_dim,
            block.hidden_dim,
        );

        for i in 0..x.len() {
            x[i] += ffn_out[i];
        }

        self.scheduler.step();

        Ok(())
    }
}
