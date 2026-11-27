//! Full-VRAM Q8_0-resident LM loading for `kokorin-encoder`.
//!
//! Instead of the per-block streaming LM loader
//! (`gpu.rs::GpuLmBlock::from_gguf_block`), this module keeps the whole
//! text encoder's Q8_0 payloads in VRAM once, in their native disk packing
//! (no dequant, no host materialization), and each forward dequantizes +
//! transposes one block at a time from VRAM into a reusable bf16 scratch
//! set (`alloc_scratch` + `refill_block`). The streaming loader stays in
//! `gpu.rs` unused, reserved for a future low-VRAM mode; it is not called
//! from here.
//!
//! Weights policy: all seven per-block linear matrices MUST be
//! `GgmlDType::Q8_0`. Any other dtype fails loud naming the tensor and the
//! found dtype — there is no fallback dtype and no silent skip.
//!
//! Ring-safety: refill reuses the backend's `dequant_q8_0` and
//! `transpose_bf16` dispatches, one bounded dispatch per logical op. The
//! largest real matrix is 4096×12288 = 50,331,648 bf16 elements, under the
//! backend's 64M-element dispatch cap (`MAX_ELEMS_PER_DISPATCH`); norms are
//! small device-to-device copies. Load-time uploads stream through
//! `upload_file_range` in 16 MiB chunks, bounded like every other transfer.

use crate::error::EncoderError;
use crate::gpu::{cast_slice_bf16, GpuLmBlock};
use half::bf16;
use kokorin_backend::{
    dequant_q8_0, get_device_memory, transpose_bf16, upload_file_range, BackendError, GpuBuffer,
    HipStream, DEFAULT_CHUNK_BYTES,
};
use kokorin_gguf::{GgmlDType, GgufFile, TensorInfo};

/// Preflight margin added on top of the measured need: covers allocator
/// fragmentation and the runner-side per-forward activation buffers, which
/// are allocated after the resident payloads and scratch.
const PREFLIGHT_MARGIN_BYTES: u64 = 512 * 1024 * 1024; // 0.5 GiB

/// Per-block linear suffixes in fixed order; every resident array (validation
/// spans, raw Q8_0 payloads, dequant temps, transposed outputs) uses this
/// order.
const LINEAR_SUFFIXES: [&str; 7] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_out.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

/// `LINEAR_SUFFIXES` position of `ffn_gate.weight` — the shape that pins
/// `intermediate_dim`. The pairing is runtime-checked (fail-loud: no silent
/// wrong-shape derivation), see [`discover_intermediate_dim`].
const FFN_GATE_SPAN: usize = 4;

/// Architecture dims shared by every block (uniform model, checked loud).
#[derive(Clone, Copy, Debug)]
struct LmDims {
    hidden_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    intermediate_dim: usize,
}

/// Expected row-major shapes `(out_features, in_features)` of the 7 linears,
/// in `LINEAR_SUFFIXES` order.
fn expected_linear_shapes(dims: &LmDims) -> [(usize, usize); 7] {
    [
        (dims.q_dim, dims.hidden_dim),
        (dims.kv_dim, dims.hidden_dim),
        (dims.kv_dim, dims.hidden_dim),
        (dims.hidden_dim, dims.q_dim),
        (dims.intermediate_dim, dims.hidden_dim),
        (dims.intermediate_dim, dims.hidden_dim),
        (dims.hidden_dim, dims.intermediate_dim),
    ]
}

/// Header-only span of one validated linear matrix. Positional order is
/// `LINEAR_SUFFIXES`; the tensor name is not stored because every
/// validation failure already names the tensor loud at check time.
#[derive(Clone, Debug)]
struct MatrixSpan {
    offset: u64,
    byte_len: u64,
    out_features: usize,
    in_features: usize,
}

impl MatrixSpan {
    fn n_elements(&self) -> usize {
        self.out_features * self.in_features
    }
}

/// Validates one linear matrix against the resident contract: rank 2, Q8_0
/// dtype (loud, naming tensor + found dtype), element count aligned to the
/// 32-element Q8_0 block, and the expected row-major shape
/// `(out_features, in_features)`.
///
/// Mirrors the shape checks of `gpu.rs::load_lm_matrix_transposed`; the
/// uniform-model requirement means every block must match block 0's shapes,
/// so mismatch messages call that out.
///
/// The block-alignment check exists because `GgmlDType::byte_len` rounds a
/// partial tail block UP (ceil(n/32)×34 bytes), so the file stays
/// structurally readable, while the dequant kernel consumes whole blocks —
/// a misaligned tail would simply never be written into the scratch.
fn validate_linear_span(
    name: &str,
    info: &TensorInfo,
    expected: Option<(usize, usize)>,
) -> Result<(usize, usize), EncoderError> {
    let shape = info.shape_row_major();
    if shape.len() != 2 {
        return Err(EncoderError::ContractViolation(format!(
            "LM block weight '{name}' has rank {}, expected 2",
            shape.len()
        )));
    }
    if info.dtype != GgmlDType::Q8_0 {
        return Err(EncoderError::ContractViolation(format!(
            "resident VRAM path requires Q8_0 tensor '{name}', found {}",
            info.dtype.name()
        )));
    }
    if !info.n_elements().is_multiple_of(32) {
        return Err(EncoderError::ContractViolation(format!(
            "Q8_0 tensor '{name}' has {} elements, not a multiple of the 32-element Q8_0 block size — the partial tail block would dequantize to silent garbage",
            info.n_elements()
        )));
    }
    let (out_features, in_features) = (shape[0] as usize, shape[1] as usize);
    if let Some((expected_out, expected_in)) = expected {
        if in_features != expected_in {
            return Err(EncoderError::ContractViolation(format!(
                "LM block weight '{name}' has in_features {in_features}, expected {expected_in} (blocks must be uniform)"
            )));
        }
        if out_features != expected_out {
            return Err(EncoderError::ContractViolation(format!(
                "LM block weight '{name}' has out_features {out_features}, expected {expected_out} (blocks must be uniform)"
            )));
        }
    }
    Ok((out_features, in_features))
}

/// Looks up the header-only file spans of a block's 7 linear matrices.
fn lookup_linear_spans(
    file: &GgufFile,
    block_idx: usize,
) -> Result<[(&'static str, TensorInfo, u64, u64); 7], EncoderError> {
    let mut spans: [Option<(&'static str, TensorInfo, u64, u64)>; 7] = Default::default();
    for (slot, suffix) in spans.iter_mut().zip(LINEAR_SUFFIXES) {
        let name = format!("blk.{block_idx}.{suffix}");
        let (info, offset, byte_len) = file
            .tensor_file_span(&name)
            .map_err(EncoderError::GgufError)?;
        *slot = Some((suffix, info.clone(), offset, byte_len));
    }
    Ok(spans.map(|slot| slot.expect("all 7 linear spans are filled")))
}

/// Discovers the MLP intermediate dimension from block 0's `ffn_gate.weight`
/// row-major shape (mirrors `gpu.rs::GpuLmBlock::from_gguf_block`).
fn discover_intermediate_dim(
    spans: &[(&'static str, TensorInfo, u64, u64); 7],
) -> Result<usize, EncoderError> {
    let (suffix, info, ..) = &spans[FFN_GATE_SPAN];
    // Runtime check, not debug_assert: a future LINEAR_SUFFIXES reorder must
    // fail loud, never derive intermediate_dim from the wrong span silently.
    if *suffix != "ffn_gate.weight" {
        return Err(EncoderError::ContractViolation(format!(
            "resident loader bug: LINEAR_SUFFIXES[{FFN_GATE_SPAN}] is '{suffix}', expected 'ffn_gate.weight' — intermediate_dim must come from the gate weight's shape"
        )));
    }
    let shape = info.shape_row_major();
    if shape.len() != 2 || shape[0] == 0 {
        return Err(EncoderError::ContractViolation(format!(
            "blk.0.ffn_gate.weight has invalid shape {shape:?}"
        )));
    }
    Ok(shape[0] as usize)
}

/// Validates a block's 7 linear spans against the expected shapes and returns
/// their resolved spans (header only — no payload touched).
fn validate_block(
    block_idx: usize,
    spans: [(&'static str, TensorInfo, u64, u64); 7],
    expected: [(usize, usize); 7],
) -> Result<[MatrixSpan; 7], EncoderError> {
    let mut matrices: [Option<MatrixSpan>; 7] = Default::default();
    for ((slot, (suffix, info, offset, byte_len)), (out, input)) in
        matrices.iter_mut().zip(spans).zip(expected)
    {
        let name = format!("blk.{block_idx}.{suffix}");
        let (out_features, in_features) = validate_linear_span(&name, &info, Some((out, input)))?;
        *slot = Some(MatrixSpan {
            offset,
            byte_len,
            out_features,
            in_features,
        });
    }
    Ok(matrices.map(|slot| slot.expect("all 7 matrices are validated")))
}

/// Block 0 spans + dims: gate shape[0] fixes `intermediate_dim`, then all 7
/// shapes are pinned against the caller's attention geometry.
fn validate_block0(
    file: &GgufFile,
    hidden_dim: usize,
    q_dim: usize,
    kv_dim: usize,
) -> Result<(LmDims, [MatrixSpan; 7]), EncoderError> {
    let spans = lookup_linear_spans(file, 0)?;
    let intermediate_dim = discover_intermediate_dim(&spans)?;
    let dims = LmDims {
        hidden_dim,
        q_dim,
        kv_dim,
        intermediate_dim,
    };
    let matrices = validate_block(0, spans, expected_linear_shapes(&dims))?;
    Ok((dims, matrices))
}

/// CPU-dequantized values of one RMSNorm vector from the GGUF mapping.
/// The required norms (`attn_norm` / `ffn_norm`) fail loud with
/// `MissingTensor` (mirrors `GpuLmBlock::from_gguf_block`); the optional
/// q/k norms yield `None`.
fn required_norm_values(
    file: &GgufFile,
    block_idx: usize,
    suffix: &str,
) -> Result<Vec<f32>, EncoderError> {
    let name = format!("blk.{block_idx}.{suffix}.weight");
    let tensor = file
        .tensor(&name)
        .map_err(|_| EncoderError::MissingTensor(name.clone()))?;
    Ok(tensor.dequant_f32()?)
}

fn optional_norm_values(
    file: &GgufFile,
    block_idx: usize,
    suffix: &str,
) -> Result<Option<Vec<f32>>, EncoderError> {
    let name = format!("blk.{block_idx}.{suffix}.weight");
    match file.tensor(&name) {
        Ok(tensor) => Ok(Some(tensor.dequant_f32()?)),
        Err(_) => Ok(None),
    }
}

/// Uploads a norm vector (tiny, CPU-dequantized) as bf16 to VRAM.
fn upload_norm(values: &[f32]) -> Result<GpuBuffer<bf16>, EncoderError> {
    let bf16_vals = cast_slice_bf16(values);
    Ok(GpuBuffer::from_host_slice(&bf16_vals)?)
}

/// One bf16 scratch working set: dequant temp + transposed output (2
/// buffers × 2 bytes per element) sized from ONE block's uniform shapes,
/// plus that block's norm bf16 copies. The scratch is a single reusable
/// set handed to the runner — never one per layer.
fn scratch_need_bytes(block_linear_elements: u64, block_norm_bytes: u64) -> u64 {
    2 * 2 * block_linear_elements + block_norm_bytes
}

/// Total preflight bytes: resident Q8_0 payloads + resident norm bytes
/// (both summed across ALL layers) + ONE scratch working set (from block
/// 0's shapes, see [`scratch_need_bytes`]) + the fixed margin.
fn preflight_need_bytes(
    q8_bytes_total: u64,
    resident_norm_bytes: u64,
    block0_linear_elements: u64,
    block0_norm_bytes: u64,
) -> u64 {
    q8_bytes_total
        + resident_norm_bytes
        + scratch_need_bytes(block0_linear_elements, block0_norm_bytes)
        + PREFLIGHT_MARGIN_BYTES
}

fn bytes_as_gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// Preflight comparison: free VRAM must cover the measured need; the error
/// names both sides in GiB (resident payloads, scratch, margin, and what the
/// card actually reports free).
fn preflight_check(
    free_bytes: usize,
    need: u64,
    q8_bytes: u64,
    scratch_bytes: u64,
) -> Result<(), BackendError> {
    if (free_bytes as u64) < need {
        return Err(BackendError::AllocationFailed {
            bytes: need as usize,
            reason: format!(
                "full-VRAM Q8_0 residency needs {:.2} GiB free VRAM (resident Q8_0 {:.2} GiB + bf16 scratch {:.2} GiB + 0.5 GiB margin), found {:.2} GiB free",
                bytes_as_gib(need),
                bytes_as_gib(q8_bytes),
                bytes_as_gib(scratch_bytes),
                bytes_as_gib(free_bytes as u64),
            ),
        });
    }
    Ok(())
}

/// One LM block's raw Q8_0 payloads and resident norms, in
/// `LINEAR_SUFFIXES` order. The payloads are the exact on-disk Q8_0 bytes
/// (`n_elements / 32` blocks of 34 bytes); dequantization happens per block
/// at refill time on the GPU.
#[derive(Debug)]
struct ResidentLmBlockQ8 {
    q8: [GpuBuffer<u8>; 7],
    attn_norm: GpuBuffer<bf16>,
    ffn_norm: GpuBuffer<bf16>,
    attn_q_norm: Option<GpuBuffer<bf16>>,
    attn_k_norm: Option<GpuBuffer<bf16>>,
    q8_bytes: usize,
    norm_bytes: usize,
}

/// Full-VRAM Q8_0-resident text-encoder LM weights.
///
/// Owns only device buffers and dims (`'static`, no borrow of the
/// [`GgufFile`]). Dropping it frees all resident VRAM.
#[derive(Debug)]
pub struct ResidentLmQ8 {
    blocks: Vec<ResidentLmBlockQ8>,
    dims: LmDims,
    /// Per-block linear `(out_features, in_features)` in `LINEAR_SUFFIXES`
    /// order; uniform across blocks (enforced loud at load).
    shapes: [(usize, usize); 7],
    vram_bytes: usize,
}

/// Per-matrix dequant temps for [`ResidentScratch`]: one bf16 buffer per
/// linear, written by `dequant_q8_0` and read by `transpose_bf16` on every
/// refill. Private to this module — never handed to the runner.
struct TmpMatrices {
    linear: [GpuBuffer<bf16>; 7],
}

/// Reusable bf16 working set for one LM block: dequantized once per block
/// from the resident Q8_0 payloads, then handed to
/// `GpuLmRunner::forward_block`.
pub struct ResidentScratch {
    pub block: GpuLmBlock,
    tmp: TmpMatrices,
}

/// The 7 linear buffers of a `GpuLmBlock` as one array in `LINEAR_SUFFIXES`
/// order (disjoint field borrows).
fn block_matrices(block: &mut GpuLmBlock) -> [&mut GpuBuffer<bf16>; 7] {
    [
        &mut block.attn_q,
        &mut block.attn_k,
        &mut block.attn_v,
        &mut block.attn_out,
        &mut block.ffn_gate,
        &mut block.ffn_up,
        &mut block.ffn_down,
    ]
}

/// VRAM accounting for one scratch block, mirroring `GpuLmBlock::from_cpu`.
fn block_vram_bytes(block: &GpuLmBlock) -> usize {
    (block.attn_q.len()
        + block.attn_k.len()
        + block.attn_v.len()
        + block.attn_out.len()
        + block.ffn_gate.len()
        + block.ffn_up.len()
        + block.ffn_down.len()
        + block.attn_norm.len()
        + block.ffn_norm.len()
        + block.attn_q_norm.as_ref().map_or(0, |b| b.len())
        + block.attn_k_norm.as_ref().map_or(0, |b| b.len()))
        * std::mem::size_of::<bf16>()
}

/// Header-only result of the validation walk over all blocks: the per-block
/// spans to upload, the dims they pinned, and the byte totals the preflight
/// compares.
struct ResidentPlan {
    dims: LmDims,
    shapes: [(usize, usize); 7],
    spans: Vec<[MatrixSpan; 7]>,
    q8_bytes_total: u64,
    resident_norm_bytes: u64,
    block0_norm_bytes: u64,
    block0_linear_elements: u64,
}

impl ResidentPlan {
    /// Free-VRAM need of the full load: resident Q8_0 payloads + resident
    /// norms + ONE scratch working set + the fixed 0.5 GiB margin.
    fn need_bytes(&self) -> u64 {
        preflight_need_bytes(
            self.q8_bytes_total,
            self.resident_norm_bytes,
            self.block0_linear_elements,
            self.block0_norm_bytes,
        )
    }
}

/// Runs the header-only validation walk over all blocks (block 0 pins the
/// dims, every later block must match). No allocation, no payload touched.
fn plan_resident_load(
    file: &GgufFile,
    num_layers: usize,
    hidden_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<ResidentPlan, EncoderError> {
    if num_layers == 0 {
        return Err(EncoderError::ContractViolation(
            "resident LM load requires num_layers >= 1, got 0".to_string(),
        ));
    }
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;

    // Pass 1 — header-only validation walk: block 0 pins the dims, every
    // later block must match (uniform model). No allocation happens here.
    let (dims, block0) = validate_block0(file, hidden_dim, q_dim, kv_dim)?;
    let expected = expected_linear_shapes(&dims);
    let mut spans = Vec::with_capacity(num_layers);
    spans.push(block0);
    for l in 1..num_layers {
        let block_spans = lookup_linear_spans(file, l)?;
        spans.push(validate_block(l, block_spans, expected)?);
    }

    // Norm geometry: required per block, sized uniformly (the scratch
    // reuses fixed-size buffers across refills).
    let mut resident_norm_bytes: u64 = 0;
    let mut block0_norm_bytes: u64 = 0;
    for l in 0..num_layers {
        let mut block_norm_bytes: u64 = 0;
        for suffix in ["attn_norm", "ffn_norm"] {
            let name = format!("blk.{l}.{suffix}.weight");
            let (info, ..) = file
                .tensor_file_span(&name)
                .map_err(|_| EncoderError::MissingTensor(name.clone()))?;
            if info.n_elements() != hidden_dim as u64 {
                return Err(EncoderError::ContractViolation(format!(
                    "LM block weight '{name}' has {} elements, expected {hidden_dim}",
                    info.n_elements()
                )));
            }
            // Resident as bf16.
            block_norm_bytes += info.n_elements() * std::mem::size_of::<bf16>() as u64;
        }
        for suffix in ["attn_q_norm", "attn_k_norm"] {
            let name = format!("blk.{l}.{suffix}.weight");
            if let Ok((info, ..)) = file.tensor_file_span(&name) {
                block_norm_bytes += info.n_elements() * std::mem::size_of::<bf16>() as u64;
            }
        }
        resident_norm_bytes += block_norm_bytes;
        if l == 0 {
            block0_norm_bytes = block_norm_bytes;
        }
    }

    let mut q8_bytes_total: u64 = 0;
    for block in &spans {
        for matrix in block {
            q8_bytes_total += matrix.byte_len;
        }
    }
    let block0_linear_elements: u64 = spans[0]
        .iter()
        .map(|matrix| matrix.n_elements() as u64)
        .sum();

    Ok(ResidentPlan {
        dims,
        shapes: expected,
        spans,
        q8_bytes_total,
        resident_norm_bytes,
        block0_norm_bytes,
        block0_linear_elements,
    })
}

/// Manifest-derived VRAM need of the full-VRAM Q8_0 resident load, in bytes,
/// WITHOUT touching any payload or allocating: resident Q8_0 payloads
/// + resident norms + one bf16 scratch working set + the 0.5 GiB margin.
///
/// The phase-chain plan builder calls this at job start to size the embed
/// phase from the LM GGUF's own metadata — the same formula
/// [`ResidentLmQ8::from_gguf`] preflights against, so the plan and the load
/// can never disagree.
pub fn resident_need_bytes(
    file: &GgufFile,
    num_layers: usize,
    hidden_dim: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<u64, EncoderError> {
    Ok(plan_resident_load(
        file,
        num_layers,
        hidden_dim,
        num_heads,
        num_kv_heads,
        head_dim,
    )?
    .need_bytes())
}

impl ResidentLmQ8 {
    /// Uploads every LM block's Q8_0 payloads to VRAM in their native packing.
    /// `progress(block_idx, num_layers)` fires before each block's uploads.
    ///
    /// The 7 linears per block must be Q8_0 with the contract shapes
    /// (attn_q `[q_dim, hidden]`, attn_k/v `[kv_dim, hidden]`, attn_out
    /// `[hidden, q_dim]`, ffn_gate/up `[intermediate, hidden]`, ffn_down
    /// `[hidden, intermediate]`); `intermediate_dim` comes from block 0's
    /// `ffn_gate.weight` shape[0] and every block must agree (uniform model).
    /// A full preflight over header-only spans runs before any allocation and
    /// fails loud when free VRAM cannot hold resident payloads + one scratch
    /// set + a 0.5 GiB margin.
    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf(
        file: &GgufFile,
        num_layers: usize,
        hidden_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        mut progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<Self, EncoderError> {
        let plan = plan_resident_load(
            file,
            num_layers,
            hidden_dim,
            num_heads,
            num_kv_heads,
            head_dim,
        )?;
        let expected = plan.shapes;

        // Preflight: free VRAM must hold all resident payloads + ONE bf16
        // scratch working set + margin — measured before any allocation,
        // failing loud with both sides of the comparison.
        let need = plan.need_bytes();
        let (free_bytes, _total_bytes) = get_device_memory()?;
        preflight_check(
            free_bytes,
            need,
            plan.q8_bytes_total,
            scratch_need_bytes(plan.block0_linear_elements, plan.block0_norm_bytes),
        )?;

        // Pass 2 — uploads, block by block, after the budget is confirmed.
        let mut blocks = Vec::with_capacity(num_layers);
        for (l, block_spans) in plan.spans.iter().enumerate() {
            // Names the future wedge: this line is the boundary before block
            // l's uploads begin.
            if let Some(cb) = progress.as_deref_mut() {
                cb(l, num_layers);
            }
            let mut q8: [Option<GpuBuffer<u8>>; 7] = Default::default();
            let mut q8_bytes = 0usize;
            for (slot, matrix) in q8.iter_mut().zip(block_spans) {
                let raw = upload_file_range(
                    file.file(),
                    matrix.offset,
                    matrix.byte_len,
                    None,
                    DEFAULT_CHUNK_BYTES,
                )?;
                q8_bytes += raw.len();
                *slot = Some(raw);
            }
            let attn_norm = upload_norm(&required_norm_values(file, l, "attn_norm")?)?;
            let ffn_norm = upload_norm(&required_norm_values(file, l, "ffn_norm")?)?;
            let attn_q_norm = match optional_norm_values(file, l, "attn_q_norm")? {
                Some(values) => Some(upload_norm(&values)?),
                None => None,
            };
            let attn_k_norm = match optional_norm_values(file, l, "attn_k_norm")? {
                Some(values) => Some(upload_norm(&values)?),
                None => None,
            };
            let norm_bytes_block = (attn_norm.len()
                + ffn_norm.len()
                + attn_q_norm.as_ref().map_or(0, |b| b.len())
                + attn_k_norm.as_ref().map_or(0, |b| b.len()))
                * std::mem::size_of::<bf16>();
            blocks.push(ResidentLmBlockQ8 {
                q8: q8.map(|slot| slot.expect("all 7 payloads are uploaded")),
                attn_norm,
                ffn_norm,
                attn_q_norm,
                attn_k_norm,
                q8_bytes,
                norm_bytes: norm_bytes_block,
            });
        }

        let vram_bytes = blocks
            .iter()
            .map(|block| block.q8_bytes + block.norm_bytes)
            .sum();

        Ok(Self {
            blocks,
            dims: plan.dims,
            shapes: expected,
            vram_bytes,
        })
    }

    /// Number of resident LM blocks.
    pub fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    /// MLP intermediate dimension pinned from block 0's `ffn_gate.weight`.
    pub fn intermediate_dim(&self) -> usize {
        self.dims.intermediate_dim
    }

    /// Resident VRAM bytes: raw Q8_0 payloads + resident norm buffers.
    pub fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    /// Allocates the reusable bf16 working set once: a dequant temp and a
    /// transposed output per linear, plus norm buffers sized to block 0's
    /// norms (pre-filled from block 0, so the scratch is valid for block 0
    /// after `refill_block(0, ..)`). Optional q/k norm buffers start as
    /// `None` and are allocated lazily by `refill_block` when a block has
    /// them.
    pub fn alloc_scratch(
        &self,
        stream: Option<&HipStream>,
    ) -> Result<ResidentScratch, EncoderError> {
        let block0 = &self.blocks[0];
        let mut tmp_linear: [Option<GpuBuffer<bf16>>; 7] = Default::default();
        let mut transposed: [Option<GpuBuffer<bf16>>; 7] = Default::default();
        for i in 0..7 {
            let n = self.shapes[i].0 * self.shapes[i].1;
            tmp_linear[i] = Some(GpuBuffer::<bf16>::alloc(n)?);
            transposed[i] = Some(GpuBuffer::<bf16>::alloc(n)?);
        }
        let mut block = GpuLmBlock {
            block_idx: 0,
            attn_q: transposed[0].take().expect("allocated above"),
            attn_k: transposed[1].take().expect("allocated above"),
            attn_v: transposed[2].take().expect("allocated above"),
            attn_out: transposed[3].take().expect("allocated above"),
            ffn_gate: transposed[4].take().expect("allocated above"),
            ffn_up: transposed[5].take().expect("allocated above"),
            ffn_down: transposed[6].take().expect("allocated above"),
            attn_norm: GpuBuffer::<bf16>::alloc(block0.attn_norm.len())?,
            ffn_norm: GpuBuffer::<bf16>::alloc(block0.ffn_norm.len())?,
            attn_q_norm: None,
            attn_k_norm: None,
            vram_bytes: 0,
        };
        // Pre-fill the required norms from block 0 (device-to-device).
        copy_norm(&mut block.attn_norm, &block0.attn_norm, stream)?;
        copy_norm(&mut block.ffn_norm, &block0.ffn_norm, stream)?;

        block.vram_bytes = block_vram_bytes(&block);
        Ok(ResidentScratch {
            block,
            tmp: TmpMatrices {
                linear: tmp_linear.map(|slot| slot.expect("allocated above")),
            },
        })
    }

    /// Dequantizes + transposes block `block_idx`'s resident Q8_0 payloads
    /// into the scratch's reusable bf16 buffers and refreshes its norm
    /// buffers (device-to-device). All buffers are reused — the steady state
    /// performs no allocation.
    pub fn refill_block(
        &self,
        block_idx: usize,
        scratch: &mut ResidentScratch,
        stream: Option<&HipStream>,
    ) -> Result<(), EncoderError> {
        let resident = self.blocks.get(block_idx).ok_or_else(|| {
            EncoderError::ContractViolation(format!(
                "refill_block: block_idx {block_idx} out of range (num_layers {})",
                self.blocks.len()
            ))
        })?;

        for i in 0..7 {
            let (out_features, in_features) = self.shapes[i];
            let n = out_features * in_features;
            let tmp = &mut scratch.tmp.linear[i];
            dequant_q8_0(&resident.q8[i], tmp, n, stream)?;
            let matrix = &mut block_matrices(&mut scratch.block)[i];
            // In is row-major [height=out_features, width=in_features]; out
            // is [in_features, out_features] for contiguous GEMM.
            transpose_bf16(tmp, matrix, in_features, out_features, stream)?;
        }

        copy_norm(&mut scratch.block.attn_norm, &resident.attn_norm, stream)?;
        copy_norm(&mut scratch.block.ffn_norm, &resident.ffn_norm, stream)?;
        refill_optional_norm(&resident.attn_q_norm, &mut scratch.block.attn_q_norm)?;
        refill_optional_norm(&resident.attn_k_norm, &mut scratch.block.attn_k_norm)?;

        scratch.block.block_idx = block_idx;
        scratch.block.vram_bytes = block_vram_bytes(&scratch.block);
        Ok(())
    }
}

/// Copies one norm buffer device-to-device (small sync copy).
fn copy_norm(
    dst: &mut GpuBuffer<bf16>,
    src: &GpuBuffer<bf16>,
    stream: Option<&HipStream>,
) -> Result<(), EncoderError> {
    match stream {
        Some(s) => dst.copy_from_device_async(src, s)?,
        None => dst.copy_from_device(src)?,
    }
    Ok(())
}

/// Refreshes one optional norm slot: copies from the resident buffer,
/// allocating lazily on first use (or on a size change), or clears the slot
/// when the block lacks the norm.
fn refill_optional_norm(
    resident: &Option<GpuBuffer<bf16>>,
    slot: &mut Option<GpuBuffer<bf16>>,
) -> Result<(), EncoderError> {
    match resident {
        Some(src) => {
            let fits = slot.as_ref().is_some_and(|dst| dst.len() == src.len());
            if !fits {
                *slot = Some(GpuBuffer::<bf16>::alloc(src.len())?);
            }
            let dst = slot.as_mut().expect("destination just sized");
            dst.copy_from_device(src)?;
        }
        None => *slot = None,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear_info(out_features: u64, in_features: u64, dtype: GgmlDType) -> TensorInfo {
        TensorInfo {
            name: "blk.0.attn_q.weight".to_string(),
            dims_gguf: vec![in_features, out_features],
            dtype,
            dtype_id: dtype.id(),
            offset: 0,
        }
    }

    #[test]
    fn wrong_dtype_fails_loud_naming_tensor_and_dtype() {
        let info = linear_info(16, 16, GgmlDType::F32);
        let err = validate_linear_span("blk.0.attn_q.weight", &info, Some((16, 16))).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("resident VRAM path requires Q8_0 tensor"),
            "{message}"
        );
        assert!(message.contains("blk.0.attn_q.weight"), "{message}");
        assert!(message.contains("found f32"), "{message}");
    }

    #[test]
    fn q8_0_passes_validation() {
        let info = linear_info(4096, 12288, GgmlDType::Q8_0);
        let (out, input) =
            validate_linear_span("blk.0.attn_q.weight", &info, Some((4096, 12288))).unwrap();
        assert_eq!((out, input), (4096, 12288));
    }

    #[test]
    fn q8_0_partial_tail_block_fails_loud() {
        // 17 × 16 = 272 elements: byte_len rounds up to 9 whole blocks, so
        // the file stays structurally readable while a 16-element tail of
        // the dequantized matrix would never be written.
        let mut info = linear_info(16, 16, GgmlDType::Q8_0);
        info.dims_gguf = vec![16, 17];
        let err = validate_linear_span("blk.0.attn_q.weight", &info, Some((17, 16))).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("not a multiple of the 32-element Q8_0 block size"),
            "{message}"
        );
        assert!(message.contains("blk.0.attn_q.weight"), "{message}");
        assert!(message.contains("272 elements"), "{message}");
    }

    #[test]
    fn rank_one_linear_fails_loud() {
        let mut info = linear_info(16, 16, GgmlDType::Q8_0);
        info.dims_gguf = vec![256]; // 1-D
        let err = validate_linear_span("blk.0.attn_q.weight", &info, None).unwrap_err();
        assert!(err.to_string().contains("rank 1, expected 2"), "{}", err);
    }

    #[test]
    fn shape_mismatch_names_expected_values() {
        let info = linear_info(16, 8, GgmlDType::Q8_0); // in_features 8, expected 16
        let err = validate_linear_span("blk.1.attn_q.weight", &info, Some((16, 16))).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("in_features 8, expected 16"), "{message}");
        assert!(message.contains("blocks must be uniform"), "{message}");
    }

    #[test]
    fn expected_shapes_match_the_resident_contract() {
        let dims = LmDims {
            hidden_dim: 64,
            q_dim: 32,
            kv_dim: 16,
            intermediate_dim: 128,
        };
        assert_eq!(
            expected_linear_shapes(&dims),
            [
                (32, 64),  // attn_q
                (16, 64),  // attn_k
                (16, 64),  // attn_v
                (64, 32),  // attn_out
                (128, 64), // ffn_gate
                (128, 64), // ffn_up
                (64, 128), // ffn_down
            ]
        );
    }

    #[test]
    fn preflight_formula_is_resident_totals_plus_one_block_scratch_plus_margin() {
        let q8_total = 3 * 2448; // all layers
        let resident_norms = 3 * 96; // all layers
        let block0_elems = 2304;
        let block0_norms = 96;
        let need = preflight_need_bytes(q8_total, resident_norms, block0_elems, block0_norms);
        assert_eq!(
            need,
            q8_total
                + resident_norms
                + 2 * 2 * block0_elems
                + block0_norms
                + PREFLIGHT_MARGIN_BYTES
        );
    }

    #[test]
    fn preflight_scratch_term_is_constant_across_layers() {
        // Regression: the scratch is ONE reusable working set sized from the
        // uniform per-block shapes. Growing the layer count must grow the
        // need only by each extra block's resident bytes (q8 payload +
        // norms), never by another scratch copy — the per-layer-scratch bug
        // inflated `need` by ~4 bf16 matrices per extra block and rejected
        // loads that fit the card.
        let (q8_per_block, norms_per_block, elems_per_block) = (2448u64, 96u64, 2304u64);
        let need = |layers: u64| {
            preflight_need_bytes(
                layers * q8_per_block,
                layers * norms_per_block,
                elems_per_block,
                norms_per_block,
            )
        };
        assert_eq!(
            need(8) - need(1),
            7 * (q8_per_block + norms_per_block),
            "delta over 7 extra layers must be exactly their resident bytes"
        );
        // And the scratch+margin part must be identical for both loads.
        assert_eq!(
            need(8) - 8 * (q8_per_block + norms_per_block),
            need(1) - (q8_per_block + norms_per_block),
        );
    }

    #[test]
    fn preflight_check_rejects_and_names_both_sides() {
        let need = 2 * 1024 * 1024 * 1024;
        let err = preflight_check(1024 * 1024 * 1024, need, 1_500_000_000, 400_000_000)
            .expect_err("free < need must fail");
        match err {
            BackendError::AllocationFailed { bytes, reason } => {
                assert_eq!(bytes, need as usize);
                assert!(reason.contains("needs 2.00 GiB free VRAM"), "{reason}");
                assert!(reason.contains("bf16 scratch 0.37 GiB"), "{reason}");
                assert!(reason.contains("0.5 GiB margin"), "{reason}");
                assert!(reason.contains("found 1.00 GiB free"), "{reason}");
            }
            other => panic!("expected AllocationFailed, got {other:?}"),
        }
    }

    #[test]
    fn preflight_check_accepts_when_free_covers_need() {
        let need: u64 = 2 * 1024 * 1024 * 1024;
        preflight_check(3 * 1024 * 1024 * 1024, need, need, 0).expect("free >= need must pass");
    }

    #[test]
    fn n_elements_follows_row_major_shape() {
        let span = MatrixSpan {
            offset: 0,
            byte_len: 4096 * 12288 / 32 * 34,
            out_features: 4096,
            in_features: 12288,
        };
        assert_eq!(span.n_elements(), 50_331_648); // < 64M dispatch cap
    }
}
