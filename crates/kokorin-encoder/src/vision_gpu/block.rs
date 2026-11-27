use crate::error::EncoderError;
use crate::vision::VisionConfig;
use half::bf16;
use kokorin_backend::{
    add_bf16_band, add_bias_cols_bf16_offset, attention_bf16_qkv_sections, gelu_tanh_bf16,
    gemm_bf16_band_offset, layernorm_bf16, rope_3d_bf16_qkv_sections_band, DispatchGuard,
    GpuBuffer, HipStream, TileSpec, YieldScheduler, BAND_MIN_RESOLUTION,
};

pub(crate) const GEMM_BAND_ROWS: u32 = 64;
pub(crate) const VISION_EPS: f32 = 1e-6;

/// Pre-allocated scratch activations on device.
pub(crate) struct GpuVisionActivations {
    pub rows: usize,
    pub x: GpuBuffer<bf16>,
    pub norm: GpuBuffer<bf16>,
    pub qkv: GpuBuffer<bf16>,
    pub attn: GpuBuffer<bf16>,
    pub proj: GpuBuffer<bf16>,
    pub res: GpuBuffer<bf16>,
    pub ffn: GpuBuffer<bf16>,
    pub ffn_act: GpuBuffer<bf16>,
}

impl GpuVisionActivations {
    pub fn alloc(rows: usize, hidden: usize, inter: usize) -> Result<Self, EncoderError> {
        Ok(Self {
            rows,
            x: GpuBuffer::alloc(rows * hidden)?,
            norm: GpuBuffer::alloc(rows * hidden)?,
            qkv: GpuBuffer::alloc(3 * rows * hidden)?,
            attn: GpuBuffer::alloc(rows * hidden)?,
            proj: GpuBuffer::alloc(rows * hidden)?,
            res: GpuBuffer::alloc(rows * hidden)?,
            ffn: GpuBuffer::alloc(rows * inter)?,
            ffn_act: GpuBuffer::alloc(rows * inter)?,
        })
    }
}

/// One transformer block's device-resident weights.
pub(crate) struct GpuVisionBlockWeights {
    pub qkv_w: GpuBuffer<bf16>,
    pub qkv_b: GpuBuffer<bf16>,
    pub out_w: GpuBuffer<bf16>,
    pub out_b: GpuBuffer<bf16>,
    pub gate_w: GpuBuffer<bf16>,
    pub gate_b: GpuBuffer<bf16>,
    pub down_w: GpuBuffer<bf16>,
    pub down_b: GpuBuffer<bf16>,
}

/// One banded GEMM chain through the guard:
/// `C[c_offset + r*n ..][rows, n] = A[a_offset + r*k ..][rows, k] @ B[b_offset ..][k, n]`
/// for row bands of [`GEMM_BAND_ROWS`]; the scheduler is stepped per band.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_banded_gemm(
    guard: &mut DispatchGuard,
    scheduler: &mut YieldScheduler,
    stream: Option<&HipStream>,
    a: &GpuBuffer<bf16>,
    a_offset: usize,
    b: &GpuBuffer<bf16>,
    b_offset: usize,
    c: &mut GpuBuffer<bf16>,
    c_offset: usize,
    m: u32,
    n: u32,
    k: u32,
) -> Result<(), EncoderError> {
    if m < BAND_MIN_RESOLUTION {
        let spec = TileSpec::full_frame(m, n, 1)?;
        gemm_bf16_band_offset(
            guard, &spec, a, a_offset, b, b_offset, c, c_offset, m, n, k, stream,
        )?;
        scheduler.step_and_yield_hip(stream)?;
    } else {
        let mut start_row = 0u32;
        while start_row < m {
            let rows = GEMM_BAND_ROWS.min(m - start_row);
            let spec = TileSpec::banded(start_row, rows, n, 1)?;
            let a_off = a_offset + (start_row as usize) * (k as usize);
            let c_off = c_offset + (start_row as usize) * (n as usize);
            gemm_bf16_band_offset(
                guard, &spec, a, a_off, b, b_offset, c, c_off, rows, n, k, stream,
            )?;
            scheduler.step_and_yield_hip(stream)?;
            start_row += rows;
        }
    }
    Ok(())
}

/// Adds a per-column bias to one row range of a row-major activation buffer
/// (banded through the guard; scheduler stepped per band).
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_bias_banded(
    guard: &mut DispatchGuard,
    scheduler: &mut YieldScheduler,
    stream: Option<&HipStream>,
    inout: &mut GpuBuffer<bf16>,
    inout_row_base: usize,
    bias: &GpuBuffer<bf16>,
    bias_offset: usize,
    rows: usize,
    cols: usize,
) -> Result<(), EncoderError> {
    let mut start = 0usize;
    while start < rows {
        let band_rows = (GEMM_BAND_ROWS as usize).min(rows - start);
        let spec = TileSpec::banded(start as u32, band_rows as u32, cols as u32, 1)?;
        let offset = (inout_row_base + start) * cols;
        guard.launch_fallible(&spec, || {
            add_bias_cols_bf16_offset(inout, offset, bias, bias_offset, band_rows, cols, stream)
        })?;
        scheduler.step_and_yield_hip(stream)?;
        start += band_rows;
    }
    Ok(())
}

/// One transformer block on GPU: affine-free LN -> sectioned QKV GEMMs +
/// bias -> banded vision 2D RoPE on q/k -> fused bidirectional attention ->
/// attn_out GEMM + bias -> residual -> affine-free LN -> gate GEMM + bias ->
/// GELU -> down GEMM + bias -> residual.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_block(
    block: &GpuVisionBlockWeights,
    act: &mut GpuVisionActivations,
    config: &VisionConfig,
    rope_tables: (&GpuBuffer<f32>, &GpuBuffer<f32>),
    guard: &mut DispatchGuard,
    scheduler: &mut YieldScheduler,
    stream: Option<&HipStream>,
) -> Result<(), EncoderError> {
    let hidden = config.hidden_dim;
    let inter = config.intermediate_dim;
    let t = act.rows;
    let weight_section = hidden * hidden;
    let (d_cos, d_sin) = rope_tables;

    // 1. Attention pre-LN (affine-free; affine folded into qkv weight/bias).
    layernorm_bf16(&act.x, &mut act.norm, t, hidden, VISION_EPS, stream)?;

    // 2. QKV: three contiguous [t, hidden] sections of one buffer.
    for section in 0..3usize {
        dispatch_banded_gemm(
            guard,
            scheduler,
            stream,
            &act.norm,
            0,
            &block.qkv_w,
            section * weight_section,
            &mut act.qkv,
            section * t * hidden,
            t as u32,
            hidden as u32,
            hidden as u32,
        )?;
        add_bias_banded(
            guard,
            scheduler,
            stream,
            &mut act.qkv,
            section * t,
            &block.qkv_b,
            section * hidden,
            t,
            hidden,
        )?;
    }

    // 2b. Vision 2D RoPE on q and k (v untouched), banded over token rows through the guard.
    {
        let mut start = 0usize;
        while start < t {
            let band_rows = (GEMM_BAND_ROWS as usize).min(t - start);
            let spec = TileSpec::banded(start as u32, band_rows as u32, hidden as u32, 1)?;
            rope_3d_bf16_qkv_sections_band(
                guard,
                &spec,
                &mut act.qkv,
                start * hidden,
                t * hidden + start * hidden,
                d_cos,
                start,
                d_sin,
                start,
                band_rows,
                config.num_heads,
                config.head_dim,
                stream,
            )?;
            scheduler.step_and_yield_hip(stream)?;
            start += band_rows;
        }
    }

    // 3. Bidirectional attention over the q/k/v sections (no repack).
    attention_bf16_qkv_sections(
        &act.qkv,
        &mut act.attn,
        t,
        hidden,
        config.num_heads,
        config.head_dim,
        stream,
    )?;
    scheduler.step_and_yield_hip(stream)?;

    // 4. Attention output projection + bias.
    dispatch_banded_gemm(
        guard,
        scheduler,
        stream,
        &act.attn,
        0,
        &block.out_w,
        0,
        &mut act.proj,
        0,
        t as u32,
        hidden as u32,
        hidden as u32,
    )?;
    add_bias_banded(
        guard,
        scheduler,
        stream,
        &mut act.proj,
        0,
        &block.out_b,
        0,
        t,
        hidden,
    )?;

    // 5. Residual 1: res = x + attn_proj.
    banded_add(
        guard,
        scheduler,
        stream,
        &act.x,
        &act.proj,
        &mut act.res,
        t,
        hidden,
    )?;

    // 6. FFN pre-LN.
    layernorm_bf16(&act.res, &mut act.norm, t, hidden, VISION_EPS, stream)?;

    // 7. Gate projection + bias (ffn_norm affine folded at load).
    dispatch_banded_gemm(
        guard,
        scheduler,
        stream,
        &act.norm,
        0,
        &block.gate_w,
        0,
        &mut act.ffn,
        0,
        t as u32,
        inter as u32,
        hidden as u32,
    )?;
    add_bias_banded(
        guard,
        scheduler,
        stream,
        &mut act.ffn,
        0,
        &block.gate_b,
        0,
        t,
        inter,
    )?;

    // 8. GELU (tanh approximation).
    gelu_tanh_bf16(&act.ffn, &mut act.ffn_act, t * inter, stream)?;
    scheduler.step_and_yield_hip(stream)?;

    // 9. Down projection + bias.
    dispatch_banded_gemm(
        guard,
        scheduler,
        stream,
        &act.ffn_act,
        0,
        &block.down_w,
        0,
        &mut act.proj,
        0,
        t as u32,
        hidden as u32,
        inter as u32,
    )?;
    add_bias_banded(
        guard,
        scheduler,
        stream,
        &mut act.proj,
        0,
        &block.down_b,
        0,
        t,
        hidden,
    )?;

    // 10. Residual 2: x = res + ffn_out.
    banded_add(
        guard, scheduler, stream, &act.res, &act.proj, &mut act.x, t, hidden,
    )?;

    // 11. Block-boundary cooperative yield step.
    scheduler.step_and_yield_hip(stream)?;
    Ok(())
}

/// Full-buffer banded elementwise add `c = a + b` (row bands through the
/// guard; scheduler stepped per band).
#[allow(clippy::too_many_arguments)]
pub(crate) fn banded_add(
    guard: &mut DispatchGuard,
    scheduler: &mut YieldScheduler,
    stream: Option<&HipStream>,
    a: &GpuBuffer<bf16>,
    b: &GpuBuffer<bf16>,
    c: &mut GpuBuffer<bf16>,
    rows: usize,
    cols: usize,
) -> Result<(), EncoderError> {
    let mut start = 0usize;
    while start < rows {
        let band_rows = (GEMM_BAND_ROWS as usize).min(rows - start);
        let spec = TileSpec::banded(start as u32, band_rows as u32, cols as u32, 1)?;
        add_bf16_band(guard, &spec, a, b, c, start, band_rows, cols, stream)?;
        scheduler.step_and_yield_hip(stream)?;
        start += band_rows;
    }
    Ok(())
}
