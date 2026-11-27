use super::block::{
    add_bias_banded, dispatch_banded_gemm, forward_block, GpuVisionActivations,
    GpuVisionBlockWeights, GEMM_BAND_ROWS, VISION_EPS,
};
use super::folding::{
    fold_ln_affine_into_gemm, fold_patch_embed_temporal, permute_ln_affine_for_unshuffle,
    VISION_MAX_POS_ROWS,
};
use crate::error::EncoderError;
use crate::gpu::transpose_and_cast_bf16;
use crate::vision::{
    bilinear_pos_embed_rows, extract_patch_matrix, layer_norm, spatial_unshuffle_2x2,
    vision_num_grid_per_side, vision_rope_tables, VisionConfig, VisionOutput, VISION_ROPE_THETA,
};
use half::bf16;
use kokorin_backend::{
    add_bf16_band, gelu_tanh_bf16, transpose_bf16, DispatchGuard, GpuBuffer, HipStream, TileSpec,
    YieldScheduler,
};
use kokorin_gguf::GgufFile;

/// Converts a raw bf16 payload (little-endian bit patterns) to host values.
fn bf16_vec_from_raw(bytes: &[u8], name: &str) -> Result<Vec<bf16>, EncoderError> {
    if !bytes.len().is_multiple_of(2) {
        return Err(EncoderError::ContractViolation(format!(
            "tensor '{name}': raw bf16 payload has {} bytes, not even",
            bytes.len()
        )));
    }
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| bf16::from_bits(u16::from_le_bytes(*pair)))
        .collect())
}

/// Reads a tensor as raw bf16, mapping `TensorNotFound` to the encoder's `MissingTensor`.
fn raw_bf16(file: &GgufFile, name: &str) -> Result<Vec<bf16>, EncoderError> {
    let (_info, bytes) = file.tensor_bf16_bytes(name).map_err(|e| match e {
        kokorin_gguf::Error::TensorNotFound(missing) => EncoderError::MissingTensor(missing),
        other => EncoderError::GgufError(other),
    })?;
    bf16_vec_from_raw(bytes, name)
}

/// Like [`raw_bf16`] but `Ok(None)` only when the tensor is absent; every other gguf error stays loud.
fn raw_bf16_opt(file: &GgufFile, name: &str) -> Result<Option<Vec<bf16>>, EncoderError> {
    match file.tensor_bf16_bytes(name) {
        Ok((_info, bytes)) => Ok(Some(bf16_vec_from_raw(bytes, name)?)),
        Err(kokorin_gguf::Error::TensorNotFound(_)) => Ok(None),
        Err(other) => Err(EncoderError::GgufError(other)),
    }
}

/// Reads a tensor as bf16 and promotes to f32.
fn raw_f32(file: &GgufFile, name: &str) -> Result<Vec<f32>, EncoderError> {
    Ok(raw_bf16(file, name)?.iter().map(|&v| v.to_f32()).collect())
}

/// Uploads a host `[in_features, out_features]` (K-major) bf16 matrix.
fn upload_k_major(host: &[bf16]) -> Result<GpuBuffer<bf16>, EncoderError> {
    Ok(GpuBuffer::from_host_slice(host)?)
}

/// Uploads raw bf16 bytes and transposes row-major `[out, in]` to `[in, out]` on the GPU.
fn load_raw_matrix_transposed(
    file: &GgufFile,
    name: &str,
) -> Result<(GpuBuffer<bf16>, usize, usize), EncoderError> {
    let (info, bytes) = file.tensor_bf16_bytes(name).map_err(|e| match e {
        kokorin_gguf::Error::TensorNotFound(missing) => EncoderError::MissingTensor(missing),
        other => EncoderError::GgufError(other),
    })?;
    let shape = info.shape_row_major();
    if shape.len() != 2 {
        return Err(EncoderError::ContractViolation(format!(
            "tensor '{name}' has rank {}, expected a 2-D matrix",
            shape.len()
        )));
    }
    let (out_features, in_features) = (shape[0] as usize, shape[1] as usize);
    let host_linear = bf16_vec_from_raw(bytes, name)?;
    if host_linear.len() != out_features * in_features {
        return Err(EncoderError::ContractViolation(format!(
            "tensor '{name}': {} bf16 elements != shape [{out_features}, {in_features}]",
            host_linear.len()
        )));
    }
    let dev_linear = GpuBuffer::from_host_slice(&host_linear)?;
    let mut dev_transposed = GpuBuffer::<bf16>::alloc(out_features * in_features)?;
    transpose_bf16(
        &dev_linear,
        &mut dev_transposed,
        in_features,
        out_features,
        None,
    )?;
    Ok((dev_transposed, in_features, out_features))
}

/// Downloads a device bf16 buffer to host f32.
fn download_f32(buf: &GpuBuffer<bf16>) -> Result<Vec<f32>, EncoderError> {
    Ok(buf.to_vec()?.iter().map(|&v| v.to_f32()).collect())
}

/// Merger / deepstack projection head, bf16-resident.
struct GpuMergerHead {
    fold_before_unshuffle: bool,
    fc1_w: GpuBuffer<bf16>,
    fc1_b: GpuBuffer<bf16>,
    fc2_w: GpuBuffer<bf16>,
    fc2_b: GpuBuffer<bf16>,
    fc1_out_dim: usize,
    out_dim: usize,
}

/// All buffers owned by the tower on the device.
struct GpuTowerDevice {
    patch_w: GpuBuffer<bf16>,
    patch_b: GpuBuffer<bf16>,
    pos_embed_host: Option<Vec<bf16>>,
    blocks: Vec<GpuVisionBlockWeights>,
    merger: GpuMergerHead,
    deepstack: [GpuMergerHead; 3],
}

/// GPU (bf16-resident) vision tower for Qwen3-VL.
pub struct GpuVisionTower {
    pub config: VisionConfig,
    device: Option<GpuTowerDevice>,
    scheduler: YieldScheduler,
    guard: DispatchGuard,
    stream: Option<HipStream>,
    vram_bytes: usize,
}

impl GpuVisionTower {
    /// Loads the tower from an open `mmproj` GGUF file straight into VRAM as raw bf16.
    pub fn from_gguf(file: &GgufFile, yield_every: u32) -> Result<Self, EncoderError> {
        let meta = file.meta();

        let num_layers = meta
            .metadata("clip.vision.block_count")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(27);
        let hidden_dim = meta
            .metadata("clip.vision.embedding_length")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(1152);
        let patch_size = meta
            .metadata("clip.vision.patch_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(16);
        let num_heads = meta
            .metadata("clip.vision.attention.head_count")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                if hidden_dim == 1152 {
                    16
                } else {
                    (hidden_dim / 72).max(1)
                }
            });
        let head_dim = hidden_dim / num_heads;

        // 1. Patch embed: temporal fold -> [hidden, ps*ps*in_ch], K-major upload.
        let (pe_info, pe_bytes) = file
            .tensor_bf16_bytes("v.patch_embed.weight")
            .map_err(|e| match e {
                kokorin_gguf::Error::TensorNotFound(missing) => {
                    EncoderError::MissingTensor(missing)
                }
                other => EncoderError::GgufError(other),
            })?;
        let pe_shape: Vec<usize> = pe_info
            .shape_row_major()
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let (pe_hidden, in_channels, temporal_patch_size, weight_ps) = match pe_shape.as_slice() {
            [hidden, in_ch, tps, ps_w, ps_h] if ps_w == ps_h => (*hidden, *in_ch, *tps, *ps_w),
            [hidden, in_ch, ps_w, ps_h] if ps_w == ps_h => (*hidden, *in_ch, 1, *ps_w),
            other => {
                return Err(EncoderError::ContractViolation(format!(
                    "v.patch_embed.weight must be [hidden, in_channels, (tps,) ps, ps], got shape {other:?}"
                )));
            }
        };
        if pe_hidden != hidden_dim || weight_ps != patch_size {
            return Err(EncoderError::ContractViolation(format!(
                "v.patch_embed.weight shape {pe_shape:?} disagrees with metadata hidden {hidden_dim} / patch_size {patch_size}"
            )));
        }
        let pe_host_f32 = bf16_vec_from_raw(pe_bytes, "v.patch_embed.weight")?
            .iter()
            .map(|&v| v.to_f32())
            .collect::<Vec<_>>();
        let patch_folded = fold_patch_embed_temporal(
            &pe_host_f32,
            hidden_dim,
            in_channels,
            temporal_patch_size,
            patch_size,
        )?;
        let patch_w = upload_k_major(&transpose_and_cast_bf16(
            &patch_folded,
            patch_size * patch_size * in_channels,
            hidden_dim,
        ))?;
        let patch_b = upload_k_major(&raw_bf16(file, "v.patch_embed.bias")?)?;

        // 2. Position embed
        let pos_embed_host = match raw_bf16_opt(file, "v.pos_embed.weight")? {
            Some(pos) => {
                if pos.len() % hidden_dim != 0 {
                    return Err(EncoderError::ContractViolation(format!(
                        "v.pos_embed.weight len {} is not a multiple of hidden ({hidden_dim})",
                        pos.len()
                    )));
                }
                vision_num_grid_per_side(pos.len() / hidden_dim)?;
                Some(pos)
            }
            None => None,
        };

        // 3. Transformer blocks
        let mut blocks = Vec::with_capacity(num_layers);
        let mut intermediate_dim = 0usize;
        for i in 0..num_layers {
            let prefix = format!("v.blk.{i}");

            let attn_norm_w = raw_f32(file, &format!("{prefix}.attn_norm.weight"))?;
            let attn_norm_b = raw_f32(file, &format!("{prefix}.attn_norm.bias"))?;
            let ffn_norm_w = raw_f32(file, &format!("{prefix}.ffn_norm.weight"))?;
            let ffn_norm_b = raw_f32(file, &format!("{prefix}.ffn_norm.bias"))?;

            let qkv_w_f32 = raw_f32(file, &format!("{prefix}.attn_qkv.weight"))?;
            let qkv_b_f32 = raw_f32(file, &format!("{prefix}.attn_qkv.bias"))?;
            if qkv_w_f32.len() != 3 * hidden_dim * hidden_dim {
                return Err(EncoderError::ContractViolation(format!(
                    "{prefix}.attn_qkv.weight len {} != 3 * hidden^2 ({})",
                    qkv_w_f32.len(),
                    3 * hidden_dim * hidden_dim
                )));
            }
            let (qkv_w_folded, qkv_b_folded) =
                fold_ln_affine_into_gemm(&qkv_w_f32, Some(&qkv_b_f32), &attn_norm_w, &attn_norm_b)?;
            let mut qkv_host = Vec::with_capacity(3 * hidden_dim * hidden_dim);
            for section in 0..3 {
                let rows = &qkv_w_folded
                    [section * hidden_dim * hidden_dim..(section + 1) * hidden_dim * hidden_dim];
                qkv_host.extend_from_slice(&transpose_and_cast_bf16(rows, hidden_dim, hidden_dim));
            }
            let qkv_w = upload_k_major(&qkv_host)?;
            let qkv_b = upload_k_major(
                &qkv_b_folded
                    .iter()
                    .map(|&v| bf16::from_f32(v))
                    .collect::<Vec<_>>(),
            )?;

            let (out_w, out_in, out_out) =
                load_raw_matrix_transposed(file, &format!("{prefix}.attn_out.weight"))?;
            if out_in != hidden_dim || out_out != hidden_dim {
                return Err(EncoderError::ContractViolation(format!(
                    "{prefix}.attn_out.weight is [{out_out}, {out_in}], expected [{hidden_dim}, {hidden_dim}]"
                )));
            }
            let out_b = upload_k_major(&raw_bf16(file, &format!("{prefix}.attn_out.bias"))?)?;

            let gate_w_f32 = raw_f32(file, &format!("{prefix}.ffn_gate.weight"))?;
            if gate_w_f32.len() % hidden_dim != 0 {
                return Err(EncoderError::ContractViolation(format!(
                    "{prefix}.ffn_gate.weight len {} is not a multiple of hidden ({hidden_dim})",
                    gate_w_f32.len()
                )));
            }
            let block_intermediate = gate_w_f32.len() / hidden_dim;
            if i == 0 {
                intermediate_dim = block_intermediate;
            } else if block_intermediate != intermediate_dim {
                return Err(EncoderError::ContractViolation(format!(
                    "{prefix}.ffn_gate has intermediate dim {block_intermediate}, block 0 declared {intermediate_dim}"
                )));
            }
            let gate_bias_f32 = raw_f32(file, &format!("{prefix}.ffn_gate.bias"))?;
            let (gate_w_folded, gate_b_folded) = fold_ln_affine_into_gemm(
                &gate_w_f32,
                Some(&gate_bias_f32),
                &ffn_norm_w,
                &ffn_norm_b,
            )?;
            let gate_w = upload_k_major(&transpose_and_cast_bf16(
                &gate_w_folded,
                hidden_dim,
                intermediate_dim,
            ))?;
            let gate_b = upload_k_major(
                &gate_b_folded
                    .iter()
                    .map(|&v| bf16::from_f32(v))
                    .collect::<Vec<_>>(),
            )?;

            let (down_w, down_in, down_out) =
                load_raw_matrix_transposed(file, &format!("{prefix}.ffn_down.weight"))?;
            if down_in != intermediate_dim || down_out != hidden_dim {
                return Err(EncoderError::ContractViolation(format!(
                    "{prefix}.ffn_down.weight is [{down_out}, {down_in}], expected [{hidden_dim}, {intermediate_dim}]"
                )));
            }
            let down_b = upload_k_major(&raw_bf16(file, &format!("{prefix}.ffn_down.bias"))?)?;

            blocks.push(GpuVisionBlockWeights {
                qkv_w,
                qkv_b,
                out_w,
                out_b,
                gate_w,
                gate_b,
                down_w,
                down_b,
            });
        }

        // 4. Merger + deepstack heads
        let merger = Self::load_head(file, "v.merger", hidden_dim)?;
        let deepstack = [
            Self::load_head(file, "v.deepstack.0", hidden_dim)?,
            Self::load_head(file, "v.deepstack.1", hidden_dim)?,
            Self::load_head(file, "v.deepstack.2", hidden_dim)?,
        ];
        if merger.out_dim != deepstack[0].out_dim {
            return Err(EncoderError::ContractViolation(format!(
                "merger out_dim {} != deepstack out_dim {}",
                merger.out_dim, deepstack[0].out_dim
            )));
        }

        let device = GpuTowerDevice {
            patch_w,
            patch_b,
            pos_embed_host,
            blocks,
            merger,
            deepstack,
        };
        let vram_bytes = device_vram_bytes(&device);

        let config = VisionConfig {
            hidden_dim,
            intermediate_dim,
            num_heads,
            head_dim,
            num_layers,
            patch_size,
            temporal_patch_size: 2,
            in_channels,
            out_dim: device.merger.out_dim,
            merger_dim: 4 * hidden_dim,
            deepstack_layers: [8, 16, 24],
            eps: VISION_EPS,
        };

        Ok(Self {
            config,
            device: Some(device),
            scheduler: YieldScheduler::new(yield_every),
            guard: DispatchGuard::new(),
            stream: None,
            vram_bytes,
        })
    }

    fn load_head(
        file: &GgufFile,
        prefix: &str,
        hidden_dim: usize,
    ) -> Result<GpuMergerHead, EncoderError> {
        let in_dim = 4 * hidden_dim;
        let norm_w = raw_f32(file, &format!("{prefix}.norm.weight"))?;
        let norm_b = raw_f32(file, &format!("{prefix}.norm.bias"))?;
        let fc1_w_f32 = raw_f32(file, &format!("{prefix}.linear_fc1.weight"))?;
        let fc1_b_f32 = raw_f32(file, &format!("{prefix}.linear_fc1.bias"))?;
        if fc1_w_f32.len() % in_dim != 0 {
            return Err(EncoderError::ContractViolation(format!(
                "{prefix}.linear_fc1.weight len {} is not a multiple of 4*hidden ({in_dim})",
                fc1_w_f32.len()
            )));
        }
        let fc1_out_dim = fc1_w_f32.len() / in_dim;

        let (folded_w, folded_b) = match norm_w.len() {
            n if n == hidden_dim => {
                let (pw, pb) = permute_ln_affine_for_unshuffle(&norm_w, &norm_b);
                fold_ln_affine_into_gemm(&fc1_w_f32, Some(&fc1_b_f32), &pw, &pb)?
            }
            n if n == in_dim => {
                fold_ln_affine_into_gemm(&fc1_w_f32, Some(&fc1_b_f32), &norm_w, &norm_b)?
            }
            n => {
                return Err(EncoderError::ContractViolation(format!(
                    "{prefix}.norm has length {n}, neither hidden ({hidden_dim}, branch 1) nor 4*hidden ({in_dim}, branch 2)"
                )));
            }
        };

        let fc1_w = upload_k_major(&transpose_and_cast_bf16(&folded_w, in_dim, fc1_out_dim))?;
        let fc1_b = upload_k_major(
            &folded_b
                .iter()
                .map(|&v| bf16::from_f32(v))
                .collect::<Vec<_>>(),
        )?;

        let (fc2_w, fc2_in, fc2_out) =
            load_raw_matrix_transposed(file, &format!("{prefix}.linear_fc2.weight"))?;
        if fc2_in != fc1_out_dim {
            return Err(EncoderError::ContractViolation(format!(
                "{prefix}.linear_fc2.weight expects in dim {fc2_in}, fc1 produces {fc1_out_dim}"
            )));
        }
        let fc2_b = upload_k_major(&raw_bf16(file, &format!("{prefix}.linear_fc2.bias"))?)?;

        Ok(GpuMergerHead {
            fold_before_unshuffle: norm_w.len() == hidden_dim,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
            fc1_out_dim,
            out_dim: fc2_out,
        })
    }

    /// Device bytes held by this tower (weights + padded position table).
    pub fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    /// Releases every device buffer at once.
    pub fn drop_device(&mut self) -> Result<(), EncoderError> {
        self.device = None;
        Ok(())
    }

    /// Forward pass from a raw image `[in_channels, h, w]`.
    pub fn forward_image_gpu(
        &mut self,
        image: &[f32],
        h: usize,
        w: usize,
    ) -> Result<VisionOutput, EncoderError> {
        let (patch_mat, grid_h, grid_w) =
            extract_patch_matrix(image, h, w, self.config.patch_size, self.config.in_channels)?;
        let host = patch_mat
            .iter()
            .map(|&v| bf16::from_f32(v))
            .collect::<Vec<_>>();
        let row_len = self.config.patch_size * self.config.patch_size * self.config.in_channels;
        self.run_forward(&host, row_len, grid_h, grid_w)
    }

    /// Forward pass from pre-extracted patch features `[grid_h * grid_w, hidden_dim]`.
    pub fn forward_patches_gpu(
        &mut self,
        patches: &[f32],
        grid_h: usize,
        grid_w: usize,
    ) -> Result<VisionOutput, EncoderError> {
        let n_patches = grid_h * grid_w;
        if patches.len() != n_patches * self.config.hidden_dim {
            return Err(EncoderError::ContractViolation(format!(
                "patches len {} != grid_h ({grid_h}) * grid_w ({grid_w}) * hidden_dim ({})",
                patches.len(),
                self.config.hidden_dim
            )));
        }
        let host = patches
            .iter()
            .map(|&v| bf16::from_f32(v))
            .collect::<Vec<_>>();
        self.run_forward(&host, self.config.hidden_dim, grid_h, grid_w)
    }

    fn run_forward(
        &mut self,
        host_input: &[bf16],
        input_row_len: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> Result<VisionOutput, EncoderError> {
        let n_patches = grid_h * grid_w;
        if n_patches > VISION_MAX_POS_ROWS {
            return Err(EncoderError::InvalidTokenSequence(format!(
                "patch grid {grid_h}x{grid_w} = {n_patches} patches exceeds the {VISION_MAX_POS_ROWS}-patch maximum"
            )));
        }
        let Self {
            device,
            scheduler,
            guard,
            stream,
            config,
            ..
        } = self;
        let dev = device.as_mut().ok_or_else(|| {
            EncoderError::ContractViolation(
                "GPU vision tower: forward called after drop_device".to_string(),
            )
        })?;
        let stream_ref = stream.as_ref();
        let hidden = config.hidden_dim;
        let t = n_patches;

        let mut act = GpuVisionActivations::alloc(t, hidden, config.intermediate_dim)?;

        // Patch embed
        if input_row_len == hidden {
            act.res.copy_from_host(host_input)?;
        } else {
            let d_in = GpuBuffer::from_host_slice(host_input)?;
            dispatch_banded_gemm(
                guard,
                scheduler,
                stream_ref,
                &d_in,
                0,
                &dev.patch_w,
                0,
                &mut act.res,
                0,
                t as u32,
                hidden as u32,
                input_row_len as u32,
            )?;
            add_bias_banded(
                guard,
                scheduler,
                stream_ref,
                &mut act.res,
                0,
                &dev.patch_b,
                0,
                t,
                hidden,
            )?;
        }

        // Position add
        match &dev.pos_embed_host {
            Some(pos) => {
                let pos_f32: Vec<f32> = pos.iter().map(|&v| v.to_f32()).collect();
                let interp = bilinear_pos_embed_rows(&pos_f32, grid_h, grid_w, hidden)?;
                let interp_bf16: Vec<bf16> = interp
                    .iter()
                    .map(|&v| bf16::from_f32(v))
                    .collect::<Vec<_>>();
                let pos_rows = GpuBuffer::from_host_slice(&interp_bf16)?;
                let mut start = 0usize;
                while start < t {
                    let rows = (GEMM_BAND_ROWS as usize).min(t - start);
                    let spec = TileSpec::banded(start as u32, rows as u32, hidden as u32, 1)?;
                    add_bf16_band(
                        guard, &spec, &act.res, &pos_rows, &mut act.x, start, rows, hidden,
                        stream_ref,
                    )?;
                    scheduler.step_and_yield_hip(stream_ref)?;
                    start += rows;
                }
            }
            None => act.x.copy_from_device(&act.res)?,
        }

        // Vision 2D RoPE tables
        let rope_host = vision_rope_tables(grid_h, grid_w, config.head_dim, VISION_ROPE_THETA);
        let half = config.head_dim / 2;
        let cos_host: Vec<f32> = rope_host
            .cos
            .chunks_exact(config.head_dim)
            .flat_map(|row| &row[..half])
            .copied()
            .collect();
        let sin_host: Vec<f32> = rope_host
            .sin
            .chunks_exact(config.head_dim)
            .flat_map(|row| &row[..half])
            .copied()
            .collect();
        let d_cos = GpuBuffer::from_host_slice(&cos_host)?;
        let d_sin = GpuBuffer::from_host_slice(&sin_host)?;

        // Blocks with deepstack taps
        let mut deepstack_raw: [Option<Vec<f32>>; 3] = [None, None, None];
        for (l, block) in dev.blocks.iter().enumerate() {
            forward_block(
                block,
                &mut act,
                config,
                (&d_cos, &d_sin),
                guard,
                scheduler,
                stream_ref,
            )?;
            for (slot, &tap) in config.deepstack_layers.iter().enumerate() {
                if l == tap {
                    deepstack_raw[slot] = Some(download_f32(&act.x)?);
                }
            }
        }
        let final_x = download_f32(&act.x)?;
        for slot_raw in &mut deepstack_raw {
            if slot_raw.is_none() {
                *slot_raw = Some(final_x.clone());
            }
        }
        drop(act);

        // Merger + deepstack heads
        let merger_embeds = run_head(
            &dev.merger,
            &final_x,
            grid_h,
            grid_w,
            config,
            guard,
            scheduler,
            stream_ref,
        )?;
        let mut deepstack_embeds: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (slot, head) in dev.deepstack.iter().enumerate() {
            let raw = deepstack_raw[slot].as_ref().ok_or_else(|| {
                EncoderError::ContractViolation(format!("deepstack slot {slot} unfilled"))
            })?;
            deepstack_embeds[slot] = run_head(
                head, raw, grid_h, grid_w, config, guard, scheduler, stream_ref,
            )?;
        }

        let merged_h = grid_h / 2;
        let merged_w = grid_w / 2;
        Ok(VisionOutput {
            merger_embeds,
            deepstack_embeds,
            num_tokens: merged_h * merged_w,
            patch_grid: (grid_h, grid_w),
            merged_grid: (merged_h, merged_w),
            hidden_dim: config.out_dim,
        })
    }
}

/// Total device bytes across every buffer of the device struct.
fn device_vram_bytes(dev: &GpuTowerDevice) -> usize {
    fn head_bytes(head: &GpuMergerHead) -> usize {
        head.fc1_w.len() + head.fc1_b.len() + head.fc2_w.len() + head.fc2_b.len()
    }
    let mut elems = dev.patch_w.len() + dev.patch_b.len();
    for block in &dev.blocks {
        elems += block.qkv_w.len()
            + block.qkv_b.len()
            + block.out_w.len()
            + block.out_b.len()
            + block.gate_w.len()
            + block.gate_b.len()
            + block.down_w.len()
            + block.down_b.len();
    }
    elems += head_bytes(&dev.merger);
    for head in &dev.deepstack {
        elems += head_bytes(head);
    }
    elems * std::mem::size_of::<bf16>()
}

#[allow(clippy::too_many_arguments)]
fn run_head(
    head: &GpuMergerHead,
    raw: &[f32],
    grid_h: usize,
    grid_w: usize,
    config: &VisionConfig,
    guard: &mut DispatchGuard,
    scheduler: &mut YieldScheduler,
    stream: Option<&HipStream>,
) -> Result<Vec<f32>, EncoderError> {
    let hidden = config.hidden_dim;
    let in_dim = 4 * hidden;
    let n_merged = (grid_h / 2) * (grid_w / 2);

    let prepared = if head.fold_before_unshuffle {
        let normed = normalize_affine_free(raw, hidden, config.eps)?;
        spatial_unshuffle_2x2(&normed, grid_h, grid_w, hidden)?
    } else {
        let unshuffled = spatial_unshuffle_2x2(raw, grid_h, grid_w, hidden)?;
        normalize_affine_free(&unshuffled, in_dim, config.eps)?
    };

    let host = prepared
        .iter()
        .map(|&v| bf16::from_f32(v))
        .collect::<Vec<_>>();
    let d_in = GpuBuffer::from_host_slice(&host)?;
    let mut d_h1 = GpuBuffer::<bf16>::alloc(n_merged * head.fc1_out_dim)?;
    let mut d_h1_act = GpuBuffer::<bf16>::alloc(n_merged * head.fc1_out_dim)?;
    let mut d_h2 = GpuBuffer::<bf16>::alloc(n_merged * head.out_dim)?;

    dispatch_banded_gemm(
        guard,
        scheduler,
        stream,
        &d_in,
        0,
        &head.fc1_w,
        0,
        &mut d_h1,
        0,
        n_merged as u32,
        head.fc1_out_dim as u32,
        in_dim as u32,
    )?;
    add_bias_banded(
        guard,
        scheduler,
        stream,
        &mut d_h1,
        0,
        &head.fc1_b,
        0,
        n_merged,
        head.fc1_out_dim,
    )?;

    gelu_tanh_bf16(&d_h1, &mut d_h1_act, n_merged * head.fc1_out_dim, stream)?;
    scheduler.step_and_yield_hip(stream)?;

    dispatch_banded_gemm(
        guard,
        scheduler,
        stream,
        &d_h1_act,
        0,
        &head.fc2_w,
        0,
        &mut d_h2,
        0,
        n_merged as u32,
        head.out_dim as u32,
        head.fc1_out_dim as u32,
    )?;
    add_bias_banded(
        guard,
        scheduler,
        stream,
        &mut d_h2,
        0,
        &head.fc2_b,
        0,
        n_merged,
        head.out_dim,
    )?;

    download_f32(&d_h2)
}

/// Affine-free LayerNorm on the host.
fn normalize_affine_free(x: &[f32], dim: usize, eps: f32) -> Result<Vec<f32>, EncoderError> {
    let ones = vec![1.0f32; dim];
    let zeros = vec![0.0f32; dim];
    layer_norm(x, &ones, &zeros, eps)
}
