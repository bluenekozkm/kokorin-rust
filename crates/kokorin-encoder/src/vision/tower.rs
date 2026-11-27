use super::block::VisionBlock;
use super::config::VisionConfig;
use super::merger::{DeepstackProjection, PatchMerger};
use super::pos_embed::{bilinear_pos_embed_rows, vision_num_grid_per_side, PatchEmbed};
use super::rope::{vision_rope_tables, VISION_ROPE_THETA};
use crate::error::EncoderError;
use kokorin_gguf::GgufFile;

/// Output of the Vision Tower forward pass.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionOutput {
    /// Merged visual embeddings of shape `[num_tokens, out_dim]` (out_dim = 4096).
    pub merger_embeds: Vec<f32>,
    /// Intermediate features at vision layers [8, 16, 24] projected to LM hidden dim `[3, num_tokens, out_dim]`.
    pub deepstack_embeds: [Vec<f32>; 3],
    /// Number of merged visual tokens = `(grid_h / 2) * (grid_w / 2)`.
    pub num_tokens: usize,
    /// Grid dimensions `(grid_h, grid_w)` before merger.
    pub patch_grid: (usize, usize),
    /// Grid dimensions `(merged_grid_h, merged_grid_w)` after merger.
    pub merged_grid: (usize, usize),
    /// Hidden dimension (4096).
    pub hidden_dim: usize,
}

impl VisionOutput {
    /// Combines several single-image outputs into ONE multimodal vision output.
    pub fn combine(outputs: &[VisionOutput]) -> Result<VisionOutput, EncoderError> {
        let first = outputs.first().ok_or_else(|| {
            EncoderError::ContractViolation(
                "combine requires at least one VisionOutput".to_string(),
            )
        })?;

        let hidden_dim = first.hidden_dim;
        let mut merger_len = 0usize;
        let mut deepstack_lens = [0usize; 3];
        for (idx, out) in outputs.iter().enumerate() {
            if out.hidden_dim != hidden_dim {
                return Err(EncoderError::ContractViolation(format!(
                    "reference {idx} vision hidden_dim {} != reference 0 hidden_dim {hidden_dim}",
                    out.hidden_dim
                )));
            }
            if !out.merger_embeds.len().is_multiple_of(hidden_dim) {
                return Err(EncoderError::ContractViolation(format!(
                    "reference {idx} merger_embeds length {} is not a multiple of hidden_dim {hidden_dim}",
                    out.merger_embeds.len()
                )));
            }
            if out.merger_embeds.len() / hidden_dim != out.num_tokens {
                return Err(EncoderError::ContractViolation(format!(
                    "reference {idx} merger_embeds hold {} rows but num_tokens is {}",
                    out.merger_embeds.len() / hidden_dim,
                    out.num_tokens
                )));
            }
            for (layer, ds) in out.deepstack_embeds.iter().enumerate() {
                if ds.len() != out.merger_embeds.len() {
                    return Err(EncoderError::ContractViolation(format!(
                        "reference {idx} deepstack layer {layer} length {} != merger_embeds length {}",
                        ds.len(),
                        out.merger_embeds.len()
                    )));
                }
            }
            merger_len += out.merger_embeds.len();
            for (acc, ds) in deepstack_lens.iter_mut().zip(out.deepstack_embeds.iter()) {
                *acc += ds.len();
            }
        }

        let mut merger_embeds = Vec::with_capacity(merger_len);
        let mut deepstack_embeds: [Vec<f32>; 3] = [
            Vec::with_capacity(deepstack_lens[0]),
            Vec::with_capacity(deepstack_lens[1]),
            Vec::with_capacity(deepstack_lens[2]),
        ];
        for out in outputs {
            merger_embeds.extend_from_slice(&out.merger_embeds);
            for (acc, ds) in deepstack_embeds.iter_mut().zip(out.deepstack_embeds.iter()) {
                acc.extend_from_slice(ds);
            }
        }

        Ok(VisionOutput {
            merger_embeds,
            deepstack_embeds,
            num_tokens: outputs.iter().map(|o| o.num_tokens).sum(),
            patch_grid: first.patch_grid,
            merged_grid: first.merged_grid,
            hidden_dim,
        })
    }
}

/// Full Vision Tower including patch embedding, transformer blocks, merger, and deepstack.
pub struct VisionTower<'a> {
    pub config: VisionConfig,
    pub patch_embed: PatchEmbed,
    pub pos_embed: Option<Vec<f32>>,
    pub blocks: Vec<VisionBlock>,
    pub merger: PatchMerger,
    pub deepstack: [DeepstackProjection; 3],
    pub file: Option<&'a GgufFile>,
}

impl<'a> VisionTower<'a> {
    /// Loads the Vision Tower and projections from an open `mmproj` GGUF file.
    pub fn from_gguf(file: &'a GgufFile) -> Result<Self, EncoderError> {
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

        // 1. Patch embedding
        let pe_tensor = file
            .tensor("v.patch_embed.weight")
            .map_err(|_| EncoderError::MissingTensor("v.patch_embed.weight".to_string()))?;
        let pe_shape: Vec<usize> = pe_tensor
            .info
            .shape_row_major()
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let pe_weight = pe_tensor.dequant_f32().map_err(EncoderError::GgufError)?;

        let pe_bias = file
            .tensor("v.patch_embed.bias")
            .map_err(|_| EncoderError::MissingTensor("v.patch_embed.bias".to_string()))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let patch_embed = PatchEmbed {
            weight: pe_weight,
            bias: pe_bias,
            shape_row_major: pe_shape,
            patch_size,
            temporal_patch_size: 2,
            in_channels: 3,
            hidden_dim,
        };

        // 2. Position embeddings
        let pos_embed = match file.tensor("v.pos_embed.weight") {
            Ok(t) => {
                let pos = t.dequant_f32().map_err(EncoderError::GgufError)?;
                let rows = pos.len() / hidden_dim;
                vision_num_grid_per_side(rows)?;
                Some(pos)
            }
            Err(_) => None,
        };

        // 3. Merger
        let merger_norm_weight = file
            .tensor("v.merger.norm.weight")
            .map_err(|_| EncoderError::MissingTensor("v.merger.norm.weight".to_string()))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let merger_norm_bias = file
            .tensor("v.merger.norm.bias")
            .map_err(|_| EncoderError::MissingTensor("v.merger.norm.bias".to_string()))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let merger_fc1_t = file
            .tensor("v.merger.linear_fc1.weight")
            .map_err(|_| EncoderError::MissingTensor("v.merger.linear_fc1.weight".to_string()))?;
        let merger_fc1_shape = merger_fc1_t.info.shape_row_major();
        let merger_fc1_weight = merger_fc1_t
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let merger_fc1_bias = file
            .tensor("v.merger.linear_fc1.bias")
            .map_err(|_| EncoderError::MissingTensor("v.merger.linear_fc1.bias".to_string()))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let merger_fc2_t = file
            .tensor("v.merger.linear_fc2.weight")
            .map_err(|_| EncoderError::MissingTensor("v.merger.linear_fc2.weight".to_string()))?;
        let merger_fc2_shape = merger_fc2_t.info.shape_row_major();
        let merger_fc2_weight = merger_fc2_t
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let merger_fc2_bias = file
            .tensor("v.merger.linear_fc2.bias")
            .map_err(|_| EncoderError::MissingTensor("v.merger.linear_fc2.bias".to_string()))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let merger_in_dim = 4 * hidden_dim;
        let merger_fc1_out_dim = merger_fc1_shape.first().copied().unwrap_or(4608) as usize;
        let merger_out_dim = merger_fc2_shape.first().copied().unwrap_or(4096) as usize;

        let merger = PatchMerger {
            norm_weight: merger_norm_weight,
            norm_bias: merger_norm_bias,
            linear_fc1_weight: merger_fc1_weight,
            linear_fc1_bias: merger_fc1_bias,
            linear_fc2_weight: merger_fc2_weight,
            linear_fc2_bias: merger_fc2_bias,
            in_dim: merger_in_dim,
            fc1_out_dim: merger_fc1_out_dim,
            out_dim: merger_out_dim,
            eps: 1e-6,
        };

        // 4. Deepstack projections (layers [8, 16, 24])
        let ds_layers = [8, 16, 24];
        let mut deepstacks = Vec::with_capacity(3);

        for (idx, &layer_idx) in ds_layers.iter().enumerate() {
            let prefix = format!("v.deepstack.{idx}");

            let norm_weight = file
                .tensor(&format!("{prefix}.norm.weight"))
                .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.norm.weight")))?
                .dequant_f32()
                .map_err(EncoderError::GgufError)?;

            let norm_bias = file
                .tensor(&format!("{prefix}.norm.bias"))
                .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.norm.bias")))?
                .dequant_f32()
                .map_err(EncoderError::GgufError)?;

            let fc1_t = file
                .tensor(&format!("{prefix}.linear_fc1.weight"))
                .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.linear_fc1.weight")))?;
            let fc1_shape = fc1_t.info.shape_row_major();
            let fc1_weight = fc1_t.dequant_f32().map_err(EncoderError::GgufError)?;

            let fc1_bias = file
                .tensor(&format!("{prefix}.linear_fc1.bias"))
                .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.linear_fc1.bias")))?
                .dequant_f32()
                .map_err(EncoderError::GgufError)?;

            let fc2_t = file
                .tensor(&format!("{prefix}.linear_fc2.weight"))
                .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.linear_fc2.weight")))?;
            let fc2_shape = fc2_t.info.shape_row_major();
            let fc2_weight = fc2_t.dequant_f32().map_err(EncoderError::GgufError)?;

            let fc2_bias = file
                .tensor(&format!("{prefix}.linear_fc2.bias"))
                .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.linear_fc2.bias")))?
                .dequant_f32()
                .map_err(EncoderError::GgufError)?;

            let ds_in_dim = 4 * hidden_dim;
            let ds_fc1_out_dim = fc1_shape.first().copied().unwrap_or(4608) as usize;
            let ds_out_dim = fc2_shape.first().copied().unwrap_or(4096) as usize;

            deepstacks.push(DeepstackProjection {
                layer_idx,
                merger: PatchMerger {
                    norm_weight,
                    norm_bias,
                    linear_fc1_weight: fc1_weight,
                    linear_fc1_bias: fc1_bias,
                    linear_fc2_weight: fc2_weight,
                    linear_fc2_bias: fc2_bias,
                    in_dim: ds_in_dim,
                    fc1_out_dim: ds_fc1_out_dim,
                    out_dim: ds_out_dim,
                    eps: 1e-6,
                },
            });
        }

        let deepstack_array: [DeepstackProjection; 3] = [
            deepstacks.remove(0),
            deepstacks.remove(0),
            deepstacks.remove(0),
        ];

        // 5. Config
        let config = VisionConfig {
            hidden_dim,
            intermediate_dim: 4304,
            num_heads,
            head_dim,
            num_layers,
            patch_size,
            temporal_patch_size: 2,
            in_channels: 3,
            out_dim: merger_out_dim,
            merger_dim: merger_in_dim,
            deepstack_layers: ds_layers,
            eps: 1e-6,
        };

        // For large full models, stream blocks on demand; for small models load eagerly
        let is_large_model = hidden_dim >= 512 && num_layers >= 8;
        let mut blocks = Vec::new();
        if !is_large_model {
            blocks.reserve_exact(num_layers);
            for i in 0..num_layers {
                blocks.push(Self::load_block_from_gguf(file, i, &config)?);
            }
        }

        Ok(Self {
            config,
            patch_embed,
            pos_embed,
            blocks,
            merger,
            deepstack: deepstack_array,
            file: Some(file),
        })
    }

    /// Loads a single block on-demand or returns preloaded block.
    pub fn load_block(&self, block_idx: usize) -> Result<VisionBlock, EncoderError> {
        if block_idx < self.blocks.len() {
            return Ok(self.blocks[block_idx].clone());
        }
        let file = self.file.ok_or_else(|| {
            EncoderError::ContractViolation(format!(
                "vision block {block_idx} not found and no GgufFile available"
            ))
        })?;
        Self::load_block_from_gguf(file, block_idx, &self.config)
    }

    /// Dequantizes a single vision transformer block from GGUF.
    pub fn load_block_from_gguf(
        file: &'a GgufFile,
        i: usize,
        config: &VisionConfig,
    ) -> Result<VisionBlock, EncoderError> {
        let prefix = format!("v.blk.{i}");

        let attn_norm_weight = file
            .tensor(&format!("{prefix}.attn_norm.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.attn_norm.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let attn_norm_bias = file
            .tensor(&format!("{prefix}.attn_norm.bias"))
            .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.attn_norm.bias")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let attn_qkv_weight = file
            .tensor(&format!("{prefix}.attn_qkv.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.attn_qkv.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let attn_qkv_bias = file
            .tensor(&format!("{prefix}.attn_qkv.bias"))
            .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.attn_qkv.bias")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let attn_out_weight = file
            .tensor(&format!("{prefix}.attn_out.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.attn_out.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let attn_out_bias = file
            .tensor(&format!("{prefix}.attn_out.bias"))
            .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.attn_out.bias")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let ffn_norm_weight = file
            .tensor(&format!("{prefix}.ffn_norm.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.ffn_norm.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let ffn_norm_bias = file
            .tensor(&format!("{prefix}.ffn_norm.bias"))
            .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.ffn_norm.bias")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let ffn_gate_weight = file
            .tensor(&format!("{prefix}.ffn_gate.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.ffn_gate.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let ffn_gate_bias = file
            .tensor(&format!("{prefix}.ffn_gate.bias"))
            .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.ffn_gate.bias")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let ffn_down_weight = file
            .tensor(&format!("{prefix}.ffn_down.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.ffn_down.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let ffn_down_bias = file
            .tensor(&format!("{prefix}.ffn_down.bias"))
            .map_err(|_| EncoderError::MissingTensor(format!("{prefix}.ffn_down.bias")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let intermediate_dim = ffn_gate_bias.len();

        Ok(VisionBlock {
            block_idx: i,
            attn_norm_weight,
            attn_norm_bias,
            attn_qkv_weight,
            attn_qkv_bias,
            attn_out_weight,
            attn_out_bias,
            ffn_norm_weight,
            ffn_norm_bias,
            ffn_gate_weight,
            ffn_gate_bias,
            ffn_down_weight,
            ffn_down_bias,
            hidden_dim: config.hidden_dim,
            intermediate_dim,
            num_heads: config.num_heads,
            head_dim: config.head_dim,
            eps: config.eps,
        })
    }

    /// Forward pass from a raw image tensor `[3, h, w]`.
    pub fn forward_image(
        &self,
        image: &[f32],
        h: usize,
        w: usize,
    ) -> Result<VisionOutput, EncoderError> {
        let (patches, grid_h, grid_w) = self.patch_embed.forward(image, h, w)?;
        self.forward_patches(&patches, grid_h, grid_w)
    }

    /// Forward pass from pre-extracted patch features `[grid_h * grid_w, hidden_dim]`.
    pub fn forward_patches(
        &self,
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

        let rope_tables =
            vision_rope_tables(grid_h, grid_w, self.config.head_dim, VISION_ROPE_THETA);
        let mut x = patches.to_vec();
        if let Some(pos) = &self.pos_embed {
            let interp = bilinear_pos_embed_rows(pos, grid_h, grid_w, self.config.hidden_dim)?;
            for (x_slot, pos_row) in x.iter_mut().zip(interp.iter()) {
                *x_slot += pos_row;
            }
        }

        // Run through vision transformer blocks, tapping off intermediate features at deepstack layers
        let mut deepstack_raw = [Vec::new(), Vec::new(), Vec::new()];

        for l in 0..self.config.num_layers {
            let block = self.load_block(l)?;
            x = block.forward(&x, n_patches, Some(&rope_tables))?;

            if l == self.config.deepstack_layers[0] {
                deepstack_raw[0] = x.clone();
            } else if l == self.config.deepstack_layers[1] {
                deepstack_raw[1] = x.clone();
            } else if l == self.config.deepstack_layers[2] {
                deepstack_raw[2] = x.clone();
            }
        }

        for raw in &mut deepstack_raw {
            if raw.is_empty() {
                *raw = x.clone();
            }
        }

        // Project deepstack features
        let ds0 =
            self.deepstack[0].forward(&deepstack_raw[0], grid_h, grid_w, self.config.hidden_dim)?;
        let ds1 =
            self.deepstack[1].forward(&deepstack_raw[1], grid_h, grid_w, self.config.hidden_dim)?;
        let ds2 =
            self.deepstack[2].forward(&deepstack_raw[2], grid_h, grid_w, self.config.hidden_dim)?;

        // Project merger features
        let merger_embeds = self
            .merger
            .forward(&x, grid_h, grid_w, self.config.hidden_dim)?;

        let merged_h = grid_h / 2;
        let merged_w = grid_w / 2;
        let num_tokens = merged_h * merged_w;

        Ok(VisionOutput {
            merger_embeds,
            deepstack_embeds: [ds0, ds1, ds2],
            num_tokens,
            patch_grid: (grid_h, grid_w),
            merged_grid: (merged_h, merged_w),
            hidden_dim: self.config.out_dim,
        })
    }
}
