//! Qwen3-VL Language Model Text Encoder (`Qwen3VlLmModel`).
//!
//! Features:
//! - 36 Transformer blocks (`Qwen3VlLmBlock`).
//! - GGUF model loader reading `token_embd.weight` and `blk.{i}.*` tensors.
//! - Per-row embedding dequantization on-the-fly via `dequant_and_gather_rows` (never
//!   materializes full vocab table).
//! - CRITICAL CONTRACT: Strictly skips `output_norm.weight`! The returned hidden
//!   states are taken directly from the final block (block 35), BEFORE final RMSNorm.
//! - Never loads `output.weight` or `lm_head.weight`.
//! - Evaluates forward pass and returns `EncoderOutput` satisfying the 3-tensor contract
//!   (`[batch, seq_len, 4096]`, `attention_mask`, `image_pad_mask`).
//! - Large models (CPU `blocks` empty): full-VRAM Q8_0 residency — on the
//!   first GPU forward the whole LM's Q8_0 payloads upload to VRAM once
//!   (`resident.rs`) and every block dequantizes + transposes from VRAM into
//!   a reused bf16 scratch. This supersedes per-block disk streaming; after
//!   the initial bulk load the GGUF stays open only for the embedding gather
//!   (norms are served from the resident set, device-to-device).

use crate::block::Qwen3VlLmBlock;
use crate::contract::EncoderOutput;
use crate::error::EncoderError;
use crate::gather::dequant_and_gather_rows;
use crate::gpu::{GpuLmBlock, GpuLmRunner};
use crate::mrope::{get_rope_index, MultimodalItem};
use crate::resident::{ResidentLmQ8, ResidentScratch};
use crate::rope::{compute_1d_rope, compute_mrope, RopeConfig};
use crate::vision::VisionOutput;
use half::bf16;
use kokorin_backend::{GpuBuffer, DEFAULT_YIELD_EVERY};
use kokorin_gguf::{GgufFile, GgufTensor};

/// Special token ID for image placeholder `<|image_pad|>`.
pub const IMAGE_PAD_TOKEN_ID: u32 = 151655;

/// Source of token embeddings: either a live GGUF tensor or an in-memory buffer.
pub enum EmbeddingSource<'a> {
    Gguf(GgufTensor<'a>),
    InMemory {
        table: Vec<f32>,
        vocab_size: usize,
        hidden_dim: usize,
    },
}

impl<'a> EmbeddingSource<'a> {
    pub fn gather(&self, token_ids: &[u32]) -> Result<Vec<f32>, EncoderError> {
        match self {
            EmbeddingSource::Gguf(tensor) => dequant_and_gather_rows(tensor, token_ids),
            EmbeddingSource::InMemory {
                table,
                vocab_size,
                hidden_dim,
            } => {
                let mut out = Vec::with_capacity(token_ids.len() * hidden_dim);
                for &id in token_ids {
                    let id_usize = id as usize;
                    if id_usize >= *vocab_size {
                        return Err(EncoderError::InvalidTokenSequence(format!(
                            "token_id {id} out of bounds for vocab size {vocab_size}"
                        )));
                    }
                    let offset = id_usize * hidden_dim;
                    out.extend_from_slice(&table[offset..offset + hidden_dim]);
                }
                Ok(out)
            }
        }
    }

    pub fn hidden_dim(&self) -> usize {
        match self {
            EmbeddingSource::Gguf(tensor) => tensor.info.row_len_elements() as usize,
            EmbeddingSource::InMemory { hidden_dim, .. } => *hidden_dim,
        }
    }
}

/// Full Qwen3-VL Language Model Text Encoder.
pub struct Qwen3VlLmModel<'a> {
    pub embedding: EmbeddingSource<'a>,
    pub blocks: Vec<Qwen3VlLmBlock>,
    pub file: Option<&'a GgufFile>,
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_config: RopeConfig,
    pub runner: Option<GpuLmRunner>,
    /// Yield cadence threaded from `runtime.yield_every` (0 = disabled),
    /// applied to the runner whenever it is created — parity with the DiT
    /// and vision-tower paths, which honor the same config knob.
    pub yield_every: u32,
    /// Minimum wall-clock interval (ms) between actual yields, threaded
    /// alongside `yield_every` (`0` = a real yield on every trigger).
    pub yield_min_interval_ms: u64,
    pub active_gpu_block: Option<GpuLmBlock>,
    /// Full-VRAM Q8_0 resident LM weights (large models, GPU path only):
    /// uploaded once on the first GPU forward, dropped by `drop_device`.
    pub resident_q8: Option<ResidentLmQ8>,
    /// Reused bf16 working set refilled from `resident_q8` per block.
    pub resident_scratch: Option<ResidentScratch>,
}

impl<'a> Qwen3VlLmModel<'a> {
    /// Constructs an in-memory model for CPU reference testing and synthetic benchmarks.
    #[allow(clippy::too_many_arguments)]
    pub fn new_in_memory(
        embedding: EmbeddingSource<'a>,
        blocks: Vec<Qwen3VlLmBlock>,
        hidden_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        eps: f32,
        rope_config: RopeConfig,
    ) -> Self {
        let num_layers = blocks.len();
        Self {
            embedding,
            blocks,
            file: None,
            num_layers,
            hidden_dim,
            num_heads,
            num_kv_heads,
            head_dim,
            eps,
            rope_config,
            runner: None,
            yield_every: DEFAULT_YIELD_EVERY,
            yield_min_interval_ms: 0,
            active_gpu_block: None,
            resident_q8: None,
            resident_scratch: None,
        }
    }
    /// Loads the model from a parsed GGUF file.
    ///
    /// Loads `token_embd.weight` and transformer blocks `blk.{i}.*`.
    /// Crucially skips `output_norm.weight`, and never loads `output`/`lm_head`.
    /// Keeps CPU `blocks` empty for full-scale models (hidden_dim >= 2048
    /// with at least 16 layers) to bound host memory; GPU execution then
    /// uses full-VRAM Q8_0 residency (`resident.rs`) instead of per-block
    /// streaming.
    pub fn from_gguf(file: &'a GgufFile) -> Result<Self, EncoderError> {
        let meta = file.meta();
        let (num_layers, hidden_dim, num_heads, num_kv_heads, head_dim) = lm_dims_from_meta(file);

        let eps = meta
            .metadata("qwen2.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(1e-6);

        let freq_base = meta
            .metadata("qwen2.rope.freq_base")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(5000000.0);

        let rope_config = RopeConfig::for_head_dim(head_dim, freq_base);

        // 1. Embedding tensor (kept as GgufTensor for per-row dequant at gather)
        let token_embd = file
            .tensor("token_embd.weight")
            .map_err(|_| EncoderError::MissingTensor("token_embd.weight".to_string()))?;

        // 2. Load blocks: for small/test models (hidden_dim < 2048), load in-memory;
        // for full 4096-dim models, use block streaming to prevent 28 GB RAM bloat.
        let is_large_model = hidden_dim >= 2048 && num_layers >= 16;
        let mut blocks = Vec::new();

        if !is_large_model {
            blocks.reserve_exact(num_layers);
            for i in 0..num_layers {
                blocks.push(Self::load_block_from_gguf(
                    file,
                    i,
                    hidden_dim,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    eps,
                )?);
            }
        }

        // NOTE: Strictly skip output_norm.weight and never load lm_head!
        // The contract specifies hidden states BEFORE final RMSNorm.

        Ok(Self {
            embedding: EmbeddingSource::Gguf(token_embd),
            blocks,
            file: Some(file),
            num_layers,
            hidden_dim,
            num_heads,
            num_kv_heads,
            head_dim,
            eps,
            rope_config,
            runner: None,
            yield_every: DEFAULT_YIELD_EVERY,
            yield_min_interval_ms: 0,
            active_gpu_block: None,
            resident_q8: None,
            resident_scratch: None,
        })
    }

    /// Loads a single block on-demand from GGUF.
    pub fn load_block(&self, block_idx: usize) -> Result<Qwen3VlLmBlock, EncoderError> {
        if block_idx < self.blocks.len() {
            return Ok(self.blocks[block_idx].clone());
        }
        let file = self.file.ok_or_else(|| {
            EncoderError::ContractViolation(format!(
                "block {block_idx} not found and no GgufFile available"
            ))
        })?;
        Self::load_block_from_gguf(
            file,
            block_idx,
            self.hidden_dim,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.eps,
        )
    }

    /// Helper to dequantize a single block from GGUF.
    pub fn load_block_from_gguf(
        file: &'a GgufFile,
        i: usize,
        hidden_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<Qwen3VlLmBlock, EncoderError> {
        let attn_norm = file
            .tensor(&format!("blk.{i}.attn_norm.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("blk.{i}.attn_norm.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let attn_q = file
            .tensor(&format!("blk.{i}.attn_q.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("blk.{i}.attn_q.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let attn_k = file
            .tensor(&format!("blk.{i}.attn_k.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("blk.{i}.attn_k.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let attn_v = file
            .tensor(&format!("blk.{i}.attn_v.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("blk.{i}.attn_v.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let attn_out = file
            .tensor(&format!("blk.{i}.attn_out.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("blk.{i}.attn_out.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let attn_q_norm = file
            .tensor(&format!("blk.{i}.attn_q_norm.weight"))
            .ok()
            .and_then(|t| t.dequant_f32().ok());

        let attn_k_norm = file
            .tensor(&format!("blk.{i}.attn_k_norm.weight"))
            .ok()
            .and_then(|t| t.dequant_f32().ok());

        let ffn_norm = file
            .tensor(&format!("blk.{i}.ffn_norm.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("blk.{i}.ffn_norm.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let ffn_gate = file
            .tensor(&format!("blk.{i}.ffn_gate.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("blk.{i}.ffn_gate.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let ffn_up = file
            .tensor(&format!("blk.{i}.ffn_up.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("blk.{i}.ffn_up.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let ffn_down = file
            .tensor(&format!("blk.{i}.ffn_down.weight"))
            .map_err(|_| EncoderError::MissingTensor(format!("blk.{i}.ffn_down.weight")))?
            .dequant_f32()
            .map_err(EncoderError::GgufError)?;

        let intermediate_dim = ffn_gate.len() / hidden_dim;

        let block_q_heads = (attn_q.len() / hidden_dim) / head_dim;
        let block_kv_heads = (attn_k.len() / hidden_dim) / head_dim;
        let actual_num_heads = if block_q_heads > 0 {
            block_q_heads
        } else {
            num_heads
        };
        let actual_num_kv_heads = if block_kv_heads > 0 {
            block_kv_heads
        } else {
            num_kv_heads
        };

        Ok(Qwen3VlLmBlock {
            block_idx: i,
            attn_norm_weight: attn_norm,
            attn_q_weight: attn_q,
            attn_k_weight: attn_k,
            attn_v_weight: attn_v,
            attn_out_weight: attn_out,
            attn_q_norm_weight: attn_q_norm,
            attn_k_norm_weight: attn_k_norm,
            ffn_norm_weight: ffn_norm,
            ffn_gate_weight: ffn_gate,
            ffn_up_weight: ffn_up,
            ffn_down_weight: ffn_down,
            hidden_dim,
            num_heads: actual_num_heads,
            num_kv_heads: actual_num_kv_heads,
            head_dim,
            intermediate_dim,
            eps,
        })
    }

    /// Forward pass with 1D text token IDs.
    ///
    /// Embeds tokens -> passes through all blocks -> returns `EncoderOutput`
    /// containing hidden states directly from the final block, BEFORE final RMSNorm.
    pub fn forward(
        &self,
        token_ids: &[u32],
        attention_mask: Option<&[bool]>,
    ) -> Result<EncoderOutput, EncoderError> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(EncoderError::InvalidTokenSequence(
                "token_ids must be non-empty".to_string(),
            ));
        }

        let positions: Vec<usize> = (0..seq_len).collect();
        let (cos_table, sin_table) = compute_1d_rope(&positions, &self.rope_config);

        let active_mask = attention_mask
            .map(|m| m.to_vec())
            .unwrap_or_else(|| vec![true; seq_len]);
        let image_mask = vec![false; seq_len];

        let mut h = self.embedding.gather(token_ids)?;

        for l in 0..self.num_layers {
            if !self.blocks.is_empty() {
                h = self.blocks[l].forward(
                    &h,
                    seq_len,
                    &cos_table,
                    &sin_table,
                    attention_mask,
                    true, // causal
                )?;
            } else {
                let block = self.load_block(l)?;
                h = block.forward(
                    &h,
                    seq_len,
                    &cos_table,
                    &sin_table,
                    attention_mask,
                    true, // causal
                )?;
            }
        }

        // Crucial contract: NO output_norm is applied!
        EncoderOutput::new(
            h,
            active_mask,
            image_mask,
            1, // batch
            seq_len,
            self.hidden_dim,
        )
    }

    /// Forward pass with explicit 3D M-RoPE position coordinates.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_mrope(
        &self,
        token_ids: &[u32],
        temporal: &[usize],
        height: &[usize],
        width: &[usize],
        attention_mask: Option<&[bool]>,
        image_pad_mask: Option<&[bool]>,
        is_causal: bool,
    ) -> Result<EncoderOutput, EncoderError> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(EncoderError::InvalidTokenSequence(
                "token_ids must be non-empty".to_string(),
            ));
        }

        let (cos_table, sin_table) = compute_mrope(temporal, height, width, &self.rope_config)?;

        let active_mask = attention_mask
            .map(|m| m.to_vec())
            .unwrap_or_else(|| vec![true; seq_len]);
        let img_mask = image_pad_mask
            .map(|m| m.to_vec())
            .unwrap_or_else(|| vec![false; seq_len]);

        let mut h = self.embedding.gather(token_ids)?;

        for l in 0..self.num_layers {
            if !self.blocks.is_empty() {
                h = self.blocks[l].forward(
                    &h,
                    seq_len,
                    &cos_table,
                    &sin_table,
                    attention_mask,
                    is_causal,
                )?;
            } else {
                let block = self.load_block(l)?;
                h = block.forward(
                    &h,
                    seq_len,
                    &cos_table,
                    &sin_table,
                    attention_mask,
                    is_causal,
                )?;
            }
        }

        // Return hidden states directly BEFORE final RMSNorm
        EncoderOutput::new(
            h,
            active_mask,
            img_mask,
            1, // batch
            seq_len,
            self.hidden_dim,
        )
    }

    /// Forward pass with multimodal inputs (text tokens + optional visual embeddings / deepstack features).
    ///
    /// - Replaces image placeholder tokens (`<|image_pad|>`, token id 151655) with `vision.merger_embeds`.
    /// - Injects deepstack intermediate features (`deepstack_embeds[0]`, `[1]`, `[2]`) into the hidden states
    ///   at visual token positions before LM blocks 0, 1, 2 (matching transformers `_deepstack_process`).
    /// - Computes 3D M-RoPE position IDs via `get_rope_index` and `compute_mrope`.
    /// - Builds `image_pad_mask` marking visual token positions.
    /// - Hidden states are returned directly BEFORE final RMSNorm (contract strictly preserved).
    pub fn forward_multimodal(
        &self,
        token_ids: &[u32],
        vision_output: Option<&VisionOutput>,
        multimodal_items: Option<&[MultimodalItem]>,
        attention_mask: Option<&[bool]>,
        is_causal: bool,
    ) -> Result<EncoderOutput, EncoderError> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(EncoderError::InvalidTokenSequence(
                "token_ids must be non-empty".to_string(),
            ));
        }

        let image_indices: Vec<usize> = token_ids
            .iter()
            .enumerate()
            .filter_map(|(idx, &id)| {
                if id == IMAGE_PAD_TOKEN_ID {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();

        if let Some(vision) = vision_output {
            if image_indices.len() != vision.num_tokens {
                return Err(EncoderError::InvalidTokenSequence(format!(
                    "token_ids contains {} image pad tokens, but vision_output contains {} visual tokens",
                    image_indices.len(),
                    vision.num_tokens
                )));
            }
        }

        // Compute 3D M-RoPE coordinates
        let (temporal, height, width) = if let Some(items) = multimodal_items {
            get_rope_index(items)
        } else if let Some(vision) = vision_output {
            // Automatically segment into text and image items
            let mut items = Vec::new();
            let mut i = 0;
            while i < seq_len {
                if token_ids[i] == IMAGE_PAD_TOKEN_ID {
                    let mut img_len = 0;
                    while i < seq_len && token_ids[i] == IMAGE_PAD_TOKEN_ID {
                        img_len += 1;
                        i += 1;
                    }
                    if img_len != vision.num_tokens {
                        return Err(EncoderError::InvalidTokenSequence(format!(
                            "contiguous image pad block has length {img_len} != vision.num_tokens ({})",
                            vision.num_tokens
                        )));
                    }
                    items.push(MultimodalItem::Image {
                        grid_h: vision.merged_grid.0,
                        grid_w: vision.merged_grid.1,
                    });
                } else {
                    let mut text_len = 0;
                    while i < seq_len && token_ids[i] != IMAGE_PAD_TOKEN_ID {
                        text_len += 1;
                        i += 1;
                    }
                    items.push(MultimodalItem::Text { len: text_len });
                }
            }
            get_rope_index(&items)
        } else {
            let positions: Vec<usize> = (0..seq_len).collect();
            (positions.clone(), positions.clone(), positions)
        };

        if temporal.len() != seq_len {
            return Err(EncoderError::ContractViolation(format!(
                "M-RoPE position length {} != seq_len ({seq_len})",
                temporal.len()
            )));
        }

        let (cos_table, sin_table) = compute_mrope(&temporal, &height, &width, &self.rope_config)?;

        let active_mask = attention_mask
            .map(|m| m.to_vec())
            .unwrap_or_else(|| vec![true; seq_len]);

        let mut image_mask = vec![false; seq_len];
        for &idx in &image_indices {
            image_mask[idx] = true;
        }

        // 1. Initial token embeddings
        let mut h = self.embedding.gather(token_ids)?;

        // 2. Replace placeholder tokens with vision merger outputs
        if let Some(vision) = vision_output {
            for (vis_idx, &tok_pos) in image_indices.iter().enumerate() {
                let vis_src = &vision.merger_embeds
                    [vis_idx * self.hidden_dim..(vis_idx + 1) * self.hidden_dim];
                let h_dst = &mut h[tok_pos * self.hidden_dim..(tok_pos + 1) * self.hidden_dim];
                h_dst.copy_from_slice(vis_src);
            }
        }

        // 3. Forward through LM transformer blocks with deepstack injection
        for l in 0..self.num_layers {
            // Deepstack injection at layers 0, 1, 2
            if l < 3 {
                if let Some(vision) = vision_output {
                    for (vis_idx, &tok_pos) in image_indices.iter().enumerate() {
                        let ds_slice = &vision.deepstack_embeds[l]
                            [vis_idx * self.hidden_dim..(vis_idx + 1) * self.hidden_dim];
                        let h_slice =
                            &mut h[tok_pos * self.hidden_dim..(tok_pos + 1) * self.hidden_dim];
                        for d in 0..self.hidden_dim {
                            h_slice[d] += ds_slice[d];
                        }
                    }
                }
            }

            if !self.blocks.is_empty() {
                h = self.blocks[l].forward(
                    &h,
                    seq_len,
                    &cos_table,
                    &sin_table,
                    attention_mask,
                    is_causal,
                )?;
            } else {
                let block = self.load_block(l)?;
                h = block.forward(
                    &h,
                    seq_len,
                    &cos_table,
                    &sin_table,
                    attention_mask,
                    is_causal,
                )?;
            }
        }

        // Return hidden states directly BEFORE final RMSNorm
        EncoderOutput::new(
            h,
            active_mask,
            image_mask,
            1, // batch
            seq_len,
            self.hidden_dim,
        )
    }

    /// Explicitly uploads the full-VRAM Q8_0 resident set.
    ///
    /// Callers invoke this right after constructing the model (the embed
    /// phase's `EmbedLoadJob`); the forward pass does not load lazily —
    /// [`Qwen3VlLmModel::forward_gpu_with_retention`] fails loud with
    /// "resident set missing" when a large model runs without the resident
    /// set, so a forgotten phase load can never silently load mid-forward.
    ///
    /// No-op when the resident set is already loaded or the model keeps CPU
    /// blocks (small/synthetic models upload one block at a time and need no
    /// resident set). `progress` fires per block during the bulk upload.
    pub fn ensure_resident(
        &mut self,
        mut progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<(), EncoderError> {
        if self.resident_q8.is_some() || !self.blocks.is_empty() {
            return Ok(());
        }
        self.load_resident_q8(progress.take())
    }

    /// Frees all GPU device buffers and synchronizes the device.
    pub fn drop_device(&mut self) -> Result<(), EncoderError> {
        self.active_gpu_block = None;
        // Release the full-VRAM Q8_0 resident set and its bf16 scratch BEFORE
        // the device synchronize, so the ~GiB-scale resident set is actually
        // freed once the device goes idle.
        self.resident_q8 = None;
        self.resident_scratch = None;
        self.runner = None;
        unsafe {
            let _ = kokorin_backend::ffi::kokorin_hip_device_synchronize();
        }
        Ok(())
    }

    /// Parks the device allocations, releasing GPU memory and synchronizing the device.
    pub fn park_device(&mut self) -> Result<(), EncoderError> {
        self.drop_device()
    }

    /// Re-binds or re-initializes GPU runner resources ready for another inference phase.
    pub fn rebind(&mut self) -> Result<(), EncoderError> {
        if self.runner.is_none() {
            let mut runner = GpuLmRunner::new_with_yield_every(self.yield_every, None);
            runner.scheduler.min_interval_ms = self.yield_min_interval_ms;
            self.runner = Some(runner);
        }
        Ok(())
    }

    /// Sets the yield cadence threaded from `runtime.yield_every`
    /// (`0` = disabled), mirroring `dit_model.set_yield_every`. Applies to
    /// the live runner immediately and to every runner created later.
    pub fn set_yield_every(&mut self, yield_every: u32) {
        self.yield_every = yield_every;
        if let Some(runner) = self.runner.as_mut() {
            runner.scheduler.yield_every = yield_every;
        }
    }

    /// Sets the minimum wall-clock interval (ms) between ACTUAL yields,
    /// mirroring `train.yield_min_interval_ms`. Triggers arriving sooner
    /// after the previous real yield skip the synchronize + sleep (`0` =
    /// a real yield on every trigger). Applies to the live runner
    /// immediately and to every runner created later.
    pub fn set_yield_min_interval_ms(&mut self, min_interval_ms: u64) {
        self.yield_min_interval_ms = min_interval_ms;
        if let Some(runner) = self.runner.as_mut() {
            runner.scheduler.min_interval_ms = min_interval_ms;
        }
    }

    /// Runs GPU-backed execution through the LM transformer blocks.
    ///
    /// - Vision embeddings are injected here before the blocks; they are
    ///   produced by the vision tower on GPU (bf16-resident) when
    ///   `vision_backend = "gpu"`, or on CPU f32 otherwise — the LM side is
    ///   agnostic to which tower produced them.
    /// - Large models (CPU `blocks` empty): full-VRAM Q8_0 residency — the
    ///   resident set is loaded EXPLICITLY by the phase via
    ///   [`Qwen3VlLmModel::ensure_resident`] (loading is never deferred to
    ///   the first forward), then each block dequantizes + transposes from VRAM
    ///   into a reused bf16 scratch. After the load there is zero disk I/O
    ///   in the forward loop; a missing resident set fails loud.
    /// - Small/test models: uploads and executes 1 CPU-resident block at a
    ///   time to keep VRAM footprint bounded.
    /// - If `retain_device` is false, automatically calls `drop_device()`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu_with_retention(
        &mut self,
        token_ids: &[u32],
        vision_output: Option<&VisionOutput>,
        multimodal_items: Option<&[MultimodalItem]>,
        attention_mask: Option<&[bool]>,
        is_causal: bool,
        retain_device: bool,
        // Ignored: the resident load happens up front via the phase's
        // `ensure_resident`; the parameter stays so existing callers keep
        // compiling. Pass `None`.
        _progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<EncoderOutput, EncoderError> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(EncoderError::InvalidTokenSequence(
                "token_ids must be non-empty".to_string(),
            ));
        }

        let image_indices: Vec<usize> = token_ids
            .iter()
            .enumerate()
            .filter_map(|(idx, &id)| {
                if id == IMAGE_PAD_TOKEN_ID {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();

        if let Some(vision) = vision_output {
            if image_indices.len() != vision.num_tokens {
                return Err(EncoderError::InvalidTokenSequence(format!(
                    "token_ids contains {} image pad tokens, but vision_output contains {} visual tokens",
                    image_indices.len(),
                    vision.num_tokens
                )));
            }
        }

        // Compute 3D M-RoPE coordinates
        let (temporal, height, width) = if let Some(items) = multimodal_items {
            get_rope_index(items)
        } else if let Some(vision) = vision_output {
            let mut items = Vec::new();
            let mut i = 0;
            while i < seq_len {
                if token_ids[i] == IMAGE_PAD_TOKEN_ID {
                    let mut img_len = 0;
                    while i < seq_len && token_ids[i] == IMAGE_PAD_TOKEN_ID {
                        img_len += 1;
                        i += 1;
                    }
                    if img_len != vision.num_tokens {
                        return Err(EncoderError::InvalidTokenSequence(format!(
                            "contiguous image pad block has length {img_len} != vision.num_tokens ({})",
                            vision.num_tokens
                        )));
                    }
                    items.push(MultimodalItem::Image {
                        grid_h: vision.merged_grid.0,
                        grid_w: vision.merged_grid.1,
                    });
                } else {
                    let mut text_len = 0;
                    while i < seq_len && token_ids[i] != IMAGE_PAD_TOKEN_ID {
                        text_len += 1;
                        i += 1;
                    }
                    items.push(MultimodalItem::Text { len: text_len });
                }
            }
            get_rope_index(&items)
        } else {
            let positions: Vec<usize> = (0..seq_len).collect();
            (positions.clone(), positions.clone(), positions)
        };

        if temporal.len() != seq_len {
            return Err(EncoderError::ContractViolation(format!(
                "M-RoPE position length {} != seq_len ({seq_len})",
                temporal.len()
            )));
        }

        let (cos_table, sin_table) = compute_mrope(&temporal, &height, &width, &self.rope_config)?;

        let active_mask = attention_mask
            .map(|m| m.to_vec())
            .unwrap_or_else(|| vec![true; seq_len]);

        let mut image_mask = vec![false; seq_len];
        for &idx in &image_indices {
            image_mask[idx] = true;
        }

        // 1. Initial token embeddings on CPU
        let t_prep = std::time::Instant::now();
        let mut h = self.embedding.gather(token_ids)?;

        // 2. Replace placeholder tokens with vision merger outputs on CPU
        if let Some(vision) = vision_output {
            for (vis_idx, &tok_pos) in image_indices.iter().enumerate() {
                let vis_src = &vision.merger_embeds
                    [vis_idx * self.hidden_dim..(vis_idx + 1) * self.hidden_dim];
                let h_dst = &mut h[tok_pos * self.hidden_dim..(tok_pos + 1) * self.hidden_dim];
                h_dst.copy_from_slice(vis_src);
            }
        }
        tracing::info!(
            "[LM] prep: embed gather + vision splice over {seq_len} tokens in {}ms",
            t_prep.elapsed().as_millis()
        );

        // Initialize runner if needed
        if self.runner.is_none() {
            let mut runner = GpuLmRunner::new_with_yield_every(self.yield_every, None);
            runner.scheduler.min_interval_ms = self.yield_min_interval_ms;
            self.runner = Some(runner);
        }

        let has_gpu = kokorin_backend::HipDevice::count()
            .map(|c| c > 0)
            .unwrap_or(false);

        // 3. Forward through LM transformer blocks on GPU (large models:
        // full-VRAM Q8_0 residency with device-resident activations; small
        // models: 1 uploaded block at a time). The device-resident branch
        // uploads `h` once and never returns it to the host until the final
        // block, so its deepstack injections (layers 0-2) run on the device
        // instead of mutating host `h` inside the loop.
        let device_resident = has_gpu && self.blocks.is_empty();
        let t_loop = std::time::Instant::now();
        for l in 0..self.num_layers {
            // Deepstack injection at layers 0, 1, 2 on CPU (host-executed
            // branches only — the device-resident branch stages its own).
            if l < 3 && !device_resident {
                if let Some(vision) = vision_output {
                    add_deepstack_host(&mut h, vision, &image_indices, l, self.hidden_dim);
                }
            }

            if has_gpu {
                if !self.blocks.is_empty() {
                    // Small/test models: upload one CPU-resident block at a
                    // time (active_gpu_block lifecycle as before).
                    let stream = self.runner.as_ref().and_then(|r| r.stream.as_ref());
                    let block = self.blocks[l].clone();
                    let intermediate_dim = block.intermediate_dim;
                    self.active_gpu_block = Some(GpuLmBlock::from_cpu(&block, stream)?);

                    let runner = self.runner.as_mut().unwrap();
                    runner.forward_block(
                        self.active_gpu_block.as_ref().unwrap(),
                        &mut h,
                        seq_len,
                        &cos_table,
                        &sin_table,
                        self.hidden_dim,
                        self.num_heads,
                        self.num_kv_heads,
                        self.head_dim,
                        intermediate_dim,
                        self.eps,
                        attention_mask,
                        is_causal,
                    )?;

                    // Strictly drop active GPU block allocations immediately after block execution
                    self.active_gpu_block = None;
                } else {
                    // Large models: full-VRAM Q8_0 residency + device-resident
                    // forward. The resident set is loaded EXPLICITLY by the
                    // phase (`ensure_resident`) — a forward without it
                    // fails loud instead of loading lazily mid-forward.
                    let resident = self.resident_q8.as_ref().ok_or_else(|| {
                        EncoderError::ContractViolation(
                            "resident set missing — load it in the phase \
                             (Qwen3VlLmModel::ensure_resident before the forward)"
                                .to_string(),
                        )
                    })?;
                    let intermediate_dim = resident.intermediate_dim();
                    if self.resident_scratch.is_none() {
                        let t_scratch = std::time::Instant::now();
                        let stream = self.runner.as_ref().and_then(|r| r.stream.as_ref());
                        self.resident_scratch = Some(resident.alloc_scratch(stream)?);
                        tracing::info!(
                            "[LM] scratch alloc (14 bf16 buffers) in {}ms",
                            t_scratch.elapsed().as_millis()
                        );
                    }
                    let scratch = self
                        .resident_scratch
                        .as_mut()
                        .expect("resident scratch allocated above");

                    let runner = self.runner.as_mut().unwrap();
                    if l == 0 {
                        // One-time setup: deepstack[0] folds into the single
                        // `h` upload; deepstack[1..3] become staged device
                        // addends applied before their block.
                        if let Some(vision) = vision_output {
                            add_deepstack_host(&mut h, vision, &image_indices, 0, self.hidden_dim);
                        }
                        let t_begin = std::time::Instant::now();
                        runner.begin_device_forward(
                            &h,
                            seq_len,
                            self.hidden_dim,
                            self.num_heads,
                            self.num_kv_heads,
                            self.head_dim,
                            intermediate_dim,
                            &cos_table,
                            &sin_table,
                        )?;
                        if let Some(vision) = vision_output {
                            for ds_layer in 1..3.min(self.num_layers) {
                                let addend = deepstack_addend_device(
                                    vision,
                                    &image_indices,
                                    ds_layer,
                                    seq_len,
                                    self.hidden_dim,
                                )?;
                                runner.stage_injection(ds_layer, addend)?;
                            }
                        }
                        tracing::info!(
                            "[LM] device-resident forward armed: h uploaded once ({} tokens), arena ready in {}ms",
                            seq_len,
                            t_begin.elapsed().as_millis()
                        );
                    }

                    runner.apply_staged_injections(l)?;
                    // Borrow of the runner's stream; its last use is the
                    // refill below, releasing `runner` for the device call.
                    let stream = runner.stream.as_ref();
                    let t_refill = std::time::Instant::now();
                    resident.refill_block(l, scratch, stream)?;
                    let refill_ms = t_refill.elapsed().as_millis();

                    runner.forward_block_device(
                        &scratch.block,
                        self.num_heads,
                        self.num_kv_heads,
                        self.eps,
                    )?;
                    // The scratch block is reused across iterations — it is
                    // NOT moved into `active_gpu_block`.
                    // Per-layer phase breakdown so a slow forward names its
                    // exact segment instead of hiding behind a silent gap.
                    if let Some(p) = runner.last_device_phases {
                        tracing::info!(
                            "[LM] layer {}/{}, refill {}ms | norm {} qkv {} attn {} attn_out {} ffn {} swiglu {} down {} | tot {}ms cum {:.1}s",
                            l + 1,
                            self.num_layers,
                            refill_ms,
                            p.norm,
                            p.qkv,
                            p.attn,
                            p.attn_out,
                            p.ffn,
                            p.swiglu,
                            p.down,
                            p.total,
                            t_loop.elapsed().as_secs_f32()
                        );
                    }
                }
            } else {
                // Ring-Safety verified fallback probe for CPU testing
                let block = if !self.blocks.is_empty() {
                    self.blocks[l].clone()
                } else {
                    self.load_block(l)?
                };
                let runner = self.runner.as_mut().unwrap();
                runner.forward_block_cpu_probe(
                    &block,
                    &mut h,
                    seq_len,
                    &cos_table,
                    &sin_table,
                    attention_mask,
                    is_causal,
                )?;
            }
        }

        // Single host round-trip at the end of the device-resident forward.
        if device_resident {
            h = self
                .runner
                .as_mut()
                .expect("runner initialized above")
                .finish_device_forward()?;
            tracing::info!(
                "[LM] device-resident forward finished: hidden states read back ({} tokens) in {:.1}s",
                seq_len,
                t_loop.elapsed().as_secs_f32()
            );
        }

        if !retain_device {
            self.drop_device()?;
        }

        // Contract strictly preserved: hidden states returned BEFORE final RMSNorm
        EncoderOutput::new(
            h,
            active_mask,
            image_mask,
            1, // batch
            seq_len,
            self.hidden_dim,
        )
    }

    /// Bulk-loads the full-VRAM Q8_0 resident set from the bound GGUF file.
    ///
    /// Requires `self.file` — loud `ContractViolation` when absent (the
    /// resident path has no other weight source, mirroring the streaming
    /// path's error). `progress`, when supplied, fires per block during the
    /// upload.
    fn load_resident_q8(
        &mut self,
        progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> Result<(), EncoderError> {
        let file = self.file.ok_or_else(|| {
            EncoderError::ContractViolation(
                "resident Q8_0 load: no GGUF file bound to the model".to_string(),
            )
        })?;
        let resident = ResidentLmQ8::from_gguf(
            file,
            self.num_layers,
            self.hidden_dim,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            progress,
        )?;
        self.resident_q8 = Some(resident);
        Ok(())
    }

    /// Convenience wrapper for GPU forward execution that automatically releases GPU memory.
    pub fn forward_gpu(
        &mut self,
        token_ids: &[u32],
        vision_output: Option<&VisionOutput>,
        multimodal_items: Option<&[MultimodalItem]>,
        attention_mask: Option<&[bool]>,
        is_causal: bool,
    ) -> Result<EncoderOutput, EncoderError> {
        self.forward_gpu_with_retention(
            token_ids,
            vision_output,
            multimodal_items,
            attention_mask,
            is_causal,
            false,
            None,
        )
    }
}

/// Host-side deepstack injection (host-executed branches): `h[tok_pos] +=
/// deepstack[layer][vis_idx]`, matching `transformers` `_deepstack_process`.
fn add_deepstack_host(
    h: &mut [f32],
    vision: &VisionOutput,
    image_indices: &[usize],
    layer: usize,
    hidden_dim: usize,
) {
    for (vis_idx, &tok_pos) in image_indices.iter().enumerate() {
        let ds_slice =
            &vision.deepstack_embeds[layer][vis_idx * hidden_dim..(vis_idx + 1) * hidden_dim];
        let h_slice = &mut h[tok_pos * hidden_dim..(tok_pos + 1) * hidden_dim];
        for d in 0..hidden_dim {
            h_slice[d] += ds_slice[d];
        }
    }
}

/// Builds the device deepstack addend for `layer`: a `[seq_len, hidden_dim]`
/// bf16 buffer holding the deepstack rows at the visual token positions and
/// zeros everywhere else, so a banded `c = h + addend` is exactly the
/// position-scoped injection. Uploaded once per forward, applied (and
/// released) before its block.
fn deepstack_addend_device(
    vision: &VisionOutput,
    image_indices: &[usize],
    layer: usize,
    seq_len: usize,
    hidden_dim: usize,
) -> Result<GpuBuffer<bf16>, EncoderError> {
    let mut addend = vec![bf16::ZERO; seq_len * hidden_dim];
    for (vis_idx, &tok_pos) in image_indices.iter().enumerate() {
        let ds_slice =
            &vision.deepstack_embeds[layer][vis_idx * hidden_dim..(vis_idx + 1) * hidden_dim];
        for d in 0..hidden_dim {
            addend[tok_pos * hidden_dim + d] = bf16::from_f32(ds_slice[d]);
        }
    }
    Ok(GpuBuffer::from_host_slice(&addend)?)
}

/// Architecture dimensions of an LM GGUF, read from its metadata with the
/// exact keys and defaults of [`Qwen3VlLmModel::from_gguf`]:
/// `(num_layers, hidden_dim, num_heads, num_kv_heads, head_dim)`.
///
/// Exposed for the phase-plan builder, which must size the embed phase
/// from the manifest alone before any model exists.
pub fn lm_dims_from_meta(file: &GgufFile) -> (usize, usize, usize, usize, usize) {
    let meta = file.meta();

    let num_layers = meta
        .metadata("qwen2.block_count")
        .or_else(|| meta.metadata("block_count"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(36);

    let hidden_dim = meta
        .metadata("qwen2.embedding_length")
        .or_else(|| meta.metadata("embedding_length"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(4096);

    let num_heads = meta
        .metadata("qwen2.attention.head_count")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(32);

    let num_kv_heads = meta
        .metadata("qwen2.attention.head_count_kv")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(8);

    let head_dim = meta
        .metadata("qwen2.attention.key_length")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or_else(|| hidden_dim.checked_div(num_heads).unwrap_or(128));

    (num_layers, hidden_dim, num_heads, num_kv_heads, head_dim)
}
