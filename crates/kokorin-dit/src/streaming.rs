//! Streaming block loader for `QwenImage21Transformer2DModel`.
//!
//! Dequantizes one transformer block at a time from a memory-mapped GGUF file
//! so working RAM stays bounded. Tensor names follow the primary GGUF mapping
//! `transformer_blocks.N.*`; the legacy
//! `blk.N.*` names are accepted as a fallback for early synthetic fixtures.
//! Every lookup fails loud (`MissingTensor`) — there are no silent fallbacks.

use crate::error::DitError;
use crate::gpu::{GpuBlockTensorsQ8, Q8Weight};
use crate::weights::DitWeights;
use kokorin_backend::{upload_file_range, HipStream, YieldScheduler, DEFAULT_CHUNK_BYTES};
use kokorin_config::DitWeightResidency;
use kokorin_gguf::{GgmlDType, GgufFile};
use kokorin_mem::MemError;
use std::sync::atomic::{AtomicBool, Ordering};

/// Dequantized tensors for a single DiT transformer block.
///
/// Kept transiently in memory during the block's forward pass, then dropped to
/// free RAM. Shapes (row-major `[out, in]`, as `dequant_f32()` returns):
/// `attn_*` `[hidden, hidden]`, `q_norm`/`k_norm` `[head_dim]`,
/// `mlp_gate`/`mlp_proj` `[inter, hidden]`, `mlp_out` `[hidden, inter]`.
#[derive(Clone, Debug)]
pub struct DitBlockTensors {
    pub block_idx: usize,
    pub attn_q: Vec<f32>,
    pub attn_k: Vec<f32>,
    pub attn_v: Vec<f32>,
    pub attn_out: Vec<f32>,
    /// Per-head QK RMSNorm weight (`attn.norm_q.weight`), plain (not zero-centered).
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// `img_mlp.gate_layer.weight`.
    pub mlp_gate: Vec<f32>,
    /// `img_mlp.proj.weight`.
    pub mlp_proj: Vec<f32>,
    /// `img_mlp.out.weight`.
    pub mlp_out: Vec<f32>,
}

/// Per-block tensor name set: primary `transformer_blocks.N.*` with legacy
/// `blk.N.*` fallback.
struct BlockNames {
    q: String,
    k: String,
    v: String,
    out: String,
    q_norm: String,
    k_norm: String,
    gate: String,
    proj: String,
    down: String,
}

fn block_names(file: &GgufFile, block_idx: usize) -> BlockNames {
    let primary = format!("transformer_blocks.{block_idx}.attn.to_q.weight");
    if file.tensor(&primary).is_ok() {
        BlockNames {
            q: primary,
            k: format!("transformer_blocks.{block_idx}.attn.to_k.weight"),
            v: format!("transformer_blocks.{block_idx}.attn.to_v.weight"),
            out: format!("transformer_blocks.{block_idx}.attn.to_out.0.weight"),
            q_norm: format!("transformer_blocks.{block_idx}.attn.norm_q.weight"),
            k_norm: format!("transformer_blocks.{block_idx}.attn.norm_k.weight"),
            gate: format!("transformer_blocks.{block_idx}.img_mlp.gate_layer.weight"),
            proj: format!("transformer_blocks.{block_idx}.img_mlp.proj.weight"),
            down: format!("transformer_blocks.{block_idx}.img_mlp.out.weight"),
        }
    } else {
        BlockNames {
            q: format!("blk.{block_idx}.attn_q.weight"),
            k: format!("blk.{block_idx}.attn_k.weight"),
            v: format!("blk.{block_idx}.attn_v.weight"),
            out: format!("blk.{block_idx}.attn_out.weight"),
            q_norm: format!("blk.{block_idx}.q_norm.weight"),
            k_norm: format!("blk.{block_idx}.k_norm.weight"),
            gate: format!("blk.{block_idx}.ffn_gate.weight"),
            proj: format!("blk.{block_idx}.ffn_up.weight"),
            down: format!("blk.{block_idx}.ffn_down.weight"),
        }
    }
}

/// Streams and dequantizes DiT transformer blocks on-demand from a
/// memory-mapped GGUF file.
pub struct BlockStreamer<'a> {
    file: &'a GgufFile,
    block_count: usize,
}

impl<'a> BlockStreamer<'a> {
    pub fn new(file: &'a GgufFile) -> Result<Self, DitError> {
        let block_count = file
            .meta()
            .metadata("qwen21_image.block_count")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                // Infer from tensor names: count max block index + 1
                let mut max_b = 0;
                for name in file.meta().tensor_names() {
                    let rest = name
                        .strip_prefix("blk.")
                        .or_else(|| name.strip_prefix("transformer_blocks."));
                    if let Some(idx_str) = rest.and_then(|r| r.split('.').next()) {
                        if let Ok(idx) = idx_str.parse::<usize>() {
                            max_b = max_b.max(idx + 1);
                        }
                    }
                }
                max_b
            });

        Ok(Self { file, block_count })
    }

    pub fn block_count(&self) -> usize {
        self.block_count
    }

    /// Derives the intermediate MLP dimension from block 0's gate tensor
    /// header, if available (header-only: no tensor payload is materialized).
    /// `None` when the file carries no `img_mlp` gate tensor.
    pub fn intermediate_dim(&self, hidden_dim: usize) -> Option<usize> {
        let names = block_names(self.file, 0);
        self.file
            .meta()
            .find(&names.gate)
            .map(|t| (t.n_elements() as usize) / hidden_dim)
    }

    /// Dtype of block `block_idx`'s attention Q matrix — the probe tensor for
    /// `DitWeightResidency::Auto` (a file whose block matrices are Q8_0
    /// supports Q8-resident loading; anything else loads bf16-resident).
    pub fn block_q_dtype(&self, block_idx: usize) -> Option<GgmlDType> {
        let names = block_names(self.file, block_idx);
        self.file.meta().find(&names.q).map(|t| t.dtype)
    }

    /// Resolves `DitWeightResidency::Auto` against the file: Q8_0 block
    /// matrices load Q8-resident, everything else bf16-resident. An explicit
    /// value passes through (a mismatch fails loud at per-tensor load).
    pub fn resolve_residency(&self, residency: DitWeightResidency) -> DitWeightResidency {
        match residency {
            DitWeightResidency::Auto => {
                if self.block_q_dtype(0) == Some(GgmlDType::Q8_0) {
                    DitWeightResidency::Q8
                } else {
                    DitWeightResidency::Bf16
                }
            }
            explicit => explicit,
        }
    }

    /// Loads and dequantizes tensors for a single block `block_idx`.
    ///
    /// `head_dim` validates the per-head QK norm vectors; a length mismatch
    /// fails loud.
    pub fn load_block(
        &self,
        block_idx: usize,
        head_dim: usize,
    ) -> Result<DitBlockTensors, DitError> {
        let names = block_names(self.file, block_idx);
        let attn_q = self.load_tensor(&names.q)?;
        let attn_k = self.load_tensor(&names.k)?;
        let attn_v = self.load_tensor(&names.v)?;
        let attn_out = self.load_tensor(&names.out)?;
        let q_norm = self.load_norm_tensor(&names.q_norm, head_dim)?;
        let k_norm = self.load_norm_tensor(&names.k_norm, head_dim)?;
        let mlp_gate = self.load_tensor(&names.gate)?;
        let mlp_proj = self.load_tensor(&names.proj)?;
        let mlp_out = self.load_tensor(&names.down)?;

        Ok(DitBlockTensors {
            block_idx,
            attn_q,
            attn_k,
            attn_v,
            attn_out,
            q_norm,
            k_norm,
            mlp_gate,
            mlp_proj,
            mlp_out,
        })
    }

    /// Loads block `block_idx` into GPU VRAM with the block's LoRA delta
    /// merged into the raw packed weight bytes ONCE per adapter generation,
    /// then uploaded through the exact pipeline
    /// [`BlockStreamer::load_block_gpu`] uses — mapped raw bytes H2D, then
    /// dequant and transpose on GPU. An adapted streamed block therefore
    /// costs a step the same as an un-adapted one: the CPU
    /// dequant/merge/requant runs at most once per adapted tensor per
    /// adapter generation, on first touch, memoized in `cache` (built at
    /// `DitModel::set_lora`).
    ///
    /// Adapted targets are replaced by `GgufTensor` views over the merged
    /// bytes (same dtype, same length); un-adapted targets and the two QK
    /// norms load straight from the mapping and touch no cache slot.
    pub fn load_block_gpu_lora(
        &self,
        block_idx: usize,
        hidden_dim: usize,
        head_dim: usize,
        block_lora: &crate::lora::BlockLora,
        cache: &crate::lora::StreamMergeCache,
        stream: Option<&kokorin_backend::HipStream>,
    ) -> Result<crate::gpu::GpuBlockWeights, DitError> {
        use crate::lora::STREAM_MERGE_TARGETS;

        let names = block_names(self.file, block_idx);
        let payload = |name: &str| -> Result<crate::gpu::MatrixPayload<'_>, DitError> {
            let tensor = self
                .file
                .tensor(name)
                .map_err(|_| DitError::MissingTensor(name.to_string()))?;
            Ok(crate::gpu::MatrixPayload { tensor })
        };
        // Replaces the mapped tensor with a view over the merged bytes for an
        // adapted target (`target_idx` is the `STREAM_MERGE_TARGETS` position);
        // passes the original through otherwise.
        fn merged_or_none(
            cache: &crate::lora::StreamMergeCache,
            block_idx: usize,
            target_idx: usize,
            block_lora: &crate::lora::BlockLora,
            tensor: &kokorin_gguf::GgufTensor<'_>,
            in_features: usize,
            out_features: usize,
        ) -> Result<Option<std::sync::Arc<Vec<u8>>>, DitError> {
            let layers = block_lora.get_target(STREAM_MERGE_TARGETS[target_idx]);
            if layers.is_empty() {
                return Ok(None);
            }
            cache
                .merged_tensor(
                    block_idx,
                    target_idx,
                    tensor,
                    layers,
                    in_features,
                    out_features,
                )
                .map(Some)
        }
        fn view<'a>(
            original: &kokorin_gguf::GgufTensor<'a>,
            merged: &'a Option<std::sync::Arc<Vec<u8>>>,
        ) -> kokorin_gguf::GgufTensor<'a> {
            match merged {
                Some(bytes) => kokorin_gguf::GgufTensor {
                    info: original.info,
                    data: bytes.as_slice(),
                },
                None => *original,
            }
        }

        // All nine payloads are opened up front and the merged byte buffers
        // are bound in this frame, so the `GgufTensor` views over them stay
        // valid for `from_payload` below.
        let q = payload(&names.q)?;
        let k = payload(&names.k)?;
        let v = payload(&names.v)?;
        let out = payload(&names.out)?;
        let gate = payload(&names.gate)?;
        let proj = payload(&names.proj)?;
        let down = payload(&names.down)?;
        // Target dims mirror `merge_into_block`'s per-target mapping: attn
        // weights are [hidden, hidden], gate/proj are [inter, hidden] and
        // down is [hidden, inter] row-major.
        let inter = gate.tensor.n_elements() as usize / hidden_dim;
        let m_q = merged_or_none(
            cache, block_idx, 0, block_lora, &q.tensor, hidden_dim, hidden_dim,
        )?;
        let m_k = merged_or_none(
            cache, block_idx, 1, block_lora, &k.tensor, hidden_dim, hidden_dim,
        )?;
        let m_v = merged_or_none(
            cache, block_idx, 2, block_lora, &v.tensor, hidden_dim, hidden_dim,
        )?;
        let m_out = merged_or_none(
            cache,
            block_idx,
            3,
            block_lora,
            &out.tensor,
            hidden_dim,
            hidden_dim,
        )?;
        let m_gate = merged_or_none(
            cache,
            block_idx,
            4,
            block_lora,
            &gate.tensor,
            hidden_dim,
            inter,
        )?;
        let m_proj = merged_or_none(
            cache,
            block_idx,
            5,
            block_lora,
            &proj.tensor,
            hidden_dim,
            inter,
        )?;
        let m_down = merged_or_none(
            cache,
            block_idx,
            6,
            block_lora,
            &down.tensor,
            inter,
            hidden_dim,
        )?;

        let block = crate::gpu::BlockPayload {
            q: crate::gpu::MatrixPayload {
                tensor: view(&q.tensor, &m_q),
            },
            k: crate::gpu::MatrixPayload {
                tensor: view(&k.tensor, &m_k),
            },
            v: crate::gpu::MatrixPayload {
                tensor: view(&v.tensor, &m_v),
            },
            out: crate::gpu::MatrixPayload {
                tensor: view(&out.tensor, &m_out),
            },
            q_norm: payload(&names.q_norm)?,
            k_norm: payload(&names.k_norm)?,
            gate: crate::gpu::MatrixPayload {
                tensor: view(&gate.tensor, &m_gate),
            },
            proj: crate::gpu::MatrixPayload {
                tensor: view(&proj.tensor, &m_proj),
            },
            down: crate::gpu::MatrixPayload {
                tensor: view(&down.tensor, &m_down),
            },
        };
        crate::gpu::GpuBlockTensors::from_payload(block_idx, &block, hidden_dim, head_dim, stream)
            .map(crate::gpu::GpuBlockWeights::Bf16)
            .map_err(DitError::BackendError)
    }

    /// Loads tensors for a single block `block_idx` directly into GPU memory.
    ///
    /// `DitWeightResidency::Q8` keeps the raw Q8_0 bytes resident and skips
    /// the load-time dequant (per-GEMM dequant happens at step time into the
    /// runner's workspace); anything else dequantizes and transposes at load
    /// exactly as before. `Bf16` on a Q8_0 file dequantizes during load with
    /// the GPU kernels — the reference path for the q8 parity test. Q8_0
    /// raw bytes upload straight from the mapping; the GPU dequant + transpose
    /// is the load win (see `kokorin_dit::gpu::MatrixPayload`).
    pub fn load_block_gpu(
        &self,
        block_idx: usize,
        hidden_dim: usize,
        head_dim: usize,
        residency: DitWeightResidency,
        stream: Option<&kokorin_backend::HipStream>,
    ) -> Result<crate::gpu::GpuBlockWeights, DitError> {
        let names = block_names(self.file, block_idx);
        let payload = |name: &str| -> Result<crate::gpu::MatrixPayload<'_>, DitError> {
            let tensor = self
                .file
                .tensor(name)
                .map_err(|_| DitError::MissingTensor(name.to_string()))?;
            Ok(crate::gpu::MatrixPayload { tensor })
        };
        let block = crate::gpu::BlockPayload {
            q: payload(&names.q)?,
            k: payload(&names.k)?,
            v: payload(&names.v)?,
            out: payload(&names.out)?,
            q_norm: payload(&names.q_norm)?,
            k_norm: payload(&names.k_norm)?,
            gate: payload(&names.gate)?,
            proj: payload(&names.proj)?,
            down: payload(&names.down)?,
        };

        if residency == DitWeightResidency::Q8 {
            crate::gpu::GpuBlockTensorsQ8::from_payload(
                block_idx, &block, hidden_dim, head_dim, stream,
            )
            .map(crate::gpu::GpuBlockWeights::Q8)
            .map_err(DitError::BackendError)
        } else {
            crate::gpu::GpuBlockTensors::from_payload(
                block_idx, &block, hidden_dim, head_dim, stream,
            )
            .map(crate::gpu::GpuBlockWeights::Bf16)
            .map_err(DitError::BackendError)
        }
    }

    /// Loads block `block_idx` into GPU VRAM through the CHUNKED upload
    /// pipeline (Q8-resident only): every GEMM's raw Q8_0 bytes stream
    /// disk → VRAM per-tensor via `kokorin_backend::transfer::
    /// upload_file_range` (parallel `pread` into a constant pinned ring —
    /// the loader's host footprint is the ring, never the tensor), while the
    /// two QK norms (512 bytes at the reference class) keep the existing
    /// mapped-copy helper. This is the variant the background prefetch job
    /// runs; the mapped whole-tensor memcpy of [`BlockStreamer::load_block_gpu`]
    /// stays for the synchronous bf16 fallback residency.
    ///
    /// `scheduler` paces one yield per tensor (the bounded-load cadence);
    /// `cancel` is observed between tensors and aborts loud with
    /// [`MemError::Cancelled`]. Every shape/dtype violation fails loud
    /// exactly like `GpuBlockTensorsQ8::from_payload`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_block_gpu_q8_streamed(
        &self,
        block_idx: usize,
        hidden_dim: usize,
        head_dim: usize,
        stream: Option<&HipStream>,
        scheduler: &mut YieldScheduler,
        cancel: &AtomicBool,
    ) -> Result<crate::gpu::GpuBlockWeights, DitError> {
        // Header-only spans: (offset in file, byte length, element count).
        let span = |name: &str| -> Result<(u64, u64, u64), DitError> {
            let (info, offset, byte_len) = self
                .file
                .tensor_file_span(name)
                .map_err(|_| DitError::MissingTensor(name.to_string()))?;
            Ok((offset, byte_len, info.n_elements()))
        };

        // Uploads one raw Q8_0 GEMM matrix as a resident `Q8Weight`,
        // streaming the file range through the pinned ring.
        let upload_q8 = |name: &str,
                         in_features: usize,
                         out_features: usize,
                         expected_elements: u64|
         -> Result<Q8Weight, DitError> {
            if cancel.load(Ordering::SeqCst) {
                return Err(MemError::Cancelled.into());
            }
            let (info, offset, byte_len) = self
                .file
                .tensor_file_span(name)
                .map_err(|_| DitError::MissingTensor(name.to_string()))?;
            if info.dtype != GgmlDType::Q8_0 {
                return Err(DitError::InvalidShape(format!(
                    "streamed q8-resident DiT weights need Q8_0 tensors: '{name}' is {}",
                    info.dtype.name()
                )));
            }
            if info.n_elements() != expected_elements {
                return Err(DitError::InvalidShape(format!(
                    "tensor '{name}' has {} elements, expected {in_features} x \
                     {out_features} = {expected_elements}",
                    info.n_elements()
                )));
            }
            let raw = upload_file_range(
                self.file.file(),
                offset,
                byte_len,
                stream,
                DEFAULT_CHUNK_BYTES,
            )?;
            Ok(Q8Weight {
                raw,
                in_features,
                out_features,
            })
        };
        let mut yield_once = || -> Result<(), DitError> {
            scheduler
                .step_and_yield_hip(None)
                .map(|_| ())
                .map_err(DitError::BackendError)
        };

        // Intermediate dim from the gate weight's element count (header only),
        // with the same loud shape contract as `GpuBlockTensorsQ8::from_payload`.
        let names = block_names(self.file, block_idx);
        let (.., gate_elements) = span(&names.gate)?;
        let intermediate_dim = (gate_elements as usize) / hidden_dim;
        if intermediate_dim == 0 || !(gate_elements as usize).is_multiple_of(hidden_dim) {
            return Err(DitError::InvalidShape(format!(
                "mlp_gate element count {gate_elements} is not a positive multiple of \
                 hidden_dim {hidden_dim}"
            )));
        }

        let hidden_u = hidden_dim as u64;
        let inter_u = intermediate_dim as u64;
        let attn_q = upload_q8(&names.q, hidden_dim, hidden_dim, hidden_u * hidden_u)?;
        yield_once()?;
        let attn_k = upload_q8(&names.k, hidden_dim, hidden_dim, hidden_u * hidden_u)?;
        yield_once()?;
        let attn_v = upload_q8(&names.v, hidden_dim, hidden_dim, hidden_u * hidden_u)?;
        yield_once()?;
        let attn_out = upload_q8(&names.out, hidden_dim, hidden_dim, hidden_u * hidden_u)?;
        yield_once()?;

        // Norms are 128 elements at the reference class — the mapped-copy
        // helper keeps their load identical to the synchronous path.
        if cancel.load(Ordering::SeqCst) {
            return Err(MemError::Cancelled.into());
        }
        let payload = |name: &str| -> Result<crate::gpu::MatrixPayload<'_>, DitError> {
            let tensor = self
                .file
                .tensor(name)
                .map_err(|_| DitError::MissingTensor(name.to_string()))?;
            Ok(crate::gpu::MatrixPayload { tensor })
        };
        let q_norm = crate::gpu::load_norm_tensor_gpu(&payload(&names.q_norm)?, head_dim, stream)
            .map_err(DitError::BackendError)?;
        let k_norm = crate::gpu::load_norm_tensor_gpu(&payload(&names.k_norm)?, head_dim, stream)
            .map_err(DitError::BackendError)?;
        yield_once()?;

        let mlp_gate = upload_q8(
            &names.gate,
            hidden_dim,
            intermediate_dim,
            hidden_u * inter_u,
        )?;
        yield_once()?;
        let mlp_proj = upload_q8(
            &names.proj,
            hidden_dim,
            intermediate_dim,
            hidden_u * inter_u,
        )?;
        yield_once()?;
        let mlp_down = upload_q8(
            &names.down,
            intermediate_dim,
            hidden_dim,
            inter_u * hidden_u,
        )?;
        yield_once()?;

        let vram_bytes = attn_q.raw.len()
            + attn_k.raw.len()
            + attn_v.raw.len()
            + attn_out.raw.len()
            + (q_norm.len() + k_norm.len()) * std::mem::size_of::<half::bf16>()
            + mlp_gate.raw.len()
            + mlp_proj.raw.len()
            + mlp_down.raw.len();

        Ok(crate::gpu::GpuBlockWeights::Q8(GpuBlockTensorsQ8 {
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
        }))
    }

    /// Manifest size of every transformer block's resident weight payload,
    /// in bytes (header-only walk — no tensor is materialized). Feeds the
    /// DiT weight-footprint accounting: the raw Q8_0 bytes the
    /// streamed loader uploads, or their bf16-resident dequantization.
    pub fn block_weight_bytes(&self) -> u64 {
        let mut total = 0u64;
        for b in 0..self.block_count {
            let names = block_names(self.file, b);
            for name in [
                names.q,
                names.k,
                names.v,
                names.out,
                names.q_norm,
                names.k_norm,
                names.gate,
                names.proj,
                names.down,
            ] {
                if let Ok((_, _, byte_len)) = self.file.tensor_file_span(&name) {
                    total += byte_len;
                }
            }
        }
        total
    }

    /// Dequant-workspace size for the Q8-resident step path, in bytes:
    /// two bf16 buffers of `hidden_dim * max(hidden, intermediate)`
    /// elements (`gpu::dequant_workspace_size`), derived header-only from
    /// the projection tensors. Zero when the shapes cannot be derived (the
    /// plan builder then only loses the workspace slack — the guards err on
    /// the small side only for this documented term).
    pub fn dequant_workspace_bytes(&self) -> u64 {
        let dims = (|| -> Option<(usize, usize)> {
            let context = self
                .file
                .tensor_file_span("txt_in.text_norm.weight")
                .ok()?
                .0
                .n_elements() as usize;
            let hidden = (self
                .file
                .tensor_file_span("txt_in.in_layer.weight")
                .ok()?
                .0
                .n_elements() as usize)
                / context;
            let inter = (self
                .file
                .tensor_file_span("transformer_blocks.0.img_mlp.gate_layer.weight")
                .or_else(|_| self.file.tensor_file_span("blk.0.mlp_gate.weight"))
                .ok()?
                .0
                .n_elements() as usize)
                / hidden;
            if context == 0 || hidden == 0 || inter == 0 {
                return None;
            }
            Some((hidden, inter))
        })();
        let Some((hidden, inter)) = dims else {
            return 0;
        };
        (crate::gpu::dequant_workspace_size(hidden, inter) * std::mem::size_of::<half::bf16>() * 2)
            as u64
    }

    /// Loads every non-block tensor into a [`DitWeights`], failing loud on any
    /// missing tensor.
    pub fn load_weights(&self) -> Result<DitWeights, DitError> {
        Ok(DitWeights {
            img_in: self.load_tensor("img_in.weight")?,
            txt_norm: self.load_tensor("txt_in.text_norm.weight")?,
            txt_in_in: self.load_tensor("txt_in.in_layer.weight")?,
            txt_in_out: self.load_tensor("txt_in.out_layer.weight")?,
            time_linear_1: self.load_tensor("time_text_embed.timestep_embedder.linear_1.weight")?,
            time_linear_2: self.load_tensor("time_text_embed.timestep_embedder.linear_2.weight")?,
            modulation: self.load_tensor("modulation.1.weight")?,
            norm_out_linear: self.load_tensor("norm_out.linear.weight")?,
            proj_out: self.load_tensor("proj_out.weight")?,
        })
    }

    /// Loads the model-global timestep conditioning tensors (`temb` chain +
    /// shared modulation MLP) for `hidden_dim`, failing loud on any missing
    /// tensor or shape mismatch.
    pub fn load_conditioning(
        &self,
        hidden_dim: usize,
    ) -> Result<crate::weights::TimestepConditioning, DitError> {
        let cond = crate::weights::TimestepConditioning {
            time_linear_1: self.load_tensor("time_text_embed.timestep_embedder.linear_1.weight")?,
            time_linear_2: self.load_tensor("time_text_embed.timestep_embedder.linear_2.weight")?,
            modulation: self.load_tensor("modulation.1.weight")?,
        };
        cond.validate(hidden_dim)?;
        Ok(cond)
    }

    fn load_tensor(&self, name: &str) -> Result<Vec<f32>, DitError> {
        let tensor = self
            .file
            .tensor(name)
            .map_err(|_| DitError::MissingTensor(name.to_string()))?;
        Ok(tensor.dequant_f32()?)
    }

    fn load_norm_tensor(&self, name: &str, dim: usize) -> Result<Vec<f32>, DitError> {
        let tensor = self
            .file
            .tensor(name)
            .map_err(|_| DitError::MissingTensor(name.to_string()))?;
        if tensor.n_elements() as usize != dim {
            return Err(DitError::InvalidShape(format!(
                "norm tensor '{name}' has {} elements, expected exactly {dim}",
                tensor.n_elements()
            )));
        }
        Ok(tensor.dequant_f32()?)
    }
}
