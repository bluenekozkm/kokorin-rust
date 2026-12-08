use super::config::DitConfig;
use super::joint::{assemble_joint, assemble_joint_bf16, upload_bf16, upload_raw_bf16};
use super::DitModel;
use crate::block::{layer_norm, linear, rms_norm_zero_centered, DitBlock};
use crate::conditioning::{shared_prefix_rows, DitConditioning, JointLayout};
use crate::error::DitError;
use crate::gpu::{cast_slice_bf16, cast_slice_f32, GpuBlockWeights, GpuDiTRunner};
use crate::modulation::compute_timestep_embedding;
use crate::rope::build_rope_tables;
use crate::streaming::BlockStreamer;
use crate::weights::DIT_EPS;
use kokorin_backend::HipStream;
use kokorin_config::DitWeightResidency;
use std::time::Instant;

impl DitModel {
    /// Full model forward pass using in-memory blocks.
    ///
    /// `timestep` is the oracle-scaled value (`t / 1000`); the model applies
    /// `time_factor` internally. Returns the target image's predicted velocity
    /// as `[target_tokens * out_channels]`.
    pub fn forward(&self, cond: &DitConditioning<'_>, timestep: f32) -> Result<Vec<f32>, DitError> {
        self.forward_core(cond, timestep, None)
    }

    /// Forward pass loading blocks one at a time from `streamer` (working RAM
    /// stays at one block).
    pub fn forward_streaming(
        &self,
        streamer: &BlockStreamer,
        cond: &DitConditioning<'_>,
        timestep: f32,
    ) -> Result<Vec<f32>, DitError> {
        self.forward_core(cond, timestep, Some(streamer))
    }

    /// Executes the forward pass on GPU by streaming blocks one at a time from
    /// GGUF storage (or from `gpu_blocks` when they are resident).
    pub fn forward_streaming_gpu(
        &self,
        streamer: &BlockStreamer,
        runner: &mut GpuDiTRunner,
        cond: &DitConditioning<'_>,
        timestep: f32,
    ) -> Result<Vec<f32>, DitError> {
        // Sync-free step-perf buckets start at zero for this step: host
        // `Instant` wraps only — no syncs, no extra dispatches, no scheduler
        // changes (the job layer reads them via `DitModel::last_step_perf`).
        // The entry checkpoint is captured before the reset so the reset
        // cost itself stays inside a named interval: the job
        // layer diffs `entry_from` against its pre-call instant (`entry`)
        // and `done_at` against its post-call instant (`tail`).
        let entry_from = Instant::now();
        runner.step_perf.reset();
        runner.step_perf.entry_from = Some(entry_from);
        // The head region splits into five disjoint sub-buckets
        // (lay → emb → mod → fp → glue) that sum to `head_ms`; every host
        // instruction between the fn top and the txt section lands in
        // exactly one of them.
        let t_lay = Instant::now();
        let config = &self.config;
        let head_dim = config.effective_head_dim()?;
        let layout = JointLayout::build(cond, config.in_channels)?;
        runner.step_perf.head_lay_ms += t_lay.elapsed().as_secs_f64() * 1000.0;

        // temb rows: the sampled-timestep row only — the t = 0 row comes
        // from the model-level `head_consts` cache (job-invariant, computed
        // once at construction).
        let t_emb = Instant::now();
        let temb_t = self.timestep_row(timestep);
        runner.step_perf.head_emb_ms += t_emb.elapsed().as_secs_f64() * 1000.0;
        // Shared modulation MLP: the sampled-timestep temb row through the
        // `[4·hidden, hidden]` f32 weight; the t = 0 row is cached.
        let t_mod = Instant::now();
        let mod_params = self.modulation_params(&temb_t);
        runner.step_perf.head_mod_ms += t_mod.elapsed().as_secs_f64() * 1000.0;

        let t_fp = Instant::now();
        let fingerprint = crate::gpu::step_fingerprint(
            cond.txt_embeddings,
            cond.image_pad_mask,
            cond.latents,
            cond.img_shapes,
            config.hidden_dim,
            config.context_dim,
            config.in_channels,
        );
        let same_job = fingerprint != 0 && runner.job_fingerprint == fingerprint;
        runner.job_fingerprint = fingerprint;
        // A new job invalidates any previous capture: reset the capture
        // fingerprint so a step-1 failure before the block loop cannot leave
        // a stale one behind. The P3 shared-prefix design reads it from the
        // pos runner to decide whether its cache is shareable — a stale
        // fingerprint must never make the pos cache look captured.
        if !same_job {
            runner.kv_capture_fingerprint = 0;
        }
        // Prefix KV-cache mode (`runtime.use_kv_cache`): the first step of a
        // job PREFILLS (full sequence + per-block capture); later steps of
        // the same job DECODE over the target rows only.
        let kv_decode =
            runner.kv_cache_enabled && same_job && runner.kv_capture_fingerprint == fingerprint;
        // P3 shared-prefix design: the uncond runner's step 1 runs a PARTIAL
        // prefill over the band rows (unique trailing text + target) while
        // the shared reference-image rows are served as read-only keys from
        // the pos runner's cache (`kv_shared`, wired by the model at the top
        // of every uncond forward). Steps 2..N decode as usual.
        let partial_prefill = runner.kv_cache_enabled
            && !kv_decode
            && runner.kv_shared.is_some()
            && runner.shared_len > 0;
        runner.step_perf.kv_decode_step = kv_decode;
        runner.step_perf.head_fp_ms += t_fp.elapsed().as_secs_f64() * 1000.0;

        let t_glue = Instant::now();

        // 1. txt chain: zero-centered RMSNorm (CPU, fp32) → GPU banded GEMMs.
        runner.ensure_projections(&self.weights, config)?;

        struct Lease {
            lease_stream: Option<HipStream>,
            lease_projections: Option<crate::gpu::GpuProjections>,
        }
        let mut lease = Lease {
            lease_stream: runner.stream.take(),
            lease_projections: runner.projections.take(),
        };
        let restore =
            |runner: &mut GpuDiTRunner, lease: &mut Lease, result: Result<Vec<f32>, DitError>| {
                runner.stream = lease.lease_stream.take();
                runner.projections = lease.lease_projections.take();
                result
            };
        let restore_unit =
            |runner: &mut GpuDiTRunner, lease: &mut Lease, result: Result<(), DitError>| {
                restore(runner, lease, result.map(|()| Vec::new()))
            };
        let Some(projections) = lease.lease_projections.take() else {
            return restore(
                runner,
                &mut lease,
                Err(DitError::InvalidShape(
                    "projections were not uploaded".to_string(),
                )),
            );
        };
        let stream = lease.lease_stream.as_ref();

        let txt_rows = cond.txt_embeddings.len() / config.context_dim;
        let cached_txt: Option<std::sync::Arc<Vec<half::bf16>>> = if same_job {
            runner
                .txt_cache
                .as_ref()
                .filter(|c| c.fingerprint == fingerprint && c.txt_rows == txt_rows)
                .map(|c| c.txt_bf16.clone())
        } else {
            None
        };

        // The head region ends here: everything from the fn top through the
        // layout build, modulation params, fingerprint and projection /
        // txt-cache checks is the `head_ms` bucket,
        // split into the lay/emb/mod/fp/glue sub-buckets. The txt
        // chain below reuses this instant as its own start so the buckets
        // stay contiguous.
        let t_txt = Instant::now();
        runner.step_perf.head_glue_ms += t_txt.duration_since(t_glue).as_secs_f64() * 1000.0;
        runner.step_perf.head_ms += t_txt.duration_since(entry_from).as_secs_f64() * 1000.0;

        let txt_host: Option<std::sync::Arc<Vec<half::bf16>>> = if kv_decode {
            // DECODE step: the prefix rows live in the K/V cache — the txt
            // chain does not run at all.
            None
        } else {
            Some(match cached_txt {
                Some(cached) => cached,
                None => {
                    let txt_normed = rms_norm_zero_centered(
                        cond.txt_embeddings,
                        &self.weights.txt_norm,
                        DIT_EPS,
                    );
                    let mut d_normed = upload_bf16(&txt_normed, stream)?;
                    let mut d_act = kokorin_backend::GpuBuffer::<half::bf16>::alloc(
                        txt_rows * config.hidden_dim,
                    )?;
                    let res = runner.dispatch_banded_gemm(
                        &d_normed,
                        &projections.d_txt_in_in,
                        &mut d_act,
                        txt_rows as u32,
                        config.hidden_dim as u32,
                        config.context_dim as u32,
                    );
                    if let Err(e) = res {
                        return restore(runner, &mut lease, Err(e.into()));
                    }
                    let res = crate::gpu::gelu_tanh_device(
                        runner,
                        &d_act,
                        &mut d_normed,
                        txt_rows * config.hidden_dim,
                    );
                    if res.is_err() {
                        return restore_unit(runner, &mut lease, res);
                    }
                    let mut d_txt = kokorin_backend::GpuBuffer::<half::bf16>::alloc(
                        txt_rows * config.hidden_dim,
                    )?;
                    let res = runner.dispatch_banded_gemm(
                        &d_normed,
                        &projections.d_txt_in_out,
                        &mut d_txt,
                        txt_rows as u32,
                        config.hidden_dim as u32,
                        config.hidden_dim as u32,
                    );
                    if let Err(e) = res {
                        return restore(runner, &mut lease, Err(e.into()));
                    }
                    let mut txt_host = vec![half::bf16::ZERO; txt_rows * config.hidden_dim];
                    let res = d_txt.copy_to_host(&mut txt_host);
                    drop(d_normed);
                    drop(d_txt);
                    if let Err(e) = res {
                        return restore(runner, &mut lease, Err(e.into()));
                    }
                    let cached = std::sync::Arc::new(txt_host);
                    runner.txt_cache = Some(crate::gpu::TxtProjectionCache {
                        fingerprint,
                        txt_bf16: cached.clone(),
                        txt_rows,
                    });
                    runner.step_perf.txt_ms += t_txt.elapsed().as_secs_f64() * 1000.0;
                    cached
                }
            })
        };
        if let Err(e) = runner.mark(crate::gpu::DiTStage::Transfers) {
            return restore_unit(runner, &mut lease, Err(e.into()));
        }

        // 4. RoPE tables for the joint sequence (both modes: the decode
        // rotates the target rows with the tables of their GLOBAL positions).
        let t_rope = Instant::now();
        let rope = match build_rope_tables(
            cond.img_shapes,
            &layout.image_pad_mask,
            config.axes_dims,
            config.theta,
        ) {
            Ok(rope) => rope,
            Err(e) => return restore(runner, &mut lease, Err(e)),
        };
        runner.step_perf.rope_ms += t_rope.elapsed().as_secs_f64() * 1000.0;

        // 2/3/5. Sequence construction. The prefill path runs img_in over all
        // image rows, assembles the joint sequence on host and uploads it;
        // the KV-cache DECODE path runs img_in over the TARGET latents only —
        // the joint latents pack condition rows first, target last, and the
        // target joint rows are exactly those target img rows in order — so
        // the GEMM output IS the compacted joint sequence. No txt chain, no
        // assembly, no readback.
        let mut d_seq: kokorin_backend::GpuBuffer<half::bf16>;
        if kv_decode {
            let t_prelude = Instant::now();
            let img_rows = cond.latents.len() / config.in_channels;
            let target_rows = layout.target_tokens;
            let start_elem = img_rows.checked_sub(target_rows).ok_or_else(|| {
                DitError::InvalidShape(format!(
                    "latents img_rows {img_rows} must be >= target_rows {target_rows}"
                ))
            })? * config.in_channels;
            let d_lat = upload_bf16(&cond.latents[start_elem..], stream)?;
            let mut seq =
                kokorin_backend::GpuBuffer::<half::bf16>::alloc(target_rows * config.hidden_dim)?;
            let res = runner.dispatch_banded_gemm(
                &d_lat,
                &projections.d_img_in,
                &mut seq,
                target_rows as u32,
                config.hidden_dim as u32,
                config.in_channels as u32,
            );
            drop(d_lat);
            if let Err(e) = res {
                return restore(runner, &mut lease, Err(e.into()));
            }
            runner.step_perf.img_in_ms += t_prelude.elapsed().as_secs_f64() * 1000.0;
            if let Err(e) = runner.mark(crate::gpu::DiTStage::Transfers) {
                return restore_unit(runner, &mut lease, Err(e.into()));
            }
            d_seq = seq;
        } else {
            // img_in: latents [image_tokens, in_channels] → [image_tokens,
            // hidden]. The wrap starts right after the txt section so the
            // stage mark above stays inside a named bucket.
            let t_prelude = Instant::now();
            let img_rows = cond.latents.len() / config.in_channels;
            let d_lat = upload_bf16(cond.latents, stream)?;
            let mut d_img =
                kokorin_backend::GpuBuffer::<half::bf16>::alloc(img_rows * config.hidden_dim)?;
            let res = runner.dispatch_banded_gemm(
                &d_lat,
                &projections.d_img_in,
                &mut d_img,
                img_rows as u32,
                config.hidden_dim as u32,
                config.in_channels as u32,
            );
            if let Err(e) = res {
                return restore(runner, &mut lease, Err(e.into()));
            }
            let mut img_host = vec![half::bf16::ZERO; img_rows * config.hidden_dim];
            let res = d_img.copy_to_host(&mut img_host);
            drop(d_lat);
            drop(d_img);
            if let Err(e) = res {
                return restore(runner, &mut lease, Err(e.into()));
            }
            runner.step_perf.img_in_ms += t_prelude.elapsed().as_secs_f64() * 1000.0;

            // Host joint assembly
            let t_assemble = Instant::now();
            let txt_host = txt_host.as_deref().expect("prefill needs the txt chain");
            let seq_bf16 =
                match assemble_joint_bf16(txt_host, &img_host, &layout, config.hidden_dim) {
                    Ok(seq) => seq,
                    Err(e) => return restore(runner, &mut lease, Err(e)),
                };
            runner.step_perf.assemble_ms += t_assemble.elapsed().as_secs_f64() * 1000.0;

            // P3 shared-prefix design: the partial-prefill step uploads only
            // the band rows `[shared_len, seq_len)` (unique trailing text +
            // target) as a compacted `d_seq` — the shared rows are served as
            // read-only keys from the pos runner's cache, never re-uploaded.
            // The scratch capacity stays full-sequence (the Kᵀ/S staging and
            // the RoPE tables are full-sequence buffers).
            let seq_bf16 = if partial_prefill {
                let shared_elems = runner.shared_len * config.hidden_dim;
                seq_bf16[shared_elems..].to_vec()
            } else {
                seq_bf16
            };

            // Blocks on GPU. The `d_seq` upload wrap starts here so the stage
            // mark below stays inside the upload bucket.
            let t_upload = Instant::now();
            if let Err(e) = runner.mark(crate::gpu::DiTStage::Transfers) {
                return restore_unit(runner, &mut lease, Err(e.into()));
            }
            d_seq = match stream {
                Some(s) => kokorin_backend::GpuBuffer::from_host_slice_async(&seq_bf16, s)?,
                None => kokorin_backend::GpuBuffer::from_host_slice(&seq_bf16)?,
            };
            runner.step_perf.prelude_upload_ms += t_upload.elapsed().as_secs_f64() * 1000.0;
        }
        let t_scratch = Instant::now();

        // The scratch wrap starts right after the upload charge so the
        // per-step geometry lookups stay inside a named bucket too.
        // The scratch CAPACITY always covers the full sequence: the decode
        // step's compacted sequence lives in a smaller d_seq, but the Kᵀ/S
        // staging and the RoPE tables are full-sequence buffers.
        let num_tokens = layout.seq_len;
        let q8_resident = matches!(self.gpu_blocks.first(), Some(GpuBlockWeights::Q8(_)));
        let intermediate_dim = if let Some(first) = self.gpu_blocks.first() {
            first.intermediate_dim(config.hidden_dim)
        } else if let Some(inter) = streamer.intermediate_dim(config.hidden_dim) {
            inter
        } else {
            runner
                .scratch
                .as_ref()
                .map(|s| s.intermediate_dim)
                .unwrap_or(config.hidden_dim * 8 / 3)
        };
        let dequant_workspace_elements = if q8_resident {
            self.gpu_blocks
                .first()
                .map(GpuBlockWeights::max_weight_elements)
                .unwrap_or(0)
        } else {
            0
        };
        // The KV-cache reservation (`runtime.use_kv_cache = true`) requires
        // the materialized attention geometry — anything else fails LOUD
        // naming the knob rather than silently degrading to the uncached
        // path. The check runs at the FIRST step, before
        // any capture, so a `KOKORIN_ATTN=flash`/`simt` run never burns a
        // prefill and then dies at the first decode.
        let kv_request = if runner.kv_cache_enabled {
            let path = crate::gpu::attention_path();
            if head_dim != kokorin_backend::ATTN_HEAD_DIM
                || !matches!(path, crate::gpu::AttentionPath::Materialized)
            {
                return restore(
                    runner,
                    &mut lease,
                    Err(DitError::InvalidShape(format!(
                        "runtime.use_kv_cache = true requires the materialized attention \
                         path (head_dim {}, KOKORIN_ATTN unset or =mat); got head_dim \
                         {head_dim} with path {path:?} — set runtime.use_kv_cache = false \
                         for this configuration",
                        kokorin_backend::ATTN_HEAD_DIM
                    ))),
                );
            }
            // P3 shared-prefix design: the pos runner keeps the whole-prefix
            // cache (row_offset 0); the uncond runner's own cache holds only
            // its unique trailing rows, offset past the shared prefix
            // (`runner.shared_len`, wired by the model after the pos step).
            Some(crate::gpu::KvCacheRequest {
                prefix_len: layout.prefix_len - runner.shared_len,
                num_layers: config.num_blocks,
                storage: self.kv_cache_storage,
                row_offset: runner.shared_len,
            })
        } else {
            None
        };
        if let Err(e) = runner.prepare_step_scratch(
            num_tokens,
            config.hidden_dim,
            intermediate_dim,
            config.num_heads,
            &rope,
            &layout,
            &mod_params,
            dequant_workspace_elements,
            kv_request,
        ) {
            return restore(runner, &mut lease, Err(e));
        }
        runner.step_perf.scratch_ms += t_scratch.elapsed().as_secs_f64() * 1000.0;

        // LoRA is weight-space: an attached adapter was baked into the
        // resident GPU blocks once (attach / load boundary, see
        // `DitModel::bake_lora_gpu_blocks`), or — on this storage-streamed
        // path — merged into the raw packed weight bytes once per adapter
        // generation at first touch (`DitModel::stream_merge_cache`). No
        // per-step activation-space LoRA runs anywhere in the hot loop.

        let t_blocks = Instant::now();
        let capture_kv = runner.kv_cache_enabled && !kv_decode;
        // P3 shared-prefix design: the partial-prefill capture holds only the
        // runner's unique rows (`prefix_len - shared_len`); the shared rows
        // live in the pos cache. The pos runner (`shared_len = 0`) captures
        // its whole prefix as before.
        let capture_rows = layout.prefix_len - runner.shared_len;
        if !self.gpu_blocks.is_empty() {
            let mut result = Ok(());
            for block in &self.gpu_blocks {
                result = if kv_decode {
                    runner.forward_block_gpu_decode(
                        block,
                        &mut d_seq,
                        &mod_params,
                        &rope,
                        &layout,
                        config.hidden_dim,
                        config.num_heads,
                    )
                } else if partial_prefill {
                    runner
                        .forward_block_gpu_partial_prefill(
                            block,
                            &mut d_seq,
                            &mod_params,
                            &rope,
                            &layout,
                            config.hidden_dim,
                            config.num_heads,
                        )
                        .and_then(|()| {
                            if capture_kv {
                                runner.capture_kv_prefix(
                                    block.block_idx(),
                                    capture_rows,
                                    config.hidden_dim,
                                )
                            } else {
                                Ok(())
                            }
                        })
                } else {
                    runner
                        .forward_block_gpu(
                            block,
                            &mut d_seq,
                            &mod_params,
                            &rope,
                            &layout,
                            config.hidden_dim,
                            config.num_heads,
                        )
                        .and_then(|()| {
                            if capture_kv {
                                runner.capture_kv_prefix(
                                    block.block_idx(),
                                    capture_rows,
                                    config.hidden_dim,
                                )
                            } else {
                                Ok(())
                            }
                        })
                };
                if result.is_err() {
                    break;
                }
            }
            if let Err(e) = runner.finish_kv_capture_step(capture_kv, fingerprint, result) {
                return restore_unit(runner, &mut lease, Err(e));
            }
        } else {
            let n_blocks = streamer.block_count().min(config.num_blocks);
            let mut result = Ok(());
            for i in 0..n_blocks {
                let gpu_block = match self.lora.as_ref().and_then(|l| l.block(i)) {
                    Some(block_lora) => {
                        // Merge-once streamed load: adapted targets upload
                        // their memoized merged packed bytes
                        // (`StreamMergeCache`) through the same GPU
                        // dequant/transpose pipeline as un-adapted blocks —
                        // no per-step CPU dequant/merge, no extra PCIe
                        // traffic.
                        streamer.load_block_gpu_lora(
                            i,
                            config.hidden_dim,
                            head_dim,
                            block_lora,
                            &self.stream_merge_cache,
                            lease.lease_stream.as_ref(),
                        )
                    }
                    None => streamer.load_block_gpu(
                        i,
                        config.hidden_dim,
                        head_dim,
                        DitWeightResidency::Bf16,
                        lease.lease_stream.as_ref(),
                    ),
                };
                let gpu_block = match gpu_block {
                    Ok(b) => b,
                    Err(e) => return restore(runner, &mut lease, Err(e)),
                };
                result = if kv_decode {
                    runner.forward_block_gpu_decode(
                        &gpu_block,
                        &mut d_seq,
                        &mod_params,
                        &rope,
                        &layout,
                        config.hidden_dim,
                        config.num_heads,
                    )
                } else if partial_prefill {
                    runner
                        .forward_block_gpu_partial_prefill(
                            &gpu_block,
                            &mut d_seq,
                            &mod_params,
                            &rope,
                            &layout,
                            config.hidden_dim,
                            config.num_heads,
                        )
                        .and_then(|()| {
                            if capture_kv {
                                runner.capture_kv_prefix(
                                    gpu_block.block_idx(),
                                    capture_rows,
                                    config.hidden_dim,
                                )
                            } else {
                                Ok(())
                            }
                        })
                } else {
                    runner
                        .forward_block_gpu(
                            &gpu_block,
                            &mut d_seq,
                            &mod_params,
                            &rope,
                            &layout,
                            config.hidden_dim,
                            config.num_heads,
                        )
                        .and_then(|()| {
                            if capture_kv {
                                runner.capture_kv_prefix(
                                    gpu_block.block_idx(),
                                    capture_rows,
                                    config.hidden_dim,
                                )
                            } else {
                                Ok(())
                            }
                        })
                };
                if result.is_err() {
                    break;
                }
            }
            if let Err(e) = runner.finish_kv_capture_step(capture_kv, fingerprint, result) {
                return restore_unit(runner, &mut lease, Err(e));
            }
        }
        runner.step_perf.blocks_ms += t_blocks.elapsed().as_secs_f64() * 1000.0;
        // The attention/materialize/gemm buckets are subsets measured inside
        // the block loop; whatever host work remains (norm, modulation,
        // SwiGLU, residual submits, block yields) is named here so the
        // blocks bucket fully decomposes.
        runner.step_perf.block_other_ms = (runner.step_perf.blocks_ms
            - runner.step_perf.attn_ms
            - runner.step_perf.materialize_ms
            - runner.step_perf.gemm_ms)
            .max(0.0);

        // 6. Final stage
        let t_final = Instant::now();
        let target = layout.target_tokens;
        // Decode steps hold exactly the target rows in d_seq (compacted);
        // prefill steps hold the whole joint sequence; the partial-prefill
        // step holds the compacted band rows `[shared_len, seq_len)`, whose
        // target portion is the trailing `target` rows (offset
        // `prefix_len - shared_len` = the unique-row count).
        let start = if kv_decode {
            0
        } else if partial_prefill {
            (layout.prefix_len - runner.shared_len) * config.hidden_dim
        } else {
            (layout.seq_len - target) * config.hidden_dim
        };
        // Blocking readback #1: the target rows D2H copy drains every queued
        // block dispatch, so on a starved GPU this bucket carries the queue
        // catch-up wall (the `rb` bucket).
        let t_readback = Instant::now();
        let mut target_bf16 = vec![half::bf16::ZERO; target * config.hidden_dim];
        let res = d_seq.copy_range_to_host(start, target_bf16.len(), &mut target_bf16, stream);
        drop(d_seq);
        if let Err(e) = res {
            return restore(runner, &mut lease, Err(e.into()));
        }
        runner.step_perf.readback_ms += t_readback.elapsed().as_secs_f64() * 1000.0;
        let target_bf16 = &target_bf16;
        if let Err(e) = runner.mark(crate::gpu::DiTStage::Transfers) {
            return restore_unit(runner, &mut lease, Err(e.into()));
        }

        let d_x = upload_raw_bf16(target_bf16, stream)?;
        let mut d_normed =
            kokorin_backend::GpuBuffer::<half::bf16>::alloc(target * config.hidden_dim)?;
        kokorin_backend::layernorm_bf16(
            &d_x,
            &mut d_normed,
            target,
            config.hidden_dim,
            DIT_EPS,
            stream,
        )?;
        let t_yield = Instant::now();
        let yielded = runner.scheduler.step_and_yield_hip(stream)?;
        runner.note_yield(t_yield.elapsed(), yielded);
        drop(d_x);

        let scale = final_scale_row(&self.weights.norm_out_linear, &temb_t, config.hidden_dim);
        let scale_bf16 = cast_slice_bf16(&scale);
        let mut scale2 = scale_bf16.clone();
        scale2.extend_from_slice(&scale_bf16);
        let d_scale2 = upload_raw_bf16(&scale2, stream)?;
        let mut d_scaled =
            kokorin_backend::GpuBuffer::<half::bf16>::alloc(target * config.hidden_dim)?;
        kokorin_backend::modulation_rows_bf16(
            &d_normed,
            &d_scale2,
            &mut d_scaled,
            target,
            config.hidden_dim,
            0,
            stream,
        )?;
        let t_yield = Instant::now();
        let yielded = runner.scheduler.step_and_yield_hip(stream)?;
        runner.note_yield(t_yield.elapsed(), yielded);
        drop(d_normed);
        drop(d_scale2);

        // proj_out: buffer alloc + banded GEMM submit (`proj` bucket).
        let t_proj = Instant::now();
        let mut d_out =
            kokorin_backend::GpuBuffer::<half::bf16>::alloc(target * config.out_channels)?;
        let res = runner.dispatch_banded_gemm(
            &d_scaled,
            &projections.d_proj_out,
            &mut d_out,
            target as u32,
            config.out_channels as u32,
            config.hidden_dim as u32,
        );
        // Blocking readback #2: the proj_out result D2H copy (`rb` bucket).
        let t_readback = Instant::now();
        runner.step_perf.proj_ms += t_readback.duration_since(t_proj).as_secs_f64() * 1000.0;
        let mut out_bf16 = vec![half::bf16::ZERO; target * config.out_channels];
        let copy_res = d_out.copy_to_host(&mut out_bf16);
        runner.step_perf.readback_ms += t_readback.elapsed().as_secs_f64() * 1000.0;
        let result: Result<Vec<f32>, DitError> = match res {
            Ok(()) => copy_res
                .map(|()| cast_slice_f32(&out_bf16))
                .map_err(|e| e.into()),
            Err(e) => Err(e.into()),
        };
        if let Err(e) = runner.mark(crate::gpu::DiTStage::Final) {
            return restore(runner, &mut lease, Err(e.into()));
        }
        runner.step_perf.final_stage_ms += t_final.elapsed().as_secs_f64() * 1000.0;
        runner.step_perf.done_at = Some(Instant::now());
        restore(runner, &mut lease, result)
    }

    /// Executes the forward pass on GPU using the model's internal runner.
    pub fn forward_gpu(
        &mut self,
        streamer: &BlockStreamer,
        cond: &DitConditioning<'_>,
        timestep: f32,
    ) -> Result<Vec<f32>, DitError> {
        self.forward_gpu_context(streamer, cond, timestep, false)
    }

    /// Executes the unconditional/negative forward pass on GPU using the model's uncond runner.
    pub fn forward_gpu_uncond(
        &mut self,
        streamer: &BlockStreamer,
        cond: &DitConditioning<'_>,
        timestep: f32,
    ) -> Result<Vec<f32>, DitError> {
        self.forward_gpu_context(streamer, cond, timestep, true)
    }

    /// Executes a GPU forward pass routing through either the primary runner or the uncond runner.
    pub fn forward_gpu_context(
        &mut self,
        streamer: &BlockStreamer,
        cond: &DitConditioning<'_>,
        timestep: f32,
        is_uncond: bool,
    ) -> Result<Vec<f32>, DitError> {
        let runner_slot = if is_uncond {
            &mut self.uncond_runner
        } else {
            &mut self.runner
        };
        let mut runner = runner_slot
            .take()
            .unwrap_or_else(|| crate::gpu::GpuDiTRunner::with_yield_every(None, self.yield_every));
        runner.set_yield_every(self.yield_every);
        runner.kv_cache_enabled = self.use_kv_cache;
        if !self.use_kv_cache {
            runner.kv_capture_fingerprint = 0;
        }
        // P3 shared-prefix design wiring. The pos forward runs first in every
        // denoise step, so:
        // - pos: drop the uncond runner's shared reference at the top — the
        //   pos capture needs unique ownership of its cache (`Arc::get_mut`),
        //   and the uncond runner re-acquires the clone on its own forward;
        // - uncond: acquire the shared reference from the pos runner's
        //   captured whole-prefix cache (read-only) and record the shared row
        //   count, so step 1 routes to the partial-prefill path. Inactive
        //   (shared_len 0, no reference) or when the pos cache is not captured
        //   for the current job (pos fell back to CPU) — the uncond runner
        //   then runs the independent full prefill.
        if is_uncond {
            if self.use_kv_cache {
                let pos_cache = self
                    .runner
                    .as_ref()
                    .filter(|r| r.kv_capture_fingerprint != 0)
                    .and_then(|r| r.scratch.as_ref())
                    .and_then(|s| s.kv_cache.as_ref())
                    .filter(|c| c.row_offset == 0);
                let shared_len = match pos_cache {
                    Some(_) => shared_prefix_rows(cond).unwrap_or(0),
                    None => 0,
                };
                if shared_len > 0 {
                    runner.kv_shared = pos_cache.map(std::sync::Arc::clone);
                    runner.shared_len = shared_len;
                } else {
                    runner.kv_shared = None;
                    runner.shared_len = 0;
                }
            }
        } else {
            if let Some(uncond) = &mut self.uncond_runner {
                uncond.kv_shared = None;
            }
            runner.shared_len = 0;
        }
        if runner.timing_enabled != self.stage_timing {
            runner.set_timing_enabled(self.stage_timing);
        }
        let res = self.forward_streaming_gpu(streamer, &mut runner, cond, timestep);
        if is_uncond {
            self.uncond_runner = Some(runner);
        } else {
            self.runner = Some(runner);
        }
        res
    }

    /// CPU core shared by `forward` and `forward_streaming`.
    fn forward_core(
        &self,
        cond: &DitConditioning<'_>,
        timestep: f32,
        streamer_opt: Option<&BlockStreamer>,
    ) -> Result<Vec<f32>, DitError> {
        let config = &self.config;
        config.effective_head_dim()?;
        let layout = JointLayout::build(cond, config.in_channels)?;

        // 1. Timestep rows [temb(t), temb(0)] → shared modulation params.
        let (temb_t, mod_params) = self.modulation_for(timestep);

        // 2. txt chain: zero-centered RMSNorm → in_layer → GELU(tanh) → out_layer.
        let txt_normed =
            rms_norm_zero_centered(cond.txt_embeddings, &self.weights.txt_norm, DIT_EPS);
        let txt_act = linear(
            &txt_normed,
            &self.weights.txt_in_in,
            config.context_dim,
            config.hidden_dim,
        );
        let txt_act: Vec<f32> = txt_act
            .iter()
            .map(|&v| crate::block::gelu_tanh(v))
            .collect();
        let txt_proj = linear(
            &txt_act,
            &self.weights.txt_in_out,
            config.hidden_dim,
            config.hidden_dim,
        );

        // 3. img_in projection.
        let img_proj = linear(
            cond.latents,
            &self.weights.img_in,
            config.in_channels,
            config.hidden_dim,
        );

        // 4. Joint assembly.
        let mut seq = assemble_joint(
            &txt_proj,
            &img_proj,
            cond,
            &layout,
            config.context_dim,
            config.hidden_dim,
        )?;

        // 5. RoPE tables for the joint sequence.
        let rope = build_rope_tables(
            cond.img_shapes,
            &layout.image_pad_mask,
            config.axes_dims,
            config.theta,
        )?;

        // 6. Transformer blocks.
        if let Some(streamer) = streamer_opt {
            let n_blocks = streamer.block_count().min(config.num_blocks);
            for i in 0..n_blocks {
                let mut block_tensors = streamer.load_block(i, config.head_dim)?;
                if let Some(lora) = &self.lora {
                    if let Some(block_lora) = lora.block(i) {
                        block_lora.merge_into_block(i, &mut block_tensors, config.hidden_dim)?;
                    }
                }
                check_block_shapes(&block_tensors, config)?;
                let block = DitBlock::new(&block_tensors, config.hidden_dim, config.num_heads)?;
                block.forward(&mut seq, &mod_params, &rope, &layout)?;
            }
        } else {
            if self.blocks.is_empty() {
                return Err(DitError::InvalidShape(
                    "model has no resident blocks (streaming constructor): use forward_streaming"
                        .to_string(),
                ));
            }
            for block_tensors in &self.blocks {
                let block = DitBlock::new(block_tensors, config.hidden_dim, config.num_heads)?;
                block.forward(&mut seq, &mod_params, &rope, &layout)?;
            }
        }

        // 7. Final AdaLN (target rows only) + proj_out.
        let target = layout.target_tokens;
        let start = (layout.seq_len - target) * config.hidden_dim;
        let target_slice = &seq[start..];
        let normed = layer_norm(target_slice, config.hidden_dim, DIT_EPS);
        let scale = final_scale_row(&self.weights.norm_out_linear, &temb_t, config.hidden_dim);
        let scaled: Vec<f32> = normed
            .iter()
            .enumerate()
            .map(|(i, &v)| v * (1.0f32 + scale[i % config.hidden_dim]))
            .collect();
        Ok(linear(
            &scaled,
            &self.weights.proj_out,
            config.hidden_dim,
            config.out_channels,
        ))
    }

    /// temb rows [temb(t), temb(0)] → shared modulation parameters, plus the
    /// sampled-timestep temb row (needed by the final AdaLN scale). The
    /// temb(0) row and its modulation row come from the model-level
    /// [`HeadConsts`](crate::modulation::HeadConsts) cache.
    fn modulation_for(&self, timestep: f32) -> (Vec<f32>, crate::modulation::ModulationParams) {
        let temb_t = self.timestep_row(timestep);
        let params = self.modulation_params(&temb_t);
        (temb_t, params)
    }

    /// One timestep-embedding row: temb =
    /// `linear_2(silu(linear_1(sinusoid(t * time_factor))))`. Kept separate
    /// from [`Self::modulation_for`] so the GPU step can time the temb rows
    /// and the shared modulation MLP as separate head sub-buckets.
    fn timestep_row(&self, timestep: f32) -> Vec<f32> {
        let config = &self.config;
        compute_timestep_embedding(
            timestep,
            &self.weights.time_linear_1,
            &self.weights.time_linear_2,
            config.hidden_dim,
            config.time_embed_dim,
            config.time_max_period,
            config.time_factor,
        )
    }

    /// Shared modulation parameters from the sampled-timestep temb row; the
    /// `t = 0` row comes from the model-level head-consts cache (job-
    /// invariant — see [`DitModel::head_consts`]).
    fn modulation_params(&self, temb_t: &[f32]) -> crate::modulation::ModulationParams {
        self.head_consts.modulation_params(
            temb_t,
            &self.weights.modulation,
            self.config.hidden_dim,
        )
    }
}

/// Final AdaLN scale row: `linear(silu(temb_t), norm_out.linear)`.
pub(crate) fn final_scale_row(
    norm_out_linear: &[f32],
    temb_t: &[f32],
    hidden_dim: usize,
) -> Vec<f32> {
    let silu_c: Vec<f32> = temb_t.iter().map(|&v| crate::modulation::silu(v)).collect();
    linear(&silu_c, norm_out_linear, hidden_dim, hidden_dim)
}

pub(crate) fn check_block_shapes(
    block: &crate::streaming::DitBlockTensors,
    config: &DitConfig,
) -> Result<(), DitError> {
    let hidden = config.hidden_dim;
    let expected = |name: &str, len: usize, want: usize| -> Result<(), DitError> {
        if len != want {
            return Err(DitError::InvalidShape(format!(
                "block {} {name} has {len} values, expected {want}",
                block.block_idx
            )));
        }
        Ok(())
    };
    expected("attn_q", block.attn_q.len(), hidden * hidden)?;
    expected("attn_k", block.attn_k.len(), hidden * hidden)?;
    expected("attn_v", block.attn_v.len(), hidden * hidden)?;
    expected("attn_out", block.attn_out.len(), hidden * hidden)?;
    expected("q_norm", block.q_norm.len(), config.head_dim)?;
    expected("k_norm", block.k_norm.len(), config.head_dim)?;
    let inter = block.mlp_gate.len();
    if inter == 0 || !inter.is_multiple_of(hidden) {
        return Err(DitError::InvalidShape(format!(
            "block {} mlp_gate length {inter} incompatible with hidden_dim {hidden}",
            block.block_idx
        )));
    }
    expected("mlp_proj", block.mlp_proj.len(), inter)?;
    expected("mlp_out", block.mlp_out.len(), hidden * (inter / hidden))?;
    Ok(())
}
