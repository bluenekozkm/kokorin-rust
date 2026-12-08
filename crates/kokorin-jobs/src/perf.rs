//! Shared `[Denoise][perf]` line formatting for both denoise routes.
//!
//! The per-step breakdown lives in kokorin-dit ([`StepPerf`], sync-free host
//! wall buckets); the job layer owns the wall anchors (`t_step`, `t_entry`,
//! the concat transit and the line emission instant). One implementation
//! serves the text-to-image route (`denoise.rs`) and the edit route
//! (`edit.rs`) — previously only the edit route printed the line.

use std::time::Instant;

use kokorin_dit::StepPerf;

use crate::events::{JobEvent, JobHooks};

/// Job-layer anchors for one step's perf line.
pub struct StepPerfCtx {
    /// 0-based step index.
    pub step_idx: usize,
    /// Total denoise steps.
    pub total_steps: usize,
    /// Wall-clock start of the step (latents concat included).
    pub t_step: Instant,
    /// Start of the entry transit (everything between concat and the top of
    /// `forward_streaming_gpu`).
    pub t_entry: Instant,
    /// Host wall of the latents concat transit (0 on routes without one).
    pub concat_ms: f64,
}

/// Emits the `[Denoise][perf]` line for one completed GPU step.
///
/// The wall is measured at the line emission so `tail` (last_step_perf + the
/// completed-log emit) is a named interval too, and wall − sum prints ≈ 0
/// every step — except CFG steps, where wall spans the uncond forward the
/// buckets exclude, so `unacc` absorbs it by design.
pub fn emit_step_perf(hooks: &JobHooks, p: &StepPerf, ctx: StepPerfCtx) {
    let StepPerfCtx {
        step_idx,
        total_steps,
        t_step,
        t_entry,
        concat_ms,
    } = ctx;
    let t_line = Instant::now();
    let wall_ms = t_line.saturating_duration_since(t_step).as_secs_f64() * 1000.0;
    let entry_ms = p
        .entry_from
        .map(|t| t.saturating_duration_since(t_entry).as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let tail_ms = p
        .done_at
        .map(|t| t_line.saturating_duration_since(t).as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    let pre_ms =
        p.head_ms + p.prelude_upload_ms + p.img_in_ms + p.assemble_ms + p.rope_ms + p.scratch_ms;
    let txt_step1 = if step_idx == 0 { p.txt_ms } else { 0.0 };
    let sum_ms =
        concat_ms + entry_ms + pre_ms + txt_step1 + p.blocks_ms + p.final_stage_ms + tail_ms;
    let unacc_ms = (wall_ms - sum_ms).max(0.0);
    let txt_tag = if step_idx == 0 {
        format!("(+txt{:.1})", p.txt_ms)
    } else {
        String::new()
    };
    let mut line = format!(
        "[Denoise][perf] step {}/{} wall={:.1}ms concat={:.1} entry={:.1} pre=head{{lay{:.1}+emb{:.1}+mod{:.1}+fp{:.1}+glue{:.1}}}+up{:.1}+imgin{:.1}+asm{:.1}+rope{:.1}+scr{:.1}{txt_tag} blocks={:.1}ms(n={})=attn{:.1}+mat{:.1}+gemm{:.1}+other{:.1} dq_mat={}x{:.0}MiB=dq{:.1}+tr{:.1} final={:.1}=proj{:.1}+rb{:.1} tail={:.1}ms sum={:.1} unacc={:.1} fallback=gemm_bands{}+flash{} yield=sync{:.1}+sleep{:.1}ms(k={})",
        step_idx + 1,
        total_steps,
        wall_ms,
        concat_ms,
        entry_ms,
        p.head_lay_ms,
        p.head_emb_ms,
        p.head_mod_ms,
        p.head_fp_ms,
        p.head_glue_ms,
        p.prelude_upload_ms,
        p.img_in_ms,
        p.assemble_ms,
        p.rope_ms,
        p.scratch_ms,
        p.blocks_ms,
        p.blocks,
        p.attn_ms,
        p.materialize_ms,
        p.gemm_ms,
        p.block_other_ms,
        p.dq_mat_calls,
        p.dq_mat_mib,
        p.dq_dequant_ms,
        p.dq_transpose_ms,
        p.final_stage_ms,
        p.proj_ms,
        p.readback_ms,
        tail_ms,
        sum_ms,
        unacc_ms,
        p.gemm_fallback_bands,
        p.flash_fallback_bands,
        p.yield_sync_ms,
        p.yield_sleep_ms,
        p.yields,
    );
    if step_idx == 0 {
        line.push_str(&format!(
            " lazy{{txt={:.1}ms scratch={:.1}ms}} profile={}",
            p.txt_ms,
            p.scratch_ms,
            env!("PROFILE"),
        ));
    }
    // Prefix KV-cache activity (runtime.use_kv_cache): the prefill step
    // captures the prefix rows, decode steps refill the staging heads. Host
    // wall of the copy submits only.
    if p.kv_copies > 0 {
        line.push_str(&format!(
            " kv={}copies{}={:.1}ms",
            if p.kv_decode_step {
                "decode "
            } else {
                "capture "
            },
            p.kv_copies,
            p.kv_ms
        ));
    }
    hooks.emit(JobEvent::Log(line));
}
