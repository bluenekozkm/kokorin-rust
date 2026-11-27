//! Tests for the weight-space LoRA bake ("merge-then-requant"): an adapter is
//! merged into the weights ONCE per attach — into resident CPU blocks at
//! `set_lora`, into resident GPU blocks in place (`bake_lora_into_gpu_blocks`,
//! hooked at `set_lora` for the attach-after-load order and at the
//! `load_blocks_gpu*` boundary for the load-after-attach production order) —
//! and every forward then consumes plain baked weights. There is no
//! per-generation adapter cache left to go stale: the double-attach error
//! keeps the in-place bake one-shot.

use std::io::Write;

use kokorin_dit::lora::{BlockLora, DitLoraModel, LoraLayer, LoraTarget};
use kokorin_dit::model::{DitConfig, DitModel};
use kokorin_dit::streaming::{BlockStreamer, DitBlockTensors};
use kokorin_dit::{apply_lora, linear, TIME_EMBED_DIM, TIME_FACTOR, TIME_MAX_PERIOD};
use kokorin_gguf::testutil::create_dummy_dit_gguf;
use kokorin_gguf::GgufFile;

#[cfg(feature = "gpu-tests")]
use kokorin_config::DitWeightResidency;
#[cfg(feature = "gpu-tests")]
use kokorin_dit::DitConditioning;
#[cfg(feature = "gpu-tests")]
use kokorin_gguf::testutil::create_dummy_dit_gguf_q8_blocks;

fn tiny_config() -> DitConfig {
    DitConfig {
        hidden_dim: 64,
        num_blocks: 2,
        num_heads: 2,
        head_dim: 32,
        in_channels: 64,
        out_channels: 64,
        context_dim: 64,
        axes_dims: [4, 14, 14],
        theta: 10000.0,
        time_embed_dim: TIME_EMBED_DIM,
        time_max_period: TIME_MAX_PERIOD,
        time_factor: TIME_FACTOR,
    }
}

fn bf16_fixture() -> tempfile::NamedTempFile {
    let mut tmp = tempfile::NamedTempFile::new().expect("tempfile");
    tmp.write_all(&create_dummy_dit_gguf(2, 64, 2, 128, 64))
        .expect("write dummy gguf");
    tmp
}

#[cfg(feature = "gpu-tests")]
fn q8_fixture() -> tempfile::NamedTempFile {
    let mut tmp = tempfile::NamedTempFile::new().expect("tempfile");
    tmp.write_all(&create_dummy_dit_gguf_q8_blocks(2, 64, 2, 128, 64))
        .expect("write dummy q8 gguf");
    tmp
}

/// In-memory adapter set: dense rank-4 pair on block 0 `attn.to_out.0`,
/// hidden 64 (the dummy-fixture geometry). AttnOut feeds the gated residual
/// directly, so its adapter measurably steers the tiny graph's output
/// (AttnQ's effect vanishes under the fixture's near-zero modulation gates);
/// measured on this fixture: alpha 8 vs 0.25 gives cosine 0.996 between the
/// two generations' CPU references.
///
/// With the 0.5-fill A/B, the per-element delta is exactly `alpha / rank`
/// (scale × Σ_r 0.25 = scale), so alpha 8 bakes a uniform +2.0 and alpha
/// 0.25 a uniform +0.0625 — both exact in f32/bf16 arithmetic.
fn synthetic_lora(alpha: f32) -> DitLoraModel {
    let rank = 4usize;
    let dim = 64usize;
    let a = vec![0.5f32; rank * dim];
    let b = vec![0.5f32; dim * rank];
    let layer = LoraLayer::new(a, b, dim, dim, rank, alpha).expect("layer");
    let mut lora = DitLoraModel::new(2);
    lora.blocks[0].add_target(LoraTarget::AttnOut, layer);
    lora
}

#[cfg(feature = "gpu-tests")]
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// VLM conditioning: 2 text slots + appended 2x2 target slot (tiny class).
/// The fixture data is leaked (a few KiB, process lifetime) to hand the
/// borrows `'static` without threading lifetimes through the call sites.
#[cfg(feature = "gpu-tests")]
fn conditioning() -> DitConditioning<'static> {
    let (hh, ww) = (2usize, 2usize);
    let vlm_len = 3usize;
    let txt = vec![0.2f32; vlm_len * 64];
    let mut mask = vec![false; vlm_len];
    mask.extend(std::iter::repeat_n(true, (hh * ww) / 4));
    let latents: Vec<f32> = (0..hh * ww * 64)
        .map(|i| ((i % 11) as f32 - 5.0f32) * 0.05)
        .collect();
    DitConditioning {
        txt_embeddings: Box::leak(txt.into_boxed_slice()),
        txt_attention_mask: None,
        image_pad_mask: Box::leak(mask.into_boxed_slice()),
        img_shapes: Box::leak(vec![(1usize, hh, ww)].into_boxed_slice()),
        latents: Box::leak(latents.into_boxed_slice()),
    }
}

/// CPU blocks resident at attach: the delta is merged into `attn_out` exactly
/// once (uniform +alpha/rank with this adapter's 0.5 fills), every other
/// target stays untouched, and a second attach fails loud without mutating
/// anything further — the guard that keeps the in-place GPU bake one-shot.
#[test]
fn cpu_set_lora_bakes_resident_blocks_exactly_once_and_double_attach_fails() {
    let fx = bf16_fixture();
    let file = GgufFile::open(fx.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("streamer");
    let mut model = DitModel::from_streamer(&streamer, tiny_config()).expect("model");

    let base = model.blocks[0].attn_out.clone();
    let base_q = model.blocks[0].attn_q.clone();
    model
        .set_lora(synthetic_lora(8.0))
        .expect("attach must bake the resident CPU blocks");
    let baked = model.blocks[0].attn_out.clone();
    for (i, &v) in baked.iter().enumerate() {
        assert_eq!(v, base[i] + 2.0, "element {i}: exactly one +2.0 delta");
    }
    assert_eq!(
        model.blocks[0].attn_q, base_q,
        "untargeted weights must stay untouched"
    );

    // Double attach fails loud; the baked weights are not touched again
    // (a second merge would add the delta a second time).
    let err = model
        .set_lora(synthetic_lora(4.0))
        .expect_err("double attach must fail loud");
    assert!(
        err.to_string().contains("already attached"),
        "unexpected error: {err}"
    );
    assert_eq!(model.blocks[0].attn_out, baked);
}

/// CPU parity of the bake semantics: merged weights through the plain linear
/// must reproduce base forward + activation-space `apply_lora` within
/// tolerance — the contract the GPU bake implements in weight space.
#[test]
fn cpu_merged_weights_match_activation_space_apply_lora() {
    let fx = bf16_fixture();
    let file = GgufFile::open(fx.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("streamer");

    let hidden = 64usize;
    let mut tensors = streamer.load_block(0, 32).expect("load block 0");
    let base = tensors.attn_q.clone();

    let rank = 2usize;
    let layer = LoraLayer::new(
        (0..rank * hidden)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
            .collect(),
        (0..hidden * rank)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.5)
            .collect(),
        hidden,
        hidden,
        rank,
        6.0,
    )
    .expect("layer");
    let mut block_lora = BlockLora::default();
    block_lora.add_target(LoraTarget::AttnQ, layer.clone());
    block_lora
        .merge_into_block(0, &mut tensors, hidden)
        .expect("merge must succeed");

    let m = 5usize;
    let x: Vec<f32> = (0..m * hidden)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.125)
        .collect();

    let y_merged = linear(&x, &tensors.attn_q, hidden, hidden);
    let mut y_dynamic = linear(&x, &base, hidden, hidden);
    apply_lora(&mut y_dynamic, &x, &layer);

    let max_err = y_merged
        .iter()
        .zip(&y_dynamic)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-4,
        "merged-weight forward must match base + apply_lora, max err {max_err}"
    );
}

/// One adapter layer per target of a synthetic block, 0.5-fill A/B, distinct
/// alpha per target: with rank 4 the baked delta is exactly `alpha / rank`
/// per element, so a uniform `+alpha/4` identifies WHICH target merged —
/// cross-target contamination cannot hide.
fn full_block_lora(hidden: usize, inter: usize, alphas: [f32; 7]) -> BlockLora {
    let rank = 4usize;
    let targets: [(LoraTarget, usize, usize); 7] = [
        (LoraTarget::AttnQ, hidden, hidden),
        (LoraTarget::AttnK, hidden, hidden),
        (LoraTarget::AttnV, hidden, hidden),
        (LoraTarget::AttnOut, hidden, hidden),
        (LoraTarget::MlpGate, hidden, inter),
        (LoraTarget::MlpProj, hidden, inter),
        (LoraTarget::MlpDown, inter, hidden),
    ];
    let mut block = BlockLora::default();
    for ((target, d_in, d_out), alpha) in targets.into_iter().zip(alphas) {
        let a = vec![0.5f32; rank * d_in];
        let b = vec![0.5f32; d_out * rank];
        block.add_target(
            target,
            LoraLayer::new(a, b, d_in, d_out, rank, alpha).expect("layer"),
        );
    }
    block
}

/// Synthetic block tensors at `intermediate ≠ hidden` (mlp-ratio 3, both
/// multiples of 32): attn weights `[hidden, hidden]`, gate/proj
/// `[inter, hidden]`, down `[hidden, inter]`, norms `[head_dim]` — the
/// separate per-target layout the GGUF keymap pins for real files.
fn synthetic_block(hidden: usize, inter: usize, head_dim: usize) -> DitBlockTensors {
    DitBlockTensors {
        block_idx: 0,
        attn_q: vec![0.125f32; hidden * hidden],
        attn_k: vec![0.25f32; hidden * hidden],
        attn_v: vec![0.375f32; hidden * hidden],
        attn_out: vec![0.5f32; hidden * hidden],
        q_norm: vec![1.0f32; head_dim],
        k_norm: vec![1.0f32; head_dim],
        mlp_gate: vec![0.625f32; inter * hidden],
        mlp_proj: vec![0.75f32; inter * hidden],
        mlp_out: vec![0.875f32; hidden * inter],
    }
}

/// Regression for the streamed LoRA load: the merge/upload path must merge
/// EVERY target with the dims its LAYOUT dictates when `intermediate ≠
/// hidden` — attn `[H, H]`, gate/proj `[inter, H]`, down `[H, inter]` — and
/// per-target deltas must land on exactly their own weight. The raw-tensor
/// merge the streamed path runs (`lora::merge_tensor_raw`, GPU-bound upload)
/// shares the per-target dim mapping with `merge_into_block` asserted here,
/// on CPU.
#[test]
fn cpu_streamed_merge_covers_all_targets_with_intermediate_dim() {
    let hidden = 64usize;
    let inter = 192usize; // mlp-ratio 3, ≠ hidden, multiple of 32
    let head_dim = 32usize;
    let mut tensors = synthetic_block(hidden, inter, head_dim);
    let base = tensors.clone();

    // alpha 4..28 step 4 → baked deltas +1.0 .. +7.0, one per target.
    let block_lora = full_block_lora(hidden, inter, [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0]);
    block_lora
        .merge_into_block(0, &mut tensors, hidden)
        .expect("every target must merge at inter ≠ hidden");

    let cases: [(&Vec<f32>, &Vec<f32>, f32, usize); 7] = [
        (&tensors.attn_q, &base.attn_q, 1.0, hidden * hidden),
        (&tensors.attn_k, &base.attn_k, 2.0, hidden * hidden),
        (&tensors.attn_v, &base.attn_v, 3.0, hidden * hidden),
        (&tensors.attn_out, &base.attn_out, 4.0, hidden * hidden),
        (&tensors.mlp_gate, &base.mlp_gate, 5.0, inter * hidden),
        (&tensors.mlp_proj, &base.mlp_proj, 6.0, inter * hidden),
        (&tensors.mlp_out, &base.mlp_out, 7.0, hidden * inter),
    ];
    for (name, (merged, base_t, delta, len)) in [
        "attn_q", "attn_k", "attn_v", "attn_out", "mlp_gate", "mlp_proj", "mlp_out",
    ]
    .into_iter()
    .zip(cases)
    {
        assert_eq!(merged.len(), len, "{name}: shape must be preserved");
        for (i, (m, b)) in merged.iter().zip(base_t.iter()).enumerate() {
            assert_eq!(*m, *b + delta, "{name}[{i}]: exactly one +{delta} delta");
        }
    }
    // Norms are not adapter targets and must stay untouched.
    assert_eq!(tensors.q_norm, base.q_norm);
    assert_eq!(tensors.k_norm, base.k_norm);

    // A gate adapter with attn-shaped dims (out 64 instead of inter 192)
    // fails loud naming the target and the layout's expected dims — a
    // mis-shaped adapter can never reach the upload silently.
    let mut wrong = synthetic_block(hidden, inter, head_dim);
    let wrong_base = wrong.mlp_gate.clone();
    let rank = 4usize;
    let mut mismatched = BlockLora::default();
    mismatched.add_target(
        LoraTarget::MlpGate,
        LoraLayer::new(
            vec![0.5f32; rank * hidden],
            vec![0.5f32; hidden * rank],
            hidden,
            hidden,
            rank,
            8.0,
        )
        .expect("layer"),
    );
    let err = mismatched
        .merge_into_block(0, &mut wrong, hidden)
        .expect_err("gate adapter with attn dims must fail loud");
    let msg = err.to_string();
    assert!(
        msg.contains("img_mlp.gate_layer") && msg.contains("out=192"),
        "error must name the target and the layout dims, got: {msg}"
    );
    assert_eq!(
        wrong.mlp_gate, wrong_base,
        "failed merge must leave the weight untouched"
    );
}

/// Regression for the Q8 bake's shape contract on real streamed loads: the
/// shared bake workspace is sized for the block's LARGEST weight
/// (`hidden × max(hidden, intermediate)`), so attn targets sit STRICTLY
/// below it whenever `intermediate ≠ hidden` — the merged matrix occupies
/// `lin[0..n]` and the readback must request exactly `n` elements. A
/// whole-workspace `copy_to_host` on an attn target fails the production
/// streamed load with `expected 4096×12288 elements, found 4096×4096`
/// (hidden 4096, intermediate 12288) on the first block's attn target.
#[test]
fn cpu_q8_bake_shape_contract_with_intermediate_dim() {
    use kokorin_dit::gpu::{bake_workspace_elems, q8_bake_target_shapes, BlockWeightKind};

    let hidden = 64usize;
    let inter = 192usize;
    let shapes = q8_bake_target_shapes(hidden, inter);
    let expected: [(BlockWeightKind, usize, usize); 7] = [
        (BlockWeightKind::AttnQ, hidden, hidden),
        (BlockWeightKind::AttnK, hidden, hidden),
        (BlockWeightKind::AttnV, hidden, hidden),
        (BlockWeightKind::AttnOut, hidden, hidden),
        (BlockWeightKind::MlpGate, hidden, inter),
        (BlockWeightKind::MlpProj, hidden, inter),
        (BlockWeightKind::MlpDown, inter, hidden),
    ];
    assert_eq!(shapes, expected, "target dims must follow the block layout");

    let workspace = bake_workspace_elems(hidden, inter);
    assert_eq!(workspace, hidden * inter, "inter dominates the workspace");
    for (_, d_in, d_out) in shapes {
        let n = d_in * d_out;
        assert!(
            n <= workspace,
            "[{d_out}, {d_in}] ({n}) must fit the shared workspace {workspace}"
        );
    }
    // The regression's precondition: attn weights strictly smaller than the
    // workspace, so a whole-workspace readback is never valid for them.
    assert!(
        hidden * hidden < workspace,
        "attn n must be strictly below the workspace for this regression to bite"
    );

    // Reference class: hidden 4096, intermediate 12288 —
    // exactly the sizes in the real streamed-load failure.
    assert_eq!(bake_workspace_elems(4096, 12288), 4096 * 12288);
    assert_eq!(
        bake_workspace_elems(4096, 12288),
        q8_bake_target_shapes(4096, 12288)[6].1 * q8_bake_target_shapes(4096, 12288)[6].2
    );

    // Square-MLP edge: the workspace collapses onto hidden² and every target
    // fits exactly.
    assert_eq!(bake_workspace_elems(64, 64), 64 * 64);
}

/// GPU, bf16 residency, attach-AFTER-load: `set_lora` bakes the resident
/// buffers in place (verified by reading `attn_out` back), and the GPU
/// forward over the baked weights matches the CPU reference.
#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires physical AMD GPU with ROCm / HIP runtime"]
fn gpu_bake_bf16_resident_blocks_in_place_and_forward_matches_reference() {
    use half::bf16;
    use kokorin_dit::GpuBlockWeights;

    let fx = bf16_fixture();
    let file = GgufFile::open(fx.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("streamer");
    let mut model = DitModel::from_streamer(&streamer, tiny_config()).expect("model");
    model
        .load_blocks_gpu(&streamer, DitWeightResidency::Bf16)
        .expect("load resident bf16 blocks");

    let GpuBlockWeights::Bf16(block) = &model.gpu_blocks[0] else {
        panic!("expected bf16-resident block");
    };
    let mut base_host = vec![bf16::ZERO; block.attn_out.len()];
    block
        .attn_out
        .copy_to_host(&mut base_host)
        .expect("read base weights");

    model
        .set_lora(synthetic_lora(8.0))
        .expect("attach must bake the resident GPU blocks");

    let GpuBlockWeights::Bf16(block) = &model.gpu_blocks[0] else {
        panic!("expected bf16-resident block");
    };
    let mut baked_host = vec![bf16::ZERO; block.attn_out.len()];
    block
        .attn_out
        .copy_to_host(&mut baked_host)
        .expect("read baked weights");
    let mut changed = false;
    for (i, v) in baked_host.iter().enumerate() {
        let expect = base_host[i].to_f32() + 2.0;
        assert!(
            (v.to_f32() - expect).abs() < 1e-2,
            "element {i}: baked {} vs base+2.0 {expect}",
            v.to_f32()
        );
        changed |= v.to_f32() != base_host[i].to_f32();
    }
    assert!(
        changed,
        "the bake must mutate the resident weights in place"
    );

    // The forwards — CPU (merged CPU blocks) and GPU (baked resident blocks) —
    // must agree: the hot loop consumes plain baked weights.
    let cond = conditioning();
    let reference = model.forward(&cond, 0.3).expect("cpu forward");
    let gpu = model
        .forward_gpu(&streamer, &cond, 0.3)
        .expect("gpu forward");
    let sim = cosine(&reference, &gpu);
    assert!(
        sim >= 0.999,
        "GPU output over baked weights must match the CPU reference, cos = {sim}"
    );
}

/// GPU, load-AFTER-attach (the production order: `set_lora` on a block-less
/// model, then the boundary load). The load hook must bake into the freshly
/// uploaded blocks — a skipped bake would leave the GPU forward unadapted.
#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires physical AMD GPU with ROCm / HIP runtime"]
fn gpu_load_after_attach_bakes_into_fresh_blocks() {
    let fx = bf16_fixture();
    let file = GgufFile::open(fx.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("streamer");

    // CPU reference with the adapter merged into resident CPU blocks.
    let mut ref_model = DitModel::from_streamer(&streamer, tiny_config()).expect("ref model");
    ref_model
        .set_lora(synthetic_lora(8.0))
        .expect("attach on ref model");
    let cond = conditioning();
    let reference = ref_model.forward(&cond, 0.3).expect("cpu forward");

    // Production order: attach on an empty (streaming) model, then load.
    let weights = streamer.load_weights().expect("load weights");
    let mut model = DitModel::from_weights(weights, Vec::new(), tiny_config()).expect("model");
    model
        .set_lora(synthetic_lora(8.0))
        .expect("attach before load");
    model
        .load_blocks_gpu(&streamer, DitWeightResidency::Bf16)
        .expect("boundary load bakes the fresh blocks");
    let gpu = model
        .forward_gpu(&streamer, &cond, 0.3)
        .expect("gpu forward");
    let sim = cosine(&reference, &gpu);
    assert!(
        sim >= 0.999,
        "load-after-attach must produce adapted weights, cos = {sim}"
    );

    // The two adapters genuinely differ, so an UNBAKED load would fail here.
    let mut weak_ref = DitModel::from_streamer(&streamer, tiny_config()).expect("weak ref");
    weak_ref
        .set_lora(synthetic_lora(0.25))
        .expect("attach weak adapter");
    let weak_reference = weak_ref.forward(&cond, 0.3).expect("cpu forward weak");
    let gap = cosine(&reference, &weak_reference);
    assert!(
        gap < 0.999,
        "the two adapter strengths must genuinely differ, cos = {gap}"
    );
}

/// GPU, Q8 residency: the bake dequants the raw superblocks, merges the
/// delta, and requantizes in place (f16 scale / ±127 codes — the GGUF
/// convention), so the per-step `dequant_q8_0` materialization reads merged
/// weights. The forward parity carries a wider margin for the delta's
/// requantization (half a quantization step per element).
#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires physical AMD GPU with ROCm / HIP runtime"]
fn gpu_bake_q8_resident_blocks_matches_reference_within_quantization() {
    use half::f16;
    use kokorin_dit::GpuBlockWeights;

    let fx = q8_fixture();
    let file = GgufFile::open(fx.path()).expect("open q8 GGUF");
    let streamer = BlockStreamer::new(&file).expect("streamer");

    // CPU reference over the same Q8 file (the CPU dequant is bit-exact to
    // the GPU dequant convention).
    let mut ref_model = DitModel::from_streamer(&streamer, tiny_config()).expect("ref model");
    ref_model
        .set_lora(synthetic_lora(8.0))
        .expect("attach on ref model");
    let cond = conditioning();
    let reference = ref_model.forward(&cond, 0.3).expect("cpu forward");

    let weights = streamer.load_weights().expect("load weights");
    let mut model = DitModel::from_weights(weights, Vec::new(), tiny_config()).expect("model");
    model
        .set_lora(synthetic_lora(8.0))
        .expect("attach before load");
    model
        .load_blocks_gpu(&streamer, DitWeightResidency::Q8)
        .expect("q8 boundary load bakes the fresh blocks");

    // Read the baked raw superblocks back and dequantize on host.
    let GpuBlockWeights::Q8(block) = &model.gpu_blocks[0] else {
        panic!("expected q8-resident block");
    };
    let elements = block.attn_out.elements();
    let mut packed = vec![0u8; block.attn_out.raw.len()];
    block
        .attn_out
        .raw
        .copy_to_host(&mut packed)
        .expect("read baked raw bytes");
    let dequant = |packed: &[u8]| -> Vec<f32> {
        let mut out = Vec::with_capacity(elements);
        for block_bytes in packed.as_chunks::<34>().0 {
            let d = f16::from_le_bytes([block_bytes[0], block_bytes[1]]).to_f32();
            for &code in &block_bytes[2..] {
                out.push(d * (code as i8 as f32));
            }
        }
        assert_eq!(out.len(), elements);
        out
    };
    let baked = dequant(&packed);
    let base = streamer.load_block(0, 32).expect("load block 0").attn_out;
    // Merged amax ≈ 2.05 → quantization step ≈ 2.05 / 127 ≈ 0.016; the f16
    // scale rounding adds a hair. Half a step + slack covers it.
    for (i, (&b, expect)) in baked.iter().zip(base.iter().map(|&v| v + 2.0)).enumerate() {
        assert!(
            (b - expect).abs() <= 0.05,
            "element {i}: requantized {} vs merged {expect}",
            b
        );
    }

    let gpu = model
        .forward_gpu(&streamer, &cond, 0.3)
        .expect("gpu forward");
    let sim = cosine(&reference, &gpu);
    assert!(
        sim >= 0.995,
        "q8-baked GPU output must match the CPU reference within requant \
         noise, cos = {sim}"
    );
}

/// GPU, one shared runner across two adapter generations: with the weights
/// baked per model there is no per-generation adapter cache left on the
/// runner, but the regression guard stays — each model's GPU forward must
/// match ITS OWN adapter's CPU reference, never the other generation's.
#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires physical AMD GPU with ROCm / HIP runtime"]
fn gpu_two_generations_on_one_runner_each_match_their_own_reference() {
    let fx = bf16_fixture();
    let file = GgufFile::open(fx.path()).expect("open GGUF");
    let streamer = BlockStreamer::new(&file).expect("streamer");
    let mut runner = kokorin_dit::GpuDiTRunner::new(None);

    // Generation A: alpha 8 (bakes +2.0).
    let mut model_a = DitModel::from_streamer(&streamer, tiny_config()).expect("model a");
    model_a
        .set_lora(synthetic_lora(8.0))
        .expect("attach generation a");
    let cond = conditioning();
    let ref_a = model_a.forward(&cond, 0.3).expect("cpu forward a");
    let gpu_a = model_a
        .forward_streaming_gpu(&streamer, &mut runner, &cond, 0.3)
        .expect("gpu forward a");
    let sim_a = cosine(&ref_a, &gpu_a);
    assert!(
        sim_a >= 0.999,
        "generation A: GPU output must match its CPU reference, cos = {sim_a}"
    );

    // Generation B on the SAME runner: alpha 0.25 (bakes +0.0625).
    let mut model_b = DitModel::from_streamer(&streamer, tiny_config()).expect("model b");
    model_b
        .set_lora(synthetic_lora(0.25))
        .expect("attach generation b");
    let ref_b = model_b.forward(&cond, 0.3).expect("cpu forward b");
    let gen_gap = cosine(&ref_a, &ref_b);
    assert!(
        gen_gap < 0.999,
        "the two generations must genuinely differ for this test to be \
         meaningful, cos = {gen_gap}"
    );
    let gpu_b = model_b
        .forward_streaming_gpu(&streamer, &mut runner, &cond, 0.3)
        .expect("gpu forward b");
    let sim_b = cosine(&ref_b, &gpu_b);
    assert!(
        sim_b >= 0.999,
        "generation B: GPU output must match ITS cpu reference (a stale \
         generation-A bake would fail here), cos = {sim_b}"
    );
}

/// The streamed-LoRA raw merge (`lora::merge_tensor_raw`) matches the CPU
/// tensor merge for every supported source dtype, and the
/// `StreamMergeCache` memoizes the built bytes per slot. Q8_0 round-trips
/// through the requant oracle within a quantization half-step; F32 is
/// bit-exact; BF16 is exact once the base is rounded to bf16 first.
#[test]
fn stream_merge_raw_matches_cpu_merge_and_memoizes() {
    use kokorin_backend::requant_q8_f32_cpu;
    use kokorin_dit::lora::{merge_tensor_raw, StreamMergeCache};
    use kokorin_gguf::{GgmlDType, GgufTensor, TensorInfo};
    use std::sync::Arc;

    let (in_f, out_f, rank) = (64usize, 8usize, 4usize);
    let alpha = 6.0f32;
    // Deterministic pseudo-random fills in [-1, 1).
    let w: Vec<f32> = (0..out_f * in_f)
        .map(|i| ((i * 37) % 23) as f32 / 11.5 - 1.0)
        .collect();
    let a: Vec<f32> = (0..rank * in_f)
        .map(|i| ((i * 13) % 9) as f32 / 4.5 - 1.0)
        .collect();
    let b: Vec<f32> = (0..out_f * rank)
        .map(|i| ((i * 7) % 11) as f32 / 5.5 - 1.0)
        .collect();
    let layer = LoraLayer::new(a.clone(), b.clone(), in_f, out_f, rank, alpha).expect("layer");
    let scale = layer.scale();
    let delta = |i: usize| -> f32 {
        let (row, col) = (i / in_f, i % in_f);
        let mut d = 0.0f32;
        for k in 0..rank {
            d += b[row * rank + k] * a[k * in_f + col];
        }
        scale * d
    };

    let tensor_info = |dtype: GgmlDType| -> TensorInfo {
        TensorInfo {
            name: "blk.0.attn_out.weight".to_string(),
            dims_gguf: vec![in_f as u64, out_f as u64],
            dtype,
            dtype_id: dtype.id(),
            offset: 0,
        }
    };

    // --- Q8_0: requant round-trip within a quantization half-step. ---------
    let raw_q8 = requant_q8_f32_cpu(&w, in_f);
    let info = tensor_info(GgmlDType::Q8_0);
    let tensor = GgufTensor {
        info: &info,
        data: &raw_q8,
    };
    let merged =
        merge_tensor_raw(&tensor, std::slice::from_ref(&layer), in_f, out_f).expect("q8 merge");
    assert_eq!(
        merged.len(),
        raw_q8.len(),
        "Q8_0 merge must keep the byte length"
    );
    for (blk, chunk) in merged.as_chunks::<34>().0.iter().enumerate() {
        // The stored base was itself requantized once, so the error budget is
        // one base round-trip (half step + f16 scale rounding) plus one merge
        // round-trip: |e| ≤ 0.56·(d_base + d_merged) each way.
        let d_base =
            half::f16::from_le_bytes(raw_q8[blk * 34..blk * 34 + 2].try_into().unwrap()).to_f32();
        let d = half::f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
        let tolerance = 0.56 * (d.abs() + d_base.abs()) + 1e-3;
        for (j, &code) in chunk[2..].iter().enumerate() {
            let i = blk * 32 + j;
            let got = d * (code as i8 as f32);
            let expect = w[i] + delta(i);
            assert!(
                (got - expect).abs() <= tolerance,
                "q8 element {i}: dequant(merged) {got} vs merged {expect} (tolerance {tolerance})"
            );
        }
    }

    // --- F32: bit-exact (same f32 accumulation order). ---------------------
    let raw_f32: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let info = tensor_info(GgmlDType::F32);
    let tensor = GgufTensor {
        info: &info,
        data: &raw_f32,
    };
    let merged =
        merge_tensor_raw(&tensor, std::slice::from_ref(&layer), in_f, out_f).expect("f32 merge");
    for (i, chunk) in merged.as_chunks::<4>().0.iter().enumerate() {
        let got = f32::from_le_bytes(*chunk);
        let expect = w[i] + delta(i);
        assert_eq!(
            got, expect,
            "f32 element {i} must be bit-exact against the f32 merge"
        );
    }

    // --- BF16: exact vs the bf16-rounded base plus a single rounding. ------
    let base_bf16: Vec<half::bf16> = w.iter().map(|&v| half::bf16::from_f32(v)).collect();
    let raw_bf16: Vec<u8> = base_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let info = tensor_info(GgmlDType::BF16);
    let tensor = GgufTensor {
        info: &info,
        data: &raw_bf16,
    };
    let merged =
        merge_tensor_raw(&tensor, std::slice::from_ref(&layer), in_f, out_f).expect("bf16 merge");
    for (i, chunk) in merged.as_chunks::<2>().0.iter().enumerate() {
        // The merge dequants the stored bf16 base, adds the f32 delta and
        // rounds the SUM to bf16 once — reproduce exactly that.
        let expect = half::bf16::from_f32(base_bf16[i].to_f32() + delta(i)).to_f32();
        let got = half::bf16::from_bits(u16::from_le_bytes(*chunk)).to_f32();
        assert_eq!(got, expect, "bf16 element {i}");
    }

    // --- Dimension mismatch fails loud. ------------------------------------
    let info = tensor_info(GgmlDType::Q8_0);
    let tensor = GgufTensor {
        info: &info,
        data: &raw_q8,
    };
    assert!(
        merge_tensor_raw(&tensor, std::slice::from_ref(&layer), in_f + 32, out_f).is_err(),
        "element-count mismatch must fail loud"
    );
    let wrong_layer = LoraLayer::new(
        vec![0.5; rank * (in_f + 32)],
        b.clone(),
        in_f + 32,
        out_f,
        rank,
        alpha,
    )
    .expect("layer");
    assert!(
        merge_tensor_raw(&tensor, &[wrong_layer], in_f, out_f).is_err(),
        "layer dimension mismatch must fail loud"
    );

    // --- The cache memoizes: two reads return the identical buffer. --------
    let cache = StreamMergeCache::new(1);
    let first = cache
        .merged_tensor(0, 3, &tensor, std::slice::from_ref(&layer), in_f, out_f)
        .expect("cache build");
    let second = cache
        .merged_tensor(0, 3, &tensor, std::slice::from_ref(&layer), in_f, out_f)
        .expect("cache read");
    assert!(
        Arc::ptr_eq(&first, &second),
        "the cache must memoize the merged bytes per slot"
    );
    // An unsized cache fails loud instead of silently skipping the merge.
    assert!(StreamMergeCache::empty().is_empty());
    assert!(
        cache
            .merged_tensor(5, 3, &tensor, &[layer], in_f, out_f)
            .is_err(),
        "out-of-range block must fail loud"
    );
}
