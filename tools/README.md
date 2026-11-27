# tools/ — offline, user-run scripts

These scripts are never part of `cargo build`/`cargo test`. The user runs
them manually against real weight files, which are local-only under the
Qwen Research License.

## `dit_golden_export.py`

Exports DiT parity goldens from the diffusers oracle
(`transformer_qwenimage21.py`).

```bash
# tiny golden — deterministic dummy weights mirroring kokorin_gguf::testutil
python3 tools/dit_golden_export.py
# -> fixtures/golden/dit_tiny.json (gitignored)

cargo test -p kokorin-dit --test dit_tests -- --ignored test_golden_step1_latent

# real step-1 golden — one oracle forward from the released GGUF. The local
# checkpoint has no transformer weights (config.json only), so the diffusers
# module is built from config and filled from the GGUF; text conditioning is
# taken from data/embed_cache.bin. Default depth is 4 blocks (Rust CPU reference
# keeps each fp32 block in RAM); pass --num-blocks 32 on a large machine.
python3 tools/dit_golden_export.py \
    --checkpoint data/qwen-image-2.1 \
    --dit-gguf data/models/qwen-image-2.1-UC-BF16.gguf
# -> fixtures/golden/dit_real_step1.json (gitignored)

cargo test -p kokorin-dit --test dit_tests -- --ignored test_golden_real_step1_latent
```

## `export_gguf_manifest.py`

Exports a JSON manifest (names, shapes, dtypes, sha256 of raw bytes and
of dequantized f32) for one GGUF file, used by the opt-in parity test
`kokorin-gguf/tests/parity.rs`. Depends on numpy only — its dequant is an
independent implementation of the pinned f32 semantics.

```bash
python3 tools/export_gguf_manifest.py /abs/model.gguf
# -> fixtures/golden/<name>.manifest.json (gitignored)

cargo test -p kokorin-gguf --test parity -- --ignored \
    KOKORIN_GGUF_FILE=/abs/model.gguf \
    KOKORIN_GGUF_MANIFEST=/abs/kokorin/fixtures/golden/<name>.manifest.json
```

## `convert_and_quantize.py`

Standalone offline converter and quantizer for Safetensors (BF16, FP8 E4M3/E5M2,
FP16, FP32) and GGUF files. Features:
- **Memory-Mapped (mmap) Streaming:** Streams tensor by tensor without loading whole
  payloads into RAM. Working memory is strictly bounded by 1 tensor.
- **Critical Layers Retention:** Critical layers (`token_embd.weight`, `img_in.weight`,
  `txt_in.weight`, `time_in.weight`, `proj_out.weight`, `norm_out.weight`, `patch_embed`,
  `pos_embed`, `merger`, `deepstack`, all norms, all biases, modulation) are preserved in
  `BF16` (or `F32`), never forced into lossy Q8/Q4 quantization.
- **Text Encoder 2-File Split Convention:** Automatically detects multimodal text encoders
  (e.g. Qwen3-VL safetensors) and splits into 2 files:
  - Main LLM file (`<model>.gguf`, architecture `qwen2`, `blk.*`, `token_embd.weight`, `output_norm.weight`).
  - Multimodal Projector (`mmproj-<model>.gguf`, architecture `clip`, `v.*` keys, `patch_embed`, `merger`, `deepstack`).
  - Safely omits `lm_head.weight` for the text encoder (satisfying Kokorin contract and saving ~1.2 GB RAM).
  - Automatically loads tokenizer vocabulary and chat template from companion processor files.
- **Strict Official GGUF Formats:** Quantizes transformer weight matrices to official GGUF/GGML types
  (`bf16`, `f16`, `f32`, `q8_0`, `q4_0`, `q4_k`, `q6_k`) with 32-byte alignment. Non-official
  formats are strictly rejected.

```bash
# DiT model conversion:
python3 tools/convert_and_quantize.py \
    --input /path/to/dit.safetensors \
    --output /path/to/dit_q4_k.gguf \
    --quant q4_k

# Multimodal Text Encoder conversion (auto-splits into LLM and mmproj files):
python3 tools/convert_and_quantize.py \
    --input data/models/qwen3vl_8b_bf16.safetensors \
    --output /path/to/qwen3vl_8b_q8.gguf \
    --quant q8_0 \
    --critical-dtype bf16
```

## `convert_qwen3vl_to_fp8.py`

Streaming conversion of Qwen3-VL-8B text-encoder weights to FP8
(float8_e4m3fn) with a per-tensor fp32 scale; peak RAM stays bounded by one
tensor. Both paths are required CLI arguments.

```bash
python3 tools/convert_qwen3vl_to_fp8.py \
    --src /path/to/qwen3vl_8b_bf16.safetensors \
    --dst /path/to/qwen3vl_8b_fp8.safetensors
```

## GEMM / attention ceiling probes

Offline C++ tools built with `hipcc` by hand; they provide the measured
baselines for the GEMM and attention kernels and are **not** wired into
cargo. Each one launches only band-sized work (M = 127) or a bounded sweep,
never a full-frame monolith. Shared helpers live in `probe_common.h`.

| Tool | Question it answers | Build |
| --- | --- | --- |
| `hipblaslt_probe.cpp` | hipBLASLt bf16 ceiling at the banded shapes + a markdown table of throughputs | `tools/hipblaslt_probe.sh` |
| `hipblaslt_repro.cpp` | minimal hipBLASLt call with a flushed status line per API step, so a fault is pinned to the exact call | `hipcc -O3 --offload-arch=gfx1201 -o /tmp/hipblaslt_repro tools/hipblaslt_repro.cpp -lhipblaslt -lamdhip64` |
| `rocblas_probe.cpp` | what the *fallback* Tensile bf16 kernels ship for gfx1201 | `hipcc -O3 --offload-arch=gfx1201 -o /tmp/rocblas_probe tools/rocblas_probe.cpp -lrocblas -lamdhip64` |
| `gemm_probe.cpp` | SIMT GEMM variants: 128×128 8×8, 128×64 8×4, `v_dot2_f32_bf16`, split-K — with a CPU cosine check and a per-step projection | `hipcc -O3 --offload-arch=gfx1201 -o /tmp/gemm_probe tools/gemm_probe.cpp` |
| `attn_mat_probe.cpp` | materialised attention: strided-batched QK/PV through hipBLASLt (K direct vs pre-transposed Kᵀ), the in-place band softmax kernel and the Kᵀ transpose kernel, parity vs a CPU block-causal oracle plus production timing | `hipcc -O3 --offload-arch=gfx1201 -o /tmp/attn_mat_probe tools/attn_mat_probe.cpp -lhipblaslt -lamdhip64` |

```bash
# hipBLASLt ceiling (gated on free VRAM, writes outputs/hipblaslt/<ts>/probe.md)
tools/hipblaslt_probe.sh
# SIMT variants + per-step projection table
hipcc -O3 --offload-arch=gfx1201 -o /tmp/gemm_probe tools/gemm_probe.cpp && /tmp/gemm_probe
```

## `gpu_bench.sh`

Bash, user-run: automated bounded GPU bench session. Gates on ≥6 GiB free VRAM
(with holder listing), runs the CPU gates, the release-profile GPU microbenches
(`perf_microbench.rs`, `host_step_bench.rs`), one `KOKORIN_TIMING=1` denoise
probe at the reference class with a background sampler for `rocm-smi` VRAM/use
and amdgpu per-fd `fdinfo` (`vram_mem`/`gtt_mem`), then the serial CLI runner
tests. All GPU work goes through the runtime's guarded band paths; the script
launches no kernels of its own.

```bash
tools/gpu_bench.sh                        # 832x1216, 8 steps, seed 42
H=512 W=1024 STEPS=8 tools/gpu_bench.sh   # override geometry
PROMPT="..." SEED=7 tools/gpu_bench.sh
# artifacts: outputs/bench/<timestamp>/{microbench.log,probe.log,fdinfo.log,...}
```
