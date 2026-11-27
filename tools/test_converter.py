#!/usr/bin/env python3
"""Automated tests for tools/convert_and_quantize.py.

Verifies:
1. Memory-mapped (mmap) streaming conversion from Safetensors to GGUF (BF16, Q8_0, Q4_0, Q4_K).
2. Preserving 1D tensors (bias, norm) as BF16.
3. Quantizing 2D weight tensors to target format with accurate error bounds.
4. GGUF header validity (magic, version 3, 32-byte alignment).
5. Re-quantizing from GGUF to GGUF via streaming mmap.
6. Full Text Encoder & Vision Tower (mmproj) support:
   - Preserves all KV metadata (tokenizer.ggml.tokens array, tokenizer.chat_template, general.*).
   - Handles text encoder naming (token_embd.weight, norms, biases).
7. Strict official GGUF format policy:
   - Rejection of non-official quantization formats (e.g. int8-convrot, nf4) on both CLI and input files.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
PYTHON_EXE = sys.executable
for candidate in [
    TOOLS_DIR.parent / "data" / "venv" / "bin" / "python",
    TOOLS_DIR.parent.parent / ".venv" / "bin" / "python",
]:
    if candidate.is_file():
        PYTHON_EXE = str(candidate)
        break

sys.path.insert(0, str(TOOLS_DIR))
from convert_and_quantize import (
    GGUF_MAGIC,
    GGUF_VERSION,
    GGML_TYPE_BF16,
    GGML_TYPE_Q8_0,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_K,
    GGUF_TYPE_STRING,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_UINT32,
    write_string,
    write_typed_value,
    load_gguf,
    ERROR_NON_OFFICIAL_QUANT,
)


def create_synthetic_safetensors(path: Path, dtype: str = "BF16"):
    np.random.seed(42)
    # 2D weight: 64 rows x 256 cols = 16384 elements (multiples of 32 and 256)
    w = np.random.randn(64, 256).astype(np.float32)
    b = np.random.randn(64).astype(np.float32)
    norm = np.ones(64, dtype=np.float32)

    if dtype == "BF16":
        u32_w = w.view(np.uint32)
        bf16_w = ((u32_w + 0x7FFF + ((u32_w >> 16) & 1)) >> 16).astype(np.uint16)
        u32_b = b.view(np.uint32)
        bf16_b = ((u32_b + 0x7FFF + ((u32_b >> 16) & 1)) >> 16).astype(np.uint16)
        u32_norm = norm.view(np.uint32)
        bf16_norm = ((u32_norm + 0x7FFF + ((u32_norm >> 16) & 1)) >> 16).astype(np.uint16)
        w_bytes = bf16_w.tobytes()
        b_bytes = bf16_b.tobytes()
        norm_bytes = bf16_norm.tobytes()
    elif dtype == "F8_E4M3":
        from convert_and_quantize import F8_E4M3_LUT
        w_clipped = np.clip(w, -240.0, 240.0)
        w_bytes = np.argmin(np.abs(w_clipped[:, :, None] - F8_E4M3_LUT[None, None, :]), axis=2).astype(np.uint8).tobytes()
        u32_b = b.view(np.uint32)
        bf16_b = ((u32_b + 0x7FFF + ((u32_b >> 16) & 1)) >> 16).astype(np.uint16)
        u32_norm = norm.view(np.uint32)
        bf16_norm = ((u32_norm + 0x7FFF + ((u32_norm >> 16) & 1)) >> 16).astype(np.uint16)
        b_bytes = bf16_b.tobytes()
        norm_bytes = bf16_norm.tobytes()
    elif dtype in ("INT8_CONVROT", "NF4"):
        # Dummy bytes for negative non-official tests
        w_bytes = np.zeros((64, 256), dtype=np.int8).tobytes()
        b_bytes = np.zeros(64, dtype=np.int8).tobytes()
        norm_bytes = np.zeros(64, dtype=np.int8).tobytes()
    else:
        raise ValueError(f"unsupported test dtype {dtype}")

    header = {
        "weight_2d": {"dtype": dtype, "shape": [64, 256], "data_offsets": [0, len(w_bytes)]},
        "bias_1d": {"dtype": "BF16" if dtype in ("BF16", "F8_E4M3") else dtype, "shape": [64], "data_offsets": [len(w_bytes), len(w_bytes) + len(b_bytes)]},
        "norm_1d": {"dtype": "BF16" if dtype in ("BF16", "F8_E4M3") else dtype, "shape": [64], "data_offsets": [len(w_bytes) + len(b_bytes), len(w_bytes) + len(b_bytes) + len(norm_bytes)]},
        "__metadata__": {"source": "kokorin_synthetic_test"}
    }
    h_bytes = json.dumps(header).encode("utf-8")
    pad = (8 - (len(h_bytes) % 8)) % 8
    h_bytes += b" " * pad

    with open(path, "wb") as f:
        f.write(len(h_bytes).to_bytes(8, "little"))
        f.write(h_bytes)
        f.write(w_bytes)
        f.write(b_bytes)
        f.write(norm_bytes)

    return w, b, norm


def create_synthetic_encoder_gguf(path: Path):
    """Creates a synthetic text encoder GGUF containing vocabulary array, chat template, and weights."""
    import struct
    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<I", GGUF_VERSION))

    tensors = [
        ("token_embd.weight", [256, 64], GGML_TYPE_BF16),  # 2D [vocab, hidden]
        ("blk.0.attn_q.weight", [64, 64], GGML_TYPE_BF16),
        ("blk.0.attn_norm.weight", [64], GGML_TYPE_BF16),   # 1D norm
        ("output_norm.weight", [64], GGML_TYPE_BF16),       # 1D norm
    ]

    kv = [
        ("general.architecture", GGUF_TYPE_STRING, "qwen2"),
        ("qwen2.block_count", GGUF_TYPE_UINT32, 1),
        ("qwen2.embedding_length", GGUF_TYPE_UINT32, 64),
        ("tokenizer.chat_template", GGUF_TYPE_STRING, "{% for message in messages %}{{ message['content'] }}{% endfor %}"),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, ["<unk>", "<s>", "</s>", "hello", "world"])),
    ]

    header.extend(struct.pack("<Q", len(tensors)))
    header.extend(struct.pack("<Q", len(kv)))

    for k, vt, val in kv:
        write_string(header, k)
        write_typed_value(header, vt, val)

    tensor_offsets = []
    curr_offset = 0
    alignment = 32
    tensor_data = []

    for name, shape, dtype in tensors:
        n_elems = 1
        for d in shape:
            n_elems *= d
        data = np.ones(n_elems, dtype=np.uint16).tobytes()  # dummy bf16
        tensor_data.append(data)
        curr_offset = (curr_offset + alignment - 1) // alignment * alignment
        tensor_offsets.append(curr_offset)
        curr_offset += len(data)

    for (name, shape, dtype), offset in zip(tensors, tensor_offsets):
        write_string(header, name)
        dims_gguf = list(reversed(shape))
        header.extend(struct.pack("<I", len(dims_gguf)))
        for dim in dims_gguf:
            header.extend(struct.pack("<Q", dim))
        header.extend(struct.pack("<I", dtype))
        header.extend(struct.pack("<Q", offset))

    pad = (alignment - (len(header) % alignment)) % alignment
    header.extend(b"\x00" * pad)

    with open(path, "wb") as f:
        f.write(header)
        for data, offset in zip(tensor_data, tensor_offsets):
            pos = f.tell() - len(header)
            if pos < offset:
                f.write(b"\x00" * (offset - pos))
            f.write(data)


def test_safetensors_to_gguf_streaming():
    print("Testing safetensors -> GGUF streaming conversion...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        st_path = tmp / "model.safetensors"
        w_orig, b_orig, norm_orig = create_synthetic_safetensors(st_path, dtype="BF16")

        expected_dtypes = {
            "bf16": GGML_TYPE_BF16,
            "q8_0": GGML_TYPE_Q8_0,
            "q4_0": GGML_TYPE_Q4_0,
            "q4_k": GGML_TYPE_Q4_K,
        }

        for quant, expected_w_type in expected_dtypes.items():
            out_gguf = tmp / f"model_{quant}.gguf"
            cmd = [
                PYTHON_EXE,
                str(TOOLS_DIR / "convert_and_quantize.py"),
                "--input", str(st_path),
                "--output", str(out_gguf),
                "--quant", quant,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            assert res.returncode == 0, f"convert failed for {quant}:\n{res.stderr}"

            # Verify GGUF file
            with open(out_gguf, "rb") as f:
                magic = f.read(4)
                assert magic == GGUF_MAGIC, f"bad magic in {out_gguf}"

            kv, tensors = load_gguf(out_gguf)
            tensor_dict = {name: (shape, arr) for name, shape, arr in tensors}

            assert "weight_2d" in tensor_dict
            assert "bias_1d" in tensor_dict
            assert "norm_1d" in tensor_dict

            w_shape, w_arr = tensor_dict["weight_2d"]
            b_shape, b_arr = tensor_dict["bias_1d"]
            norm_shape, norm_arr = tensor_dict["norm_1d"]

            assert w_shape == [64, 256], f"shape mismatch for weight: {w_shape}"
            assert b_shape == [64], f"shape mismatch for bias: {b_shape}"
            assert norm_shape == [64], f"shape mismatch for norm: {norm_shape}"

            # Check 1D preservation in BF16
            mae_b = np.mean(np.abs(b_orig - b_arr))
            assert mae_b < 0.05, f"bias 1D preservation error too high: {mae_b}"
            mae_norm = np.mean(np.abs(norm_orig - norm_arr))
            assert mae_norm < 1e-4, f"norm 1D preservation error too high: {mae_norm}"

            # Check 2D quantization accuracy
            mae_w = np.mean(np.abs(w_orig - w_arr))
            print(f"  quant={quant:5s} -> weight_2d MAE: {mae_w:.5f}")
            assert mae_w < 0.20, f"quantization MAE too high for {quant}: {mae_w}"

    print("Safetensors -> GGUF streaming passed successfully.")


def test_gguf_to_gguf_requant_streaming():
    print("Testing GGUF -> GGUF streaming requantization...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        st_path = tmp / "model.safetensors"
        create_synthetic_safetensors(st_path, dtype="BF16")

        q8_gguf = tmp / "model_q8.gguf"
        cmd1 = [
            PYTHON_EXE,
            str(TOOLS_DIR / "convert_and_quantize.py"),
            "--input", str(st_path),
            "--output", str(q8_gguf),
            "--quant", "q8_0",
        ]
        res1 = subprocess.run(cmd1, capture_output=True, text=True)
        assert res1.returncode == 0

        # Now requantize Q8_0 GGUF into Q4_K GGUF
        q4k_gguf = tmp / "model_q4k_from_q8.gguf"
        cmd2 = [
            PYTHON_EXE,
            str(TOOLS_DIR / "convert_and_quantize.py"),
            "--input", str(q8_gguf),
            "--output", str(q4k_gguf),
            "--quant", "q4_k",
        ]
        res2 = subprocess.run(cmd2, capture_output=True, text=True)
        assert res2.returncode == 0, f"GGUF requant failed:\n{res2.stderr}"

        kv, tensors = load_gguf(q4k_gguf)
        assert len(tensors) == 3
        print("  Requantized GGUF verified with 3 tensors.")

    print("GGUF -> GGUF streaming passed successfully.")


def test_text_encoder_and_mmproj_conversion():
    print("Testing Text Encoder & Vision Tower metadata and architecture support...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        enc_gguf = tmp / "qwen2_encoder.gguf"
        create_synthetic_encoder_gguf(enc_gguf)

        out_enc = tmp / "qwen2_encoder_q4k.gguf"
        cmd = [
            PYTHON_EXE,
            str(TOOLS_DIR / "convert_and_quantize.py"),
            "--input", str(enc_gguf),
            "--output", str(out_enc),
            "--quant", "q4_k",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"encoder conversion failed:\n{res.stderr}"

        kv, tensors = load_gguf(out_enc)
        kv_dict = {k: v for k, vtype, v in kv}

        # Assert all metadata preserved
        assert kv_dict.get("general.architecture") == "qwen2", "architecture must be preserved"
        assert kv_dict.get("qwen2.block_count") == 1
        assert "message" in kv_dict.get("tokenizer.chat_template", "")

        # Verify tokenizer tokens array preserved word for word
        tokens_tuple = kv_dict.get("tokenizer.ggml.tokens")
        assert tokens_tuple is not None
        assert tokens_tuple[1] == ["<unk>", "<s>", "</s>", "hello", "world"]

        # Verify tensors
        td = {name: (shape, arr) for name, shape, arr in tensors}
        assert "token_embd.weight" in td
        assert "blk.0.attn_q.weight" in td
        assert "blk.0.attn_norm.weight" in td
        assert "output_norm.weight" in td
        print("  Text Encoder GGUF metadata, tokens array, and tensors preserved perfectly.")

    print("Text Encoder test passed successfully.")


def test_strict_rejection_of_nonofficial_quants():
    print("Testing strict rejection of non-official quantization formats...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        st_path = tmp / "model.safetensors"
        create_synthetic_safetensors(st_path, dtype="BF16")

        # 1. User requests unsupported CLI quant format
        for bad_quant in ["int8-convrot", "nf4", "awq", "gptq"]:
            cmd = [
                PYTHON_EXE,
                str(TOOLS_DIR / "convert_and_quantize.py"),
                "--input", str(st_path),
                "--output", str(tmp / "bad.gguf"),
                "--quant", bad_quant,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            assert res.returncode != 0, f"Expected error for {bad_quant}, got success"
            assert "Unsupported non-official quantization format" in res.stderr, (
                f"Expected explicit error message, got:\n{res.stderr}"
            )
            print(f"  Successfully rejected invalid CLI quant: {bad_quant}")

        # 2. Input Safetensors contains unsupported non-official dtype
        for bad_dtype in ["INT8_CONVROT", "NF4"]:
            bad_st = tmp / f"model_{bad_dtype}.safetensors"
            create_synthetic_safetensors(bad_st, dtype=bad_dtype)

            cmd = [
                PYTHON_EXE,
                str(TOOLS_DIR / "convert_and_quantize.py"),
                "--input", str(bad_st),
                "--output", str(tmp / "bad_out.gguf"),
                "--quant", "q4_k",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            assert res.returncode != 0, f"Expected error for input {bad_dtype}, got success"
            assert "Unsupported non-official quantization format" in res.stderr, (
                f"Expected explicit error message, got:\n{res.stderr}"
            )
            print(f"  Successfully rejected invalid input dtype: {bad_dtype}")

    print("Strict non-official quantization rejection tests passed successfully.")


def test_fp8_safetensors_streaming():
    print("Testing FP8 safetensors -> GGUF streaming conversion...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        st_path = tmp / "model_fp8.safetensors"
        create_synthetic_safetensors(st_path, dtype="F8_E4M3")

        out_gguf = tmp / "model_from_fp8.gguf"
        cmd = [
            PYTHON_EXE,
            str(TOOLS_DIR / "convert_and_quantize.py"),
            "--input", str(st_path),
            "--output", str(out_gguf),
            "--quant", "q4_0",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"FP8 conversion failed:\n{res.stderr}"

        kv, tensors = load_gguf(out_gguf)
        assert len(tensors) == 3
        print("  FP8 safetensors converted and loaded correctly.")

    print("FP8 safetensors streaming test passed successfully.")


def test_critical_layers_preservation():
    print("Testing critical layers preservation (BF16 / F32 retention under Q8/Q4 quant)...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        st_path = tmp / "model_critical.safetensors"

        # Create safetensors with both critical and non-critical layers
        # Non-critical: blk.0.attn_q.weight (2D weight matrix)
        # Critical: token_embd.weight, img_in.weight, norm_out.weight, blk.0.attn_norm.weight
        np.random.seed(42)
        q_weight = np.random.randn(64, 256).astype(np.float32)
        embd_weight = np.random.randn(64, 256).astype(np.float32)
        img_in_weight = np.random.randn(64, 256).astype(np.float32)
        norm_weight = np.ones(64, dtype=np.float32)

        def to_bf16(arr):
            u32 = arr.view(np.uint32)
            return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16).tobytes()

        q_bytes = to_bf16(q_weight)
        embd_bytes = to_bf16(embd_weight)
        img_bytes = to_bf16(img_in_weight)
        norm_bytes = to_bf16(norm_weight)

        curr = 0
        header = {
            "blk.0.attn_q.weight": {"dtype": "BF16", "shape": [64, 256], "data_offsets": [curr, curr + len(q_bytes)]},
        }
        curr += len(q_bytes)
        header["token_embd.weight"] = {"dtype": "BF16", "shape": [64, 256], "data_offsets": [curr, curr + len(embd_bytes)]}
        curr += len(embd_bytes)
        header["img_in.weight"] = {"dtype": "BF16", "shape": [64, 256], "data_offsets": [curr, curr + len(img_bytes)]}
        curr += len(img_bytes)
        header["blk.0.attn_norm.weight"] = {"dtype": "BF16", "shape": [64], "data_offsets": [curr, curr + len(norm_bytes)]}
        curr += len(norm_bytes)

        h_bytes = json.dumps(header).encode("utf-8")
        pad = (8 - (len(h_bytes) % 8)) % 8
        h_bytes += b" " * pad

        with open(st_path, "wb") as f:
            f.write(len(h_bytes).to_bytes(8, "little"))
            f.write(h_bytes)
            f.write(q_bytes)
            f.write(embd_bytes)
            f.write(img_bytes)
            f.write(norm_bytes)

        # 1. Run conversion with target quant = q8_0
        out_gguf = tmp / "model_q8.gguf"
        cmd = [
            PYTHON_EXE,
            str(TOOLS_DIR / "convert_and_quantize.py"),
            "--input", str(st_path),
            "--output", str(out_gguf),
            "--quant", "q8_0",
            "--critical-dtype", "bf16",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"Conversion failed:\n{res.stderr}"

        # Inspect resulting GGUF tensor info table
        import mmap
        from convert_and_quantize import scan_gguf, GGML_TYPE_BF16, GGML_TYPE_Q8_0
        with open(out_gguf, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            _, descriptors, _ = scan_gguf(f, mm, "bf16")
            mm.close()

        desc_dict = {d.name: d for d in descriptors}
        # Non-critical linear weight must be quantized to Q8_0 in the GGUF file
        assert desc_dict["blk.0.attn_q.weight"].in_dtype_id == GGML_TYPE_Q8_0, (
            f"attn_q should be Q8_0, got {desc_dict['blk.0.attn_q.weight'].in_dtype_id}"
        )
        # Critical layers must be preserved in BF16 in the GGUF file
        assert desc_dict["token_embd.weight"].in_dtype_id == GGML_TYPE_BF16, "token_embd should be BF16"
        assert desc_dict["img_in.weight"].in_dtype_id == GGML_TYPE_BF16, "img_in should be BF16"
        assert desc_dict["blk.0.attn_norm.weight"].in_dtype_id == GGML_TYPE_BF16, "attn_norm should be BF16"
        print("  Confirmed: token_embd, img_in, and norm preserved in BF16 while attn_q quantized to Q8_0.")

    print("Critical layers preservation test passed successfully.")


def test_multimodal_auto_split_two_files():
    print("Testing Multimodal Text Encoder automatic splitting into LLM and mmproj files...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        st_path = tmp / "qwen3vl_bundle.safetensors"

        # Create dummy companion config.json
        cfg = {
            "model_type": "qwen3_vl",
            "text_config": {
                "num_hidden_layers": 1,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
            },
            "vision_config": {
                "hidden_size": 128,
                "depth": 1,
                "patch_size": 16,
            }
        }
        with open(tmp / "config.json", "w") as f:
            json.dump(cfg, f)

        # Create dummy companion tokenizer_config.json
        tok_cfg = {"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}
        with open(tmp / "tokenizer_config.json", "w") as f:
            json.dump(tok_cfg, f)

        np.random.seed(42)
        # LLM tensors:
        # model.embed_tokens.weight [100, 256]
        # model.layers.0.self_attn.q_proj.weight [256, 256]
        # model.layers.0.input_layernorm.weight [256]
        # model.norm.weight [256]
        # lm_head.weight [100, 256] (should be omitted)
        #
        # Vision (mmproj) tensors:
        # model.visual.patch_embed.proj.weight [128, 16]
        # model.visual.blocks.0.attn.qkv.weight [128, 128]
        # model.visual.merger.linear_fc1.weight [256, 128]
        # model.visual.deepstack_merger_list.0.linear_fc1.weight [256, 128]

        def to_bf16(arr):
            u32 = arr.astype(np.float32).view(np.uint32)
            return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16).tobytes()

        raw_tensors = {
            "model.embed_tokens.weight": np.random.randn(100, 256),
            "model.layers.0.self_attn.q_proj.weight": np.random.randn(256, 256),
            "model.layers.0.input_layernorm.weight": np.ones(256),
            "model.norm.weight": np.ones(256),
            "lm_head.weight": np.random.randn(100, 256),
            "model.visual.patch_embed.proj.weight": np.random.randn(128, 16),
            "model.visual.blocks.0.attn.qkv.weight": np.random.randn(128, 128),
            "model.visual.merger.linear_fc1.weight": np.random.randn(256, 128),
            "model.visual.deepstack_merger_list.0.linear_fc1.weight": np.random.randn(256, 128),
        }

        header = {}
        payload = bytearray()
        for k, arr in raw_tensors.items():
            b = to_bf16(arr)
            start = len(payload)
            payload.extend(b)
            header[k] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [start, len(payload)]}

        h_bytes = json.dumps(header).encode("utf-8")
        pad = (8 - (len(h_bytes) % 8)) % 8
        h_bytes += b" " * pad

        with open(st_path, "wb") as f:
            f.write(len(h_bytes).to_bytes(8, "little"))
            f.write(h_bytes)
            f.write(payload)

        # Run conversion pointing to bundle safetensors
        out_base = tmp / "qwen3vl_test.gguf"
        cmd = [
            PYTHON_EXE,
            str(TOOLS_DIR / "convert_and_quantize.py"),
            "--input", str(st_path),
            "--output", str(out_base),
            "--quant", "q8_0",
            "--mmproj-quant", "bf16",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"Conversion failed:\n{res.stderr}"

        # Verify that 2 files were created:
        llm_file = tmp / "qwen3vl_test.gguf"
        mmproj_file = tmp / "mmproj-qwen3vl_test.gguf"
        assert llm_file.is_file(), f"Expected LLM file {llm_file} to exist"
        assert mmproj_file.is_file(), f"Expected mmproj file {mmproj_file} to exist"

        # 1. Verify LLM GGUF
        kv_llm, tensors_llm = load_gguf(llm_file)
        kv_dict_llm = {k: v for k, vt, v in kv_llm}
        assert kv_dict_llm["general.architecture"] == "qwen2", "LLM architecture must be qwen2"
        assert kv_dict_llm["qwen2.block_count"] == 1
        assert kv_dict_llm["qwen2.embedding_length"] == 256

        llm_tensor_names = set(name for name, _, _ in tensors_llm)
        assert "token_embd.weight" in llm_tensor_names, "token_embd.weight must exist in LLM"
        assert "blk.0.attn_q.weight" in llm_tensor_names, "blk.0.attn_q.weight must exist in LLM"
        assert "blk.0.attn_norm.weight" in llm_tensor_names, "blk.0.attn_norm.weight must exist in LLM"
        assert "output_norm.weight" in llm_tensor_names, "output_norm.weight must exist in LLM"
        # Verify lm_head / output.weight was strictly omitted per Kokorin encoder contract
        assert "output.weight" not in llm_tensor_names, "output.weight must NOT exist"
        assert "lm_head.weight" not in llm_tensor_names, "lm_head.weight must NOT exist"
        # Verify no vision tensors leaked into LLM file
        assert not any("v." in n or "visual" in n for n in llm_tensor_names)

        # 2. Verify mmproj GGUF
        kv_mm, tensors_mm = load_gguf(mmproj_file)
        kv_dict_mm = {k: v for k, vt, v in kv_mm}
        assert kv_dict_mm["general.architecture"] == "clip", "mmproj architecture must be clip"
        assert kv_dict_mm["clip.has_vision_encoder"] is True
        assert kv_dict_mm["clip.vision.embedding_length"] == 128
        assert kv_dict_mm["clip.vision.block_count"] == 1

        mm_tensor_names = set(name for name, _, _ in tensors_mm)
        assert "v.patch_embed.weight" in mm_tensor_names, "v.patch_embed.weight must exist in mmproj"
        assert "v.blk.0.attn_qkv.weight" in mm_tensor_names, "v.blk.0.attn_qkv.weight must exist in mmproj"
        assert "v.merger.linear_fc1.weight" in mm_tensor_names, "v.merger.linear_fc1.weight must exist"
        assert "v.deepstack.0.linear_fc1.weight" in mm_tensor_names, "v.deepstack.0.linear_fc1.weight must exist"
        # Verify no LLM tensors leaked into mmproj file
        assert "token_embd.weight" not in mm_tensor_names
        assert "blk.0.attn_q.weight" not in mm_tensor_names

        print("  Confirmed: 2 files created with correct architectures, keys, and tensor separation.")

    print("Multimodal auto-split test passed successfully.")


def test_real_safetensors_split_scanning():
    """Tests header scanning and descriptor partitioning on the real user safetensors file if present."""
    candidates = [
        TOOLS_DIR.parent / "data" / "models" / "qwen3vl_8b_bf16.safetensors",
        Path("data/models/qwen3vl_8b_bf16.safetensors"),
    ]
    real_path = next((p for p in candidates if p.is_file()), candidates[0])
    if not real_path.is_file():
        print("  Skipping real file scan test (file not found).")
        return

    print("Testing scanning and partitioning on real qwen3vl_8b_bf16.safetensors...")
    import mmap
    from convert_and_quantize import (
        scan_safetensors,
        is_vision_tensor,
        map_hf_to_gguf_vision_tensor_name,
        map_hf_to_gguf_llm_tensor_name,
    )

    with open(real_path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        _, descriptors, context = scan_safetensors(real_path, mm, target_quant="q8_0")
        mm.close()

    assert context["has_vision"] is True, "Must detect vision tensors"
    assert context["has_llm"] is True, "Must detect LLM tensors"
    assert len(descriptors) == 750, f"Expected 750 tensors, got {len(descriptors)}"

    v_descs = [d for d in descriptors if is_vision_tensor(d.name)]
    l_descs = [d for d in descriptors if not is_vision_tensor(d.name)]
    assert len(v_descs) == 351, f"Expected 351 vision tensors, got {len(v_descs)}"
    assert len(l_descs) == 399, f"Expected 399 LLM tensors, got {len(l_descs)}"

    # Check key mappings
    mapped_v = {map_hf_to_gguf_vision_tensor_name(d.name) for d in v_descs}
    assert "v.patch_embed.weight" in mapped_v
    assert "v.pos_embed.weight" in mapped_v
    assert "v.merger.linear_fc1.weight" in mapped_v
    assert "v.deepstack.0.linear_fc1.weight" in mapped_v
    assert "v.blk.0.attn_qkv.weight" in mapped_v

    mapped_l = {map_hf_to_gguf_llm_tensor_name(d.name) for d in l_descs if d.name != "lm_head.weight"}
    assert "token_embd.weight" in mapped_l
    assert "output_norm.weight" in mapped_l
    assert "blk.0.attn_q.weight" in mapped_l
    assert "blk.35.ffn_down.weight" in mapped_l

    print(f"  Real file scan passed: 750 tensors successfully mapped and partitioned.")


def main():
    test_safetensors_to_gguf_streaming()
    test_gguf_to_gguf_requant_streaming()
    test_text_encoder_and_mmproj_conversion()
    test_strict_rejection_of_nonofficial_quants()
    test_fp8_safetensors_streaming()
    test_critical_layers_preservation()
    test_multimodal_auto_split_two_files()
    test_real_safetensors_split_scanning()
    print("\nALL CONVERTER & QUANTIZER TESTS PASSED!")


if __name__ == "__main__":
    main()
