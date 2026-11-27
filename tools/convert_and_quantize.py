#!/usr/bin/env python3
"""Standalone Model Converter & Quantizer Tool for kokorin.

Converts model weights from Safetensors (BF16, FP8 E4M3/E5M2, FP16, FP32) or GGUF
into standard GGUF v3 format with 32-byte alignment.

Key Features:
1. Memory-Mapped (mmap) & Streaming Tensor-by-Tensor Processing:
   - Uses `mmap.mmap` to map the input file (Safetensors or GGUF).
   - Scans tensor infos (names, shapes, dtypes, offsets) without loading tensor payloads.
   - Precomputes output tensor geometries, dtypes, and 32-byte aligned data offsets.
   - Writes the GGUF v3 header and tensor info table to the output file.
   - Streams tensor by tensor: slices raw bytes from mmap, dequantizes single tensor
     to float32, quantizes to target format, writes with 32-byte alignment padding,
     and immediately frees memory. Peak RAM is strictly bounded by 1 tensor.
2. Critical Layers Preservation:
   - Critical layers (embeddings, pos embeds, patch embeds, input/output projections,
     all norms, all biases, modulation, adapters) are kept at BF16 or F32.
   - Non-critical transformer projection weights (attn_q, attn_k, attn_v, attn_out,
     ffn_gate, ffn_up, ffn_down) are quantized to target quant (e.g. Q8_0, Q4_K).
3. Automatic Text Encoder & mmproj Separation:
   - When converting a text encoder or multimodal bundle (e.g. Qwen3-VL safetensors),
     automatically deduces and separates vision tower/projector tensors from LLM/text tensors.
   - Always produces 2 files:
       * Main LLM file (architecture: qwen2, blk.*, token_embd.weight, output_norm.weight).
       * Multimodal projector file (architecture: clip, v.* keys, patch_embed, merger, deepstack).
   - Safely omits lm_head.weight for the text encoder (satisfying Kokorin's contract and saving memory).
   - Automatically discovers companion config and tokenizer metadata from processor directories.
4. Strict Official GGUF Format Policy:
   - Only official GGUF/GGML formats (bf16, f16, f32, q8_0, q4_0, q4_k, q6_k).
   - Fails loud with explicit error if unsupported/non-official quantization is encountered.

Usage:
    # Single model (e.g. DiT):
    python3 tools/convert_and_quantize.py \
        --input /path/to/dit.safetensors \
        --output /path/to/dit_q4_k.gguf \
        --quant q4_k

    # Multimodal Text Encoder (auto-splits into LLM and mmproj files):
    python3 tools/convert_and_quantize.py \
        --input data/models/qwen3vl_8b_bf16.safetensors \
        --output /path/to/qwen3vl_8b_q8.gguf \
        --quant q8_0
"""

import argparse
import io
import json
import mmap
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF dtype IDs (matching GGML / llama.cpp official specifications)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30

DTYPE_ID_TO_NAME = {
    GGML_TYPE_F32: "f32",
    GGML_TYPE_F16: "f16",
    GGML_TYPE_Q4_0: "q4_0",
    GGML_TYPE_Q4_1: "q4_1",
    GGML_TYPE_Q5_0: "q5_0",
    GGML_TYPE_Q5_1: "q5_1",
    GGML_TYPE_Q8_0: "q8_0",
    GGML_TYPE_Q2_K: "q2_k",
    GGML_TYPE_Q3_K: "q3_k",
    GGML_TYPE_Q4_K: "q4_k",
    GGML_TYPE_Q5_K: "q5_k",
    GGML_TYPE_Q6_K: "q6_k",
    GGML_TYPE_BF16: "bf16",
}

NAME_TO_DTYPE_ID = {v: k for k, v in DTYPE_ID_TO_NAME.items()}

# Metadata value type IDs
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

OFFICIAL_QUANT_FORMATS = {"bf16", "f16", "f32", "q8_0", "q4_0", "q4_k", "q6_k"}
OFFICIAL_SAFETENSORS_DTYPES = {"BF16", "F16", "FLOAT16", "F32", "FLOAT32", "F8_E4M3", "F8_E5M2"}
ERROR_NON_OFFICIAL_QUANT = (
    "Unsupported non-official quantization format: kokorin only supports official GGUF/GGML quantizations."
)


def build_f8_e4m3_lut() -> np.ndarray:
    """Build lookup table converting uint8 byte values of Float8_e4m3fn to float32."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = (b >> 7) & 1
        e = (b >> 3) & 0xF
        m = b & 7
        sign = -1.0 if s else 1.0
        if e == 0:
            val = sign * (2.0 ** -6) * (m / 8.0)
        elif e == 15 and m == 7:
            val = float("nan")
        else:
            val = sign * (2.0 ** (e - 7)) * (1.0 + m / 8.0)
        lut[b] = val
    return lut


def build_f8_e5m2_lut() -> np.ndarray:
    """Build lookup table converting uint8 byte values of Float8_e5m2 to float32."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = (b >> 7) & 1
        e = (b >> 2) & 0x1F
        m = b & 3
        sign = -1.0 if s else 1.0
        if e == 0:
            val = sign * (2.0 ** -14) * (m / 4.0)
        elif e == 31:
            val = float("nan") if m != 0 else (sign * float("inf"))
        else:
            val = sign * (2.0 ** (e - 15)) * (1.0 + m / 4.0)
        lut[b] = val
    return lut


F8_E4M3_LUT = build_f8_e4m3_lut()
F8_E5M2_LUT = build_f8_e5m2_lut()


def read_string(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    raw = f.read(n)
    if len(raw) != n:
        raise ValueError("truncated string in GGUF header")
    return raw.decode("utf-8")


def write_string(out: bytearray, s: str):
    raw = s.encode("utf-8")
    out.extend(struct.pack("<Q", len(raw)))
    out.extend(raw)


def read_typed_value(f, vtype: int) -> Any:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack("<B", f.read(1))[0]
    if vtype == GGUF_TYPE_INT8:
        return struct.unpack("<b", f.read(1))[0]
    if vtype == GGUF_TYPE_UINT16:
        return struct.unpack("<H", f.read(2))[0]
    if vtype == GGUF_TYPE_INT16:
        return struct.unpack("<h", f.read(2))[0]
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == GGUF_TYPE_BOOL:
        return struct.unpack("<B", f.read(1))[0] != 0
    if vtype == GGUF_TYPE_STRING:
        return read_string(f)
    if vtype == GGUF_TYPE_ARRAY:
        (etype,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        return (etype, [read_typed_value(f, etype) for _ in range(count)])
    if vtype == GGUF_TYPE_UINT64:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"unsupported GGUF value type {vtype}")


def write_typed_value(out: bytearray, vtype: int, val: Any):
    out.extend(struct.pack("<I", vtype))
    _write_raw_value(out, vtype, val)


def _write_raw_value(out: bytearray, vtype: int, val: Any):
    if vtype == GGUF_TYPE_UINT8:
        out.extend(struct.pack("<B", int(val)))
    elif vtype == GGUF_TYPE_INT8:
        out.extend(struct.pack("<b", int(val)))
    elif vtype == GGUF_TYPE_UINT16:
        out.extend(struct.pack("<H", int(val)))
    elif vtype == GGUF_TYPE_INT16:
        out.extend(struct.pack("<h", int(val)))
    elif vtype == GGUF_TYPE_UINT32:
        out.extend(struct.pack("<I", int(val)))
    elif vtype == GGUF_TYPE_INT32:
        out.extend(struct.pack("<i", int(val)))
    elif vtype == GGUF_TYPE_FLOAT32:
        out.extend(struct.pack("<f", float(val)))
    elif vtype == GGUF_TYPE_BOOL:
        out.extend(struct.pack("<B", 1 if val else 0))
    elif vtype == GGUF_TYPE_STRING:
        write_string(out, str(val))
    elif vtype == GGUF_TYPE_ARRAY:
        etype, arr = val
        out.extend(struct.pack("<I", etype))
        out.extend(struct.pack("<Q", len(arr)))
        for item in arr:
            _write_raw_value(out, etype, item)
    elif vtype == GGUF_TYPE_UINT64:
        out.extend(struct.pack("<Q", int(val)))
    elif vtype == GGUF_TYPE_INT64:
        out.extend(struct.pack("<q", int(val)))
    elif vtype == GGUF_TYPE_FLOAT64:
        out.extend(struct.pack("<d", float(val)))
    else:
        raise ValueError(f"unsupported GGUF value type {vtype}")


# Dequantization routines (returning float32 arrays)
def dequant_f32(raw: bytes, n_elements: int) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f4").astype(np.float32)


def dequant_f16(raw: bytes, n_elements: int) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f2").astype(np.float32)


def dequant_bf16(raw: bytes, n_elements: int) -> np.ndarray:
    bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return bits.view(np.float32)


def dequant_q8_0(raw: bytes, n_elements: int) -> np.ndarray:
    n_blocks = n_elements // 32
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    d = blocks[:, 0:2].copy().view(dtype="<f2").reshape(-1).astype(np.float32)
    qs = blocks[:, 2:34].view(dtype=np.int8)
    return (qs.astype(np.float32) * d[:, None]).reshape(-1)


def dequant_q4_0(raw: bytes, n_elements: int) -> np.ndarray:
    n_blocks = n_elements // 32
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 18)
    d = blocks[:, 0:2].copy().view(dtype="<f2").reshape(-1).astype(np.float32)
    qs = blocks[:, 2:18]
    v0 = (qs & 0x0F).astype(np.int8) - 8
    v1 = ((qs >> 4) & 0x0F).astype(np.int8) - 8
    unpacked = np.concatenate([v0, v1], axis=1)
    return (unpacked.astype(np.float32) * d[:, None]).reshape(-1)


def dequant_q4_k(raw: bytes, n_elements: int) -> np.ndarray:
    n_blocks = n_elements // 256
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 144)
    d = blocks[:, 0:2].copy().view(dtype="<f2").reshape(-1).astype(np.float32)
    dmin = blocks[:, 2:4].copy().view(dtype="<f2").reshape(-1).astype(np.float32)
    scales_raw = blocks[:, 4:16]
    qs = blocks[:, 16:144]

    sc = np.empty((n_blocks, 8), dtype=np.uint8)
    sc[:, 0:4] = scales_raw[:, 0:4] & 0x3F
    sc[:, 4:8] = (scales_raw[:, 8:12] & 0x0F) | ((scales_raw[:, 0:4] >> 6) << 4)

    mn = np.empty((n_blocks, 8), dtype=np.uint8)
    mn[:, 0:4] = scales_raw[:, 4:8] & 0x3F
    mn[:, 4:8] = (scales_raw[:, 8:12] >> 4) | ((scales_raw[:, 4:8] >> 6) << 4)

    e = np.arange(256)
    group = e // 32
    pair = group // 2
    is_odd = group % 2
    byte_idx = pair * 32 + (e % 32)
    shift = is_odd * 4
    q_nibble = (qs[:, byte_idx] >> shift) & 0x0F

    scale_eff = d[:, None] * sc[:, group].astype(np.float32)
    min_eff = -dmin[:, None] * mn[:, group].astype(np.float32)
    return (scale_eff * q_nibble.astype(np.float32) + min_eff).reshape(-1)


def dequant_q6_k(raw: bytes, n_elements: int) -> np.ndarray:
    n_blocks = n_elements // 256
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 210)
    ql = blocks[:, 0:128]
    qh = blocks[:, 128:192]
    sc = blocks[:, 192:208].view(np.int8).astype(np.float32)
    d = blocks[:, 208:210].copy().view(dtype="<f2").reshape(-1).astype(np.float32)

    e = np.arange(256)
    ql_byte = (e // 128) * 64 + (e % 64)
    ql_shift = ((e % 128) // 64) * 4
    ql_nibble = (ql[:, ql_byte] >> ql_shift) & 0x0F

    qh_bits = (qh[:, (e // 128) * 32 + (e % 32)] >> (((e % 128) // 32) * 2)) & 0x03
    q = (ql_nibble | (qh_bits << 4)).astype(np.int32) - 32
    return ((d[:, None] * sc[:, e // 16]) * q.astype(np.float32)).reshape(-1)


DEQUANTIZERS = {
    GGML_TYPE_F32: dequant_f32,
    GGML_TYPE_F16: dequant_f16,
    GGML_TYPE_BF16: dequant_bf16,
    GGML_TYPE_Q8_0: dequant_q8_0,
    GGML_TYPE_Q4_0: dequant_q4_0,
    GGML_TYPE_Q4_K: dequant_q4_k,
    GGML_TYPE_Q6_K: dequant_q6_k,
}


# Quantization routines
def float32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = arr.astype(np.float32).view(np.uint32)
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    bf16 = ((u32 + rounding) >> 16).astype(np.uint16)
    return bf16.tobytes()


def float32_to_f16_bytes(arr: np.ndarray) -> bytes:
    return arr.astype(np.float16).tobytes()


def float32_to_f32_bytes(arr: np.ndarray) -> bytes:
    return arr.astype(np.float32).tobytes()


def quantize_q8_0(arr_f32: np.ndarray) -> bytes:
    """Quantize float32 array to Q8_0 blocks (block size 32, 34 bytes)."""
    assert arr_f32.size % 32 == 0, f"Q8_0 requires multiple of 32 elements, got {arr_f32.size}"
    blocks = arr_f32.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    id_f32 = np.where(d_f32 != 0, 1.0 / d_f32, 0.0)[:, None]
    qs = np.clip(np.round(blocks * id_f32), -128, 127).astype(np.int8)

    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:34] = qs.view(np.uint8)
    return out.tobytes()


def quantize_q4_0(arr_f32: np.ndarray) -> bytes:
    """Quantize float32 array to Q4_0 blocks (block size 32, 18 bytes)."""
    assert arr_f32.size % 32 == 0, f"Q4_0 requires multiple of 32 elements, got {arr_f32.size}"
    blocks = arr_f32.reshape(-1, 32)
    idx = np.argmax(np.abs(blocks), axis=1)
    max_val = blocks[np.arange(blocks.shape[0]), idx]
    d = (max_val / -8.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    id_f32 = np.where(d_f32 != 0, 1.0 / d_f32, 0.0)[:, None]

    x0 = blocks[:, 0:16] * id_f32
    x1 = blocks[:, 16:32] * id_f32

    xi0 = np.clip(np.floor(x0 + 8.5), 0, 15).astype(np.uint8)
    xi1 = np.clip(np.floor(x1 + 8.5), 0, 15).astype(np.uint8)

    qs = xi0 | (xi1 << 4)
    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:18] = qs
    return out.tobytes()


def pack_q4_k_scales(sc: np.ndarray, mn: np.ndarray) -> np.ndarray:
    d = (sc[:, 0:4] & 0x3F) | ((sc[:, 4:8] & 0x30) << 2)
    m = (mn[:, 0:4] & 0x3F) | ((mn[:, 4:8] & 0x30) << 2)
    m_d = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)
    return np.concatenate([d, m, m_d], axis=1).astype(np.uint8)


def quantize_q4_k(arr_f32: np.ndarray) -> bytes:
    """Quantize float32 array to Q4_K superblocks (block size 256, 144 bytes)."""
    assert arr_f32.size % 256 == 0, f"Q4_K requires multiple of 256 elements, got {arr_f32.size}"
    blocks = arr_f32.reshape(-1, 256)
    n_blocks = blocks.shape[0]
    sub_blocks = blocks.reshape(n_blocks, 8, 32)

    mins = np.min(sub_blocks, axis=2)
    maxs = np.max(sub_blocks, axis=2)
    scales = (maxs - mins) / 15.0

    max_scale = np.max(scales, axis=1)
    d = (max_scale / 63.0).astype(np.float16)
    d_f32 = d.astype(np.float32).reshape(-1)
    inv_d = np.where(d_f32 != 0, 1.0 / d_f32, 0.0)[:, None]
    sc = np.clip(np.round(scales * inv_d), 0, 63).astype(np.uint8)

    neg_mins = -mins
    max_neg_min = np.max(np.abs(neg_mins), axis=1)
    dmin = (max_neg_min / 63.0).astype(np.float16)
    dmin_f32 = dmin.astype(np.float32).reshape(-1)
    inv_dmin = np.where(dmin_f32 != 0, 1.0 / dmin_f32, 0.0)[:, None]
    mn = np.clip(np.round(neg_mins * inv_dmin), 0, 63).astype(np.uint8)

    eff_scale = (d_f32[:, None] * sc.astype(np.float32))[:, :, None]
    eff_min = (-dmin_f32[:, None] * mn.astype(np.float32))[:, :, None]

    inv_eff_scale = np.where(eff_scale != 0, 1.0 / eff_scale, 0.0)
    qs_nibbles = np.clip(np.round((sub_blocks - eff_min) * inv_eff_scale), 0, 15).astype(np.uint8)

    qs_packed = np.empty((n_blocks, 128), dtype=np.uint8)
    for g in range(4):
        even = qs_nibbles[:, 2 * g, :]
        odd = qs_nibbles[:, 2 * g + 1, :]
        qs_packed[:, g * 32 : (g + 1) * 32] = (even & 0x0F) | ((odd & 0x0F) << 4)

    packed_scales = pack_q4_k_scales(sc, mn)

    out = np.empty((n_blocks, 144), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = dmin.view(np.uint8).reshape(-1, 2)
    out[:, 4:16] = packed_scales
    out[:, 16:144] = qs_packed
    return out.tobytes()


@dataclass
class TensorDescriptor:
    name: str
    shape: List[int]
    dims_gguf: List[int]
    n_elements: int
    in_format: str  # "safetensors" or "gguf"
    in_dtype_str: Optional[str]
    in_dtype_id: Optional[int]
    in_offset: int
    in_byte_len: int
    out_dtype_id: int
    out_dtype_name: str
    out_byte_len: int
    out_data_offset: int = 0
    mapped_name: str = ""


def is_critical_tensor(name: str, shape: List[int]) -> bool:
    """Identifies critical layers that must remain in BF16 or F32 to preserve precision.

    Includes:
    - 1D tensors: biases, norms, scale vectors.
    - Embeddings & pos: token embeddings, pos embeds, patch embeds, input projections (time_in, img_in, txt_in).
    - Multimodal connectors: merger, deepstack projections.
    - Normalizations: all LayerNorm, RMSNorm, adaLN layers (even 2D).
    - Modulation layers: modulation weights, scale-shift linears.
    - Output heads: norm_out, proj_out, output_norm.
    - Small tensors (< 1024 elements).
    """
    if len(shape) <= 1 or np.prod(shape) < 1024:
        return True

    nl = name.lower()
    critical_keywords = [
        "token_embd",
        "embed_tokens",
        "word_embeddings",
        "wte",
        "pos_embed",
        "position_embeddings",
        "rotary",
        "wpe",
        "patch_embed",
        "time_in",
        "time_embed",
        "time_text_embed",
        "timestep_embedder",
        "img_in",
        "txt_in",
        "vector_in",
        "guidance_in",
        "merger",
        "deepstack",
        "norm",
        "layernorm",
        "rmsnorm",
        "proj_out",
        "norm_out",
        "output_norm",
        "modulation",
        "ada_ln",
        "bias",
    ]
    return any(kw in nl for kw in critical_keywords)


def is_vision_tensor(name: str) -> bool:
    """Determines whether a tensor belongs to the vision tower / multimodal projector (mmproj)."""
    nl = name.lower()
    return (
        nl.startswith("model.visual.")
        or nl.startswith("visual.")
        or nl.startswith("v.")
        or nl.startswith("vision_tower.")
        or nl.startswith("image_encoder.")
        or nl.startswith("mmproj.")
        or "deepstack" in nl
        or "merger" in nl
        or "patch_embed" in nl
    )


def map_hf_to_gguf_llm_tensor_name(name: str) -> str:
    """Maps HuggingFace LLM/Text encoder tensor names to standard GGUF names."""
    if name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if name == "model.norm.weight":
        return "output_norm.weight"
    if name in ("lm_head.weight", "model.lm_head.weight"):
        return "output.weight"

    m = re.match(r"^model\.layers\.(\d+)\.(.+)$", name)
    if m:
        idx = m.group(1)
        sub = m.group(2)
        mapping = {
            "input_layernorm.weight": f"blk.{idx}.attn_norm.weight",
            "input_layernorm.bias": f"blk.{idx}.attn_norm.bias",
            "self_attn.q_proj.weight": f"blk.{idx}.attn_q.weight",
            "self_attn.k_proj.weight": f"blk.{idx}.attn_k.weight",
            "self_attn.v_proj.weight": f"blk.{idx}.attn_v.weight",
            "self_attn.o_proj.weight": f"blk.{idx}.attn_out.weight",
            "self_attn.q_norm.weight": f"blk.{idx}.attn_q_norm.weight",
            "self_attn.k_norm.weight": f"blk.{idx}.attn_k_norm.weight",
            "post_attention_layernorm.weight": f"blk.{idx}.ffn_norm.weight",
            "post_attention_layernorm.bias": f"blk.{idx}.ffn_norm.bias",
            "mlp.gate_proj.weight": f"blk.{idx}.ffn_gate.weight",
            "mlp.up_proj.weight": f"blk.{idx}.ffn_up.weight",
            "mlp.down_proj.weight": f"blk.{idx}.ffn_down.weight",
        }
        if sub in mapping:
            return mapping[sub]
        return f"blk.{idx}.{sub}"

    return name


def map_hf_to_gguf_vision_tensor_name(name: str) -> str:
    """Maps HuggingFace Vision / Multimodal Projector tensor names to standard GGUF mmproj names."""
    if name.startswith("v."):
        return name

    clean = name
    if clean.startswith("model.visual."):
        clean = clean[len("model.visual.") :]
    elif clean.startswith("visual."):
        clean = clean[len("visual.") :]

    if clean == "patch_embed.proj.weight":
        return "v.patch_embed.weight"
    if clean == "patch_embed.proj.bias":
        return "v.patch_embed.bias"
    if clean == "pos_embed.weight":
        return "v.pos_embed.weight"

    # Deepstack projections
    m_ds = re.match(r"^deepstack_merger_list\.(\d+)\.(.+)$", clean)
    if m_ds:
        idx = m_ds.group(1)
        sub = m_ds.group(2)
        return f"v.deepstack.{idx}.{sub}"

    # Merger projections
    if clean.startswith("merger."):
        return f"v.{clean}"

    # Vision Transformer blocks
    m_blk = re.match(r"^blocks\.(\d+)\.(.+)$", clean)
    if m_blk:
        idx = m_blk.group(1)
        sub = m_blk.group(2)
        blk_map = {
            "norm1.weight": f"v.blk.{idx}.attn_norm.weight",
            "norm1.bias": f"v.blk.{idx}.attn_norm.bias",
            "norm2.weight": f"v.blk.{idx}.ffn_norm.weight",
            "norm2.bias": f"v.blk.{idx}.ffn_norm.bias",
            "attn.qkv.weight": f"v.blk.{idx}.attn_qkv.weight",
            "attn.qkv.bias": f"v.blk.{idx}.attn_qkv.bias",
            "attn.proj.weight": f"v.blk.{idx}.attn_out.weight",
            "attn.proj.bias": f"v.blk.{idx}.attn_out.bias",
            "mlp.linear_fc1.weight": f"v.blk.{idx}.ffn_gate.weight",
            "mlp.linear_fc1.bias": f"v.blk.{idx}.ffn_gate.bias",
            "mlp.linear_fc2.weight": f"v.blk.{idx}.ffn_down.weight",
            "mlp.linear_fc2.bias": f"v.blk.{idx}.ffn_down.bias",
        }
        if sub in blk_map:
            return blk_map[sub]
        return f"v.blk.{idx}.{sub}"

    return f"v.{clean}"


def determine_target_dtype(
    name: str,
    shape: List[int],
    n_elements: int,
    target_quant: str,
    critical_dtype: str = "bf16",
    quant_all: bool = False,
) -> Tuple[int, str, int]:
    """Determines output dtype ID, name, and byte length based on tensor criticality and target quantization."""
    # Critical layers preservation
    if not quant_all and is_critical_tensor(name, shape):
        if critical_dtype == "f32":
            return GGML_TYPE_F32, "f32", n_elements * 4
        return GGML_TYPE_BF16, "bf16", n_elements * 2

    # Global unquantized targets
    if target_quant == "bf16":
        return GGML_TYPE_BF16, "bf16", n_elements * 2
    if target_quant == "f16":
        return GGML_TYPE_F16, "f16", n_elements * 2
    if target_quant == "f32":
        return GGML_TYPE_F32, "f32", n_elements * 4

    # Quantized targets for non-critical 2D weights
    if target_quant == "q8_0":
        if n_elements % 32 == 0:
            return GGML_TYPE_Q8_0, "q8_0", (n_elements // 32) * 34
        return GGML_TYPE_BF16, "bf16", n_elements * 2

    if target_quant == "q4_0":
        if n_elements % 32 == 0:
            return GGML_TYPE_Q4_0, "q4_0", (n_elements // 32) * 18
        return GGML_TYPE_BF16, "bf16", n_elements * 2

    if target_quant == "q4_k":
        if n_elements % 256 == 0:
            return GGML_TYPE_Q4_K, "q4_k", (n_elements // 256) * 144
        if n_elements % 32 == 0:
            return GGML_TYPE_Q4_0, "q4_0", (n_elements // 32) * 18
        return GGML_TYPE_BF16, "bf16", n_elements * 2

    if target_quant == "q6_k":
        if n_elements % 256 == 0:
            return GGML_TYPE_Q6_K, "q6_k", (n_elements // 256) * 210
        return GGML_TYPE_BF16, "bf16", n_elements * 2

    raise ValueError(f"{ERROR_NON_OFFICIAL_QUANT} Requested quant: {target_quant}")


def find_companion_files(model_path: Path, tokenizer_dir: Optional[Path] = None) -> Dict[str, Path]:
    """Discovers companion configuration and tokenizer files from candidate directories."""
    candidate_dirs = [model_path.parent]
    if tokenizer_dir and tokenizer_dir.is_dir():
        candidate_dirs.insert(0, tokenizer_dir)
    # Check parent/processor and sibling processor
    candidate_dirs.append(model_path.parent / "processor")
    candidate_dirs.append(model_path.parent.parent / "processor")

    files: Dict[str, Path] = {}
    target_names = [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "added_tokens.json",
        "chat_template.jinja",
    ]
    for d in candidate_dirs:
        if not d.is_dir():
            continue
        for name in target_names:
            if name not in files:
                candidate = d / name
                if candidate.is_file():
                    files[name] = candidate

    return files


def load_tokenizer_metadata(companion_files: Dict[str, Path]) -> List[Tuple[str, int, Any]]:
    """Loads tokenizer chat template and vocabulary array for GGUF metadata."""
    kv_list: List[Tuple[str, int, Any]] = []

    # Chat template
    chat_template = ""
    if "chat_template.jinja" in companion_files:
        try:
            with open(companion_files["chat_template.jinja"], "r", encoding="utf-8") as f:
                chat_template = f.read()
        except Exception:
            pass
    elif "tokenizer_config.json" in companion_files:
        try:
            with open(companion_files["tokenizer_config.json"], "r", encoding="utf-8") as f:
                tcfg = json.load(f)
                if isinstance(tcfg.get("chat_template"), str):
                    chat_template = tcfg["chat_template"]
        except Exception:
            pass

    if chat_template:
        kv_list.append(("tokenizer.chat_template", GGUF_TYPE_STRING, chat_template))

    # Vocabulary tokens
    tokens: List[str] = []
    if "vocab.json" in companion_files:
        try:
            with open(companion_files["vocab.json"], "r", encoding="utf-8") as f:
                vocab = json.load(f)
            added = {}
            if "added_tokens.json" in companion_files:
                try:
                    with open(companion_files["added_tokens.json"], "r", encoding="utf-8") as af:
                        added = json.load(af)
                except Exception:
                    pass

            max_id = max(list(vocab.values()) + list(added.values()))
            full_tokens = [""] * (max_id + 1)
            for tok, idx in vocab.items():
                if idx < len(full_tokens):
                    full_tokens[idx] = tok
            for tok, idx in added.items():
                if idx < len(full_tokens):
                    full_tokens[idx] = tok
            tokens = full_tokens
        except Exception:
            pass
    elif "tokenizer.json" in companion_files:
        try:
            with open(companion_files["tokenizer.json"], "r", encoding="utf-8") as f:
                t_json = json.load(f)
                vocab = t_json.get("model", {}).get("vocab", {})
                if vocab:
                    tokens = [tok for tok, _ in sorted(vocab.items(), key=lambda item: item[1])]
        except Exception:
            pass

    if tokens:
        kv_list.append(("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)))
        kv_list.append(("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2"))

    return kv_list


def scan_safetensors(
    path: Path,
    mm: mmap.mmap,
    target_quant: str,
    critical_dtype: str = "bf16",
    quant_all: bool = False,
    default_arch: str = "qwen21_image",
) -> Tuple[List[Tuple[str, int, Any]], List[TensorDescriptor], Dict[str, Any]]:
    """Scans Safetensors file header and prepares tensor descriptors without loading tensor arrays."""
    header_len = int.from_bytes(mm[:8], "little")
    header_json_bytes = mm[8 : 8 + header_len]
    header = json.loads(header_json_bytes.decode("utf-8"))
    data_base = 8 + header_len

    metadata = {}
    raw_entries = []
    for k, v in header.items():
        if k == "__metadata__":
            metadata = v
            continue
        raw_entries.append((k, v))

    # Architecture discovery
    has_vision = any(is_vision_tensor(k) for k, _ in raw_entries)
    has_llm = any(
        k.startswith("model.layers.") or k == "model.embed_tokens.weight" or k == "token_embd.weight"
        for k, _ in raw_entries
    )

    companion_files = find_companion_files(path)
    cfg: Dict[str, Any] = {}
    if "config.json" in companion_files:
        try:
            with open(companion_files["config.json"], "r", encoding="utf-8") as cf:
                cfg = json.load(cf)
        except Exception:
            pass

    arch = default_arch
    if has_vision and has_llm:
        arch = "qwen2"
    elif has_vision and not has_llm:
        arch = "clip"
    elif has_llm:
        arch = "qwen2"

    kv_list: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        ("general.quantization_version", GGUF_TYPE_UINT32, 2),
    ]

    for k, v in metadata.items():
        if isinstance(v, str):
            kv_list.append((f"safetensors.{k}", GGUF_TYPE_STRING, v))

    descriptors: List[TensorDescriptor] = []
    for k, v in raw_entries:
        shape = list(v["shape"])
        dtype_str = v["dtype"]
        if dtype_str.upper() not in {d.upper() for d in OFFICIAL_SAFETENSORS_DTYPES}:
            raise ValueError(
                f"{ERROR_NON_OFFICIAL_QUANT} Found unsupported safetensors dtype: {dtype_str}"
            )

        start, end = v["data_offsets"]
        in_byte_len = end - start
        in_offset = data_base + start

        n_elements = 1
        for d in shape:
            n_elements *= d
        dims_gguf = list(reversed(shape)) if shape else [1]

        out_dtype_id, out_dtype_name, out_byte_len = determine_target_dtype(
            k, shape, n_elements, target_quant, critical_dtype=critical_dtype, quant_all=quant_all
        )

        descriptors.append(
            TensorDescriptor(
                name=k,
                shape=shape,
                dims_gguf=dims_gguf,
                n_elements=n_elements,
                in_format="safetensors",
                in_dtype_str=dtype_str,
                in_dtype_id=None,
                in_offset=in_offset,
                in_byte_len=in_byte_len,
                out_dtype_id=out_dtype_id,
                out_dtype_name=out_dtype_name,
                out_byte_len=out_byte_len,
                mapped_name=k,
            )
        )

    context = {
        "has_vision": has_vision,
        "has_llm": has_llm,
        "config": cfg,
        "companion_files": companion_files,
    }
    return kv_list, descriptors, context


def scan_gguf(
    f_in,
    mm: mmap.mmap,
    target_quant: str,
    critical_dtype: str = "bf16",
    quant_all: bool = False,
) -> Tuple[List[Tuple[str, int, Any]], List[TensorDescriptor], Dict[str, Any]]:
    """Scans GGUF file header and prepares tensor descriptors without loading tensor arrays."""
    f_in.seek(0)
    magic = f_in.read(4)
    if magic != GGUF_MAGIC:
        raise ValueError("Not a GGUF file (bad magic)")
    (version,) = struct.unpack("<I", f_in.read(4))
    if version != GGUF_VERSION:
        raise ValueError(f"unsupported GGUF version {version}")
    n_tensors, n_kv = struct.unpack("<QQ", f_in.read(16))

    kv_list: List[Tuple[str, int, Any]] = []
    for _ in range(n_kv):
        key = read_string(f_in)
        (vtype,) = struct.unpack("<I", f_in.read(4))
        val = read_typed_value(f_in, vtype)
        kv_list.append((key, vtype, val))

    alignment = GGUF_DEFAULT_ALIGNMENT
    for k, vt, val in kv_list:
        if k == "general.alignment":
            alignment = max(int(val), GGUF_DEFAULT_ALIGNMENT)

    raw_tensors = []
    for _ in range(n_tensors):
        name = read_string(f_in)
        (n_dims,) = struct.unpack("<I", f_in.read(4))
        dims = list(struct.unpack(f"<{n_dims}Q", f_in.read(8 * n_dims)))
        (dtype_id,) = struct.unpack("<I", f_in.read(4))
        (offset,) = struct.unpack("<Q", f_in.read(8))
        raw_tensors.append((name, dims, dtype_id, offset))

    data_start = (f_in.tell() + alignment - 1) // alignment * alignment

    descriptors = []
    for name, dims, dtype_id, offset in raw_tensors:
        if dtype_id not in DEQUANTIZERS:
            raise ValueError(
                f"{ERROR_NON_OFFICIAL_QUANT} Found unsupported GGUF dtype ID: {dtype_id}"
            )

        n_elements = 1
        for d in dims:
            n_elements *= d
        shape = list(reversed(dims))

        if dtype_id == GGML_TYPE_F32:
            in_byte_len = n_elements * 4
        elif dtype_id in (GGML_TYPE_F16, GGML_TYPE_BF16):
            in_byte_len = n_elements * 2
        elif dtype_id == GGML_TYPE_Q8_0:
            in_byte_len = (n_elements // 32) * 34
        elif dtype_id == GGML_TYPE_Q4_0:
            in_byte_len = (n_elements // 32) * 18
        elif dtype_id == GGML_TYPE_Q4_K:
            in_byte_len = (n_elements // 256) * 144
        elif dtype_id == GGML_TYPE_Q6_K:
            in_byte_len = (n_elements // 256) * 210
        else:
            raise ValueError(f"{ERROR_NON_OFFICIAL_QUANT} Unsupported byte length for dtype {dtype_id}")

        in_offset = data_start + offset

        out_dtype_id, out_dtype_name, out_byte_len = determine_target_dtype(
            name, shape, n_elements, target_quant, critical_dtype=critical_dtype, quant_all=quant_all
        )

        descriptors.append(
            TensorDescriptor(
                name=name,
                shape=shape,
                dims_gguf=dims,
                n_elements=n_elements,
                in_format="gguf",
                in_dtype_str=None,
                in_dtype_id=dtype_id,
                in_offset=in_offset,
                in_byte_len=in_byte_len,
                out_dtype_id=out_dtype_id,
                out_dtype_name=out_dtype_name,
                out_byte_len=out_byte_len,
                mapped_name=name,
            )
        )

    has_vision = any(is_vision_tensor(d.name) for d in descriptors)
    has_llm = any(
        d.name.startswith("model.layers.") or d.name.startswith("blk.") or d.name == "token_embd.weight"
        for d in descriptors
    )
    context = {"has_vision": has_vision, "has_llm": has_llm, "config": {}, "companion_files": {}}
    return kv_list, descriptors, context


def dequantize_single_tensor(desc: TensorDescriptor, raw: bytes) -> np.ndarray:
    """Dequantizes a single sliced tensor buffer into float32 array."""
    if desc.in_format == "safetensors":
        dtype_str = desc.in_dtype_str.upper() if desc.in_dtype_str else "BF16"
        if dtype_str == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(desc.shape)
        elif dtype_str == "F8_E4M3":
            b = np.frombuffer(raw, dtype=np.uint8)
            arr = F8_E4M3_LUT[b].reshape(desc.shape)
        elif dtype_str == "F8_E5M2":
            b = np.frombuffer(raw, dtype=np.uint8)
            arr = F8_E5M2_LUT[b].reshape(desc.shape)
        elif dtype_str in ("F16", "FLOAT16"):
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(desc.shape)
        elif dtype_str in ("F32", "FLOAT32"):
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(desc.shape)
        else:
            raise ValueError(f"{ERROR_NON_OFFICIAL_QUANT} Unsupported dtype: {dtype_str}")
        return arr
    else:
        assert desc.in_dtype_id is not None
        dequant_fn = DEQUANTIZERS[desc.in_dtype_id]
        return dequant_fn(raw, desc.n_elements).reshape(desc.shape)


def quantize_single_tensor(desc: TensorDescriptor, arr_f32: np.ndarray) -> bytes:
    """Quantizes a float32 array to target output format bytes."""
    out_id = desc.out_dtype_id
    if out_id == GGML_TYPE_BF16:
        return float32_to_bf16_bytes(arr_f32)
    elif out_id == GGML_TYPE_F16:
        return float32_to_f16_bytes(arr_f32)
    elif out_id == GGML_TYPE_F32:
        return float32_to_f32_bytes(arr_f32)
    elif out_id == GGML_TYPE_Q8_0:
        return quantize_q8_0(arr_f32)
    elif out_id == GGML_TYPE_Q4_0:
        return quantize_q4_0(arr_f32)
    elif out_id == GGML_TYPE_Q4_K:
        return quantize_q4_k(arr_f32)
    else:
        raise ValueError(f"{ERROR_NON_OFFICIAL_QUANT} Unsupported out dtype: {out_id}")


def build_gguf_header(
    kv_list: List[Tuple[str, int, Any]],
    descriptors: List[TensorDescriptor],
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> Tuple[bytearray, int]:
    """Constructs GGUF v3 header and tensor info table, calculating exact 32-byte aligned data offsets."""
    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<I", GGUF_VERSION))
    header.extend(struct.pack("<Q", len(descriptors)))
    header.extend(struct.pack("<Q", len(kv_list)))

    # 1. Write KV metadata table
    for key, vtype, val in kv_list:
        write_string(header, key)
        write_typed_value(header, vtype, val)

    # 2. Precompute 32-byte aligned data offsets
    current_offset = 0
    for desc in descriptors:
        current_offset = (current_offset + alignment - 1) // alignment * alignment
        desc.out_data_offset = current_offset
        current_offset += desc.out_byte_len

    # 3. Write tensor info table
    for desc in descriptors:
        out_name = desc.mapped_name if desc.mapped_name else desc.name
        write_string(header, out_name)
        header.extend(struct.pack("<I", len(desc.dims_gguf)))
        for dim in desc.dims_gguf:
            header.extend(struct.pack("<Q", dim))
        header.extend(struct.pack("<I", desc.out_dtype_id))
        header.extend(struct.pack("<Q", desc.out_data_offset))

    # 4. Pad header section to alignment
    header_pad = (alignment - (len(header) % alignment)) % alignment
    header.extend(b"\x00" * header_pad)

    out_data_start = len(header)
    return header, out_data_start


def convert_and_quantize_streaming(
    input_path: Path,
    output_path: Path,
    target_quant: str,
    critical_dtype: str = "bf16",
    mmproj_quant: str = "bf16",
    output_llm: Optional[Path] = None,
    output_mmproj: Optional[Path] = None,
    tokenizer_dir: Optional[Path] = None,
    include_lm_head: bool = False,
    quant_all: bool = False,
    split_mmproj: Optional[bool] = None,
    default_arch: str = "qwen21_image",
):
    """Executes memory-mapped streaming conversion and quantization.

    Automatically handles:
    - Text encoder / Multimodal splitting into main LLM and mmproj files.
    - Critical layers preservation in BF16/F32.
    - Strict 32-byte alignment and streaming memory bounds.
    """
    target_quant = target_quant.lower()
    if target_quant not in OFFICIAL_QUANT_FORMATS:
        raise ValueError(f"{ERROR_NON_OFFICIAL_QUANT} Target requested: {target_quant}")
    critical_dtype = critical_dtype.lower()
    if critical_dtype not in ("bf16", "f32"):
        raise ValueError(f"critical_dtype must be bf16 or f32, got {critical_dtype}")
    mmproj_quant = mmproj_quant.lower()
    if mmproj_quant not in OFFICIAL_QUANT_FORMATS:
        raise ValueError(f"{ERROR_NON_OFFICIAL_QUANT} mmproj_quant requested: {mmproj_quant}")

    started = time.monotonic()
    print(f"Opening {input_path} with memory-mapping (mmap)...")

    with open(input_path, "rb") as f_in:
        mm = mmap.mmap(f_in.fileno(), 0, access=mmap.ACCESS_READ)
        is_gguf = mm[:4] == GGUF_MAGIC

        # Step 1: Scan header and compute layout
        if is_gguf:
            kv_list, descriptors, context = scan_gguf(
                f_in, mm, target_quant, critical_dtype=critical_dtype, quant_all=quant_all
            )
        else:
            kv_list, descriptors, context = scan_safetensors(
                input_path,
                mm,
                target_quant,
                critical_dtype=critical_dtype,
                quant_all=quant_all,
                default_arch=default_arch,
            )

        has_vision = context["has_vision"]
        has_llm = context["has_llm"]

        # Check if model is a text encoder / multimodal bundle requiring 2 files
        should_split = split_mmproj
        if should_split is None:
            should_split = has_vision and has_llm

        if should_split:
            _convert_multimodal_split(
                input_path=input_path,
                output_path=output_path,
                output_llm=output_llm,
                output_mmproj=output_mmproj,
                descriptors=descriptors,
                context=context,
                mm=mm,
                target_quant=target_quant,
                mmproj_quant=mmproj_quant,
                critical_dtype=critical_dtype,
                quant_all=quant_all,
                include_lm_head=include_lm_head,
                tokenizer_dir=tokenizer_dir,
                started=started,
            )
        else:
            _convert_single_model(
                input_path=input_path,
                output_path=output_path,
                kv_list=kv_list,
                descriptors=descriptors,
                mm=mm,
                target_quant=target_quant,
                critical_dtype=critical_dtype,
                quant_all=quant_all,
                started=started,
            )

        mm.close()


def _convert_single_model(
    input_path: Path,
    output_path: Path,
    kv_list: List[Tuple[str, int, Any]],
    descriptors: List[TensorDescriptor],
    mm: mmap.mmap,
    target_quant: str,
    critical_dtype: str,
    quant_all: bool,
    started: float,
):
    """Streams conversion to a single GGUF file (e.g. DiT or pure LLM or standalone mmproj)."""
    total_tensors = len(descriptors)
    print(f"Scanned {total_tensors} tensors and {len(kv_list)} KV metadata entries.")
    print(f"Target quant: {target_quant} (critical layers: {critical_dtype}).")

    for desc in descriptors:
        desc.mapped_name = desc.name

    header, out_data_start = build_gguf_header(kv_list, descriptors, alignment=GGUF_DEFAULT_ALIGNMENT)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    quant_counts: Dict[str, int] = {}

    with open(output_path, "wb") as f_out:
        f_out.write(header)

        for idx, desc in enumerate(descriptors):
            in_type = desc.in_dtype_str or DTYPE_ID_TO_NAME.get(desc.in_dtype_id or 0, "unknown")
            print(
                f"  [{idx+1}/{total_tensors}] {desc.name} {desc.shape} "
                f"({desc.n_elements} elems) {in_type} -> {desc.out_dtype_name}"
            )

            raw_bytes = mm[desc.in_offset : desc.in_offset + desc.in_byte_len]
            arr_f32 = dequantize_single_tensor(desc, raw_bytes)
            out_bytes = quantize_single_tensor(desc, arr_f32)
            assert len(out_bytes) == desc.out_byte_len, (
                f"Mismatch in byte length for {desc.name}: expected {desc.out_byte_len}, got {len(out_bytes)}"
            )

            curr_pos = f_out.tell() - out_data_start
            if curr_pos < desc.out_data_offset:
                f_out.write(b"\x00" * (desc.out_data_offset - curr_pos))

            f_out.write(out_bytes)
            quant_counts[desc.out_dtype_name] = quant_counts.get(desc.out_dtype_name, 0) + 1

            del raw_bytes
            del arr_f32
            del out_bytes

        f_out.flush()

    elapsed = time.monotonic() - started
    out_size = output_path.stat().st_size
    print(f"\nSuccessfully wrote GGUF v3: {output_path} ({out_size / 2**20:.2f} MiB in {elapsed:.2f} s)")
    print(f"Quantization breakdown: {dict(sorted(quant_counts.items()))}")


def _convert_multimodal_split(
    input_path: Path,
    output_path: Path,
    output_llm: Optional[Path],
    output_mmproj: Optional[Path],
    descriptors: List[TensorDescriptor],
    context: Dict[str, Any],
    mm: mmap.mmap,
    target_quant: str,
    mmproj_quant: str,
    critical_dtype: str,
    quant_all: bool,
    include_lm_head: bool,
    tokenizer_dir: Optional[Path],
    started: float,
):
    """Splits a combined multimodal text encoder model into two GGUF v3 files: main LLM and mmproj."""
    # Determine output paths
    out_dir = output_path.parent
    stem = output_path.stem
    suffix = output_path.suffix or ".gguf"

    llm_path = output_llm or output_path
    if output_mmproj:
        mmproj_path = output_mmproj
    else:
        # Standard llama.cpp convention: mmproj-<model>.gguf
        mmproj_path = out_dir / f"mmproj-{stem}{suffix}"

    print(f"\n=======================================================")
    print(f"Detected Multimodal Text Encoder bundle!")
    print(f"Conforming to standard convention: writing 2 separate files:")
    print(f"  1. Main LLM File:  {llm_path}")
    print(f"  2. mmproj File:    {mmproj_path}")
    print(f"Target quant: LLM={target_quant}, mmproj={mmproj_quant}, critical_dtype={critical_dtype}")
    print(f"=======================================================\n")

    cfg = context.get("config", {})
    companion_files = find_companion_files(input_path, tokenizer_dir=tokenizer_dir)

    # 1. Partition descriptors
    llm_descriptors: List[TensorDescriptor] = []
    mmproj_descriptors: List[TensorDescriptor] = []
    skipped_count = 0

    for d in descriptors:
        if is_vision_tensor(d.name):
            mapped = map_hf_to_gguf_vision_tensor_name(d.name)
            out_id, out_name, out_bytes = determine_target_dtype(
                mapped, d.shape, d.n_elements, mmproj_quant, critical_dtype=critical_dtype, quant_all=quant_all
            )
            d.mapped_name = mapped
            d.out_dtype_id = out_id
            d.out_dtype_name = out_name
            d.out_byte_len = out_bytes
            mmproj_descriptors.append(d)
        else:
            if not include_lm_head and d.name in ("lm_head.weight", "model.lm_head.weight"):
                print(f"  [omit] {d.name} excluded from text encoder (per Kokorin/GGUF contract, saves RAM)")
                skipped_count += 1
                continue

            mapped = map_hf_to_gguf_llm_tensor_name(d.name)
            out_id, out_name, out_bytes = determine_target_dtype(
                mapped, d.shape, d.n_elements, target_quant, critical_dtype=critical_dtype, quant_all=quant_all
            )
            d.mapped_name = mapped
            d.out_dtype_id = out_id
            d.out_dtype_name = out_name
            d.out_byte_len = out_bytes
            llm_descriptors.append(d)

    print(f"Partitioned tensors: LLM={len(llm_descriptors)}, mmproj={len(mmproj_descriptors)}, skipped={skipped_count}")

    # 2. Build metadata for LLM
    text_cfg = cfg.get("text_config", cfg)
    llm_kv: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "qwen2"),
        ("general.name", GGUF_TYPE_STRING, cfg.get("model_type", "qwen3_vl_text")),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        ("general.quantization_version", GGUF_TYPE_UINT32, 2),
    ]
    if "num_hidden_layers" in text_cfg:
        llm_kv.append(("qwen2.block_count", GGUF_TYPE_UINT32, text_cfg["num_hidden_layers"]))
    if "hidden_size" in text_cfg:
        llm_kv.append(("qwen2.embedding_length", GGUF_TYPE_UINT32, text_cfg["hidden_size"]))
    if "intermediate_size" in text_cfg:
        llm_kv.append(("qwen2.feed_forward_length", GGUF_TYPE_UINT32, text_cfg["intermediate_size"]))
    if "num_attention_heads" in text_cfg:
        llm_kv.append(("qwen2.attention.head_count", GGUF_TYPE_UINT32, text_cfg["num_attention_heads"]))
    if "num_key_value_heads" in text_cfg:
        llm_kv.append(("qwen2.attention.head_count_kv", GGUF_TYPE_UINT32, text_cfg["num_key_value_heads"]))
    if "rms_norm_eps" in text_cfg:
        llm_kv.append(("qwen2.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, float(text_cfg["rms_norm_eps"])))
    if "rope_theta" in text_cfg:
        llm_kv.append(("qwen2.rope.freq_base", GGUF_TYPE_FLOAT32, float(text_cfg["rope_theta"])))

    # Add tokenizer metadata
    tok_kv = load_tokenizer_metadata(companion_files)
    llm_kv.extend(tok_kv)

    # 3. Build metadata for mmproj
    vision_cfg = cfg.get("vision_config", {})
    mmproj_kv: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "clip"),
        ("general.name", GGUF_TYPE_STRING, "qwen3_vl_vision"),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        ("general.quantization_version", GGUF_TYPE_UINT32, 2),
        ("clip.has_vision_encoder", GGUF_TYPE_BOOL, True),
        ("clip.projector_type", GGUF_TYPE_STRING, "qwen2vl"),
    ]
    if "hidden_size" in vision_cfg:
        mmproj_kv.append(("clip.vision.embedding_length", GGUF_TYPE_UINT32, vision_cfg["hidden_size"]))
    if "depth" in vision_cfg:
        mmproj_kv.append(("clip.vision.block_count", GGUF_TYPE_UINT32, vision_cfg["depth"]))
    if "patch_size" in vision_cfg:
        mmproj_kv.append(("clip.vision.patch_size", GGUF_TYPE_UINT32, vision_cfg["patch_size"]))

    # 4. Build headers & precompute data offsets
    header_llm, out_data_start_llm = build_gguf_header(llm_kv, llm_descriptors, alignment=GGUF_DEFAULT_ALIGNMENT)
    header_mmproj, out_data_start_mmproj = build_gguf_header(
        mmproj_kv, mmproj_descriptors, alignment=GGUF_DEFAULT_ALIGNMENT
    )

    llm_path.parent.mkdir(parents=True, exist_ok=True)
    mmproj_path.parent.mkdir(parents=True, exist_ok=True)

    llm_set: Set[int] = set(id(d) for d in llm_descriptors)
    mmproj_set: Set[int] = set(id(d) for d in mmproj_descriptors)

    llm_quant_counts: Dict[str, int] = {}
    mmproj_quant_counts: Dict[str, int] = {}

    total_stream = len(llm_descriptors) + len(mmproj_descriptors)
    processed = 0

    with open(llm_path, "wb") as f_llm, open(mmproj_path, "wb") as f_mmproj:
        f_llm.write(header_llm)
        f_mmproj.write(header_mmproj)

        for desc in descriptors:
            is_llm = id(desc) in llm_set
            is_mmproj = id(desc) in mmproj_set
            if not is_llm and not is_mmproj:
                continue

            processed += 1
            target_file = f_llm if is_llm else f_mmproj
            data_start = out_data_start_llm if is_llm else out_data_start_mmproj
            tag = "LLM" if is_llm else "mmproj"

            in_type = desc.in_dtype_str or DTYPE_ID_TO_NAME.get(desc.in_dtype_id or 0, "unknown")
            print(
                f"  [{processed}/{total_stream}] ({tag}) {desc.name} -> {desc.mapped_name} "
                f"{desc.shape} ({desc.n_elements} elems) {in_type} -> {desc.out_dtype_name}"
            )

            raw_bytes = mm[desc.in_offset : desc.in_offset + desc.in_byte_len]
            arr_f32 = dequantize_single_tensor(desc, raw_bytes)
            out_bytes = quantize_single_tensor(desc, arr_f32)
            assert len(out_bytes) == desc.out_byte_len, (
                f"Mismatch in byte length for {desc.name}: expected {desc.out_byte_len}, got {len(out_bytes)}"
            )

            curr_pos = target_file.tell() - data_start
            if curr_pos < desc.out_data_offset:
                target_file.write(b"\x00" * (desc.out_data_offset - curr_pos))

            target_file.write(out_bytes)

            if is_llm:
                llm_quant_counts[desc.out_dtype_name] = llm_quant_counts.get(desc.out_dtype_name, 0) + 1
            else:
                mmproj_quant_counts[desc.out_dtype_name] = mmproj_quant_counts.get(desc.out_dtype_name, 0) + 1

            del raw_bytes
            del arr_f32
            del out_bytes

        f_llm.flush()
        f_mmproj.flush()

    elapsed = time.monotonic() - started
    llm_sz = llm_path.stat().st_size
    mmproj_sz = mmproj_path.stat().st_size
    print(f"\nSuccessfully wrote Multimodal files in {elapsed:.2f} s:")
    print(f"  - LLM:    {llm_path} ({llm_sz / 2**20:.2f} MiB)")
    print(f"    Breakdown: {dict(sorted(llm_quant_counts.items()))}")
    print(f"  - mmproj: {mmproj_path} ({mmproj_sz / 2**20:.2f} MiB)")
    print(f"    Breakdown: {dict(sorted(mmproj_quant_counts.items()))}")


# Helper loader for test suite verification
def load_gguf(path: Path):
    """Loads all tensors and KV metadata from GGUF into memory for testing/verification purposes."""
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        kv, descriptors, _ = scan_gguf(f, mm, "bf16", critical_dtype="bf16", quant_all=True)
        tensors = []
        for desc in descriptors:
            raw = mm[desc.in_offset : desc.in_offset + desc.in_byte_len]
            arr = dequantize_single_tensor(desc, raw)
            tensors.append((desc.name, desc.shape, arr))
        mm.close()
    return kv, tensors


def main():
    parser = argparse.ArgumentParser(
        description="Convert model weights (Safetensors / GGUF) and quantize to standard GGUF v3 via mmap streaming."
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input weights file")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output GGUF file")
    parser.add_argument(
        "--quant",
        "-q",
        type=str,
        default="q4_k",
        help="Target quantization for non-critical weight tensors (bf16, q8_0, q4_0, q4_k, q6_k)",
    )
    parser.add_argument(
        "--critical-dtype",
        type=str,
        default="bf16",
        choices=["bf16", "f32"],
        help="Storage dtype for critical layers (norms, embeddings, projections, biases). Default: bf16",
    )
    parser.add_argument(
        "--mmproj-quant",
        type=str,
        default="bf16",
        help="Target quantization for mmproj vision tower (default: bf16)",
    )
    parser.add_argument(
        "--output-llm",
        type=Path,
        default=None,
        help="Explicit output path for LLM file when converting multimodal text encoder",
    )
    parser.add_argument(
        "--output-mmproj",
        type=Path,
        default=None,
        help="Explicit output path for mmproj file when converting multimodal text encoder",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=None,
        help="Directory containing tokenizer.json / vocab.json / chat_template",
    )
    parser.add_argument(
        "--include-lm-head",
        action="store_true",
        help="Include lm_head.weight in text encoder (default: omitted per Kokorin contract)",
    )
    parser.add_argument(
        "--quant-all",
        action="store_true",
        help="Force quantization of all tensors including critical layers (NOT recommended)",
    )
    parser.add_argument(
        "--split-mmproj",
        dest="split_mmproj",
        action="store_true",
        default=None,
        help="Force splitting into LLM and mmproj files (auto-detected by default)",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="qwen21_image",
        help="Architecture name for GGUF metadata if not present (default: qwen21_image)",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"fail loud: input file does not exist: {args.input}")

    convert_and_quantize_streaming(
        input_path=args.input,
        output_path=args.output,
        target_quant=args.quant,
        critical_dtype=args.critical_dtype,
        mmproj_quant=args.mmproj_quant,
        output_llm=args.output_llm,
        output_mmproj=args.output_mmproj,
        tokenizer_dir=args.tokenizer_dir,
        include_lm_head=args.include_lm_head,
        quant_all=args.quant_all,
        split_mmproj=args.split_mmproj,
        default_arch=args.arch,
    )


if __name__ == "__main__":
    main()
