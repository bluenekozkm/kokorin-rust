#!/usr/bin/env python3
"""Offline Python tool to export golden embeddings for the Qwen3-VL Text Encoder LM.

USER-RUN, OFFLINE: this script is never part of the build, the tests, or the
runtime. It computes golden reference embeddings
directly from GGUF weights or generates synthetic references for parity checks.

Features:
- Pure numpy implementation of Qwen3-VL text encoder forward pass:
  * Per-row embedding dequantization
  * RMSNorm (eps=1e-6)
  * QK-Norm (applied per-head)
  * RoPE (freq_base=5000000.0, head_dim=128)
  * GQA (32 Q heads, 8 KV heads -> 4:1) with causal mask
  * SwiGLU FFN: down(silu(gate) * up)
  * Residual connections
  * Crucial contract: SKIPS output_norm.weight (returns hidden states directly BEFORE final RMSNorm)
- Synthetic mode (`--synthetic`): produces a deterministic synthetic golden fixture for unit tests.

Usage:
    # Real model export:
    python3 tools/export_golden_embeds.py \
        --model data/models/qwen3vl_8b_q8.gguf \
        --prompt "a cat sitting in a sunlit window" \
        --output fixtures/golden/qwen3vl_cat_embeds.json

    # Synthetic reference export:
    python3 tools/export_golden_embeds.py --synthetic \
        --output fixtures/synthetic_golden_embeds.json
"""

import argparse
import json
import mmap
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

DTYPES = {
    0: "f32",
    1: "f16",
    8: "q8_0",
    30: "bf16",
}


def read_string(f) -> str:
    (length,) = struct.unpack("<Q", f.read(8))
    return f.read(length).decode("utf-8", errors="replace")


def read_value(f, vtype: int):
    if vtype == 0:
        return struct.unpack("<B", f.read(1))[0]
    if vtype == 1:
        return struct.unpack("<b", f.read(1))[0]
    if vtype == 2:
        return struct.unpack("<H", f.read(2))[0]
    if vtype == 3:
        return struct.unpack("<h", f.read(2))[0]
    if vtype == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == 7:
        return bool(struct.unpack("<B", f.read(1))[0])
    if vtype == 8:
        return read_string(f)
    if vtype == 9:
        (etype,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        return [read_value(f, etype) for _ in range(count)]
    if vtype == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"unsupported metadata value type {vtype}")


class GgufTensorDesc:
    def __init__(self, name: str, dims: List[int], dtype_id: int, offset: int):
        self.name = name
        self.dims = dims  # GGUF order: innermost-first
        self.shape_row_major = list(reversed(dims))  # [out_features, in_features]
        self.dtype_id = dtype_id
        self.dtype_name = DTYPES.get(dtype_id, f"unknown_{dtype_id}")
        self.offset = offset


class GgufModelReader:
    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as f:
            if f.read(4) != GGUF_MAGIC:
                raise ValueError(f"{path} is not a valid GGUF file")
            (version,) = struct.unpack("<I", f.read(4))
            if version != GGUF_VERSION:
                raise ValueError(f"unsupported GGUF version {version}")
            n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
            self.kv: Dict[str, object] = {}
            for _ in range(n_kv):
                key = read_string(f)
                (vtype,) = struct.unpack("<I", f.read(4))
                self.kv[key] = read_value(f, vtype)
            self.alignment = max(
                int(self.kv.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)),
                GGUF_DEFAULT_ALIGNMENT,
            )
            self.tensors: Dict[str, GgufTensorDesc] = {}
            for _ in range(n_tensors):
                name = read_string(f)
                (n_dims,) = struct.unpack("<I", f.read(4))
                dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
                (dtype_id,) = struct.unpack("<I", f.read(4))
                (offset,) = struct.unpack("<Q", f.read(8))
                self.tensors[name] = GgufTensorDesc(name, dims, dtype_id, offset)
            self.data_start = (f.tell() + self.alignment - 1) // self.alignment * self.alignment

        self._file = open(path, "rb")
        self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self):
        if hasattr(self, "_mmap") and self._mmap:
            self._mmap.close()
        if hasattr(self, "_file") and self._file:
            self._file.close()

    def dequant_tensor(self, name: str) -> np.ndarray:
        if name not in self.tensors:
            raise KeyError(f"tensor {name} not found in GGUF")
        desc = self.tensors[name]
        start = self.data_start + desc.offset
        shape = desc.shape_row_major
        n_elements = int(np.prod(shape))

        if desc.dtype_name == "f32":
            raw = self._mmap[start : start + n_elements * 4]
            return np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(shape)
        elif desc.dtype_name == "f16":
            raw = self._mmap[start : start + n_elements * 2]
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        elif desc.dtype_name == "bf16":
            raw = self._mmap[start : start + n_elements * 2]
            bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return bits.view(np.float32).reshape(shape)
        elif desc.dtype_name == "q8_0":
            # 34 bytes per 32 elements (1 fp16 scale + 32 int8 quants)
            n_blocks = n_elements // 32
            raw = self._mmap[start : start + n_blocks * 34]
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
            d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(-1, 1)
            x = blocks[:, 2:34].copy().view(np.int8).astype(np.float32)
            return (d * x).reshape(shape)
        else:
            raise NotImplementedError(f"unsupported dtype {desc.dtype_name} for {name}")

    def dequant_embd_rows(self, token_ids: List[int]) -> np.ndarray:
        """Dequantizes strictly the requested token rows from token_embd.weight."""
        desc = self.tensors["token_embd.weight"]
        # In GGUF, token_embd dims are [hidden_dim, vocab_size] -> row_major [vocab_size, hidden_dim]
        hidden_dim = desc.dims[0]
        vocab_size = desc.dims[1]

        rows = []
        for tid in token_ids:
            if tid < 0 or tid >= vocab_size:
                raise ValueError(f"token id {tid} out of vocab range {vocab_size}")

            if desc.dtype_name == "bf16":
                row_bytes = hidden_dim * 2
                start = self.data_start + desc.offset + tid * row_bytes
                raw = self._mmap[start : start + row_bytes]
                bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
                row = bits.view(np.float32)
            elif desc.dtype_name == "q8_0":
                n_blocks = hidden_dim // 32
                row_bytes = n_blocks * 34
                start = self.data_start + desc.offset + tid * row_bytes
                raw = self._mmap[start : start + row_bytes]
                blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
                d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(-1, 1)
                x = blocks[:, 2:34].copy().view(np.int8).astype(np.float32)
                row = (d * x).reshape(-1)
            elif desc.dtype_name == "f32":
                row_bytes = hidden_dim * 4
                start = self.data_start + desc.offset + tid * row_bytes
                raw = self._mmap[start : start + row_bytes]
                row = np.frombuffer(raw, dtype="<f4").astype(np.float32)
            else:
                raise NotImplementedError(f"unsupported embedding dtype {desc.dtype_name}")
            rows.append(row)

        return np.stack(rows, axis=0)  # [seq_len, hidden_dim]


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean_sq = np.mean(x**2, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_sq + eps)
    return x * inv_rms * weight


def qk_norm(
    heads: np.ndarray, weight: np.ndarray, num_heads: int, head_dim: int, eps: float = 1e-6
) -> np.ndarray:
    # heads: [seq_len, num_heads * head_dim] -> reshape to [seq_len, num_heads, head_dim]
    seq_len = heads.shape[0]
    reshaped = heads.reshape(seq_len, num_heads, head_dim)
    mean_sq = np.mean(reshaped**2, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_sq + eps)

    if weight.size == head_dim:
        w = weight.reshape(1, 1, head_dim)
    else:
        w = weight.reshape(1, num_heads, head_dim)

    normed = reshaped * inv_rms * w
    return normed.reshape(seq_len, num_heads * head_dim)


def compute_rope_tables(
    seq_len: int, head_dim: int, freq_base: float = 5000000.0
) -> Tuple[np.ndarray, np.ndarray]:
    half_d = head_dim // 2
    k = np.arange(half_d, dtype=np.float32)
    inv_freq = 1.0 / (freq_base ** ((2.0 * k) / head_dim))
    pos = np.arange(seq_len, dtype=np.float32)
    angles = pos[:, None] * inv_freq[None, :]
    return np.cos(angles), np.sin(angles)


def compute_mrope_tables(
    temporal: List[int],
    height: List[int],
    width: List[int],
    head_dim: int,
    freq_base: float = 5000000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    half_d = head_dim // 2
    if half_d == 64:
        mrope_section = [24, 20, 20]
    else:
        s0 = (half_d * 24) // 64
        s1 = (half_d * 20) // 64
        s2 = half_d - (s0 + s1)
        mrope_section = [s0, s1, s2]

    k = np.arange(half_d, dtype=np.float32)
    inv_freq = 1.0 / (freq_base ** ((2.0 * k) / head_dim))

    sec0, sec1, sec2 = mrope_section
    n = len(temporal)
    cos_rows = []
    sin_rows = []
    for i in range(n):
        t_val = float(temporal[i])
        h_val = float(height[i])
        w_val = float(width[i])

        ang_t = t_val * inv_freq[0:sec0]
        ang_h = h_val * inv_freq[sec0 : sec0 + sec1]
        ang_w = w_val * inv_freq[sec0 + sec1 : sec0 + sec1 + sec2]

        ang = np.concatenate([ang_t, ang_h, ang_w])
        cos_rows.append(np.cos(ang))
        sin_rows.append(np.sin(ang))

    return np.stack(cos_rows, axis=0), np.stack(sin_rows, axis=0)


def apply_rope(
    q: np.ndarray,
    k: np.ndarray,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    cos: np.ndarray,
    sin: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    seq_len = q.shape[0]
    half_d = head_dim // 2

    # q: [seq_len, num_q_heads, head_dim]
    q_reshaped = q.reshape(seq_len, num_q_heads, head_dim)
    q0 = q_reshaped[:, :, :half_d]
    q1 = q_reshaped[:, :, half_d:]
    c_exp = cos[:, None, :]
    s_exp = sin[:, None, :]
    q_rot0 = q0 * c_exp - q1 * s_exp
    q_rot1 = q0 * s_exp + q1 * c_exp
    q_rot = np.concatenate([q_rot0, q_rot1], axis=-1).reshape(seq_len, num_q_heads * head_dim)

    # k: [seq_len, num_kv_heads, head_dim]
    k_reshaped = k.reshape(seq_len, num_kv_heads, head_dim)
    k0 = k_reshaped[:, :, :half_d]
    k1 = k_reshaped[:, :, half_d:]
    k_rot0 = k0 * c_exp - k1 * s_exp
    k_rot1 = k0 * s_exp + k1 * c_exp
    k_rot = np.concatenate([k_rot0, k_rot1], axis=-1).reshape(seq_len, num_kv_heads * head_dim)

    return q_rot, k_rot


def attention_gqa(
    x: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_out: np.ndarray,
    w_q_norm: Optional[np.ndarray],
    w_k_norm: Optional[np.ndarray],
    cos: np.ndarray,
    sin: np.ndarray,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> np.ndarray:
    seq_len = x.shape[0]
    q = x @ w_q.T
    k = x @ w_k.T
    v = x @ w_v.T

    if w_q_norm is not None:
        q = qk_norm(q, w_q_norm, num_q_heads, head_dim, eps)
    if w_k_norm is not None:
        k = qk_norm(k, w_k_norm, num_kv_heads, head_dim, eps)

    q, k = apply_rope(q, k, num_q_heads, num_kv_heads, head_dim, cos, sin)

    gqa_ratio = num_q_heads // num_kv_heads
    scale = 1.0 / np.sqrt(head_dim)

    # Reshape for multi-head attention:
    # q: [num_q_heads, seq_len, head_dim]
    q_heads = q.reshape(seq_len, num_q_heads, head_dim).transpose(1, 0, 2)
    # k: [num_kv_heads, seq_len, head_dim]
    k_heads = k.reshape(seq_len, num_kv_heads, head_dim).transpose(1, 0, 2)
    # v: [num_kv_heads, seq_len, head_dim]
    v_heads = v.reshape(seq_len, num_kv_heads, head_dim).transpose(1, 0, 2)

    context_heads = []
    # Causal lower-triangular mask
    causal_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)

    for qh in range(num_q_heads):
        kvh = qh // gqa_ratio
        q_h = q_heads[qh]  # [seq_len, head_dim]
        k_h = k_heads[kvh]  # [seq_len, head_dim]
        v_h = v_heads[kvh]  # [seq_len, head_dim]

        scores = (q_h @ k_h.T) * scale
        scores[causal_mask] = -1e9

        max_scores = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - max_scores)
        exp_scores[causal_mask] = 0.0
        sum_exp = np.sum(exp_scores, axis=-1, keepdims=True)
        probs = np.where(sum_exp > 0, exp_scores / sum_exp, 0.0)

        ctx = probs @ v_h  # [seq_len, head_dim]
        context_heads.append(ctx)

    # Stack: [num_q_heads, seq_len, head_dim] -> transpose -> [seq_len, num_q_heads * head_dim]
    context = np.stack(context_heads, axis=0).transpose(1, 0, 2).reshape(seq_len, -1)
    return context @ w_out.T


def swiglu_ffn(
    x: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
) -> np.ndarray:
    gate = x @ w_gate.T
    up = x @ w_up.T
    silu = gate / (1.0 + np.exp(-gate))
    return (silu * up) @ w_down.T


def forward_qwen3_vl_encoder(reader: GgufModelReader, token_ids: List[int]) -> np.ndarray:
    """Runs the exact Qwen3-VL forward pass through all blocks without output_norm."""
    num_layers = int(reader.kv.get("qwen2.block_count", 36))
    hidden_dim = int(reader.kv.get("qwen2.embedding_length", 4096))
    num_q_heads = int(reader.kv.get("qwen2.attention.head_count", 32))
    num_kv_heads = int(reader.kv.get("qwen2.attention.head_count_kv", 8))
    head_dim = int(reader.kv.get("qwen2.attention.key_length", 128))
    eps = float(reader.kv.get("qwen2.attention.layer_norm_rms_epsilon", 1e-6))
    freq_base = float(reader.kv.get("qwen2.rope.freq_base", 5000000.0))

    seq_len = len(token_ids)
    cos_table, sin_table = compute_rope_tables(seq_len, head_dim, freq_base)

    # 1. On-the-fly per-row dequantize embeddings
    x = reader.dequant_embd_rows(token_ids)

    # 2. Iterate through all transformer blocks
    for l in range(num_layers):
        attn_norm_w = reader.dequant_tensor(f"blk.{l}.attn_norm.weight")
        w_q = reader.dequant_tensor(f"blk.{l}.attn_q.weight")
        w_k = reader.dequant_tensor(f"blk.{l}.attn_k.weight")
        w_v = reader.dequant_tensor(f"blk.{l}.attn_v.weight")
        w_out = reader.dequant_tensor(f"blk.{l}.attn_out.weight")

        w_q_norm = (
            reader.dequant_tensor(f"blk.{l}.attn_q_norm.weight")
            if f"blk.{l}.attn_q_norm.weight" in reader.tensors
            else None
        )
        w_k_norm = (
            reader.dequant_tensor(f"blk.{l}.attn_k_norm.weight")
            if f"blk.{l}.attn_k_norm.weight" in reader.tensors
            else None
        )

        ffn_norm_w = reader.dequant_tensor(f"blk.{l}.ffn_norm.weight")
        w_gate = reader.dequant_tensor(f"blk.{l}.ffn_gate.weight")
        w_up = reader.dequant_tensor(f"blk.{l}.ffn_up.weight")
        w_down = reader.dequant_tensor(f"blk.{l}.ffn_down.weight")

        # Attention block with residual
        h_norm = rms_norm(x, attn_norm_w, eps)
        attn = attention_gqa(
            h_norm,
            w_q,
            w_k,
            w_v,
            w_out,
            w_q_norm,
            w_k_norm,
            cos_table,
            sin_table,
            num_q_heads,
            num_kv_heads,
            head_dim,
            eps,
        )
        x = x + attn

        # FFN block with residual
        h_ffn = rms_norm(x, ffn_norm_w, eps)
        ffn = swiglu_ffn(h_ffn, w_gate, w_up, w_down)
        x = x + ffn

    # CRITICAL CONTRACT: Strictly skip output_norm!
    # Returns hidden states directly from block (num_layers - 1).
    return x  # [seq_len, hidden_dim]


def export_synthetic(output_path: Path):
    """Generates a deterministic synthetic golden embedding reference for unit tests."""
    vocab_size = 50
    hidden_dim = 32
    num_layers = 2
    num_q_heads = 4
    num_kv_heads = 4
    head_dim = 8
    eps = 1e-6
    freq_base = 5000000.0

    token_ids = [3, 12, 25]
    seq_len = len(token_ids)

    # Deterministic embedding table matching `create_dummy_encoder_gguf`:
    # ((i % 7) + 1.0) * 0.1
    embd_table = np.zeros((vocab_size, hidden_dim), dtype=np.float32)
    for r in range(vocab_size):
        for c in range(hidden_dim):
            i = r * hidden_dim + c
            embd_table[r, c] = ((i % 7) + 1.0) * 0.1

    x = embd_table[token_ids].copy()
    cos_table, sin_table = compute_rope_tables(seq_len, head_dim, freq_base)

    # Matching weights:
    # norm weights = 1.0
    attn_norm_w = np.ones(hidden_dim, dtype=np.float32)
    ffn_norm_w = np.ones(hidden_dim, dtype=np.float32)
    qk_norm_w = np.ones(head_dim, dtype=np.float32)

    # linear weights in create_dummy_encoder_gguf: zeros
    w_linear_zero = np.zeros((hidden_dim, hidden_dim), dtype=np.float32)

    for l in range(num_layers):
        h_norm = rms_norm(x, attn_norm_w, eps)
        attn = attention_gqa(
            h_norm,
            w_linear_zero,
            w_linear_zero,
            w_linear_zero,
            w_linear_zero,
            qk_norm_w,
            qk_norm_w,
            cos_table,
            sin_table,
            num_q_heads,
            num_kv_heads,
            head_dim,
            eps,
        )
        x = x + attn

        h_ffn = rms_norm(x, ffn_norm_w, eps)
        ffn = swiglu_ffn(h_ffn, w_linear_zero, w_linear_zero, w_linear_zero)
        x = x + ffn

    payload = {
        "generator": "export_golden_embeds.py --synthetic",
        "vocab_size": vocab_size,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "token_ids": token_ids,
        "batch": 1,
        "seq_len": seq_len,
        "attention_mask": [True] * seq_len,
        "image_pad_mask": [False] * seq_len,
        "embeds": x.flatten().tolist(),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Exported synthetic golden embeds to {output_path}")


def export_synthetic_multimodal(output_path: Path):
    """Generates a deterministic synthetic multimodal golden embedding reference for multi-ref vision unit tests."""
    vocab_size = 200000
    hidden_dim = 32
    num_layers = 4
    num_q_heads = 4
    num_kv_heads = 2
    head_dim = 8
    eps = 1e-6
    freq_base = 5000000.0

    IMAGE_PAD_TOKEN_ID = 151655

    # Sequence with 2 text tokens, 4 image tokens (ref image 2x2 merged grid), 2 text tokens = 8 tokens
    token_ids = [
        10,
        20,
        IMAGE_PAD_TOKEN_ID,
        IMAGE_PAD_TOKEN_ID,
        IMAGE_PAD_TOKEN_ID,
        IMAGE_PAD_TOKEN_ID,
        30,
        40,
    ]
    seq_len = len(token_ids)

    # 3D M-RoPE coordinates per get_rope_index for [Text(2), Image(2, 2), Text(2)]
    # Text(2): pos 0, 1 -> temporal=[0, 1], height=[0, 1], width=[0, 1]
    # Image(2, 2): base_pos 2 -> temporal=[2, 2, 2, 2], height=[2, 2, 3, 3], width=[2, 3, 2, 3]
    # Subsequent text starts at base_pos + max(2, 2) = 4 -> pos 4, 5 -> temporal=[4, 5], height=[4, 5], width=[4, 5]
    temporal = [0, 1, 2, 2, 2, 2, 4, 5]
    height = [0, 1, 2, 2, 3, 3, 4, 5]
    width = [0, 1, 2, 3, 2, 3, 4, 5]

    cos_table, sin_table = compute_mrope_tables(temporal, height, width, head_dim, freq_base)

    # Initial token embeddings: matching test_multimodal_lm_forward (0.1 for text)
    x = np.full((seq_len, hidden_dim), 0.1, dtype=np.float32)

    # Replace visual token positions [2, 3, 4, 5] with merger embeds (1.5)
    n_vis_tokens = 4
    merger_embeds = np.full((n_vis_tokens, hidden_dim), 1.5, dtype=np.float32)
    vis_indices = [2, 3, 4, 5]
    x[vis_indices] = merger_embeds

    # Deepstack intermediate features for layers 0, 1, 2
    deepstack_embeds = [
        np.full((n_vis_tokens, hidden_dim), 0.1, dtype=np.float32),
        np.full((n_vis_tokens, hidden_dim), 0.2, dtype=np.float32),
        np.full((n_vis_tokens, hidden_dim), 0.3, dtype=np.float32),
    ]

    # Weights matching test_multimodal_lm_forward:
    attn_norm_w = np.ones(hidden_dim, dtype=np.float32)
    ffn_norm_w = np.ones(hidden_dim, dtype=np.float32)
    qk_norm_w = np.ones(head_dim, dtype=np.float32)

    w_q = np.full((hidden_dim, hidden_dim), 0.01, dtype=np.float32)
    w_k = np.full((num_kv_heads * head_dim, hidden_dim), 0.01, dtype=np.float32)
    w_v = np.full((num_kv_heads * head_dim, hidden_dim), 0.01, dtype=np.float32)
    w_out = np.full((hidden_dim, hidden_dim), 0.01, dtype=np.float32)

    w_gate = np.full((hidden_dim * 2, hidden_dim), 0.01, dtype=np.float32)
    w_up = np.full((hidden_dim * 2, hidden_dim), 0.01, dtype=np.float32)
    w_down = np.full((hidden_dim, hidden_dim * 2), 0.01, dtype=np.float32)

    for l in range(num_layers):
        # Deepstack injection at layers 0, 1, 2
        if l < 3:
            x[vis_indices] += deepstack_embeds[l]

        # Attention block with residual
        h_norm = rms_norm(x, attn_norm_w, eps)
        attn = attention_gqa(
            h_norm,
            w_q,
            w_k,
            w_v,
            w_out,
            None,
            None,
            cos_table,
            sin_table,
            num_q_heads,
            num_kv_heads,
            head_dim,
            eps,
        )
        x = x + attn

        # FFN block with residual
        h_ffn = rms_norm(x, ffn_norm_w, eps)
        ffn = swiglu_ffn(h_ffn, w_gate, w_up, w_down)
        x = x + ffn

    # Crucial contract: strictly skip output_norm!
    image_pad_mask = [False, False, True, True, True, True, False, False]
    payload = {
        "generator": "export_golden_embeds.py --synthetic-multimodal",
        "vocab_size": vocab_size,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "token_ids": token_ids,
        "batch": 1,
        "seq_len": seq_len,
        "attention_mask": [True] * seq_len,
        "image_pad_mask": image_pad_mask,
        "embeds": x.flatten().tolist(),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Exported synthetic multimodal golden embeds to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Export golden embeddings for Qwen3-VL Text Encoder LM")
    parser.add_argument("--model", type=Path, help="Path to Qwen3-VL GGUF text encoder model")
    parser.add_argument("--prompt", type=str, default="a cat sitting in a sunlit window", help="Prompt text")
    parser.add_argument("--token-ids", type=int, nargs="+", help="Explicit token ids")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic golden fixture")
    parser.add_argument(
        "--synthetic-multimodal",
        action="store_true",
        help="Generate synthetic multimodal golden fixture for multi-ref vision tests",
    )

    args = parser.parse_args()

    if args.synthetic:
        export_synthetic(args.output)
        return

    if args.synthetic_multimodal:
        export_synthetic_multimodal(args.output)
        return

    if not args.model or not args.model.exists():
        print(f"Error: model file {args.model} does not exist", file=sys.stderr)
        sys.exit(1)

    print(f"Loading GGUF model: {args.model}")
    reader = GgufModelReader(args.model)
    try:
        # Default sample token ids if not provided
        if args.token_ids:
            token_ids = args.token_ids
        else:
            # Simple synthetic token ids for prompt test
            token_ids = [151644, 8948, 198, 264, 8419, 6555, 304, 264, 3816, 17953, 7304, 151645]

        print(f"Running forward pass for token_ids: {token_ids}")
        embeds = forward_qwen3_vl_encoder(reader, token_ids)
        print(f"Output embeddings shape: {embeds.shape}")

        payload = {
            "model_path": str(args.model),
            "token_ids": token_ids,
            "batch": 1,
            "seq_len": len(token_ids),
            "hidden_dim": int(embeds.shape[1]),
            "attention_mask": [True] * len(token_ids),
            "image_pad_mask": [False] * len(token_ids),
            "embeds": embeds.flatten().tolist(),
        }

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved golden embeds to {args.output}")
    finally:
        reader.close()


if __name__ == "__main__":
    main()
