#!/usr/bin/env python3
"""
Streaming conversion of Qwen3-VL-8B weights to FP8 (float8_e4m3fn) with scales.
Memory footprint is O(1) tensor (< 100MB RAM), preventing system RAM explosion.

Usage:
    python3 tools/convert_qwen3vl_to_fp8.py \
        --src /path/to/qwen3vl_8b_bf16.safetensors \
        --dst /path/to/qwen3vl_8b_fp8.safetensors
"""

import argparse
import gc
import json
import os
import struct
import sys
import torch
from safetensors import safe_open

def convert_qwen3vl_to_fp8(src_path: str, dst_path: str):
    if os.path.exists(dst_path):
        print(f"Target file {dst_path} already exists. Skipping conversion.")
        return

    tmp_path = dst_path + ".tmp"
    print(f"Scanning keys from {src_path}...")
    with safe_open(src_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        header = {}
        offset = 0

        # Pass 1: compute output metadata and offsets
        for k in keys:
            t = f.get_slice(k)
            shape = t.get_shape()
            dtype_str = str(t.get_dtype())

            is_linear_weight = (
                len(shape) == 2
                and k.endswith(".weight")
                and not k.endswith("embed_tokens.weight")
                and not k.endswith("norm.weight")
                and not k.startswith("lm_head")
            )

            if is_linear_weight:
                # Quantized weight
                numel = 1
                for s in shape:
                    numel *= s
                weight_bytes = numel * 1  # 1 byte for float8_e4m3fn
                header[k] = {
                    "dtype": "F8_E4M3",
                    "shape": list(shape),
                    "data_offsets": [offset, offset + weight_bytes],
                }
                offset += weight_bytes

                # Scale tensor (float32 scalar)
                scale_key = k + "_scale"
                scale_bytes = 4
                header[scale_key] = {
                    "dtype": "F32",
                    "shape": [],
                    "data_offsets": [offset, offset + scale_bytes],
                }
                offset += scale_bytes
            else:
                # Keep original dtype (BF16, F32, etc.)
                numel = 1
                for s in shape:
                    numel *= s
                elem_size = 2 if dtype_str == "BF16" else 4
                n_bytes = numel * elem_size
                header[k] = {
                    "dtype": dtype_str,
                    "shape": list(shape),
                    "data_offsets": [offset, offset + n_bytes],
                }
                offset += n_bytes

    print(f"Total output keys: {len(header)}, total tensor payload: {offset / (1024**3):.2f} GB")

    # Serialize header with 256-byte alignment
    hjson = json.dumps(header).encode("utf-8")
    pad_len = (- (len(hjson) + 8)) % 256
    hjson += b" " * pad_len
    header_size = len(hjson)

    print(f"Writing FP8 safetensors to {tmp_path} (streaming)...")
    with open(tmp_path, "wb") as out_f:
        out_f.write(struct.pack("<Q", header_size))
        out_f.write(hjson)

        with safe_open(src_path, framework="pt", device="cpu") as in_f:
            for idx, k in enumerate(keys):
                t = in_f.get_tensor(k)
                shape = t.shape
                is_linear_weight = (
                    len(shape) == 2
                    and k.endswith(".weight")
                    and not k.endswith("embed_tokens.weight")
                    and not k.endswith("norm.weight")
                    and not k.startswith("lm_head")
                )

                if is_linear_weight:
                    max_val = torch.max(torch.abs(t.float()))
                    scale = torch.clamp(max_val / 448.0, min=1e-12)
                    q = (t.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    scale_f32 = scale.to(torch.float32)

                    # Write q tensor bytes
                    out_f.write(q.contiguous().view(torch.uint8).numpy().tobytes())
                    # Write scale bytes (4 bytes float32)
                    out_f.write(struct.pack("<f", float(scale.item())))
                    del q, scale, scale_f32
                else:
                    out_f.write(t.contiguous().view(torch.uint8).numpy().tobytes())

                del t
                if idx % 50 == 0:
                    print(f"[{idx+1}/{len(keys)}] converted...")

    os.rename(tmp_path, dst_path)
    print(f"Successfully converted {src_path} -> {dst_path} ({os.path.getsize(dst_path) / (1024**3):.2f} GB)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0]
    )
    parser.add_argument("--src", required=True,
                        help="path to the source safetensors file (e.g. BF16)")
    parser.add_argument("--dst", required=True,
                        help="path to the output FP8 safetensors file")
    args = parser.parse_args()
    convert_qwen3vl_to_fp8(args.src, args.dst)
