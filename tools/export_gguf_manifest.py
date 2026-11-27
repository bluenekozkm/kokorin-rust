#!/usr/bin/env python3
"""Export a GGUF manifest for the kokorin parity tests.

USER-RUN, OFFLINE: this script is never part of the build, the tests, or the
runtime. It depends on numpy only — no torch — so its dequantization is an
independent implementation of the pinned semantics (f32 IEEE arithmetic,
exact f16 scale conversion, i.e. llama.cpp CPU semantics).

K-quant layouts follow ComfyUI-GGUF dequant.py (Apache-2.0, (c) City96),
the designated reference implementation.

Usage:
    python3 tools/export_gguf_manifest.py /abs/model.gguf \
        [-o fixtures/golden/model.manifest.json]

The output JSON is gitignored (fixtures/golden/) because it is derived
from model weights. Then run the Rust side:

    cargo test -p kokorin-gguf --test parity -- --ignored \
        KOKORIN_GGUF_FILE=/abs/model.gguf \
        KOKORIN_GGUF_MANIFEST=/abs/model.manifest.json
"""

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value-type ids (llama.cpp GGUF format spec).
VALUE_TYPE_IDS = {
    "u8": 0, "i8": 1, "u16": 2, "i16": 3, "u32": 4, "i32": 5,
    "f32": 6, "bool": 7, "str": 8, "array": 9, "u64": 10, "i64": 11,
    "f64": 12,
}

# ggml_type id -> (name, block_size, type_size)  [GGML_QUANT_SIZES]
DTYPES = {
    0: ("f32", 1, 4),
    1: ("f16", 1, 2),
    2: ("q4_0", 32, 18),
    3: ("q4_1", 32, 24),
    6: ("q5_0", 32, 22),
    7: ("q5_1", 32, 24),
    8: ("q8_0", 32, 34),
    10: ("q2_k", 256, 84),
    11: ("q3_k", 256, 110),
    12: ("q4_k", 256, 144),
    13: ("q5_k", 256, 176),
    14: ("q6_k", 256, 210),
    30: ("bf16", 1, 2),
}
# dtypes this script dequantizes; parity needs nothing else.
DEQUANT_IDS = {0, 1, 2, 8, 12, 14, 30}

QK_K = 256
K_SCALE_SIZE = 12


def read_string(f):
    (n,) = struct.unpack("<Q", f.read(8))
    raw = f.read(n)
    if len(raw) != n:
        raise ValueError("truncated string in GGUF header")
    return raw.decode("utf-8")


def read_value(f, vtype):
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
        return struct.unpack("<B", f.read(1))[0] != 0
    if vtype == 8:
        return read_string(f)
    if vtype == 9:
        (etype,) = struct.unpack("<I", f.read(4))
        if etype == 9:
            raise ValueError("nested GGUF arrays are not allowed")
        (count,) = struct.unpack("<Q", f.read(8))
        return [read_value(f, etype) for _ in range(count)]
    if vtype == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"unsupported GGUF metadata value type {vtype}")


def parse_gguf(path):
    tensors = []
    with open(path, "rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise ValueError("not a GGUF file (bad magic)")
        (version,) = struct.unpack("<I", f.read(4))
        if version != GGUF_VERSION:
            raise ValueError(f"unsupported GGUF version {version}")
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        kv = {}
        for _ in range(n_kv):
            key = read_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            kv[key] = read_value(f, vtype)
        alignment = max(int(kv.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)),
                        GGUF_DEFAULT_ALIGNMENT)
        for _ in range(n_tensors):
            name = read_string(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            (dtype_id,) = struct.unpack("<I", f.read(4))
            (offset,) = struct.unpack("<Q", f.read(8))
            tensors.append((name, list(dims), dtype_id, offset))
        data_start = (f.tell() + alignment - 1) // alignment * alignment
    return kv, alignment, data_start, tensors


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def dequant_q8_0(raw, n_elements):
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    x = blocks[:, 2:34].copy().view(np.int8).astype(np.float32)
    return (d[:, None] * x).reshape(-1)


def dequant_bf16(raw, n_elements):
    bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return bits.view(np.float32)


def dequant_f16(raw, n_elements):
    return np.frombuffer(raw, dtype="<f2").astype(np.float32)


def dequant_f32(raw, n_elements):
    return np.frombuffer(raw, dtype="<f4").astype(np.float32)


def dequant_q4_0(raw, n_elements):
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)
    qs = blocks[:, 2:18]
    x0 = (qs & 0x0F).astype(np.int8) - 8
    x1 = (qs >> 4).astype(np.int8) - 8
    out = np.empty((blocks.shape[0], 32), dtype=np.float32)
    out[:, 0:16] = x0 * d
    out[:, 16:32] = x1 * d
    return out.reshape(-1)


def q4_k_scale_min(scales):
    # scales: (n, 12) uint8 -> sc, m as (n, 8)
    d, m, m_d = scales[:, 0:4], scales[:, 4:8], scales[:, 8:12]
    sc = np.concatenate([d & 0x3F, (m_d & 0x0F) | ((d >> 2) & 0x30)], axis=1)
    mn = np.concatenate([m & 0x3F, (m_d >> 4) | ((m >> 2) & 0x30)], axis=1)
    return sc.astype(np.float32), mn.astype(np.float32)


def dequant_q4_k(raw, n_elements):
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144)
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(-1)
    dmin = blocks[:, 2:4].copy().view(np.float16).astype(np.float32).reshape(-1)
    sc, mn = q4_k_scale_min(blocks[:, 4:16])
    qs = blocks[:, 16:144]

    # torch reshape chain: (n,4,1,32) >> [0,4] -> (n,4,2,32) -> (n,8,32)
    out = np.empty((blocks.shape[0], QK_K), dtype=np.float32)
    for g in range(4):
        for s in range(2):
            row = g * 2 + s
            nibble = (qs[:, g * 32:(g + 1) * 32] >> (s * 4)) & 0x0F
            out[:, row * 32:(row + 1) * 32] = (
                (d * sc[:, row])[:, None] * nibble - (dmin * mn[:, row])[:, None]
            )
    return out.reshape(-1)


def dequant_q6_k(raw, n_elements):
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
    ql = blocks[:, 0:128]
    qh = blocks[:, 128:192]
    sc = blocks[:, 192:208].copy().view(np.int8).astype(np.float32)
    d = blocks[:, 208:210].copy().view(np.float16).astype(np.float32)

    # element e -> ql nibble from ql[(e//128)*64 + e%64], shift 4 when
    # e%128 >= 64; qh bits from qh[(e//128)*32 + e%32], shift ((e%128)//32)*2
    e = np.arange(QK_K)
    ql_nibble = (ql[:, (e // 128) * 64 + (e % 64)] >> (((e % 128) // 64) * 4)) & 0x0F
    qh_bits = (qh[:, (e // 128) * 32 + (e % 32)] >> (((e % 128) // 32) * 2)) & 0x03
    q = (ql_nibble | (qh_bits << 4)).astype(np.int32) - 32
    return ((d[:, None] * sc[:, e // 16]) * q.astype(np.float32)).reshape(-1)


DEQUANTIZERS = {
    0: dequant_f32,
    1: dequant_f16,
    2: dequant_q4_0,
    30: dequant_bf16,
    8: dequant_q8_0,
    12: dequant_q4_k,
    14: dequant_q6_k,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gguf", type=Path, help="path to the GGUF weights file")
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="manifest path (default: fixtures/golden/<name>.manifest.json)",
    )
    args = parser.parse_args()

    kv, alignment, data_start, tensors = parse_gguf(args.gguf)
    output = args.output or (
        Path(__file__).resolve().parent.parent
        / "fixtures" / "golden" / f"{args.gguf.stem}.manifest.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    hist = {}
    entries = []
    hashed_bytes = 0
    started = time.monotonic()
    with open(args.gguf, "rb") as f:
        for name, dims, dtype_id, offset in tensors:
            dtype_name, block_size, type_size = DTYPES.get(
                dtype_id, (f"unknown_{dtype_id}", 0, 0)
            )
            hist[dtype_name] = hist.get(dtype_name, 0) + 1
            n_elements = 1
            for dim in dims:
                n_elements *= dim
            if type_size == 0:
                raise SystemExit(
                    f"fail loud: tensor {name!r} has unknown dtype id {dtype_id}"
                )
            byte_len = -(-n_elements // block_size) * type_size
            f.seek(data_start + offset)
            raw = f.read(byte_len)
            if len(raw) != byte_len:
                raise SystemExit(f"fail loud: tensor {name!r} is truncated")

            dequant_hash = None
            if dtype_id in DEQUANT_IDS:
                values = DEQUANTIZERS[dtype_id](raw, n_elements)
                if values.size != n_elements:
                    raise SystemExit(
                        f"fail loud: {name!r} dequant produced {values.size} values, "
                        f"expected {n_elements}"
                    )
                dequant_hash = sha256_hex(values.astype("<f4").tobytes())
            else:
                print(f"warning: {name!r} dtype {dtype_name} not dequantized "
                      f"(raw hash only)", file=sys.stderr)
            hashed_bytes += byte_len
            entries.append({
                "name": name,
                "dtype_id": dtype_id,
                "dtype": dtype_name,
                "shape_row_major": list(reversed(dims)),
                "n_elements": n_elements,
                "byte_len": byte_len,
                "raw_sha256": sha256_hex(raw),
                "dequant_f32_sha256": dequant_hash,
            })

    manifest = {
        "file": str(args.gguf.resolve()),
        "gguf_version": GGUF_VERSION,
        "alignment": alignment,
        "data_start": data_start,
        "n_tensors": len(tensors),
        "dtype_histogram": dict(sorted(hist.items())),
        "tensors": entries,
    }
    output.write_text(json.dumps(manifest, indent=1))
    elapsed = time.monotonic() - started
    print(f"manifest: {output}")
    print(f"tensors: {len(tensors)}  alignment: {alignment}  data_start: {data_start}")
    print(f"dtype histogram: {dict(sorted(hist.items()))}")
    print(f"hashed {hashed_bytes / 2**20:.0f} MiB in {elapsed:.1f} s "
          f"({hashed_bytes / 2**20 / max(elapsed, 1e-9):.0f} MiB/s)")


if __name__ == "__main__":
    main()
