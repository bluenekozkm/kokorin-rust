#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import re
import struct
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# GGML type table
# ---------------------------------------------------------------------------
GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I1",
    26: "I64", 27: "I32", 28: "I16", 29: "F64", 30: "BF16",
}

# (block_elems, block_bytes) for supported quant types
BLOCK_SPEC = {
    8: (32, 34),    # Q8_0 : f16 d + 32 x i8
    12: (256, 144),  # Q4_K : f16 d + f16 dmin + 12 x u8 scales + 128 x u8
    13: (256, 176),  # Q5_K : ... + 32 x u8 qh + 128 x u8
    14: (256, 210),  # Q6_K : 128 ql + 64 qh + 16 x i8 scales + f16 d
    15: (256, 292),  # Q8_K : f32 d + 256 x i8 + 16 x i16 bsums
}
# element-wise types: type_id -> (numpy dtype, elem size)
ELEM_SPEC = {0: ("<f4", 4), 1: ("<f2", 2), 30: ("<u2", 2)}  # F32, F16, BF16
SUPPORTED_TYPES = set(ELEM_SPEC) | set(BLOCK_SPEC)

STRUCT_DTYPES = {
    8:  np.dtype([("d", "<f2"), ("q", "i1", (32,))]),
    12: np.dtype([("d", "<f2"), ("m", "<f2"), ("scales", "u1", (12,)),
                  ("qs", "u1", (128,))]),
    13: np.dtype([("d", "<f2"), ("m", "<f2"), ("scales", "u1", (12,)),
                  ("qh", "u1", (32,)), ("qs", "u1", (128,))]),
    14: np.dtype([("ql", "u1", (128,)), ("qh", "u1", (64,)),
                  ("scales", "i1", (16,)), ("d", "<f2")]),
    15: np.dtype([("d", "<f4"), ("q", "i1", (256,)), ("bsums", "<i2", (16,))]),
}
for _t, (_be, _bb) in BLOCK_SPEC.items():
    assert STRUCT_DTYPES[_t].itemsize == _bb, (
        f"struct dtype size mismatch for type {_t}: "
        f"{STRUCT_DTYPES[_t].itemsize} != {_bb}")


# ---------------------------------------------------------------------------
# Dequant (vectorized, following the standard llama.cpp / ggml layout)
# ---------------------------------------------------------------------------
def _k_scale_min(s: np.ndarray):
    """ggml get_scale_min_k4 for the whole block.

    s: (nb, 12) u8 -> (sc, mi): (nb, 8) float32.
    Note: for j<4 only the j-4 entries are negative (wraparound), but those
    values are filtered out by `np.where`, so they don't affect the result.
    """
    j = np.arange(8)
    small = j < 4
    sc = np.where(small,
                  s[:, j] & 63,
                  (s[:, j + 4] & 0xF) | ((s[:, j - 4] >> 6) << 4))
    mi = np.where(small,
                  s[:, j + 4] & 63,
                  (s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4))
    return sc.astype(np.float32), mi.astype(np.float32)


def deq_q8_0(a: np.ndarray) -> np.ndarray:
    d = a["d"].astype(np.float32)
    q = a["q"].astype(np.float32)
    return (q * d[:, None]).ravel()


def deq_q8_k(a: np.ndarray) -> np.ndarray:
    d = a["d"].astype(np.float32)
    q = a["q"].astype(np.float32)
    return (q * d[:, None]).ravel()


def deq_q4_k(a: np.ndarray) -> np.ndarray:
    d = a["d"].astype(np.float32)[:, None]
    mn = a["m"].astype(np.float32)[:, None]
    sc, mi = _k_scale_min(a["scales"])
    qs = a["qs"]
    out = np.empty((a.shape[0], 256), dtype=np.float32)
    for c in range(4):
        q = qs[:, c * 32: c * 32 + 32]
        lo = (q & 0xF).astype(np.float32)
        hi = (q >> 4).astype(np.float32)
        out[:, c * 64: c * 64 + 32] = \
            d * sc[:, 2 * c: 2 * c + 1] * lo - mn * mi[:, 2 * c: 2 * c + 1]
        out[:, c * 64 + 32: c * 64 + 64] = \
            d * sc[:, 2 * c + 1: 2 * c + 2] * hi - mn * mi[:, 2 * c + 1: 2 * c + 2]
    return out.ravel()


def deq_q5_k(a: np.ndarray) -> np.ndarray:
    d = a["d"].astype(np.float32)[:, None]
    mn = a["m"].astype(np.float32)[:, None]
    sc, mi = _k_scale_min(a["scales"])
    qs, qh = a["qs"], a["qh"]
    out = np.empty((a.shape[0], 256), dtype=np.float32)
    for c in range(4):
        q = qs[:, c * 32: c * 32 + 32]
        bl = ((qh >> (2 * c)) & 1).astype(np.float32) * 16.0
        bh = ((qh >> (2 * c + 1)) & 1).astype(np.float32) * 16.0
        lo = (q & 0xF).astype(np.float32) + bl
        hi = (q >> 4).astype(np.float32) + bh
        out[:, c * 64: c * 64 + 32] = \
            d * sc[:, 2 * c: 2 * c + 1] * lo - mn * mi[:, 2 * c: 2 * c + 1]
        out[:, c * 64 + 32: c * 64 + 64] = \
            d * sc[:, 2 * c + 1: 2 * c + 2] * hi - mn * mi[:, 2 * c + 1: 2 * c + 2]
    return out.ravel()


def deq_q6_k(a: np.ndarray) -> np.ndarray:
    ql, qh = a["ql"], a["qh"]
    sc = a["scales"].astype(np.float32)  # (nb, 16) int8
    d = a["d"].astype(np.float32)[:, None]
    nb = a.shape[0]
    out = np.empty((nb, 256), dtype=np.float32)
    l = np.arange(32)
    isarr = l // 16  # scale index within each half-block
    for c in range(2):
        qa = ql[:, c * 64: c * 64 + 32]      # ql[l]     -> y[l], y[l+64]
        qb = ql[:, c * 64 + 32: c * 64 + 64]  # ql[l+32]  -> y[l+32], y[l+96]
        qhc = qh[:, c * 32: c * 32 + 32]
        q1 = ((qa & 0xF) | (((qhc >> 0) & 3) << 4)).astype(np.int16) - 32
        q2 = ((qb & 0xF) | (((qhc >> 2) & 3) << 4)).astype(np.int16) - 32
        q3 = ((qa >> 4) | (((qhc >> 4) & 3) << 4)).astype(np.int16) - 32
        q4 = ((qb >> 4) | (((qhc >> 6) & 3) << 4)).astype(np.int16) - 32
        s0 = sc[:, c * 8 + isarr]
        s2 = sc[:, c * 8 + isarr + 2]
        s4 = sc[:, c * 8 + isarr + 4]
        s6 = sc[:, c * 8 + isarr + 6]
        out[:, c * 128: c * 128 + 32] = d * s0 * q1.astype(np.float32)
        out[:, c * 128 + 32: c * 128 + 64] = d * s2 * q2.astype(np.float32)
        out[:, c * 128 + 64: c * 128 + 96] = d * s4 * q3.astype(np.float32)
        out[:, c * 128 + 96: c * 128 + 128] = d * s6 * q4.astype(np.float32)
    return out.ravel()


DEQUANT = {8: deq_q8_0, 12: deq_q4_k, 13: deq_q5_k, 14: deq_q6_k, 15: deq_q8_k}


def _conv_elem(tt: int, mm: mmap.mmap, offset: int, count: int) -> np.ndarray:
    if tt == 0:
        return np.frombuffer(mm, dtype="<f4", count=count, offset=offset)
    if tt == 1:
        return np.frombuffer(mm, dtype="<f2", count=count,
                             offset=offset).astype(np.float32)
    if tt == 30:  # BF16 -> F32
        u = np.frombuffer(mm, dtype="<u2", count=count,
                          offset=offset).astype(np.uint32)
        return (u << 16).view(np.float32)
    raise ValueError(f"unsupported element type {tt}")


# ---------------------------------------------------------------------------
# GGUF v3 reader (mmap)
# ---------------------------------------------------------------------------
_VAL_FIXED = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4),
              5: ("i", 4), 6: ("f", 4), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}


def _read_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def _read_kv_value(f, vt: int):
    if vt == 8:
        return _read_str(f)
    if vt == 9:  # array
        (evt,) = struct.unpack("<I", f.read(4))
        (cnt,) = struct.unpack("<Q", f.read(8))
        if evt == 8:
            for _ in range(cnt):
                _read_str(f)
        elif evt == 9:
            raise ValueError("nested arrays in GGUF metadata not supported")
        else:
            fmt, sz = _VAL_FIXED.get(evt, (None, None))
            if fmt is None:
                raise ValueError(f"bad GGUF array element type {evt}")
            f.seek(cnt * sz, 1)
        return None
    if vt == 7:
        return bool(f.read(1)[0])
    fmt, sz = _VAL_FIXED.get(vt, (None, None))
    if fmt is None:
        raise ValueError(f"unsupported GGUF metadata value type {vt}")
    (v,) = struct.unpack("<" + fmt, f.read(sz))
    return v


class GGUFFile:
    """Reads GGUF v2/v3 via mmap; tensor data is never loaded into RAM."""

    def __init__(self, path: str):
        self.path = path
        self.fsize = os.path.getsize(path)
        self.f = open(path, "rb")
        magic = self.f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        (self.version,) = struct.unpack("<I", self.f.read(4))
        if self.version not in (2, 3):
            print(f"[warn] {path}: GGUF version {self.version} (expected 3), "
                  f"attempting to parse anyway", file=sys.stderr)
        (self.n_tensors,) = struct.unpack("<Q", self.f.read(8))
        (self.n_kv,) = struct.unpack("<Q", self.f.read(8))
        self.kv = {}
        for _ in range(self.n_kv):
            key = _read_str(self.f)
            (vt,) = struct.unpack("<I", self.f.read(4))
            self.kv[key] = _read_kv_value(self.f, vt)
        self.alignment = int(self.kv.get("general.alignment") or 32)
        self.tensors = {}   # name -> (dims tuple, ggml type, offset in data)
        self.order = []
        for _ in range(self.n_tensors):
            name = _read_str(self.f)
            (nd,) = struct.unpack("<I", self.f.read(4))
            dims = struct.unpack("<" + "Q" * nd, self.f.read(8 * nd))
            tt, off = struct.unpack("<IQ", self.f.read(12))
            self.tensors[name] = (dims, tt, off)
            self.order.append(name)
        pos = self.f.tell()
        self.data_off = (pos + self.alignment - 1) // self.alignment * self.alignment
        for name in self.order:
            nb, _ = self.tensor_nbytes(name)
            if self.data_off + self.tensors[name][2] + nb > self.fsize:
                raise ValueError(f"{path}: tensor '{name}' exceeds file size")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self):
        import gc
        gc.collect()  # release any numpy views still pointing into the mmap
        try:
            self.mm.close()
        except BufferError:
            # a view is still referenced (e.g. the caller holds the returned
            # f32 array); ignore it - the OS cleans up when the file object /
            # process is released
            pass
        self.f.close()

    def n_elems(self, name: str) -> int:
        dims = self.tensors[name][0]
        return math.prod(dims) if dims else 1

    def tensor_nbytes(self, name: str):
        dims, tt, _ = self.tensors[name]
        n = math.prod(dims) if dims else 1
        if tt in ELEM_SPEC:
            return n * ELEM_SPEC[tt][1], n
        if tt in BLOCK_SPEC:
            be, bb = BLOCK_SPEC[tt]
            if n % be:
                raise ValueError(f"tensor '{name}': n={n} is not divisible "
                                 f"by block size {be}")
            return (n // be) * bb, n
        raise ValueError(f"tensor '{name}': ggml type {tt} "
                         f"({GGML_TYPE_NAMES.get(tt, '?')}) is not supported")

    def read_f32(self, name: str, pos: int, k: int) -> np.ndarray:
        """Read k elements starting at position pos (must be a multiple of
        the block size) and return a 1D float32 array."""
        dims, tt, off = self.tensors[name]
        base = self.data_off + off
        if tt in ELEM_SPEC:
            dt, esz = ELEM_SPEC[tt]
            return _conv_elem(tt, self.mm, base + pos * esz, k)
        be, bb = BLOCK_SPEC[tt]
        b0, b1 = pos // be, (pos + k) // be
        arr = np.frombuffer(self.mm, dtype=STRUCT_DTYPES[tt], count=b1 - b0,
                            offset=base + b0 * bb)
        return DEQUANT[tt](arr)


# ---------------------------------------------------------------------------
# Comparison + metrics
# ---------------------------------------------------------------------------
def compare_tensor(gref: GGUFFile, gcmp: GGUFFile, name: str,
                   chunk_elems: int) -> dict:
    dims_r, tt_r, _ = gref.tensors[name]
    dims_c, tt_c, _ = gcmp.tensors[name]
    row = {"name": name, "ref_type": GGML_TYPE_NAMES.get(tt_r, str(tt_r)),
           "cmp_type": GGML_TYPE_NAMES.get(tt_c, str(tt_c)),
           "dims": list(dims_r), "n": 0, "rmse": None, "mae": None,
           "max_abs": None, "cosine": None, "snr_db": None,
           "rel_rmse_pct": None, "nonfinite": 0, "error": None}
    if dims_r != dims_c:
        row["error"] = f"dims mismatch: ref={list(dims_r)} cmp={list(dims_c)}"
        return row
    be_r = BLOCK_SPEC[tt_r][0] if tt_r in BLOCK_SPEC else 1
    be_c = BLOCK_SPEC[tt_c][0] if tt_c in BLOCK_SPEC else 1
    step = math.lcm(be_r, be_c)
    n = gref.n_elems(name)
    if tt_c in BLOCK_SPEC and n % be_c:
        row["error"] = f"n={n} is not divisible by {row['cmp_type']} block size {be_c}"
        return row

    N = 0
    sad = ssd = dot = sa2 = sb2 = 0.0
    mad = 0.0
    nf = 0
    pos = 0
    while pos < n:
        k = min(chunk_elems, n - pos)
        k -= k % step
        if k <= 0:
            k = step  # cannot happen: n is divisible by step
        a = gref.read_f32(name, pos, k).astype(np.float64)
        b = gcmp.read_f32(name, pos, k).astype(np.float64)
        df = a - b
        N += k
        sad += float(np.abs(df).sum())
        ssd += float((df * df).sum())
        mad = max(mad, float(np.abs(df).max()))
        dot += float((a * b).sum())
        sa2 += float((a * a).sum())
        sb2 += float((b * b).sum())
        nf += int(np.count_nonzero(~(np.isfinite(a) & np.isfinite(b))))
        pos += k

    rms_ref = math.sqrt(sa2 / N) if N else 0.0
    row.update({
        "n": N,
        "rmse": math.sqrt(ssd / N) if N else None,
        "mae": sad / N if N else None,
        "max_abs": mad,
        "cosine": (dot / math.sqrt(sa2 * sb2)) if sa2 > 0 and sb2 > 0 else None,
        "snr_db": (10.0 * math.log10(sa2 / ssd)) if ssd > 0 and sa2 > 0
                  else (float("-inf") if ssd > 0 else None),
        "rel_rmse_pct": (100.0 * math.sqrt(ssd / N) / rms_ref) if rms_ref > 0 else None,
        "nonfinite": nf,
    })
    row["_sums"] = {"sad": sad, "ssd": ssd, "dot": dot, "sa2": sa2, "sb2": sb2}
    return row


def fmt(v, spec, width):
    if v is None:
        return "n/a".rjust(width)
    if isinstance(v, float) and math.isinf(v):
        return ("inf" if v > 0 else "-inf").rjust(width)
    return (spec % v).rjust(width)


def print_row(r: dict, idx: int, total: int) -> None:
    if r["error"]:
        print(f"[{idx}/{total}] {r['name']:<44} ERROR: {r['error']}", flush=True)
        return
    print(f"[{idx}/{total}] {r['name']:<44} {r['ref_type']:>5}->{r['cmp_type']:<5}"
          f" n={r['n']:>11}"
          f" RMSE={fmt(r['rmse'], '%.3e', 10)}"
          f" MAE={fmt(r['mae'], '%.3e', 10)}"
          f" Max={fmt(r['max_abs'], '%.3e', 10)}"
          f" cos={fmt(r['cosine'], '%.6f', 9)}"
          f" SNR={fmt(r['snr_db'], '%.2f', 8)}"
          f" rRMSE={fmt(r['rel_rmse_pct'], '%.3f', 9)}"
          + (f" NF={r['nonfinite']}" if r['nonfinite'] else ""),
          flush=True)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_markdown(path, args, gref, gcmp, rows, sums, elapsed):
    N = sums["N"]
    lines = [
        "# GGUF quantization error report", "",
        f"- ref: `{gref.path}` (GGUF v{gref.version}, "
        f"alignment {gref.alignment}, {gref.n_tensors} tensors)",
        f"- cmp: `{gcmp.path}` (GGUF v{gcmp.version}, "
        f"alignment {gcmp.alignment}, {gcmp.n_tensors} tensors)",
        f"- tensors compared: {len(rows)} | elapsed: {elapsed:.1f}s | "
        f"chunk: {args.chunk} elems", "",
        "## Summary (weighted)", "",
        "| metric | value |", "|---|---:|",
    ]
    if N:
        rmse = math.sqrt(sums["ssd"] / N)
        mae = sums["sad"] / N
        cos = sums["dot"] / math.sqrt(sums["sa2"] * sums["sb2"]) \
            if sums["sa2"] > 0 and sums["sb2"] > 0 else None
        snr = 10.0 * math.log10(sums["sa2"] / sums["ssd"]) \
            if sums["ssd"] > 0 and sums["sa2"] > 0 else None
        lines += [
            f"| elems | {N} |",
            f"| RMSE | {rmse:.4e} |",
            f"| MAE | {mae:.4e} |",
            f"| MaxAbs | {max((r['max_abs'] for r in rows if not r['error']), default=0.0):.4e} |",
            f"| CosineSim | {cos:.8f} |" if cos is not None else "| CosineSim | n/a |",
            f"| SNR (dB) | {snr:.2f} |" if snr is not None else "| SNR (dB) | inf |",
        ]
    lines += ["", "## Per-tensor details", "",
              "| tensor | ref | cmp | elems | RMSE | MAE | MaxAbs | cos | SNR dB | rRMSE % |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["error"]:
            lines.append(f"| {r['name']} | {r['ref_type']} | {r['cmp_type']} | "
                         f"- | - | - | - | - | - | {r['error']} |")
            continue
        snr = "inf" if r["snr_db"] is not None and math.isinf(r["snr_db"]) \
            else ("n/a" if r["snr_db"] is None else f"{r['snr_db']:.2f}")
        rr = "n/a" if r["rel_rmse_pct"] is None else f"{r['rel_rmse_pct']:.3f}"
        lines.append(
            f"| {r['name']} | {r['ref_type']} | {r['cmp_type']} | {r['n']} "
            f"| {r['rmse']:.4e} | {r['mae']:.4e} | {r['max_abs']:.4e} "
            f"| {r['cosine']:.6f} | {snr} | {rr} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def jsonable(v):
    if v is None:
        return None
    if isinstance(v, float):
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        if math.isnan(v):
            return "nan"
        return v
    return v


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Compare quantization error between 2 GGUF files (CPU, mmap streaming).")
    p.add_argument("--ref", help="reference GGUF file (higher precision, e.g. BF16)")
    p.add_argument("--cmp", help="GGUF file to measure (the quantized one)")
    p.add_argument("--tensors", help="regex to filter tensor names (re.search)")
    p.add_argument("--exclude", help="regex to exclude tensor names")
    p.add_argument("--chunk", type=int, default=1 << 21,
                   help="elements per chunk (default 2097152)")
    p.add_argument("--list", action="store_true",
                   help="print the tensor manifest of the --ref file and exit")
    p.add_argument("--out-md", help="write a markdown report")
    p.add_argument("--out-json", help="write a JSON report")
    args = p.parse_args(argv)

    if args.list:
        if not args.ref:
            p.error("--list requires --ref <file.gguf>")
        g = GGUFFile(args.ref)
        print(f"file   : {g.path} ({g.fsize/2**30:.2f} GiB)")
        print(f"gguf   : v{g.version}, alignment={g.alignment}, "
              f"tensors={g.n_tensors}, kv={g.n_kv}")
        for k, v in g.kv.items():
            if v is not None and (not isinstance(v, str) or len(v) < 80):
                print(f"  kv   : {k} = {v!r}")
        total = 0
        for i, name in enumerate(g.order):
            nb, n = g.tensor_nbytes(name)
            total += nb
            dims, tt, _ = g.tensors[name]
            print(f"[{i:>5}] {name:<52} {GGML_TYPE_NAMES.get(tt, str(tt)):>8} "
                  f"dims={list(dims)} n={n} {nb/2**20:>9.2f} MiB")
        print(f"total tensor data: {total/2**30:.2f} GiB")
        g.close()
        return 0

    if not args.ref or not args.cmp:
        p.error("requires --ref and --cmp (or --list)")

    chunk_elems = max(args.chunk, 256)
    t0 = time.time()
    gref, gcmp = GGUFFile(args.ref), GGUFFile(args.cmp)

    names_ref = set(gref.tensors)
    names_cmp = set(gcmp.tensors)
    common = sorted(names_ref & names_cmp)
    only_ref = sorted(names_ref - names_cmp)
    only_cmp = sorted(names_cmp - names_ref)

    if args.tensors:
        rx = re.compile(args.tensors)
        common = [n for n in common if rx.search(n)]
    if args.exclude:
        rx = re.compile(args.exclude)
        common = [n for n in common if not rx.search(n)]

    print(f"ref: {gref.path} (v{gref.version}, {gref.n_tensors} tensors)")
    print(f"cmp: {gcmp.path} (v{gcmp.version}, {gcmp.n_tensors} tensors)")
    print(f"tensors with same name: {len(names_ref & names_cmp)} | "
          f"only in ref: {len(only_ref)} | only in cmp: {len(only_cmp)}")
    if only_ref:
        print("  ref-only (first 10): " + ", ".join(only_ref[:10]))
    if only_cmp:
        print("  cmp-only (first 10): " + ", ".join(only_cmp[:10]))
    print(f"comparing {len(common)} tensors (chunk={chunk_elems} elems) ...\n")

    rows, ok_rows = [], []
    sums = {"N": 0, "sad": 0.0, "ssd": 0.0, "dot": 0.0, "sa2": 0.0, "sb2": 0.0}
    for i, name in enumerate(common, 1):
        try:
            r = compare_tensor(gref, gcmp, name, chunk_elems)
        except ValueError as e:
            r = {"name": name, "ref_type": "?", "cmp_type": "?", "dims": [],
                 "n": 0, "rmse": None, "mae": None, "max_abs": None,
                 "cosine": None, "snr_db": None, "rel_rmse_pct": None,
                 "nonfinite": 0, "error": str(e)}
        rows.append(r)
        print_row(r, i, len(common))
        if r["error"] is None:
            ok_rows.append(r)
            s = r["_sums"]
            sums["N"] += r["n"]
            for kk in ("sad", "ssd", "dot", "sa2", "sb2"):
                sums[kk] += s[kk]

    elapsed = time.time() - t0
    N = sums["N"]
    print(f"\n=== SUMMARY (weighted, {N} elems, {elapsed:.1f}s) ===")
    if N:
        rmse = math.sqrt(sums["ssd"] / N)
        mae = sums["sad"] / N
        mad = max((r["max_abs"] for r in ok_rows), default=0.0)
        print(f"RMSE    = {rmse:.4e}")
        print(f"MAE     = {mae:.4e}")
        print(f"MaxAbs  = {mad:.4e}")
        if sums["sa2"] > 0 and sums["sb2"] > 0:
            print(f"CosSim  = {sums['dot']/math.sqrt(sums['sa2']*sums['sb2']):.8f}")
        if sums["ssd"] > 0 and sums["sa2"] > 0:
            print(f"SNR     = {10.0*math.log10(sums['sa2']/sums['ssd']):.2f} dB")
        finite = [r for r in ok_rows
                  if r["snr_db"] is not None and math.isfinite(r["snr_db"])]
        for r in sorted(finite, key=lambda x: x["snr_db"])[:10]:
            print(f"  worst: {r['name']:<44} SNR={r['snr_db']:8.2f} dB  "
                  f"RMSE={r['rmse']:.3e}")

    if args.out_md:
        write_markdown(args.out_md, args, gref, gcmp, rows, sums, elapsed)
        print(f"\nwrote: {args.out_md}")
    if args.out_json:
        doc = {
            "ref": {"path": gref.path, "version": gref.version,
                    "alignment": gref.alignment, "n_tensors": gref.n_tensors},
            "cmp": {"path": gcmp.path, "version": gcmp.version,
                    "alignment": gcmp.alignment, "n_tensors": gcmp.n_tensors},
            "args": {k: v for k, v in vars(args).items()},
            "elapsed_s": elapsed,
            "only_in_ref": only_ref[:50], "only_in_cmp": only_cmp[:50],
            "summary": {
                "n_tensors_compared": len(rows),
                "n_elems": N,
                "rmse": jsonable(math.sqrt(sums["ssd"] / N)) if N else None,
                "mae": jsonable(sums["sad"] / N) if N else None,
                "max_abs": jsonable(max((r["max_abs"] for r in ok_rows),
                                        default=None)),
                "cosine": jsonable(sums["dot"] / math.sqrt(sums["sa2"] * sums["sb2"]))
                if sums["sa2"] > 0 and sums["sb2"] > 0 else None,
                "snr_db": jsonable(10.0 * math.log10(sums["sa2"] / sums["ssd"]))
                if sums["ssd"] > 0 and sums["sa2"] > 0 else None,
            },
            "tensors": [{k: jsonable(v) for k, v in r.items() if k != "_sums"}
                        for r in rows],
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=1)
            f.write("\n")
        print(f"wrote: {args.out_json}")

    gref.close()
    gcmp.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
