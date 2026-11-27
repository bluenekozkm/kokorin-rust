#!/usr/bin/env python3
"""DiT golden exporter for kokorin parity tests.

USER-RUN, OFFLINE: never part of the build, tests, or the runtime. Run from
the kokorin checkout with a Python environment that provides torch +
diffusers (the correctness oracle `transformer_qwenimage21.py`).

Two modes:

1. Tiny golden (default) — reconstructs the deterministic non-zero weights
   produced by `kokorin_gguf::testutil::create_dummy_dit_gguf` (same
   salt-fold + bf16-truncation recipe, mirrored here in numpy), runs the
   diffusers `QwenImage21Transformer2DModel` in fp32 on CPU, and writes
   `fixtures/golden/dit_tiny.json`. The Rust test `test_golden_step1_latent`
   reads that fixture and compares `DitModel::forward` (relative L2 ≤ 1e-3).

2. Real step-1 golden — loads the real **GGUF** DiT (`--dit-gguf`, default:
   the BF16 GGUF next to the checkpoint) into the diffusers
   `QwenImage21Transformer2DModel`, replays one oracle forward at step 1
   (`timestep = 1.0`), and writes `fixtures/golden/dit_real_step1.json` for
   `test_golden_real_step1_latent`. The checkpoint directory only ships
   `transformer/config.json` (no `diffusion_pytorch_model.*`), so the GGUF is
   the authoritative weight source; the pipeline is never instantiated (the
   text-encoder shards named in its index are absent too). Text conditioning
   is taken from a real `data/embed_cache.bin` entry when available.

Usage:

    # tiny golden
    python3 \
        tools/dit_golden_export.py

    # real step-1 golden (defaults: BF16 GGUF, config from the checkpoint,
    # 4 blocks so the Rust CPU reference fits in RAM; use --num-blocks 32 on a
    # large machine)
    python3 \
        tools/dit_golden_export.py \
        --checkpoint data/qwen-image-2.1 \
        --dit-gguf data/models/qwen-image-2.1-UC-BF16.gguf \
        --prompt "a red cube on a table"

Outputs live under fixtures/golden/ (gitignored — model output).
"""

from __future__ import annotations

import argparse
import json
import mmap
import struct
import sys
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Deterministic dummy weights — mirror of crates/kokorin-gguf/src/testutil.rs
# (dit_linear_payload / dit_norm_payload / bf16_bits).
# ---------------------------------------------------------------------------

def _salt(name: str) -> int:
    """Folding hash from testutil.rs: acc = acc*31 + byte, seeded with 7 (u32)."""
    acc = 7
    for b in name.encode("utf-8"):
        acc = (acc * 31 + b) & 0xFFFFFFFF
    return acc


def _bf16_truncate(values: np.ndarray) -> np.ndarray:
    """Truncate f32 → bf16 → f32 by dropping the low mantissa bits
    (testutil.rs `bf16_bits`: `value.to_bits() >> 16`)."""
    bits = values.astype(np.float32).view(np.uint32)
    return ((bits >> np.uint32(16)) << np.uint32(16)).view(np.float32).copy()


def _linear_payload(name: str, count: int) -> np.ndarray:
    """flat[i] = ((i + salt) % 10) * 0.01 - 0.05, bf16-truncated (f32 IEEE)."""
    salt = np.uint32(_salt(name))
    idx = np.arange(count, dtype=np.uint32)
    values = (idx + salt) % np.uint32(10)
    values = values.astype(np.float32) * np.float32(0.01) - np.float32(0.05)
    return _bf16_truncate(values)


def _norm_payload(count: int) -> np.ndarray:
    """flat[i] = 1.0 + (i % 5) * 0.1, bf16-truncated."""
    idx = np.arange(count, dtype=np.int64)
    values = np.float32(1.0) + (idx % 5).astype(np.float32) * np.float32(0.1)
    return _bf16_truncate(values)


def tiny_state_dict(num_blocks, hidden_dim, num_heads, intermediate_dim, in_channels):
    """torch-layout `[out, in]` tensors matching the dummy GGUF inventory.

    GGUF stores dims innermost-first; the payload flat order is torch
    row-major `[out, in]` (the inner GGUF dim IS the fast torch dim), so the
    flat payload reshapes directly to `[out, in]`.
    """
    h = hidden_dim
    i = intermediate_dim
    c = in_channels
    head_dim = h // num_heads
    sd: dict[str, torch.Tensor] = {}

    def linear(name: str, out: int, inn: int) -> None:
        sd[name] = torch.from_numpy(_linear_payload(name, out * inn)).reshape(out, inn)

    def norm(name: str, count: int) -> None:
        sd[name] = torch.from_numpy(_norm_payload(count))

    linear("img_in.weight", h, c)
    norm("txt_in.text_norm.weight", h)
    linear("txt_in.in_layer.weight", h, h)
    linear("txt_in.out_layer.weight", h, h)
    linear("time_text_embed.timestep_embedder.linear_1.weight", h, 256)
    linear("time_text_embed.timestep_embedder.linear_2.weight", h, h)
    linear("modulation.1.weight", 4 * h, h)
    linear("norm_out.linear.weight", h, h)
    linear("proj_out.weight", c, h)

    for b in range(num_blocks):
        p = f"transformer_blocks.{b}"
        norm(f"{p}.attn.norm_q.weight", head_dim)
        norm(f"{p}.attn.norm_k.weight", head_dim)
        linear(f"{p}.attn.to_q.weight", h, h)
        linear(f"{p}.attn.to_k.weight", h, h)
        linear(f"{p}.attn.to_v.weight", h, h)
        linear(f"{p}.attn.to_out.0.weight", h, h)
        linear(f"{p}.img_mlp.gate_layer.weight", i, h)
        linear(f"{p}.img_mlp.proj.weight", i, h)
        linear(f"{p}.img_mlp.out.weight", h, i)
    return sd


def build_tiny_model(cfg):
    from diffusers.models.transformers.transformer_qwenimage21 import (
        QwenImage21Transformer2DModel,
    )

    if cfg["intermediate_dim"] % cfg["hidden_dim"] != 0:
        sys.exit(
            "intermediate_dim must be an integer multiple of hidden_dim "
            "(mlp_ratio is an int in the oracle)"
        )
    model = QwenImage21Transformer2DModel(
        patch_size=1,
        in_channels=cfg["in_channels"],
        out_channels=cfg["out_channels"],
        num_layers=cfg["num_blocks"],
        attention_head_dim=cfg["hidden_dim"] // cfg["num_heads"],
        num_attention_heads=cfg["num_heads"],
        context_in_dim=cfg["context_dim"],
        mlp_ratio=cfg["intermediate_dim"] // cfg["hidden_dim"],
        axes_dims_rope=tuple(cfg["axes_dims"]),
        eps=1e-6,
        causal_condition=True,
    )
    sd = tiny_state_dict(
        cfg["num_blocks"],
        cfg["hidden_dim"],
        cfg["num_heads"],
        cfg["intermediate_dim"],
        cfg["in_channels"],
    )
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # pos_embed.freqs are non-persistent buffers; everything else must load.
    unexpected = [k for k in unexpected if not k.startswith("pos_embed")]
    missing = [k for k in missing if not k.startswith("pos_embed")]
    if missing or unexpected:
        sys.exit(f"state_dict mismatch; missing={missing} unexpected={unexpected}")
    model.eval()
    return model


def tiny_inputs(args, cfg):
    vlm_len = args.vlm_len
    hh, ww = args.height // 16 // 2, args.width // 16 // 2
    target_tokens = hh * ww
    if target_tokens % 4 != 0:
        sys.exit("target latent tokens must be a multiple of 4")

    context_dim = cfg["context_dim"]
    in_channels = cfg["in_channels"]

    # Deterministic inputs; the exact values travel inside the fixture, so
    # only Python and the Rust test need to agree — nothing else does.
    n_txt = vlm_len * context_dim
    txt = [float(((i * 7) % 23 - 11) * 0.04) for i in range(n_txt)]
    n_lat = target_tokens * in_channels
    latents = [float(((i * 11) % 17 - 8) * 0.05) for i in range(n_lat)]

    image_pad_mask = [False] * vlm_len + [True] * (target_tokens // 4)
    img_shapes = [(1, hh, ww)]
    return txt, latents, image_pad_mask, img_shapes, target_tokens


def run_tiny(args) -> dict:
    cfg = {
        "num_blocks": args.num_blocks,
        "hidden_dim": args.hidden,
        "num_heads": args.heads,
        "intermediate_dim": args.intermediate,
        "in_channels": args.in_channels,
        "out_channels": args.in_channels,
        "context_dim": args.context_dim or args.hidden,
        "axes_dims": args.axes,
        "timestep": args.timestep,
    }
    head_dim = cfg["hidden_dim"] // cfg["num_heads"]
    if sum(cfg["axes_dims"]) != head_dim:
        sys.exit(f"axes_dims {cfg['axes_dims']} must sum to head_dim {head_dim}")

    txt, latents, image_pad_mask, img_shapes, target_tokens = tiny_inputs(args, cfg)

    model = build_tiny_model(cfg)
    with torch.no_grad():
        out = model(
            hidden_states=torch.tensor(latents, dtype=torch.float32).reshape(
                1, target_tokens, cfg["in_channels"]
            ),
            encoder_hidden_states=torch.tensor(txt, dtype=torch.float32).reshape(
                1, args.vlm_len, cfg["context_dim"]
            ),
            timestep=torch.tensor([cfg["timestep"]], dtype=torch.float32),
            img_shapes=[img_shapes],
            img_mask=torch.tensor([image_pad_mask], dtype=torch.bool),
            encoder_hidden_states_mask=None,
            return_dict=False,
        )[0]
    target_rows = out[0, -target_tokens:, :].contiguous()
    if not torch.isfinite(target_rows).all():
        sys.exit("oracle emitted non-finite values — investigate before exporting")

    fixture = {
        "num_blocks": cfg["num_blocks"],
        "hidden_dim": cfg["hidden_dim"],
        "num_heads": cfg["num_heads"],
        "intermediate_dim": cfg["intermediate_dim"],
        "in_channels": cfg["in_channels"],
        "out_channels": cfg["out_channels"],
        "context_dim": cfg["context_dim"],
        "timestep": cfg["timestep"],
        "axes_dims": cfg["axes_dims"],
        "txt_embeddings": txt,
        "latents": latents,
        "image_pad_mask": image_pad_mask,
        "img_shapes": [list(s) for s in img_shapes],
        "expected_target_output": [float(v) for v in target_rows.flatten()],
    }
    return fixture


# ---------------------------------------------------------------------------
# Minimal GGUF reader (BF16 / F16 / F32 / Q8_0)
#
# The released DiT ships as GGUF only: the local "diffusers checkpoint" has
# `transformer/config.json` but no `diffusion_pytorch_model.*`, so the oracle
# module must be built from config and filled from the GGUF itself.
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value type → fixed byte width (arrays/strings handled apart).
_GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_STRING = 8

# GGML tensor dtype ids we can dequantise.
_GGML_F32 = 0
_GGML_F16 = 1
_GGML_Q8_0 = 8
_GGML_BF16 = 30
_GGML_NAMES = {_GGML_F32: "F32", _GGML_F16: "F16", _GGML_Q8_0: "Q8_0", _GGML_BF16: "BF16"}


def _read_gguf_string(mm: mmap.mmap, off: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<Q", mm, off)
    off += 8
    return mm[off : off + length].decode("utf-8"), off + length


def _skip_gguf_value(mm: mmap.mmap, off: int, vtype: int) -> int:
    if vtype in _GGUF_SCALAR_SIZES:
        return off + _GGUF_SCALAR_SIZES[vtype]
    if vtype == _GGUF_TYPE_STRING:
        return _read_gguf_string(mm, off)[1]
    if vtype == _GGUF_TYPE_ARRAY:
        (elem_type,) = struct.unpack_from("<I", mm, off)
        (count,) = struct.unpack_from("<Q", mm, off + 4)
        off += 12
        for _ in range(count):
            off = _skip_gguf_value(mm, off, elem_type)
        return off
    raise ValueError(f"unsupported GGUF metadata value type {vtype}")


def _dequant_f32(raw: bytes, _n: int) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f4").astype(np.float32)


def _dequant_f16(raw: bytes, _n: int) -> np.ndarray:
    return np.frombuffer(raw, dtype="<f2").astype(np.float32)


def _dequant_bf16(raw: bytes, _n: int) -> np.ndarray:
    bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return bits.view(np.float32)


def _dequant_q8_0(raw: bytes, n_elements: int) -> np.ndarray:
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_elements // 32, 34)
    scale = blocks[:, 0:2].copy().view(dtype="<f2").reshape(-1).astype(np.float32)
    quants = blocks[:, 2:34].view(dtype=np.int8)
    return (quants.astype(np.float32) * scale[:, None]).reshape(-1)


_GGUF_DEQUANT = {
    _GGML_F32: _dequant_f32,
    _GGML_F16: _dequant_f16,
    _GGML_Q8_0: _dequant_q8_0,
    _GGML_BF16: _dequant_bf16,
}


class GgufTensorReader:
    """Reads GGUF tensor metadata and dequantises payloads on demand (mmap).

    Tensors come back float32 in torch layout (`[out, in]`), i.e. GGUF's
    innermost-first dims reversed; the payload flat order already matches torch
    row-major, so the array reshapes directly.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._file = open(self.path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        mm = self._mm

        magic, version = struct.unpack_from("<4sI", mm, 0)
        if magic != GGUF_MAGIC:
            sys.exit(f"{self.path} is not a GGUF file (bad magic)")
        if version != 3:
            sys.exit(f"{self.path}: unsupported GGUF version {version}")
        n_tensors, n_kv = struct.unpack_from("<QQ", mm, 8)
        off = 24

        alignment = GGUF_DEFAULT_ALIGNMENT
        for _ in range(n_kv):
            key, off = _read_gguf_string(mm, off)
            (vtype,) = struct.unpack_from("<I", mm, off)
            off += 4
            if key == "general.alignment" and vtype == 4:
                (value,) = struct.unpack_from("<I", mm, off)
                alignment = max(int(value), GGUF_DEFAULT_ALIGNMENT)
            off = _skip_gguf_value(mm, off, vtype)

        self._infos: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(n_tensors):
            name, off = _read_gguf_string(mm, off)
            (n_dims,) = struct.unpack_from("<I", mm, off)
            off += 4
            dims = struct.unpack_from(f"<{n_dims}Q", mm, off)
            off += 8 * n_dims
            (dtype,) = struct.unpack_from("<I", mm, off)
            off += 4
            (offset,) = struct.unpack_from("<Q", mm, off)
            off += 8
            self._infos[name] = (tuple(reversed(dims)), dtype, offset)

        self._data_start = (off + alignment - 1) // alignment * alignment

    def names(self) -> list[str]:
        return list(self._infos)

    def shape(self, name: str) -> tuple[int, ...]:
        if name not in self._infos:
            sys.exit(f"{self.path}: missing tensor {name}")
        return self._infos[name][0]

    def tensor(self, name: str) -> np.ndarray:
        if name not in self._infos:
            sys.exit(f"{self.path}: missing tensor {name}")
        shape, dtype, offset = self._infos[name]
        n_elements = 1
        for dim in shape:
            n_elements *= dim
        if dtype in (_GGML_F32, _GGML_F16, _GGML_BF16):
            nbytes = n_elements * (4 if dtype == _GGML_F32 else 2)
        elif dtype == _GGML_Q8_0:
            if n_elements % 32:
                sys.exit(f"{name}: Q8_0 payload is not a multiple of 32 elements")
            nbytes = (n_elements // 32) * 34
        else:
            sys.exit(
                f"{name}: unsupported GGML dtype {dtype} "
                f"({_GGML_NAMES.get(dtype, 'unknown')}); re-export as BF16 or Q8_0"
            )
        start = self._data_start + offset
        raw = self._mm[start : start + nbytes]
        return _GGUF_DEQUANT[dtype](raw, n_elements).reshape(shape)

    def close(self) -> None:
        self._mm.close()
        self._file.close()


# ---------------------------------------------------------------------------
# Real GGUF mode
# ---------------------------------------------------------------------------

_REFERENCE_CONFIG = {
    "patch_size": 1,
    "in_channels": 64,
    "out_channels": 64,
    "num_layers": 32,
    "attention_head_dim": 128,
    "num_attention_heads": 32,
    "context_in_dim": 4096,
    "mlp_ratio": 3,
    "axes_dims_rope": [16, 56, 56],
    "eps": 1e-6,
    "causal_condition": True,
}


def resolve_gguf_path(args) -> Path:
    candidates: list[Path] = []
    if args.dit_gguf:
        path = Path(args.dit_gguf)
        if not path.exists():
            sys.exit(f"--dit-gguf {path} does not exist")
        return path
    if args.checkpoint:
        ckpt = Path(args.checkpoint)
        candidates += sorted(ckpt.glob("*.gguf")) + sorted(ckpt.glob("transformer/*.gguf"))
    candidates += [
        Path("data/models/qwen-image-2.1-UC-BF16.gguf"),
        Path("data/qwen-image-2.1/qwen-image-2.1-UC-BF16.gguf"),
        Path("data/models/qwen-image-2.1-UC-Q8_0.gguf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    sys.exit(
        "no DiT GGUF found — pass --dit-gguf /path/to/qwen-image-2.1-UC-BF16.gguf "
        "(the checkpoint folder has no transformer weights, only config.json)"
    )


def load_transformer_config(args) -> dict:
    config = dict(_REFERENCE_CONFIG)
    if args.checkpoint:
        path = Path(args.checkpoint) / "transformer" / "config.json"
        if path.exists():
            stored = json.loads(path.read_text())
            for key in config:
                if key in stored:
                    config[key] = stored[key]
        else:
            print(f"[real] warning: {path} absent, using the reference config")
    return config


def load_cached_embeddings(cache_path: Path, prompt: str | None, context_dim: int):
    """Picks a text-only `EmbedCacheV3` entry (real Qwen3-VL joint embeddings).

    Entries carrying vision tokens are skipped: reproducing their condition
    image shapes needs the reference images, which the cache does not store.
    """
    if not cache_path.exists():
        return None
    entries = json.loads(cache_path.read_text()).get("entries", {})
    best = None
    for key, entry in entries.items():
        embeds = entry.get("embeds") or []
        if not embeds or len(embeds) % context_dim:
            continue
        if any(bool(v) for v in entry.get("image_pad_mask") or []):
            continue
        if prompt and prompt in key:
            return key, embeds, entry.get("attention_mask")
        if best is None or len(embeds) > len(best[1]):
            best = (key, embeds, entry.get("attention_mask"))
    return best


def run_real(args) -> dict:
    from diffusers.models.transformers.transformer_qwenimage21 import (
        QwenImage21Transformer2DModel,
    )

    gguf_path = resolve_gguf_path(args)
    config = load_transformer_config(args)
    num_blocks = args.num_blocks
    if num_blocks > config["num_layers"]:
        sys.exit(f"--num-blocks {num_blocks} exceeds the checkpoint's {config['num_layers']} layers")

    hidden_dim = config["num_attention_heads"] * config["attention_head_dim"]
    context_dim = config["context_in_dim"]
    in_channels = config["in_channels"]
    out_channels = config["out_channels"] or in_channels

    reader = GgufTensorReader(gguf_path)
    if "BF16" not in gguf_path.name.upper():
        print(
            f"[real] warning: {gguf_path.name} is not the BF16 DiT GGUF; the Rust "
            "golden test loads the BF16 file, so quantised weights will not match"
        )
    if reader.shape("txt_in.in_layer.weight") != (hidden_dim, context_dim):
        sys.exit(
            f"{gguf_path}: txt_in.in_layer is {reader.shape('txt_in.in_layer.weight')}, "
            f"expected {(hidden_dim, context_dim)} — wrong checkpoint or GGUF"
        )

    print(
        f"[real] {gguf_path} — {num_blocks}/{config['num_layers']} blocks, "
        f"hidden {hidden_dim}, heads {config['num_attention_heads']}"
    )
    model = QwenImage21Transformer2DModel(
        patch_size=config["patch_size"],
        in_channels=in_channels,
        out_channels=out_channels,
        num_layers=num_blocks,
        attention_head_dim=config["attention_head_dim"],
        num_attention_heads=config["num_attention_heads"],
        context_in_dim=context_dim,
        mlp_ratio=config["mlp_ratio"],
        axes_dims_rope=tuple(config["axes_dims_rope"]),
        eps=config["eps"],
        causal_condition=config["causal_condition"],
    )

    # `assign=True` swaps in the dequantised tensors instead of copying them,
    # so the full-depth 28 GB fp32 model is never resident unless requested.
    state: dict[str, torch.Tensor] = {}
    for name in reader.names():
        if name.startswith("transformer_blocks."):
            if int(name.split(".")[1]) >= num_blocks:
                continue
        state[name] = torch.from_numpy(reader.tensor(name))
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    state.clear()
    reader.close()
    missing = [k for k in missing if not k.startswith("pos_embed")]
    unexpected = [k for k in unexpected if not k.startswith("pos_embed")]
    if missing or unexpected:
        sys.exit(f"GGUF/state_dict mismatch; missing={missing} unexpected={unexpected}")
    model.eval()

    # Step-1 inputs: 2x2-patch latent grid, T/4 target slots, one image block.
    hh, ww = args.height // 16, args.width // 16
    target_tokens = hh * ww
    if target_tokens % 4 or target_tokens == 0:
        sys.exit(f"{args.height}x{args.width} does not yield a 2x2-patch latent grid")

    cached = load_cached_embeddings(Path(args.embeds_cache), args.prompt, context_dim)
    if cached is None:
        print(
            f"[real] warning: no text-only entry in {args.embeds_cache}; "
            "using synthetic text embeddings"
        )
        vlm_len = 8
        txt = [float(((i * 7) % 23 - 11) * 0.04) for i in range(vlm_len * context_dim)]
        txt_attention_mask = [True] * vlm_len
        embeds_source = "synthetic"
    else:
        key, txt, attention_mask = cached
        vlm_len = len(txt) // context_dim
        txt_attention_mask = (
            [bool(v) for v in attention_mask]
            if attention_mask is not None and len(attention_mask) == vlm_len
            else [True] * vlm_len
        )
        embeds_source = key
        print(f"[real] text conditioning: EmbedCacheV3 entry {key} ({vlm_len} tokens)")

    rng = np.random.default_rng(args.seed)
    latents = rng.standard_normal((target_tokens, in_channels), dtype=np.float32)
    image_pad_mask = [False] * vlm_len + [True] * (target_tokens // 4)
    img_shapes = [(1, hh, ww)]

    device = torch.device(args.device)
    model.to(device)
    with torch.no_grad():
        out = model(
            hidden_states=torch.from_numpy(latents)
            .reshape(1, target_tokens, in_channels)
            .to(device),
            encoder_hidden_states=torch.tensor(txt, dtype=torch.float32)
            .reshape(1, vlm_len, context_dim)
            .to(device),
            timestep=torch.tensor([args.timestep], dtype=torch.float32, device=device),
            img_shapes=[img_shapes],
            img_mask=torch.tensor([image_pad_mask], dtype=torch.bool, device=device),
            encoder_hidden_states_mask=torch.tensor(
                [txt_attention_mask], dtype=torch.bool, device=device
            ),
            return_dict=False,
        )[0]
    target_rows = out[0, -target_tokens:, :].float().cpu()
    if not torch.isfinite(target_rows).all():
        sys.exit("oracle emitted non-finite values — investigate before exporting")

    fixture = {
        "source": {
            "gguf": str(gguf_path),
            "blocks": f"{num_blocks}/{config['num_layers']}",
            "text_embeddings": embeds_source,
            "height": args.height,
            "width": args.width,
            "seed": args.seed,
        },
        "num_blocks": num_blocks,
        "hidden_dim": hidden_dim,
        "num_heads": config["num_attention_heads"],
        "intermediate_dim": hidden_dim * config["mlp_ratio"],
        "in_channels": in_channels,
        "out_channels": out_channels,
        "context_dim": context_dim,
        "timestep": args.timestep,
        "axes_dims": list(config["axes_dims_rope"]),
        "txt_embeddings": [float(v) for v in txt],
        "latents": [float(v) for v in latents.flatten()],
        "image_pad_mask": image_pad_mask,
        "txt_attention_mask": txt_attention_mask,
        "img_shapes": [list(s) for s in img_shapes],
        "expected_target_output": [float(v) for v in target_rows.flatten()],
    }
    return fixture


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    # Tiny mode (synthetic weights mirrored from create_dummy_dit_gguf).
    ap.add_argument("--num-blocks", type=int, default=None,
                    help="blocks to run: default 2 for the tiny golden, 4 for the real GGUF "
                         "(the Rust CPU reference loads every block into RAM; pass 32 on a big box)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--intermediate", type=int, default=128)
    ap.add_argument("--in-channels", type=int, default=64)
    ap.add_argument("--context-dim", type=int, default=None,
                    help="defaults to --hidden (dummy GGUF layout)")
    ap.add_argument("--axes", type=int, nargs=3, default=[4, 14, 14],
                    help="rope axis dims; must sum to hidden/heads")
    ap.add_argument("--timestep", type=float, default=None,
                    help="oracle-scaled timestep (scheduler t / 1000); "
                         "default 0.25 tiny / 1.0 real (step 1 of 4)")
    ap.add_argument("--vlm-len", type=int, default=3)
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--width", type=int, default=64)
    # Real GGUF mode.
    ap.add_argument("--checkpoint", type=str, default=None,
                    help="Qwen-Image-2.1 folder holding transformer/config.json (no weights needed)")
    ap.add_argument("--dit-gguf", type=str, default=None,
                    help="DiT GGUF (BF16/Q8_0); default: derived from --checkpoint or data/models")
    ap.add_argument("--embeds-cache", type=str, default="data/embed_cache.bin",
                    help="EmbedCacheV3 JSON used for real text conditioning (falls back to synthetic)")
    ap.add_argument("--prompt", type=str, default="a red cube on a white table")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", type=str, default="cpu",
                    help="cpu (default, ring-safe) or cuda")
    ap.add_argument("-o", "--out", type=Path, default=None)
    args = ap.parse_args()

    real_mode = args.checkpoint is not None or args.dit_gguf is not None
    if args.num_blocks is None:
        args.num_blocks = 4 if real_mode else 2
    if args.timestep is None:
        args.timestep = 1.0 if real_mode else 0.25
    if real_mode:
        # Real mode reads the latent-token grid from the pixel size; the tiny
        # defaults (64 px) would give a 4x4 grid, so default to 256x256.
        if args.height == 64 and args.width == 64:
            args.height = args.width = 256
        fixture = run_real(args)
        out = args.out or Path("fixtures/golden/dit_real_step1.json")
    else:
        fixture = run_tiny(args)
        out = args.out or Path("fixtures/golden/dit_tiny.json")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture))
    print(
        f"wrote {out} — {len(fixture['expected_target_output'])} target values "
        f"({fixture['num_blocks']} blocks, hidden {fixture['hidden_dim']}, "
        f"t={fixture['timestep']})"
    )
    if real_mode:
        print(
            "verify with:\n"
            "  cargo test --release -p kokorin-dit test_golden_real_step1_latent -- --ignored --nocapture"
        )


if __name__ == "__main__":
    main()
