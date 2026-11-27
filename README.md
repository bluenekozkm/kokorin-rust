<p align="center">
  <img src="docs/assets/banner.png" alt="kokorin — a standalone Rust inference runtime for Qwen-Image-2.1">
</p>

# kokorin

A standalone Rust inference runtime for **Qwen-Image-2.1** — text-to-image,
reference-image editing (1..10 refs), and per-step previews — built for deep
memory control: model streaming from disk, a hard host-RAM budget, and
explicit residency modes. It targets AMD ROCm/HIP (RDNA4 `gfx1201`).

# Disclaimer

This project is in an early stage of development: expect bugs, unimpressive
performance, and limited features. My honest advice — if you just want to
generate images, keep using ComfyUI. Kokorin is for you if you are curious,
like trying new things, or simply don't want to set up a bulky Python
environment.

# Quick Start

## 0. Requirements

- An AMD GPU with a `gfx1201`-class target or newer (Radeon RX 90-series).
- [Rust](https://rustup.rs) installed.
- ROCm installed (the build compiles the HIP kernels with `hipcc`).
- Only tested on Linux — Windows is untested, so you're on your own there.

## 1. Download your favorite Qwen model

Grab the official weights from Qwen or any provider you like — BF16
safetensors are recommended. You need three pieces:

- DiT: `Qwen-Image-2.1` transformer weights
- Text encoder: `Qwen3-VL-8B` weights (safetensors or ready-made GGUF with
  its `mmproj` file)
- VAE: `qwen_image_2.1_vae_bf16.safetensors`

```sh
huggingface-cli download <repo-id> --local-dir models/
```

## 2. Quantize the model

Run the quantizer on the downloaded weights — Q8 or Q4 are good starting
points:

```sh
# DiT → GGUF (q8_0, q6_k, q4_k, ...):
python3 tools/convert_and_quantize.py \
    --input models/qwen-image-2.1-bf16.safetensors \
    --output models/qwen-image-2.1-q4_k.gguf \
    --quant q4_k

# Text encoder → GGUF (auto-splits into the LM file + mmproj file):
python3 tools/convert_and_quantize.py \
    --input models/qwen3vl_8b_bf16.safetensors \
    --output models/qwen3vl_8b_q8_0.gguf \
    --quant q8_0 \
    --critical-dtype bf16
```

Note: the quantizer is still thin and doesn't cover every format yet. If you
run into a missing one, a PR with your contribution is very welcome — thank
you (♡ˊ͈ ꒳ ˋ͈).

## 3. Configure

```sh
cp config.example.toml config.toml   # then edit the paths
```

`config.toml` is gitignored — point every path at your own weight files.

## Enjoy

### Playground (web)

```sh
cd web && npm install && npm run build && cd ..   # build the SPA once
cargo run --release -- serve                      # start the server
```

Open <http://127.0.0.1:7860> — local-only by design, the server binds
`127.0.0.1` and never leaves the machine. Without `web/dist` the server
starts API-only (a warning tells you so). For UI development, `npm run dev`
in `web/` proxies to the running server.

### CLI

```sh
cargo build --release

# Text-to-image:
./target/release/kokorin all \
    --prompt "a red panda eating a bowl of pho, cinematic lighting" \
    --steps 40 --seed 123 --width 1216 --height 832 \
    --output pho.png

# Reference-image editing (1..10 refs, order-sensitive):
./target/release/kokorin all \
    --prompt "put a straw hat on the person" \
    --ref photo1.png photo2.png \
    --steps 40 --seed 42 \
    --output edit.png

# LoRA on top:
./target/release/kokorin all \
    --prompt "..." --lora models/pose_lora.gguf:0.8 \
    --output lora.png
```

Every image is also kept in the runtime store (`data/`), so past jobs can be
re-opened from the playground.

## License

- **Code / runtime: Apache-2.0** (see [`LICENSE`](./LICENSE)).
- **Model weights are separate:** Qwen-Image-2.1 and Qwen3-VL weights are
  under the **Qwen Research License** — local use only. Kokorin neither
  ships, downloads, nor redistributes them; users provide their own files,
  and golden test fixtures (model output) stay local-only.
