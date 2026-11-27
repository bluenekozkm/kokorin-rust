# AGENTS.md — kokorin

Kokorin is a standalone Rust inference runtime for **Qwen-Image-2.1** —
text-to-image, reference-image editing (1..10 references), and per-step
previews. It is a pure cargo workspace targeting AMD ROCm/HIP
(RDNA4 `gfx1201`): inference crates live in `crates/`, the React
playground in `web/`, and offline user-run weight tools in `tools/`.

Project overview, build instructions, and the weights policy live in
[README.md](./README.md).
