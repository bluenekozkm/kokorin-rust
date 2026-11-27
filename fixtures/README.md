# fixtures/

Two kinds of fixtures live here with different git policies:

- **Synthetic unit fixtures** (committed): tiny self-generated tensors and
  config samples produced by checked-in generator code. NOT model output.
  Used by CPU unit tests.
- **Golden parity fixtures** (GITIGNORED under `fixtures/golden/`):
  embeds/latents/images produced by models. These are model output →
  local-only, never committed (license: Qwen Research, local use only).
  Generated only from synthetic inputs; never from real user data.

Export tooling (offline, user-run, Python) lives in `tools/`:
`export_golden_embeds.py` (text-encoder embeds), `dit_golden_export.py`
(DiT latents), and `export_gguf_manifest.py` (GGUF tensor manifests).
