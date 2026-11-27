#!/usr/bin/env bash
# hipblaslt_probe.sh — build + run the hipBLASLt GEMM ceiling probe.
# Run manually by the USER; offline tool, never part of
# `cargo build`/`cargo test`. It gates on free VRAM like
# tools/gpu_bench.sh and writes a markdown table of measured throughputs.
#
# Usage (repo root):
#   tools/hipblaslt_probe.sh                 # build + run, artifacts in outputs/hipblaslt/<ts>/
#   OUT=/tmp/probe tools/hipblaslt_probe.sh  # explicit artifact dir
#   SKIP_VRAM_GATE=1 tools/hipblaslt_probe.sh
#   ARCH=gfx1200 tools/hipblaslt_probe.sh    # override offload arch
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

OUT="${OUT:-$REPO/outputs/hipblaslt/$(date +%Y%m%d-%H%M%S)}"
ARCH="${ARCH:-gfx1201}"
MIN_FREE_GIB="${MIN_FREE_GIB:-2}"
SKIP_VRAM_GATE="${SKIP_VRAM_GATE:-0}"
mkdir -p "$OUT"

log() { printf '\n=== %s ===\n' "$1"; }

vram_bytes() {
  rocm-smi --showmeminfo vram 2>/dev/null | tr -d ':' | awk '
    /VRAM Total Memory/ { t = $NF }
    /VRAM Total Used/  { u = $NF }
    END { print u, t }'
}

if [ "$SKIP_VRAM_GATE" != "1" ]; then
  read -r used total < <(vram_bytes)
  if [ -z "${used:-}" ] || [ -z "${total:-}" ]; then
    echo "hipblaslt_probe: cannot read VRAM via rocm-smi; abort (SKIP_VRAM_GATE=1)" >&2
    exit 1
  fi
  free_gib=$(( (total - used) / 1024 / 1024 / 1024 ))
  if [ "$free_gib" -lt "$MIN_FREE_GIB" ]; then
    echo "hipblaslt_probe: only ${free_gib} GiB VRAM free; need ${MIN_FREE_GIB} GiB." >&2
    rocm-smi --showpids 2>/dev/null | grep -iE 'render|kokorin|Xorg|gnome' | head -6 >&2
    exit 1
  fi
  echo "hipblaslt_probe: ${free_gib} GiB VRAM free — gate passed."
fi

log "toolchain"
hipcc --version 2>&1 | tail -2
rpm -q hipblaslt rocm-hipblaslt rocwmma-devel 2>/dev/null | head -4
printf 'libhipblaslt: '
ldconfig -p | grep -m1 'libhipblaslt.so ' || echo "not in ldconfig"

log "build"
hipcc -O3 --offload-arch="$ARCH" -o "$OUT/hipblaslt_probe" \
  tools/hipblaslt_probe.cpp -lhipblaslt -lamdhip64 2>&1 | tail -20
[ -x "$OUT/hipblaslt_probe" ] || { echo "build failed" >&2; exit 1; }

log "entry points present in libhipblaslt"
nm -D "$(ldconfig -p | awk '/libhipblaslt\.so$/{print $NF; exit}')" 2>/dev/null |
  grep -E 'hipblasLtCreate|hipblasLtMatmul$|hipblasLtMatmulAlgoGetHeuristic' |
  awk '{print $3}' | sort -u

log "run"
"$OUT/hipblaslt_probe" 2>&1 | tee "$OUT/probe.md"

log "summary"
grep -E 'band127|causal extrapolation|byte-identical' "$OUT/probe.md" || true
echo "Artifacts: $OUT"
