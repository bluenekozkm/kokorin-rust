#!/usr/bin/env bash
# gpu_bench.sh — automated bounded GPU bench + timing probe runner.
#
# Run manually by the USER while nothing else holds the GPU; every dispatch
# here goes through the guarded band paths and must stay bounded (this script
# adds no GPU work of its own). It gates on free VRAM, runs the CPU gates, the
# release GPU microbenches, one KOKORIN_TIMING denoise probe at the reference
# class, and samples VRAM/fdinfo/engine usage during the probe.
#
# Usage (repo root):
#   tools/gpu_bench.sh                         # 832x1216, 8 steps
#   H=512 W=1024 STEPS=8 tools/gpu_bench.sh    # override geometry
#   SKIP_VRAM_GATE=1 tools/gpu_bench.sh        # run anyway (not recommended)
#   SKIP_HIPBLASLT=1 tools/gpu_bench.sh        # skip the hipBLASLt ceiling probe
#   PROMPT="..." SEED=42 tools/gpu_bench.sh
#
# Artifacts: outputs/bench/<timestamp>/ (logs, fdinfo, rocm-smi samples).
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

PROMPT="${PROMPT:-1girl, solo, anime, white hair, red eyes, white dress, low angle}"
H="${H:-832}"
W="${W:-1216}"
STEPS="${STEPS:-8}"
SEED="${SEED:-42}"
MIN_FREE_GIB="${MIN_FREE_GIB:-6}"
SKIP_VRAM_GATE="${SKIP_VRAM_GATE:-0}"
BIN="$REPO/target/release/kokorin"
RUN="$(date +%Y%m%d-%H%M%S)"
OUT="$REPO/outputs/bench/$RUN"
mkdir -p "$OUT"

log() { printf '\n=== %s ===\n' "$1"; }

# ---------------------------------------------------------------- VRAM gate
vram_bytes() { # "<used> <total>" in bytes
  rocm-smi --showmeminfo vram 2>/dev/null | tr -d ':' | awk '
    /VRAM Total Memory/ { t = $NF }
    /VRAM Total Used/  { u = $NF }
    END { print u, t }'
}

if [ "$SKIP_VRAM_GATE" != "1" ]; then
  read -r used total < <(vram_bytes)
  if [ -z "${used:-}" ] || [ -z "${total:-}" ]; then
    echo "gpu_bench: cannot read VRAM via rocm-smi; abort (SKIP_VRAM_GATE=1 to override)" >&2
    exit 1
  fi
  free_gib=$(( (total - used) / 1024 / 1024 / 1024 ))
  if [ "$free_gib" -lt "$MIN_FREE_GIB" ]; then
    echo "gpu_bench: only ${free_gib} GiB VRAM free; need ${MIN_FREE_GIB} GiB." >&2
    echo "Holders:" >&2
    rocm-smi --showpids 2>/dev/null | grep -iE 'render|kokorin|Xorg|gnome|[0-9]+MB' | head -10 >&2 || \
      lsof /dev/dri/renderD* 2>/dev/null | head -10 >&2
    echo "Stop the holders (e.g. a warm kokorin server) or set SKIP_VRAM_GATE=1." >&2
    exit 1
  fi
  echo "gpu_bench: ${free_gib} GiB VRAM free — gate passed."
fi

# ---------------------------------------------------------------- probe + samplers
log "Denoise probe ${H}x${W} steps=$STEPS seed=$SEED (KOKORIN_TIMING=1)"
KOKORIN_TIMING=1 "$BIN" all \
  --prompt "$PROMPT" --height "$H" --width "$W" --steps "$STEPS" --seed "$SEED" \
  --output "$OUT/probe_${H}x${W}.png" > "$OUT/probe.log" 2>&1 &
PROBE_PID=$!

# Sampler: rocm-smi VRAM/use + engine pids + per-fd amdgpu fdinfo (vram_mem/gtt_mem)
(
  while kill -0 "$PROBE_PID" 2>/dev/null; do
    rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'Used|Total Memory' >> "$OUT/rocm_vram.log"
    rocm-smi --showuse 2>/dev/null | grep -E 'GPU use' >> "$OUT/rocm_use.log"
    for fd in /proc/"$PROBE_PID"/fd/*; do
      tgt="$(readlink "$fd" 2>/dev/null)" || continue
      case "$tgt" in */renderD*)
        cat "/proc/$PROBE_PID/fdinfo/${fd##*/}" >> "$OUT/fdinfo.log" 2>/dev/null ;;
      esac
    done
    sleep 2
  done
) &
SAMPLER_PID=$!

wait "$PROBE_PID"
PROBE_RC=$?
kill "$SAMPLER_PID" 2>/dev/null

grep -E '^\[Timing\]|^\[VRAM\]|^\[Denoise\] Step .*(completed|enabled)' "$OUT/probe.log" | head -40
if ! grep -q 'gtt_mem\|vram_mem' "$OUT/fdinfo.log" 2>/dev/null; then
  echo "note: kernel fdinfo lacks vram_mem/gtt_mem (older amdgpu KMD) — rocm_vram.log is the fallback"
fi
[ "$PROBE_RC" -ne 0 ] && { echo "probe FAILED rc=$PROBE_RC — see $OUT/probe.log" >&2; }

# ---------------------------------------------------------------- CLI tests (GPU now idle)
log "CLI runner tests (release, serial)"
cargo test --release -p kokorin-cli -- --test-threads=1 2>&1 | \
  grep -E 'test result|FAILED' | tee "$OUT/cli_tests.log"

# ---------------------------------------------------------------- hipBLASLt ceiling
if [ "${SKIP_HIPBLASLT:-0}" != "1" ]; then
  log "hipBLASLt ceiling probe (offline tool, tools/hipblaslt_probe.sh)"
  OUT="$OUT" tools/hipblaslt_probe.sh 2>&1 | tee "$OUT/hipblaslt.log"
else
  log "hipBLASLt probe skipped (SKIP_HIPBLASLT=1)"
fi

# ---------------------------------------------------------------- summary
log "summary"
grep -E '^\[Timing\] step (1|2|8)/?' "$OUT/probe.log" 2>/dev/null | head -3
tail -1 "$OUT/probe.log" 2>/dev/null | head -c 300; echo
echo "Artifacts: $OUT"
