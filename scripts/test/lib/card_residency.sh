#!/bin/bash
# card_residency.sh GPU: the model residency a fresh install picks for card GPU of this host, as `export` lines for
# the real-engine harness stack (docker/test/compose.real-engine.yml) to `eval`.
#
# The same rule as the installer (setup-openprocessor.sh resolve_footprint and footprint_env_lines): the free VRAM of
# the engine's card is memory.total - memory.used from nvidia-smi, `footprint_auto` picks the footprint from it and
# the host's memory, and the footprint's lines give OP_MODEL_PRELOAD (the models the engine loads at start) and
# OP_MODEL_ON_DEMAND (the others load when a client calls them). A `standard` card prints nothing: the overlay's
# default list stands. On the 12 GB RTX 3080 Ti that is the `small` footprint and its short preload, which is what
# a 12 GB install runs (issue #510), never a hand-picked list.
#
# What it copies from an install is only that: OP_MODEL_PRELOAD and OP_MODEL_ON_DEMAND. The model configs and
# engines of the stack's card are the profile's view of the test repository (round_build.sh, _card_models), and
# the engine's own sizes are the overlay's (compose.real-engine.yml).
#
# OP_NVIDIA_SMI names the nvidia-smi to run (tests); OP_HOST_MEM_MB overrides the host's memory (host_sizing.sh).
set -euo pipefail

if [[ $# -ne 1 || ! $1 =~ ^[0-9]+$ ]]; then
    echo "usage: ${0##*/} GPU_INDEX" >&2
    exit 2
fi
root="$(cd "${BASH_SOURCE[0]%/*}/../../.." && pwd)"
# shellcheck source=../../lib/host_sizing.sh
source "$root/scripts/lib/host_sizing.sh"

read -r total used < <("${OP_NVIDIA_SMI:-nvidia-smi}" --query-gpu=memory.total,memory.used \
    --format=csv,noheader,nounits -i "$1" | tr -d ' ' | tr ',' ' ')
[[ $total =~ ^[0-9]+$ && $used =~ ^[0-9]+$ ]] || {
    echo "card_residency: nvidia-smi gave no memory figures for GPU $1" >&2
    exit 1
}
free=$((total - used))
ram="$(host_memory_mb)"
footprint="$(footprint_auto "$ram" "$free")" || {
    echo "card_residency: no footprint fits GPU $1 (${free} MiB free) on a host with ${ram} MiB" >&2
    exit 1
}
echo "# footprint ${footprint}: GPU $1 has ${free} MiB free" >&2
footprint_env_lines "$footprint" "$((free / 1024))" | while IFS='=' read -r key value; do
    case "$key" in
        OP_MODEL_PRELOAD | OP_MODEL_ON_DEMAND) printf 'export %s=%q\n' "$key" "$value" ;;
    esac
done
