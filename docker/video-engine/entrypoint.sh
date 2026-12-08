#!/usr/bin/env bash
# =============================================================================
# Entrypoint of the OpenProcessor video engine image.
#
# Turns the three failures that look alike into loud start-up checks:
#   1. a poisoned GStreamer registry  ("Failed to create element nvstreammux")
#   2. no GPU passed through          (the same message, another cause)
#   3. a missing TensorRT engine      (a multi-minute build that reads as a hang)
#
# The binary reads flags only; this script maps the environment to them:
#   OP_VIDEO_ENGINE_SLOTS (16)  OP_VIDEO_ENGINE_FRESH_SLOTS (2)  OP_VIDEO_DETECTOR_PRECISION (fp16)
# and the image's fixed paths (VE_* in the Dockerfile).
#
# Modes: `serve` (default), `build-engines`, or any other command, run as given.
# =============================================================================
set -euo pipefail

log() { printf '[video-engine] %s\n' "$*" >&2; }
die() {
    printf '[video-engine] FATAL: %s\n' "$*" >&2
    exit 1
}

mode="${1:-serve}"
case "$mode" in
    serve | build-engines) shift || true ;;
    *) exec "$@" ;;
esac

slots="${OP_VIDEO_ENGINE_SLOTS:-16}"
fresh_slots="${OP_VIDEO_ENGINE_FRESH_SLOTS:-2}"
precision="${OP_VIDEO_DETECTOR_PRECISION:-fp16}"
[[ "$slots" =~ ^[0-9]+$ && "$slots" -ge 1 ]] || die "OP_VIDEO_ENGINE_SLOTS must be a whole number of at least 1, got '$slots'"
[[ "$fresh_slots" =~ ^[0-9]+$ && "$fresh_slots" -le "$slots" ]] || die "OP_VIDEO_ENGINE_FRESH_SLOTS must be a whole number not above the slots ($slots), got '$fresh_slots'"
[[ "$precision" == fp16 || "$precision" == int8 ]] || die "OP_VIDEO_DETECTOR_PRECISION must be fp16 or int8, got '$precision'"

# -----------------------------------------------------------------------------
# 1. A fresh plugin registry, scanned now with the GPU present.
#
# A plugin that fails to load is written to the registry as blacklisted and never retried, so a
# registry written during a build (no libcuda) would lose every NVIDIA element for good. The image
# never walks the registry at build time; this removes any cache anyway, then the check below
# builds it with the GPU. https://gstreamer.freedesktop.org/documentation/gstreamer/gstregistry.html
# -----------------------------------------------------------------------------
: "${GST_REGISTRY:?GST_REGISTRY is set by the image}"
mkdir -p "$(dirname "$GST_REGISTRY")"
rm -f "$GST_REGISTRY"

# -----------------------------------------------------------------------------
# 2. Exactly one GPU. The configs use gpu-id 0, true only when one card is passed through.
# -----------------------------------------------------------------------------
command -v nvidia-smi > /dev/null 2>&1 || die "nvidia-smi not found: the NVIDIA container runtime is not active"
gpu_count="$(nvidia-smi -L 2> /dev/null | grep -c '^GPU' || true)"
[[ "$gpu_count" == 1 ]] || die "$gpu_count GPUs visible, expected exactly 1 (set VIDEO_ENGINE_<n>_GPU_ID to one card)"
gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
compute_cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')"
[[ -n "$gpu_name" && -n "$compute_cap" ]] || die "nvidia-smi did not report the card's name and compute capability"
log "gpu: $gpu_name (sm$compute_cap)"

# -----------------------------------------------------------------------------
# 3. The engine key. A TensorRT plan is bound to the TensorRT and CUDA versions, the compute
# capability and the card (two sm_86 cards of different memory size build different plans), and
# to the batch, the precision and the models. The manifest's hash stands for the models: it holds
# each file's sha256 and input size, so a new model or another input size is another key.
# -----------------------------------------------------------------------------
trt_version="$(dpkg-query -W -f='${Version}' libnvinfer10 2> /dev/null | cut -d- -f1 || true)"
cuda_version="$(printf '%s' "${CUDA_VERSION:-}" | grep -oE '^[0-9]+\.[0-9]+' || true)"
[[ -n "$trt_version" ]] || die "cannot read the TensorRT version (libnvinfer10 is not installed)"
[[ -n "$cuda_version" ]] || die "cannot read the CUDA version (CUDA_VERSION is unset)"
manifest="$VE_MODELS_DIR/manifest.json"
[[ -s "$manifest" ]] || die "model manifest missing: $manifest (mount pytorch_models/video there)"
manifest_hash="$(sha256sum "$manifest" | cut -c1-12)"
gpu_slug="$(printf '%s' "$gpu_name" | tr '[:upper:] ' '[:lower:]-' | tr -cd 'a-z0-9-')"
engine_key="trt${trt_version}-cuda${cuda_version}-sm${compute_cap}-${gpu_slug}-b${slots}-${precision}-m${manifest_hash}"
engine_dir="$VE_ENGINES_ROOT/$engine_key"
mkdir -p "$engine_dir" || die "cannot create $engine_dir (is the engines volume writable by uid $(id -u)?)"
[[ -w "$engine_dir" ]] || die "$engine_dir is not writable by uid $(id -u)"
log "engine key: $engine_key"

# -----------------------------------------------------------------------------
# 4. The plugin registry holds every element of the chain. Safe here, and only here: the GPU is
# present and the registry was just removed.
# -----------------------------------------------------------------------------
missing=""
for element in nvurisrcbin nvvideoconvert nvstreammux nvinfer nvtracker nvv4l2decoder; do
    gst-inspect-1.0 "$element" > /dev/null 2>&1 || missing="$missing $element"
done
[[ -z "$missing" ]] || die "GStreamer elements failed to load:$missing
  a poisoned registry, a driver below the base image's minimum, or NVIDIA_DRIVER_CAPABILITIES without 'video'"
log "plugin registry ok"

common=(
    --slots="$slots" --fresh-slots="$fresh_slots"
    --config-dir="$VE_HOME/configs" --models-dir="$VE_MODELS_DIR" --engine-dir="$engine_dir"
    --parser-lib="$VE_HOME/lib/libop_video_parsers.so" --detector-precision="$precision"
)
roots=()
IFS=: read -r -a media_roots <<< "$VE_MEDIA_ROOTS"
for root in "${media_roots[@]}"; do
    roots+=(--media-root="$root")
done

# -----------------------------------------------------------------------------
# 5. Build what is missing, once, here: never lazily inside a running pipeline. The build is
# idempotent (a built engine is skipped). When it fails the engine still starts, reports itself
# not ready and names the missing engine in Status; the healthcheck stays red and no video is
# accepted.
# -----------------------------------------------------------------------------
if ! "$VE_HOME/bin/video_engine" --build-engines "${common[@]}"; then
    [[ "$mode" == serve ]] || die "engine build failed"
    log "engine build failed; serving as not ready"
elif [[ "$mode" == build-engines ]]; then
    exit 0
fi

# -----------------------------------------------------------------------------
# 6. Serve. exec: the engine is the process that gets SIGTERM and drains.
# -----------------------------------------------------------------------------
exec "$VE_HOME/bin/video_engine" "${common[@]}" "${roots[@]}" \
    --listen="0.0.0.0:$VE_GRPC_PORT" --metrics-listen="0.0.0.0:$VE_METRICS_PORT" \
    --drain-seconds="$VE_DRAIN_SECONDS" --idle-timeout-seconds="$VE_IDLE_SECONDS"
