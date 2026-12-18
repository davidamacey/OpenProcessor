#!/bin/bash
# Build the TensorRT engines the device tests read (OP_TRT_TEST_MODELS) for one card, the way an install builds them.
#
#   scripts/test/build_test_engines.sh --card N --tag TAG --models DIR --cache DIR [--print-needed]
#
#   --card N          the card, by PCI bus order (CUDA_DEVICE_ORDER=PCI_BUS_ID); engines are tied to the card's name
#   --tag TAG         the tag of the local images op-local/openprocessor-frame-engine and op-local/openprocessor-export
#   --models DIR      the model repository of the tests (<model>/<version>/model.json + model.safetensors, config.pbtxt)
#   --cache DIR       holds pytorch_models/ (the source checkpoints) and tensorrt_timing/ (the timing cache)
#   --print-needed    print the request lines and stop (no build)
#   --help            this text
#
# The request lines are the frame engine's own (`op-frame-engine engines needed --all`, plan 09 section 4.3), made
# three times: under the default settings (what an install builds), and with the OCR family on TensorRT by name
# (OP_FRAME_ENGINE_EXECUTOR_FAMILIES=ocr=tensorrt) at its default precision and at OP_FRAME_ENGINE_OCR_PRECISION=fp16.
# Under `auto` the OCR networks run on `rust` (their verdict, VERDICTS in models/executor.rs) and an install builds
# none of their engines; the device tests still hold those engines, and the FP16 rows of trt_rows_fp16_device measure
# the FP16 ones, which `auto` never asks for (RowsNet::auto_stays_fp32). The union goes to
# export/trt/build_engines.py, which builds only the engines that are not current for this card and keeps the
# engines of other cards (two cards on one host live side by side).
# Containers run as the calling user, memory-capped; one card per run.
set -euo pipefail

usage() { sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; }

card='' tag='' models='' cache='' print_needed=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --card)
            card=${2:?--card needs a number}; shift 2
            ;;
        --tag)
            tag=${2:?--tag needs an image tag}; shift 2
            ;;
        --models)
            models=${2:?--models needs a folder}; shift 2
            ;;
        --cache)
            cache=${2:?--cache needs a folder}; shift 2
            ;;
        --print-needed)
            print_needed=1; shift
            ;;
        --help | -h)
            usage; exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            usage >&2; exit 2
            ;;
    esac
done
[[ $card =~ ^[0-9]+$ ]] || {
    echo "--card takes a card number" >&2; exit 2
}
[[ -n $tag ]] || {
    echo "--tag is required" >&2; exit 2
}
[[ -d $models ]] || {
    echo "--models: no folder $models" >&2; exit 2
}
[[ $print_needed -eq 1 || -d $cache/pytorch_models ]] || {
    echo "--cache: no folder $cache/pytorch_models" >&2; exit 2
}
command -v docker > /dev/null || {
    echo "docker is not installed" >&2; exit 2
}
models=$(cd "$models" && pwd)

# needed [NAME=value...]: the request lines of `engines needed --all` under the given settings.
needed() {
    local env_args=()
    for kv in "$@"; do env_args+=(-e "$kv"); done
    docker run --rm -i --user "$(id -u):$(id -g)" "${env_args[@]}" \
        --mount "type=bind,src=$models,dst=/models,readonly" \
        "op-local/openprocessor-frame-engine:$tag" engines needed --all --model-dir /models
}

lines=$({
    needed
    needed OP_FRAME_ENGINE_EXECUTOR_FAMILIES=ocr=tensorrt
    needed OP_FRAME_ENGINE_EXECUTOR_FAMILIES=ocr=tensorrt OP_FRAME_ENGINE_OCR_PRECISION=fp16
} | sort -u)
if [[ $print_needed -eq 1 ]]; then
    printf '%s\n' "$lines"
    exit 0
fi
cache=$(cd "$cache" && pwd)
mkdir -p "$cache/tensorrt_timing"
printf '%s\n' "$lines" | docker run --rm -i --memory 96g --memory-swap 96g --gpus "device=$card" \
    --shm-size 8g --ulimit memlock=-1 --ulimit stack=67108864 --user "$(id -u):$(id -g)" \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    --mount "type=bind,src=$models,dst=/app/models" \
    --mount "type=bind,src=$cache/tensorrt_timing,dst=/app/cache/tensorrt_timing" \
    --mount "type=bind,src=$cache/pytorch_models,dst=/app/pytorch_models" \
    "op-local/openprocessor-export:$tag" python /app/export/trt/build_engines.py --needed - --models-dir /app/models
