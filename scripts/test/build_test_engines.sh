#!/bin/bash
# Build the TensorRT engines the device tests read (OP_TRT_TEST_MODELS) for one card, the way an install builds them.
#
#   scripts/test/build_test_engines.sh --card N --tag TAG --models DIR --cache DIR [--print-needed]
#   scripts/test/build_test_engines.sh --weights-only --tag TAG --models DIR --cache DIR
#   scripts/test/build_test_engines.sh --print-models
#
#   --card N          the card, by PCI bus order (CUDA_DEVICE_ORDER=PCI_BUS_ID); engines are tied to the card's name
#   --tag TAG         the tag of the local images op-local/openprocessor-frame-engine and op-local/openprocessor-export
#   --models DIR      the model repository of the tests (<model>/<version>/model.json + model.safetensors, config.pbtxt)
#   --cache DIR       holds pytorch_models/ (the source checkpoints); receives tensorrt_timing/, prepared/, engines/
#   --print-needed    print the request lines and stop (no build)
#   --weights-only    put the models the repository lacks in place and stop (no card, no build)
#   --print-models    print the models the repository must have and stop
#   --help            this text
#
# The repository holds every model an install can have (the groups of scripts/lib/model_groups.sh). One it lacks is
# put there first, as `models install` does it: the tracked config, then export/install_weights.py in the export image
# on the checkpoints of --cache (a missing one is downloaded). A model that is there is never touched.
# A profile view is made from the repository, so its caller runs --weights-only on the repository before the view.
#
# The request lines are the frame engine's own (`op-frame-engine engines needed --all`, plan 09 section 4.3), made
# twice: under the default settings (what an install builds: under `auto` every family's engines, the OCR
# networks' FP32 range engines among them, plan 29) and at OP_FRAME_ENGINE_OCR_PRECISION=fp16. `auto` never asks
# for the OCR networks' FP16 engines (RowsNet::auto_stays_fp32), and the FP16 rows of trt_rows_fp16_device
# measure them. The union goes to
# export/trt/build_engines.py, which builds only the engines that are not current for this card and keeps the
# engines of other cards (two cards on one host live side by side).
# Containers run as the calling user, memory-capped; one card per run.
set -euo pipefail

usage() { sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; }

card='' tag='' models='' cache='' print_needed=0 weights_only=0 print_models=0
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
        --weights-only)
            weights_only=1; shift
            ;;
        --print-models)
            print_models=1; shift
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
root="$(cd "${BASH_SOURCE[0]%/*}/../.." && pwd)"
# shellcheck source=scripts/lib/model_groups.sh
source "$root/scripts/lib/model_groups.sh"
repository_models() {
    local group
    for group in "${MODEL_SETUP_ALL_GROUPS[@]}"; do model_setup_group_models "$group"; done | xargs -n1
}
if [[ $print_models -eq 1 ]]; then
    repository_models
    exit 0
fi
[[ $weights_only -eq 1 || $card =~ ^[0-9]+$ ]] || {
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

# install_missing: the models of repository_models the repository has no weights of. Two cards' builds of one round
# share the repository, so they take turns on its folder. Exit 3 of the installer is a model nobody publishes and
# nobody supplied (the plate detector): not a fault, as in an install.
install_missing() {
    local model file rc=0 missing=()
    exec 9< "$models"
    flock 9
    for model in $(repository_models); do
        [[ -f $models/$model/1/model.safetensors ]] && continue
        mkdir -p "$models/$model"
        for file in config.pbtxt labels.txt; do
            [[ -e $models/$model/$file || ! -f $root/models/$model/$file ]] \
                || cp "$root/models/$model/$file" "$models/$model/$file"
        done
        missing+=("$model")
    done
    if [[ ${#missing[@]} -gt 0 ]]; then
        docker run --rm --memory 96g --memory-swap 96g --user "$(id -u):$(id -g)" \
            --mount "type=bind,src=$models,dst=/app/models" \
            --mount "type=bind,src=$cache/pytorch_models,dst=/app/pytorch_models" \
            "op-local/openprocessor-export:$tag" python /app/export/install_weights.py --models-dir /app/models \
            "${missing[@]}" < /dev/null || rc=$?
    fi
    exec 9<&-
    [[ $rc -eq 0 || $rc -eq 3 ]]
}

# needed [NAME=value...]: the request lines of `engines needed --all` under the given settings.
needed() {
    local env_args=()
    for kv in "$@"; do env_args+=(-e "$kv"); done
    docker run --rm -i --user "$(id -u):$(id -g)" "${env_args[@]}" \
        --mount "type=bind,src=$models,dst=/models,readonly" \
        "op-local/openprocessor-frame-engine:$tag" engines needed --all --model-dir /models
}

if [[ $print_needed -eq 0 ]]; then
    cache=$(cd "$cache" && pwd)
    install_missing || {
        echo "a model of the repository could not be installed" >&2; exit 1
    }
    [[ $weights_only -eq 0 ]] || exit 0
fi

lines=$({
    needed
    needed OP_FRAME_ENGINE_OCR_PRECISION=fp16
} | sort -u)
if [[ $print_needed -eq 1 ]]; then
    printf '%s\n' "$lines"
    exit 0
fi
mkdir -p "$cache/tensorrt_timing" "$cache/prepared" "$cache/engines"
printf '%s\n' "$lines" | docker run --rm -i --memory 96g --memory-swap 96g --gpus "device=$card" \
    --shm-size 8g --ulimit memlock=-1 --ulimit stack=67108864 --user "$(id -u):$(id -g)" \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    --mount "type=bind,src=$models,dst=/app/models" \
    --mount "type=bind,src=$cache/tensorrt_timing,dst=/app/cache/tensorrt_timing" \
    --mount "type=bind,src=$cache/prepared,dst=/app/cache/prepared" \
    --mount "type=bind,src=$cache/engines,dst=/app/cache/engines" \
    --mount "type=bind,src=$cache/pytorch_models,dst=/app/pytorch_models" \
    "op-local/openprocessor-export:$tag" python /app/export/trt/build_engines.py --needed - --models-dir /app/models
