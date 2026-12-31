#!/bin/bash
# Build the TensorRT engines the device tests read (OP_TRT_TEST_MODELS) for one card, the way an install builds them.
#
#   scripts/test/build_test_engines.sh --card N --tag TAG --models DIR --cache DIR [--sources DIR] [--fp32-yolo MODEL] [--print-needed]
#   scripts/test/build_test_engines.sh --weights-only --tag TAG --models DIR --cache DIR [--sources DIR]
#   scripts/test/build_test_engines.sh --print-models
#
#   --card N          the card, by PCI bus order (CUDA_DEVICE_ORDER=PCI_BUS_ID); engines are tied to the card's name
#   --tag TAG         the tag of the local images op-local/openprocessor-frame-engine and op-local/openprocessor-export
#   --models DIR      the model repository of the tests (<model>/<version>/model.json + model.safetensors, config.pbtxt)
#   --cache DIR       holds pytorch_models/ (the source checkpoints); receives tensorrt_timing/, prepared/, engines/
#   --sources DIR     read the source checkpoints from DIR instead of <cache>/pytorch_models, mounted read-only (a
#                     model store's pytorch_models/); a file it lacks is refused, never downloaded
#   --fp32-yolo MODEL ask for MODEL's FP32 engine as well (repeatable; a model of family yolo): under `auto` an
#                     install builds the FP16 one, and a row that compares the two precisions needs both
#   --print-needed    print the request lines and stop (no build)
#   --weights-only    put the models the repository lacks in place and stop (no card, no build)
#   --print-models    print the models the repository must have and stop
#   --help            this text
#
# The repository holds every model an install can have (the groups of scripts/lib/model_groups.sh). One it lacks is
# put there first, as `models install` does it: the tracked config, then export/install_weights.py in the export image
# on the source checkpoints (a missing one of --cache is downloaded). A model that is there is never touched.
# A profile view is made from the repository, so its caller runs --weights-only on the repository before the view.
#
# The request lines are the frame engine's own (`op-frame-engine engines needed --all`, plan 09 section 4.3), made
# twice: under the default settings (what an install builds: under `auto` every family's engines, the OCR
# networks' FP32 range engines among them, plan 29) and at OP_FRAME_ENGINE_OCR_PRECISION=fp16. `auto` never asks
# for the OCR networks' FP16 engines (RowsNet::auto_stays_fp32), and the FP16 rows of trt_rows_fp16_device
# measure them. --fp32-yolo adds a third request at OP_FRAME_ENGINE_YOLO_PRECISION=fp32, of which only the named
# models' lines are kept. The union goes to
# export/trt/build_engines.py, which builds only the engines that are not current for this card and keeps the
# engines of other cards (two cards on one host live side by side).
# Containers run as the calling user, memory-capped; one card per run.
set -euo pipefail

usage() { sed -n '2,34p' "$0" | sed 's/^# \{0,1\}//'; }

card='' tag='' models='' cache='' sources='' print_needed=0 weights_only=0 print_models=0
fp32_yolo=()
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
        --sources)
            sources=${2:?--sources needs a folder}; shift 2
            ;;
        --fp32-yolo)
            fp32_yolo+=("${2:?--fp32-yolo needs a model name}"); shift 2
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
if [[ -n $sources ]]; then
    [[ -d $sources ]] || {
        echo "--sources: no folder $sources" >&2; exit 2
    }
    sources_mount="type=bind,src=$(cd "$sources" && pwd),dst=/app/pytorch_models,readonly"
else
    [[ $print_needed -eq 1 || -d $cache/pytorch_models ]] || {
        echo "--cache: no folder $cache/pytorch_models" >&2; exit 2
    }
    sources_mount="type=bind,src=$cache/pytorch_models,dst=/app/pytorch_models"
fi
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
            --mount "$sources_mount" \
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

# fp32_lines_of MODEL...: the FP32 yolo lines of stdin that name one of the models. Refuses a model that has none,
# so a mistyped name never builds less than was asked.
fp32_lines_of() {
    python3 -I -c '
import json, sys
wanted = set(sys.argv[1:])
found = set()
for line in sys.stdin.read().splitlines():
    row = json.loads(line)
    if row["model"] in wanted and row["family"] == "yolo" and row["precision"] == "fp32":
        found.add(row["model"])
        print(line)
missing = ", ".join(sorted(wanted - found))
if missing:
    sys.exit(f"--fp32-yolo: the engine asks for no FP32 yolo engine of {missing}")
' "$@"
}

# One assignment a request: a request that fails stops the script instead of leaving its lines out of the union.
default_lines=$(needed)
ocr_fp16_lines=$(needed OP_FRAME_ENGINE_OCR_PRECISION=fp16)
yolo_fp32_lines=''
if [[ ${#fp32_yolo[@]} -gt 0 ]]; then
    all_at_fp32=$(needed OP_FRAME_ENGINE_YOLO_PRECISION=fp32)
    yolo_fp32_lines=$(fp32_lines_of "${fp32_yolo[@]}" <<< "$all_at_fp32")
fi
lines=$(printf '%s\n' "$default_lines" "$ocr_fp16_lines" "$yolo_fp32_lines" | sed '/^$/d' | sort -u)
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
    --mount "$sources_mount" \
    "op-local/openprocessor-export:$tag" python /app/export/trt/build_engines.py --needed - --models-dir /app/models
