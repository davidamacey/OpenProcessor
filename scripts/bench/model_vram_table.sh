#!/bin/bash
# What each model holds on a card, on engines built the way an install of that card builds them.
#
#   scripts/bench/model_vram_table.sh --card N --tag TAG --models DIR --cache DIR --profile NAME --out DIR [--sources DIR]
#
#   --card N         the card, by PCI bus order
#   --tag TAG        the tag of the local images op-local/openprocessor, -frame-engine and -export
#   --models DIR     the model repository of the tests; its profile view is made beside it, DIR-NAME
#   --cache DIR      holds pytorch_models/ and tensorrt_timing/ (scripts/test/build_test_engines.sh)
#   --profile NAME   the GPU profile of the card (config_templates/profiles)
#   --out DIR        receives vram_table.json and vram_table.md
#   --sources DIR    passed to build_test_engines.sh: the source checkpoints, read-only
#   --help           this text
#
# Steps: the models the repository lacks (build_test_engines.sh --weights-only), the view
# (scripts/test/profile_test_models.sh), the engines it lacks (build_test_engines.sh), the frame engine of the test
# stack alone (compose project op-vram-N, nothing preloaded, the profile's sizes), the measurement
# (model_vram_table.py), and `down`, also after a failure.
# Compose merge of the extra overlay: https://docs.docker.com/reference/compose-file/merge/
# Exit code: model_vram_table.py's (0 measured, 1 the library ingest set was refused, 2 unusable).
set -euo pipefail

usage() { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; }

card='' tag='' models='' cache='' profile='' out=''
sources=()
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
        --profile)
            profile=${2:?--profile needs a name}; shift 2
            ;;
        --out)
            out=${2:?--out needs a folder}; shift 2
            ;;
        --sources)
            sources=(--sources "${2:?--sources needs a folder}"); shift 2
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
[[ $card =~ ^[0-9]+$ && -n $tag && -d $models && -n $cache && -n $profile && -n $out ]] || {
    echo "--card, --tag, --models, --cache, --profile and --out are required" >&2
    usage >&2; exit 2
}
profile_file="$root/config_templates/profiles/$profile.json"
[[ -f $profile_file ]] || {
    echo "--profile: no profile '$profile'" >&2; exit 2
}
models=$(cd "$models" && pwd)
view="$models-$profile"
mkdir -p "$out"
out=$(cd "$out" && pwd)

"$root/scripts/test/build_test_engines.sh" --weights-only --tag "$tag" --models "$models" --cache "$cache" "${sources[@]}" || exit 2
"$root/scripts/test/profile_test_models.sh" --from "$models" --to "$view" --profile "$profile" || exit 2
"$root/scripts/test/build_test_engines.sh" --card "$card" --tag "$tag" --models "$view" --cache "$cache" "${sources[@]}" || exit 2

# The engine alone, sized as the profile's install is, with no preload list: the empty value is set on the engine's
# own variable (OP_MODEL_PRELOAD empty would take the overlay's default list, `:-`), and the engine reads it as unset.
overlay="$out/engine-profile.yml"
{
    printf 'services:\n  frame-engine:\n    environment:\n'
    printf '      OP_FRAME_ENGINE_PRELOAD: ""\n'
    for key in input_mib pool_mib budget_mib lanes workers; do
        value=$(sed -n "s/.*\"frame_engine_$key\"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p" "$profile_file")
        [[ -z $value ]] || printf '      OP_FRAME_ENGINE_%s: "%s"\n' "${key^^}" "$value"
    done
} > "$overlay"

name="op-vram-$card"
export VERIFY_COMPOSE_PROJECT=$name VERIFY_CONTAINER_PREFIX=$name VERIFY_DATA_DIR="$out/stack-data" \
    OP_TEST_IMAGE_TAG=$tag OP_TEST_GPU_ID=$card OP_TEST_MODELS=$view
compose=(docker compose -p "$name" -f "$root/docker/test/compose.yml" -f "$root/docker/test/compose.built.yml"
    -f "$root/docker/test/compose.real-engine.yml" -f "$overlay")

down() {
    timeout 600 "${compose[@]}" down -v --remove-orphans || echo "compose down of $name failed" >&2
    rm -rf -- "${out:?}/stack-data" || echo "could not remove $out/stack-data" >&2
}
trap down EXIT
mkdir -p "$VERIFY_DATA_DIR"
timeout 2000 "${compose[@]}" up -d --no-build --wait --wait-timeout 1800 frame-engine || {
    timeout 60 "${compose[@]}" logs --no-color --tail 100 frame-engine >&2 || true
    exit 2
}
container=$("${compose[@]}" ps -q frame-engine)
ip=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$container")
[[ -n $ip ]] || {
    echo "no address for the frame engine of $name" >&2; exit 2
}
# gRPC 8001 and metrics 8002 are the engine's own ports; neither is published by the test stack
timeout 3600 "${PY:-$root/.venv/bin/python}" "$root/scripts/bench/model_vram_table.py" \
    --container "$container" --engine-url "$ip:8001" --metrics-url "http://$ip:8002/metrics" --gpu "$card" \
    --out "$out"
