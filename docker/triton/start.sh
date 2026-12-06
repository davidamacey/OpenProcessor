#!/bin/bash
# start.sh - start tritonserver with the models of OP_TRITON_PRELOAD loaded at start.
#
# Triton's explicit model control mode loads only the models named with --load-model; every other
# model of the repository stays unloaded until the model control API loads it (Triton user guide,
# "Model Management": https://github.com/triton-inference-server/server/blob/r26.11/docs/user_guide/model_management.md).
# This script turns the comma list into those flags, so the models a footprint loads are one setting
# and the compose file needs no copy of the whole command per footprint (docs/design/deployment_profiles_plan.md,
# section 6.1).
#
# Usage: start.sh SERVER_FLAG...   (every flag but --load-model, as docker-compose.yml passes them)
# NVIDIA's own ENTRYPOINT of the base image (banner, driver and shared-memory checks) runs first
# and then execs this script as its command; the script execs tritonserver in turn, so tritonserver
# stays the container's PID 1 (the CUDA IPC rule in docker-compose.yml) and runs as the image's USER.
#
# An empty or unset list loads nothing. A name that is not a model name is refused: the list is
# interpolated into command-line flags and a typo must stop the container, not be ignored.
set -euo pipefail

load=()
IFS=',' read -ra names <<< "${OP_TRITON_PRELOAD:-}"
for name in "${names[@]}"; do
    name="${name#"${name%%[![:space:]]*}"}"
    name="${name%"${name##*[![:space:]]}"}"
    [[ -n "$name" ]] || continue
    if [[ ! "$name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
        echo "start.sh: OP_TRITON_PRELOAD holds '${name}', which is not a model name" >&2
        exit 64
    fi
    load+=("--load-model=${name}")
done

exec tritonserver "$@" "${load[@]}"
