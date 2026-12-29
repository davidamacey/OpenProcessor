#!/bin/bash
# The three-stack bed: worktrees, env files, secrets, images and compose projects opbench-a, opbench-b and opbench-c
# (plan docs/design/v080_rust/05_video_and_detector_speed_plan.md section 5.2). A is the Python frame engine plus Triton
# at the baseline tag, B is v0.7.0, C is the native engine on int/v080.
#
# Usage: up.sh [--dry-run] [--project NAME] [--models default|full] COMMAND STACK [--video]
#   worktree  create .claude/worktrees/bench-<stack> detached at the stack's ref
#   env       write the stack's .env (ports, card, image tags, model subset; no secrets)
#   secrets   throwaway secrets by the stack's own scripts/lib/secrets_control_plane.sh
#   check     every service the bed starts exists in the stack's compose file (docker compose config)
#   images    A and C: build, B: pull by digest and retag (B's video engine is built locally, never pushed)
#   overlay   write the bed's compose overlay (loopback engine gRPC ports, read-only dataset mount, A's model list)
#   up        start the stack's services and wait for health (--video adds B's DeepStream engine)
#   down      stop the stack (volumes are kept)
#   ps        what runs in the stack's project
#   models    A and B: place the pinned ONNX set, run the stack's own `models install --only yolo|faces`, record the
#             models manifest (ONNX and plan SHA-256, TensorRT version). C: run v0.8's converters (`weights.<family>
#             convert`, which take an ONNX) on the same pinned ONNX in its export image and record the model.json
#             hashes. `up` refuses without a manifest that equals the pinned set.
#   purge     down -v: remove the stack's containers AND volumes (ingest data lives in named volumes on the Docker root)
#   remove    remove the stack's worktree (refused while containers exist)
#   digests   (no STACK) fill config.env's BENCH_DIGEST_B_* from `docker buildx imagetools inspect` of the 0.7.0 images
# STACK is a, b or c. Every compose call carries -p opbench-<stack>; the default project name is refused, so a bed
# command can never act on the live stack. --models full (env, overlay) preloads BENCH_MODELS_FULL, the set the format
# sweep needs, instead of BENCH_MODELS (detector and faces). --dry-run prints each command and runs nothing. Every wait is bounded.
# The coordinator runs this inside a booked window; the build and the start are not part of any lane.

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT=$(basename "$0")
DRY_RUN=0
PROJECT_OVERRIDE=""
MODEL_SET=default
COMPOSE_TIMEOUT_S=${COMPOSE_TIMEOUT_S:-900}
PULL_TIMEOUT_S=${PULL_TIMEOUT_S:-1800}
BUILD_TIMEOUT_S=${BUILD_TIMEOUT_S:-3600}

die() {
    printf '%s: %s\n' "$SCRIPT" "$*" >&2
    exit 2
}

# shellcheck source=config.env
source "$HERE/config.env"

repo_root() {
    local common
    common=$(git -C "$HERE" rev-parse --git-common-dir)
    [[ "$common" = /* ]] || common="$HERE/$common"
    dirname "$(cd "$common" && pwd)"
}

# The Python of the bed's own modules: the main checkout's venv, or $PY.
bench_python() { printf '%s' "${PY:-$(repo_root)/.venv/bin/python}"; }

show() {
    printf 'RUN:'
    printf ' %q' "$@"
    printf '\n'
}

run() {
    if ((DRY_RUN)); then
        show "$@"
        return 0
    fi
    "$@"
}

# The compose project of a stack. Nothing else is accepted: not the default name, not one from the environment.
project_of() {
    local stack=$1 want="opbench-$1"
    [[ -z "$PROJECT_OVERRIDE" || "$PROJECT_OVERRIDE" == "$want" ]] \
        || die "refusing project '$PROJECT_OVERRIDE': stack $stack runs only as $want, never the default project"
    printf '%s' "$want"
}

stack_check() {
    case "$1" in
        a | b | c) ;;
        *) die "STACK must be a, b or c, not '$1'" ;;
    esac
}

stack_ref() {
    case "$1" in
        a) printf '%s' "$BENCH_REF_A" ;;
        b) printf '%s' "$BENCH_REF_B" ;;
        c) printf '%s' "$BENCH_REF_C" ;;
    esac
}

stack_port() {
    case "$1" in
        a) printf '%s' "$BENCH_PORT_A" ;;
        b) printf '%s' "$BENCH_PORT_B" ;;
        c) printf '%s' "$BENCH_PORT_C" ;;
    esac
}

stack_services() {
    case "$1" in
        a) printf '%s' "$BENCH_SERVICES_A" ;;
        b) printf '%s' "$BENCH_SERVICES_B" ;;
        c) printf '%s' "$BENCH_SERVICES_C" ;;
    esac
}

worktree_of() { printf '%s/.claude/worktrees/bench-%s' "$(repo_root)" "$1"; }
overlay_of() { printf '%s/.claude/tmp/bench.overlay.yml' "$(worktree_of "$1")"; }

# Where a stack's secrets root is: A keeps ./secrets in its own worktree (its compose has no OP_SECRETS_DIR); B and C
# use a throwaway folder under their worktree's .claude/tmp. The main checkout's secrets are never used.
secrets_root_of() {
    if [[ "$1" == a ]]; then
        worktree_of a
    else
        printf '%s/.claude/tmp/bench-secrets' "$(worktree_of "$1")"
    fi
}

stack_tag() {
    case "$1" in
        a) printf 'baseline' ;;
        b) printf '0.7.0' ;;
        c)
            if [[ -d "$(worktree_of c)" ]]; then
                git -C "$(worktree_of c)" rev-parse --short=12 HEAD
            elif ((DRY_RUN)); then
                printf 'SHA'
            else
                die "no worktree for stack c: run '$SCRIPT worktree c' first"
            fi
            ;;
    esac
}

# The environment a compose call gets: nothing but what docker itself needs. Compose gives shell variables
# precedence over --env-file, so an exported OP_SECRETS_DIR, API_PORT or *_GPU_ID (the project CLAUDE.md tells
# worktree users to export one) would otherwise win over the bed's .env and run a stack on the owner's card or
# secrets. `env -i` drops them all.
clean_env() {
    local v
    printf 'env\n-i\nPATH=%s\nHOME=%s\n' "$PATH" "$HOME"
    for v in DOCKER_HOST DOCKER_CONFIG DOCKER_CONTEXT XDG_RUNTIME_DIR; do
        [[ -n "${!v:-}" ]] && printf '%s=%s\n' "$v" "${!v}"
    done
    return 0
}

# compose_base STACK: the words every compose call of a stack starts with, one per line. `-f` is always an absolute
# path. A relative `-f` is opened from the process working directory: --project-directory only changes the base of
# the paths INSIDE the files (Docker Compose CLI reference, https://docs.docker.com/reference/cli/docker/compose/ :
# "--project-directory: Specify an alternate working directory"; with several -f, paths in the files are relative to
# the first one). A relative `-f docker-compose.yml` therefore read the compose file of the checkout the script ran
# from, not the stack's worktree (reproduced with compose v5.8.1 on a toy project, review finding 1).
compose_base() {
    local stack=$1 wt
    wt=$(worktree_of "$stack")
    clean_env
    printf '%s\n' docker compose -p "$(project_of "$stack")" --project-directory "$wt" --env-file "$wt/.env"
}

# dc STACK COMPOSE_ARGS...: docker compose with the stack's project, env file, its compose file and the bed's overlay
# (absolute paths), in a clean environment, under a timeout.
dc() {
    local stack=$1 wt base
    shift
    wt=$(worktree_of "$stack")
    ((DRY_RUN)) || [[ -f "$(overlay_of "$stack")" ]] || die "no overlay for stack $stack: run '$SCRIPT overlay $stack' first"
    mapfile -t base < <(compose_base "$stack")
    run timeout --kill-after=30s "$COMPOSE_TIMEOUT_S" "${base[@]}" \
        -f "$wt/docker-compose.yml" -f "$(overlay_of "$stack")" "$@"
}

# build_cmd STACK TIMEOUT_S COMPOSE_ARGS...: a compose build with the dev overlay (which holds the build blocks).
build_cmd() {
    local stack=$1 limit=$2 wt base
    shift 2
    wt=$(worktree_of "$stack")
    mapfile -t base < <(compose_base "$stack")
    run timeout --kill-after=30s "$limit" "${base[@]}" \
        -f "$wt/docker-compose.yml" -f "$wt/deploy/compose/docker-compose.dev.yml" "$@"
}

cmd_worktree() {
    local stack=$1 wt ref
    wt=$(worktree_of "$stack")
    ref=$(stack_ref "$stack")
    [[ -e "$wt" ]] && die "$wt exists; remove it first with: $SCRIPT remove $stack"
    run git -C "$(repo_root)" worktree add --detach "$wt" "$ref"
}

model_list() {
    case "$MODEL_SET" in
        full) printf '%s' "$BENCH_MODELS_FULL" ;;
        *) printf '%s' "$BENCH_MODELS" ;;
    esac
}

cmd_env() {
    local stack=$1 wt base tag lines secrets
    wt=$(worktree_of "$stack")
    base=$(stack_port "$stack")
    tag=$(stack_tag "$stack")
    secrets=$(secrets_root_of "$stack")/secrets
    case "$secrets" in
        "$wt"/*) ;;
        *) die "secrets path $secrets is not under the stack's worktree $wt: the main checkout's secrets are never used" ;;
    esac
    lines=(
        "COMPOSE_PROJECT_NAME=$(project_of "$stack")"
        'OP_BIND_ADDRESS=127.0.0.1'
        'CUDA_DEVICE_ORDER=PCI_BUS_ID'
        "TRITON_GPU_ID=$BENCH_GPU_INDEX"
        "FRAME_ENGINE_GPU_ID=$BENCH_GPU_INDEX"
        "API_GPU_ID=$BENCH_GPU_INDEX"
        "TRITON_HTTP_PORT=$((base + 0))"
        "TRITON_GRPC_PORT=$((base + 1))"
        "TRITON_METRICS_PORT=$((base + 2))"
        "API_PORT=$((base + 3))"
        "FRAME_ENGINE_METRICS_PORT=$((base + 13))"
        "OPENSEARCH_PORT=$((base + 7))"
        "OP_TRITON_PRELOAD=$(model_list)"
        "OP_MODEL_PRELOAD=$(model_list)"
        "OP_TRITON_IMAGE=opbench-$stack/triton:$tag"
        "OP_FRAME_ENGINE_IMAGE=opbench-$stack/frame-engine:$tag"
        "OP_API_IMAGE=opbench-$stack/api:$tag"
        "OP_EXPORT_IMAGE=opbench-$stack/export:$tag"
        "OP_UID=$(id -u)"
        "OP_GID=$(id -g)"
    )
    case "$stack" in
        b | c) lines+=("OP_SECRETS_DIR=$secrets" "OP_SERVER_IMAGE=opbench-$stack/server:$tag" "OP_POSTGRES_IMAGE=opbench-$stack/postgres:$tag") ;;
    esac
    [[ "$stack" == b ]] && lines+=("OP_VIDEO_ENGINE_IMAGE=opbench-b/video-engine:$tag" "VIDEO_ENGINE_0_METRICS_PORT=$((base + 18))" "VIDEO_ENGINE_0_GPU_ID=$BENCH_GPU_INDEX")
    if ((DRY_RUN)); then
        printf 'WRITE %s/.env:\n' "$wt"
        printf '  %s\n' "${lines[@]}"
        return 0
    fi
    [[ -d "$wt" ]] || die "no worktree $wt: run '$SCRIPT worktree $stack' first"
    printf '%s\n' "${lines[@]}" > "$wt/.env"
}

cmd_secrets() {
    local stack=$1 wt root lib
    wt=$(worktree_of "$stack")
    root=$(secrets_root_of "$stack")
    lib="$wt/scripts/lib/secrets_control_plane.sh"
    if ((DRY_RUN)); then
        show mkdir -p "$root"
        show bash -c "source $lib && ensure_control_plane_secrets $root"
        return 0
    fi
    [[ -f "$lib" ]] || die "no $lib: run '$SCRIPT worktree $stack' first"
    mkdir -p "$root"
    (cd "$wt" && bash -c 'source "$1" && ensure_control_plane_secrets "$2"' _ "$lib" "$root")
}

# overlay STACK: the bed's compose overlay (scripts/research/bench3/overlay.py), written under the stack's worktree.
# Datasets are mounted read-only at /bench-data from BENCH_DATASETS_DIR (default: artifacts_local/datasets of the main
# checkout), the same path in every stack.
cmd_overlay() {
    local stack=$1 wt out datasets py root
    wt=$(worktree_of "$stack")
    out=$(overlay_of "$stack")
    datasets=${BENCH_DATASETS_DIR:-$(repo_root)/artifacts_local/datasets}
    py=$(bench_python)
    root=$(cd "$HERE/../../.." && pwd)
    ((DRY_RUN)) || [[ -d "$wt" ]] || die "no worktree $wt: run '$SCRIPT worktree $stack' first"
    ((DRY_RUN)) || [[ -d "$datasets" ]] || die "no datasets folder $datasets"
    run env -i PATH="$PATH" HOME="$HOME" PYTHONPATH="$root" "$py" -m scripts.research.bench3.overlay \
        --stack "$stack" --base-port "$(stack_port "$stack")" --models "$(model_list)" \
        --datasets-dir "$datasets" --out "$out"
}

cmd_check() {
    local stack=$1 svc listed
    if ((DRY_RUN)); then
        dc "$stack" config --services
        return 0
    fi
    listed=$(dc "$stack" config --services)
    # shellcheck disable=SC2046  # the service list is words by design
    for svc in $(stack_services "$stack"); do
        grep -qx "$svc" <<< "$listed" || die "stack $stack has no service '$svc' in its compose file"
    done
}

pull_b() {
    local name var digest ref
    for name in triton:TRITON frame-engine:FRAME_ENGINE api:API server:SERVER postgres:POSTGRES export:EXPORT; do
        var="BENCH_DIGEST_B_${name#*:}"
        digest=${!var:-}
        [[ -n "$digest" || $DRY_RUN -eq 1 ]] || die "$var is empty in config.env: stack B is pulled by digest only"
        case "${name%%:*}" in
            triton) ref=davidamacey/openprocessor-triton ;;
            frame-engine) ref=davidamacey/openprocessor-frame-engine ;;
            api) ref=davidamacey/openprocessor ;;
            server) ref=davidamacey/openprocessor-server ;;
            postgres) ref=davidamacey/openprocessor-postgres ;;
            export) ref=davidamacey/openprocessor-export ;;
        esac
        run timeout --kill-after=30s "$PULL_TIMEOUT_S" docker pull "$ref@${digest:-sha256:DIGEST}"
        run docker tag "$ref@${digest:-sha256:DIGEST}" "opbench-b/${name%%:*}:0.7.0"
    done
}

cmd_images() {
    local stack=$1 tag
    tag=$(stack_tag "$stack")
    case "$stack" in
        b)
            pull_b
            # DeepStream's licence: built here from the tag, local only, never pushed or published.
            build_cmd b "$BUILD_TIMEOUT_S" --profile video build video-engine-0
            ;;
        a) build_cmd a "$BUILD_TIMEOUT_S" build triton-server frame-engine api model-export ;;
        c) build_cmd c "$BUILD_TIMEOUT_S" build frame-engine api api-py postgres model-export ;;
    esac
    printf 'images tagged opbench-%s/<service>:%s\n' "$stack" "$tag"
}

# B's published repositories and the config.env variable that pins each by digest.
B_IMAGES=(
    "TRITON davidamacey/openprocessor-triton"
    "FRAME_ENGINE davidamacey/openprocessor-frame-engine"
    "API davidamacey/openprocessor"
    "SERVER davidamacey/openprocessor-server"
    "POSTGRES davidamacey/openprocessor-postgres"
    "EXPORT davidamacey/openprocessor-export"
)

# digests: the digest of each repository's 0.7.0 index, from the registry, written into config.env.
cmd_digests() {
    local entry var repo py root
    py=$(bench_python)
    root=$(cd "$HERE/../../.." && pwd)
    for entry in "${B_IMAGES[@]}"; do
        var="BENCH_DIGEST_B_${entry%% *}"
        repo=${entry#* }
        if ((DRY_RUN)); then
            show timeout --kill-after=30s "$PULL_TIMEOUT_S" docker buildx imagetools inspect "$repo:0.7.0"
            show env PYTHONPATH="$root" "$py" -m scripts.research.bench3.digests set --config "$HERE/config.env" --var "$var"
            continue
        fi
        timeout --kill-after=30s "$PULL_TIMEOUT_S" docker buildx imagetools inspect "$repo:0.7.0" \
            | env PYTHONPATH="$root" "$py" -m scripts.research.bench3.digests set --config "$HERE/config.env" --var "$var"
    done
}

# models_py ARGS...: scripts/research/bench3/models.py in a clean environment.
models_py() {
    local py root
    py=$(bench_python)
    root=$(cd "$HERE/../../.." && pwd)
    run env -i PATH="$PATH" HOME="$HOME" PYTHONPATH="$root" "$py" -m scripts.research.bench3.models "$@"
}

# models_py_read ARGS...: the same module for a read-only answer (it runs in a dry run too).
models_py_read() {
    local py root
    py=$(bench_python)
    root=$(cd "$HERE/../../.." && pwd)
    env -i PATH="$PATH" HOME="$HOME" PYTHONPATH="$root" "$py" -m scripts.research.bench3.models "$@"
}

onnx_dir() { printf '%s' "${BENCH_ONNX_DIR:-$(repo_root)/artifacts_local/onnx_assets_0.7.0}"; }
manifest_of() { printf '%s/.claude/tmp/models_manifest.json' "$(worktree_of "$1")"; }

# convert_c WT: stack C's converters on the pinned ONNX, in its export image (compose service model-export, which mounts
# ./models and ./cache/pytorch_models), as the invoking user so the files are ours; then the verified pairs are placed.
convert_c() {
    local wt=$1 family model asset url line lines
    lines=$(models_py_read convert-lines) || die "could not read the conversions of the pinned set (scripts.research.bench3.models convert-lines)"
    while read -r line; do
        read -r family model asset url <<< "$line"
        COMPOSE_TIMEOUT_S="$BUILD_TIMEOUT_S" dc c run --rm --no-deps --user "$(id -u):$(id -g)" \
            --workdir /app/export --env PYTHONPATH=/app model-export \
            python -m "weights.$family" convert "/app/pytorch_models/bench_onnx/$asset.onnx" \
            --out "/app/models/.bench-convert/$model/1" --name "$model" --source-url "$url"
    done <<< "$lines"
    models_py place --worktree "$wt"
}

# models STACK: the same weights in every stack (plan 05 section 5.2). The pinned ONNX set is checked against its
# own manifest.json, placed where the stack's export step reads it (B reads ./onnx_assets of its install folder, A's tag
# has no such variable, so the files go where its export looks), the stack's OWN model install builds the plans, and the
# manifest records what was really built from. C converts the same set to safetensors through its own install (the
# model.json of each model records the source SHA-256, which must be the pinned ONNX).
cmd_models() {
    local stack=$1 wt onnx trt group cenv
    wt=$(worktree_of "$stack")
    mapfile -t cenv < <(clean_env)
    onnx=$(onnx_dir)
    models_py verify --onnx-dir "$onnx"
    case "$stack" in
        a | b)
            models_py seed --stack "$stack" --onnx-dir "$onnx" --worktree "$wt"
            for group in yolo faces; do
                run timeout --kill-after=30s "$BUILD_TIMEOUT_S" "${cenv[@]}" "$wt/openprocessor" models install --only "$group"
            done
            if ((DRY_RUN)); then
                trt=DRY-RUN
            else
                trt=$(docker run --rm "opbench-$stack/export:$(stack_tag "$stack")" python -c 'import tensorrt; print(tensorrt.__version__)')
            fi
            ;;
        c)
            # v0.8's `models install` converts the publishers' own checkpoints; it has no ONNX source. The bed runs the
            # same converters (export/weights, `python -m weights.<family> convert`) in C's export image on the pinned
            # ONNX; each writes model.json with the SHA-256 of the file it read, which `models.py check` compares.
            models_py seed --stack c --onnx-dir "$onnx" --worktree "$wt"
            convert_c "$wt"
            trt=none # safetensors, no TensorRT
            ;;
    esac
    models_py record --stack "$stack" --worktree "$wt" --onnx-dir "$onnx" --trt-version "$trt" --out "$(manifest_of "$stack")"
}

# require_models STACK: `up` refuses without a manifest that proves the stack holds the pinned weights.
require_models() {
    ((DRY_RUN)) && return 0
    [[ -f "$(manifest_of "$1")" ]] || die "no models manifest for stack $1: run '$SCRIPT models $1' first"
    models_py check "$(manifest_of "$1")" || die "stack $1 does not hold the pinned models (see above)"
}

# purge STACK: containers and named volumes of the stack's project only (-p), after listing the volumes. Ingest data
# lands in Docker named volumes on the Docker data root, which is usually the root disk.
cmd_purge() {
    local stack=$1
    run docker volume ls --filter "label=com.docker.compose.project=$(project_of "$stack")" --format '{{.Name}}'
    run docker info --format 'Docker data root: {{.DockerRootDir}}'
    dc "$stack" --profile video down --volumes --remove-orphans
}

cmd_up() {
    local stack=$1 video=$2 services profile=()
    require_models "$stack"
    services=$(stack_services "$stack")
    if ((video)); then
        [[ "$stack" == b ]] || die "--video is stack B's DeepStream engine (stack C's video service starts with its engine)"
        services="$services $BENCH_VIDEO_SERVICE_B"
        profile=(--profile video)
    fi
    # shellcheck disable=SC2086  # the service list is words by design
    dc "$stack" "${profile[@]}" up -d --wait --wait-timeout 600 $services
}

cmd_down() { dc "$1" --profile video down --remove-orphans; }
cmd_ps() { dc "$1" --profile video ps; }
cmd_remove() {
    # A worktree is bind-mounted into its containers (models, source): removing it under a running stack breaks them.
    if ((! DRY_RUN)) && [[ -d "$(worktree_of "$1")" && -f "$(worktree_of "$1")/.env" ]]; then
        local running
        running=$(dc "$1" --profile video ps --quiet)
        [[ -z "$running" ]] || die "stack $1 still has containers: run '$SCRIPT down $1' first"
    fi
    run git -C "$(repo_root)" worktree remove --force "$(worktree_of "$1")"
    run git -C "$(repo_root)" worktree prune
}

main() {
    local video=0 positional=()
    while (($#)); do
        case "$1" in
            --dry-run) DRY_RUN=1 ;;
            --project)
                (($# >= 2)) || die '--project needs a name'
                PROJECT_OVERRIDE=$2
                shift
                ;;
            --models)
                (($# >= 2)) || die '--models needs default or full'
                [[ "$2" == default || "$2" == full ]] || die "--models takes default or full, not '$2'"
                MODEL_SET=$2
                shift
                ;;
            --video) video=1 ;;
            -h | --help)
                sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'
                return 0
                ;;
            *) positional+=("$1") ;;
        esac
        shift
    done
    if [[ "${positional[0]:-}" == digests && ${#positional[@]} == 1 ]]; then
        cmd_digests
        return 0
    fi
    ((${#positional[@]} == 2)) || die "usage: $SCRIPT [--dry-run] COMMAND STACK (see --help)"
    local cmd=${positional[0]} stack=${positional[1]}
    stack_check "$stack"
    project_of "$stack" > /dev/null
    case "$cmd" in
        worktree) cmd_worktree "$stack" ;;
        env) cmd_env "$stack" ;;
        secrets) cmd_secrets "$stack" ;;
        overlay) cmd_overlay "$stack" ;;
        check) cmd_check "$stack" ;;
        images) cmd_images "$stack" ;;
        up) cmd_up "$stack" "$video" ;;
        down) cmd_down "$stack" ;;
        ps) cmd_ps "$stack" ;;
        remove) cmd_remove "$stack" ;;
        models) cmd_models "$stack" ;;
        purge) cmd_purge "$stack" ;;
        *) die "unknown command '$cmd' (see --help)" ;;
    esac
}

main "$@"
