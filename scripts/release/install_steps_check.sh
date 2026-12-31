#!/bin/bash
# =============================================================================
# install_steps_check.sh - the installer's model steps, in the product images, without compose (plan 11 section 2.4)
# =============================================================================
#   scripts/release/install_steps_check.sh --models-dir DIR --image-tag TAG --gpu N [options]
#
# Runs, once per image build and before any full install, the steps `openprocessor models install` runs:
#   0. preflight    the installer's preflight group: preflight_image, preflight_seed, preflight_profile
#   1. weights      export/install_weights.py per model, in the export image
#   2. needed       `op-frame-engine engines needed --all`, in the frame-engine image
#   3. engine       export/trt/build_engines.py --needed - per model, in the export image
#   4. preload      the frame-engine image started with OP_FRAME_ENGINE_PRELOAD=<one model>, until
#                   `op-frame-engine health` answers
# It starts no stack and no compose project: each step is one `docker run` of a product image. The step
# commands are the functions of scripts/lib/model_setup.sh (_ms_install_weights, _ms_engines_needed,
# _ms_engines_build_from), called through a `dc` that turns their compose `run` calls into `docker run`, so the
# commands are not written twice. The frame-engine containers get the environment compose gives that service:
# OP_FRAME_ENGINE_MODEL_DIR, OP_FRAME_ENGINE_PRELOAD (docker-compose.yml's default list, read by
# compose_preload_default of scripts/lib/compose_files.sh, narrowed to the selected groups' models),
# OP_FRAME_ENGINE_EXECUTOR and the OP_FRAME_ENGINE_*_PRECISION settings that are set in the shell (unset means the
# engine's default, auto). `engines needed --all` lists every installed model's engines whatever the preload list is;
# the preload list only names the models a preload step starts. A full install then proves the installer flow (consent, backup, resume, health),
# not model building.
#
# Options:
#   --models-dir DIR      scratch model repository, created if missing (required); never an install's ./models
#   --image-tag TAG       the tag of the images built from the wave's commit (required)
#   --gpu N               the GPU index every container sees, `--gpus device=N` (required)
#   --memory SIZE         hard memory cap of every container, also its swap limit (default 96g)
#   --group NAME          a model group of scripts/lib/model_groups.sh (repeatable; default yolo)
#   --image-repo REPO     image repository (default $OP_IMAGE_REPO or davidamacey)
#   --export-image REF    the export image (default REPO/openprocessor-export:TAG)
#   --engine-image REF    the frame-engine image (default REPO/openprocessor-frame-engine:TAG)
#   --cache-dir DIR       model cache: pytorch_models, huggingface, tensorrt_timing, prepared, engines
#                         (default DIR/../cache)
#   --report FILE         the JSON report (default <models-dir>/../install_steps_report.json)
#   --executor MODE       auto, rust or tensorrt: OP_FRAME_ENGINE_EXECUTOR of the frame-engine containers (default
#                         $OP_FRAME_ENGINE_EXECUTOR, else auto, the installer's default). Under auto and tensorrt an
#                         empty `engines needed` list fails the check; under rust it is correct and the report notes it
#   --preload-model NAME  the model of the preload step (default: the first model `engines needed` lists)
#   --skip-preload        leave the preload step out
#   --step-timeout SEC    wall-clock bound of one step's container (default 7200)
#   --preload-timeout SEC bound of the preload's wait for health (default 900)
#   --sample-interval SEC seconds between `docker stats` samples for the peak memory (default 2)
#   -h, --help            this text
#
# Report (JSON): {"schema": 1, "image_tag", "gpu", "memory", "started", "ok",
#   "note"?, "steps": [{"step", "model", "exit", "seconds", "peak_mib"}]}; peak_mib is the highest `docker stats` memory
#   sample of the step's container (null when the step ended before the first sample). Exit 0 when every step
#   passed, 1 when one failed, 2 on a usage or setup error.
#
# Needs a Docker daemon with the NVIDIA runtime and network access for the weights (HF_TOKEN_FILE is mounted as the token
# when set). The scratch folder must be writable by the image user, as ./models is for compose. Run by the
# coordinator's wave, never in a lane.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

MODELS_DIR=""
IMAGE_TAG=""
GPU=""
MEMORY="96g"
GROUPS_WANTED=()
IMAGE_REPO="${OP_IMAGE_REPO:-davidamacey}"
EXPORT_IMAGE=""
ENGINE_IMAGE=""
CACHE_DIR=""
REPORT=""
PRELOAD_MODEL=""
SKIP_PRELOAD=0
STEP_TIMEOUT=7200
PRELOAD_TIMEOUT=900
SAMPLE_INTERVAL=2
EXECUTOR="${OP_FRAME_ENGINE_EXECUTOR:-auto}"
PRELOAD_LIST=""
PRECISION_VARS=(OP_FRAME_ENGINE_YOLO_PRECISION OP_FRAME_ENGINE_FACES_PRECISION OP_FRAME_ENGINE_ENCODER_PRECISION
    OP_FRAME_ENGINE_OCR_PRECISION OP_FRAME_ENGINE_PE_PRECISION)
ENGINE_ENV=()
NOTE=""

die() {
    echo "install_steps_check: $*" >&2
    exit 2
}

usage() {
    sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
}

need_value() { [[ $# -ge 2 && -n ${2:-} ]] || die "$1 needs a value"; }

parse_args() {
    while (($#)); do
        case "$1" in
            -h | --help)
                usage
                exit 0
                ;;
            --models-dir)
                need_value "$@"
                MODELS_DIR="$2"; shift 2
                ;;
            --image-tag)
                need_value "$@"
                IMAGE_TAG="$2"; shift 2
                ;;
            --gpu)
                need_value "$@"
                GPU="$2"; shift 2
                ;;
            --memory)
                need_value "$@"
                MEMORY="$2"; shift 2
                ;;
            --group)
                need_value "$@"
                GROUPS_WANTED+=("$2"); shift 2
                ;;
            --image-repo)
                need_value "$@"
                IMAGE_REPO="$2"; shift 2
                ;;
            --export-image)
                need_value "$@"
                EXPORT_IMAGE="$2"; shift 2
                ;;
            --engine-image)
                need_value "$@"
                ENGINE_IMAGE="$2"; shift 2
                ;;
            --cache-dir)
                need_value "$@"
                CACHE_DIR="$2"; shift 2
                ;;
            --report)
                need_value "$@"
                REPORT="$2"; shift 2
                ;;
            --executor)
                need_value "$@"
                EXECUTOR="$2"; shift 2
                ;;
            --preload-model)
                need_value "$@"
                PRELOAD_MODEL="$2"; shift 2
                ;;
            --skip-preload)
                SKIP_PRELOAD=1; shift
                ;;
            --step-timeout)
                need_value "$@"
                STEP_TIMEOUT="$2"; shift 2
                ;;
            --preload-timeout)
                need_value "$@"
                PRELOAD_TIMEOUT="$2"; shift 2
                ;;
            --sample-interval)
                need_value "$@"
                SAMPLE_INTERVAL="$2"; shift 2
                ;;
            *) die "unknown option: $1 (see --help)" ;;
        esac
    done
    [[ -n $MODELS_DIR ]] || die "--models-dir is required"
    [[ -n $IMAGE_TAG ]] || die "--image-tag is required"
    [[ -n $GPU ]] || die "--gpu is required"
    [[ $GPU =~ ^[0-9]+$ ]] || die "--gpu must be a GPU index, got: $GPU"
    [[ $MEMORY =~ ^[0-9]+[bkmg]?$ ]] || die "--memory must be a size such as 96g, got: $MEMORY"
    local n
    for n in "$STEP_TIMEOUT" "$PRELOAD_TIMEOUT" "$SAMPLE_INTERVAL"; do
        [[ $n =~ ^[1-9][0-9]*$ ]] || die "timeouts and the sample interval are whole seconds above zero, got: $n"
    done
    [[ $EXECUTOR =~ ^(auto|rust|tensorrt)$ ]] || die "--executor must be auto, rust or tensorrt, got: $EXECUTOR"
    ((${#GROUPS_WANTED[@]})) || GROUPS_WANTED=(yolo)
    [[ -n $EXPORT_IMAGE ]] || EXPORT_IMAGE="$IMAGE_REPO/openprocessor-export:$IMAGE_TAG"
    [[ -n $ENGINE_IMAGE ]] || ENGINE_IMAGE="$IMAGE_REPO/openprocessor-frame-engine:$IMAGE_TAG"
    mkdir -p "$MODELS_DIR"
    MODELS_DIR="$(cd "$MODELS_DIR" && pwd)"
    [[ -n $CACHE_DIR ]] || CACHE_DIR="$MODELS_DIR/../cache"
    mkdir -p "$CACHE_DIR"/{pytorch_models,huggingface,tensorrt_timing,prepared,engines}
    CACHE_DIR="$(cd "$CACHE_DIR" && pwd)"
    [[ -n $REPORT ]] || REPORT="$MODELS_DIR/../install_steps_report.json"
}

# engine_env: ENGINE_ENV, the -e flags of a frame-engine container (what compose's frame-engine service sets).
# The preload is the compose default list narrowed to the models of the selected groups.
engine_env() {
    local default group model name var
    default="$(compose_preload_default "$REPO_ROOT")"
    [[ -n $default ]] || die "docker-compose.yml names no OP_FRAME_ENGINE_PRELOAD default"
    for group in "${GROUPS_WANTED[@]}"; do
        for model in $(model_setup_group_models "$group"); do
            [[ ",$default," == *",$model,"* ]] && PRELOAD_LIST+="${PRELOAD_LIST:+,}$model"
        done
    done
    ENGINE_ENV=(-e OP_FRAME_ENGINE_MODEL_DIR=/models -e "OP_FRAME_ENGINE_PRELOAD=$PRELOAD_LIST"
        -e "OP_FRAME_ENGINE_EXECUTOR=$EXECUTOR")
    for name in "${PRECISION_VARS[@]}"; do
        var="${!name:-}"
        [[ -z $var ]] || ENGINE_ENV+=(-e "$name=$var")
    done
}

# ---------------------------------------------------------------------------
# dc: the compose calls of scripts/lib/model_setup.sh as `docker run`. Only the forms that file uses:
#   dc run --rm --no-deps -T [-w DIR] [--entrypoint CMD] SERVICE ARGS...      SERVICE: model-export, engine-build, frame-engine
# The mounts, environment and limits are those of the services in docker-compose.yml.
# STEP_CONTAINER names the container so the sampler can read its memory; STEP_TIMEOUT bounds it.
# ---------------------------------------------------------------------------
STEP_CONTAINER=""

dc() {
    [[ ${1:-} == run ]] || die "dc: only 'run' is supported, got: ${1:-}"
    shift
    local -a workdir=() entrypoint=()
    while [[ ${1:-} == -* ]]; do
        case "$1" in
            --rm | --no-deps | -T) ;;
            -w)
                workdir=(-w "$2")
                shift
                ;;
            --entrypoint)
                entrypoint=(--entrypoint "$2")
                shift
                ;;
            *) die "dc: unsupported option $1" ;;
        esac
        shift
    done
    local service="${1:?dc: no service}" image
    shift
    local -a opts=(--rm -i --name "$STEP_CONTAINER" --memory "$MEMORY" --memory-swap "$MEMORY"
        --gpus "device=$GPU" --shm-size 8g --ulimit memlock=-1 --ulimit stack=67108864
        -e CUDA_DEVICE_ORDER=PCI_BUS_ID "${workdir[@]}" "${entrypoint[@]}")
    case "$service" in
        model-export)
            image="$EXPORT_IMAGE"
            opts+=(-v "$MODELS_DIR:/app/models" -v "$CACHE_DIR/pytorch_models:/app/pytorch_models"
                -v "$CACHE_DIR/huggingface:/home/appuser/.cache/huggingface"
                -e HF_HOME=/home/appuser/.cache/huggingface -e HF_HUB_CACHE=/home/appuser/.cache/huggingface/hub)
            [[ -n ${HF_TOKEN_FILE:-} ]] && opts+=(-v "$HF_TOKEN_FILE:/run/secrets/op_hf/token:ro" -e HF_TOKEN_PATH=/run/secrets/op_hf/token)
            ;;
        engine-build)
            image="$EXPORT_IMAGE"
            opts+=(-v "$MODELS_DIR:/app/models" -v "$CACHE_DIR/pytorch_models:/app/pytorch_models"
                -v "$CACHE_DIR/tensorrt_timing:/app/cache/tensorrt_timing"
                -v "$CACHE_DIR/prepared:/app/cache/prepared" -v "$CACHE_DIR/engines:/app/cache/engines")
            ;;
        frame-engine)
            image="$ENGINE_IMAGE"
            opts+=(-v "$MODELS_DIR:/models:ro" "${ENGINE_ENV[@]}")
            ;;
        *) die "dc: unknown service $service" ;;
    esac
    local rc=0
    timeout --signal=TERM "$STEP_TIMEOUT" docker run "${opts[@]}" "$image" "$@" || rc=$?
    if ((rc == 124)); then
        docker rm -fv "$STEP_CONTAINER" > /dev/null 2>&1 || true
        echo "install_steps_check: $STEP_CONTAINER passed the ${STEP_TIMEOUT}s step bound" >&2
    fi
    return "$rc"
}

# shellcheck source=../lib/model_setup.sh
source "$REPO_ROOT/scripts/lib/model_setup.sh"
# shellcheck source=../lib/compose_files.sh
source "$REPO_ROOT/scripts/lib/compose_files.sh"

# ---------------------------------------------------------------------------
# Steps, samples and the report
# ---------------------------------------------------------------------------
WORK=""
STEPS_TSV=""
STEP_NO=0

# mem_mib TEXT: the used-memory figure of a `docker stats` MemUsage cell ("1.5GiB / 96GiB"), in MiB.
mem_mib() {
    awk '{
        v = $1; unit = v; sub(/^[0-9.]+/, "", unit); sub(/[^0-9.].*$/, "", v)
        f = (unit == "B") ? 1/1048576 : (unit == "kB" || unit == "KB") ? 1/1024 : (unit == "KiB") ? 1/1024 : \
            (unit == "MB" || unit == "MiB") ? 1 : (unit == "GB" || unit == "GiB") ? 1024 : (unit == "TB" || unit == "TiB") ? 1048576 : 0
        if (v == "" || f == 0) exit 1
        printf "%d\n", v * f + 0.5
    }' <<< "$1"
}

# sample_loop CONTAINER PEAKFILE DONEFILE: every SAMPLE_INTERVAL seconds until DONEFILE exists, keep the highest
# docker-stats memory reading of CONTAINER in PEAKFILE. Each `docker stats` call is bounded (10 s).
sample_loop() {
    local container="$1" peakfile="$2" donefile="$3" cell mib peak=0 seen=0
    while [[ ! -e $donefile ]]; do
        cell="$(timeout 10 docker stats --no-stream --format '{{.MemUsage}}' "$container" 2> /dev/null || true)"
        if [[ -n $cell ]] && mib="$(mem_mib "$cell")"; then
            seen=1
            ((mib > peak)) && peak="$mib"
            echo "$peak" > "$peakfile"
        fi
        sleep "$SAMPLE_INTERVAL"
    done
    ((seen)) || : > "$peakfile"
}

# record NAME MODEL RC SECONDS PEAK
record() { printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" >> "$STEPS_TSV"; }

# run_step NAME MODEL CMD...: runs CMD (a model_setup.sh function), samples its container, records the row.
run_step() {
    local name="$1" model="$2"
    shift 2
    STEP_NO=$((STEP_NO + 1))
    STEP_CONTAINER="opcheck-$$-$STEP_NO"
    local peakfile="$WORK/peak.$STEP_NO" donefile="$WORK/done.$STEP_NO" start rc=0 sampler peak
    : > "$peakfile"
    echo "== $name${model:+ $model}"
    sample_loop "$STEP_CONTAINER" "$peakfile" "$donefile" &
    sampler=$!
    start=$SECONDS
    "$@" || rc=$?
    local secs=$((SECONDS - start))
    : > "$donefile"
    wait "$sampler" || true
    peak="$(< "$peakfile")"
    record "$name" "$model" "$rc" "$secs" "${peak:-null}"
    echo "   exit $rc, ${secs}s, peak ${peak:-n/a} MiB"
    return 0
}

# preflight_runner NAME CMD...: the runner _ms_run_group_steps calls once per step; fails when the step's row did.
preflight_runner() {
    local name="$1"
    shift
    run_step "$name" "" "$@"
    [[ "$(awk -F'\t' -v n="$name" '$1 == n { print $3 }' "$STEPS_TSV")" == 0 ]]
}

# write_report: the TSV into the JSON report.
write_report() {
    python3 -I - "$STEPS_TSV" "$REPORT" "$IMAGE_TAG" "$GPU" "$MEMORY" "$STARTED" "$NOTE" << 'PY'
import json
import sys

tsv, out, tag, gpu, memory, started, note = sys.argv[1:8]
steps = []
for line in open(tsv, encoding="utf-8"):
    name, model, rc, secs, peak = line.rstrip("\n").split("\t")
    steps.append({
        "step": name,
        "model": model or None,
        "exit": int(rc),
        "seconds": int(secs),
        "peak_mib": int(peak) if peak not in ("", "null") else None,
    })
report = {
    "schema": 1,
    "image_tag": tag,
    "gpu": int(gpu),
    "memory": memory,
    "started": started,
    "ok": all(s["exit"] == 0 for s in steps),
    "steps": steps,
}
if note:
    report["note"] = note
with open(out, "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=2)
    fh.write("\n")
PY
}

# split_needed FILE DIR: one file per model in DIR (needed.<model>.jsonl); prints the model names in order.
split_needed() {
    python3 -I - "$1" "$2" << 'PY'
import json
import sys

src, outdir = sys.argv[1:3]
seen = {}
for line in open(src, encoding="utf-8"):
    if not line.strip():
        continue
    seen.setdefault(json.loads(line)["model"], []).append(line.rstrip("\n"))
for model, lines in seen.items():
    with open(f"{outdir}/needed.{model}.jsonl", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(model)
PY
}

# needed_to_file: `engines needed` into $WORK/needed.jsonl (the step's stdout is the request list).
# An empty list is correct only on the rust executor; otherwise the container lacked the settings that name the
# models (or the groups need none), and passing would build and preload nothing.
needed_to_file() {
    _ms_engines_needed > "$WORK/needed.jsonl" || return 1
    [[ -s $WORK/needed.jsonl ]] && return 0
    if [[ $EXECUTOR == rust ]] && ! model_setup_engines_enabled; then
        NOTE="no engines: rust executor"
        return 0
    fi
    echo "install_steps_check: engines needed listed no engine under executor $EXECUTOR for preload" \
        "[$PRELOAD_LIST]: check OP_FRAME_ENGINE_PRELOAD and OP_FRAME_ENGINE_MODEL_DIR reach the container" >&2
    return 1
}

# preload_step MODEL: the frame-engine image serves with only MODEL preloaded; ready when `op-frame-engine health`
# answers inside the container. The container is always removed.
preload_step() {
    local model="$1" deadline=$((SECONDS + PRELOAD_TIMEOUT)) rc=1 running
    docker run -d --rm --name "$STEP_CONTAINER" --memory "$MEMORY" --memory-swap "$MEMORY" \
        --gpus "device=$GPU" --ulimit memlock=-1 -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
        "${ENGINE_ENV[@]}" -e "OP_FRAME_ENGINE_PRELOAD=$model" \
        -v "$MODELS_DIR:/models:ro" "$ENGINE_IMAGE" > /dev/null || return 1
    while ((SECONDS < deadline)); do
        if timeout 20 docker exec "$STEP_CONTAINER" op-frame-engine health > /dev/null 2>&1; then
            rc=0
            break
        fi
        running=$(timeout 10 docker inspect -f '{{.State.Running}}' "$STEP_CONTAINER" 2> /dev/null || true)
        [[ $running == true ]] || break
        sleep "$SAMPLE_INTERVAL"
    done
    docker rm -fv "$STEP_CONTAINER" > /dev/null 2>&1 || true
    return "$rc"
}

main() {
    parse_args "$@"
    command -v docker > /dev/null || die "docker is not installed"
    local image
    for image in "$EXPORT_IMAGE" "$ENGINE_IMAGE"; do
        docker image inspect "$image" > /dev/null 2>&1 || die "image not found locally: $image"
    done
    engine_env
    OP_FRAME_ENGINE_EXECUTOR="$EXECUTOR"
    WORK="$(mktemp -d)"
    STEPS_TSV="$WORK/steps.tsv"
    : > "$STEPS_TSV"
    trap 'rm -rf "$WORK"' EXIT
    STARTED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

    local group model models
    for group in "${GROUPS_WANTED[@]}"; do
        [[ -n "$(model_setup_group_models "$group")" ]] || die "unknown model group: $group"
    done

    # The installer's preflight group (image check, model-repository seed, profile configs), the same step list
    # the installer walks (_ms_run_group_steps), one report row each. A failed one stops the run as it does there:
    # without the seed the repository has no config.pbtxt and `engines needed` cannot read a model.
    if ! _ms_run_group_steps preflight preflight_runner; then
        write_report
        echo "report: $REPORT"
        return 1
    fi

    for group in "${GROUPS_WANTED[@]}"; do
        models="$(model_setup_group_models "$group")"
        for model in $models; do
            run_step weights "$model" _ms_install_weights "$model"
        done
    done

    local rc=0
    run_step needed "" needed_to_file
    rc="$(awk -F'\t' '$1 == "needed" { print $3 }' "$STEPS_TSV")"

    local -a needed_models=()
    if ((rc == 0)); then
        mapfile -t needed_models < <(split_needed "$WORK/needed.jsonl" "$WORK")
        for model in "${needed_models[@]}"; do
            run_step engine "$model" _ms_engines_build_from "$WORK/needed.$model.jsonl"
        done
    fi

    if ((! SKIP_PRELOAD)) && [[ -n $PRELOAD_MODEL || ${#needed_models[@]} -gt 0 ]]; then
        model="${PRELOAD_MODEL:-${needed_models[0]}}"
        run_step preload "$model" preload_step "$model"
    fi

    write_report
    echo "report: $REPORT"
    python3 -I -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["ok"] else 1)' "$REPORT"
}

main "$@"
