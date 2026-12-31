#!/bin/bash
# Start or remove one standalone frame engine for benchmarking, and wait until it is healthy.
#
#   engine_up.sh [up] --image TAG --gpu N --models DIR --photo-data DIR --video-data DIR [options]
#   engine_up.sh down [--name NAME]
#
#   --image TAG          the frame-engine image                                     (BENCH_IMAGE)
#   --gpu N              the card, by PCI bus order                                 (BENCH_GPU)
#   --models DIR         the model repository, mounted read-only at /models         (BENCH_MODELS)
#   --photo-data DIR     the public photo set, read-only at /data/keys/bench        (BENCH_PHOTO_DATA)
#   --video-data DIR     the public video set, read-only at /bench-data             (BENCH_VIDEO_DATA)
#   --name NAME          container name, the store volume is NAME-store             (BENCH_NAME)
#   --port-base N        gRPC on N, /metrics on N+1, video gRPC on N+2, loopback    (BENCH_PORT_BASE)
#   --project NAME       compose project label of the container (op-perfbase)
#   --env KEY=VALUE      one more engine setting, repeatable; it wins over the default
#   --overlay MODEL=DIR  mount DIR read-only over the folder of one model, repeatable
#
# `down` removes the container and its store volume. It refuses a container this script did not start.
set -euo pipefail
# shellcheck source-path=SCRIPTDIR source=lib.sh
source "$(dirname "$0")/lib.sh"

action=up
if [[ ${1:-} == up || ${1:-} == down ]]; then
    action=$1
    shift
fi

image=${BENCH_IMAGE:-} gpu=${BENCH_GPU:-} models=${BENCH_MODELS:-}
photo_data=${BENCH_PHOTO_DATA:-} video_data=${BENCH_VIDEO_DATA:-}
project=op-perfbase
extra_env=() overlays=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --image)
            image=${2:?--image needs a tag}
            shift 2
            ;;
        --gpu)
            gpu=${2:?--gpu needs a number}
            shift 2
            ;;
        --models)
            models=${2:?--models needs a folder}
            shift 2
            ;;
        --photo-data)
            photo_data=${2:?--photo-data needs a folder}
            shift 2
            ;;
        --video-data)
            video_data=${2:?--video-data needs a folder}
            shift 2
            ;;
        --name)
            ENGINE_NAME=${2:?--name needs a name}
            shift 2
            ;;
        --port-base)
            PORT_BASE=${2:?--port-base needs a number}
            shift 2
            ;;
        --project)
            project=${2:?--project needs a name}
            shift 2
            ;;
        --env)
            extra_env+=(-e "${2:?--env needs KEY=VALUE}")
            shift 2
            ;;
        --overlay)
            overlays+=("${2:?--overlay needs MODEL=DIR}")
            shift 2
            ;;
        --help | -h)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1 (see --help)"
            ;;
    esac
done

volume=$ENGINE_NAME-store

if [[ $action == down ]]; then
    if docker container inspect "$ENGINE_NAME" > /dev/null 2>&1; then
        owner=$(docker container inspect --format '{{index .Config.Labels "op.bench.kit"}}' "$ENGINE_NAME")
        [[ $owner == "${KIT_LABEL#*=}" ]] || die "$ENGINE_NAME was not started by this kit: not removed"
        docker rm -fv "$ENGINE_NAME" > /dev/null
    fi
    if docker volume inspect "$volume" > /dev/null 2>&1; then
        docker volume rm "$volume" > /dev/null
    fi
    exit 0
fi

[[ -n $image && -n $gpu && -n $models && -n $photo_data && -n $video_data ]] \
    || die "up needs --image, --gpu, --models, --photo-data and --video-data (see --help)"
# Docker reads a relative -v source as a volume name, so every folder is made absolute.
models=$(realpath -e "$models")
photo_data=$(realpath -e "$photo_data")
video_data=$(realpath -e "$video_data")
mounts=(-v "$models:/models:ro")
for overlay in "${overlays[@]}"; do
    [[ $overlay == ?*=?* ]] || die "--overlay needs MODEL=DIR, got: $overlay"
    folder=$(realpath -e "${overlay#*=}")
    mounts+=(-v "$folder:/models/${overlay%%=*}:ro")
done

preload=yolo26_small_trt,scrfd_10g_bnkps_uint8,arcface_w600k_r50_uint8,facemesh_v2,blendshape_v2
preload+=,paddleocr_det_trt_uint8,paddleocr_rec_trt_uint8,pe_image_encoder,pe_text_encoder,pe_crop_encoder
# the models that only the single-task plans of make_plans.py name
preload+=,yolo26_small_pose,yolov11_small_trt_end2end,plate_reader

# The door of a shared engine: the load client (bench-bulk), a person's app and another app in bulk (the fairness
# row), all operators because the load client and the fairness row call ModelInfer. An image
# built before the door ignores the setting. A secret already written is kept, so a second engine shares it.
(umask 077 && mkdir -p "$BENCH_CLIENT_DIR")
clients=$BENCH_CLIENT_DIR/clients.toml
: > "$clients"
for spec in bench-bulk:bulk:128 bench-person:interactive:4 bench-app:bulk:32; do
    IFS=: read -r client max_class max_in_flight <<< "$spec"
    secret=$BENCH_CLIENT_DIR/$client
    [[ -s $secret ]] || head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$secret"
    printf '[[client]]\nname = "%s"\nsecret_file = "/run/bench-clients/%s"\nmax_class = "%s"\n' \
        "$client" "$client" "$max_class" >> "$clients"
    printf 'max_in_flight = %s\nmounts = ["landing", "source", "projects"]\noperator = true\n\n' \
        "$max_in_flight" >> "$clients"
    mounts+=(-v "$secret:/run/bench-clients/$client:ro")
done
# The engine refuses a secret that other users can read; its image runs as uid 1000, which must own these files.
chmod 600 "$clients" "$BENCH_CLIENT_DIR/bench-bulk" "$BENCH_CLIENT_DIR/bench-person" "$BENCH_CLIENT_DIR/bench-app"
mounts+=(-v "$clients:/run/bench-clients/clients.toml:ro")

docker run -d --name "$ENGINE_NAME" \
    --label "com.docker.compose.project=$project" --label "$KIT_LABEL" --label "op.bench.gpu=$gpu" \
    --init --gpus "\"device=$gpu\"" --ulimit memlock=-1 --shm-size 64m \
    -p "127.0.0.1:$PORT_BASE:8001" -p "127.0.0.1:$((PORT_BASE + 1)):8002" -p "127.0.0.1:$((PORT_BASE + 2)):50051" \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e NVIDIA_DRIVER_CAPABILITIES=compute,video,utility \
    -e OP_FRAME_ENGINE_MODEL_DIR=/models -e "OP_FRAME_ENGINE_PRELOAD=$preload" \
    -e OP_FRAME_ENGINE_POOL_MIB=4096 -e OP_FRAME_ENGINE_LANES=16 -e OP_FRAME_ENGINE_WORKERS=16 \
    -e OP_FRAME_ENGINE_BUDGET_MIB=2048 -e OP_FRAME_ENGINE_INPUT_MIB=1024 -e OP_FRAME_ENGINE_MAX_IN_FLIGHT=128 \
    -e OP_FRAME_ENGINE_CROP_MAX_SIDE=0 \
    -e OP_FRAME_ENGINE_LANDING_ROOT=/data/store/landing -e OP_FRAME_ENGINE_SOURCE_ROOT=/data/keys \
    -e OP_STORAGE_URL=file:///data/store \
    -e OP_FRAME_ENGINE_CLIENTS_FILE=/run/bench-clients/clients.toml \
    -e OP_VIDEO_ENGINE_PORT=50051 -e OP_VIDEO_MEDIA_ROOTS=/bench-data \
    "${extra_env[@]}" \
    "${mounts[@]}" \
    -v "$volume:/data/store" \
    -v "$photo_data:/data/keys/bench:ro" \
    -v "$video_data:/bench-data:ro" \
    "$image" --pipeline gpu > /dev/null

for _ in $(seq 1 150); do
    state=$(docker inspect --format '{{.State.Running}} {{.State.Health.Status}}' "$ENGINE_NAME")
    case $state in
        "true healthy")
            echo "$ENGINE_NAME is healthy on port $PORT_BASE"
            exit 0
            ;;
        false*)
            docker logs --tail 5 "$ENGINE_NAME" 2>&1 | cut -c1-300 >&2
            die "$ENGINE_NAME exited"
            ;;
    esac
    sleep 2
done
die "$ENGINE_NAME is not healthy after 300 s"
