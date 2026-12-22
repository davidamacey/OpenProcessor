#!/bin/bash
# =============================================================================
# two_host_s3.sh - the two-host run: one product on two compose projects that share only the bucket, the
# database and the broker (plan 23 card F17b; wave row C2, budget 45 minutes)
# =============================================================================
#   scripts/test/two_host_s3.sh --plan     print the steps and run nothing
#   scripts/test/two_host_s3.sh --run [--from N]   run them from step N (step 4 needs OP_API_KEY of an admin account on host A)
#   scripts/test/two_host_s3.sh --down     remove both projects, their volumes and the run folder
#
# Property under test: no shared file system. Project `op-s3-a` (this script's HOST A: PostgreSQL, Valkey, the API,
# the frame engine, the local S3 server) keeps its data under $ROOT/a; project `op-s3-b` (HOST B: the jobs,
# curation, export and trainer workers) has its own install folder, volumes and data under $ROOT/b and is
# joined to A's compose network as an external network (docker/test/compose.second_host.yml). B has no mount of A's
# data folder; it learns the bucket from its own .env and the database and broker passwords from copies of A's files.
# One machine does it because it is the only one with NVIDIA GPUs for the engine and the trainer. Both hosts use one
# card, OP_S3_GPU (default 2).
#
# Environment (all optional): OP_S3_ROOT (default <repo>/.claude/tmp/two_host_s3), OP_S3_DATA_DIR (the sample photos
# folder, default <repo>/data/samples/coco_car_wheel), OP_TWO_HOST_INSTALL_ARGS (extra installer options, for
# example --image-tag TAG or --release-dir DIR --version vX.Y.Z), OP_S3_GPU, OP_API_KEY.
# Docs read: Docker Compose external networks (https://docs.docker.com/compose/how-tos/networking/), the compose
# merge rules for `!override` (https://docs.docker.com/reference/compose-file/merge/).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="${OP_S3_ROOT:-${REPO}/.claude/tmp/two_host_s3}"
CARD="${OP_S3_GPU:-2}"
A_PROJECT=op-s3-a
B_PROJECT=op-s3-b
A_DIR="${ROOT}/a"
B_DIR="${ROOT}/b"
A_PORT_BASE=4700
A_API_PORT=$((A_PORT_BASE + 3))
SAMPLE_DIR="${OP_S3_DATA_DIR:-${REPO}/data/samples/coco_car_wheel}"
SAMPLE_IN_CONTAINER="/data/source/$(basename "$SAMPLE_DIR")"
BUCKET=openprocessor
S3_ENDPOINT=http://s3-local:9000
B_SERVICES=(jobs-worker curation-detection-worker curation-auto-label-worker cluster-worker model-export-worker curation-trainer)
READY_TIMEOUT_S=600
MARKER=.two_host_s3_run

STEPS=(
    "preflight: docker, GPU ${CARD} visible, neither project exists, the sample photos exist"
    "install A with a local store: setup-openprocessor.sh --dir ${A_DIR} --project ${A_PROJECT} --storage local, frame engine on GPU ${CARD}, not started"
    "start A's services (postgres, valkey, db-migrate, api, frame-engine) and wait for the API"
    "ingest 20 public COCO photos on A (their originals are files of A's local store)"
    "start the local S3 server of A and run: ./openprocessor storage move --to s3://${BUCKET} --yes (copy, verify every SHA-256, switch)"
    "bring up B: its own folder with a copy of A's compose files, secrets and .env (new project name, data folder, GPU ${CARD}), joined to A's network, workers only"
    "check B has no mount of A's data folder, and every original in the bucket read from B has the SHA-256 of its key"
    "ingest the example's photos on A, train on B (the trainer's probe profile, a few epochs), export and promote (scripts/examples/wheel_example_live.py)"
    "read the photos and the promoted model back on A (the example's detect step) and check the originals again from B"
    "report: every step done; no file of A's data folder opened by B"
)

usage() { sed -n '3,20p' "$0" | sed 's/^# \{0,1\}//'; }
log() { printf '== %s\n' "$*"; }
die() {
    printf 'two_host_s3: %s\n' "$*" >&2; exit 1
}

print_plan() {
    local i=1 step
    for step in "${STEPS[@]}"; do
        printf '%2d. %s\n' "$i" "$step"
        i=$((i + 1))
    done
    printf 'budget: 45 minutes; run folder: %s; host A %s, host B %s\n' "$ROOT" "$A_PROJECT" "$B_PROJECT"
}

# dc_a ARGS... / dc_b ARGS...: compose on each host with that host's own folder and env file.
dc_a() {
    local -a files=()
    # shellcheck source=../lib/compose_files.sh
    source "${REPO}/scripts/lib/compose_files.sh"
    compose_file_args "$A_DIR"
    files=("${COMPOSE_FILE_ARGS[@]}")
    docker compose -p "$A_PROJECT" --env-file "${A_DIR}/.env" --project-directory "$A_DIR" "${files[@]}" "$@"
}

dc_b() {
    local -a files=()
    source "${REPO}/scripts/lib/compose_files.sh"
    compose_file_args "$B_DIR"
    files=("${COMPOSE_FILE_ARGS[@]}")
    OP_S3_A_NETWORK="${A_PROJECT}_op_net" COMPOSE_PROFILES=curation,training,export \
        docker compose -p "$B_PROJECT" --env-file "${B_DIR}/.env" --project-directory "$B_DIR" "${files[@]}" \
        -f "${REPO}/docker/test/compose.second_host.yml" "$@"
}

env_get() { awk -v k="$2" '{ i = index($0, "=") } i > 1 && substr($0, 1, i - 1) == k { v = substr($0, i + 1) } END { print v }' "$1"; }

env_put() {
    local file="$1" key="$2" value="$3" tmp
    tmp="$(mktemp "${file}.XXXXXX")"
    {
        grep -v "^${key}=" "$file" || true
        printf '%s=%s\n' "$key" "$value"
    } > "$tmp"
    chmod 600 "$tmp"
    mv -f "$tmp" "$file"
}

wait_for() { # wait_for SECONDS DESCRIPTION COMMAND...: a bounded wait on a signal, never an open loop
    local limit="$1" what="$2"
    shift 2
    local end=$((SECONDS + limit))
    until "$@" > /dev/null 2>&1; do
        ((SECONDS < end)) || die "timed out after ${limit} s waiting for ${what}"
        sleep 5
    done
}

step_preflight() {
    command -v docker > /dev/null || die "docker is not installed"
    nvidia-smi -i "$CARD" --query-gpu=index --format=csv,noheader > /dev/null || die "GPU ${CARD} is not visible"
    local project
    for project in "$A_PROJECT" "$B_PROJECT"; do
        [[ -z "$(docker ps -aq --filter "label=com.docker.compose.project=${project}")" ]] \
            || die "compose project ${project} already has containers; run --down first"
    done
    [[ -d "${SAMPLE_DIR}/train/images" ]] || die "no sample photos under ${SAMPLE_DIR}: run make sample-coco-cars-train"
}

step_install_a() {
    mkdir -p "$ROOT"
    : > "${ROOT}/${MARKER}"
    # shellcheck disable=SC2086
    "${REPO}/setup-openprocessor.sh" --unattended --dir "$A_DIR" --project "$A_PROJECT" --storage local \
        --tiers core,curation,trainer --port-base "$A_PORT_BASE" --data-dir "${A_DIR}/data" \
        --source-root "$(dirname "$SAMPLE_DIR")" --no-start \
        ${OP_TWO_HOST_INSTALL_ARGS:-}
    env_put "${A_DIR}/.env" FRAME_ENGINE_GPU_ID "$CARD"
    env_put "${A_DIR}/.env" API_GPU_ID "$CARD"
}

step_start_a() {
    dc_a up -d --wait postgres valkey db-migrate api frame-engine
    wait_for "$READY_TIMEOUT_S" "the API of host A" curl -fsS "http://localhost:${A_API_PORT}/live"
}

need_key() {
    [[ -n "${OP_API_KEY:-}" ]] || die "set OP_API_KEY to an admin API key of host A (sign in with ${A_DIR}/openprocessor user setup-link, make a key), then resume with: --run --from $1"
}

step_ingest_before() {
    need_key 4
    "${REPO}/.venv/bin/python" "${REPO}/scripts/test/two_host_s3_checks.py" ingest --api "http://localhost:${A_API_PORT}" \
        --container-dir "$SAMPLE_IN_CONTAINER" --data-dir "$SAMPLE_DIR" --count 20
}

step_move() {
    local secrets="${A_DIR}/secrets" name
    for name in storage_s3_local/root_user:16 storage_s3_local/root_password:32 storage_s3/access_key_id:20 storage_s3/secret_access_key:40; do
        [[ -s "${secrets}/${name%:*}" ]] || (umask 077 && head -c 1024 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | cut -c1-"${name#*:}" > "${secrets}/${name%:*}")
    done
    # The local S3 server makes its bucket and application user from OP_STORAGE_URL, so that one variable
    # is given to the two setup services for this start; the store of A stays local until the move.
    OP_STORAGE_URL="s3://${BUCKET}" dc_a --profile s3local up -d --wait s3-local s3-local-setup
    OP_ALLOW_HTTP_STORAGE=1 "${A_DIR}/openprocessor" storage move --to "s3://${BUCKET}" --storage-endpoint "$S3_ENDPOINT" \
        --storage-access-key-id-file "${secrets}/storage_s3/access_key_id" \
        --storage-secret-key-file "${secrets}/storage_s3/secret_access_key" --yes
    # The endpoint is A's own bucket server, so the installer reads A as `local-s3`: its profile must start with A.
    case ",$(env_get "${A_DIR}/.env" COMPOSE_PROFILES)," in
        *,s3local,*) ;;
        *) env_put "${A_DIR}/.env" COMPOSE_PROFILES "$(env_get "${A_DIR}/.env" COMPOSE_PROFILES),s3local" ;;
    esac
    stop_a_workers
}

# The move starts the whole stack again; host A keeps only what the run gives it, so B's workers do the work.
stop_a_workers() {
    local svc
    local -a stop=()
    while IFS= read -r svc; do
        case "$svc" in
            postgres | valkey | api | api-py | frame-engine | s3-local) ;;
            *) stop+=("$svc") ;;
        esac
    done < <(dc_a --profile s3local ps --status running --services)
    ((${#stop[@]} == 0)) || dc_a --profile s3local stop "${stop[@]}"
}

step_bring_up_b() {
    mkdir -p "$B_DIR"/{data/store,models}
    mkdir -p "${B_DIR}/deploy"
    cp -a "${A_DIR}/docker-compose.yml" "${B_DIR}/"
    cp -a "${A_DIR}/deploy/compose" "${B_DIR}/deploy/"
    cp -a "${A_DIR}/secrets" "${B_DIR}/secrets"
    cp -a "${A_DIR}/.env" "${B_DIR}/.env"
    env_put "${B_DIR}/.env" COMPOSE_PROJECT_NAME "$B_PROJECT"
    env_put "${B_DIR}/.env" OP_DATA_DIR "${B_DIR}/data"
    env_put "${B_DIR}/.env" API_GPU_ID "$CARD"
    env_put "${B_DIR}/.env" OP_TRAIN_GPU_ORDER "$CARD"
    # B's tier workers read the bucket and database through A's service names; it publishes no port.
    dc_b up -d --wait "${B_SERVICES[@]}"
}

b_mounts_of_a() {
    local cid
    for cid in $(dc_b ps -q); do
        docker inspect --format '{{range .Mounts}}{{.Source}}{{"\n"}}{{end}}' "$cid"
    done | grep -F "$A_DIR" || true
}

step_isolation_check() {
    local shared
    shared="$(b_mounts_of_a)"
    [[ -z "$shared" ]] || die "host B mounts a path of host A's folder: ${shared}"
    originals_from_b
}

originals_from_b() {
    dc_b run --rm --no-deps -T -w /app -e PYTHONPATH=/app \
        -v "${REPO}/scripts/test/two_host_s3_checks.py:/tmp/two_host_s3_checks.py:ro" \
        jobs-worker python /tmp/two_host_s3_checks.py originals
}

step_application() {
    need_key 8
    "${REPO}/.venv/bin/python" "${REPO}/scripts/examples/wheel_example_live.py" --api "http://localhost:${A_API_PORT}" \
        --data-dir "$SAMPLE_DIR" --container-dir "$SAMPLE_IN_CONTAINER" --gpu "$CARD" --epochs 3 \
        --results "${ROOT}/results.json"
}

step_down() {
    [[ ! -f "${B_DIR}/.env" ]] || dc_b down -v --remove-orphans || true
    [[ ! -f "${A_DIR}/.env" ]] || dc_a --profile s3local down -v --remove-orphans || true
    # OP_S3_ROOT comes from the environment: only a folder this script made (it holds the marker) or the default is removed.
    if [[ -d "$ROOT" ]]; then
        [[ "$ROOT" == "${REPO}/.claude/tmp/"* || -f "${ROOT}/${MARKER}" ]] || die "refusing to remove ${ROOT}: it is not under ${REPO}/.claude/tmp/ and holds no ${MARKER}"
        rm -rf "$ROOT"
    fi
}

run_all() {
    local from="${1:-1}" i=0 fn
    for fn in step_preflight step_install_a step_start_a step_ingest_before step_move step_bring_up_b \
        step_isolation_check step_application originals_from_b; do
        i=$((i + 1))
        ((i >= from)) || continue
        log "step ${i}: ${STEPS[$((i - 1))]}"
        "$fn"
    done
    log "${STEPS[9]}"
    log "PASS: every step done; host B had no mount of ${A_DIR}"
}

case "${1:-}" in
    --plan) print_plan ;;
    --run)
        if [[ "${2:-}" == --from ]]; then run_all "${3:?--from needs a step number}"; else run_all; fi
        ;;
    --down) step_down ;;
    -h | --help) usage ;;
    *)
        usage >&2; exit 2
        ;;
esac
