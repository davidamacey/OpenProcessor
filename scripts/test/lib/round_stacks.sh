# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# Phase 2 of scripts/test/round.sh: the tiers that need a compose stack or a card of their own (plan 20 section
# 5.2), and phase 1's GPU 0 track. Every stack is the live harness (docker/test/compose.yml on the built round
# images, docker/test/compose.built.yml) under its own project name and its own 147xx port base, started by one
# stage, used by its tiers, brought down by another with `down -v --remove-orphans`.
#
# The compose file list and profiles of a stack come from tests/live/conftest.py (`compose_file_args`,
# `compose_profile_args`), the helpers the live tests use, so the stack and the tests cannot disagree; they
# read OP_TEST_IMAGE_TAG and VERIFY_COMPOSE_OVERLAYS (comma separated names inside docker/test).
# Compose: https://docs.docker.com/compose/how-tos/multiple-compose-files/merge/ and `docker compose up --wait`
# (https://docs.docker.com/reference/cli/docker/compose/up/).

# _stack_exports NAME BASE OVERLAYS: the variables of one harness stack, as shell text for a step.
_stack_exports() {
    local name=$1 base=$2 overlays=$3
    printf 'export VERIFY_COMPOSE_PROJECT=%s VERIFY_CONTAINER_PREFIX=%s VERIFY_API_PORT=%s VERIFY_FAKE_VLM_PORT=%s VERIFY_CROPWRIGHT_PORT=%s ' \
        "$name" "$name" "$((base + 1))" "$((base + 4))" "$((base + 5))"
    printf 'VERIFY_DATA_DIR=%q OP_TEST_IMAGE_TAG=%s VERIFY_COMPOSE_OVERLAYS=%q ' "$OUT/stacks/$name" "$ROUND_IMAGE_TAG" "$overlays"
    printf 'VERIFY_API_URL=http://127.0.0.1:%s VERIFY_FAKE_VLM_URL=http://127.0.0.1:%s' "$((base + 1))" "$((base + 4))"
    # the stack that keeps the product's own store on S3 takes direct uploads (plan 20 P-C8, tier py-live-s3)
    [[ $overlays == *compose.store-s3.yml* ]] && printf ' OP_UPLOAD_DIRECT=true'
    return 0
}

# The `-f` and `--profile` arguments of the stack, into the array F.
_stack_args='mapfile -t F < <("'"$PY"'" -c '"'"'import os, sys; sys.path.insert(0, "tests")
from live.conftest import compose_file_args, compose_profile_args
sys.stdout.writelines(a + "\n" for a in [*compose_file_args(os.environ), *compose_profile_args(os.environ)])'"'"')'

# _stack_up NAME BASE OVERLAYS [GPU_ID]: the stack, waited healthy (compose --wait), its data folder fresh.
_stack_up() {
    local name=$1 base=$2 overlays=$3 gpu=${4:-}
    local gpu_env=''
    [[ -n $gpu ]] && gpu_env="export OP_TEST_GPU_ID=$gpu OP_TEST_MODELS=\"\${OP_TRT_TEST_MODELS:-}\";"
    step_sh up 5400 "set -e; $(_stack_exports "$name" "$base" "$overlays"); $gpu_env rm -rf \"\$VERIFY_DATA_DIR\"; mkdir -p \"\$VERIFY_DATA_DIR\"; $_stack_args; docker compose -p $name \"\${F[@]}\" up -d --no-build --wait --wait-timeout 1800"
}

_stack_down() {
    local name=$1 base=$2 overlays=$3
    step_sh down 900 "set -e; $(_stack_exports "$name" "$base" "$overlays"); $_stack_args; docker compose -p $name \"\${F[@]}\" down -v --remove-orphans; rm -rf \"\$VERIFY_DATA_DIR\""
    mark_down "$name"
}

# _stack_pytest NAME BASE OVERLAYS TIMEOUT_S [pytest args...]: the tier's selection against the stack, host-side.
_stack_pytest() {
    local name=$1 base=$2 overlays=$3 timeout_s=$4 expr junit paths
    shift 4
    expr=$(tier_get "$CUR_TIER" select)
    junit="$OUT/$(tier_get "$CUR_TIER" junit)"
    paths=$(tier_get "$CUR_TIER" paths | paste -sd' ' -)
    step_sh pytest "$timeout_s" "$(_stack_exports "$name" "$base" "$overlays"); $(ids_collect_text "$CUR_TIER" "$paths" "$expr") && exec \"$PY\" -m pytest $paths -q --no-cov -rs -p no:cacheprovider -m '$expr' --junitxml='$junit' $*"
}

# -- GPU 0, phase 1 ------------------------------------------------------------------------------------------

# The device tests of the Rust engine on card 0 from the one all-features archive, with the inputs of the host
# (gpu_device_tests.sh, plan 20 decision 7 and 8; its own JUnit file is the tier's).
tier_rust_gpu_device() {
    ids_nextest gpu
    step_sh runner 28800 "scripts/test/gpu_device_tests.sh --gpu 0 --env-file '$INPUTS_FILE' --archive '$OUT/archives/gpu.tar.zst' --junit '$OUT/$(tier_get rust-gpu-device junit)' --log '$OUT/rust-gpu-device.runner.log'"
}

# The real-weights writers of every native model and the judges that compare them (plan 20 R-P1): one JUnit case
# per model from the judge's exit code (run_real.py, lane v8-ti-parity).
tier_native_parity_real() {
    step run-real 14400 "$PY" scripts/native_parity/run_real.py --gpu 0 --env-file "$INPUTS_FILE" \
        --archive "$OUT/archives/gpu.tar.zst" --junit "$OUT/$(tier_get native-parity-real junit)"
}

track_gpu0() {
    tier_run rust-gpu-device
    tier_run native-parity-real
}

# -- stack-gpu: the real engine on GPU 1 ----------------------------------------------------------------------

_gpu_stack_up() { _stack_up op-r3-gpu 14780 compose.real-engine.yml 1; }
_gpu_stack_down() { _stack_down op-r3-gpu 14780 compose.real-engine.yml; }

# tests/gpu drives the engine over gRPC; the port is internal in compose, so the run reaches the container by its
# address on the harness network (docker/test/README.md, "GPU tier").
tier_py_gpu() {
    local junit expr
    junit="$OUT/$(tier_get py-gpu junit)"
    expr=$(tier_get py-gpu select)
    step_sh pytest 7200 "set -e; addr=\$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' \$(docker ps -q --filter label=com.docker.compose.project=op-r3-gpu --filter label=com.docker.compose.service=frame-engine)):50051; export OP_TEST_FRAME_ENGINE_GRPC=\$addr OP_TEST_MODEL_GRPC=\$addr; $(ids_collect_text py-gpu tests/gpu "$expr") && exec \"$PY\" -m pytest tests/gpu -q --no-cov -rs -p no:cacheprovider -m '$expr' --junitxml='$junit'"
}

# The native-engine-answers-equal test of op_engine_client (feature stack-tests) against the real-engine stack.
tier_rust_stack() {
    _nextest stack-tests stack-tests 3600
    junit_nextest stack-tests
}

# The converters and exports run inside the export image, which pins the packages they need (Dockerfile target
# `export`); the repo is mounted read-only, each input that is an absolute path is mounted read-only at the same path.
tier_py_export() {
    local env_args=() mounts=() name value
    for name in "${INPUT_NAMES[@]}"; do
        env_args+=(-e "$name")
        value=${!name}
        [[ $value == /* ]] && mounts+=(-v "$value:$value:ro")
    done
    local expr
    expr=$(tier_get py-export select)
    stepn pytest 14400 docker run --rm --gpus device=1 --user "$(id -u):$(id -g)" \
        -v "$ROOT:/repo:ro" -v "$OUT:/out" ${mounts[@]+"${mounts[@]}"} -w /repo \
        -e PYTHONDONTWRITEBYTECODE=1 -e OP_GATE_STRICT=1 ${env_args[@]+"${env_args[@]}"} \
        "$(round_image export)" \
        bash -c "python3 -m pytest --collect-only -q -p no:cacheprovider -o addopts= tests/export -m '$expr' | grep '::' > /out/ids_py-export.txt && test -s /out/ids_py-export.txt && exec python3 -m pytest tests/export -q --no-cov -rs -p no:cacheprovider -m '$expr' --junitxml=/out/$(tier_get py-export junit)"
}

track_stack_gpu() {
    if tier_selected py-gpu || tier_selected rust-stack; then
        stage_run stack-gpu-up _gpu_stack_up op-r3-gpu
        tier_run py-gpu
        tier_run rust-stack
        stage_run stack-gpu-down _gpu_stack_down
    fi
    tier_run py-export
}

# -- stack-live: stub engine, then the S3 overlays ------------------------------------------------------------

_live_stack_up() { _stack_up op-r3-live 14760 ''; }
_live_stack_down() { _stack_down op-r3-live 14760 ''; }
_s3_stack_up() { _stack_up op-r3-s3 14770 compose.s3.yml,compose.store-s3.yml; }
_s3_stack_down() { _stack_down op-r3-s3 14770 compose.s3.yml,compose.store-s3.yml; }

# The parallel part runs on four workers; the stack-acting modules (live_serial) run one by one after it.
tier_py_live() { _stack_pytest op-r3-live 14760 '' 14400 -n 4; }
tier_py_live_serial() { _stack_pytest op-r3-live 14760 '' 14400 -p no:xdist; }
tier_py_live_s3() { _stack_pytest op-r3-s3 14770 compose.s3.yml,compose.store-s3.yml 7200 -p no:xdist; }

# The S3 store tests of op_storage (feature s3-tests) against the S3 server of this stack.
tier_rust_s3() {
    _nextest s3-tests s3-tests 3600 OP_TEST_S3_BUCKET=op-store-test
    junit_nextest s3-tests
}

track_stack_live() {
    if tier_selected py-live || tier_selected py-live-serial; then
        stage_run stack-live-up _live_stack_up op-r3-live
        tier_run py-live
        tier_run py-live-serial
        stage_run stack-live-down _live_stack_down
    fi
    if tier_selected py-live-s3 || tier_selected rust-s3; then
        stage_run stack-s3-up _s3_stack_up op-r3-s3
        tier_run py-live-s3
        tier_run rust-s3
        stage_run stack-s3-down _s3_stack_down
    fi
}

# -- image ---------------------------------------------------------------------------------------------------

# The tests that read built images: the render licence, the trainer's imports, the psycopg implementation.
tier_py_image() {
    local expr junit
    expr=$(tier_get py-image select)
    junit="$OUT/$(tier_get py-image junit)"
    step collect-ids 3600 env "GATE_PYTHON=$PY" scripts/dev/gate_collect_ids.sh py-image "$OUT" tests/ -m "$expr"
    step pytest 3600 env "OP_LIBRARY_RENDER_IMAGE=$(round_image library_render)" "OP_API_IMAGE=$(round_image api)" "OP_TRAINER_IMAGE=$(round_image trainer)" \
        "$PY" -m pytest tests/ -q --no-cov -rs -p no:cacheprovider -m "$expr" --junitxml="$junit"
}

track_image() { tier_run py-image; }

# -- db-scale ------------------------------------------------------------------------------------------------

# The chapter 2 gate at one million photos (scripts/validation/ch2_gate.sh): seed, rebuild, load, plans, schema, in
# its own harness database (compose project op-r3-scale) that the superuser URL OP_R3_SCALE_DATABASE_URL names.
tier_db_scale() {
    step_sh_pinned gate 28800 "export OP_TEST_DATABASE_URL=\"\$OP_R3_SCALE_DATABASE_URL\"; exec scripts/validation/ch2_gate.sh --project r3-scale --rows 1000000 --compose-project op-r3-scale"
    junit_steps
}
