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

# The card of the stack on real engines: the 12 GB GPU 1, so it runs the small footprint an install picks there (#510).
_GPU_STACK_CARD=1
# The GPU profile an install of that card gets: its engines and configs are the view of this profile.
_GPU_STACK_PROFILE=small

# _card_models: the model repository of the real-engine stack, the view of its card's profile beside the test
# repository (scripts/test/profile_test_models.sh), so it outlives the round.
_card_models() {
    local models
    models=$(input_value OP_TRT_TEST_MODELS)
    models=${models:-<OP_TRT_TEST_MODELS>}
    printf '%s-%s' "${models%/}" "$_GPU_STACK_PROFILE"
}

# _stack_exports NAME BASE OVERLAYS: the variables of one harness stack, as shell text for a step.
_stack_exports() {
    local name=$1 base=$2 overlays=$3
    printf 'export VERIFY_COMPOSE_PROJECT=%s VERIFY_CONTAINER_PREFIX=%s VERIFY_API_PORT=%s VERIFY_FAKE_VLM_PORT=%s VERIFY_CROPWRIGHT_PORT=%s ' \
        "$name" "$name" "$((base + 1))" "$((base + 4))" "$((base + 5))"
    printf 'VERIFY_DATA_DIR=%q OP_TEST_IMAGE_TAG=%s VERIFY_COMPOSE_OVERLAYS=%q ' "$OUT/stacks/$name" "$ROUND_IMAGE_TAG" "$overlays"
    printf 'VERIFY_API_URL=http://127.0.0.1:%s VERIFY_FAKE_VLM_URL=http://127.0.0.1:%s' "$((base + 1))" "$((base + 4))"
    # the stack that keeps the product's own store on S3 takes direct uploads (plan 20 P-C8, tier py-live-s3); its S3
    # server's host port is moved into the stack's own block (docker/test/compose.s3.yml reads S3TEST_PORT, default 5392).
    # OP_STORAGE_S3_PUBLIC_ENDPOINT is the S3 address the uploading client reaches when it is not the store's endpoint
    # (INSTALLATION.md, --s3-public-endpoint): here the host, through that published port. Unset, the API signed for
    # http://minio:9000, a name only the stack's network resolves (round RR5 audit).
    [[ $overlays == *compose.store-s3.yml* ]] && printf ' OP_UPLOAD_DIRECT=true OP_STORAGE_S3_PUBLIC_ENDPOINT=http://127.0.0.1:%s' "$((base + 2))"
    [[ $overlays == *compose.s3.yml* ]] && printf ' S3TEST_PORT=%s' "$((base + 2))"
    # compose.real-engine.yml refuses to parse without the model folder, so up, exec and down all need these; the card
    # is also the one compose.media-gpu.yml gives the media worker
    [[ $overlays == *compose.real-engine.yml* || $overlays == *compose.media-gpu.yml* ]] && printf ' OP_TEST_GPU_ID=%s' "$_GPU_STACK_CARD"
    if [[ $overlays == *compose.real-segmenter.yml* ]]; then
        local sam3
        sam3=$(input_value OP_TEST_SAM3_DIR)
        printf ' OP_TEST_SAM3_DIR=%q SEGMENTER_GPU_ID=%s' "${sam3:-<OP_TEST_SAM3_DIR>}" "$SEGMENTER_CARD"
    fi
    [[ $overlays == *compose.real-engine.yml* ]] && printf ' OP_TEST_MODELS=%q' "$(_card_models)"
    [[ $overlays == *compose.scale-db.yml* ]] && printf ' VERIFY_POSTGRES_PORT=%s' "$SCALE_PG_PORT"
    # the Python API beside the front, for the differential runner (compose.py-api.yml, tier py-differential)
    [[ $overlays == *compose.py-api.yml* ]] && printf ' VERIFY_PY_API_PORT=%s' "$((base + 3))"
    return 0
}

# The `-f` and `--profile` arguments of the stack, into the array F.
_stack_args='mapfile -t F < <("'"$PY"'" -c '"'"'import os, sys; sys.path.insert(0, "tests")
from live.conftest import compose_file_args, compose_profile_args
sys.stdout.writelines(a + "\n" for a in [*compose_file_args(os.environ), *compose_profile_args(os.environ)])'"'"')'

# _stack_up NAME BASE OVERLAYS [SERVICES] [AFTER]: the stack, waited healthy (compose --wait), its data folder
# fresh. SERVICES (words) limit what `up` starts, AFTER is shell text that must succeed once it is up. The recipe that
# takes it down is written first (register_down), so a failed `up`, an interrupt or a crash still tears it down.
_stack_up() {
    local name=$1 base=$2 overlays=$3 services=${4:-} after=${5:-}
    local residency=''
    # A stack on a card runs the residency a fresh install picks for that card (card_residency.sh: the installer's
    # footprint rule gives OP_MODEL_PRELOAD; on the 12 GB GPU 1 the `small` footprint, #510).
    # An assignment, not `eval "$(...)"`, so that a failure to read them fails the step under `set -e`.
    [[ $overlays == *compose.real-engine.yml* ]] \
        && residency="residency=\$(scripts/test/lib/card_residency.sh $_GPU_STACK_CARD); eval \"\$residency\"; "
    register_down "$name" "$(_stack_down_text "$name" "$base" "$overlays")"
    # A fresh data folder is a new database: the owner key of an earlier stack of this name no longer signs in.
    step_sh up 5400 "set -e; $(_stack_exports "$name" "$base" "$overlays"); $residency rm -rf \"\$VERIFY_DATA_DIR\" \"$(keys_dir "$name")\"; mkdir -p \"\$VERIFY_DATA_DIR\"; $_stack_args; $(_stack_up_text "$name" "$services")${after:+; $after}"
}

# `up --wait` of the stack; when it fails, the state of every container (`ps -a`, with the exit codes) and the last
# lines of the logs of the services it was asked for (all of them when none was named) are printed before the step
# fails, so the log of the step names the service that did not come up.
_stack_up_text() {
    local name=$1 services=$2
    printf 'docker compose -p %s "${F[@]}" up -d --no-build --wait --wait-timeout 1800 %s || { rc=$?; ' "$name" "$services"
    printf 'echo "== up failed (rc=$rc): containers"; docker compose -p %s "${F[@]}" ps -a; ' "$name"
    printf 'echo "== up failed: logs (last 100 lines per service)"; docker compose -p %s "${F[@]}" logs --no-color --tail 100 %s; exit $rc; }' "$name" "$services"
}

_stack_down_text() {
    local name=$1 base=$2 overlays=$3
    printf 'set -e; %s; %s; docker compose -p %s "${F[@]}" down -v --remove-orphans; rm -rf "$VERIFY_DATA_DIR"' \
        "$(_stack_exports "$name" "$base" "$overlays")" "$_stack_args" "$name"
}

# The stack goes down; it is marked down, and its recipe dropped, only when `down` succeeded.
_stack_down() {
    local name=$1 base=$2 overlays=$3
    step_sh down 900 "$(_stack_down_text "$name" "$base" "$overlays")"
    if ((LAST_RC == 0)); then
        mark_down "$name"
        [[ $DRY == 1 ]] || rm -f "$OUT/.down/$name.sh"
    fi
}

# _stack_owner_key NAME BASE: the owner's key of the stack, made through the product's own setup-link command and
# routes (round_owner_key.py), into keys/<name>/ (mode 600). The tiers that call the API read it from there.
_stack_owner_key() {
    local name=$1 base=$2 overlays=$3 url
    url="http://127.0.0.1:$((base + 1))"
    step_sh key 900 "set -e; $(_stack_exports "$name" "$base" "$overlays"); $_stack_args; exec \"$PY\" scripts/test/lib/round_owner_key.py --base-url $url --out-dir $(printf '%q' "$(keys_dir "$name")") --setup-cmd docker compose -p $name \"\${F[@]}\" exec -T api python -m scripts.admin.users setup-link --no-web-app --api-url $url"
}

# _stack_pytest NAME BASE OVERLAYS TIMEOUT_S [pytest args...]: the tier's selection against the stack, host-side.
# `_stack_env` (assignments as shell text, set by the caller) is exported for the tests as well.
_stack_pytest() {
    local name=$1 base=$2 overlays=$3 timeout_s=$4 expr junit paths
    shift 4
    expr=$(tier_get "$CUR_TIER" select)
    junit="$OUT/$(tier_get "$CUR_TIER" junit)"
    paths=$(tier_get "$CUR_TIER" paths | paste -sd' ' -)
    step_sh pytest "$timeout_s" "$(_stack_exports "$name" "$base" "$overlays"); export ${_stack_env:+$_stack_env }OP_API_KEY=\"\$(< $(printf '%q' "$(keys_dir "$name")")/owner.key)\"; $(ids_collect_text "$CUR_TIER" "$paths" "$expr") && exec \"$PY\" -m pytest $paths -q --no-cov -rs -p no:cacheprovider -m '$expr' --junitxml='$junit' $*"
}

# -- the device card, phase 1 ------------------------------------------------------------------------------------------

# The device tests of the Rust engine on DEVICE_CARD from the one all-features archive, with the inputs of the host
# (gpu_device_tests.sh, plan 20 decision 7 and 8; its own JUnit file is the tier's). The ids are those the runner runs:
# its ignored card tests only, under its own filter (its packages less the carved-out writers), read from the runner so
# the two cannot drift.
tier_rust_gpu_device() {
    ids_nextest gpu gpu-device only "$("$ROOT/scripts/test/gpu_device_tests.sh" --print-filter 2> /dev/null)"
    CUR_DIR=$ROOT
    # the timing tables assert answers, not times: a small sample budget is enough
    step_sh runner 28800 "export OP_PERMODEL_BUDGET_MS=2000; scripts/test/gpu_device_tests.sh --gpu $DEVICE_CARD --env-file '$INPUTS_FILE' --archive '$OUT/archives/gpu.tar.zst' --junit '$OUT/$(tier_get rust-gpu-device junit)' --log '$OUT/rust-gpu-device.runner.log'"
}

# The real-weights writers of every native model and the judges that compare them (plan 20 R-P1): one JUnit case
# per model from the judge's exit code (run_real.py, lane v8-ti-parity).
tier_native_parity_real() {
    step run-real 14400 "$PY" scripts/native_parity/run_real.py --gpu "$DEVICE_CARD" --env-file "$INPUTS_FILE" \
        --archive "$OUT/archives/gpu.tar.zst" --junit "$OUT/$(tier_get native-parity-real junit)"
}

track_gpu0() {
    tier_run rust-gpu-device
    tier_run native-parity-real
}

# -- stack-gpu: the real engine on GPU 1 ----------------------------------------------------------------------

# The media worker gets the stack's card too (compose.media-gpu.yml), for the video burn-in of py-live-burn; the real
# engine's overlay goes last (its header).
# _gpu_stack_overlays: with py-gpu selected the real segmenter runs beside the engine; the stack's other tiers call
# none and then need no SAM 3 weights.
_gpu_stack_overlays() {
    local segmenter=''
    tier_selected py-gpu && segmenter=compose.real-segmenter.yml,
    printf 'compose.media-gpu.yml,%scompose.real-engine.yml' "$segmenter"
}
_gpu_stack_up() { _stack_up op-r3-gpu 14780 "$(_gpu_stack_overlays)"; }
_gpu_stack_down() { _stack_down op-r3-gpu 14780 "$(_gpu_stack_overlays)"; }
_gpu_stack_key() { _stack_owner_key op-r3-gpu 14780 "$(_gpu_stack_overlays)"; }

# The real engine of the stack answers on gRPC inside the harness network, its port is not published
# (docker/test/README.md, "GPU tier"): the address is the container's own, read when the step runs, and the port is
# the one the stack's API calls it on (OP_FRAME_ENGINE_URL of the api service, docker/test/compose.yml), never a
# number of its own: a hard-coded 50051 left every tests/gpu test unable to connect (round RR4, 17 Dec 2026).
_gpu_engine_addr='ids() { docker ps -q --filter label=com.docker.compose.project=op-r3-gpu --filter label=com.docker.compose.service=$1 | head -1; }; ip=$(docker inspect -f '"'"'{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}'"'"' $(ids frame-engine)); port=$(docker inspect -f '"'"'{{range .Config.Env}}{{println .}}{{end}}'"'"' $(ids api) | sed -n '"'"'s/^OP_FRAME_ENGINE_URL=.*:\([0-9][0-9]*\)$/\1/p'"'"'); [[ -n $ip && -n $port ]] || { echo "no frame-engine address in op-r3-gpu (ip=$ip port=$port)" >&2; exit 1; }; addr=$ip:$port'

# tests/gpu drives the engine over gRPC and the core routes of the stack's API (OP_API, the owner key of the stack);
# the live_engine modules of tests/live take the stack's variables, as every live tier does.
tier_py_gpu() {
    local junit expr paths coco
    junit="$OUT/$(tier_get py-gpu junit)"
    expr=$(tier_get py-gpu select)
    paths=$(tier_get py-gpu paths | paste -sd' ' -)
    # a [native_parity] input is not exported by the round: the mask test reads it under its own name
    coco=$(printf '%q' "$(input_value native_parity.OP_PARITY_COCO)")
    step_sh pytest 7200 "set -e; $(_stack_exports op-r3-gpu 14780 "$(_gpu_stack_overlays)"); $_gpu_engine_addr; export OP_PARITY_COCO=$coco OP_TEST_FRAME_ENGINE_GRPC=\$addr OP_TEST_MODEL_GRPC=\$addr OP_API=http://127.0.0.1:14781 $(engine_sign_in "$OUT/stacks/op-r3-gpu"); export OP_API_KEY=\"\$(< $(printf '%q' "$(keys_dir op-r3-gpu)")/owner.key)\"; $(ids_collect_text py-gpu "$paths" "$expr") && exec \"$PY\" -m pytest $paths -q --no-cov -rs -p no:cacheprovider -m '$expr' --junitxml='$junit'"
}

# The native-engine-answers-equal test of op_engine_client (feature stack-tests) against the engine of the real-engine
# stack; its photo list (OP_R1E_LIST) is an input of the host, the Python client's answers (OP_R1E_EXPECTED) are
# written by the round from that same engine (scripts/bench/frame_engine_client_answers.py, one photo in flight)
# into the out folder, just before the test reads them. The detector is the fused one the stack preloads.
R1E_DETECTOR=yolo26_small_trt
tier_rust_stack() {
    local extract
    extract=$(nextest_extract_dir "$CUR_TIER")
    nextest_prepare stack-tests
    ids_nextest cpu stack-tests
    CUR_DIR="$ROOT/engine"
    step_sh nextest 3600 "set -e; $_gpu_engine_addr; export OP_R1E_URL=\$addr OP_R1E_EXPECTED='$OUT/r1e_expected.jsonl' $(engine_sign_in "$OUT/stacks/op-r3-gpu"); \"$PY\" '$ROOT/scripts/bench/frame_engine_client_answers.py' --url \$addr --list \"\$OP_R1E_LIST\" --out \"\$OP_R1E_EXPECTED\" --detector $R1E_DETECTOR; exec cargo nextest run --archive-file '$OUT/archives/cpu.tar.zst' --extract-to '$extract' --extract-overwrite --profile stack-tests --no-fail-fast"
    junit_nextest stack-tests
}

# The video burn-in tests (marker live_burn) against the GPU stack, serial (one report cache, the card not shared), after
# py-gpu and rust-stack. Video set V is OP_VIDEO_SET_V in the inputs file and VIDEO_SET_V_ROOT for the tests (as py-host-data).
tier_py_live_burn() {
    local _stack_env
    _stack_env="VIDEO_SET_V_ROOT=$(printf '%q' "$(input_value OP_VIDEO_SET_V)")"
    _stack_pytest op-r3-gpu 14780 "$(_gpu_stack_overlays)" 7200 -p no:xdist
}

# What each model holds on the 12 GB card (scripts/bench/model_vram_table.sh): an engine of its own, nothing
# preloaded, after the real-engine stack is down, so no other engine holds the card and no background pass loads
# a model while it is measured. The log starts with the models whose test-repository config differs from the
# tracked one (the device tiers of GPU 0 keep that repository as it is). Exit 1 when a model of the library
# ingest set is refused.
tier_vram_table() {
    local models cache sources
    models=$(input_value OP_TRT_TEST_MODELS)
    cache=$(input_value OP_TRT_TEST_CACHE)
    mapfile -t sources < <(_engine_source_args)
    stepn config-diff 600 scripts/test/profile_test_models.sh --from "${models:-<OP_TRT_TEST_MODELS>}" --diff
    stepn measure 3600 scripts/bench/model_vram_table.sh --card "$_GPU_STACK_CARD" --tag "$ROUND_IMAGE_TAG" \
        --models "${models:-<OP_TRT_TEST_MODELS>}" --cache "${cache:-$MAIN_ROOT/cache}" \
        --profile "$_GPU_STACK_PROFILE" --out "$OUT/vram" "${sources[@]}"
    junit_steps
}

# The converters and exports run inside the export image, which pins the packages they need (Dockerfile target
# `export`), through its test twin that adds only pytest (export_test_image, built by the item `test-images`); the repo is mounted read-only, and each part of an input that is an absolute path is mounted read-only at
# the same path. An input can be a `:` list of paths (OP_TEST_ICC_CORPUS=DIR:RECORD), so each part gets its own
# `--mount type=bind,src=,dst=,readonly` (https://docs.docker.com/engine/storage/bind-mounts/; `-v SRC:DST:ro` reads
# a second colon as a third field, "too many colons"). A part twice is mounted once (docker refuses two mounts at one
# target); a part that does not exist is an output the tier writes (OP_MEDIA_OUT), not an input to mount.
# A file the tier names by `input:` is mounted with its folder: a model file comes with the files its converter reads
# beside it (the plate reader's cct_s_v2_global_plate_config.yaml beside PLATE_READER_ONNX, test_inputs.env.example;
# round RR4 failed on it). A file of the shared pool keeps a mount of its own.
# LD_LIBRARY_PATH is the host's loader path: the image sets its own (CUDA 13 wheels), so it is not passed in.
tier_py_export() {
    local env_args=() mounts=() name value part own
    local -a parts
    local -A mounted=()
    own=$(tier_get py-export needs | sed -n 's/^input://p')
    while IFS= read -r name; do
        [[ -n $name && $name != LD_LIBRARY_PATH ]] || continue
        env_args+=(-e "$name")
        value=$(input_value "$name")
        [[ $value == /* ]] || continue
        IFS=: read -ra parts <<< "$value"
        for part in "${parts[@]}"; do
            [[ -f $part ]] && grep -qx -- "$name" <<< "$own" && part=$(dirname "$part")
            [[ -e $part && -z ${mounted[$part]:-} ]] || continue
            mounted[$part]=1
            mounts+=(--mount "type=bind,src=$part,dst=$part,readonly")
        done
    done < <(tier_input_names py-export | sort -u)
    local expr
    expr=$(tier_get py-export select)
    stepn pytest 14400 docker run --rm --gpus device=1 --user "$(id -u):$(id -g)" \
        --mount "type=bind,src=$ROOT,dst=/repo,readonly" --mount "type=bind,src=$OUT,dst=/out" ${mounts[@]+"${mounts[@]}"} -w /repo \
        -e PYTHONDONTWRITEBYTECODE=1 -e OP_GATE_STRICT=1 ${env_args[@]+"${env_args[@]}"} \
        "$(export_test_image)" \
        bash -c "python3 -m pytest --collect-only -q -p no:cacheprovider -o addopts= tests/export -m '$expr' > /out/collect_py-export.txt 2>&1 || { tail -n 40 /out/collect_py-export.txt; exit 1; }; grep '::' /out/collect_py-export.txt > /out/ids_py-export.txt && test -s /out/ids_py-export.txt && exec python3 -m pytest tests/export -q --no-cov -rs -p no:cacheprovider -m '$expr' --junitxml=/out/$(tier_get py-export junit)"
}

track_stack_gpu() {
    # no stack on engines the round could not build: its tiers are NOT RUN with the reason (check_needs)
    if { tier_selected py-gpu || tier_selected rust-stack || tier_selected vram-table || tier_active py-live-burn; } && [[ $DRY == 1 || -e $OUT/.built/engines-1 ]]; then
        stage_run stack-gpu-up _gpu_stack_up op-r3-gpu
        stage_run stack-gpu-key _gpu_stack_key
        tier_run py-gpu
        tier_run rust-stack
        tier_active py-live-burn && tier_run py-live-burn
        stage_run stack-gpu-down _gpu_stack_down
        # after the stack is down: it measures an engine of its own on the whole card
        tier_run vram-table
    fi
    # an excluded tier needs no stack: it is reported NOT RUN with its reason (tier_run)
    tier_active py-live-burn || tier_run py-live-burn
    tier_run py-export
}

# -- stack-live: stub engine, then the S3 overlays ------------------------------------------------------------

# The live stack publishes its Python API too (compose.py-api.yml), the reference of py-differential.
_LIVE_STACK_OVERLAYS=compose.py-api.yml
_live_stack_up() { _stack_up op-r3-live 14760 "$_LIVE_STACK_OVERLAYS"; }
_live_stack_down() { _stack_down op-r3-live 14760 "$_LIVE_STACK_OVERLAYS"; }
_s3_stack_up() { _stack_up op-r3-s3 14770 compose.s3.yml,compose.store-s3.yml; }
_s3_stack_down() { _stack_down op-r3-s3 14770 compose.s3.yml,compose.store-s3.yml; }
_live_stack_key() { _stack_owner_key op-r3-live 14760 "$_LIVE_STACK_OVERLAYS"; }
_s3_stack_key() { _stack_owner_key op-r3-s3 14770 compose.s3.yml,compose.store-s3.yml; }

# The parallel part runs on four workers; the stack-acting modules (live_serial) run one by one after it.
tier_py_live() { _stack_pytest op-r3-live 14760 "$_LIVE_STACK_OVERLAYS" 14400 -n 4; }
tier_py_live_serial() { _stack_pytest op-r3-live 14760 "$_LIVE_STACK_OVERLAYS" 14400 -p no:xdist; }

# The differential runner (tests/differential/test_stacks.py, runner.py) compares one build's Python API, the reference,
# with its Rust front, the candidate, operation by operation under the reviewed normalisation lists (compare.py,
# normalise/). Both are the live stack's (the API at base + 3, compose.py-api.yml; the front at base + 1) and share one
# database and one owner key, so the run reads only (OP_DIFF_METHODS=GET: no write of one side changes what the other
# answers). It runs after the live tiers, which leave the seeded data the providers read.
tier_py_differential() {
    local junit expr key
    junit="$OUT/$(tier_get py-differential junit)"
    expr=$(tier_get py-differential select)
    key=$(printf '%q' "$(keys_dir op-r3-live)/owner.key")
    step collect-ids 3600 env "GATE_PYTHON=$PY" scripts/dev/gate_collect_ids.sh py-differential "$OUT" tests/differential/test_stacks.py -m "$expr"
    step_sh pytest 7200 "export OP_DIFF_REFERENCE_URL=http://127.0.0.1:14763 OP_DIFF_CANDIDATE_URL=http://127.0.0.1:14761 OP_DIFF_METHODS=GET OP_DIFF_OUT_DIR=$(printf '%q' "$OUT/differential") OP_DIFF_REFERENCE_KEY=\"\$(< $key)\" OP_DIFF_CANDIDATE_KEY=\"\$(< $key)\"; exec \"$PY\" -m pytest tests/differential/test_stacks.py -q --no-cov -rs -p no:cacheprovider -m '$expr' --junitxml='$junit'"
}
tier_py_live_s3() { _stack_pytest op-r3-s3 14770 compose.s3.yml,compose.store-s3.yml 7200 -p no:xdist; }

# The S3 store tests of op_storage (feature s3-tests) against the S3 server of this stack: its host port is
# base + 2 (S3TEST_PORT, _stack_exports), the bucket is the one compose.store-s3.yml makes, the keys are the harness's
# own (docker/test/compose.s3.yml).
tier_rust_s3() {
    _nextest cpu s3-tests 3600 OP_TEST_S3_BUCKET=op-store-test OP_TEST_S3_ENDPOINT=http://127.0.0.1:14772 \
        AWS_ACCESS_KEY_ID=verify-s3-access AWS_SECRET_ACCESS_KEY=verify-s3-secret AWS_REGION=us-east-1
    junit_nextest s3-tests
}

track_stack_live() {
    if tier_selected py-live || tier_selected py-live-serial || tier_selected py-differential; then
        stage_run stack-live-up _live_stack_up op-r3-live
        stage_run stack-live-key _live_stack_key
        tier_run py-live
        tier_run py-live-serial
        tier_run py-differential
        stage_run stack-live-down _live_stack_down
    fi
    if tier_selected py-live-s3 || tier_selected rust-s3; then
        stage_run stack-s3-up _s3_stack_up op-r3-s3
        stage_run stack-s3-key _s3_stack_key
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

# The chapter 2 gate at one million photos (scripts/validation/ch2_gate.sh): seed, rebuild, load, plans. It runs
# against a throwaway migrated database the round starts itself: the harness's verify-data-init, postgres and
# db-migrate as compose project op-r3-scale (compose.scale-db.yml publishes postgres on loopback, SCALE_PG_PORT, picked
# free by the preflight and kept in <out>/.bases). The seed, rebuild and load parts connect through DatabaseSettings
# (OP_DB_* host, port and password files), the plans part reads OP_TEST_DATABASE_URL;
# all three point at the harness's throwaway passwords, which are never printed.
# The bound is the sum of the gate's own part bounds (7200 + 14400 + 3600 + 7200 s, ch2_gate.sh) and a margin.
# The gate takes no host lock (its header leaves that to the caller): a hold of this length is not allowed (no lock
# over about 10 minutes), and it measures plans and counts, never time.
SCALE_STACK=op-r3-scale
SCALE_OVERLAY=compose.scale-db.yml
SCALE_PG_PORT=${SCALE_PG_PORT:-14790}
DB_SCALE_BOUND_S=33000

# The postgres of the stack is answered, and its migrations have run to the end, before the gate starts.
# `up --wait` waits for the named services to be running or healthy, so only the long-running postgres is waited for
# (verify-data-init runs first: postgres depends on it with `service_completed_successfully`). db-migrate is a
# one-shot service that exits 0 and has no dependent in this selection, so `--wait` reported its exit as a failure
# ("container ... exited (0)", rc=1, round of 17 Dec 2026). It runs after postgres with `--exit-code-from`, which
# attaches to it, prints its log and returns its exit code
# (https://docs.docker.com/reference/cli/docker/compose/up/; the `--wait` rule is in the same page).
_scale_up() {
    _stack_up "$SCALE_STACK" "$SCALE_PG_PORT" "$SCALE_OVERLAY" 'postgres' \
        'docker compose -p '"$SCALE_STACK"' "${F[@]}" up --no-build --exit-code-from db-migrate db-migrate'
}
_scale_down() { _stack_down "$SCALE_STACK" "$SCALE_PG_PORT" "$SCALE_OVERLAY"; }

# The environment of the gate, as shell text: the variables DatabaseSettings reads (src/config/database.py) and the
# superuser URL of the plans part, from the stack's own password files.
_scale_gate_env() {
    local dir role
    dir=$(printf '%q' "$OUT/stacks/$SCALE_STACK/secrets/postgres")
    printf 'export OP_DB_HOST=127.0.0.1 OP_DB_PORT=%s' "$SCALE_PG_PORT"
    for role in app owner super vector; do
        printf ' OP_DB_%s_PASSWORD_FILE=%s/%s_password' "${role^^}" "$dir" "$role"
    done
    printf '; export OP_TEST_DATABASE_URL="postgresql://op_super:$(< %s/super_password)@127.0.0.1:%s/openprocessor"; ' "$dir" "$SCALE_PG_PORT"
}

tier_db_scale() {
    step_sh_pinned gate "$DB_SCALE_BOUND_S" "$(_scale_gate_env)exec scripts/validation/ch2_gate.sh --project r3-scale --rows 1000000"
    junit_steps
}

# Its own track: it runs for hours beside phases 1 to 3 and phase 4 waits for it (DETACHED_TRACKS). The database is
# taken down as soon as the gate is done. A round without the tier starts no database.
track_scale() {
    tier_selected db-scale || return 0
    stage_run stack-scale-up _scale_up "$SCALE_STACK"
    tier_run db-scale
    stage_run stack-scale-down _scale_down
}
