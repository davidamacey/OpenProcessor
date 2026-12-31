# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# The steps of a release rehearsal that the full round does not run: the speed runs and leak checks on the kept
# installs, the screenshots, and the release owner's own stack. Sourced after round_core.sh and round_install.sh;
# defines functions only, and every one honours DRY=1.
#
#   release_speed        tiers speed-image, speed-video, leak-check on the fresh install, then leak-check-small on a
#                        12 GB install it makes and takes down. They time a shared host, so they need the input
#                        OP_R3_QUIET_ACK: the message in which the other users of the host agreed to the quiet window.
#                        There is no wait for it. Status 1 when one of them is not green.
#   release_shots        the three screenshot scripts and the checked landing image, into <out>/shots.
#   release_owner_stack  scripts/release/owner_stack.sh with the round's release bundle; the stack stays up.
#
# Inputs besides OP_R3_QUIET_ACK: OP_CMP_DATA_ROOT (the public comparison sets of scripts/bench/immich_compare) and
# OP_R3_SPEED_CLIPS (a folder of public clips with its clips.json, whose paths start with /bench-data/). Measurements go
# to artifacts_local/reports/speed_prelim_<date>/ (git-ignored).

RELEASE_SPEED_TIERS=(speed-image speed-video leak-check leak-check-small)
SPEED_ARMS=(auto rust)
SPEED_PRESETS=(full photo_library)
SPEED_VIDEO_STREAMS=(1 6 16)
SPEED_PHOTOS=500
SPEED_VIDEO_OVERLAY=docker/test/compose.video-service.yml
# The models the leak check unloads and loads again in every cycle: those a `full` ingest and a text search call.
LEAK_ON_DEMAND=${LEAK_ON_DEMAND:-yolov11_small_trt_end2end,scrfd_10g_bnkps_uint8,arcface_w600k_r50_uint8,paddleocr_det_trt_uint8,paddleocr_rec_trt_uint8,pe_image_encoder,pe_crop_encoder,pe_text_encoder}
# The 12 GB install of the round (its own card and port block).
SMALL_PROJECT=${SMALL_PROJECT:-op-r3-small}
OWNER_GPU=${OWNER_GPU:-2}
OWNER_PROJECT=${OWNER_PROJECT:-openprocessor-owner}

# The port blocks the preflight of the round chose (round_preflight.sh).
_release_bases() {
    # shellcheck source=/dev/null
    [[ $DRY != 1 && -f $OUT/.bases ]] && source "$OUT/.bases"
    return 0
}

release_speed() {
    if [[ $DRY != 1 && -z $(input_value OP_R3_QUIET_ACK) ]]; then
        echo "release_speed: input OP_R3_QUIET_ACK is not set in $INPUTS_FILE (the agreed quiet window)" >&2
        return 3
    fi
    _release_bases
    SPEED_STAMP=$(date -u +%m%d%H%M%S)
    SPEED_REPORTS="$ROOT/artifacts_local/reports/speed_prelim_$(date -u +%F)"
    # these tiers whatever list the round on this folder ran with (round.sh reads it into ONLY)
    local ONLY=("${RELEASE_SPEED_TIERS[@]}") failed=0
    _speed_tier speed-image
    _speed_tier speed-video
    _speed_tier leak-check
    stage_run installs-small-up _setup_speed_small op-r3-small
    stage_run installs-small-key _key_small
    _speed_tier leak-check-small
    stage_run installs-small-down _small_down
    return "$failed"
}

# _speed_tier TIER: run it; `failed` (release_speed's) is set when its log does not end green.
_speed_tier() {
    tier_run "$1"
    [[ $DRY == 1 || $(tail -n 1 "$OUT/$1.log") == rc=0 ]] || failed=1
}

# The round took its 12 GB install down: the same one again, with the speed photos mounted as the fresh install has them.
_setup_speed_small() {
    local SMALL_EXTRA_ARGS=(--extra-source-root "seed=$(seed_root)")
    stepn seed-root 60 mkdir -p "$(seed_root)"
    _setup_small
}

release_shots() {
    _release_bases
    stage_run shots _release_shots_steps
    return "$TIER_RC"
}

release_owner_stack() {
    stage_run owner-stack _release_owner_stack_steps
    return "$TIER_RC"
}

# -- an install of the round, driven as its own CLI drives it ------------------------------------------------

# _release_compose PROJECT DIR: script text of `docker compose` with the install's own files and env files
# (scripts/lib/compose_files.sh). The round exports OP_SECRETS_DIR for its test stacks; an install has its own.
_release_compose() {
    printf 'source scripts/lib/compose_files.sh; compose_file_args %q; compose_env_file_args %q; env -u OP_SECRETS_DIR -u COMPOSE_PROFILES -u COMPOSE_FILE -u COMPOSE_ENV_FILES docker compose -p %q "${COMPOSE_ENV_FILE_ARGS[@]}" --project-directory %q "${COMPOSE_FILE_ARGS[@]}"' \
        "$2" "$2" "$1" "$2"
}

# _release_engine_vars PROJECT GPU: script text that sets $engine (the install's frame-engine container) and $gpu (the
# card's UUID) when the step runs.
_release_engine_vars() {
    printf 'set -eu; engine=$(docker ps -q --filter label=com.docker.compose.project=%q --filter label=com.docker.compose.service=frame-engine); [[ -n $engine ]] || { echo "no frame-engine container of %s" >&2; exit 1; }; gpu=$(nvidia-smi -i %q --query-gpu=uuid --format=csv,noheader)' \
        "$1" "$1" "$2"
}

_speed_ready() { printf 'curl -fsS --max-time 60 --retry 10 --retry-delay 20 --retry-connrefused --retry-all-errors %q > /dev/null' "$(inst_url)/ready"; }

# _speed_engine ARM SYNC: script text that restarts the fresh install's frame engine with one executor, with or
# without synced kernel stages (OP_FRAME_ENGINE_STAGE_SYNC, exact stage seconds at a cost in throughput).
_speed_engine() {
    local arm=$1 sync=$2 file="$OUT/speed/engine-$1.yml" sync_line=''
    if [[ $sync == 1 ]]; then
        file="$OUT/speed/engine-$arm-sync.yml"
        sync_line="      OP_FRAME_ENGINE_STAGE_SYNC: \"1\""
    fi
    printf 'set -eu; mkdir -p %q; printf "%%s\\n" %q %q %q %q %q > %q; %s -f %q up -d --no-deps --force-recreate --wait --wait-timeout 960 frame-engine; %s' \
        "$OUT/speed" 'services:' '  frame-engine:' '    environment:' "      OP_FRAME_ENGINE_EXECUTOR: \"$arm\"" "$sync_line" "$file" \
        "$(_release_compose op-r3-inst "$(INST_DIR fresh)")" "$file" "$(_speed_ready)"
}

# _speed_restore WHAT: the frame engine with the install's own settings again.
_speed_restore() {
    printf ': the install settings again after the %s; set -eu; %s up -d --no-deps --force-recreate --wait --wait-timeout 960 frame-engine; %s' \
        "$1" "$(_release_compose op-r3-inst "$(INST_DIR fresh)")" "$(_speed_ready)"
}

# -- tiers ----------------------------------------------------------------------------------------------------

# The photos of the runs: the first SPEED_PHOTOS of set s1 (public COCO), copied into the folder the fresh install
# mounts as its extra source root `seed`, with the manifest of their paths as the API sees them.
_speed_photos() {
    printf 'set -eu; export LC_ALL=C; src=%q; dest=%q; files=("$src"/*.jpg); ((${#files[@]} >= %s)) && [[ -f ${files[0]} ]] || { echo "fewer than %s jpg files in $src" >&2; exit 1; }; mkdir -p "$dest"; for f in "${files[@]:0:%s}"; do cp "$f" "$dest/"; printf "/data/seed/speed-s1/%%s\\n" "${f##*/}"; done > %q' \
        "$(input_value OP_CMP_DATA_ROOT)/op-bench-v1/images/coco" "$(seed_root)/speed-s1" "$SPEED_PHOTOS" "$SPEED_PHOTOS" "$SPEED_PHOTOS" \
        "$(seed_root)/speed-s1.manifest"
}

# _speed_cmp_args: the op_cmp.py `run` options every cell shares, as script text.
_speed_cmp_args() {
    printf -- '--base-url %q --key-file %q --compose-project op-r3-inst --gpu "$gpu" --cpus "0-$(($(nproc) - 1))" --set s1 --data-root %q --report-dir %q --manifest /data/seed/speed-s1.manifest --manifest-host %q --engine-metrics %q --engine-container "$engine" --version %q' \
        "$(inst_url)" "$(keys_dir op-r3-inst)/owner.key" "$(input_value OP_CMP_DATA_ROOT)" "$SPEED_REPORTS/op_cmp" \
        "$(seed_root)/speed-s1.manifest" "http://127.0.0.1:$((INST_BASE + 13))/metrics" "$ROUND_IMAGE_TAG"
}

# _speed_stage ARM PASS: one per-stage pass of scripts/bench/stage_cost.py.
_speed_stage() {
    printf '%s; exec %q scripts/bench/stage_cost.py run --pass %s --round %q --out-dir %q %s' \
        "$(_release_engine_vars op-r3-inst "$INST_GPU")" "$PY" "$2" "r3-$1-$SPEED_STAMP" "$SPEED_REPORTS/stage-$1" "$(_speed_cmp_args)"
}

tier_speed_image() {
    local arm preset n
    local -a cells=()
    step_sh photos 900 "$(_speed_photos)"
    for arm in "${SPEED_ARMS[@]}"; do
        step_sh "engine-$arm-sync" 1800 "$(_speed_engine "$arm" 1)"
        step_sh "stage-$arm-attribution" 7200 "$(_speed_stage "$arm" attribution)"
        step_sh "engine-$arm" 1800 "$(_speed_engine "$arm" 0)"
        for preset in "${SPEED_PRESETS[@]}"; do
            cells+=(--cell "$arm:$preset")
            for n in 1 2; do
                step_sh "cmp-$arm-$preset-$n" 3600 "$(_release_engine_vars op-r3-inst "$INST_GPU"); exec $(printf '%q' "$PY") -m scripts.bench.immich_compare.op_cmp run --preset $preset --label speed-$arm-$preset --run-tag r3-$arm-${preset//_/-}-$n-$SPEED_STAMP $(_speed_cmp_args)"
            done
        done
        step_sh "stage-$arm-throughput" 7200 "$(_speed_stage "$arm" throughput)"
        stepn "stage-$arm-table" 600 "$PY" scripts/bench/stage_cost.py table --out-dir "$SPEED_REPORTS/stage-$arm"
    done
    step_sh engine-restore 1800 "$(_speed_restore 'image cells')"
    stepn speed-bar 300 "$PY" scripts/bench/speed_bar_judge.py image --rows "$SPEED_REPORTS/op_cmp/runs/rows.jsonl" \
        --stamp "$SPEED_STAMP" "${cells[@]}"
    junit_steps
}

# _speed_video_bar OUT: script text that judges the passes of OUT, for the card and the executor the engine runs on.
_speed_video_bar() {
    local n streams=''
    for n in "${SPEED_VIDEO_STREAMS[@]}"; do streams+=" --streams $n"; done
    printf '%s; card=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader); executor=$(docker inspect --format %q "$engine" | sed -n "s/^OP_FRAME_ENGINE_EXECUTOR=//p"); exec %q scripts/bench/speed_bar_judge.py video --out-dir %q --card "$card" --executor "$executor"%s' \
        "$(_release_engine_vars op-r3-inst "$INST_GPU")" '{{range .Config.Env}}{{println .}}{{end}}' "$PY" "$1" "$streams"
}

tier_speed_video() {
    local clips port=$((INST_BASE + 19)) out="$SPEED_REPORTS/video-$SPEED_STAMP" slots
    clips=$(input_value OP_R3_SPEED_CLIPS)
    step_sh video-service 1800 "set -eu; export OP_SPEED_VIDEO_DIR=$(printf '%q' "$clips") OP_SPEED_VIDEO_PORT=$port; $(_release_compose op-r3-inst "$(INST_DIR fresh)") -f $SPEED_VIDEO_OVERLAY up -d --no-deps --force-recreate --wait --wait-timeout 960 frame-engine"
    slots=$(
        IFS=,
        printf '%s' "${SPEED_VIDEO_STREAMS[*]}"
    )
    stepn video 7200 env "$(engine_sign_in "$(INST_DIR fresh)")" "$PY" -m scripts.research.bench3.video_hold --url "127.0.0.1:$port" --clips "$clips/clips.json" \
        --slots "$slots" --passes 3 --gpu "$INST_GPU" --compose-project op-r3-inst --out "$out"
    step_sh speed-bar 300 "$(_speed_video_bar "$out")"
    step_sh video-restore 1800 "$(_speed_restore 'video passes')"
    junit_steps
}

# _leak_check PROJECT BASE GPU CYCLES: the repeated-load memory check of scripts/bench (its --help says what a cycle
# does and which bars it applies) on an install, ingesting the folder of the speed photos.
_leak_check() {
    local project=$1 base=$2 report="$SPEED_REPORTS/leak-$1.json"
    step_sh leak-check 7200 "mkdir -p $(printf '%q' "$SPEED_REPORTS") && $(with_key "$project" "$PY" scripts/bench/leak_check.py \
        --project-name "$project" --api-base "http://127.0.0.1:$((base + 3))" --metrics-url "http://127.0.0.1:$((base + 13))/metrics" \
        --gpu "$3" --folder /data/seed/speed-s1 --photos "$SPEED_PHOTOS" --on-demand "$LEAK_ON_DEMAND" --cycles "$4" --out "$report")"
    junit_steps
}

tier_leak_check() { _leak_check op-r3-inst "$INST_BASE" "$INST_GPU" 8; }
tier_leak_check_small() { _leak_check "$SMALL_PROJECT" "$SMALL_BASE" "$SMALL_GPU" 4; }

# -- screenshots and the owner's stack --------------------------------------------------------------------------

# The needs of the docs states this install meets (frontend/scripts/docs_screenshots/registry.py, which names each
# need): the seeded workspace (its pages and its own dataset import), the two config projects and the throwaway
# fixtures the steps below make. The capture lists every state of the other needs as not captured.
SHOTS_NEEDS=(project vlm import config throwaway life)
# The projects of the fresh install that the round itself made from public data; the pages that list every project
# are refused (and the step fails) while the install holds any other.
# (cmp-s1-*: the comparison libraries a speed run leaves, on the COCO set s1).
SHOTS_PUBLIC='default|r3-.+|wheels|coco-editors|coco-vlm-off|cwlife-.+|b-[0-9a-f]{6}-coco-val|cmp-s1-.+'

# _shots_fixtures TAIL ARG...: script text of docs_screenshot_fixtures.py ARG... against the fresh install, its `export`
# lines kept for the capture that follows. TAIL is more arguments as script text, read when the step runs.
_shots_fixtures() {
    local tail=$1
    shift
    printf 'set -eu; out=$(%s%s); printf "%%s\\n" "$out"; sed -n "/^export /p" <<< "$out" >> %q' \
        "$(with_key op-r3-inst frontend/e2e/.venv/bin/python frontend/scripts/docs_screenshot_fixtures.py "$@" \
            --base-url "$(inst_url)")" "$tail" "$OUT/shots/fixtures.env"
}

# Public data only: the seed library and workspace of the fresh install. A project is opened only by its members and
# the round's owner made both, so the owner's session takes the app pictures too (a generated account; --round-install).
# The app pictures come first: the fixtures add projects that would show in their switchers.
_release_shots_steps() {
    local shots="$OUT/shots" python=frontend/e2e/.venv/bin/python keys env_file="$OUT/shots/fixtures.env"
    local -a ca=()
    mapfile -t ca < <(inst_ca_env)
    keys=$(keys_dir op-r3-inst)
    step_sh app 3600 "exec $python frontend/scripts/capture_user_screenshots.py --base-url $(printf '%q' "$(inst_cw_url)") --email \"\$(< $(printf '%q' "$keys/owner.email"))\" --password-file $(printf '%q' "$keys/owner.password") --library $SEED_LIBRARY --workspace $SEED_WORKSPACE --out $(printf '%q' "$shots/app") --insecure --round-install"
    step_sh fixtures-reset 60 "mkdir -p $(printf '%q' "$shots") && : > $(printf '%q' "$env_file")"
    step_sh fixtures-config 900 "$(_shots_fixtures '' config)"
    step_sh fixtures-combine 900 "$(_shots_fixtures '' setup)"
    step_sh fixtures-life 900 "$(_shots_fixtures '' life --images data/samples/coco_va/images)"
    # last: the bulk run is pictured while it runs
    step_sh fixtures-bulk 900 "$(_shots_fixtures '' bulk --images data/samples/coco_va/images)"
    step_sh cropwright 3600 "set -eu; source $(printf '%q' "$env_file"); public=\$($(with_key op-r3-inst "$python" frontend/scripts/docs_screenshot_fixtures.py slugs --base-url "$(inst_url)" --match "$SHOTS_PUBLIC")); $(with_owner op-r3-inst env "${ca[@]}" "$python" frontend/scripts/capture_docs_screenshots.py --base-url "$(inst_cw_url)" \
        --needs "${SHOTS_NEEDS[@]}" --project "$SEED_WORKSPACE" --import-project "$SEED_WORKSPACE" --out "$shots/cropwright") --public-projects \"\$public\""
    # MLflow is the trainer tier's (port base + 9); the install runs no Prometheus or Grafana
    step_sh backend 3600 "$(with_key op-r3-inst "$python" scripts/docs/capture_backend_screens.py capture --api "$(inst_url)" --mlflow "http://127.0.0.1:$((INST_BASE + 9))" --round-install-base "$INST_BASE" --out "$shots/backend")"
    step_sh hero 900 "$(with_key op-r3-inst "$PY" scripts/docs/render_detect_hero.py --api "$(inst_url)" --out "$shots/hero")"
    stepn hero-check 600 "$PY" scripts/docs/render_detect_hero.py --check "$shots/hero"
}

# No teardown recipe: the release owner tries this stack.
_release_owner_stack_steps() {
    local -a folders=()
    mapfile -t folders < <(_model_folder_args)
    if [[ -n $(_engine_store) ]]; then
        _engines_step seed "$OUT/owner-stack" "$OWNER_GPU" "$INST_TIERS"
        folders+=(--force-existing-dir)
    fi
    stepn install 14400 scripts/release/owner_stack.sh --bundle "$OUT/release" --gpu "$OWNER_GPU" \
        --project-name "$OWNER_PROJECT" --image-tag "$ROUND_IMAGE_TAG" "${folders[@]}"
}
