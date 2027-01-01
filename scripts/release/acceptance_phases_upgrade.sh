#!/bin/bash
# =============================================================================
# acceptance_phases_upgrade.sh - what a 0.7.0 install carries over: seed, then check
# =============================================================================
# Sourced by acceptance_run.sh after acceptance_phases_layout.sh (it uses the helpers of acceptance_lib.sh,
# acceptance_phases.sh and acceptance_phases_layout.sh). The ledger is docs/releases/upgrade_0.7.0_to_0.8.0.md: every
# class A row there is something the upgrade carries, and each is a named check below.
#
#   prepare_old_install (acceptance_phases_layout.sh) calls upgrade_seed_files: the files of the old install that have
#       no API (the three legacy model folders, the source weights, the .env lines). No API key, no restart.
#   ph_upgrade_seed   (before upgrade_layout) seeds the old install through its own API: a library with photos, an ingest
#       profile with a raw detector, the searches to compare, a share link, a phone device, a paused project with a
#       job that waits in a held queue.
#   ph_upgrade_layout runs the upgrade (acceptance_phases_layout.sh).
#   ph_upgrade_carry  (after it) runs one check per ledger row. A check that fails does not stop the others: the phase
#       fails with the first sentence, and the evidence lists every check.
#
# Public data only: the photos of --images-dir and Ultralytics' public yolo11s.pt (the pin of export/model_sources.py).
# One exception to "through the product's own API": the registry rows of a promoted model, because 0.7.0 makes them only
# by a finished training run (upgrade_seed/promoted_model.sql says why and is proved against the 0.7.0 schema).
# Not runnable on its own.

# Variables are assigned by acceptance_run.sh before this file is sourced.
# shellcheck disable=SC2154

UP_MODEL_UPLOADED=acc_legacy_up
UP_MODEL_PROMOTED=acc_legacy_pr
UP_MODEL_GONE=acc_legacy_gone
UP_LEGACY_MODELS=("$UP_MODEL_UPLOADED" "$UP_MODEL_PROMOTED" "$UP_MODEL_GONE")
# The pin of export/model_sources.py YOLO11S (tests/release/test_acceptance_upgrade.py compares them).
UP_CHECKPOINT_URL=https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt
UP_CHECKPOINT_SHA256=85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5
UP_CLASSES=80
UP_PROFILE=acc-raw-up
# A custom share address needs a password (0.7.0 and now). A public test value.
UP_SHARE_PASSWORD=acceptance-share-passphrase
UP_RAW_NOTE='"output": "raw" removed from detector 2'
UP_RUN_DIR=/var/lib/openprocessor/training_runs/acc-legacy
# The settings of 0.7.0 that 0.8.0 renames or refuses, as the old stack read them (name=value).
UP_OLD_ENV=(
    OP_INGEST_SECONDARY_DETECTOR_OUTPUT=fused
    OP_TRT_WORKSPACE_GB=8
    OP_REGION_DETECTION_IDENTITY_TEXT=true
)

# weights_dir [old]: the host folder compose mounts at /app/pytorch_models: OP_MODEL_CACHE_DIR, else the install's
# cache/ (0.8.0). "old" is where the 0.7.0 install keeps them before the upgrade moves them: the install dir itself.
weights_dir() {
    local set
    set="$(env_value OP_MODEL_CACHE_DIR | tr -d "\"'")"
    if [[ "${1:-}" == old ]]; then set="${set:-.}"; else set="${set:-cache}"; fi
    [[ "$set" == /* ]] || set="${INSTALL_DIR}/${set}"
    echo "${set}/pytorch_models"
}

# The settings plan 25 moved out of .env or keeps there, one of each kind, as a person of 0.7.0 set them: names the
# upgrade imports into the app (a server setting, a sign-in setting, a project feature), a secret that becomes a file
# under secrets/, and a setting that stays in .env after the rewrite. Every set is one 0.7.0 itself starts with: its
# mail account is the host with its sender, because 0.7.0 refused a host without OP_SMTP_FROM before the app served
# (v0.7.0 src/config/smtp.py SmtpSettings.from_env, called by src/app/factory.py create_app).
UP_MOVED_ENV=(OP_SMTP_HOST=smtp.acceptance.test OP_SMTP_FROM=photos@acceptance.test OP_PASSWORD_MIN_LENGTH=12 OP_SCORES_ENABLED=true)
UP_SECRET_NAME=OP_VLM_API_KEY
UP_SECRET_VALUE=acceptance-secret-value-never-printed
UP_KEPT_ENV=OP_STOP_GRACE_JOBS=75
# the queue held over the upgrade with a job in it
UP_HELD_QUEUE=library
# a class of the old install, renamed there after a person labelled an object with it
UP_CLASS_OLD=acc_before_rename
UP_CLASS_NEW=acc_after_rename

# up_preload_default: the list the old release runs when its .env names none, as compose resolves it: the list the
# installer computed (.install/managed.env), else the default of the old compose file. The snapshot restarts the
# old stack with the seeded line, so a list without a model that release requires never gets ready.
up_preload_default() {
    local list="" managed="${INSTALL_DIR}/.install/managed.env" compose="${INSTALL_DIR}/docker-compose.yml"
    [[ -f "$managed" ]] && list="$(sed -n -E 's/^OP_TRITON_PRELOAD=//p' "$managed" | tail -n 1 | tr -d "\"'")"
    [[ -n "$list" || ! -f "$compose" ]] \
        || list="$(sed -n -E 's/.*OP_TRITON_PRELOAD=\$\{OP_TRITON_PRELOAD:-([^}]*)\}.*/\1/p' "$compose" | head -n 1)"
    [[ -n "$list" ]] || {
        echo "acceptance_run.sh: the old install names no OP_TRITON_PRELOAD list (${managed}, ${compose})" >&2
        return 1
    }
    printf '%s\n' "$list"
}

# env_list_add KEY DEFAULT NAME...: add whole names to the comma list of the last KEY= line of the install's .env;
# without such a line, a line with DEFAULT and the names.
env_list_add() {
    local key="$1" default="$2" file="${INSTALL_DIR}/.env" tmp
    shift 2
    tmp="$(mktemp "${file}.XXXXXX")"
    awk -v key="$key" -v def="$default" -v add="$*" '
        { lines[NR] = $0; i = index($0, "="); if (i > 1 && substr($0, 1, i - 1) == key) last = NR }
        END {
            n = split(add, names, " ")
            for (r = 1; r <= NR; r++) {
                if (r != last) { print lines[r]; continue }
                i = index(lines[r], "="); v = substr(lines[r], i + 1)
                q = ""; if (v ~ /^["\047]/) { q = substr(v, 1, 1); v = substr(v, 2) }
                if (q != "" && v ~ /["\047]$/) v = substr(v, 1, length(v) - 1)
                for (j = 1; j <= n; j++) if (index("," v ",", "," names[j] ",") == 0) v = v (v == "" ? "" : ",") names[j]
                print substr(lines[r], 1, i) q v q
            }
            if (!last) { v = def; for (j = 1; j <= n; j++) v = v "," names[j]; print key "=" v }
        }' "$file" > "$tmp" && cat -- "$tmp" > "$file"
    rm -f -- "$tmp"
}

# env_has_name KEY FILE: the file has a KEY= line.
env_has_name() { grep -q -- "^${1}=" "$2" 2> /dev/null; }

# env_list_has KEY NAME [FILE]: NAME is a whole item of the last KEY= list of the .env (or FILE).
env_list_has() {
    local file="${3:-${INSTALL_DIR}/.env}"
    grep -qx -- "$2" <<< "$(sed -n -E "s/^${1}=//p" "$file" | tail -n 1 | tr -d "\"'" | tr ',' '\n')"
}

# upgrade_fetch_checkpoint DEST: the public yolo11s.pt, checked against its pinned SHA-256.
upgrade_fetch_checkpoint() {
    local dest="$1" tmp
    [[ -f "$dest" ]] && return 0
    tmp="$(mktemp "${dest}.XXXXXX")"
    curl -fsSL --max-time 600 -o "$tmp" "$UP_CHECKPOINT_URL" \
        && [[ "$(sha256sum "$tmp" | cut -d' ' -f1)" == "$UP_CHECKPOINT_SHA256" ]] || {
            rm -f -- "$tmp"
            echo "acceptance_run.sh: cannot fetch ${UP_CHECKPOINT_URL} matching its pinned SHA-256" >&2
            return 1
        }
    mv -- "$tmp" "$dest"
}

# upgrade_seed_files: the old install's files that 0.7.0 had no API for (see the header). Runs in --prepare-only,
# after the old release is installed and healthy, and edits only files: the old stack is not restarted, so it never
# loads the stub engines.
upgrade_seed_files() {
    local weights model config labels preload models="${INSTALL_DIR}/models"
    weights="$(weights_dir old)"
    config="${models}/yolo26_small_trt/config.pbtxt"
    labels="${_ACC_DIR}/../../models/yolov11_small_trt_end2end/labels.txt"
    [[ -f "$config" ]] || {
        echo "acceptance_run.sh: ${config} not found: the old install has no model repository to copy a config from" >&2
        return 1
    }
    mkdir -p "$weights" || return 1
    upgrade_fetch_checkpoint "${weights}/${UP_MODEL_UPLOADED}.pt" || return 1
    for model in "${UP_LEGACY_MODELS[@]}"; do
        rm -rf -- "${models:?}/${model}"
        mkdir -p "${models}/${model}/1" || return 1
        # an engine of 0.7.0 is a TensorRT plan; the 0.8.0 engine cannot load any, so the bytes do not matter
        head -c 4096 /dev/urandom > "${models}/${model}/1/model.plan"
        sed "s/yolo26_small_trt/${model}/g" "$config" > "${models}/${model}/config.pbtxt"
        cp -- "$labels" "${models}/${model}/labels.txt"
    done
    preload="$(up_preload_default)" || return 1
    env_list_add OP_TRITON_PRELOAD "$preload" "${UP_LEGACY_MODELS[@]}"
    printf '%s\n' "${UP_OLD_ENV[@]}" >> "${INSTALL_DIR}/.env"
    echo "seeded the old install: legacy models ${UP_LEGACY_MODELS[*]} (model.plan only, in OP_TRITON_PRELOAD), the source weights of ${UP_MODEL_UPLOADED}, and the .env lines ${UP_OLD_ENV[*]%%=*}."
    upgrade_seed_settings
}

# upgrade_seed_settings: the settings above, in the old install's .env (files only: the old stack keeps running).
upgrade_seed_settings() {
    printf '%s\n' "${UP_MOVED_ENV[@]}" "${UP_SECRET_NAME}=${UP_SECRET_VALUE}" "$UP_KEPT_ENV" >> "${INSTALL_DIR}/.env"
    echo "seeded the old .env with the moved settings ${UP_MOVED_ENV[*]%%=*}, the secret ${UP_SECRET_NAME} and the setting ${UP_KEPT_ENV%%=*} that stays in .env."
}

# upgrade_assert_old_install: the install is the old release and answers.
upgrade_assert_old_install() {
    local recorded
    recorded="$(sed -n -E 's/^  "version": "([^"]*)",?$/\1/p' "${INSTALL_DIR}/.install/state.json" | head -n1)"
    [[ "$recorded" == "$UPGRADE_FROM" ]] || fail "the install records ${recorded:-no version}, not ${UPGRADE_FROM}: it is not the old install"
    api GET /ready
    expect 200
}

# upgrade_search_top API LIMIT [curl args]: the first LIMIT image ids of a library search, comma separated.
upgrade_search_top() {
    local api_base="$1" limit="$2"
    shift 2
    api GET "${api_base}/library/search" -G --data-urlencode "limit=${limit}" "$@"
    expect 200
    jqb "[.photos[:${limit}][].image_id] | join(\",\")"
}

# upgrade_search_lost WANTED GOT: the ids of the list WANTED that the list GOT does not hold (comma separated).
upgrade_search_lost() {
    local id lost=""
    for id in ${1//,/ }; do
        [[ ",$2," == *",${id},"* ]] || lost+="${lost:+,}${id}"
    done
    printf '%s' "$lost"
}

# upgrade_library_top API: the first five image ids of the library's timeline (the first month that holds photos, the
# undated ones last), comma separated. Not the search: with no words, no example and no filter it lists no photo, in
# 0.7.0 as now (src/services/library/search.py search_library).
upgrade_library_top() {
    local api_base="$1" key ids
    local -a keys
    api GET "${api_base}/library/timeline/buckets"
    expect 200
    mapfile -t keys < <(jqb '.buckets[].key')
    (($(jqb '.undated_count // 0') > 0)) && keys+=(undated)
    for key in "${keys[@]}"; do
        api GET "${api_base}/library/timeline/photos" -G --data-urlencode "bucket=${key}" --data-urlencode limit=5
        expect 200
        ids="$(jqb '[.photos[:5][].image_id] | join(",")')"
        [[ -n "$ids" ]] && echo "$ids" && return 0
    done
    return 0
}

# upgrade_job_counts API: {kind: count} of the project's jobs (one page of 200).
upgrade_job_counts() {
    api GET "${1}/jobs?limit=200"
    expect 200
    jq -c '[.items[]?.kind] | group_by(.) | map({(.[0]): length}) | add // {}' "$BODY"
}

# upgrade_count_of COUNTS KIND...: the sum of the counts of the kinds (0 for a kind that is absent).
upgrade_count_of() {
    local counts="$1"
    shift
    jq -n --argjson c "$counts" '$ARGS.positional | map($c[.] // 0) | add // 0' --args "$@"
}

# jqa JQ_ARGS... FILTER: jqb with named arguments (jq --arg n v 'filter') on the last answer.
jqa() { jq -r "$@" "$BODY" 2> /dev/null; }

# upgrade_ingest_count COUNTS: how many jobs of the counts have an ingest kind.
upgrade_ingest_count() {
    jq -n --argjson c "$1" '[$c | to_entries[] | select(.key | test("ingest")) | .value] | add // 0'
}

# --- seeds (the old install, through its API) -----------------------------------------------------------------

upgrade_seed_ingest_profile() {
    local lib_api="$1"
    api_json POST "${lib_api}/ingest_profiles" "$(jq -nc --arg n "$UP_PROFILE" '
        {name:$n, description:"acceptance upgrade: a raw second detector",
         body:{detectors:[{model:"yolov11_small_trt_end2end"}, {model:"yolo26_small_trt", output:"raw"}]}}')"
    expect 200 201
    ev "old install: ingest profile ${UP_PROFILE} saved with a detector that says \"output\": \"raw\""
}

upgrade_seed_searches() {
    local lib_api="$1" text image example
    example="$(upgrade_library_top "$lib_api" | cut -d, -f1)"
    [[ -n "$example" ]] || fail "the old install's library timeline lists no photo: nothing to compare after the upgrade"
    text="$(upgrade_search_top "$lib_api" 5 --data-urlencode "q=a person walking")"
    image="$(upgrade_search_top "$lib_api" 5 --data-urlencode "example_image_id=${example}")"
    [[ -n "$text" && -n "$image" ]] || fail "the old install's text search found '${text}' and its image search '${image}': both must find photos"
    st_set upgrade_example "$example"
    st_set upgrade_text_top "$text"
    st_set upgrade_image_top "$image"
    ev "old install: text search top five ${text}; image search (like ${example}) top five ${image}"
}

# upgrade_share_visit SLUG LINK: a visitor opens the custom address and gives the password, as the product's page
# does: two public posts that the cross-site rule judges (Sec-Fetch-Site, src/core/csrf.py), the second with the
# cookie the first answered (read from its header: the cookie is Secure and the stack may be plain http).
upgrade_share_visit() {
    local slug="$1" link="$2" headers cookie
    local -a post=(-H 'Content-Type: application/json' -H 'Sec-Fetch-Site: same-origin')
    headers="$(mktemp "$WORKDIR/share.headers.XXXXXX")"
    api POST /curation/s/open "${post[@]}" -D "$headers" --data "$(jq -nc --arg s "$slug" '{slug:$s}')"
    [[ "$HTTP_CODE" == 200 ]] || fail "the share link ${slug} answers HTTP ${HTTP_CODE}: $(snippet)"
    [[ "$(jqb '.link_id')" == "$link" ]] || fail "the share link ${slug} opens as $(jqb '.link_id'), not ${link}"
    cookie="$(sed -n -E 's/^set-cookie: (__Host-op_link_[^;]*);.*/\1/Ip' "$headers" | head -n 1)"
    rm -f -- "$headers"
    [[ "$(jqb '.needs_password')" == true && -n "$cookie" ]] \
        || fail "the share link ${slug} did not ask for its password: $(snippet)"
    api POST "/curation/s/${link}/password" "${post[@]}" -b "$cookie" \
        --data "$(jq -nc --arg p "$UP_SHARE_PASSWORD" '{password:$p}')"
    [[ "$HTTP_CODE" == 200 && "$(jqb '.needs_password')" == false ]] \
        || fail "the share link ${slug} does not take its 0.7.0 password: HTTP ${HTTP_CODE}: $(snippet)"
}

upgrade_seed_share() {
    local lib_api="$1" slug="${SLUG}-shr" ids link
    ids="$(jq -Rc 'split(",")[:3]' <<< "$(upgrade_library_top "$lib_api")")"
    api_json POST "${lib_api}/library/shares/links" "$(jq -nc --arg s "$slug" --arg p "$UP_SHARE_PASSWORD" \
        --argjson ids "$ids" '{target:"photos", image_ids:$ids, details:"keep", slug:$s, password:$p,
            title:"acceptance upgrade", allow_download:true}')"
    expect 200 201
    link="$(jqb '.link.link_id')"
    upgrade_share_visit "$slug" "$link"
    st_set upgrade_share_slug "$slug"
    st_set upgrade_share_link "$link"
    ev "old install: share link ${slug} (${link}) created, opens and takes its password"
}

# 0.7.0 shape of a phone's report: no pass fields.
upgrade_device_report() {
    jq -nc '{name:"Acceptance phone", platform:"ios", os_version:"17.5", app_version:"0.7.0", backed_up:12, waiting:3, failed:0}'
}

# upgrade_device_id: the phone's id, a UUID derived from the run's project name (the device routes take a UUID).
upgrade_device_id() {
    printf '%s' "${SLUG}-acceptance-phone" | md5sum | sed -E 's/^(.{8})(.{4})(.{4})(.{4})(.{12}).*$/\1-\2-\3-\4-\5/'
}

upgrade_seed_device() {
    local lib_api="$1" device
    device="$(upgrade_device_id)"
    api_json PUT "${lib_api}/library/phone/devices/${device}" "$(upgrade_device_report)"
    expect 200
    api GET "${lib_api}/library/phone/devices"
    expect 200
    [[ "$(jqa --arg d "$device" '[.devices[] | select(.device_id == $d)] | length')" == 1 ]] \
        || fail "the old install does not list the phone ${device} it just took a report from"
    st_set upgrade_device "$device"
    ev "old install: phone ${device} reported and listed"
}

# upgrade_plates_waiting API: how many photos of the library still wait for plate reading (the `plates` stage of the
# queues page, the same shape in 0.7.0 and now). Not the plate groups route: that one is a workspace's, and a library
# gets 409 project_is_library from it.
upgrade_plates_waiting() {
    api GET "${1}/library/queues"
    expect 200
    jqb '.stages[] | select(.stage == "plates") | .n_missing'
}

upgrade_seed_plate_and_jobs() {
    local lib_api="$1" src="" ext waiting counts
    for ext in onnx pt; do
        [[ -f "$(weights_dir old)/identity_text_detector/identity_text_detector.${ext}" ]] \
            && src="$(weights_dir old)/identity_text_detector/identity_text_detector.${ext}"
    done
    st_set upgrade_plate_src "$src"
    waiting="$(upgrade_plates_waiting "$lib_api")"
    [[ "$waiting" =~ ^[0-9]+$ ]] || fail "the old install does not say how many photos wait for plate reading (got '${waiting}'): $(snippet)"
    st_set upgrade_plates_waiting "$waiting"
    counts="$(upgrade_job_counts "$lib_api")"
    st_set upgrade_job_counts "$counts"
    ev "old install: plate source ${src:-<none: only the plate reading state is compared>}; photos waiting for plate reading ${waiting}; jobs ${counts}"
}

# A library's own long job, held the way 0.7.0 holds one: the library queue is paused, so the job stays queued. A
# reprocess cannot stand here: it is a workspace route (409 project_is_library), a workspace refuses its `ocr` scope,
# up to 20 photos run inside the request with no job, and a paused project does not hold a job of the queue. The hold is
# for every library of the server, so it is the last thing seeded, and carry_paused_job always releases it.
upgrade_seed_paused_job() {
    local lib_api="$1" job status ids
    ids="$(jq -Rc 'split(",")[:3]' <<< "$(upgrade_library_top "$lib_api")")"
    api POST "${lib_api}/pause"
    expect 200
    [[ "$(jqb '.paused')" == true ]] || fail "the old install did not pause the project: $(snippet)"
    api POST "${lib_api}/library/queues/${UP_HELD_QUEUE}/pause"
    expect 200
    [[ "$(upgrade_queue_paused)" == true ]] || fail "the old install did not hold the queue ${UP_HELD_QUEUE}: $(snippet)"
    api POST "${lib_api}/library/exports/zip" -H 'Content-Type: application/json' -H "Idempotency-Key: ${SLUG}-upgrade-held" \
        --data "$(jq -nc --argjson ids "$ids" '{parts:[{image_ids:$ids}], location:"keep", sidecars:false}')"
    expect 202
    job="$(jqb '.id')"
    [[ -n "$job" && "$job" != null ]] || fail "the old install started no zip job: $(snippet)"
    api GET "${lib_api}/jobs/${job}"
    expect 200
    status="$(jqb '.status')"
    [[ "$status" == queued ]] || fail "the zip job ${job} is ${status} while its queue is held: no job waits for the upgrade"
    st_set upgrade_paused_job "$job"
    st_set upgrade_paused_photos "$(jq 'length' <<< "$ids")"
    ev "old install: project paused, queue ${UP_HELD_QUEUE} held, zip job ${job} is ${status}"
}

# upgrade_queue_paused: whether the last answer (a queues page) says the held queue is paused.
upgrade_queue_paused() { jqa --arg q "$UP_HELD_QUEUE" '.queues[] | select(.queue == $q) | .paused'; }

# upgrade_seed_legacy_models LIB: the registry and the run output of the promoted legacy model, and the checks that
# prepare did its part.
upgrade_seed_legacy_models() {
    local lib="$1" model weights classes
    weights="$(weights_dir old)"
    for model in "${UP_LEGACY_MODELS[@]}"; do
        [[ -f "${INSTALL_DIR}/models/${model}/1/model.plan" ]] || fail "${INSTALL_DIR}/models/${model}/1/model.plan is missing: run --prepare-only first (it seeds the legacy models)"
        env_list_has OP_TRITON_PRELOAD "$model" || fail "OP_TRITON_PRELOAD of the old install does not list ${model}: run --prepare-only first"
    done
    [[ -f "${weights}/${UP_MODEL_UPLOADED}.pt" ]] || fail "${weights}/${UP_MODEL_UPLOADED}.pt is missing: run --prepare-only first"
    # In 0.7.0 the state volume (/var/lib/openprocessor) is mounted in api-py; api is the read-only Rust front (v0.7.0
    # docker-compose.yml, services api and api-py).
    docker compose -p "$PROJECT_NAME" exec -T api-py mkdir -p "$UP_RUN_DIR" >> "$WORKDIR/upgrade_seed.log" 2>&1 \
        && docker compose -p "$PROJECT_NAME" cp "${weights}/${UP_MODEL_UPLOADED}.pt" "api-py:${UP_RUN_DIR}/best.pt" >> "$WORKDIR/upgrade_seed.log" 2>&1 \
        || fail "copying the run's best.pt into the old stack failed: $(tail -c 300 "$WORKDIR/upgrade_seed.log")" # layout-ok: the 0.7.0 install predates the layouts, its state volume is mounted in the split service api-py
    classes="$(jq -Rsc 'split("\n") | map(select(length > 0))' "${_ACC_DIR}/../../models/yolov11_small_trt_end2end/labels.txt")"
    {
        printf "SELECT set_config('op.scope', 'deployment', true), set_config('acc.slug', :'slug', true), set_config('acc.name', :'name', true), set_config('acc.ckpt', :'ckpt', true), set_config('acc.classes', :'classes', true);\n"
        cat "${_ACC_DIR}/upgrade_seed/promoted_model.sql"
    } | docker compose -p "$PROJECT_NAME" exec -T postgres psql -U op_owner -d openprocessor -v ON_ERROR_STOP=1 -1 -q \
        -v "slug=${lib}" -v "name=${UP_MODEL_PROMOTED}" -v "ckpt=${UP_RUN_DIR}/best.pt" -v "classes=${classes}" -f - \
        >> "$WORKDIR/upgrade_seed.log" 2>&1 \
        || fail "seeding the promotion of ${UP_MODEL_PROMOTED} failed: $(tail -c 300 "$WORKDIR/upgrade_seed.log")"
    ev "old install: ${UP_LEGACY_MODELS[*]} are model.plan folders in OP_TRITON_PRELOAD; ${UP_MODEL_UPLOADED} has its pytorch_models source, ${UP_MODEL_PROMOTED} a live promotion whose run holds best.pt, ${UP_MODEL_GONE} neither"
}

# A class renamed in 0.7.0, which records no former name: the person's label names the old one, and only the
# upgrade's repair (migration 0112, db-migrate) keeps the object in the class at its next recompute. In a workspace of
# its own: a library has no objects to label, and the seeded library is paused.
upgrade_seed_renamed_class() {
    local ws="${SLUG}-rn" ws_api="${API_PREFIX}/projects/${SLUG}-rn" crop class_id
    need_absent project "$ws" "$ws_api"
    track_extra_project "$ws"
    create_project_and_wait "$ws"
    IMAGE_COUNT=3 ingest_images_into "$ws_api"
    api GET "${ws_api}/crops?limit=1"
    expect 200
    crop="$(jqb '.crops[0].crop_id // ""')"
    [[ -n "$crop" ]] || fail "the old install's workspace ${ws} holds no object to label: pass --images-dir with photos that hold some"
    api_json POST "${ws_api}/classes" "$(jq -nc --arg n "$UP_CLASS_OLD" '{name:$n}')"
    expect 201
    class_id="$(jqb '.class_id')"
    api_json PUT "${ws_api}/crops/${crop}/label" "$(jq -nc --argjson c "$class_id" '{class_id:$c}')"
    expect 200
    api_json PUT "${ws_api}/classes/${class_id}" "$(jq -nc --arg n "$UP_CLASS_NEW" '{name:$n}')"
    expect 200
    st_set upgrade_renamed_project "$ws"
    st_set upgrade_renamed_class "$class_id"
    st_set upgrade_renamed_crop "$crop"
    ev "old install: ${ws} has an object labelled ${UP_CLASS_OLD}, whose class was then renamed ${UP_CLASS_NEW}"
}

ph_upgrade_seed() {
    [[ -n "$UPGRADE_FROM" ]] || skip "pass --upgrade-from vX.Y.Z to enable"
    need_install_dir
    [[ -n "$PROJECT_NAME" ]] || fail "needs --project-name"
    upgrade_assert_old_install
    local lib="${SLUG}-sd" lib_api="${API_PREFIX}/projects/${SLUG}-sd" n stored
    need_absent project "${lib}" "$lib_api"
    track_extra_project "$lib"
    create_project_and_wait "$lib" "" library
    # three photos stay out of the first ingest: the check after the upgrade ingests them
    n="$(collect_images | wc -l)"
    ((n >= 4)) || fail "the seed needs at least 4 images (got ${n}); pass --images-dir"
    # shellcheck disable=SC2034  # read by collect_images
    IMAGE_COUNT=$((n - 3))
    ingest_images_into "$lib_api"
    api GET "${lib_api}/ingest/status"
    expect 200
    stored="$(jqb '.total // 0')"
    st_set upgrade_lib "$lib"
    st_set upgrade_stored "$stored"
    ev "old install: ${lib} stores ${stored} public photos; 3 are held back"
    upgrade_seed_ingest_profile "$lib_api"
    upgrade_seed_searches "$lib_api"
    upgrade_seed_share "$lib_api"
    upgrade_seed_device "$lib_api"
    upgrade_seed_plate_and_jobs "$lib_api"
    upgrade_seed_legacy_models "$lib"
    upgrade_seed_renamed_class
    upgrade_seed_paused_job "$lib_api"
}

# --- checks (the upgraded install) -----------------------------------------------------------------------------

# run_check NAME FUNCTION: one named check in a subshell, so a failing one does not hide the others.
run_check() {
    local name="$1"
    shift
    if ("$@"); then
        ev "CHECK PASS: ${name}"
    else
        ev "CHECK FAIL: ${name}"
    fi
}

carry_ingest_profile() {
    local lib_api="$1" held name listing
    held="$(mktemp -d "$WORKDIR/held.XXXXXX")"
    api GET "${lib_api}/ingest_profiles"
    expect 200
    [[ "$(jqa --arg n "$UP_PROFILE" '[.profiles[] | select(.name == $n and .valid == true)] | length')" == 1 ]] \
        || fail "ingest profile ${UP_PROFILE} (a raw detector in 0.7.0) is not listed as valid after the upgrade: $(jqa --arg n "$UP_PROFILE" '[.profiles[] | select(.name == $n)] | tostring' | head -c 300)"
    api GET "${lib_api}/ingest_profiles/${UP_PROFILE}/revisions"
    expect 200
    [[ "$(jqa --arg t "$UP_RAW_NOTE" '[.revisions[] | select(.description | contains($t))] | length')" -ge 1 ]] \
        || fail "the revision history of ${UP_PROFILE} has no 0094_raw_detector_output note (\"${UP_RAW_NOTE}\"): $(snippet)"
    api_json POST "${lib_api}/ingest_profiles/${UP_PROFILE}/activate" '{}'
    expect 200
    # the three photos held back from the first ingest, through the revived profile
    listing="$(collect_images)" || exit 1
    while IFS= read -r name; do ln -s -- "$name" "$held/$(basename -- "$name")"; done < <(tail -n 3 <<< "$listing")
    IMAGES_DIR="$held" IMAGE_COUNT=3 ingest_images_into "$lib_api"
    _ingest_profile_off "$lib_api" || true
    expect 200
    ev "profile ${UP_PROFILE} lists as valid, its history has the 0094 note, and it ingested 3 new photos"
}

carry_env() {
    local lib_api="$1" env="${INSTALL_DIR}/.env" old="${INSTALL_DIR}/.env.pre-0.8.0" line key
    [[ -f "$old" ]] || fail ".env.pre-0.8.0 does not exist: the upgrade did not keep the old .env"
    for line in OP_TRITON_PRELOAD "${UP_OLD_ENV[@]%%=*}"; do
        env_has_name "$line" "$old" || fail ".env.pre-0.8.0 has no ${line} line: it is not the old file"
    done
    for key in OP_TRITON_PRELOAD OP_TRITON_ON_DEMAND OP_MODEL_ON_DEMAND OP_INGEST_SECONDARY_DETECTOR_OUTPUT OP_TRT_WORKSPACE_GB OP_REGION_DETECTION_IDENTITY_TEXT OP_REGION_DETECTION_PLATE_TEXT; do
        ! env_has_name "$key" "$env" || fail "the upgraded .env still has ${key}: the upgrade must rename or remove it"
    done
    # A renamed value lives under its new name in the file that held it: .install/managed.env when the installer
    # computed it, .env when a person set it (this seed added legacy models to the list). A copy in .env that equals
    # the managed one is a computed value turned into a person's override, which hides the installer's next value.
    local managed="${INSTALL_DIR}/.install/managed.env" in_env in_managed
    in_env="$(grep -E '^OP_MODEL_PRELOAD=' "$env" 2> /dev/null | tail -n 1 || true)"
    in_managed="$(grep -E '^OP_MODEL_PRELOAD=' "$managed" 2> /dev/null | tail -n 1 || true)"
    [[ -n "$in_env" || -n "$in_managed" ]] || fail "OP_TRITON_PRELOAD was not renamed to OP_MODEL_PRELOAD in the upgraded .env or .install/managed.env"
    [[ -z "$in_env" || "$in_env" != "$in_managed" ]] || fail "OP_MODEL_PRELOAD is the same line in .env and .install/managed.env: the computed 0.7.0 value became a person's override"
    for key in OP_TRITON_PRELOAD OP_TRITON_ON_DEMAND OP_MODEL_ON_DEMAND OP_TRITON_IMAGE TRITON_GPU_ID SEGMENTER_INSTANCES; do
        ! env_has_name "$key" "$managed" || fail "the upgraded .install/managed.env still has ${key}: every container loads it and refuses a retired name"
    done
    # OP_REGION_DETECTION_IDENTITY_TEXT is renamed to OP_REGION_DETECTION_PLATE_TEXT, which then moves into the region
    # profile document the upgrade imports (0.7.0 named an environment profile with no name `region`): the check reads the document, not .env.
    api GET "${lib_api}/region_profiles/region"
    expect 200
    [[ "$(jqb '.body.plate_text')" == true ]] \
        || fail "OP_REGION_DETECTION_IDENTITY_TEXT=true was not carried into the region profile region (plate_text is '$(jqb '.body.plate_text')')"
    api GET "${lib_api}/region_profiles/active"
    expect 200
    [[ "$(jqb '.active.name')" == region ]] \
        || fail "the region profile region is not active in the library project (active is '$(jqb '.active.name')')"
    api GET /ready
    expect 200
    ev "OP_TRITON_PRELOAD is OP_MODEL_PRELOAD, OP_REGION_DETECTION_IDENTITY_TEXT is plate_text of the active region profile region, the two engine settings are gone, .env.pre-0.8.0 holds the old lines, the stack is healthy"
}

# carry_settings LIB_API: every value seeded by upgrade_seed_settings is where 0.8.0 keeps it (plan 25 section 4.4):
# the moved ones served by the settings routes and gone from .env, the secret a mode-600 file and in no .env line,
# the person's own setting still in the short .env, and the old lines in .env.pre-0.8.0.
carry_settings() {
    local lib_api="$1" env="${INSTALL_DIR}/.env" old="${INSTALL_DIR}/.env.pre-0.8.0" line secret
    api GET "${API_PREFIX}/admin/settings"
    expect 200
    [[ "$(jqb '.email.host')" == "${UP_MOVED_ENV[0]#*=}" ]] \
        || fail "OP_SMTP_HOST was not imported: GET ${API_PREFIX}/admin/settings has email.host '$(jqb '.email.host')'"
    [[ "$(jqb '.email.sender')" == "${UP_MOVED_ENV[1]#*=}" ]] \
        || fail "OP_SMTP_FROM was not imported: GET ${API_PREFIX}/admin/settings has email.sender '$(jqb '.email.sender')'"
    [[ "$(jqb '.sign_in.password_min_length')" == "${UP_MOVED_ENV[2]#*=}" ]] \
        || fail "OP_PASSWORD_MIN_LENGTH was not imported: sign_in.password_min_length is '$(jqb '.sign_in.password_min_length')'"
    api GET "${lib_api}/settings/features"
    expect 200
    [[ "$(jqb '.scores')" == on ]] \
        || fail "OP_SCORES_ENABLED=true was not imported into the project's features: scores is '$(jqb '.scores')'"
    for line in "${UP_MOVED_ENV[@]}"; do
        ! env_has_name "${line%%=*}" "$env" || fail "${line%%=*} is still in the upgraded .env: the import must remove it"
    done
    secret="${INSTALL_DIR}/secrets/vlm/env_endpoint"
    [[ -f "$secret" ]] || fail "${UP_SECRET_NAME} did not become the file ${secret}"
    [[ "$(stat -c '%a' "$secret")" == 600 ]] || fail "${secret} is not mode 600"
    [[ "$(< "$secret")" == "$UP_SECRET_VALUE" ]] || fail "${secret} does not hold the value of ${UP_SECRET_NAME}"
    ! env_has_name "$UP_SECRET_NAME" "$env" || fail "${UP_SECRET_NAME} is still a line of the upgraded .env"
    [[ "$(env_value "${UP_KEPT_ENV%%=*}")" == "${UP_KEPT_ENV#*=}" ]] \
        || fail "${UP_KEPT_ENV%%=*} (a setting a person set in 0.7.0) is not kept in the short .env"
    [[ "$(stat -c '%a' "$old")" == 600 ]] || fail "${old} is not mode 600"
    for line in "${UP_MOVED_ENV[@]}" "${UP_SECRET_NAME}=${UP_SECRET_VALUE}" "$UP_KEPT_ENV"; do
        grep -qxF -- "$line" "$old" || fail ".env.pre-0.8.0 does not hold the old line ${line%%=*}"
    done
    ev "moved settings are served by the app and gone from .env, the secret is a mode-600 file, ${UP_KEPT_ENV%%=*} stays in the short .env, .env.pre-0.8.0 holds the old lines"
}

carry_plate() {
    local lib_api="$1" src before after weights ext
    before="$(st_get upgrade_plates_waiting)"
    after="$(upgrade_plates_waiting "$lib_api")"
    [[ "$after" == "$before" ]] || fail "${before} photos waited for plate reading before the upgrade and ${after:-an unknown number} after: the plate reads were redone or lost"
    src="$(st_get upgrade_plate_src)"
    if [[ -z "$src" ]]; then
        ev "plate: ${after} photos wait for plate reading, as before; the old install held no plate detector source (no <weights>/identity_text_detector/identity_text_detector.{onnx,pt}); nothing to carry"
        return 0
    fi
    weights="$(weights_dir)"
    op_cli models status 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -Eq '\[INSTALLED\] +plate_detector' \
        || fail "models status does not show plate_detector as installed after the upgrade"
    ext="${src##*.}"
    [[ -f "${weights}/plate_detector/plate_detector.${ext}" ]] || fail "the supplied detector was not carried to ${weights}/plate_detector/plate_detector.${ext}"
    [[ -f "${weights}/identity_text_detector/identity_text_detector.${ext}" ]] \
        || fail "the old copy ${weights}/identity_text_detector/identity_text_detector.${ext} is gone: the upgrade must copy, not move, the detector"
    [[ -n "$(env_value OP_MODEL_CACHE_DIR)" || ! -e "${INSTALL_DIR}/pytorch_models" ]] \
        || fail "${INSTALL_DIR}/pytorch_models is still there: the upgrade must move it to ${weights}"
    ev "plate: models status shows plate_detector, the detector is copied and the old copy stays, photos waiting for plate reading unchanged (${before})"
}

# Stored vectors are kept, but another engine embeds the query, so near ties may swap: each of the old first five
# must be among the first ten, where a photo that lost its words or vector is not.
carry_search() {
    local lib_api="$1" example text image lost
    example="$(st_get upgrade_example)"
    text="$(upgrade_search_top "$lib_api" 10 --data-urlencode "q=a person walking")"
    image="$(upgrade_search_top "$lib_api" 10 --data-urlencode "example_image_id=${example}")"
    lost="$(upgrade_search_lost "$(st_get upgrade_text_top)" "$text")"
    [[ -z "$lost" ]] || fail "of the text search top five before the upgrade, ${lost} is not among the first ten after it (${text}): words or vectors were lost"
    lost="$(upgrade_search_lost "$(st_get upgrade_image_top)" "$image")"
    [[ -z "$lost" ]] || fail "of the image search top five before the upgrade, ${lost} is not among the first ten after it (${image}): vectors were lost"
    api GET "${lib_api}/ingest/status"
    expect 200
    [[ "$(jqb '.total // 0')" == "$(st_get upgrade_stored)" ]] || fail "the library stores $(jqb '.total // 0') photos after the upgrade, not $(st_get upgrade_stored)"
    local before after
    before="$(st_get upgrade_job_counts)"
    after="$(upgrade_job_counts "$lib_api")"
    [[ "$(upgrade_ingest_count "$before")" == "$(upgrade_ingest_count "$after")" ]] \
        || fail "the ingest jobs were ${before} before the upgrade and are ${after} after: photos were ingested again"
    [[ "$(upgrade_count_of "$before" library_identity_text)" == "$(upgrade_count_of "$after" library_plates)" ]] \
        || fail "the plate jobs were $(upgrade_count_of "$before" library_identity_text) before the upgrade and are $(upgrade_count_of "$after" library_plates) after: a plate job ran for old photos"
    ev "search: the old text and image top five are still found; no photo or ingest job or plate job is new"
}

carry_share() {
    local slug link lib_api="$1"
    slug="$(st_get upgrade_share_slug)"
    link="$(st_get upgrade_share_link)"
    upgrade_share_visit "$slug" "$link"
    api GET "${lib_api}/library/shares/links"
    expect 200
    [[ "$(jqa --arg l "$link" '[.links[] | select(.link_id == $l and .state == "active")] | length')" == 1 ]] \
        || fail "the share link ${link} is not listed as active after the upgrade"
    ev "share: link ${slug} still opens with its password and is listed active"
}

carry_phone() {
    local lib_api="$1" device
    device="$(st_get upgrade_device)"
    api GET "${lib_api}/library/phone/devices"
    expect 200
    [[ "$(jqa --arg d "$device" '[.devices[] | select(.device_id == $d)] | length')" == 1 ]] \
        || fail "the phone ${device} paired in 0.7.0 is not listed after the upgrade"
    api_json PUT "${lib_api}/library/phone/devices/${device}" "$(upgrade_device_report)"
    [[ "$HTTP_CODE" == 200 ]] || fail "a 0.7.0 device report (no pass fields) is refused with HTTP ${HTTP_CODE}: $(snippet)"
    [[ "$(jqb '.device_id')" == "$device" ]] || fail "the device report answered for $(jqb '.device_id'), not ${device}"
    ev "phone: ${device} is still listed and a 0.7.0-shaped device report is accepted"
}

# carry_converted NAME: the model has the converted pair beside its engine file, is in OP_MODEL_PRELOAD, keeps its labels
# and is served with them.
carry_converted() {
    local model="$1" dir="${INSTALL_DIR}/models/$1" shown=""
    local f
    for f in model.json model.safetensors model.plan; do
        [[ -f "${dir}/1/${f}" ]] || fail "${model}: ${dir}/1/${f} is missing: the upgrade did not convert it in the same version folder"
    done
    cmp -s "${dir}/labels.txt" "${_ACC_DIR}/../../models/yolov11_small_trt_end2end/labels.txt" || fail "${model}: labels.txt changed"
    env_list_has OP_MODEL_PRELOAD "$model" || fail "${model}: not back in OP_MODEL_PRELOAD"
    _served() {
        api GET /models/
        [[ "$HTTP_CODE" == 200 ]] || return 1
        shown="$(jqa --arg n "$model" '[.models[] | select(.name == $n and .has_labels == true and .num_classes == '"$UP_CLASSES"')] | length')"
        [[ "$shown" == 1 ]]
    }
    poll "$PHASE_TIMEOUT" _served || fail "${model}: GET /models does not serve it with its ${UP_CLASSES} labels within ${PHASE_TIMEOUT}s"
}

# repair_snapshot: a digest of what a repair may change.
repair_snapshot() {
    (cd "$INSTALL_DIR" && sha256sum .env models/acc_legacy_*/labels.txt models/acc_legacy_*/config.pbtxt models/acc_legacy_*/1/* 2> /dev/null | sort)
}

# upgrade_clear_start_list: the library that holds the promoted legacy model cannot be deleted while the engine loads
# the model at start; the refusal's own sentence, followed to the letter, makes the teardown's delete possible.
upgrade_clear_start_list() {
    [[ -n "$UPGRADE_FROM" && -n "$INSTALL_DIR" ]] || return 0
    local lib="${SLUG}-sd" said list
    env_list_has OP_MODEL_PRELOAD "$UP_MODEL_PROMOTED" || return 0
    api GET "${API_PREFIX}/projects/${lib}"
    [[ "$HTTP_CODE" == 200 ]] || return 0
    api DELETE "${API_PREFIX}/projects/${lib}?confirm=${lib}&force=true"
    expect 409
    [[ "$(jqb '.detail.error')" == model_in_start_list ]] || fail "the delete of ${lib}, whose model ${UP_MODEL_PROMOTED} the engine loads at start, is refused with $(jqb '.detail.error'), not model_in_start_list"
    said="$(jqb '.detail.message')"
    list="$(sed -n -E 's/.* set OP_MODEL_PRELOAD=([a-z0-9_,-]+) in \.env .*/\1/p' <<< "$said")"
    [[ -n "$list" && ",${list}," != *",${UP_MODEL_PROMOTED},"* ]] || fail "the refusal names no start list without ${UP_MODEL_PROMOTED}: ${said}"
    sed -i -E "s/^OP_MODEL_PRELOAD=.*/OP_MODEL_PRELOAD=${list}/" "${INSTALL_DIR}/.env"
    op_cli start >> "$WORKDIR/installer.log" 2>&1 || fail "start with the new start list failed: $(tail -c 300 "$WORKDIR/installer.log")"
    poll "$PHASE_TIMEOUT" live_ok || fail "the stack did not answer /live within ${PHASE_TIMEOUT}s after the start with the new start list"
    ev "DELETE ${lib} -> 409 model_in_start_list; OP_MODEL_PRELOAD set as the answer says and applied with ./openprocessor start"
}

carry_legacy_models() {
    local model weights summary first second
    weights="$(weights_dir)"
    api GET /ready
    expect 200
    [[ "$(jqb '.services.models.ok // false')" == true ]] || fail "the engine is not healthy with the legacy models held out: $(jqb '.services.models.detail // ""')"
    carry_converted "$UP_MODEL_UPLOADED"
    ev "uploaded model ${UP_MODEL_UPLOADED}: converted in place from pytorch_models, in OP_MODEL_PRELOAD, served with ${UP_CLASSES} labels"
    carry_converted "$UP_MODEL_PROMOTED"
    ev "promoted model ${UP_MODEL_PROMOTED}: converted in place from the run's best.pt, in OP_MODEL_PRELOAD, served with ${UP_CLASSES} labels"
    [[ ! -f "${INSTALL_DIR}/models/${UP_MODEL_GONE}/1/model.json" ]] || fail "${UP_MODEL_GONE} has no source and was converted anyway"
    ! env_list_has OP_MODEL_PRELOAD "$UP_MODEL_GONE" || fail "${UP_MODEL_GONE} has no source but is in OP_MODEL_PRELOAD: the engine would stop on it"
    summary="$(sed -n '/Detectors from 0.7.0 that are not converted/,$p' "$WORKDIR/installer.log")"
    grep -q -- "${UP_MODEL_GONE}:" <<< "$summary" || fail "the install summary does not name ${UP_MODEL_GONE}, whose source is gone"
    grep -q -- 'upload it again' <<< "$summary" || fail "the install summary names ${UP_MODEL_GONE} without the fix (upload it again, or promote the run again)"
    ! grep -Eq -- "(${UP_MODEL_UPLOADED}|${UP_MODEL_PROMOTED}):" <<< "$summary" || fail "the install summary names a model that was converted"
    ev "model ${UP_MODEL_GONE}: held out of OP_MODEL_PRELOAD and named in the install summary with the fix; the install did not fail"
    cp -- "${weights}/${UP_MODEL_UPLOADED}.pt" "${weights}/${UP_MODEL_GONE}.pt"
    op_cli repair --yes "${INSTALLER_ARGS_ARR[@]}" >> "$WORKDIR/installer.log" 2>&1 \
        || fail "repair after supplying the source of ${UP_MODEL_GONE} failed: $(tail -c 300 "$WORKDIR/installer.log")"
    poll "$PHASE_TIMEOUT" live_ok || fail "the stack did not answer /live within ${PHASE_TIMEOUT}s after the repair"
    carry_converted "$UP_MODEL_GONE"
    first="$(repair_snapshot)"
    op_cli repair --yes "${INSTALLER_ARGS_ARR[@]}" >> "$WORKDIR/installer.log" 2>&1 \
        || fail "the second repair failed: $(tail -c 300 "$WORKDIR/installer.log")"
    poll "$PHASE_TIMEOUT" live_ok || fail "the stack did not answer /live within ${PHASE_TIMEOUT}s after the second repair"
    second="$(repair_snapshot)"
    [[ "$first" == "$second" ]] || fail "a second repair changed files: $(diff <(echo "$first") <(echo "$second") | head -n 6 | tr '\n' ' ')"
    ev "repair converted ${UP_MODEL_GONE} once its source was supplied; a second repair changed nothing"
}

carry_paused_job() {
    local lib_api="$1" job status paused held
    job="$(st_get upgrade_paused_job)"
    api GET "${lib_api}/pause"
    paused="$(jqb '.paused')"
    api GET "${lib_api}/library/queues"
    held="$(upgrade_queue_paused)"
    api GET "${lib_api}/jobs/${job}"
    status="$(jqb '.status')"
    [[ "$HTTP_CODE" == 200 ]] || status="HTTP ${HTTP_CODE}"
    # release both before any verdict: the hold is for every library, and later phases need the queue
    api POST "${lib_api}/library/queues/${UP_HELD_QUEUE}/resume"
    expect 200
    [[ "$(upgrade_queue_paused)" == false ]] || fail "the queue ${UP_HELD_QUEUE} is still held after its resume: $(snippet)"
    api POST "${lib_api}/resume"
    expect 200
    [[ "$paused" == true ]] || fail "the project paused in 0.7.0 is not paused after the upgrade (paused is '${paused}')"
    [[ "$held" == true ]] || fail "the queue ${UP_HELD_QUEUE} held in 0.7.0 is not held after the upgrade (paused is '${held}')"
    [[ "$status" == queued ]] || fail "the job ${job} that waited in a held queue is not queued after the upgrade: ${status}"
    _job_done() {
        api GET "${lib_api}/jobs/${job}"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        status="$(jqb '.status')"
        case "$status" in failed | cancelled) fail "the job ${job} ended ${status} after the upgrade: $(jqb '.error_message // ""')" ;; esac
        [[ "$status" == completed ]]
    }
    poll "$PHASE_TIMEOUT" _job_done || fail "the job ${job} held before the upgrade did not finish within ${PHASE_TIMEOUT}s after its queue was resumed (last status ${status:-unknown})"
    api GET "${lib_api}/library/exports/${job}"
    expect 200
    [[ "$(jqb '.n_photos')" == "$(st_get upgrade_paused_photos)" && "$(jqb '.file_url // ""')" != "" ]] \
        || fail "the zip of the job ${job} is not ready with its $(st_get upgrade_paused_photos) photos: $(snippet)"
    ev "paused job: the pause and the hold were carried; ${job} finished after the resume and its zip of $(st_get upgrade_paused_photos) photos can be downloaded"
}

# The repair of the rename ran: the class has its former name (only the entry a write answers serves it), the
# project it repaired was recomputed, and the person's label is still in the class.
carry_renamed_class() {
    local ws_api class_id crop group
    ws_api="${API_PREFIX}/projects/$(st_get upgrade_renamed_project)"
    class_id="$(st_get upgrade_renamed_class)"
    crop="$(st_get upgrade_renamed_crop)"
    api GET "${ws_api}/classes/${class_id}"
    expect 200
    group="$(jqb '.group')"
    api_json PUT "${ws_api}/classes/${class_id}" "$(jq -nc --arg g "$group" '{group:$g}')"
    expect 200
    [[ "$(jqa --arg o "$UP_CLASS_OLD" '.former_names | index($o) != null')" == true ]] \
        || fail "the upgrade did not record the former name ${UP_CLASS_OLD} of the class renamed in 0.7.0: $(snippet)"
    _rebuilt() {
        api GET "${ws_api}/jobs?limit=200"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        [[ "$(jqb '[.items[]? | select(.kind == "fold_rebuild" and .status == "completed")] | length > 0')" == true ]]
    }
    poll "$PHASE_TIMEOUT" _rebuilt || fail "no fold_rebuild of the repaired project completed within ${PHASE_TIMEOUT}s: $(snippet)"
    api GET "${ws_api}/crops?ids=${crop}"
    expect 200
    [[ "$(jqb '.crops[0] | "\(.class_id) \(.class_name)"')" == "${class_id} ${UP_CLASS_NEW}" ]] \
        || fail "the object labelled ${UP_CLASS_OLD} in 0.7.0 lost its class over the rename: $(snippet)"
    ev "renamed class: ${UP_CLASS_OLD} is a former name of ${UP_CLASS_NEW}, the project was recomputed and the label is in the class"
}

ph_upgrade_carry() {
    [[ -n "$UPGRADE_FROM" ]] || skip "pass --upgrade-from vX.Y.Z to enable"
    need_install_dir
    local lib lib_api
    lib="$(st_get upgrade_lib)"
    [[ -n "$lib" ]] || fail "upgrade_seed did not run or did not finish: there is nothing to compare the upgraded install with"
    lib_api="${API_PREFIX}/projects/${lib}"
    run_check "env: the retired settings are renamed, removed or imported, the stack is healthy" carry_env "$lib_api"
    run_check "settings: moved ones imported, the secret a file, a person's own setting kept" carry_settings "$lib_api"
    run_check "search: the same top results, no re-ingest, no new plate job" carry_search "$lib_api"
    run_check "plates: plate_detector is installed and no plate was read again" carry_plate "$lib_api"
    run_check "share: a link made in 0.7.0 still opens" carry_share "$lib_api"
    run_check "phone: the device is still listed and a 0.7.0 report is accepted" carry_phone "$lib_api"
    run_check "paused job: the pause and the hold are kept, the job finishes after the resume" carry_paused_job "$lib_api"
    run_check "ingest profile: a raw detector lists as valid, ingests, history has the note" carry_ingest_profile "$lib_api"
    run_check "renamed class: the former name is recorded and the label kept" carry_renamed_class
    run_check "legacy models: converted in place, summary, repair, second repair" carry_legacy_models
}
