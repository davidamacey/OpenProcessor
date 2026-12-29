#!/bin/bash
# =============================================================================
# acceptance_phases_models.sh - every model of the catalog answers, and an uploaded detector works like a built-in one
# =============================================================================
# Sourced by acceptance_run.sh. Not runnable on its own.
#   models_work        load every catalog model that is on and built and call it through the route that serves it
#   uploaded_detector  upload the pinned public checkpoint, run it in a library's ingest beside the default detector,
#                      turn it off and on, delete it
# Turning a model off changes a server setting, which asks a signed-in administrator who confirmed the password (an
# API key cannot): uploaded_detector signs in with OP_LIVE_OWNER_EMAIL and OP_LIVE_OWNER_PASSWORD_FILE, the login
# every live tool uses (frontend/e2e/fixtures/live_auth.py).

# Variables are assigned by acceptance_run.sh before this file is sourced.
# shellcheck disable=SC2154

# The plan of /analyze that names every branch it can run; a branch no model that is on serves is left out.
MODELS_ANALYZE_BRANCHES='detect embed_frame embed_crops faces face_embed ocr'
# The stages a default install runs: each has a model that is on and built, unless the catalog declares it off.
MODELS_STAGES='detect faces embed_frame ocr pose'
# `serves($s)`: the catalog row (stages as ids, or as objects with a `stage`) is used by the stage $s.
_MODELS_JQ='def serves($s): any(.stages[]?; (.stage? // .) == $s);'
MODELS_PHOTOS=()

_models_photos() {
    local listing
    # not `< <(collect_images)`: its `fail` would end only the process substitution
    listing="$(collect_images)" || exit 1
    mapfile -t MODELS_PHOTOS <<< "$listing"
}

# _models_first MODEL FILTER FIELD PATH: POST the photos one by one to PATH (multipart field FIELD) until the
# answer satisfies the jq FILTER; sets MODELS_HIT to that photo. A refused call fails at once, naming MODEL.
MODELS_HIT=""
_models_first() {
    local model="$1" filter="$2" field="$3" path="$4" photo
    for photo in "${MODELS_PHOTOS[@]}"; do
        api POST "$path" -F "${field}=@${photo}"
        [[ "$HTTP_CODE" == 200 ]] || fail "models_work: ${model}: HTTP ${HTTP_CODE} from ${path}: $(snippet)"
        if jq -e "$filter" "$BODY" > /dev/null 2>&1; then
            MODELS_HIT="$photo"
            return 0
        fi
    done
    fail "models_work: ${model}: ${path} answered none of ${#MODELS_PHOTOS[@]} photos with what it returns (${filter}): $(snippet)"
}

_models_load() {
    local model="$1" who="${2:-models_work}"
    api POST "/models/${model}/load"
    [[ "$HTTP_CODE" == 200 ]] || fail "${who}: ${model}: load answered HTTP ${HTTP_CODE}: $(snippet)"
    _model_ready() {
        api GET "/models/${model}/status"
        [[ "$HTTP_CODE" == 200 && "$(jqb '.frame_engine_status')" == READY ]]
    }
    poll "$PHASE_TIMEOUT" _model_ready || fail "${who}: ${model}: not READY within ${PHASE_TIMEOUT}s: $(snippet)"
}

_models_evictions() {
    if [[ -z "$API_METRICS_URL" ]]; then
        ev "SKIP-PART: no --api-metrics-url; the evictions of this walk are not counted"
        return 0
    fi
    BODY="$WORKDIR/models.metrics"
    curl -sS --max-time "$HTTP_TIMEOUT" -o "$BODY" "$API_METRICS_URL" 2>> "$WORKDIR/curl.err" \
        || fail "models_work: cannot read the API metrics at ${API_METRICS_URL}"
    ev "evictions counted by the server: $(awk '/^op_model_evictions_total[{ ]/ { n += $NF } END { printf "%d", n }' "$BODY")"
}

# _models_expected: the catalog in $BODY has a detector, and a model that is on and built for every stage of
# MODELS_STAGES that no row declares off. The other embedding family serves no core route, so it does not count.
_models_expected() {
    local stage off
    jq -e 'any(.models[]; .on and .built and .task == "detect")' "$BODY" > /dev/null 2>&1 \
        || fail "models_work: no model that is on and built has the task detect: $(snippet)"
    for stage in $MODELS_STAGES; do
        jq -e --arg s "$stage" "$_MODELS_JQ"' any(.models[]; .on and .built and .model_set != "other_family" and serves($s))' \
            "$BODY" > /dev/null 2>&1 && continue
        off="$(jq -r --arg s "$stage" "$_MODELS_JQ"' [.models[] | select(.on == false and serves($s)) | .name] | join(", ")' "$BODY")"
        [[ -n "$off" ]] \
            || fail "models_work: no model that is on and built serves the stage ${stage}, and none is declared off: $(snippet)"
        ev "SKIP-PART: the stage ${stage} is off (${off})"
    done
}

# _models_library POSE_MODEL OTHER_MODEL: the models no core route reaches run in one ingest each. The other embedding
# family is chosen as a library's encoder (OTHER_MODEL, a library-only choice). The pose stage (POSE_MODEL) is turned on
# in a workspace: its boxes are read back on the image routes, which a library does not serve. Either may be empty.
_models_library() {
    local pose="$1" other="$2"
    [[ -z "$pose" ]] || _models_pose_ingest "$pose"
    [[ -z "$other" ]] || _models_encoder_ingest "$other"
}

# _models_ingest_one API PHOTO WHAT: upload PHOTO there and wait until it is listed.
_models_ingest_one() {
    local lib="$1" photo="$2" what="$3" before
    api GET "${lib}/ingest/status"
    expect 200
    before="$(jqb '.total // 0')"
    api POST "${lib}/ingest/upload" -F source=acceptance -F "images=@${photo}"
    expect 200
    _models_ingested() {
        api GET "${lib}/ingest/status"
        [[ "$HTTP_CODE" == 200 ]] && (($(jqb '.total // 0') > before))
    }
    poll "$PHASE_TIMEOUT" _models_ingested || fail "models_work: ${what}: the photo never appeared: $(snippet)"
}

_models_pose_ingest() {
    local pose="$1" project="${SLUG}-pose" api_at image_id
    # a photo with a person, found by the default detector
    _models_first "$pose" 'any(.detections[]?; .class_name == "person")' image /detect
    local photo="$MODELS_HIT"
    api_at="${API_PREFIX}/projects/${project}"
    need_absent project "$project" "$api_at"
    track_extra_project "$project"
    create_project_and_wait "$project"
    api GET "${api_at}/processing"
    expect 200
    api_json PUT "${api_at}/processing" \
        "$(jq -c '{stages: (.stages + {pose: true}), expected_revision: .revision}' "$BODY")"
    [[ "$HTTP_CODE" == 200 ]] || fail "models_work: ${pose}: turning the pose stage on answered HTTP ${HTTP_CODE}: $(snippet)"
    _models_ingest_one "$api_at" "$photo" "$pose"
    api GET "${api_at}/images?limit=1"
    expect 200
    image_id="$(jqb '.items[0].image_id')"
    api GET "${api_at}/images/${image_id}"
    expect 200
    jq -e --arg m "$pose" 'any(.boxes[]; .detector == $m)' "$BODY" > /dev/null 2>&1 \
        || fail "models_work: ${pose}: no box of the ingested photo comes from it: $(jq -c '[.boxes[].detector]' "$BODY" 2> /dev/null)"
    ev "a workspace ingest with the pose stage on ran ${pose}"
}

_models_encoder_ingest() {
    local other="$1" library="${SLUG}-walk" lib encoder install
    _models_first "$other" 'any(.detections[]?; .class_name == "person")' image /detect
    local photo="$MODELS_HIT"
    lib="${API_PREFIX}/projects/${library}"
    need_absent project "$library" "$lib"
    track_extra_project "$library"
    create_project_and_wait "$library" "" library
    api GET "${lib}/library/encoder"
    expect 200
    install="$(jqb '.install_encoder')"
    case "$install" in
        pe) encoder=mobileclip ;;
        mobileclip) encoder=pe ;;
        *) fail "models_work: ${other}: the library names no install encoder: $(snippet)" ;;
    esac
    api_json PUT "${lib}/library/encoder" \
        "$(jq -c --arg e "$encoder" '{encoder: $e, expected_revision: .revision}' "$BODY")"
    [[ "$HTTP_CODE" == 200 || "$HTTP_CODE" == 202 ]] \
        || fail "models_work: ${other}: choosing the encoder ${encoder} answered HTTP ${HTTP_CODE}: $(snippet)"
    _models_encoder_ready() {
        api GET "${lib}/library/encoder"
        [[ "$HTTP_CODE" == 200 && "$(jqb '.encoder')" == "$encoder" && "$(jqb '.state')" == ready ]]
    }
    poll "$PHASE_TIMEOUT" _models_encoder_ready \
        || fail "models_work: ${other}: the library did not move to ${encoder} within ${PHASE_TIMEOUT}s: $(snippet)"
    _models_ingest_one "$lib" "$photo" "$other"
    ev "a library ingest ran with ${encoder}"
}

ph_models_work() {
    local row model task model_set stages stage stages_on=" " walked=0 pose="" other=""
    local -a rows=()
    local -A serves=()
    _models_photos
    api GET /models/catalog
    expect 200
    mapfile -t rows < <(jqb '.models[] | select(.on and .built)
        | [.name, (.task // "-"), (.model_set // "-"), ([.stages[]? | .stage? // .] | join(" "))] | @tsv')
    ((${#rows[@]})) && [[ -n "${rows[0]}" ]] || fail "models_work: the catalog lists no model that is on and built: $(snippet)"
    _models_expected

    for row in "${rows[@]}"; do
        IFS=$'\t' read -r model task model_set stages <<< "$row"
        _models_load "$model"
        if [[ "$task" == detect ]]; then
            _models_first "$model" "(.model.name == \"${model}\") and (.detections | type == \"array\")" image \
                "/detect?model_name=${model}"
        fi
        if [[ "$model_set" == other_family ]]; then
            [[ -n "$other" ]] || other="$model"
        else
            for stage in $stages; do
                [[ -n "${serves[$stage]:-}" ]] || serves[$stage]="$model"
                stages_on+="${stage} "
            done
        fi
        walked=$((walked + 1))
    done
    ev "loaded and checked ${walked} models that are on and built"

    # the families the core routes reach: one call each, named after the first model of the stage
    if [[ -n "${serves[faces]:-}" ]]; then
        _models_first "${serves[faces]}" '.num_faces > 0' image /faces/detect
    fi
    if [[ -n "${serves[embed_frame]:-}" ]]; then
        _models_first "${serves[embed_frame]}" '.embedding | length > 0' image /embed/image
        api POST "/search/text?text=a%20person&top_k=1"
        [[ "$HTTP_CODE" == 200 ]] \
            || fail "models_work: ${serves[embed_frame]}: HTTP ${HTTP_CODE} from /search/text: $(snippet)"
    fi
    if [[ -n "${serves[ocr]:-}" ]]; then
        _models_first "${serves[ocr]}" '.num_texts > 0' image /ocr/predict
    fi

    local branches="" plan
    for stage in $MODELS_ANALYZE_BRANCHES; do
        [[ "$stage" == detect || "$stages_on" == *" ${stage} "* ]] && branches+="${stage} "
    done
    plan="$(jq -nc --arg b "$branches" '{branches: ($b | split(" ") | map(select(length > 0)))}')"
    api POST /analyze -F "plan=${plan}" -F "image=@${MODELS_HIT:-${MODELS_PHOTOS[0]}}"
    [[ "$HTTP_CODE" == 200 ]] || fail "models_work: /analyze: HTTP ${HTTP_CODE}: $(snippet)"
    jq -e '[.branches[] | select(.status == "error")] | length == 0' "$BODY" > /dev/null 2>&1 \
        || fail "models_work: /analyze: a branch failed: $(jq -c '.branches' "$BODY" 2> /dev/null)"
    ev "/analyze ran ${branches}with no branch in error"

    pose="${serves[pose]:-}"
    _models_library "$pose" "$other"

    api GET /ready
    expect 200
    _models_evictions
}

# ---------------------------------------------------------------------------
# uploaded_detector
# ---------------------------------------------------------------------------
# What the phase still has to undo when it ends early (its own subshell's EXIT trap).
_UP_MODEL="" _UP_LIB_API="" _UP_TURNED_OFF="" _UP_SESSION=""

# _admin_session: sign in as the owner, confirm the password (step-up), and write the session's headers to
# _UP_SESSION, a private file curl reads; the password is read from its file and is never an argument.
_admin_session() {
    [[ -n "${OP_LIVE_OWNER_EMAIL:-}" && -n "${OP_LIVE_OWNER_PASSWORD_FILE:-}" ]] \
        || fail "turning a model off needs a signed-in administrator: set OP_LIVE_OWNER_EMAIL and OP_LIVE_OWNER_PASSWORD_FILE"
    [[ -r "$OP_LIVE_OWNER_PASSWORD_FILE" ]] || fail "cannot read OP_LIVE_OWNER_PASSWORD_FILE"
    local body="$WORKDIR/login.json" headers="$WORKDIR/login.headers" origin="${OP_LIVE_ORIGIN:-$BASE_URL}" cookie
    local AUTH_HEADER_FILE="$WORKDIR/session.headers"
    (
        umask 077
        printf 'Origin: %s\n' "$origin" > "$AUTH_HEADER_FILE"
        jq -nc --arg e "$OP_LIVE_OWNER_EMAIL" --rawfile p "$OP_LIVE_OWNER_PASSWORD_FILE" \
            '{email: $e, password: ($p | gsub("^\\s+|\\s+$"; ""))}' > "$body"
        : > "$headers"
    )
    api POST "${API_PREFIX}/auth/login" -H 'Content-Type: application/json' -D "$headers" --data "@${body}"
    [[ "$HTTP_CODE" == 200 ]] || fail "signing in as the owner answered HTTP ${HTTP_CODE}"
    cookie="$(sed -n 's/^[Ss]et-[Cc]ookie: *\(__Host-op_session=[^;]*\).*/\1/p' "$headers" | head -n 1)"
    [[ -n "$cookie" ]] || fail "the sign-in set no session cookie"
    printf 'Cookie: %s\n' "$cookie" >> "$AUTH_HEADER_FILE"
    (
        umask 077
        jq -c '{password}' "$body" > "${body}.reauth"
    )
    : > "$headers"
    api POST "${API_PREFIX}/auth/reauth" -H 'Content-Type: application/json' -D "$headers" --data "@${body}.reauth"
    [[ "$HTTP_CODE" == 200 || "$HTTP_CODE" == 204 ]] || fail "confirming the password answered HTTP ${HTTP_CODE}"
    # the step-up issues a new session and ends the old token
    cookie="$(sed -n 's/^[Ss]et-[Cc]ookie: *\(__Host-op_session=[^;]*\).*/\1/p' "$headers" | head -n 1)"
    [[ -n "$cookie" ]] || fail "confirming the password set no new session cookie"
    printf 'Origin: %s\nCookie: %s\n' "$origin" "$cookie" > "$AUTH_HEADER_FILE"
    _UP_SESSION="$AUTH_HEADER_FILE"
}

# _set_turned_off JSON_LIST: store the list of turned-off models as the signed-in owner; sets HTTP_CODE.
_set_turned_off() {
    local list="$1" revision
    api GET "${API_PREFIX}/admin/settings"
    [[ "$HTTP_CODE" == 200 ]] || return 1
    revision="$(jqb '.revision')"
    local AUTH_HEADER_FILE="$_UP_SESSION"
    api_json PATCH "${API_PREFIX}/admin/settings" \
        "$(jq -nc --argjson r "$revision" --argjson off "$list" '{expected_revision: $r, models: {turned_off: $off}}')"
    [[ "$HTTP_CODE" == 200 ]]
}

# _ingest_profile_off PROJECT_API: turn off the project's active ingest profile, naming the one that is
# active now (the API refuses a change that does not); sets HTTP_CODE.
_ingest_profile_off() {
    local lib="$1" current
    api GET "${lib}/ingest_profiles/active"
    [[ "$HTTP_CODE" == 200 ]] || return 1
    current="$(jqb '{name: .active.name, revision: .active.revision}')"
    api_json POST "${lib}/ingest_profiles/deactivate" "$(jq -nc --argjson c "$current" '{expected_active: $c}')"
    [[ "$HTTP_CODE" == 200 ]]
}

_uploaded_undo() {
    if ((! KEEP_DATA)); then
        [[ -z "$_UP_LIB_API" ]] || _ingest_profile_off "$_UP_LIB_API" || true
        [[ -z "$_UP_TURNED_OFF" ]] || _set_turned_off "$_UP_TURNED_OFF" || true
        [[ -z "$_UP_MODEL" ]] || api DELETE "/models/${_UP_MODEL}?force=true"
    fi
    # the files that hold the password or the session never outlive the phase
    rm -f -- "$WORKDIR/login.json" "$WORKDIR/login.json.reauth" "$WORKDIR/login.headers" "$WORKDIR/session.headers"
}

# the jq form of the one name-equality rule (src/utils/class_names.py normalize_class_name)
_UP_SLUG_JQ='def slug: ascii_downcase | gsub("[^a-z0-9]+"; "_") | gsub("^_+|_+$"; "");'

ph_uploaded_detector() {
    local checkpoint="$WORKDIR/uploaded_checkpoint.pt" name task_id classes builtin library="${SLUG}-models"
    local photo image_id before turned_off began
    name="acc_up_${SLUG//-/_}"
    name="${name:0:64}"
    _models_photos
    upgrade_fetch_checkpoint "$checkpoint" || fail "cannot fetch the pinned public checkpoint"
    trap _uploaded_undo EXIT
    _admin_session

    api POST /models/upload -F "purpose=acceptance: find everyday objects" -F "served_name=${name}" \
        -F "file=@${checkpoint};filename=${name}.pt"
    expect 200
    task_id="$(jqb '.task_id')"
    _UP_MODEL="$name"
    ev "upload accepted: export job ${task_id} for ${name}"
    _export_ended() {
        api GET "/models/export/${task_id}"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        case "$(jqb '.status')" in completed | failed | cancelled) return 0 ;; esac
        return 1
    }
    began=$(date +%s)
    poll "$EXPORT_TIMEOUT" _export_ended \
        || fail "the export of ${name} did not end within ${EXPORT_TIMEOUT}s, last step '$(jqb '.current_step')': $(snippet)"
    [[ "$(jqb '.status')" == completed ]] || fail "the export of ${name} ended $(jqb '.status'): $(jqb '.error_code'): $(jqb '.error')"
    ev "export of ${name} completed after $(($(date +%s) - began)) s"
    [[ "$(jqb '.task')" == detect ]] || fail "the export of ${name} read the task $(jqb '.task'), wanted detect"
    classes="$(jq -c "$_UP_SLUG_JQ"' [.class_names[]? | slug]' "$BODY")"
    [[ "$classes" != '[]' ]] || fail "the export of ${name} read no class names: $(snippet)"

    api GET /models/catalog
    expect 200
    jq -e --arg n "$name" --argjson c "$classes" "$_UP_SLUG_JQ"'
        any(.models[]; .name == $n and .kind == "uploaded" and .on == true and .task == "detect"
            and ([.class_names[]? | slug] == $c))' "$BODY" > /dev/null 2>&1 \
        || fail "the catalog does not list ${name} as uploaded, on, with its task and class names: $(snippet)"
    ev "catalog lists ${name}: uploaded, on, detect"

    _models_first "$name" '.detections | length > 0' image /detect
    photo="$MODELS_HIT"
    builtin="$(jqb '.model.name')"

    need_absent project "$library" "${API_PREFIX}/projects/${library}"
    track_extra_project "$library"
    # a workspace: this phase reads the photo back on the image routes, which a library does not serve
    create_project_and_wait "$library"
    _UP_LIB_API="${API_PREFIX}/projects/${library}"
    api_json POST "${_UP_LIB_API}/ingest_profiles" "$(jq -nc --arg b "$builtin" --arg u "$name" \
        '{name: "acc-uploaded", body: {detectors: [{model: $b}, {model: $u}]}}')"
    expect 201
    api_json POST "${_UP_LIB_API}/ingest_profiles/acc-uploaded/activate" '{}'
    expect 200
    api GET "${_UP_LIB_API}/ingest/status"
    expect 200
    before="$(jqb '.total // 0')"
    api POST "${_UP_LIB_API}/ingest/upload" -F source=acceptance -F "images=@${photo}"
    expect 200
    _uploaded_ingested() {
        api GET "${_UP_LIB_API}/ingest/status"
        [[ "$HTTP_CODE" == 200 ]] && (($(jqb '.total // 0') > before))
    }
    poll "$PHASE_TIMEOUT" _uploaded_ingested || fail "the photo never appeared in the workspace ${library}: $(snippet)"
    api GET "${_UP_LIB_API}/images?limit=1"
    expect 200
    image_id="$(jqb '.items[0].image_id')"
    api GET "${_UP_LIB_API}/images/${image_id}"
    expect 200
    jq -e --arg u "$name" --argjson c "$classes" "$_UP_SLUG_JQ"'
        any(.boxes[]; .kind == "item" and .detector == $u
            and (((.class_name // .label // "") | slug) as $k | $c | index($k) != null))' "$BODY" > /dev/null 2>&1 \
        || fail "no box of the photo comes from ${name} with one of its classes: $(jq -c '[.boxes[] | {detector, class_name, label}]' "$BODY" 2> /dev/null)"
    jq -e --arg b "$builtin" 'any(.boxes[]; .kind == "item" and .detector == $b)' "$BODY" > /dev/null 2>&1 \
        || fail "no box of the photo comes from the default detector ${builtin}: $(jq -c '[.boxes[] | {detector, class_name, label}]' "$BODY" 2> /dev/null)"
    ev "ingest ran both detectors: boxes of ${name} and of ${builtin}"

    api POST "/detect?model_name=${name}" -F "image=@${photo}"
    expect 200
    jq -e --argjson c "$classes" "$_UP_SLUG_JQ"'
        (.detections | length > 0) and all(.detections[]; (.class_name // "") | slug as $k | $c | index($k) != null)' \
        "$BODY" > /dev/null 2>&1 || fail "/detect?model_name=${name} did not answer with its named classes: $(snippet)"
    ev "/detect?model_name=${name} answers with named classes"

    # a model an active profile runs cannot be turned off
    _ingest_profile_off "$_UP_LIB_API" || true
    expect 200
    api GET "${API_PREFIX}/admin/settings"
    expect 200
    turned_off="$(jq -c '.models.turned_off // []' "$BODY")"
    _UP_TURNED_OFF="$turned_off"
    _set_turned_off "$(jq -nc --argjson off "$turned_off" --arg n "$name" '$off + [$n]')" \
        || fail "turning ${name} off answered HTTP ${HTTP_CODE}: $(snippet)"
    api POST "/detect?model_name=${name}" -F "image=@${photo}"
    [[ "$HTTP_CODE" == 409 && "$(jqb '.detail.error')" == model_disabled ]] \
        || fail "a call of the turned-off ${name} answered HTTP ${HTTP_CODE}, wanted 409 model_disabled: $(snippet)"
    api GET /models/
    expect 200
    jq -e --arg n "$name" 'all(.models[]; .name != $n or .status != "READY")' "$BODY" > /dev/null 2>&1 \
        || fail "the engine still holds the turned-off ${name} loaded: $(snippet)"
    ev "${name} turned off: 409 model_disabled, not loaded"
    _set_turned_off "$turned_off" || fail "turning ${name} on again answered HTTP ${HTTP_CODE}: $(snippet)"
    _UP_TURNED_OFF=""

    api DELETE "/models/${name}"
    expect 200
    _UP_MODEL=""
    ev "${name} turned on again and deleted"
}
