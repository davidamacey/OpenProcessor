#!/bin/bash
# =============================================================================
# acceptance_phases_reload.sh - work that arrives while the models are not there
# =============================================================================
# ingest_after_train: a person uploads photos the moment a training run frees the card and the models load again.
# import_during_reload: a person starts a dataset import while the encoders it needs are being reloaded.
# Sourced by acceptance_run.sh after acceptance_phases_import.sh (create_extra_project, export_source, preview_import,
# wait_import; _models_load comes from acceptance_phases_models.sh at run time).
# shellcheck disable=SC2154

AFTER_TRAIN_PHOTOS=16
# No single request of the upload may take this long (s); a try the server asked to repeat counts alone.
REQUEST_MAX_S="${ACC_REQUEST_MAX_S:-60}"
# The encoders every photo of a project goes through (the settings PE_IMAGE_MODEL and PE_CROP_MODEL).
RELOAD_MODELS="pe_image_encoder pe_crop_encoder"

# _vectors_whole PROJECT_API: no item of the project is left without its vector.
_vectors_whole() {
    local state
    for state in failed deferred; do
        api_known "$1/crops?embedding_state=${state}&limit=1"
        [[ "$(jqb '.total')" == 0 ]] || fail "$(jqb '.total') items of $1 have no vector (embedding_state ${state})"
    done
}

ph_ingest_after_train() {
    [[ -n "$(st_get train_job)" ]] || skip "no training run in this session"
    local project listing f base stored
    local -a photos=() args=()
    listing="$(IMAGE_COUNT=$AFTER_TRAIN_PHOTOS collect_images)" || exit 1
    mapfile -t photos <<< "$listing"
    ((${#photos[@]} == AFTER_TRAIN_PHOTOS)) || fail "needs ${AFTER_TRAIN_PHOTOS} photos, found ${#photos[@]}"
    # a new project: the run's own already holds these photos, and a copy needs no model
    project="${SLUG}-after"
    create_extra_project "$project"
    base="${API_PREFIX}/projects/${project}"
    for f in "${photos[@]}"; do args+=(-F "images=@${f}"); done
    # one request, the way the web app sends a selection of this size
    HTTP_LONGEST_S=0
    api POST "${base}/ingest/upload" -F source=acceptance "${args[@]}"
    expect 200
    ev "uploaded ${AFTER_TRAIN_PHOTOS} photos right after train: longest request ${HTTP_LONGEST_S} s"
    stored="$(jqb '[.results[]? | select(.status == "success" and (.n_embed_failed // 0) == 0 and ((.detector_errors // []) | length) == 0)] | length')"
    [[ "$stored" == "$AFTER_TRAIN_PHOTOS" ]] || fail "only ${stored} of ${AFTER_TRAIN_PHOTOS} photos were stored whole: $(jq -c \
        '[.results[]? | select(.status != "success" or (.n_embed_failed // 0) != 0 or ((.detector_errors // []) | length) != 0)
            | {status, error_kind, n_embed_failed, detector_errors}]' "$BODY" | head -c 600)"
    api_known "${base}/ingest/status"
    [[ "$(jqb '.total')" == "$AFTER_TRAIN_PHOTOS" ]] || fail "the project lists $(jqb '.total') of the ${AFTER_TRAIN_PHOTOS} photos it stored"
    _vectors_whole "$base"
    awk -v s="$HTTP_LONGEST_S" -v max="$REQUEST_MAX_S" 'BEGIN { exit !(s + 0 < max + 0) }' \
        || fail "a request took ${HTTP_LONGEST_S} s, the bound is ${REQUEST_MAX_S} s"
}

ph_import_during_reload() {
    local export_name project base model started code id job during refusal=""
    api GET "${PROJECT_API}/export/datasets"
    expect 200
    export_name="$(jqb '(.datasets // []) | map(select(.kind == "yolo")) | .[0].export_name // empty')"
    [[ -n "$export_name" ]] || skip "no multi-class export to import (the export phase did not run)"
    api GET /models/catalog
    expect 200
    for model in $RELOAD_MODELS; do
        jq -e --arg m "$model" 'any(.models[]; .name == $m and .on and .built)' "$BODY" > /dev/null 2>&1 \
            || fail "the catalog lists no model ${model} that is on and built: $(snippet)"
    done
    project="${SLUG}-reload"
    create_extra_project "$project"
    base="${API_PREFIX}/projects/${project}"
    preview_import "$project" "$(export_source "$export_name")"

    # From the first unload to the last load nothing fails the phase at once: a model this phase took down is
    # loaded again whatever happened, or every later phase would run against a stack it did not leave.
    for model in $RELOAD_MODELS; do
        api POST "/models/${model}/unload?force=true"
        if [[ "$HTTP_CODE" != 200 ]]; then
            refusal="unload ${model}: HTTP ${HTTP_CODE}: $(snippet)"
            break
        fi
        api GET "/models/${model}/status"
        if [[ "$(jqb '.frame_engine_status')" == READY ]]; then
            refusal="${model} is still READY after its unload: nothing is being reloaded"
            break
        fi
    done
    code="" started="" during=""
    if [[ -z "$refusal" ]]; then
        api_json POST "${base}/datasets/imports" "$IMPORT_REQ"
        code="$HTTP_CODE" started="$BODY"
        if [[ "$code" == 200 || "$code" == 202 ]]; then
            id="$(jqb '.import_id')"
            api GET "${base}/datasets/imports/${id}"
            during="$(jqb '.status')"
        fi
    fi
    for model in $RELOAD_MODELS; do
        _models_load "$model" import_during_reload
    done
    [[ -z "$refusal" ]] || fail "$refusal"
    BODY="$started"
    [[ "$code" == 200 || "$code" == 202 ]] || fail "the import did not start: HTTP ${code}: $(snippet)"
    ev "import ${id} started with ${RELOAD_MODELS// /, } unloaded; its status before the load was ${during}"
    case "$during" in
        completed*) fail "the import was over before the encoders were loaded again: nothing was proven" ;;
    esac
    wait_import "$project" "$id"

    job="$(jqb '.job_id')"
    jq -e --argjson n "$IMPORT_IMAGES" '.report | (.images_failed // 0) == 0 and (.images_skipped // 0) == 0
        and (.images_created // 0) + (.images_reused // 0) == $n and $n > 0 and (.items_created // 0) > 0' "$BODY" > /dev/null \
        || fail "the import lost photos: the preview named ${IMPORT_IMAGES}, the report says $(jq -c \
            '.report | {images_created, images_reused, images_failed, images_skipped, items_created}' "$BODY")"
    local created items
    created="$(jqb '.report.images_created')"
    items="$(jqb '.report.items_created')"
    api GET "${base}/stats"
    expect 200
    [[ "$(jqb '.counts.images')" == "$created" ]] || fail "the project counts $(jqb '.counts.images') photos, the import created ${created}"
    (($(jqb '.counts.items // 0') >= items)) || fail "the project counts $(jqb '.counts.items') items, the import created ${items}"
    _vectors_whole "$base"
    api GET "${base}/jobs/${job}"
    expect 200
    [[ "$(jqb '.retry_count')" == 0 ]] || fail "the import's job used up an attempt on a transient error: $(snippet)"
    ev "import ${id}: ${created} photos, ${items} items, job attempt $(jqb '.attempt'), retry_count 0"
}
