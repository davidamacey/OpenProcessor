#!/bin/bash
# =============================================================================
# acceptance_phases_library.sh - the library_ingest and send_to_project phases
# =============================================================================
# Sourced by acceptance_run.sh after acceptance_phases.sh (it uses ingest_images_into and
# create_project_and_wait from there, track_extra_project from acceptance_phases_import.sh). With
# --with-library the walk's photos enter a throwaway library project and a send copies them into the
# training project (created by project_create); every later phase then runs on the training project
# unchanged. Without the option both phases skip and the walk is as before. Not runnable on its own.

# Variables are assigned by acceptance_run.sh before this file is sourced.
# shellcheck disable=SC2154

LIBRARY_JOB_FINAL='completed|completed_with_errors|failed|cancelled|interrupted'

# library_api: the project route of the throwaway library (set by library_ingest).
library_api() { echo "${API_PREFIX}/projects/$(st_get library_slug)"; }

ph_library_ingest() {
    ((WITH_LIBRARY)) || skip "needs --with-library"
    local lib="${SLUG}-lib" lib_api stored total summed
    lib_api="${API_PREFIX}/projects/${lib}"
    api GET "$lib_api"
    [[ "$HTTP_CODE" == 404 ]] || fail "library '${lib}' already exists (HTTP ${HTTP_CODE}); refusing to reuse and later delete it"
    track_extra_project "$lib"
    st_set library_slug "$lib"
    create_project_and_wait "$lib" "" library
    ingest_images_into "$lib_api"
    api GET "${lib_api}/ingest/status"; expect 200
    stored="$(jqb '.total // 0')"
    # the month counts must add up to the photos the library stored
    _buckets_add_up() {
        api GET "${lib_api}/library/timeline/buckets"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        total="$(jqb '.total')"
        summed="$(jqb '[.buckets[].count] | add // 0')"
        [[ "$total" == "$summed" && "$total" == "$stored" ]]
    }
    poll "$PHASE_TIMEOUT" _buckets_add_up \
        || fail "timeline buckets of ${lib}: total=${total:-?} sum=${summed:-?}, library stored ${stored}"
    st_set library_photos "$stored"
    ev "library ${lib} stores ${stored} photos; timeline buckets add up ($(jqb '.buckets | length') buckets, undated $(jqb '.undated_count'))"
}

# send_body DRY_RUN: the whole library to the training project (it exists and is empty: `existing` target).
send_body() {
    jq -nc --arg s "$SLUG" --argjson dry "$1" \
        '{selection:{filter:{}}, target:{slug:$s}, include_items:true, dry_run:$dry}'
}

ph_send_to_project() {
    ((WITH_LIBRARY)) || skip "needs --with-library"
    [[ -n "$(st_get library_slug)" ]] || fail "library_ingest did not create the library"
    local lib_api n_photos n_items n_classes job_id status result base_total
    lib_api="$(library_api)"
    api_json POST "${lib_api}/library/send_to_project" "$(send_body true)"; expect 200
    n_photos="$(jqb '.n_photos')"
    n_items="$(jqb '.n_items')"
    n_classes="$(jqb '.classes | length')"
    [[ "$(jqb '.job_id')" == null ]] || fail "the dry run started a job: $(snippet)"
    [[ "$n_photos" =~ ^[0-9]+$ && "$n_photos" -gt 0 ]] || fail "the dry run would send no photos: $(snippet)"
    ev "dry run: ${n_photos} photos, ${n_items} items, ${n_classes} classes, left out by rules $(jqb '.n_left_out_by_rules')"
    api GET "${PROJECT_API}/ingest/status"; expect 200
    base_total="$(jqb '.total // 0')"

    api_json POST "${lib_api}/library/send_to_project" "$(send_body false)"; expect 200
    job_id="$(jqb '.job_id')"
    [[ -n "$job_id" && "$job_id" != null ]] || fail "the send answered no job_id: $(snippet)"
    ev "send job ${job_id} started"
    _send_finished() {
        api GET "${lib_api}/jobs/${job_id}"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        status="$(jqb '.status')"
        [[ "$status" =~ ^(${LIBRARY_JOB_FINAL})$ ]]
    }
    poll "$PHASE_TIMEOUT" _send_finished || fail "send job ${job_id} not finished within ${PHASE_TIMEOUT}s (status ${status:-unknown})"
    [[ "$status" == completed ]] || fail "send job ${job_id} ended ${status}: $(jqb '.error_code // ""') $(jqb '.error_message // ""')"
    result="$(jqb '.result')"
    ev "send job ${job_id} result: ${result}"
    local got_photos got_items got_classes
    got_photos="$(jq -r '.n_photos_copied' <<< "$result")"
    got_items="$(jq -r '.n_items_copied' <<< "$result")"
    got_classes="$(jq -r '.n_classes_copied' <<< "$result")"
    [[ "$got_photos" == "$n_photos" && "$got_items" == "$n_items" && "$got_classes" == "$n_classes" ]] \
        || fail "job copied ${got_photos} photos, ${got_items} items, ${got_classes} classes; the dry run said ${n_photos}, ${n_items}, ${n_classes}"
    _training_has_photos() {
        api GET "${PROJECT_API}/ingest/status"
        [[ "$HTTP_CODE" == 200 ]] && (( $(jqb '.total // 0') - base_total == n_photos ))
    }
    poll "$PHASE_TIMEOUT" _training_has_photos \
        || fail "training project ${SLUG} holds $(jqb '.total // 0') photos (before the send ${base_total}); the send copied ${n_photos}"
    st_set ingested "$n_photos"
    ev "training project ${SLUG} holds ${n_photos} sent photos; counts match the dry run (${n_photos} photos, ${n_items} items, ${n_classes} classes)"
}
