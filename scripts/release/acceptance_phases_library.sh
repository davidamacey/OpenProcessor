#!/bin/bash
# =============================================================================
# acceptance_phases_library.sh - the library_ingest, exclusion_rule and send_to_project phases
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
    api GET "${lib_api}/ingest/status"
    expect 200
    stored="$(jqb '.total // 0')"
    [[ "$stored" =~ ^[0-9]+$ && "$stored" -gt 0 ]] || fail "library ${lib} stores ${stored} photos after the upload"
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

ph_exclusion_rule() {
    ((WITH_LIBRARY)) || skip "needs --with-library"
    [[ -n "$EXCLUDE_CLASS" ]] || skip "needs --exclude-class"
    [[ -n "$(st_get library_slug)" ]] || fail "library_ingest did not create the library"
    local lib_api rule_id photos n_excluded
    lib_api="$(library_api)"
    photos="$(st_get library_photos)"
    api_json POST "${lib_api}/library/exclusions" \
        "$(jq -nc --arg c "$EXCLUDE_CLASS" '{subject_kind:"class", subject:{class_name:$c}, level:"block"}')"
    expect 200
    rule_id="$(jqb '.rule.rule_id')"
    [[ -n "$rule_id" && "$rule_id" != null ]] || fail "the rule answered no rule_id: $(snippet)"
    ev "block rule ${rule_id} on class '${EXCLUDE_CLASS}' created"
    # n_excluded is null while the count is unknown; the rule is read back until it is a number
    _rule_counted() {
        api GET "${lib_api}/library/exclusions"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        n_excluded="$(jq -r --arg r "$rule_id" '.rules[] | select(.rule_id == $r) | .n_excluded // empty' "$BODY" 2> /dev/null)"
        [[ "$n_excluded" =~ ^[0-9]+$ ]]
    }
    poll "$PHASE_TIMEOUT" _rule_counted \
        || fail "rule ${rule_id} has no excluded count within ${PHASE_TIMEOUT}s"
    ((n_excluded > 0 && n_excluded < photos)) \
        || fail "rule on '${EXCLUDE_CLASS}' covers ${n_excluded} of ${photos} photos; it must cover some and not all"
    st_set exclusion_n "$n_excluded"
    ev "rule covers ${n_excluded} of ${photos} photos"
}

# send_body DRY_RUN: the whole library to the training project (it exists and is empty: `existing` target).
send_body() {
    jq -nc --arg s "$SLUG" --argjson dry "$1" \
        '{selection:{filter:{}}, target:{slug:$s}, include_items:true, dry_run:$dry}'
}

ph_send_to_project() {
    ((WITH_LIBRARY)) || skip "needs --with-library"
    [[ -n "$(st_get library_slug)" ]] || fail "library_ingest did not create the library"
    local lib_api n_photos n_items n_classes job_id status result base_total left_out excluded
    lib_api="$(library_api)"
    api_json POST "${lib_api}/library/send_to_project" "$(send_body true)"
    expect 200
    n_photos="$(jqb '.n_photos')"
    n_items="$(jqb '.n_items')"
    n_classes="$(jqb '.classes | length')"
    [[ "$(jqb '.job_id')" == null ]] || fail "the dry run started a job: $(snippet)"
    [[ "$n_photos" =~ ^[0-9]+$ && "$n_photos" -gt 0 ]] || fail "the dry run would send no photos: $(snippet)"
    left_out="$(jqb '.n_left_out_by_rules')"
    ev "dry run: ${n_photos} photos, ${n_items} items, ${n_classes} classes, left out by rules ${left_out}"
    excluded="$(st_get exclusion_n)"
    excluded="${excluded:-0}"
    [[ "$left_out" == "$excluded" ]] \
        || fail "the dry run left out by rules ${left_out} photos; the rule covers ${excluded}"
    api GET "${PROJECT_API}/ingest/status"
    expect 200
    base_total="$(jqb '.total // 0')"

    api_json POST "${lib_api}/library/send_to_project" "$(send_body false)"
    expect 200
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
        [[ "$HTTP_CODE" == 200 ]] && (($(jqb '.total // 0') - base_total == n_photos))
    }
    poll "$PHASE_TIMEOUT" _training_has_photos \
        || fail "training project ${SLUG} holds $(jqb '.total // 0') photos (before the send ${base_total}); the send copied ${n_photos}"
    ((n_photos == $(st_get library_photos) - excluded)) \
        || fail "the send holds ${n_photos} photos; the library has $(st_get library_photos) and the rule leaves out ${excluded}"
    st_set ingested "$n_photos"
    ev "training project ${SLUG} holds ${n_photos} sent photos; counts match the dry run (${n_photos} photos, ${n_items} items, ${n_classes} classes, ${excluded} left out by the rule)"
    send_in_parts "$lib_api" "$(st_get library_photos)"
}

# library_image_ids LIB_API: every photo id of the library, one per line (each month bucket of the
# timeline, paged by cursor).
library_image_ids() {
    local lib_api="$1" key cursor
    api GET "${lib_api}/library/timeline/buckets"
    expect 200
    local -a keys
    mapfile -t keys < <(jqb '.buckets[].key')
    for key in "${keys[@]}"; do
        cursor=""
        while true; do
            api GET "${lib_api}/library/timeline/photos?bucket=${key}&limit=500${cursor:+&cursor=${cursor}}"
            expect 200
            jqb '.photos[].image_id'
            cursor="$(jqb '.next_cursor // empty')"
            [[ -n "$cursor" ]] || break
        done
    done
}

# send_part_body PART_FILE TARGET_JSON: a real send of the photo ids listed in PART_FILE.
send_part_body() {
    jq -nc --slurpfile ids <(jq -R . "$1") --argjson t "$2" \
        '{selection:{image_ids:$ids}, target:$t, include_items:true, dry_run:false}'
}

# send_in_parts LIB_API STORED: the frontend's send flow. The library goes in two parts posted back to
# back to a NEW project: part 1 names it (the server claims it `building` and its job builds it), part 2
# is accepted against the building project and waits for it. Both jobs must complete, the project must
# end active with every photo once and its classes merged by name.
send_in_parts() {
    local lib_api="$1" stored="$2" slug="${SLUG}-sent" half n
    local -a ids=()
    mapfile -t ids < <(library_image_ids "$lib_api")
    n=${#ids[@]}
    ((n >= 2)) || fail "the library lists ${n} photos; a send in two parts needs at least 2"
    ((n == stored)) || fail "the library lists ${n} photo ids but stored ${stored}"
    half=$((n / 2))
    printf '%s\n' "${ids[@]:0:half}" > "$WORKDIR/part1.ids"
    printf '%s\n' "${ids[@]:half}" > "$WORKDIR/part2.ids"
    api GET "${API_PREFIX}/projects/${slug}"
    [[ "$HTTP_CODE" == 404 ]] || fail "project '${slug}' already exists (HTTP ${HTTP_CODE}); refusing to reuse and later delete it"
    track_extra_project "$slug"
    local new_target existing_target dry_sum=0 part names=""
    new_target="$(jq -nc --arg s "$slug" '{new:{slug:$s, display_name:("Acceptance " + $s)}}')"
    existing_target="$(jq -nc --arg s "$slug" '{slug:$s}')"
    for part in 1 2; do
        api_json POST "${lib_api}/library/send_to_project" \
            "$(send_part_body "$WORKDIR/part${part}.ids" "$new_target" | jq -c '.dry_run = true')"
        expect 200
        dry_sum=$((dry_sum + $(jqb '.n_photos')))
        names+="$(jqb '.classes[].class_name') "
        ev "part ${part} dry run: $(jqb '.n_photos') photos, $(jqb '.n_items') items"
    done
    local job1 job2
    api_json POST "${lib_api}/library/send_to_project" "$(send_part_body "$WORKDIR/part1.ids" "$new_target")"
    expect 200
    job1="$(jqb '.job_id')"
    api_json POST "${lib_api}/library/send_to_project" "$(send_part_body "$WORKDIR/part2.ids" "$existing_target")"
    expect 200
    job2="$(jqb '.job_id')"
    [[ -n "$job1" && "$job1" != null && -n "$job2" && "$job2" != null ]] || fail "a part answered no job_id (${job1:-}, ${job2:-})"
    ev "parts queued back to back: jobs ${job1} and ${job2} into the new project ${slug}"
    local job copied=0 status
    for job in "$job1" "$job2"; do
        _part_finished() {
            api GET "${lib_api}/jobs/${job}"
            [[ "$HTTP_CODE" == 200 ]] || return 1
            status="$(jqb '.status')"
            [[ "$status" =~ ^(${LIBRARY_JOB_FINAL})$ ]]
        }
        poll "$PHASE_TIMEOUT" _part_finished || fail "part job ${job} not finished within ${PHASE_TIMEOUT}s (status ${status:-unknown})"
        [[ "$status" == completed ]] || fail "part job ${job} ended ${status}: $(jqb '.error_code // ""') $(jqb '.error_message // ""')"
        copied=$((copied + $(jqb '.result.n_photos_copied')))
    done
    api GET "${API_PREFIX}/projects/${slug}"
    expect 200
    [[ "$(jqb '.status')" == active ]] || fail "new project ${slug} is $(jqb '.status'), not active, after both parts completed"
    api GET "${API_PREFIX}/projects/${slug}/ingest/status"
    expect 200
    local total
    total="$(jqb '.total // 0')"
    local excluded want
    excluded="$(st_get exclusion_n)"
    want=$((stored - ${excluded:-0}))
    [[ "$total" == "$copied" && "$total" == "$want" ]] \
        || fail "new project ${slug} holds ${total} photos; the jobs copied ${copied}, the library has ${stored} and ${want} to send (each photo once)"
    api GET "${API_PREFIX}/projects/${slug}/classes"
    expect 200
    local dup name
    dup="$(jqb '[.classes[].class_name] | group_by(.) | map(select(length > 1) | .[0]) | join(",")')"
    [[ -z "$dup" ]] || fail "classes of ${slug} repeat by name: ${dup}"
    for name in $names; do
        jq -e --arg n "$name" '[.classes[].class_name] | index($n) != null' "$BODY" > /dev/null \
            || fail "class '${name}' of the parts is missing in ${slug}"
    done
    ev "new project ${slug} active with ${total} photos (dry runs said ${dry_sum}; each photo once); classes merged by name: $(jqb '[.classes[].class_name] | join(",")')"
}

# video_tier_installed: this project runs a video engine container (the `video` tier). Read from the
# project's own containers, the way evaluator_ids is.
video_tier_installed() {
    [[ -n "$PROJECT_NAME" ]] || return 1
    command -v docker > /dev/null || return 1
    [[ -n "$(docker ps -q --filter "label=com.docker.compose.project=${PROJECT_NAME}" \
        --filter "label=com.docker.compose.service=video-engine-0" 2> /dev/null)" ]]
}
# video_required: the phase gates the run when a clip is given or the video tier is installed.
video_required() { [[ -n "$VIDEO_DIR" ]] || video_tier_installed; }

# video: one public clip (--video-dir, a folder of the stack's source root) enters a throwaway library
# by a bulk run, is analysed, and its poster, objects and face tracks are read back (plan 07 section 7,
# "Video"). Public data only: pass a clip of the public set V.
ph_video() {
    if [[ -z "$VIDEO_DIR" ]]; then
        video_tier_installed && fail "the video tier is installed: pass --video-dir with one public clip"
        skip "needs --video-dir (a folder of the stack's source root holding one public clip)"
    fi
    local lib="${SLUG}-vid" lib_api run_id id state objects poster
    lib_api="${API_PREFIX}/projects/${lib}"
    api GET "$lib_api"
    [[ "$HTTP_CODE" == 404 ]] || fail "library '${lib}' already exists (HTTP ${HTTP_CODE}); refusing to reuse and later delete it"
    track_extra_project "$lib"
    create_project_and_wait "$lib" "" library
    api_json POST "${lib_api}/ingest/bulk" "$(jq -nc --arg f "$VIDEO_DIR" '{folder:$f, source:"acceptance_video"}')"
    expect 202
    run_id="$(jqb '.run_id')"
    [[ -n "$run_id" && "$run_id" != null ]] || fail "bulk run answered no run_id: $(snippet)"
    _video_run_done() {
        api GET "${lib_api}/ingest/bulk/${run_id}"
        [[ "$HTTP_CODE" == 200 ]] && [[ "$(jqb '.status')" =~ ^(${LIBRARY_JOB_FINAL})$ ]]
    }
    poll "$PHASE_TIMEOUT" _video_run_done || fail "bulk run ${run_id} not finished within ${PHASE_TIMEOUT}s"
    [[ "$(jqb '.status')" == completed ]] || fail "bulk run ${run_id} ended $(jqb '.status')"
    api GET "${lib_api}/library/videos"
    expect 200
    [[ "$(jqb '.total')" == 1 ]] || fail "the library lists $(jqb '.total') videos after one clip"
    id="$(jqb '.videos[0].image_id')"
    ev "clip registered as video ${id}"
    api_json POST "${lib_api}/library/videos/analyse" "$(jq -nc --arg i "$id" '{selection:{image_ids:[$i]}}')"
    expect 202
    _video_analysed() {
        api GET "${lib_api}/library/videos/${id}"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        state="$(jqb '.analysis.state')"
        [[ "$state" != refused ]] || fail "the video analysis was refused: $(jqb '.analysis.refusal')"
        [[ "$state" == "done" ]]
    }
    poll "$PHASE_TIMEOUT" _video_analysed || fail "video ${id} analysis state is '${state:-?}' after ${PHASE_TIMEOUT}s"
    objects="$(jqb '.objects | length')"
    [[ "$objects" =~ ^[0-9]+$ && "$objects" -gt 0 ]] || fail "the analysed video has no object track"
    poster="$(jqb '.poster_url')"
    [[ -n "$poster" && "$poster" != null ]] || fail "the analysed video has no poster"
    ev "analysis done: ${objects} object classes with spans, poster ${poster}"
    api GET "$poster"
    expect 200
    api GET "${lib_api}/library/videos/${id}/face_tracks"
    expect 200
    ev "poster still served; face tracks read back: $(jqb '.tracks | length')"
}
