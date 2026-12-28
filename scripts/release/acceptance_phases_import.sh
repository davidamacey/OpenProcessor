#!/bin/bash
# =============================================================================
# acceptance_phases_import.sh - the dataset_import and combine acceptance phases
# =============================================================================
# Sourced by acceptance_run.sh after acceptance_phases.sh (it uses registry_state from there). Both
# phases write class ids by name through the class registry, which the registry document made a
# concurrent-write surface; nothing else scripted covers them. Counts come from the project stats
# route (GET /curation/projects/{project}/stats), so the phases need only the API.
# shellcheck disable=SC2154

# project_count SLUG KEY: a count from the stats route, e.g. project_count my-proj items
project_count() {
    api GET "${API_PREFIX}/projects/$1/stats"
    expect 200
    jqb ".counts.$2"
}

# Throwaway projects (the import target, the combine target) are removed with the run's project.
track_extra_project() {
    st_add extra_projects "$1"
}

# create_extra_project SLUG: a throwaway project, recorded for cleanup before it exists.
create_extra_project() {
    track_extra_project "$1"
    need_absent project "$1" "${API_PREFIX}/projects/$1"
    create_project_and_wait "$1"
}

# preview_import PROJECT SOURCE_JSON: preview the import accepting the name-based suggestions; a class the preview
# only suggests to create (never auto-accepted) is chosen as create, the way a person confirms it. Leaves the request
# that starts exactly the previewed import in IMPORT_REQ and the number of photos it names in IMPORT_IMAGES.
preview_import() {
    local project="$1" source="$2" req creates
    local base="${API_PREFIX}/projects/${project}"
    req="$(jq -nc --argjson s "$source" '{source:$s, accept_suggestions:true}')"
    api_json POST "${base}/datasets/preview" "$req"
    expect 200
    creates="$(jqb '[.classes[] | select(.suggestion.action == "create" and (.boxes // 0) > 0)
        | {dataset_class, action:"create", new_class_name:.suggestion.class_name}]')"
    if [[ "$(jq 'length' <<< "$creates")" != 0 ]]; then
        req="$(jq -c --argjson m "$creates" '. + {mapping:$m}' <<< "$req")"
        api_json POST "${base}/datasets/preview" "$req"
        expect 200
        ev "preview -> ${project}: $(jq 'length' <<< "$creates") classes chosen as create"
    fi
    [[ "$(jqb '.blocking')" == false ]] || fail "preview is blocked: $(snippet)"
    ev "preview -> ${project}: $(jqb '[.classes[] | .dataset_class] | join(",")')"
    IMPORT_REQ="$(jq -nc --argjson r "$req" --arg k "$(jqb '.import_key')" '$r + {expected_import_key:$k}')"
    # shellcheck disable=SC2034  # read by acceptance_phases_reload.sh
    IMPORT_IMAGES="$(jqb '.totals.images // 0')"
}

# wait_import PROJECT IMPORT_ID: wait until the import is completed; any other end fails the phase.
wait_import() {
    local base="${API_PREFIX}/projects/$1" id="$2" status=""
    _import_done() {
        api GET "${base}/datasets/imports/${id}"
        expect 200
        status="$(jqb '.status')"
        case "$status" in failed | cancelled | completed_with_errors) fail "import ${id} ${status}: $(snippet)" ;; esac
        [[ "$status" == completed ]]
    }
    poll "$PHASE_TIMEOUT" _import_done || fail "import ${id} did not complete in ${PHASE_TIMEOUT}s (status ${status})"
}

# import_dataset PROJECT SOURCE_JSON: preview, import, wait; leaves the import's id in IMPORT_ID.
import_dataset() {
    preview_import "$1" "$2"
    api_json POST "${API_PREFIX}/projects/$1/datasets/imports" "$IMPORT_REQ"
    expect 200 202
    IMPORT_ID="$(jqb '.import_id')"
    wait_import "$1" "$IMPORT_ID"
}

# The request source naming an export of this run's project (the server resolves its folder).
export_source() {
    jq -nc --arg p "$SLUG" --arg n "$1" '{export:{project:$p, profile_name:null, export_name:$n}, format:"auto"}'
}

ph_dataset_import() {
    local export_name before after fresh want got first_import
    api GET "${PROJECT_API}/export/datasets"
    expect 200
    export_name="$(jqb '(.datasets // []) | map(select(.kind == "yolo")) | .[0].export_name // empty')"
    [[ -n "$export_name" ]] || skip "no multi-class export to import (the export phase did not run)"
    before="$(registry_state)"

    # 1. the run's own export imported back into the run's project: classes map by NAME, so the
    #    registry (ids and names) is exactly what it was
    import_dataset "$SLUG" "$(export_source "$export_name")"
    first_import="$IMPORT_ID"
    after="$(registry_state)"
    [[ "$before" == "$after" ]] || fail "importing the project's own export changed its classes (before: ${before} after: ${after})"
    ev "own-export import ${first_import}: class ids and names unchanged"

    # 2. the same files again are the same job
    import_dataset "$SLUG" "$(export_source "$export_name")"
    [[ "$IMPORT_ID" == "$first_import" ]] || fail "a repeat import made a new job (${first_import} then ${IMPORT_ID})"
    ev "repeat import reused ${first_import}"

    # 3. into an empty project every class is created, by name, once; undo gives them up again
    fresh="${SLUG}-imp"
    create_extra_project "$fresh"
    import_dataset "$fresh" "$(export_source "$export_name")"
    want="$(jq -c '[.[] | select(.deprecated | not) | .class_name]' <<< "$before")"
    api GET "${API_PREFIX}/projects/${fresh}/classes"
    expect 200
    [[ "$(jq -c --argjson want "$want" '
        [.classes[] | select(.deprecated | not) | .class_name] as $got
        | ($got | length) > 0 and ($got == ($got | unique)) and ($got - $want | length) == 0' "$BODY")" == true ]] \
        || fail "the fresh project's classes are not the export's, once each: $(snippet) (export: ${want})"
    ev "fresh-project import ${IMPORT_ID}: classes created by name"
    api_json POST "${API_PREFIX}/projects/${fresh}/datasets/imports/${IMPORT_ID}/undo" '{"dry_run":true}'
    expect 200
    api_json POST "${API_PREFIX}/projects/${fresh}/datasets/imports/${IMPORT_ID}/undo" \
        '{"dry_run":false,"deprecate_created_classes":true}'
    expect 200 202
    _fresh_empty() {
        api GET "${API_PREFIX}/projects/${fresh}/classes"
        expect 200
        [[ "$(jqb '[.classes[] | select(.deprecated | not)] | length')" == 0 ]]
    }
    poll "$PHASE_TIMEOUT" _fresh_empty || fail "undo left active classes the import created: $(snippet)"
    ev "undo deprecated the classes the import created"
}

ph_combine() {
    local second a b req preview sha job status want_classes
    second="${SLUG}-src2"
    api GET "${PROJECT_API}/export/datasets"
    expect 200
    local export_name
    export_name="$(jqb '(.datasets // []) | map(select(.kind == "yolo")) | .[0].export_name // empty')"
    [[ -n "$export_name" ]] || skip "no multi-class export to build a second source from"
    create_extra_project "$second"
    import_dataset "$second" "$(export_source "$export_name")"
    a="$(registry_state)"
    api GET "${API_PREFIX}/projects/${second}/classes"
    expect 200
    b="$(jq -S -c '[.classes[] | {class_id, class_name, deprecated}] | sort_by(.class_id)' "$BODY")"

    req="$(jq -nc --arg a "$SLUG" --arg b "$second" --arg t "${SLUG}-combined" '
        {target:{slug:$t, display_name:("Acceptance " + $t)},
         sources:[{project:$a, include:{label_states:"all"}}, {project:$b, include:{label_states:"all"}}]}')"
    api_json POST "${API_PREFIX}/projects/combine/preview" "$req"
    expect 200
    if [[ "$(jqb '.ok')" != true ]]; then
        # combine never auto-accepts: confirm the suggested mapping, as a person would, and preview again
        preview="$(jqb '.suggested_mapping' | jq -c .)"
        req="$(jq -c --argjson m "$preview" '. + {class_mapping:$m}' <<< "$req")"
        api_json POST "${API_PREFIX}/projects/combine/preview" "$req"
        expect 200
        [[ "$(jqb '.ok')" == true ]] || fail "combine preview refused with the suggested mapping: $(snippet)"
    fi
    sha="$(jqb '.preview_sha')"
    want_classes="$(jqb '[.target.classes[].name] | unique | join(" ")')"
    preview="$(jq -c --argjson s "$(jqb '.suggested_mapping')" '.class_mapping // $s' <<< "$req")"
    ev "combine preview ok with $(jq '[.[]] | add | length' <<< "$preview") confirmed mapping rows"
    track_extra_project "${SLUG}-combined"
    api_json POST "${API_PREFIX}/projects/combine" \
        "$(jq -nc --argjson r "$req" --argjson m "$preview" --arg s "$sha" '$r + {class_mapping:$m, expected_preview_sha:$s}')"
    expect 200 202
    job="$(jqb '.job_id')"
    _combined() {
        api GET "${API_PREFIX}/projects/combine/${job}"
        expect 200
        status="$(jqb '.status')"
        case "$status" in failed | cancelled) fail "combine ${job} ${status}: $(snippet)" ;; esac
        [[ "$status" == completed ]]
    }
    poll "$PHASE_TIMEOUT" _combined || fail "combine ${job} did not complete in ${PHASE_TIMEOUT}s (status ${status})"

    # the target owns its ids: every source class arrives by NAME, once
    api GET "${API_PREFIX}/projects/${SLUG}-combined/classes"
    expect 200
    [[ "$(jqb '[.classes[] | select(.deprecated | not) | .class_name] | (length == (unique | length))')" == true ]] \
        || fail "the combined project has two active classes with one name: $(snippet)"
    local got
    got="$(jqb '[.classes[] | select(.deprecated | not) | .class_name] | sort | join(" ")')"
    [[ "$got" == "$want_classes" ]] || fail "combined classes (${got}) are not the preview's target classes (${want_classes})"
    ev "combined ${job}: $(project_count "${SLUG}-combined" items) items; classes (${got}) equal the preview target classes; one class per name"

    # both sources are exactly as they were
    [[ "$(registry_state)" == "$a" ]] || fail "combine changed the source project ${SLUG}'s classes"
    api GET "${API_PREFIX}/projects/${second}/classes"
    expect 200
    [[ "$(jq -S -c '[.classes[] | {class_id, class_name, deprecated}] | sort_by(.class_id)' "$BODY")" == "$b" ]] \
        || fail "combine changed the source project ${second}'s classes"
    ev "both sources' registries are unchanged"
}
