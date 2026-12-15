#!/bin/bash
# =============================================================================
# acceptance_phases_vlm.sh - the vlm_live phase (issue #498), sourced by acceptance_run.sh
# =============================================================================
# A real catalog VLM in the run: `openprocessor vlm use <id>` (scripts/lib/vlm_switch.sh) serves the model of a
# row of examples/vlm/catalog.tsv, the project activates the endpoint of the in-compose service, a few crops are
# labelled on it and a real assist loop (a small budget, a short proof) is followed to its end. The phase checks
# the budget was kept, records the loop's states, and that what a person labelled first is unchanged (the lock
# rule: a machine write never overwrites a human or validated label).
# Uses the helpers of acceptance_lib.sh, acceptance_phases.sh (vlm_endpoint_pick, vlm_activate, vlm_label_ids,
# job_done, op_cli) and acceptance_phases_review.sh (chosen_state, guard_snapshot).
# shellcheck shell=bash

# vlm_catalog_repo ID: the hf_repo of the catalog row ID (empty when the catalog has no such row).
vlm_catalog_repo() {
    local catalog="${_ACC_DIR}/../../examples/vlm/catalog.tsv"
    awk -F'\t' -v id="$1" '/^#/ || $1 == "id" {next} $1 == id {print $2; exit}' "$catalog"
}

# vlm_live_human_crop: the id of a crop a person labelled (one is made when the project has none: the
# first unvalidated crop, labelled into the first class as `human`, as confirm_labels does).
vlm_live_human_crop() {
    local cid class_id
    api GET "${PROJECT_API}/crops?label_source=human&label_validated=true&limit=1"
    expect 200
    cid="$(jqb '.crops[0] | (.crop_id // .id) // empty')"
    if [[ -z "$cid" ]]; then
        api GET "${PROJECT_API}/classes"
        expect 200
        class_id="$(jqb '[.classes[]? | (.class_id // .id)] | .[0] // empty')"
        [[ -n "$class_id" ]] || fail "project has no classes to label a crop into"
        api GET "${PROJECT_API}/crops?label_validated=false&limit=1"
        expect 200
        cid="$(jqb '.crops[0] | (.crop_id // .id) // empty')"
        [[ -n "$cid" ]] || fail "project has no crop a person can label first"
        api_json PUT "${PROJECT_API}/crops/${cid}/label" "$(jq -nc --argjson c "$class_id" '{class_id:$c, label_source:"human"}')"
        expect 200
    fi
    printf '%s' "$cid"
}

# vlm_live_loop_end LOOP_ID: 0 once the loop reached a state it does not leave; every state seen is kept in
# LOOP_STATES. A pause is a failure here: the budget is set to complete the run, never to wait for a person.
vlm_live_loop_end() {
    local state
    api GET "${PROJECT_API}/assist/loops/$1"
    [[ "$HTTP_CODE" == 200 ]] || return 1
    state="$(jqb '.status')"
    [[ " ${LOOP_STATES} " == *" ${state} "* ]] || LOOP_STATES="${LOOP_STATES} ${state}"
    case "$state" in
        completed) return 0 ;;
        paused | completed_with_errors | failed | cancelled | interrupted)
            fail "loop $1 ended ${state} (pause_reason $(jqb '.pause_reason'), error $(jqb '.error')): $(snippet)"
            ;;
    esac
    return 1
}

ph_vlm_live() {
    [[ -n "$VLM_LIVE_ID" ]] || skip "pass --vlm-live <catalog id> to enable"
    [[ -n "$INSTALL_DIR" ]] || skip "needs --install-dir"
    local repo endpoint human ids loop_id spent guard0 human0 n_vlm
    repo="$(vlm_catalog_repo "$VLM_LIVE_ID")"
    [[ -n "$repo" ]] || fail "'${VLM_LIVE_ID}' is not a row of examples/vlm/catalog.tsv"
    local -a flags=(--yes)
    ((VLM_SWITCH_FORCE)) && flags+=(--force)
    op_cli vlm use "$VLM_LIVE_ID" "${flags[@]}" >> "$WORKDIR/vlm_live_use.log" 2>&1 \
        || fail "vlm use ${VLM_LIVE_ID} failed: $(tail -c 300 "$WORKDIR/vlm_live_use.log")"
    ev "vlm use ${VLM_LIVE_ID} (${repo}) ok"

    # the switch changes what the endpoint serves: probe it again so the registry names the new model
    vlm_endpoint_pick
    endpoint="$VLM_PICKED"
    api POST "${API_PREFIX}/vlm/endpoints/${endpoint}/probe"
    expect 200
    vlm_activate "$endpoint"

    human="$(vlm_live_human_crop)"
    human0="$(chosen_state "$(jq -nc --arg h "$human" '[$h]')")"
    guard0="$(guard_snapshot '[]')"
    ev "lock rule: crop ${human} labelled by a person first (state ${human0}); $(jq 'length' <<< "$guard0") validated or holdout items recorded"

    api GET "${PROJECT_API}/crops?label_validated=false&limit=${VLM_CROPS}"
    expect 200
    ids="$(jqb '[.crops[]? | (.crop_id // .id)]')"
    [[ "$(jq 'length' <<< "$ids")" -gt 0 ]] || fail "no unlabelled crops to label"
    # the person's crop goes into the batch on purpose: the VLM is offered it and must not change it
    vlm_label_ids "$(jq -c --arg h "$human" '. + [$h] | unique' <<< "$ids")"
    n_vlm="$(chosen_state "$ids" | jq '[.[] | select(.[2] | tostring | startswith("vlm"))] | length')"
    ((n_vlm >= 1)) || fail "the VLM answered none of $(jq 'length' <<< "$ids") crops (class sources: $(chosen_state "$ids"))"
    ev "the VLM labelled ${n_vlm} of $(jq 'length' <<< "$ids") crops"
    [[ "$(chosen_state "$(jq -nc --arg h "$human" '[$h]')")" == "$human0" ]] \
        || fail "lock rule broken: the VLM changed crop ${human}, which a person labelled first"

    api_json POST "${PROJECT_API}/assist/loops" "$(jq -nc --argjson n "$VLM_LIVE_BUDGET" --argjson m "$LOOP_MIN_ROOT_SIZE" \
        '{dry_run:false, on_budget:"complete", budget:{max_vlm_crops:$n}, scope:{min_root_size:$m}}')"
    case "$HTTP_CODE" in
        200) ;;
        409 | 422) fail "the loop was refused (HTTP ${HTTP_CODE}): $(snippet)" ;;
        *) expect 200 ;;
    esac
    loop_id="$(jqb '.loop_id // empty')"
    [[ -n "$loop_id" ]] || fail "a real loop start returned no loop_id: $(snippet)"
    LOOP_STATES="$(jqb '.status')"
    ev "loop ${loop_id} started on '${endpoint}' with max_vlm_crops=${VLM_LIVE_BUDGET}"
    if ! poll "$PHASE_TIMEOUT" vlm_live_loop_end "$loop_id"; then
        api POST "${PROJECT_API}/assist/loops/${loop_id}/cancel"
        fail "loop ${loop_id} not finished in ${PHASE_TIMEOUT}s (cancelled it; states:${LOOP_STATES:+ ${LOOP_STATES}})"
    fi
    spent="$(jqb '.budget.vlm.crops_spent // empty')"
    [[ "$spent" =~ ^[0-9]+$ ]] || fail "the finished loop reports no crops_spent: $(snippet)"
    ((spent <= VLM_LIVE_BUDGET)) || fail "the loop spent ${spent} VLM crops, past its budget of ${VLM_LIVE_BUDGET}"
    case "$(jqb '.stop_reason // empty')" in
        done | budget_crops | budget_requests | budget_time) ;;
        *) fail "the loop has no recorded stop reason: $(snippet)" ;;
    esac
    ev "loop ${loop_id} states:${LOOP_STATES}; stop_reason $(jqb '.stop_reason'); crops_spent ${spent} of ${VLM_LIVE_BUDGET}; propagated $(jqb '.totals.items_propagated // 0') items"

    [[ "$(chosen_state "$(jq -nc --arg h "$human" '[$h]')")" == "$human0" ]] \
        || fail "lock rule broken: the loop changed crop ${human}, which a person labelled first"
    [[ "$(guard_snapshot '[]')" == "$guard0" ]] \
        || fail "lock rule broken: a validated or holdout item changed during the VLM label batch or the loop"
    ev "lock rule kept: crop ${human} and every validated or holdout item are unchanged"
}
