#!/bin/bash
# =============================================================================
# acceptance_phases.sh - the scripted acceptance phases (ph_<name>)
# =============================================================================
# Sourced by acceptance_run.sh, which owns the options, WORKDIR and the
# phase runner. Not runnable on its own.

# Variables are assigned by acceptance_run.sh before this file is sourced.
# shellcheck disable=SC2154

# ===========================================================================
# phases. Each returns 0 pass, 1 fail (via fail), 77 skip (via skip).
# ===========================================================================
ph_health() {
    api GET /ready
    expect 200
    ev "GET /ready -> 200 version=$(jqb '.version // "?"')"
    local models_ok frame_engine_ok
    models_ok="$(jqb 'if .services.models == null then "absent" else (.services.models.ok | tostring) end')"
    frame_engine_ok="$(jqb 'if .services.frame_engine == null then "absent" else (.services.frame_engine.ok | tostring) end')"
    if [[ "$models_ok" == absent ]]; then
        # no models entry means the frame engine was unreachable, which no accepted run tolerates
        fail "/ready served no services.models (frame engine ok=${frame_engine_ok})"
    else
        [[ "$models_ok" == true ]] || fail "services.models.ok=${models_ok}: $(jqb '.services.models.detail // ""')"
        ev "services.models.ok == true: $(jqb '.services.models.detail // ""')"
    fi
    api GET "${API_PREFIX}/health"
    expect 200
    ev "GET ${API_PREFIX}/health -> 200"
    api GET /live
    expect 200
    ev "GET /live -> 200"
    api GET /
    expect 200
    ev "GET / -> 200"
}

ph_resource_links() {
    api GET "${API_PREFIX}/projects/default/settings"
    expect 200
    local n bad
    n="$(jqb '(.resource_links // []) | length')"
    [[ "$n" =~ ^[0-9]+$ && "$n" -gt 0 ]] || fail "settings served no resource_links"
    ev "resource_links: ${n} entries"
    bad="$(jqb '[.resource_links[] | select(.kind == "docs") | select((.url // "") | startswith("/") | not) | .url] | join(",")')"
    [[ -z "$bad" ]] || fail "docs links must be path-relative, got: ${bad}"
    ev "docs links are path-relative"
}

ph_docs_selfhosted() {
    local p assets ext host
    for p in /docs /redoc; do
        api GET "$p"
        expect 200
        # any absolute http(s) URL in src/href that is not this origin is external
        host="${BASE_URL#*://}"
        ext="$(grep -Eo '(src|href)="https?://[^"]+"' "$BODY" | grep -Fv "$host" | head -3 | tr '\n' ' ')"
        [[ -z "$ext" ]] || fail "$p references external assets: ${ext}"
        ev "$p -> 200, no external URLs"
        assets="$(grep -Eo '(src|href)="/docs-assets/[^"]+"' "$BODY" | sed -E 's/^[a-z]+="//;s/"$//' | sort -u)"
        local a
        for a in $assets; do
            case "$a" in *.js | *.css)
                api GET "$a"
                expect 200
                ev "$a -> 200"
                ;;
            esac
        done
    done
    api GET /openapi.json
    expect 200
    [[ "$(jqb '(.paths // {}) | length')" -gt 0 ]] || fail "openapi.json has no paths"
    ev "/openapi.json -> 200 with paths"
    ext="$(grep -Eo 'https?://[^"]+' "$BODY" | grep -Ev "$(printf '%s' "${BASE_URL#*://}" | sed 's/[.[\*^$]/\\&/g')|example\.|localhost|127\.0\.0\.1" | grep -E '\.(js|css)$' | head -3 | tr '\n' ' ')"
    [[ -z "$ext" ]] || fail "openapi.json references external scripts: ${ext}"
}

# create_project_and_wait SLUG [STATE_KEY] [KIND]: POST /projects answers 202 `building` and finishes the
# create in a job; waits for `active`, stops at `failed` or the phase timeout. STATE_KEY, when
# given, is set to 1 as soon as the create is accepted (cleanup deletes what exists by then).
# KIND is `workspace` (default) or `library`.
create_project_and_wait() {
    local slug="$1" key="${2:-}" kind="${3:-workspace}"
    api_json POST "${API_PREFIX}/projects" \
        "$(jq -nc --arg s "$slug" --arg k "$kind" \
            '{slug:$s, display_name:("Acceptance " + $s), description:"throwaway acceptance run", kind:$k}')"
    expect 202
    [[ -z "$key" ]] || st_set "$key" 1
    ev "create accepted (202, status $(jqb '.project.status')) for project ${slug}"
    _project_active() {
        api GET "${API_PREFIX}/projects/${slug}"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        [[ "$(jqb '.status')" != failed ]] || fail "project ${slug} build failed: $(jqb '.error // "no error served"')"
        [[ "$(jqb '.status')" == active ]]
    }
    poll "$PHASE_TIMEOUT" _project_active || fail "project ${slug} not active within ${PHASE_TIMEOUT}s: $(snippet)"
    ev "project ${slug} active"
}

ph_project_create() {
    need_absent project "${SLUG}" "${PROJECT_API}"
    create_project_and_wait "$SLUG" project_created
}

# image list: --images-dir, else the repo's public fixture
collect_images() {
    local dir="$IMAGES_DIR" f
    local -a all=()
    if [[ -z "$dir" ]]; then
        dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/tests/fixtures"
        ev "no --images-dir: using repo fixtures in ${dir} (fetch COCO: python3 scripts/datasets/fetch_coco_subset.py --out data/samples/coco_va)"
    fi
    [[ -d "$dir" ]] || fail "images dir not found: ${dir}"
    while IFS= read -r f; do all+=("$f"); done < <(
        find -L "$dir" -maxdepth 2 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | sort | head -n "$IMAGE_COUNT"
    )
    ((${#all[@]})) || fail "no images in ${dir}"
    printf '%s\n' "${all[@]}"
}

# first image path; reads all of collect_images so it never dies of SIGPIPE
first_image() { collect_images | sed -n 1p; }

# ingest_images_into PROJECT_API [async]: upload the walk's images (10 per request) and wait until the
# project's ingest status shows them all (async: return after the upload); sets the `ingested` state to
# the number sent.
ingest_images_into() {
    local api_base="$1" mode="${2:-}"
    local -a imgs=() args=()
    local f sent=0 base_total listing
    # not `< <(collect_images)`: its `fail` would end only the process substitution
    listing="$(collect_images)" || exit 1
    mapfile -t imgs <<< "$listing"
    api GET "${api_base}/ingest/status"
    expect 200
    base_total="$(jqb '.total // 0')"
    local i=0 n=${#imgs[@]}
    while ((i < n)); do
        args=()
        local -a chunk=("${imgs[@]:i:10}")
        for f in "${chunk[@]}"; do args+=(-F "images=@${f}"); done
        api POST "${api_base}/ingest/upload" -F source=acceptance "${args[@]}"
        expect 200
        sent=$((sent + ${#chunk[@]}))
        i=$((i + 10))
    done
    st_set ingested "$sent"
    ev "uploaded ${sent} images to ${api_base}"
    [[ "$mode" == async ]] && return 0
    _ingest_drained() {
        api GET "${api_base}/ingest/status"
        [[ "$HTTP_CODE" == 200 ]] && (($(jqb '.total // 0') - base_total >= sent))
    }
    poll "$PHASE_TIMEOUT" _ingest_drained || fail "ingest status of ${api_base} never reached ${sent} new images"
    ev "ingest status total reached +${sent}"
}

ph_ingest() {
    ((WITH_LIBRARY)) && skip "photos entered through the library"
    ingest_images_into "$PROJECT_API"
}

# ingest_folder: one bulk run over --source-dir, checked against the ingest status total.
ph_ingest_folder() {
    [[ -n "$SOURCE_DIR" ]] || skip "no --source-dir (a folder inside the stack's source root)"
    local base_total run_id status failed ingested dups
    api GET "${PROJECT_API}/ingest/status"
    expect 200
    base_total="$(jqb '.total // 0')"
    api_json POST "${PROJECT_API}/ingest/bulk" \
        "$(jq -nc --arg f "$SOURCE_DIR" '{folder:$f, source:"acceptance_folder"}')"
    expect 202
    run_id="$(jqb '.run_id')"
    [[ -n "$run_id" && "$run_id" != null ]] || fail "bulk run answered no run_id: $(snippet)"
    ev "started bulk run ${run_id} on ${SOURCE_DIR}"
    _run_finished() {
        api GET "${PROJECT_API}/ingest/bulk/${run_id}"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        case "$(jqb '.status')" in
            completed | completed_with_errors | failed | cancelled | interrupted) return 0 ;;
        esac
        return 1
    }
    poll "$PHASE_TIMEOUT" _run_finished || fail "bulk run ${run_id} not finished within ${PHASE_TIMEOUT}s"
    status="$(jqb '.status')"
    failed="$(jqb '.progress.failed // 0')"
    ingested="$(jqb '.progress.ingested // 0')"
    dups="$(jqb '.progress.duplicates // 0')"
    st_set folder_ingested "$ingested"
    st_set folder_duplicates "$dups"
    st_set folder_failed "$failed"
    ev "bulk run ${run_id}: status=${status} ingested=${ingested} duplicates=${dups} failed=${failed}"
    [[ "$failed" == 0 ]] || fail "bulk run ${run_id} reports ${failed} failed photos"
    [[ "$status" == completed ]] || fail "bulk run ${run_id} ended ${status}"
    _folder_drained() {
        api GET "${PROJECT_API}/ingest/status"
        [[ "$HTTP_CODE" == 200 ]] && (($(jqb '.total // 0') - base_total >= ingested))
    }
    poll "$PHASE_TIMEOUT" _folder_drained || fail "ingest status never grew by ${ingested} after the folder run"
    ev "ingest status total reached +${ingested}"
}

# catalog_native_dim SPACE: the vector width of an embedding space (<model_key>_v<version>) from the
# embedding catalogue, the one place that names it; empty when the catalogue has no such row.
catalog_native_dim() {
    local space="$1" catalog="${_ACC_DIR}/../../examples/embedding/catalog.tsv"
    awk -F'\t' -v key="${space%_v*}" -v ver="${space##*_v}" \
        '/^#/ || $1 == "model_key" {next} $1 == key && $2 == ver {print $4; exit}' "$catalog"
}

ph_detect_embed() {
    local img
    img="$(first_image)" || fail "no image"
    api POST /detect -F "image=@${img}"
    expect 200
    ev "POST /detect -> 200, detections=$(jqb '(.detections // []) | length')"
    api POST /embed/image -F "image=@${img}"
    expect 200
    local dims space want
    dims="$(jqb '(.embedding // []) | length')"
    space="$(jqb '.encoder // empty')"
    [[ -n "$space" ]] || fail "/embed/image names no encoder: $(snippet)"
    want="$(catalog_native_dim "$space")"
    [[ -n "$want" ]] || fail "encoder ${space} is not a row of examples/embedding/catalog.tsv"
    [[ "$dims" == "$want" ]] || fail "embedding dims ${dims}, wanted ${want} (the width of ${space})"
    ev "POST /embed/image -> ${dims}-dim (${space})"
    _embedded() {
        api GET "${PROJECT_API}/crops?limit=1"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        [[ "$(jqb '.n_unembedded // 0')" == 0 && "$(jqb '.total // 0')" -gt 0 ]]
    }
    poll "$PHASE_TIMEOUT" _embedded || fail "crops did not finish embedding: $(snippet)"
    ev "project crops embedded: total=$(jqb '.total')"
}

ph_cluster() {
    api POST "${PROJECT_API}/classes/seed_from_detector" -H 'Content-Type: application/json' --data '{"dry_run":false}'
    expect 200
    ev "classes seeded from detector: $(jqb '(.created // []) | length') created"
    cluster_items
    check_cluster_list
    check_cluster_facets
}

# post_after_busy PATH BODY WHAT: queue a job (202). A 409 job_busy waits, bounded by PHASE_TIMEOUT for
# the whole call, for the job its detail names, then queues again; any other answer fails. WHAT names the
# run in the evidence.
post_after_busy() {
    local path="$1" body="$2" what="$3" deadline busy_job
    deadline=$(($(date +%s) + PHASE_TIMEOUT))
    while true; do
        api_json POST "$path" "$body"
        [[ "$HTTP_CODE" == 409 && "$(jqb '.detail.error')" == job_busy ]] || break
        busy_job="$(jqb '.detail.active_job_id // empty')"
        [[ -n "$busy_job" ]] || fail "${what}: job_busy names no job: $(snippet)"
        ev "${what}: job ${busy_job} is active, waiting for it"
        (($(date +%s) < deadline)) || fail "${what} still busy after ${PHASE_TIMEOUT}s: $(snippet)"
        poll $((deadline - $(date +%s))) job_done "$busy_job" || fail "${what}: job ${busy_job} not finished in ${PHASE_TIMEOUT}s"
    done
    expect 202
}

# cluster_items: the product's clustering of the project's items: POST clusters/runs queues a cluster_run job; the
# project's first partition serves itself when the run ends, a later one is activated (PUT clusters/activation) and
# served by its fill. The cluster cards and the loop phase read the serving item partition (the loop's dry run is
# 422 no_roots without one).
cluster_items() {
    local job partition serving revision
    post_after_busy "${PROJECT_API}/clusters/runs" '{"target":"item"}' "cluster run"
    job="$(jqb '.job_id // empty')"
    [[ -n "$job" ]] || fail "cluster run returned no job_id: $(snippet)"
    poll "$PHASE_TIMEOUT" job_done "$job" || fail "cluster run ${job} not finished in ${PHASE_TIMEOUT}s: $(snippet)"
    api GET "${PROJECT_API}/clusters/partitions?target=item&limit=50"
    expect 200
    partition="$(jqb '.partitions[0].id // empty')"
    [[ -n "$partition" && "$(jqb '.partitions[0].status')" == ready ]] \
        || fail "cluster run ${job} left no ready item partition: $(snippet)"
    ev "cluster run ${job}: partition ${partition}, $(jqb '.partitions[0].n_clusters') clusters of $(jqb '.partitions[0].n_items') items"
    if [[ "$(jqb '.partitions[0].serving')" != true ]]; then
        serving="$(jqb '[.partitions[] | select(.serving)][0].id // empty')"
        revision="$(jqb '[.partitions[] | select(.serving)][0].serving_revision // empty')"
        api_json PUT "${PROJECT_API}/clusters/activation" "$(jq -nc --arg p "$partition" --arg s "$serving" --arg r "$revision" \
            '{target:"item", partition_id:$p, expected_serving_partition_id:(if $s == "" then null else $s end), expected_revision:(if $r == "" then null else ($r | tonumber) end)}')"
        expect 202
        _served() {
            api GET "${PROJECT_API}/clusters/partitions/${partition}"
            [[ "$HTTP_CODE" == 200 && "$(jqb '.serving')" == true ]]
        }
        poll "$PHASE_TIMEOUT" _served || fail "partition ${partition} not serving after its activation: $(snippet)"
        ev "partition ${partition} activated"
    fi
    ev "the item partition ${partition} serves"
}

# The endpoint to activate: --vlm-endpoint, else the built-in `env` when the
# stack has one (OP_VLM_URL set), else the one saved endpoint it has. An installed
# stack without a VLM tier has no `env`; the run then needs a saved endpoint.
vlm_endpoint_pick() {
    if [[ -n "$VLM_ENDPOINT" ]]; then
        VLM_PICKED="$VLM_ENDPOINT"; return 0
    fi
    api GET "${API_PREFIX}/vlm/endpoints"
    expect 200
    local names
    names="$(jqb '[.endpoints[]?.name]')"
    [[ "$(jq 'length' <<< "$names")" -gt 0 ]] \
        || fail "the stack has no VLM endpoint: save one (POST ${API_PREFIX}/vlm/endpoints), set OP_VLM_URL, or name it with --vlm-endpoint"
    if jq -e 'index("env")' <<< "$names" > /dev/null; then VLM_PICKED="env"; else VLM_PICKED="$(jq -r '.[0]' <<< "$names")"; fi
}

# A project calls no VLM until it activates one, so the phase opts in to the
# deployment's endpoint first (the OCC value is what the project reports now).
# An untested endpoint cannot be activated: probe it first.
# job_done JOB: 0 once the job completed, fails the phase if it failed or was cancelled; the job's
# JobView stays in $BODY for the caller.
job_done() {
    api GET "${PROJECT_API}/jobs/$1"
    case "$(jqb '.status')" in
        completed | completed_with_errors) return 0 ;;
        failed | cancelled) fail "job $1 $(jqb '.status'): $(snippet)" ;;
    esac
    return 1
}

# vlm_activate ENDPOINT: the endpoint must be known to the stack (an untested one is probed first), then
# the project opts in to it (the OCC value is what the project reports now).
vlm_activate() {
    local endpoint="$1" current status
    api GET "${API_PREFIX}/vlm/endpoints"
    expect 200
    status="$(jq -r --arg n "$endpoint" '[.endpoints[]? | select(.name == $n) | .status] | first // "missing"' "$BODY")"
    [[ "$status" != missing ]] || fail "VLM endpoint '${endpoint}' is not known to the stack"
    if [[ "$status" != ready ]]; then
        api POST "${API_PREFIX}/vlm/endpoints/${endpoint}/probe"
        expect 200
        ev "probed ${endpoint} (was ${status}): $(snippet)"
    fi
    api GET "${PROJECT_API}/vlm/endpoints/active"
    expect 200
    current="$(jqb '{name: .active.name, revision: .active.revision}')"
    api_json POST "${PROJECT_API}/vlm/endpoints/${endpoint}/activate" \
        "$(jq -nc --argjson c "$current" '{revision:null, expected_active:$c}')"
    expect 200
    ev "vlm activated for the project: ${endpoint}"
}

# vlm_label_ids IDS_JSON: queue one label batch on the active endpoint and wait (bounded) for its job.
vlm_label_ids() {
    local ids="$1" job
    api_json POST "${PROJECT_API}/vlm/label_batch" "$(jq -nc --argjson i "$ids" '{crop_ids:$i}')"
    expect 202
    job="$(jqb '.job_id')"
    poll 300 job_done "$job" || fail "label job ${job} not finished in 300s: $(snippet)"
    ev "vlm/label_batch on $(jq 'length' <<< "$ids") crops -> job ${job}: $(snippet)"
}

ph_vlm_label() {
    vlm_endpoint_pick
    vlm_activate "$VLM_PICKED"
    api GET "${PROJECT_API}/crops?limit=${VLM_CROPS}"
    expect 200
    local ids
    ids="$(jqb "[.crops[]? | (.crop_id // .id)] | .[0:${VLM_CROPS}]")"
    [[ "$(jq 'length' <<< "$ids")" -gt 0 ]] || fail "no crops to label"
    st_set crop_ids "$ids"
    vlm_label_ids "$ids"
}

# The trainer refuses classes under the per-class floor (20 validated crops),
# so the run confirms CONFIRM_CROPS crops into ONE class and trains a
# single-class subset. The labels are arbitrary: this proves the pipeline
# runs end to end, not that the model is any good.
ph_confirm_labels() {
    local ids cid class_id n=0
    api GET "${PROJECT_API}/classes"
    expect 200
    class_id="$(jqb '[.classes[]? | (.class_id // .id)] | .[0] // empty')"
    [[ -n "$class_id" ]] || fail "project has no classes to confirm against"
    # Whole photos, smallest first: the probe's test mAP counts every unlabelled object in a test
    # photo as a false positive, and the export splits by photo, so every crop of each chosen
    # photo is confirmed and small photos leave enough photos for train, val and test.
    local listed='[]' cursor="" page total photos
    for ((page = 0; page < 1000; page++)); do
        api GET "${PROJECT_API}/crops?limit=500${cursor:+&cursor=${cursor}}"
        expect 200
        listed="$(jq -c -s '.[0] + [.[1].crops[]?]' <(printf '%s' "$listed") "$BODY")"
        total="$(jqb '.total // 0')"
        cursor="$(jqb '.next_cursor // empty | @uri')"
        [[ -n "$cursor" ]] || break
    done
    [[ "$(jq 'length' <<< "$listed")" -ge "$total" ]] || fail "listed $(jq 'length' <<< "$listed") of ${total} crops"
    ids="$(jq -c --argjson n "$CONFIRM_CROPS" 'group_by(.image_id // .crop_id // .id) | sort_by(length)
        | reduce .[] as $g ([]; if length >= $n then . else . + $g end) | map(.crop_id // .id)' <<< "$listed")"
    photos="$(jq --argjson ids "$ids" '[.[] | select((.crop_id // .id) as $c | $ids | index($c))
        | (.image_id // .crop_id // .id)] | unique | length' <<< "$listed")"
    for cid in $(jq -r '.[]' <<< "$ids"); do
        api_json PUT "${PROJECT_API}/crops/${cid}/label" "$(jq -nc --argjson c "$class_id" '{class_id:$c, label_source:"human"}')"
        expect 200
        n=$((n + 1))
    done
    st_set confirm_class "$class_id"
    api GET "${PROJECT_API}/crops?label_source=human&label_validated=true&limit=1"
    expect 200
    [[ "$(jqb '.total // 0')" -ge "$n" ]] || fail "only $(jqb '.total // 0') human-validated crops, wanted >= ${n}"
    ev "human-confirmed ${n} crops as class ${class_id}; API reports $(jqb '.total') validated"
    ev "labelled ${photos} whole photos (every crop of each, smallest first): the train phase's mAP50 is read on whole-photo labels (val and test)"
}

# The holdout freeze and the export refuse (409 near_dup_stale) while a level's near-duplicate
# groups are stale, so run both levels and wait until the served status reports none stale.
ph_near_dup() {
    _near_dup_fresh() {
        api GET "${PROJECT_API}/near_duplicates/status"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        [[ "$(jqb '[.levels[] | select((.stale_reasons | length > 0) or .current_run == null)] | length')" == 0 ]]
    }
    _near_dup_image_current() {
        api GET "${PROJECT_API}/near_duplicates/status"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        [[ "$(jqb '[.levels[] | select(.level == "image" and (.stale_reasons | length) == 0 and .current_run != null)] | length')" == 1 ]]
    }
    local level image_job=""
    # the item run answers 409 no_image_run until the image run has finished; either level answers
    # 409 job_busy while another job of the group is active (the beat's incremental rescore
    # starts one once confirmed labels mark rows pending)
    for level in image item; do
        post_after_busy "${PROJECT_API}/near_duplicates/runs" "$(jq -nc --arg l "$level" '{level:$l}')" \
            "near-duplicate ${level} run"
        ev "near-duplicate ${level} run queued: $(jqb '.job_id')"
        if [[ "$level" == image ]]; then
            image_job="$(jqb '.job_id')"
            poll "$PHASE_TIMEOUT" job_done "$image_job" || fail "near-duplicate image job ${image_job} not finished in ${PHASE_TIMEOUT}s: $(snippet)"
            poll "$PHASE_TIMEOUT" _near_dup_image_current || fail "near-duplicate image run not current after ${PHASE_TIMEOUT}s: $(snippet)"
        fi
    done
    poll "$PHASE_TIMEOUT" _near_dup_fresh || fail "near-duplicate groups still stale after ${PHASE_TIMEOUT}s: $(snippet)"
    ev "near-duplicate groups fresh: $(jqb '[.levels[] | "\(.level)=\(.current_run.id // "none")"] | join(" ")')"
}

ph_holdout() {
    api_json POST "${PROJECT_API}/test_holdout/freeze?force=true" '{"percent":10}'
    expect 200
    ev "holdout frozen: n_frozen=$(jqb '.n_frozen') classes=$(jqb '.n_classes_covered')"
}

ph_export() {
    api_json POST "${PROJECT_API}/export/yolo" '{"version_tag":"acceptance"}'
    expect 200
    ev "export/yolo -> 200: $(snippet)"
    local a
    for a in class_registry.json data.yaml manifest.json; do
        api GET "${PROJECT_API}/export/registry/${a}"
        expect 200
        ev "registry artifact ${a} -> 200"
    done
}

train_spec() {
    local cls
    cls="$(st_get confirm_class)"
    jq -nc --arg gpu "$TRAIN_GPU" --argjson ep "$TRAIN_EPOCHS" --argjson cls "${cls:-null}" \
        '{profile:"probe", model_size:"n", cuda_visible_devices:$gpu, hyperparameters:{epochs:$ep}, submitted_by:"acceptance"}
         + (if $cls == null then {} else {include_classes:[$cls], single_cls:true} end)'
}

ph_train() {
    api_json POST "${PROJECT_API}/train/preflight" "$(train_spec)"
    expect 200
    local blocked
    blocked="$(jqb '.blocked')"
    ev "preflight blocked=${blocked}: $(jqb '.summary // ""')"
    [[ "$blocked" == false ]] || fail "preflight blocked the run: $(jqb '[.checks[] | select(.severity == "block") | "\(.name): \(.message)"] | join("; ")' | head -c 600)"
    api_json POST "${PROJECT_API}/train/start" "$(train_spec)"
    expect 201
    local job
    job="$(jqb '.job_id')"
    [[ -n "$job" && "$job" != null ]] || fail "no job_id: $(snippet)"
    st_set train_job "$job"
    ev "training job ${job} started (probe, ${TRAIN_EPOCHS} epochs, GPU ${TRAIN_GPU})"
    _trained() {
        api GET "${PROJECT_API}/train/status/${job}"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        case "$(jqb '.state')" in finished | failed | cancelled | skipped) return 0 ;; esac
        return 1
    }
    poll "$TRAIN_TIMEOUT" _trained || fail "training ${job} did not finish in ${TRAIN_TIMEOUT}s"
    [[ "$(jqb '.state')" == finished ]] || fail "training ended $(jqb '.state'): $(jqb '.error // ""')"
    ev "training finished; map50=$(jqb '.eval.map50 // "n/a"') (split $(jqb '.eval.split // "n/a"'), whole-photo labels)"
}

ph_bakeoff() {
    local trainjob
    trainjob="$(st_get train_job)"
    [[ -n "$trainjob" ]] || skip "no training run in this session"
    api GET "${PROJECT_API}/bakeoff/trained_models"
    [[ "$HTTP_CODE" == 200 ]] || skip "bake-off not available (HTTP ${HTTP_CODE})"
    [[ "$(jq -r --arg j "$trainjob" '[.models[]? | select(.run_id == $j)] | length' "$BODY")" -gt 0 ]] \
        || skip "trained run ${trainjob} not offered for bake-off"
    # the run's own training export is always a valid eval dataset (run:<job_id>)
    start_evaluator || skip "bake-off needs the curation-evaluator service (pass --install-dir or start it)"
    api_json POST "${PROJECT_API}/bakeoff/run" \
        "$(jq -nc --arg j "$trainjob" '{models:[{source:"run", run_id:$j}], datasets:[{id:("run:" + $j)}]}')"
    expect 200 202
    local job
    job="$(jqb '.job_id')"
    _bake() {
        api GET "${PROJECT_API}/bakeoff/status/${job}"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        case "$(jqb '.state // .status')" in done | finished | failed | error | cancelled) return 0 ;; esac
        return 1
    }
    poll "$PHASE_TIMEOUT" _bake || fail "bake-off ${job} did not finish"
    case "$(jqb '.state // .status')" in done | finished) ;; *) fail "bake-off ended $(jqb '.state // .status')" ;; esac
    ev "bake-off ${job} finished"
    stop_evaluator
}

promote_once() { # promote_once FORCE(true|false): leaves final status in BODY/HTTP_CODE
    local force="$1" job="$2" name="$3" pid
    api_json POST "${PROJECT_API}/train/promote/${job}?wait=false" \
        "$(jq -nc --arg n "$name" --argjson f "$force" '{served_name:$n, force:$f, overwrite:true}')"
    case "$HTTP_CODE" in
        200) return 0 ;;
        202) ;;
        *) return 1 ;;
    esac
    pid="$(jqb '.promote_id // empty')"
    [[ -n "$pid" ]] || return 1
    _promoted() {
        api GET "${PROJECT_API}/train/promote/${job}/jobs/${pid}"
        [[ "$HTTP_CODE" == 200 ]] || return 1
        case "$(jqb '.status')" in done | failed) return 0 ;; esac
        return 1
    }
    poll "$EXPORT_TIMEOUT" _promoted || {
        ev "promote job ${pid} never finished"; return 1
    }
    ev "promote job ${pid} phases ended in: $(jqb '.status')"
    [[ "$(jqb '.status')" == "done" ]]
}

ph_promote() {
    local job name final
    job="$(st_get train_job)"
    [[ -n "$job" ]] || fail "no training job (train did not run in this session)"
    name="acc_$(printf '%s' "$SLUG" | tr -c 'a-z0-9\n' '_')"
    # register for cleanup BEFORE promoting so a half-built model is still removed
    st_add promoted_models "$name"
    st_set promoted_name "$name"
    if promote_once false "$job" "$name"; then
        ev "promoted ${name} without force"
    else
        ev "gate/promote failed without force ($(jqb '.error // .detail // ""' | head -c 200)); retrying force=true (undertrained probe model)"
        promote_once true "$job" "$name" || fail "forced promote failed: $(snippet)"
        ev "promoted ${name} with force=true"
    fi
    # the API namespaces the served model as <project>__<name>; use what it reports
    final="$(jq -r '.served_name // .result.served_name // empty' "$BODY" 2> /dev/null)"
    if [[ -n "$final" && "$final" != "$name" ]]; then
        ev "API served the model as ${final} (requested ${name})"
        name="$final"
        st_add promoted_models "$name"
        st_set promoted_name "$name"
    fi
    if [[ -n "$MODELS_DIR" ]]; then
        [[ -d "${MODELS_DIR}/${name}" ]] || fail "promoted model dir ${MODELS_DIR}/${name} not found"
        ev "model dir ${MODELS_DIR}/${name} present"
    fi
}

ph_infer() {
    local name img
    name="$(st_get promoted_name)"
    [[ -n "$name" ]] || fail "no promoted model (promote did not run in this session)"
    img="$(first_image)" || fail "no image"
    _inferred() {
        api POST "/detect?model_name=${name}" -F "image=@${img}"
        [[ "$HTTP_CODE" == 200 ]]
    }
    poll 60 _inferred || true # the first inference may cold-start the engine
    expect 200
    ev "POST /detect?model_name=${name} -> 200, detections=$(jqb '(.detections // []) | length')"
}

ph_model_delete() {
    local name
    name="$(st_get promoted_name)"
    [[ -n "$name" ]] || fail "no promoted model (promote did not run in this session)"
    api DELETE "${PROJECT_API}/models/${name}?force=true"
    expect 200
    ev "DELETE models/${name} -> 200"
    st_set promoted_models ""
    if [[ -n "$MODELS_DIR" ]]; then
        [[ ! -d "${MODELS_DIR}/${name}" ]] || fail "model dir ${MODELS_DIR}/${name} still present after delete"
        ev "model dir removed"
    fi
}

ph_metrics() {
    local m missing=() warn=() label="$SLUG" total
    # only the first OP_METRICS_MAX_PROJECT_LABELS slugs get their own label; the rest are `other`
    api GET "${API_PREFIX}/projects?limit=1"
    expect 200
    total="$(jqb '.total')"
    if [[ "$total" =~ ^[0-9]+$ ]] && ((total > METRICS_MAX_PROJECT_LABELS)); then
        label=other
        ev "note: ${total} projects exceed the ${METRICS_MAX_PROJECT_LABELS} metric labels; accepting project=\"other\" for ${SLUG}"
    fi
    # the front refuses /metrics on the public port; the series live on the Python app's own endpoint
    api GET /metrics
    expect 404
    ev "public /metrics -> 404 (the front keeps it off the public port)"
    if [[ -z "$API_METRICS_URL" ]]; then
        ev "SKIP-PART: no --api-metrics-url; the op_* series on the Python app's metrics are not checked"
        return 0
    fi
    BODY="$WORKDIR/api.metrics"
    curl -sS --max-time "$HTTP_TIMEOUT" -o "$BODY" "$API_METRICS_URL" 2>> "$WORKDIR/curl.err" \
        || fail "cannot read the API metrics at ${API_METRICS_URL}"
    for m in op_ingest_images_total op_queue_depth; do
        grep -q "^${m}" "$BODY" || missing+=("$m")
    done
    grep -Eq "^op_[a-z_]+\{[^}]*project=\"${label}\"" "$BODY" || missing+=("any op_* series labelled project=\"${label}\"")
    for m in op_worker_up op_worker_last_heartbeat_timestamp_seconds; do
        grep -q "^${m}" "$BODY" || warn+=("$m")
    done
    ((${#warn[@]})) && ev "note: series absent (not required): ${warn[*]}"
    ((${#missing[@]} == 0)) || fail "missing metric series: ${missing[*]}"
    ev "required op_* series present, incl. a series labelled project=\"${label}\""
    check_gpu_route
}

# After ingest: when the GPU decode route took images, the frame engine's stage counters exist
# and the CPU fallbacks stay under the bound. Absent counters skip this part only.
# cpu_host (the host stage) and the engine's own host decodes (cpu_small, cpu_not_jpeg, cpu_over_cap, ...) are policy, not fallbacks.
check_gpu_route() {
    local gpu fb tot pct tm="$FRAME_ENGINE_METRICS_URL"
    if ! grep -q '^op_decode_route_total{.*path="ingest"' "$BODY"; then
        ev "SKIP-PART: op_decode_route_total absent (build without the decode counter); GPU route checks not run"
        return 0
    fi
    read -r gpu fb < <(awk '/^op_decode_route_total\{.*path="ingest"/ {
        r = $0; sub(/.*route="/, "", r); sub(/".*/, "", r); v = $NF + 0
        if (r == "gpu") g += v; else if (r ~ /^cpu_/ && r !~ /^cpu_(host|small|not_jpeg|progressive|components|precision|truncated)$/) f += v
    } END { printf "%d %d\n", g, f }' "$BODY")
    if ((gpu == 0)); then
        ev "SKIP-PART: GPU decode route took no images (gpu=0, fallbacks=${fb}); stage counters and fallback rate not checked"
        return 0
    fi
    tot=$((gpu + fb))
    pct="$(awk -v f="$fb" -v t="$tot" 'BEGIN { printf "%.3f", 100 * f / t }')"
    ev "op_decode_route_total: gpu=${gpu} fallbacks=${fb} (${pct}%, bound ${DECODE_FALLBACK_MAX_PCT}%)"
    awk -v p="$pct" -v m="$DECODE_FALLBACK_MAX_PCT" 'BEGIN { exit !(p + 0 <= m + 0) }' \
        || fail "GPU decode fallbacks ${pct}% exceed ${DECODE_FALLBACK_MAX_PCT}%"
    if [[ -z "$tm" ]]; then
        ev "SKIP-PART: no --frame-engine-metrics-url; op_frame_engine_stage_* counters not checked"
        return 0
    fi
    local out="$WORKDIR/frame_engine.metrics" c
    curl -sS --max-time "$HTTP_TIMEOUT" -o "$out" "$tm" 2>> "$WORKDIR/curl.err" \
        || fail "cannot read the frame engine metrics at ${tm}"
    for c in op_frame_engine_stage_seconds_total op_frame_engine_stage_observations_total; do
        grep -q "^${c}" "$out" || fail "${c} missing on the frame engine's metrics port (${tm}) although the GPU route is active"
    done
    ev "Frame engine metrics carry op_frame_engine_stage_seconds_total and _observations_total"
}

# A level of WARNING or above, as each log of the stack writes it (grep -E, one pattern a line): never a word of the
# message or the name of a task.
LOG_LOUD_RE=(
    '"level": ?"(warn|WARN|warning|WARNING|error|ERROR|critical|CRITICAL|fatal|FATAL)"' # structlog and Rust tracing JSON
    '\[(warn|warning|WARNING|error|ERROR|crit|critical|CRITICAL|alert|emerg|fatal) *\]' # structlog console, nginx, gunicorn
    '^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.]+Z +(WARN|ERROR) '                              # Rust tracing text
    '^\[[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:,]+: (WARNING|ERROR|CRITICAL)/'                 # Celery
    '^(WARNING|ERROR|CRITICAL):'                                                        # uvicorn, logging's default
    '\.py:[0-9]+: [A-Za-z]*Warning:'                                                    # Python warnings
    ' (WARNING|ERROR|FATAL|PANIC):  '                                                   # PostgreSQL
    '^[0-9]+:[A-Z] [0-9]{1,2} [A-Z][a-z]{2} [0-9]{4} [0-9:.]+ # '                       # Valkey
    '^(\([^)]*\) )?(WARNING|ERROR|CRITICAL) [0-9]{2}-[0-9]{2} '                         # vLLM
    '^[WEF][0-9]{4} [0-9]{2}:[0-9]{2}:[0-9]{2}\.'                                       # glog and abseil: the C++ services
    '(^| )level=(warn|warning|error|fatal|crit)( |$)'                                   # logfmt: monitoring
    '^\[[WE] [0-9]{6} '                                                                 # tornado: MLflow, Flower
)

# log_warning_lines FILE: the lines of a `compose logs` file at WARNING or above, without the service prefix and the
# colour codes.
log_warning_lines() {
    local -a args=()
    local re
    for re in "${LOG_LOUD_RE[@]}"; do args+=(-e "$re"); done
    sed -E $'s/\x1b\\[[0-9;]*m//g; s/^[^|]*\\| ?//' "$1" | grep -E "${args[@]}"
}

ph_log_noise() {
    [[ -n "$PROJECT_NAME" ]] || skip "needs --project-name"
    command -v docker > /dev/null || skip "docker not available"
    local logs="$WORKDIR/stack.log" top
    docker compose -p "$PROJECT_NAME" logs --no-color --since "$STARTED_AT" > "$logs" 2>&1 \
        || fail "docker compose -p ${PROJECT_NAME} logs failed: $(head -c 200 "$logs")"
    local tb
    tb="$(grep -c 'Traceback (most recent call last)' "$logs" || true)"
    # normalise ids, digits and timestamps, then count the loudest repeated line at WARNING or above
    top="$(log_warning_lines "$logs" | sed -E 's/[0-9a-f]{8}-[0-9a-f-]{27}|[0-9a-f]{32}/<id>/g; s/[0-9]+/N/g' \
        | sort | uniq -c | sort -rn | head -1 || true)"
    ev "log lines=$(wc -l < "$logs") tracebacks=${tb} loudest: ${top:-none}"
    local cnt
    read -r cnt _ <<< "$top" # `uniq -c` pads the count with spaces
    [[ "$cnt" =~ ^[0-9]+$ ]] || cnt=0
    ((cnt <= LOG_REPEAT_MAX)) || fail "a warning/error line repeated ${cnt}x (> ${LOG_REPEAT_MAX}): ${top}"
    ((tb == 0)) || fail "${tb} Python traceback(s) in the stack logs (see ${logs})"
}

op_cli() { "${INSTALL_DIR}/openprocessor" "$@"; }

ph_vlm_switch() {
    [[ -n "$VLM_SWITCH_ID" ]] || skip "pass --vlm-switch-id <catalog id> to enable"
    [[ -n "$INSTALL_DIR" ]] || skip "needs --install-dir"
    local -a flags=(--yes)
    ((VLM_SWITCH_FORCE)) && flags+=(--force)
    op_cli vlm use "$VLM_SWITCH_ID" "${flags[@]}" >> "$WORKDIR/vlm_use.log" 2>&1 \
        || fail "vlm use ${VLM_SWITCH_ID} failed: $(tail -c 300 "$WORKDIR/vlm_use.log")"
    op_cli vlm status >> "$WORKDIR/vlm_use.log" 2>&1 || fail "vlm status failed"
    api GET /ready
    expect 200
    ev "vlm use ${VLM_SWITCH_ID} ${flags[*]} ok; API still healthy"
}

need_install_dir() {
    [[ -n "$INSTALL_DIR" ]] || skip "needs --install-dir"
    [[ -x "${INSTALL_DIR}/openprocessor" ]] || fail "${INSTALL_DIR}/openprocessor not found/executable"
}

stack_ids() {
    [[ -n "$PROJECT_NAME" ]] || {
        echo ""; return
    }
    docker ps -q --filter "label=com.docker.compose.project=${PROJECT_NAME}" | sort | tr '\n' ' '
}

ready_ok() {
    api GET /ready
    [[ "$HTTP_CODE" == 200 ]]
}

ph_installer_rerun() {
    need_install_dir
    local before after
    # Every app service loads .env and .install/managed.env (env_file), so Compose recreates it at the next `up`
    # after either changes (an upgrade's converted detectors, `vlm use`), whoever runs that `up`. Settle the
    # install first: the re-run is judged by what it changes itself.
    op_cli start >> "$WORKDIR/installer.log" 2>&1 \
        || fail "start before the re-run failed: $(tail -c 300 "$WORKDIR/installer.log")"
    poll "$PHASE_TIMEOUT" ready_ok || fail "the settled install was not ready within ${PHASE_TIMEOUT}s: $(snippet)"
    before="$(stack_ids)"
    op_cli upgrade --yes "${INSTALLER_ARGS_ARR[@]}" "${LAYOUT_ARGS_ARR[@]}" >> "$WORKDIR/installer.log" 2>&1 \
        || fail "re-run failed: $(tail -c 300 "$WORKDIR/installer.log")"
    after="$(stack_ids)"
    [[ "$before" == "$after" ]] || fail "re-run recreated containers (before: ${before} after: ${after})"
    ev "re-run is a no-op: ${after:-<no project-name given; container identity not checked>}"
}

ph_installer_repair() {
    need_install_dir
    op_cli repair --yes "${INSTALLER_ARGS_ARR[@]}" "${LAYOUT_ARGS_ARR[@]}" >> "$WORKDIR/installer.log" 2>&1 \
        || fail "repair failed: $(tail -c 300 "$WORKDIR/installer.log")"
    api GET /ready
    expect 200
    ev "repair exited 0; API healthy"
}

# The project's classes as stable JSON (id, name, deprecated, hotkey): what a registry migration or a
# rollback must carry over unchanged.
registry_state() {
    api GET "${PROJECT_API}/classes"
    expect 200
    jq -S -c '[.classes[] | {class_id, class_name, deprecated, hotkey_letter}] | sort_by(.class_id)' "$BODY"
}

REFUSAL_SENTENCE="this version cannot upgrade in place; export your datasets and import them"

# restore_point_since EPOCH: fail unless some backup place holds a restore point made at or after EPOCH
# (an upgrade takes a backup first, chapter 11). Newest first, so the first point of a place is its newest.
restore_point_since() {
    local since="$1" target taken made targets
    api GET /curation/backup
    expect 200
    targets="$(jqb '.targets[].target_id')"
    for target in $targets; do
        api GET "/curation/backup/targets/${target}/restore_points?limit=1"
        expect 200
        taken="$(jqb '.points[0].taken_at // empty')"
        [[ -n "$taken" ]] || continue
        made="$(date -d "$taken" +%s 2> /dev/null)" || fail "restore point time not readable: ${taken}"
        if ((made >= since)); then
            ev "restore point ${taken} on target ${target} is newer than the start of the upgrade"
            return 0
        fi
    done
    fail "no restore point newer than the start of the upgrade: it must take a backup first"
}

# upgrade_snapshot: the owner's setup state (the public sign-in status) and how many projects the key sees, on
# one line in SNAPSHOT (set, not printed: `fail` must end the phase, not a subshell). An upgrade keeps both: it must not put a set-up owner back to waiting, nor lose a project.
upgrade_snapshot() {
    local setup projects
    api GET "${API_PREFIX}/auth/status"
    expect 200
    setup="$(jqb '.setup_required')"
    api GET "${API_PREFIX}/projects?include_archived=true"
    expect 200
    projects="$(jqb '.total')"
    SNAPSHOT="setup_required=${setup} projects=${projects}"
}

ph_installer_upgrade() {
    need_install_dir
    [[ -n "$UPGRADE_VERSION" ]] || skip "pass --upgrade-version vX.Y.Z to enable the upgrade checks"
    local state="${INSTALL_DIR}/.install/state.json" recorded out rc started
    started="$(date +%s)"
    local snapshot_before snapshot_after
    upgrade_snapshot
    snapshot_before="$SNAPSHOT"
    recorded="$(sed -n -E 's/^  "version": "([^"]*)",?$/\1/p' "$state" | head -n1)"
    [[ -n "$recorded" ]] || fail "no recorded version in ${state}"
    op_cli upgrade --yes "${INSTALLER_ARGS_ARR[@]}" "${LAYOUT_ARGS_ARR[@]}" --version "$recorded" >> "$WORKDIR/installer.log" 2>&1 \
        || fail "upgrade to the recorded version ${recorded} failed: $(tail -c 300 "$WORKDIR/installer.log")"
    api GET /ready
    expect 200
    ev "upgrade to the recorded version ${recorded} worked; API healthy"
    upgrade_snapshot
    snapshot_after="$SNAPSHOT"
    [[ "$snapshot_before" == "$snapshot_after" ]] \
        || fail "the upgrade changed the owner's setup state or the project count (before: ${snapshot_before}; after: ${snapshot_after})"
    ev "the upgrade kept the owner's setup state and the project count (${snapshot_after})"
    restore_point_since "$started"
    # An install recorded as 0.6.0 cannot move to a later release in place. The recorded version is
    # restored whatever the outcome, so the later phases run on the true state.
    sed -i -E 's/^(  "version": ")[^"]*(",?)$/\1v0.6.0\2/' "$state"
    out="$(op_cli upgrade --yes "${INSTALLER_ARGS_ARR[@]}" --version v9.9.9 2>&1)" && rc=0 || rc=$?
    sed -i -E "s/^(  \"version\": \")[^\"]*(\",?)\$/\1${recorded}\2/" "$state"
    ((rc != 0)) || fail "an install recorded as v0.6.0 was not refused for v9.9.9"
    [[ "$out" == *"$REFUSAL_SENTENCE"* ]] || fail "the refusal does not say: ${REFUSAL_SENTENCE} (got: ${out: -300})"
    ev "an install recorded as v0.6.0 is refused for v9.9.9 (exit ${rc}) with the sentence; recorded version ${recorded} restored"
}

ph_installer_uninstall() {
    need_install_dir
    [[ -n "$PROJECT_NAME" ]] || skip "needs --project-name to prove only this install was removed"
    # destructive and ends the stack: runs only when asked for by name
    [[ -n "$ONLY" && ",${ONLY}," == *",installer_uninstall,"* ]] || skip "destructive: select with --only installer_uninstall"
    op_cli uninstall --yes >> "$WORKDIR/installer.log" 2>&1 \
        || fail "uninstall failed: $(tail -c 300 "$WORKDIR/installer.log")"
    [[ -z "$(stack_ids)" ]] || fail "containers of ${PROJECT_NAME} remain after uninstall"
    ev "uninstall removed the ${PROJECT_NAME} containers"
}

ph_teardown() {
    cleanup_resources || fail "cleanup incomplete: ${GONE_MSG:-see stderr}"
    ev "project ${SLUG} and promoted models removed"
    if [[ "$(st_get project_created)" == 1 ]]; then
        wait_project_gone || fail "$GONE_MSG"
        ev "project lookup -> 404"
    fi
}
