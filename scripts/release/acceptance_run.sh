#!/bin/bash
# =============================================================================
# acceptance_run.sh - scripted end-to-end release acceptance run (issue #54)
# =============================================================================
# Drives an INSTALLED stack through every phase of
# docs/design/release_acceptance_plan.md that can be scripted: health, docs,
# a throwaway project, public-COCO ingest, cluster, VLM labeling, human
# confirm, holdout, label operations and undo, auto-label loop dry run, export,
# train, bake-off, promote, inference, delete, metrics, log noise, VLM switch,
# installer lifecycle, teardown.
#
# Needs only bash, curl and jq. Writes a machine-readable JSON report and
# prints a human summary. Exit status is non-zero when any required phase
# failed. A cleanup trap ALWAYS deletes the throwaway project and the models
# this run promoted (and nothing else); only --keep-data, a seed run, leaves them.
#
# Safety: the only docker calls are `docker compose -p <--project-name> ...`
# and `docker ps --filter label=com.docker.compose.project=<--project-name>`;
# no other compose project is ever addressed. Never point --base-url at a
# stack you care about: this run creates, trains and deletes a project.
#
# Public data only. Fetch ~100 license-filtered COCO images with
#   python3 scripts/datasets/fetch_coco_subset.py --out data/samples/coco_va
# and pass --images-dir data/samples/coco_va (any directory of JPEG/PNG works).
#
# installer_rerun / installer_repair / installer_upgrade: --installer-args for a stack installed
# with --release-dir need only "--release-dir DIR [--image-tag TAG]"; the installed version is
# reused (installer_upgrade adds its own --version). The segmenter tier needs a HuggingFace token
# for SAM 3 (gated): export HF_TOKEN_FILE=<path> or an unattended install drops the tier.
#
# Example (isolated install in ~/op-acc, compose project op-acc):
#   scripts/release/acceptance_run.sh --base-url http://localhost:4703 \
#     --project-name op-acc --install-dir ~/op-acc --models-dir ~/op-acc/models \
#     --project acc-v041 --images-dir data/samples/coco_va --report acc.json
# =============================================================================
# Option values are read by the sourced acceptance_lib.sh / acceptance_phases*.sh.
# shellcheck disable=SC2034
set -uo pipefail

SCHEMA_VERSION=1
# name:required(1|0): run order. Optional phases never set a non-zero exit
# unless they were named in --only or --strict is given.
PHASES=(
    upgrade_seed:0 upgrade_layout:0 upgrade_carry:0 installer_rerun:0 installer_repair:0 installer_upgrade:0 health:1 resource_links:1 docs_selfhosted:1 project_create:1 library_ingest:0 exclusion_rule:0 send_to_project:0 ingest:1
    ingest_folder:0 video:0
    detect_embed:1 cluster:1 vlm_label:1 confirm_labels:1 near_dup:1 holdout:1 label_ops:1
    loop:0 export:1 train:1 ingest_after_train:0 bakeoff:0 promote:1 infer:1 model_delete:1 models_work:0 uploaded_detector:0
    metrics:1 log_noise:1
    dataset_import:0 import_during_reload:0 combine:0 vlm_switch:0 vlm_live:0
    layout:0 installer_uninstall:0 teardown:1
)

BASE_URL="${OP_BASE_URL:-http://127.0.0.1:4603}"
API_PREFIX="/curation"
PROJECT_NAME=""
INSTALL_DIR=""
MODELS_DIR=""
SLUG="acc-$(date +%s)"
IMAGES_DIR=""
SOURCE_DIR=""
IMAGE_COUNT=100
VLM_CROPS=20
VLM_ENDPOINT=""
INSTALLER_ARGS=""
CONFIRM_CROPS=40
TRAIN_GPU="${ACC_TRAIN_GPU:-0}"
TRAIN_EPOCHS=2
TRAIN_TIMEOUT=3600
EXPORT_TIMEOUT=2400
PHASE_TIMEOUT=900
HTTP_TIMEOUT=120
# How long one call waits, by its Retry-After, for a server that says its models are loading. A small card loads the
# whole set again after a job in about 90 s.
MODELS_WAIT_S="${ACC_MODELS_WAIT_S:-600}"
REPORT="acceptance-report.json"
ONLY=""
SKIP=""
NO_INSTALLER_PHASES=0
KEEP_DATA=0
STRICT=0
WITH_LIBRARY=0
EXCLUDE_CLASS=""
VLM_SWITCH_ID=""
VLM_SWITCH_FORCE=0
VLM_LIVE_ID=""
UPGRADE_VERSION=""
LAYOUT=""
LAYOUT_SUPERVISION=1
UPGRADE_FROM=""
PREPARE_ONLY=0
OLD_INSTALL_ARGS=""
VIDEO_DIR=""
WORKDIR=""
LOG_REPEAT_MAX=25
METRICS_MAX_PROJECT_LABELS=50
POLL_S="${ACC_POLL_S:-5}"
GONE_TIMEOUT="${ACC_GONE_S:-120}"        # seconds a deleted project may keep resolving (async delete)
API_DOWN_TIMEOUT="${ACC_API_DOWN_S:-60}" # seconds the cleanup waits for any HTTP answer before it calls the stack down
FRAME_ENGINE_METRICS_URL="${OP_FRAME_ENGINE_METRICS_URL:-}"
API_METRICS_URL="${OP_API_METRICS_URL:-}"
DECODE_FALLBACK_MAX_PCT=0.5
LABEL_OPS_CROPS=10
LOOP_BUDGET_CROPS=100
VLM_LIVE_BUDGET=30
LOOP_MIN_ROOT_SIZE=10

usage() {
    sed -n '2,/^# =====.*$/p' "$0" | sed -n '2,40p' | sed 's/^# \{0,1\}//'
    cat << 'EOF'

Options:
  --base-url URL         API origin (default $OP_BASE_URL or http://127.0.0.1:4603)
  --api-key KEY          the person's API key (default $OP_API_KEY; prefer the variable, a flag shows in the process list)
  --allow-insecure-http  send the key to a plain http:// address that is not this machine
  --project-name NAME    compose project of the stack under test (log/lifecycle phases)
  --install-dir DIR      installer-managed directory (enables installer_* phases)
  --models-dir DIR       host models dir (promote/delete verify the model dir appears/vanishes)
  --project SLUG         throwaway OpenProcessor project slug (default acc-<epoch>)
  --images-dir DIR       COCO (or any) JPEG/PNG directory for ingest
  --source-dir DIR       folder inside the stack's source root that holds photos (copy public photos there
                         first); enables the ingest_folder phase (bulk route), required when given
  --image-count N        images to ingest (default 100)
  --vlm-crops N          crops to VLM-label (default 20)
  --vlm-endpoint NAME    VLM endpoint to activate for the vlm_label phase (default: `env` when the
                         stack has one, else its only saved endpoint; an untested one is probed first)
  --confirm-crops N      crops to human-confirm into one class for training (default 40; trainer floor is 20)
  --train-gpu IDS        CUDA_VISIBLE_DEVICES for the trainer (default $ACC_TRAIN_GPU or 0)
  --train-epochs N       probe-profile epochs (default 2)
  --train-timeout S      seconds to wait for the training run (default 3600)
  --export-timeout S     seconds for a job that builds a model's TensorRT engines: the uploaded detector and the
                         promote (default 2400, twice the 1216 s an uploaded YOLO26 took for its two engines on a
                         12 GB card whose timing cache had not seen the network, at a host load of 110)
  --phase-timeout S      seconds for other long polls (default 900)
  --only a,b             run only these phases (they are then all required)
  --skip a,b             skip these phases
  --no-installer-phases  keep --install-dir (the evaluator and the other phases that use the CLI) but never
                         run installer_rerun, installer_repair, installer_upgrade or installer_uninstall:
                         for a gate against an install that must not be re-run or repaired
  --keep-data            leave the projects and models of this run in place (no cleanup at the end, none on a
                         failure): a seed of a stack that something reads next, with public photos through the
                         product's own routes. Needs --only, without teardown and model_delete
  --installer-args "A.." extra arguments for the installer_rerun/repair/upgrade phases, e.g. for a stack
                         installed from a local bundle: "--release-dir DIR --image-tag TAG"
                         (without them the installer re-downloads the published release over the install).
                         A re-run or repair of a --release-dir install reuses the installed version; only
                         installer_upgrade passes --version (its own --upgrade-version). A --version of
                         your own in these args is overridden there. The segmenter tier needs a HuggingFace
                         token (SAM 3 is gated): set HF_TOKEN_FILE=<path> in the environment, otherwise an
                         unattended install silently drops the tier and `--all` runs cannot cover it.
  --loop-min-root-size N scope.min_root_size of the loop dry run (default 10; the API default of 40
                         finds no root on a 100-image set and the phase skips with 422 no_roots)
  --vlm-switch-id ID     enable vlm_switch: `./openprocessor vlm use ID --yes`
  --vlm-switch-force     add --force to vlm use
  --vlm-live ID          enable vlm_live (needs --install-dir): switch to the catalog VLM ID
                         (examples/vlm/catalog.tsv), label crops on it and run a real assist loop on a small
                         budget, followed to its end; a person's label must stay unchanged
  --upgrade-version vX   enable installer_upgrade (same-version upgrade and the 0.6.0 refusal; the value
                         is ignored, any non-empty text enables the checks)
  --api-metrics-url U    the Python app's metrics endpoint inside the stack (default $OP_API_METRICS_URL, e.g.
                         http://api-py:4613/metrics); the metrics phase asserts 404 on the public /metrics and
                         reads the op_* series here; without it that part is skipped
  --frame-engine-metrics-url U  frame engine metrics endpoint (default $OP_FRAME_ENGINE_METRICS_URL, e.g.
                         http://127.0.0.1:4613/metrics); enables the op_frame_engine_stage_* check when the
                         GPU decode route is active
  --metrics-max-project-labels N  the stack's OP_METRICS_MAX_PROJECT_LABELS (default 50): with more projects than
                         this the metrics phase accepts project="other" for the throwaway project's series
  --decode-fallback-max P  max percent of ingest decodes that fall back from the GPU route to the CPU (default 0.5)
  --label-ops-crops N    crops the label_ops phase relabels and undoes (default 10)
  --with-library         fill the training project through a library: library_ingest uploads the images into
                         a throwaway library project, send_to_project copies them all into the training
                         project and ingest is skipped; both phases are then required
  --exclude-class NAME   with --with-library: exclusion_rule sets a block rule on the object class NAME in
                         the library (a class the detector finds often, e.g. person or car) and
                         send_to_project checks the send leaves exactly those photos out; the phase is
                         then required
  --layout home|scale    the container layout the stack was installed with (passed to the installer phases);
                         enables the layout phase (container set; on home the s6 supervision, stop order and
                         restart/reload checks), which is then required
  --no-layout-supervision  with --layout home: check the recorded layout and its container set only; for a second
                         home install of the same images, when another run does the supervision checks
  --upgrade-from vX.Y.Z  the stack under test is an install of that older release: the upgrade_seed phase fills
                         it (a library of public photos, an ingest profile with a raw detector, a share link, a
                         phone, a held job, searches to compare; the legacy models and .env lines come from
                         --prepare-only), upgrade_layout ingests, runs the upgrade with --installer-args and
                         checks the layout the footprint maps to, no leftover container, one api-py address, one
                         beat and the photos kept, and upgrade_carry checks one ledger row each (docs/releases/
                         upgrade_0.7.0_to_0.8.0.md) and repairs the legacy model whose source was gone; all
                         required. Step 1 is --prepare-only (below), step 2 this run
  --prepare-only         with --upgrade-from: install that release from its published installer
                         (gh release download, checksum checked) into the empty --install-dir and stop;
                         needs no API key, then seeds the files 0.7.0 had no API for (legacy model folders in
                         OP_TRITON_PRELOAD, source weights, retired .env lines). Make the owner key, then run
                         the acceptance run for step 2
  --old-install-args "A.."  extra arguments of the old installer in --prepare-only, e.g.
                         "--footprint standard --profile standard --tiers core,cropwright,curation,vlm,trainer --port-base 4700"
  --video-dir DIR        folder inside the stack's source root that holds ONE public video clip; enables the
                         video phase (a library project, bulk ingest, analyse, poster, objects and face
                         tracks read back). Required when the video tier is installed
  --strict               optional-phase failures also fail the run
  --report PATH          JSON report path (default acceptance-report.json)
  --workdir DIR          scratch/evidence directory (default: mktemp); must hold no state of an earlier run
  --list                 print phase names and exit
EOF
}

die_usage() {
    echo "acceptance_run.sh: $*" >&2; exit 2
}

while (($#)); do
    case "$1" in
        --base-url)
            BASE_URL="${2:?}"; shift 2
            ;;
        --api-key)
            OP_API_KEY="${2:?}"; shift 2
            ;;
        --allow-insecure-http)
            ALLOW_INSECURE_HTTP=1; shift
            ;;
        --project-name)
            PROJECT_NAME="${2:?}"; shift 2
            ;;
        --install-dir)
            INSTALL_DIR="${2:?}"; shift 2
            ;;
        --models-dir)
            MODELS_DIR="${2:?}"; shift 2
            ;;
        --project)
            SLUG="${2:?}"; shift 2
            ;;
        --images-dir)
            IMAGES_DIR="${2:?}"; shift 2
            ;;
        --source-dir)
            SOURCE_DIR="${2:?}"; shift 2
            ;;
        --image-count)
            IMAGE_COUNT="${2:?}"; shift 2
            ;;
        --vlm-crops)
            VLM_CROPS="${2:?}"; shift 2
            ;;
        --vlm-endpoint)
            VLM_ENDPOINT="${2:?}"; shift 2
            ;;
        --installer-args)
            INSTALLER_ARGS="${2:?}"; shift 2
            ;;
        --confirm-crops)
            CONFIRM_CROPS="${2:?}"; shift 2
            ;;
        --train-gpu)
            TRAIN_GPU="${2:?}"; shift 2
            ;;
        --train-epochs)
            TRAIN_EPOCHS="${2:?}"; shift 2
            ;;
        --train-timeout)
            TRAIN_TIMEOUT="${2:?}"; shift 2
            ;;
        --export-timeout)
            EXPORT_TIMEOUT="${2:?}"; shift 2
            ;;
        --phase-timeout)
            PHASE_TIMEOUT="${2:?}"; shift 2
            ;;
        --only)
            ONLY="${2:?}"; shift 2
            ;;
        --skip)
            SKIP="${2:?}"; shift 2
            ;;
        --no-installer-phases)
            NO_INSTALLER_PHASES=1; shift
            ;;
        --keep-data)
            KEEP_DATA=1; shift
            ;;
        --vlm-switch-id)
            VLM_SWITCH_ID="${2:?}"; shift 2
            ;;
        --vlm-switch-force)
            VLM_SWITCH_FORCE=1; shift
            ;;
        --vlm-live)
            VLM_LIVE_ID="${2:?}"; shift 2
            ;;
        --upgrade-version)
            UPGRADE_VERSION="${2:?}"; shift 2
            ;;
        --api-metrics-url)
            API_METRICS_URL="${2:?}"; shift 2
            ;;
        --frame-engine-metrics-url)
            FRAME_ENGINE_METRICS_URL="${2:?}"; shift 2
            ;;
        --metrics-max-project-labels)
            METRICS_MAX_PROJECT_LABELS="${2:?}"; shift 2
            ;;
        --decode-fallback-max)
            DECODE_FALLBACK_MAX_PCT="${2:?}"; shift 2
            ;;
        --label-ops-crops)
            LABEL_OPS_CROPS="${2:?}"; shift 2
            ;;
        --loop-min-root-size)
            LOOP_MIN_ROOT_SIZE="${2:?}"; shift 2
            ;;
        --with-library)
            WITH_LIBRARY=1; shift
            ;;
        --exclude-class)
            EXCLUDE_CLASS="${2:?}"; shift 2
            ;;
        --layout)
            LAYOUT="${2:?}"; shift 2
            ;;
        --no-layout-supervision)
            LAYOUT_SUPERVISION=0; shift
            ;;
        --upgrade-from)
            UPGRADE_FROM="${2:?}"; shift 2
            ;;
        --prepare-only)
            PREPARE_ONLY=1; shift
            ;;
        --old-install-args)
            OLD_INSTALL_ARGS="${2:?}"; shift 2
            ;;
        --video-dir)
            VIDEO_DIR="${2:?}"; shift 2
            ;;
        --strict)
            STRICT=1; shift
            ;;
        --report)
            REPORT="${2:?}"; shift 2
            ;;
        --workdir)
            WORKDIR="${2:?}"; shift 2
            ;;
        --list)
            for e in "${PHASES[@]}"; do echo "${e%%:*}"; done
            exit 0
            ;;
        -h | --help)
            usage; exit 0
            ;;
        *) die_usage "unknown option: $1" ;;
    esac
done

case "$LAYOUT" in '' | home | scale) ;; *) die_usage "--layout must be home or scale" ;; esac
((LAYOUT_SUPERVISION)) || [[ "$LAYOUT" == home ]] || die_usage "--no-layout-supervision needs --layout home"
[[ -z "$UPGRADE_FROM" || "$UPGRADE_FROM" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || die_usage "--upgrade-from must look like v0.7.0"
((PREPARE_ONLY == 0)) || [[ -n "$UPGRADE_FROM" ]] || die_usage "--prepare-only needs --upgrade-from"
command -v curl > /dev/null || die_usage "curl is required"
command -v jq > /dev/null || die_usage "jq is required"
[[ "$SLUG" =~ ^[a-z0-9][a-z0-9-]{1,40}$ ]] || die_usage "--project must match [a-z0-9][a-z0-9-]{1,40}"
[[ -z "$VLM_LIVE_ID" || -n "$INSTALL_DIR" ]] || die_usage "--vlm-live needs --install-dir (it runs the CLI's vlm use)"
[[ -z "$EXCLUDE_CLASS" ]] || ((WITH_LIBRARY)) || die_usage "--exclude-class needs --with-library"
if ((KEEP_DATA)); then
    [[ -n "$ONLY" ]] || die_usage "--keep-data needs --only: the full run ends with the teardown"
    case ",${ONLY}," in *,teardown,* | *,model_delete,*) die_usage "--keep-data cannot run teardown or model_delete" ;; esac
fi
BASE_URL="${BASE_URL%/}"
((PREPARE_ONLY)) || [[ -n "${OP_API_KEY:-}" ]] || die_usage "no API key: pass --api-key or set OP_API_KEY"
if [[ "$BASE_URL" == http://* && "${ALLOW_INSECURE_HTTP:-0}" != 1 ]]; then
    _host="${BASE_URL#http://}"
    _host="${_host%%[/:]*}"
    case "$_host" in
        localhost | 127.* | \[::1\]) ;;
        *) die_usage "refusing to send the API key over plain http to ${_host}: use https, or pass --allow-insecure-http" ;;
    esac
fi
for list in "$ONLY" "$SKIP"; do
    IFS=',' read -ra _names <<< "$list"
    for n in "${_names[@]}"; do
        [[ -z "$n" ]] && continue
        found=0
        for e in "${PHASES[@]}"; do [[ "${e%%:*}" == "$n" ]] && found=1; done
        ((found)) || die_usage "unknown phase: $n (see --list)"
    done
done

if [[ -z "$WORKDIR" ]]; then WORKDIR="$(mktemp -d)"; fi
# The state files (cleaned, extra_projects, promoted_models, ...) are one run's record: a leftover `cleaned` makes
# the teardown return at once, so a reused directory would silently skip this run's deletes.
if [[ -n "$(ls -A "$WORKDIR/state" 2> /dev/null)" ]]; then
    die_usage "--workdir $WORKDIR already holds state of an earlier run (its 'cleaned' flag would make the teardown skip this run's deletes): use a new directory"
fi
# curl reads the header from a private file (`-H @file`), so the key is never on a command line, and the
# file is removed by the exit handler of acceptance_lib.sh.
# --prepare-only has no stack yet and so no key (checked above), and no phase that sends a request.
if ((! PREPARE_ONLY)); then
    AUTH_HEADER_FILE="$(mktemp)"
    printf 'Authorization: Bearer %s\n' "$OP_API_KEY" > "$AUTH_HEADER_FILE"
    export AUTH_HEADER_FILE
fi
mkdir -p "$WORKDIR/state" || die_usage "cannot create $WORKDIR"
PHASES_JSONL="$WORKDIR/phases.jsonl"
: > "$PHASES_JSONL"
STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
START_EPOCH="$(date +%s)"
read -r -a INSTALLER_ARGS_ARR <<< "${INSTALLER_ARGS}"
# --layout goes to the installer phases only: the upgrade must derive its own layout
LAYOUT_ARGS_ARR=()
[[ -z "$LAYOUT" ]] || LAYOUT_ARGS_ARR=(--layout "$LAYOUT")
((NO_INSTALLER_PHASES)) && SKIP="${SKIP:+${SKIP},}installer_rerun,installer_repair,installer_upgrade,installer_uninstall"
PROJECT_API="${API_PREFIX}/projects/${SLUG}"

_ACC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/release/acceptance_lib.sh
source "${_ACC_DIR}/acceptance_lib.sh"
# shellcheck source=scripts/release/acceptance_phases.sh
source "${_ACC_DIR}/acceptance_phases.sh"
# shellcheck source=scripts/release/acceptance_phases_review.sh
source "${_ACC_DIR}/acceptance_phases_review.sh"
# shellcheck source=scripts/release/acceptance_phases_import.sh
source "${_ACC_DIR}/acceptance_phases_import.sh"
# shellcheck source=scripts/release/acceptance_phases_reload.sh
source "${_ACC_DIR}/acceptance_phases_reload.sh"
# shellcheck source=scripts/release/acceptance_phases_vlm.sh
source "${_ACC_DIR}/acceptance_phases_vlm.sh"
# shellcheck source=scripts/release/acceptance_phases_library.sh
source "${_ACC_DIR}/acceptance_phases_library.sh"
# shellcheck source=scripts/release/acceptance_phases_layout.sh
source "${_ACC_DIR}/acceptance_phases_layout.sh"
# shellcheck source=scripts/release/acceptance_phases_upgrade.sh
source "${_ACC_DIR}/acceptance_phases_upgrade.sh"
# shellcheck source=scripts/release/acceptance_phases_models.sh
source "${_ACC_DIR}/acceptance_phases_models.sh"

if ((PREPARE_ONLY)); then
    prepare_old_install
    exit $?
fi

# ===========================================================================
# runner
# ===========================================================================
record() { # record NAME REQUIRED STATUS SECONDS MESSAGE
    local evjson
    evjson="$(jq -Rsc 'split("\n") | map(select(length > 0))' < "$EV_FILE" 2> /dev/null || echo '[]')"
    jq -nc --arg n "$1" --argjson r "$2" --arg s "$3" --argjson t "$4" --arg m "$5" --argjson e "$evjson" \
        '{name:$n, required:($r == 1), status:$s, seconds:$t, message:$m, evidence:$e}' >> "$PHASES_JSONL"
}

n_pass=0 n_fail=0 n_skip=0 req_failed=0
STOPPED="" # why the run ended early: every later phase is recorded as skipped with it
for entry in "${PHASES[@]}"; do
    name="${entry%%:*}"
    required="${entry##*:}"
    EV_FILE="$WORKDIR/ev.${name}"
    : > "$EV_FILE"
    rm -f "${EV_FILE}.failed"
    if [[ -n "$STOPPED" ]]; then
        echo "SKIP: ${STOPPED}" > "$EV_FILE"
        record "$name" "$required" skip 0 "$STOPPED"
        n_skip=$((n_skip + 1))
        continue
    fi
    if ! is_selected "$name"; then
        echo "SKIP: not selected" > "$EV_FILE"
        record "$name" "$required" skip 0 "not selected (--only)"
        n_skip=$((n_skip + 1))
        continue
    fi
    if is_skipped "$name"; then
        echo "SKIP: --skip" > "$EV_FILE"
        record "$name" "$required" skip 0 "skipped by --skip"
        n_skip=$((n_skip + 1))
        continue
    fi
    [[ -n "$ONLY" ]] && required=1
    [[ "$name" == ingest_folder && -n "$SOURCE_DIR" ]] && required=1
    [[ "$name" == library_ingest || "$name" == send_to_project ]] && ((WITH_LIBRARY)) && required=1
    [[ "$name" == exclusion_rule && -n "$EXCLUDE_CLASS" ]] && required=1
    [[ "$name" == layout && -n "$LAYOUT" ]] && required=1
    [[ "$name" == upgrade_* && -n "$UPGRADE_FROM" ]] && required=1
    [[ "$name" == video ]] && video_required && required=1
    [[ "$name" == vlm_live && -n "$VLM_LIVE_ID" ]] && required=1
    t0=$(date +%s.%N)
    # background + wait so a signal interrupts a long poll and the trap runs at once
    ("ph_${name}") >> "$WORKDIR/phase.${name}.out" 2>&1 &
    CHILD=$!
    wait "$CHILD"
    rc=$?
    CHILD=""
    secs="$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN { printf "%.2f", b - a }')"
    # a `fail` that ran in a subshell of the phase still fails it (see fail in acceptance_lib.sh)
    if [[ -e "${EV_FILE}.failed" && "$rc" == 0 ]]; then rc=1; fi
    if [[ -e "${EV_FILE}.failed" ]]; then
        last="$(grep -m1 '^FAIL: ' "$EV_FILE" | sed 's/^FAIL: //')"
    else
        last="$(tail -n 1 "$EV_FILE" 2> /dev/null | sed 's/^\(FAIL\|SKIP\): //')"
    fi
    case "$rc" in
        0)
            status=pass
            n_pass=$((n_pass + 1))
            last="ok"
            ;;
        77)
            status=skip
            n_skip=$((n_skip + 1))
            ;;
        *)
            status=fail
            n_fail=$((n_fail + 1))
            if ((required == 1 || STRICT == 1)); then req_failed=$((req_failed + 1)); fi
            [[ -s "$WORKDIR/phase.${name}.out" ]] && ev "output: $(tail -c 300 "$WORKDIR/phase.${name}.out" | tr '\n' ' ')"
            ;;
    esac
    record "$name" "$required" "$status" "$secs" "$last"
    printf '%-4s %-18s %6ss  %s\n' "$(echo "$status" | tr '[:lower:]' '[:upper:]')" "$name" "$secs" "$last"
    # An upgrade of an install the seed did not finish proves nothing, and takes hours to say so.
    if [[ "$name" == upgrade_seed && "$status" == fail && -n "$UPGRADE_FROM" ]]; then
        STOPPED="not run: upgrade_seed failed: ${last}"
        echo "acceptance_run.sh: the run ends here: ${STOPPED}" >&2
    fi
    # The same for an upgrade that did not go through; one that did and then failed a check goes on.
    if [[ "$name" == upgrade_layout && "$status" == fail && "$(st_get upgrade_done)" != 1 ]]; then
        STOPPED="not run: the upgrade failed: ${last}"
        echo "acceptance_run.sh: the run ends here: ${STOPPED}" >&2
    fi
done

# the trap deletes anything teardown did not (and is idempotent)
cleanup_resources || true

FINISHED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
EXIT_CODE=0
((req_failed > 0)) && EXIT_CODE=1
mkdir -p "$(dirname "$REPORT")"
jq -s --argjson sv "$SCHEMA_VERSION" --arg base "$BASE_URL" --arg proj "$SLUG" --arg cp "$PROJECT_NAME" \
    --arg s "$STARTED_AT" --arg f "$FINISHED_AT" --argjson secs "$(($(date +%s) - START_EPOCH))" \
    --argjson p "$n_pass" --argjson fl "$n_fail" --argjson sk "$n_skip" --argjson rf "$req_failed" \
    --argjson ec "$EXIT_CODE" --argjson cleaned "$([[ "$(st_get cleaned)" == 1 ]] && echo 1 || echo 0)" --arg ver "$(cat "$WORKDIR/state/version" 2> /dev/null || true)" \
    '{schema_version:$sv, base_url:$base, project:$proj, compose_project:$cp, started_at:$s, finished_at:$f,
      total_seconds:$secs, cleanup_complete:($cleaned == 1), exit_code:$ec,
      summary:{passed:$p, failed:$fl, skipped:$sk, required_failed:$rf}, phases:.}' \
    "$PHASES_JSONL" > "$REPORT" || {
        echo "acceptance_run.sh: cannot write report ${REPORT}" >&2
        EXIT_CODE=1
    }

echo
echo "acceptance: ${n_pass} passed, ${n_fail} failed (${req_failed} gating), ${n_skip} skipped; report: ${REPORT}"
((EXIT_CODE == 0)) && echo "RESULT: PASS" || echo "RESULT: FAIL"
exit "$EXIT_CODE"
