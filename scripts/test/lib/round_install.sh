# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# Phase 3 of scripts/test/round.sh: the installs (plan 20 section 5.2). Two installs of the merged tree on their
# own compose projects and port blocks (the installer's --port-base shifts the 46xx block and puts Cropwright at
# base + 584, see `setup-openprocessor.sh --help`): op-r3-v070, the 0.7.0 release prepared for the upgrade run, and
# op-r3-inst, a fresh install of the round's own images from a release bundle built from the tree. The tiers
# that need them run in the order the plan names; the owner key the acceptance run needs is the input OP_API_KEY.

V070_BASE=4900
INST_BASE=4700
V070_URL=http://127.0.0.1:$((V070_BASE + 3))
INST_URL=http://127.0.0.1:$((INST_BASE + 3))
INST_CW_URL=https://localhost:$((INST_BASE + 584))
INST_DIR() { printf '%s/inst/%s' "$OUT" "$1"; }

_coco_sample() {
    step_sh coco-sample 1800 '[[ -d data/samples/coco_va ]] || python3 scripts/datasets/fetch_coco_subset.py --out data/samples/coco_va'
}

# The release assets of the tree (the installer, the manifest, SHA256SUMS), unpinned because the images are the
# round's local tags (scripts/release/build_deploy_bundle.sh, ALLOW_UNPINNED_LOCK for local proof builds).
_release_bundle() {
    stepn bundle 900 env ALLOW_UNPINNED_LOCK=1 scripts/release/build_deploy_bundle.sh "v$(< "$ROOT/VERSION")" . "$OUT/release"
}

_installer_args() {
    printf -- '--release-dir %s --version v%s --image-tag %s' "$OUT/release" "$(< "$ROOT/VERSION")" "$ROUND_IMAGE_TAG"
}

_setup_v070() {
    stepn prepare 3600 scripts/release/acceptance_run.sh --upgrade-from v0.7.0 --prepare-only \
        --install-dir "$(INST_DIR v070)" --project-name op-r3-v070 --models-dir "$(INST_DIR v070)/models" \
        --old-install-args "--port-base $V070_BASE" --base-url "$V070_URL" --project r3-up \
        --images-dir data/samples/coco_va --report "$OUT/acceptance-v070-prepare.json"
}

_setup_fresh() {
    stepn install 5400 "$OUT/release/setup-openprocessor.sh" --unattended --dir "$(INST_DIR fresh)" --project op-r3-inst \
        --port-base "$INST_BASE" --executor rust --release-dir "$OUT/release" --version "v$(< "$ROOT/VERSION")" \
        --image-tag "$ROUND_IMAGE_TAG"
}

tier_py_differential() {
    local junit
    junit="$OUT/$(tier_get py-differential junit)"
    step collect-ids 3600 env "GATE_PYTHON=$PY" scripts/dev/gate_collect_ids.sh py-differential "$OUT" tests/differential/test_stacks.py -m "$(tier_get py-differential select)"
    step pytest 7200 env "OP_DIFF_REFERENCE_URL=$V070_URL" "OP_DIFF_CANDIDATE_URL=$INST_URL" \
        "$PY" -m pytest tests/differential/test_stacks.py -q --no-cov -rs -p no:cacheprovider \
        -m "$(tier_get py-differential select)" --junitxml="$junit"
}

# The scripted acceptance run, every phase required (--strict: an optional phase that fails fails the run).
tier_acceptance() {
    stepn acceptance 14400 scripts/release/acceptance_run.sh --strict --base-url "$INST_URL" --project-name op-r3-inst \
        --install-dir "$(INST_DIR fresh)" --models-dir "$(INST_DIR fresh)/models" --project acc-r3 \
        --images-dir data/samples/coco_va --report "$OUT/acceptance.json"
    junit_steps
}

# The upgrade of the prepared 0.7.0 install to the round's build, then the same run.
tier_acceptance_upgrade() {
    stepn acceptance 14400 scripts/release/acceptance_run.sh --strict --upgrade-from v0.7.0 --base-url "$V070_URL" \
        --project-name op-r3-v070 --install-dir "$(INST_DIR v070)" --models-dir "$(INST_DIR v070)/models" \
        --project acc-r3-up --images-dir data/samples/coco_va --installer-args "$(_installer_args)" \
        --report "$OUT/acceptance-upgrade.json"
    junit_steps
}

# The installer again on the fresh install with the TensorRT executor (engines built on the card), then health.
tier_install_trt() {
    stepn reinstall 14400 "$OUT/release/setup-openprocessor.sh" --unattended --dir "$(INST_DIR fresh)" --project op-r3-inst \
        --port-base "$INST_BASE" --executor tensorrt --release-dir "$OUT/release" --version "v$(< "$ROOT/VERSION")" \
        --image-tag "$ROUND_IMAGE_TAG"
    stepn health 900 curl -fsS --max-time 60 --retry 10 --retry-delay 30 --retry-connrefused "$INST_URL/health"
    junit_steps
}

# The browser tiers against the fresh install's Cropwright, with the e2e venv scripts/run-e2e.mjs makes.
_fe_live() {
    local expr=$1 junit=$2
    shift 2
    CUR_DIR="$ROOT/frontend"
    step pytest 7200 env "OP_CROPWRIGHT_LIVE_URL=$INST_CW_URL" "OP_BASE_URL=$INST_URL" \
        e2e/.venv/bin/pytest -c e2e/pytest.ini "$@" -m "$expr" -p no:cacheprovider -rs --junitxml="$OUT/$junit"
}

tier_fe_live() { _fe_live "$(tier_get fe-live select)" "$(tier_get fe-live junit)" e2e/live; }
# the passkey tier has its own row of the accounts kit (fe-passkeys)
tier_fe_live_writes() {
    _fe_live "$(tier_get fe-live-writes select)" "$(tier_get fe-live-writes junit)" e2e/live \
        --ignore=e2e/live/test_passkeys_live.py
}

# Chromium's virtual authenticator needs https; the kit makes the people the passkey test signs in as (row
# bootstrap) and runs frontend/e2e/live/test_passkeys_live.py, whose JUnit file PYTEST_ADDOPTS asks for.
tier_fe_passkeys() {
    step accounts-kit 3600 env "PYTEST_ADDOPTS=--junitxml=$OUT/$(tier_get fe-passkeys junit)" "$PY" scripts/bench/accounts_eval.py \
        --work "$OUT/accounts" --compose-project op-r3-inst --install-dir "$(INST_DIR fresh)" \
        --app-url "$INST_CW_URL" --origin "$INST_CW_URL" --row bootstrap --row passkeys
}

# Two stages with the coordinator between them: prepare writes one contact sheet per cluster; a hosted model reads
# each sheet and writes <run>/verdicts/<sheet>.json (the stand-in for the person); apply clicks the verdicts and
# trains (frontend/e2e/live/test_ui_label_train.py). `--ui-stage prepare|apply` runs one; a full run prepares and
# leaves the tier NOT RUN until apply has run.
tier_fe_ui_acceptance() {
    local run="$OUT/ui-acceptance" junit
    junit=$(tier_get fe-ui-acceptance junit)
    CUR_DIR="$ROOT/frontend"
    if [[ $DRY == 1 || $UI_STAGE != apply ]]; then
        step prepare 7200 env "OP_CROPWRIGHT_LIVE_URL=$INST_CW_URL" "OP_BASE_URL=$INST_URL" OP_UI_ACCEPTANCE_STAGE=prepare \
            OP_UI_ACCEPTANCE_RUN=r3 "OP_UI_ACCEPTANCE_DIR=$run" "OP_UI_ACCEPTANCE_DATA_ROOT=${OP_UI_ACCEPTANCE_DATA_ROOT:-}" \
            e2e/.venv/bin/pytest -c e2e/pytest.ini e2e/live/test_ui_label_train.py -m ui_acceptance -p no:cacheprovider -rs \
            --junitxml="$OUT/fe-ui-acceptance.prepare.xml"
    fi
    if [[ $DRY == 1 || $UI_STAGE == apply ]]; then
        step apply 7200 env "OP_CROPWRIGHT_LIVE_URL=$INST_CW_URL" "OP_BASE_URL=$INST_URL" OP_UI_ACCEPTANCE_STAGE=apply \
            OP_UI_ACCEPTANCE_RUN=r3 "OP_UI_ACCEPTANCE_DIR=$run" \
            e2e/.venv/bin/pytest -c e2e/pytest.ini e2e/live/test_ui_label_train.py -m ui_acceptance -p no:cacheprovider -rs \
            --junitxml="$OUT/fe-ui-acceptance.apply.xml"
        if [[ $DRY != 1 ]]; then
            "$PY" "$ROOT/scripts/test/lib/round_junit.py" --out "$OUT/$junit" --suite fe-ui-acceptance \
                --merge "$OUT/fe-ui-acceptance.prepare.xml" "$OUT/fe-ui-acceptance.apply.xml"
        fi
    elif [[ $DRY != 1 ]]; then
        echo "pending: the verdicts of the sheets in $run/pending are written by the coordinator; then run --only fe-ui-acceptance --ui-stage apply --out $OUT" >> "$OUT/$CUR_TIER.log"
        TIER_RC=4
    fi
}

_inst_stage_prepare() {
    _coco_sample
    _release_bundle
}

_inst_stage_down() {
    local name
    for name in v070 fresh; do
        stepn "down-$name" 900 "$(INST_DIR "$name")/openprocessor" stop
        mark_down "op-r3-$name"
    done
}

track_inst() {
    local any=0 t
    for t in py-differential acceptance acceptance-upgrade install-trt fe-live fe-live-writes fe-passkeys fe-ui-acceptance; do
        tier_selected "$t" && any=1
    done
    ((any == 1)) || return 0
    stage_run installs-prepare _inst_stage_prepare
    stage_run installs-v070 _setup_v070 op-r3-v070
    stage_run installs-fresh _setup_fresh op-r3-inst
    tier_run py-differential
    tier_run acceptance
    tier_run fe-live
    tier_run fe-live-writes
    tier_run fe-passkeys
    tier_run fe-ui-acceptance
    tier_run acceptance-upgrade
    tier_run install-trt
    stage_run installs-down _inst_stage_down
}
