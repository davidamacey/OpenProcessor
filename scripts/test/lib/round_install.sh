# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# Phase 3 of scripts/test/round.sh: the installs (plan 20 section 5.2, plan 32 section 5.4). Three installs on their
# own compose projects and port blocks (the installer's --port-base shifts the 46xx block and puts Cropwright at
# base + 584, see `setup-openprocessor.sh --help`), each on its own track: op-r3-v070, the 0.7.0 release restored or
# installed for the upgrade run (OP_ROUND_UPGRADE_CARD); op-r3-inst, a fresh install of the round's own images from a release bundle
# built from the tree (GPU 2); and op-r3-small, the same fresh install left to pick its footprint on the 12 GB card
# (GPU 1). Each install gets an owner key made through its own CLI and routes (keys/<project>/, round_owner_key.py),
# never taken from the inputs file. Every card size is proven twice, fresh and upgraded (tier_card_cell and the small
# install): the installer's own re-run changes footprint, profile or card, then every model loads and answers
# (acceptance phase models_work) and the engine holds a memory bar.

# The port blocks are chosen by the preflight among free ones and kept in <out>/.bases (round_preflight.sh); these are the
# values of a plan that touches nothing.
V070_BASE=${V070_BASE:-4900}
INST_BASE=${INST_BASE:-4700}
SMALL_BASE=${SMALL_BASE:-5100}
v070_url() { printf 'http://127.0.0.1:%s' "$((V070_BASE + 3))"; }
inst_url() { printf 'http://127.0.0.1:%s' "$((INST_BASE + 3))"; }
small_url() { printf 'http://127.0.0.1:%s' "$((SMALL_BASE + 3))"; }
inst_cw_url() { printf 'https://localhost:%s' "$((INST_BASE + 584))"; }
INST_DIR() { printf '%s/inst/%s' "$OUT" "$1"; }
# The fresh install's Cropwright speaks https with a certificate signed by the install's own authority, whose public
# certificate is secrets/tls-ca/ca.pem (INSTALLATION.md; scripts/lib/setup_access.sh provision_lan_tls). The browser tiers
# trust it as a device would: Python's ssl reads SSL_CERT_FILE, the Node driver of Playwright reads NODE_EXTRA_CA_CERTS.
inst_ca() { printf '%s/secrets/tls-ca/ca.pem' "$(INST_DIR fresh)"; }
inst_ca_env() { printf '%s\n' "SSL_CERT_FILE=$(inst_ca)" "NODE_EXTRA_CA_CERTS=$(inst_ca)"; }
# Where the 0.7.0 install, the fresh one and the small one put the engine: round.sh's UPGRADE_CARD (GPU 2 unless told),
# GPU 2 and the 12 GB GPU 1 (plan 20 section 5.2), by --gpu-plan (setup-openprocessor.sh --help; the installer places
# the services itself without it).
V070_GPU=${UPGRADE_CARD:-2}
INST_GPU=2
SMALL_GPU=1
# No catalog VLM fits a 12 GB card next to the frame engine (the installer refuses the tier there and names
# --vlm-remote), so the small install has no vlm tier, and its acceptance run labels without one.
SMALL_TIERS=core,cropwright,render,curation,trainer
SMALL_GPU_PLAN="engine=$SMALL_GPU,trainer=$SMALL_GPU"
# The fresh install holds the library and the projects side (INSTALLATION.md "Library, projects, or both"): the acceptance
# run, the label-and-train walk (fe-ui-acceptance) and the workspace screens of fe-live need a workspace, a VLM and the
# trainer, and a library-only install refuses a workspace (409 project_tiers_off). The example-wheel tier's second
# installer run then adds the segmenter to an install that holds data. Every service of the install sits on its card.
INST_TIERS=core,cropwright,render,curation,vlm,trainer
INST_GPU_PLAN="engine=$INST_GPU,segmenter=$INST_GPU,vlm=$INST_GPU,trainer=$INST_GPU"

# The installs run the round's own images, which carry the namespace op-local: in tag mode the installer asks for
# OP_IMAGE_REPO/<image>:<tag> and OP_IMAGE_REPO defaults to the published namespace (setup-openprocessor.sh, apply_image_pins).
LOCAL_REPO=op-local

# The public data the browser tiers read (stage installs-fresh-seed, _seed_fresh): the acceptance run deletes what it
# made, so without a seed fe-live and fe-live-writes would open an install that holds nothing. The round copies public
# files (COCO photos of data/samples/coco_va, a clip of the video engine's own test fixtures and, with the optional
# input OP_R3_SEED_FACES, the public-domain photos of one person of the Wikimedia Commons face set; never a private
# set) into <out>/seed-source, which the fresh install mounts as an extra source root (alias `seed`, /data/seed inside
# the services; INSTALLATION.md "More than one source root") on every installer run (round_seed.py folder).
SEED_LIBRARY=r3-lib
SEED_WORKSPACE=r3-ws
SEED_CLIP=engine/video_engine/tests/fixtures/video/lead_video_audio.mp4
seed_root() { printf '%s/seed-source' "$OUT"; }
# The phases of the acceptance run that fill the seed workspace: photos through a library, regions, clusters, labels
# of the VLM, near duplicates, an export, a dataset import and a combine job. No training and no teardown.
SEED_PHASES=project_create,library_ingest,exclusion_rule,send_to_project,detect_embed,cluster,vlm_label,confirm_labels,near_dup,holdout,export,dataset_import,combine

# The published model files never change, so every install of every round reads one copy: the optional input
# OP_R3_MODEL_STORE names it (often on a network disk) and each install is given it as its read-only model store
# (--model-store), a --true-fresh round's too. The 0.7.0 install gets none, on purpose: the upgrade must prove that its
# ./pytorch_models moves to ./cache (acceptance_phases_upgrade.sh).
# _model_folder_args: the installer's option for it, one word per line.
_model_folder_args() {
    local store
    store=$(input_value OP_R3_MODEL_STORE)
    [[ -z $store ]] || printf '%s\n' --model-store "$store"
}

# The converted models and engines come from the engine store too (lib/engine_store.sh, input OP_TRT_TEST_MODELS), so an
# installer run converts and builds only what the store lacks, and that is saved for the next run.
# A round with --true-fresh (ROUND_TRUE_FRESH) uses and saves none of it: every conversion and engine build is made again.
_engine_store() { [[ -n ${ROUND_TRUE_FRESH:-} ]] || input_value OP_TRT_TEST_MODELS; }

# _engines_step seed DIR GPU TIERS [LEFT_OUT] | save DIR: the step before and after an installer run of the install in
# DIR; an install that runs the installer again has the step again, since `--prune` took the engines of other batch sizes
# away. LEFT_OUT names the models the install makes itself, with a | between two.
_engines_step() {
    local store lib='source scripts/test/lib/engine_store.sh'
    store=$(_engine_store)
    [[ -n $store ]] || return 0
    if [[ $1 == save ]]; then
        step_sh engines-save 1800 "$lib && engine_store_save $(_words "$store" "$2/models" "$CUR_TIER")"
        return 0
    fi
    step_sh engines-seed 1800 "$lib && names=\$(engine_store_models $(_words "$4")) && mapfile -t names < <(grep -vxE $(_words -- "${5:-none}")<<< \"\$names\") && engine_store_seed $(_words \
        "$store" "$2/models" "$3")\"\${names[@]}\" && echo $(_words "seeded for $CUR_TIER")"
}

# _seed_faces_args: the face set the seed folder takes its person from, as words, one per line (none when unset:
# the library then has no person and the check says so).
_seed_faces_args() {
    local faces
    faces=$(input_value OP_R3_SEED_FACES)
    [[ -z $faces ]] || printf '%s\n' --faces "$faces"
}

# _fresh_args: what every installer run of the fresh install carries besides its own options, one word per line.
_fresh_args() {
    _model_folder_args
    printf '%s\n' --extra-source-root "seed=$(seed_root)"
}

# needs_install NAME: does a selected tier need that install?
needs_install() {
    local tier
    while IFS= read -r tier; do
        tier_selected "$tier" && return 0
    done < <(tiers_where needs "install:$1")
    return 1
}

# install_alive PROJECT URL: a resumed stage keeps an install that is up and answers (a second `--prepare-only` needs an
# empty folder and a second install would stop the first).
install_alive() {
    [[ $DRY == 1 ]] && return 1
    [[ -e $OUT/.up/$1 ]] && curl -fsS --max-time 20 "$2/ready" > /dev/null 2>&1
}

# install_url NAME: the API address of one of the round's installs.
install_url() {
    case "$1" in
        op-r3-inst) inst_url ;;
        op-r3-v070) v070_url ;;
        op-r3-small) small_url ;;
        *) return 1 ;;
    esac
}

# install_ready NAME: the install's API answers /ready, with curl's own retries (INSTALL_READY_RETRIES, about 2 min).
# The tiers of the inst track share one install, so a tier that leaves it down would otherwise hand every later tier
# connection resets and 502s (RR11: the acceptance run left op-r3-inst down; the seed and four browser tiers failed).
install_ready() {
    local url
    url=$(install_url "$1") || return 0
    curl -fsS --max-time 20 --retry "${INSTALL_READY_RETRIES:-6}" --retry-delay 20 --retry-connrefused \
        --retry-all-errors "$url/ready" > /dev/null 2>&1
}

# install_down_reason NAME: why a tier or stage that needs the install is not run.
install_down_reason() {
    printf 'install:%s does not answer %s/ready after %s: that step left it down (see %s.log); nothing that needs it runs' \
        "$1" "$(install_url "$1")" "${LAST_TIER:-the install}" "${LAST_TIER:-installs-fresh}"
}

_inst_down_text() {
    printf '[[ -d %q ]] || exit 0; cd %q; docker compose -p %s down -v --remove-orphans' "$2" "$2" "$1"
}

# The release assets of the tree (the installer, the manifest, SHA256SUMS), unpinned because the images are the
# round's local tags (scripts/release/build_deploy_bundle.sh, ALLOW_UNPINNED_LOCK for local proof builds). Built once.
_release_bundle() {
    step_sh bundle 900 "[[ -e '$OUT/release/SHA256SUMS' ]] || ALLOW_UNPINNED_LOCK=1 scripts/release/build_deploy_bundle.sh v$(< "$ROOT/VERSION") . '$OUT/release'"
}

# _installer_args GPU: the round's bundle for the upgrade of an install whose services all sit on card GPU. The upgrade
# is the 24 GB class cell, so its profile is named: a 48 GB card would otherwise plan `full` for an install that has
# recorded none. The segmenter's card is named without that tier: the media workers follow it, and the installer would
# choose it by the memory other programs leave free, so two runs of the same arguments could differ.
_installer_args() {
    printf -- '--release-dir %s --version v%s --image-tag %s --profile standard --gpu-plan engine=%s,segmenter=%s,vlm=%s,trainer=%s' "$OUT/release" \
        "$(< "$ROOT/VERSION")" "$ROUND_IMAGE_TAG" "$1" "$1" "$1" "$1"
}

# _words WORD...: the words quoted for a step's script text.
_words() { printf '%q ' "$@"; }

# A call of a function of lib/v070_snapshot.sh as a step's script text (no `set -e`: its exit 3 is an answer).
_v070_call() { printf 'source scripts/test/lib/v070_snapshot.sh && %s' "$(_words "$@")"; }

# The 0.7.0 installer's own --gpu-plan key of the engine is `triton`: it refuses any newer name.
_v070_old_args() {
    printf -- '--footprint standard --profile standard --tiers core,cropwright,curation,vlm,trainer --port-base %s --gpu-plan triton=%s,vlm=%s,trainer=%s' \
        "$V070_BASE" "$V070_GPU" "$V070_GPU" "$V070_GPU"
}

# How this invocation came by the 0.7.0 install: installed, restored, adopted, kept (it was up already) or failed. Only an
# install that was made or adopted here is saved: a failed one is not an install, and a kept one may be upgraded by now.
V070_FROM=kept

_setup_v070() {
    local store
    register_down inst-op-r3-v070 "$(_inst_down_text op-r3-v070 "$(INST_DIR v070)")"
    # where the install came from and the card it was made on; never $OUT/v070/key, the snapshot's API key
    register_evidence inst-op-r3-v070 "for f in $(_words "$OUT/v070/from" "$(INST_DIR v070)/.install/round-card"); do
    [[ ! -f \$f ]] || cp -- \"\$f\" \"\$EVIDENCE_DIR/\"
done"
    V070_FROM=kept
    if install_alive op-r3-v070 "$(v070_url)"; then
        echo "op-r3-v070 is up already: kept" >> "$OUT/$CUR_TIER.log"
        return 0
    fi
    V070_FROM=failed
    store=$(input_value OP_R3_V070_SNAPSHOT)
    if [[ -n $store ]]; then
        step_sh restore 5400 "$(_v070_call v070_fill "$store" "$OUT/v070" "$(INST_DIR v070)" "$(keys_dir op-r3-v070)" \
            op-r3-v070 "$(round_image postgres)" "$(v070_url)" "$V070_GPU" "$V070_BASE" "$(_v070_old_args)" "${ROUND_SNAPSHOT_FROM:-}")"
        [[ $DRY == 1 ]] || ((LAST_RC == 0)) || return 0
        if [[ $DRY != 1 && -s $OUT/v070/from ]]; then
            V070_FROM=$(< "$OUT/v070/from")
            return 0
        fi
    fi
    # These arguments go to the 0.7.0 installer, which names the inference GPU `triton`; 0.8.0 calls it `engine`.
    # Its standard footprint (what its auto picks here) with the standard GPU profile: 0.7.0's tiny and small
    # cannot start (docker-compose.home.yml caps api-py below the base file's 2g reservation, which Docker
    # refuses) and tiny's micro TensorRT target builds engines with opt batch above max batch.
    # Standard builds every model's engines with 0.7.0's own export toolchain: RR3 was still on the PE group at
    # 1 h on a shared card, so the bound is 3 h (an interrupted install resumes where it stopped).
    # The round exports OP_SECRETS_DIR (the main checkout's secrets, for the harness stacks); 0.7.0's installer and CLI
    # pass the shell's value to compose, so the install would mount the checkout's secrets instead of its own (RR4: its
    # compose up failed on the checkout's missing secrets/tls). 0.8.0 drops it itself (setup-openprocessor.sh).
    # The workspace tiers with a VLM and the trainer: the upgrade keeps an install's tiers, and the acceptance run after it
    # labels with the VLM and trains (vlm_label, train, promote). Every service on the 0.7.0 card, before and after the upgrade.
    # The 0.7.0 installer leaves VLM_REASONING_PARSER unset, and its compose default is a parser the Qwen catalog
    # model cannot load, so that install's VLM never serves. Set empty (documented in its env.template) it does;
    # the upgrade then writes the key from the 0.8.0 catalog.
    stepn prepare 10800 env -u OP_SECRETS_DIR VLM_REASONING_PARSER= scripts/release/acceptance_run.sh --upgrade-from v0.7.0 --prepare-only \
        --install-dir "$(INST_DIR v070)" --project-name op-r3-v070 --models-dir "$(INST_DIR v070)/models" \
        --old-install-args "$(_v070_old_args)" \
        --base-url "$(v070_url)" --project r3-up --images-dir data/samples/coco_va --report "$OUT/acceptance-v070-prepare.json"
    [[ $DRY == 1 ]] || ((LAST_RC == 0)) || return 0
    step_sh card 60 "$(_v070_call v070_record_card "$(INST_DIR v070)" "$V070_GPU")"
    [[ $DRY == 1 ]] || ((LAST_RC == 0)) || return 0
    V070_FROM=installed
}

_setup_fresh() {
    register_down inst-op-r3-inst "$(_inst_down_text op-r3-inst "$(INST_DIR fresh)")"
    # before the install: Docker makes a mount source that is missing as an empty folder of root
    local -a faces=()
    mapfile -t faces < <(_seed_faces_args)
    # a browser tier reads the person of the face set: a seed without it must fail here, not in the browser
    pf_tier_selected_any "${PF_BROWSER_LIVE_TIERS[@]}" && faces+=(--require-faces)
    stepn seed-folder 600 "$PY" scripts/test/lib/round_seed.py folder --out "$(seed_root)" --photos data/samples/coco_va/images --clip "$SEED_CLIP" "${faces[@]}"
    if install_alive op-r3-inst "$(inst_url)"; then
        echo "op-r3-inst is up already: kept" >> "$OUT/$CUR_TIER.log"
        return 0
    fi
    local -a extra=()
    mapfile -t extra < <(_fresh_args)
    _engines_step seed "$(INST_DIR fresh)" "$INST_GPU" "$INST_TIERS"
    # a seeded models/ makes the folder one the installer did not create
    [[ -z $(_engine_store) ]] || extra+=(--force-existing-dir)
    stepn install 10800 env "OP_IMAGE_REPO=$LOCAL_REPO" "$OUT/release/setup-openprocessor.sh" --unattended --dir "$(INST_DIR fresh)" \
        --project op-r3-inst --port-base "$INST_BASE" --executor rust --layout home --footprint small --tiers "$INST_TIERS" \
        "${extra[@]}" --gpu-plan "$INST_GPU_PLAN" --release-dir "$OUT/release" --version "v$(< "$ROOT/VERSION")" --image-tag "$ROUND_IMAGE_TAG"
}

# The owner key of an install, made through its own CLI (`openprocessor user setup-link`) and routes: the files are in
# keys/<project>/ (mode 600): owner.key, owner.email, owner.password (round_owner_key.py).
# A command after the URL runs the CLI under it (`env -u OP_SECRETS_DIR` for 0.7.0, whose CLI hands the shell's value to compose).
_owner_key() {
    local project=$1 dir=$2 url=$3
    shift 3
    stepn key 900 "$PY" scripts/test/lib/round_owner_key.py --base-url "$url" --out-dir "$(keys_dir "$project")" \
        --setup-cmd "$@" "$dir/openprocessor" user setup-link
}

_key_v070() {
    local store
    if [[ $V070_FROM == restored ]]; then
        echo "the restored install has its owner and keys already" >> "$OUT/$CUR_TIER.log"
        return 0
    fi
    _owner_key op-r3-v070 "$(INST_DIR v070)" "$(v070_url)" env -u OP_SECRETS_DIR
    store=$(input_value OP_R3_V070_SNAPSHOT)
    [[ -n $store && ($DRY == 1 || $V070_FROM == installed || $V070_FROM == adopted) ]] || return 0
    [[ $DRY == 1 ]] || ((LAST_RC == 0)) || return 0
    # the key of the snapshot is the one the restore step made (<out>/v070/key), read when the step runs
    step_sh snapshot 5400 "source scripts/test/lib/v070_snapshot.sh && v070_save $(_words "$store")\"\$(< $(_words "$OUT/v070/key"))\" $(_words \
        "$(INST_DIR v070)" "$(keys_dir op-r3-v070)" op-r3-v070 "$(round_image postgres)" "$(v070_url)")"
}

_key_fresh() {
    _owner_key op-r3-inst "$(INST_DIR fresh)" "$(inst_url)"
    if needs_install op-r3-v070; then _fresh_keyset; fi
}

# The key names of the fresh install as it was installed, for the 0.7.0 track's key-set check: the later tiers
# reconfigure this install. Names only (`NAME=`), never a value; an empty list of names is a failure. With them,
# the footprint and layout it was installed in, which name the settings only that shape writes.
_fresh_keyset() {
    local from to names
    from=$(printf '%q' "$(INST_DIR fresh)") to=$(printf '%q' "$OUT/keyset/fresh")
    names=$(printf '%q' 's/^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=.*/\2=/p')
    step_sh keyset 120 "mkdir -p $to/.install && for f in .env .install/managed.env; do [[ ! -f $from/\$f ]] || sed -nE $names $from/\$f > $to/\$f || exit 1; done && { [[ ! -f $from/.install/state.json ]] || jq '{footprint, layout}' $from/.install/state.json > $to/.install/state.json; } && [[ -s $to/.env ]]"
}

_key_small() {
    if [[ $DRY != 1 && ! -e $OUT/.up/op-r3-small ]]; then
        echo "NOT RUN: op-r3-small was not installed" >> "$OUT/$CUR_TIER.log"
        TIER_RC=4
        return 0
    fi
    _owner_key op-r3-small "$(INST_DIR small)" "$(small_url)"
}

# with_key PROJECT CMD...: script text that puts the owner key of the project into OP_API_KEY from its file when the
# step runs, so the key is in no command line, log or plan.
with_key() {
    local project=$1
    shift
    printf 'export OP_API_KEY="$(< %q)"; exec %s' "$(keys_dir "$project")/owner.key" "$(printf '%q ' "$@")"
}

# with_owner PROJECT CMD...: with_key, plus the login of the owner the round made (keys/<project>/owner.email and
# owner.password, round_owner_key.py) for a step that opens pages: a browser cannot send a key, so it signs in as the
# owner (frontend/e2e/fixtures/live_auth.py). The e-mail is read from its file when the step runs and the password
# travels as its path, so neither is in a command line, log or plan.
with_owner() {
    local project=$1 keys
    shift
    keys=$(keys_dir "$project")
    printf 'export OP_LIVE_OWNER_EMAIL="$(< %q)" OP_LIVE_OWNER_PASSWORD_FILE=%q; %s' "$keys/owner.email" "$keys/owner.password" \
        "$(with_key "$project" "$@")"
}

# The acceptance runs ask once a second whether a thing is done; the script's own 5 s is for a person's machine.
export ACC_POLL_S=${ACC_POLL_S:-1}

# The scripted acceptance run, every phase required (--strict: an optional phase that fails fails the run). Its report
# becomes JUnit, one case per phase (round_junit.py --acceptance): a phase that skipped itself is a skipped case, which the
# verdict does not accept. The phases that cannot apply to this install are left out by name, here and nowhere else:
# the three upgrade phases are the other tier's, and the installer phases would re-run, repair and uninstall the install the
# browser tiers use next (the installer itself is exercised by installs-fresh, install-trt and the upgrade tier).
ACCEPTANCE_OMIT_FRESH=upgrade_seed,upgrade_layout,upgrade_carry,installer_rerun,installer_repair,installer_upgrade,installer_uninstall
# _acceptance_omit BASE: BASE, the two ingest routes the run does not take (--with-library puts the photos in through a
# library, and there is no --source-dir) and the phases whose round input is unset (each one's own skip names the option).
_acceptance_omit() {
    local omit="$1,ingest,ingest_folder"
    [[ -n $(input_value OP_R3_VIDEO_DIR) ]] || omit+=",video"
    [[ -n $(input_value OP_R3_VLM_ID) ]] || omit+=",vlm_switch,vlm_live"
    printf '%s' "$omit"
}
_acceptance_flags() {
    printf '%s\n' --with-library --exclude-class person
    [[ -n $(input_value OP_R3_VIDEO_DIR) ]] && printf '%s\n' --video-dir "$(input_value OP_R3_VIDEO_DIR)"
    [[ -n $(input_value OP_R3_VLM_ID) ]] && printf '%s\n' --vlm-switch-id "$(input_value OP_R3_VLM_ID)" --vlm-live "$(input_value OP_R3_VLM_ID)"
    [[ -n $(input_value OP_R3_METRICS_URL) ]] && printf '%s\n' --api-metrics-url "$(input_value OP_R3_METRICS_URL)"
    return 0
}

# _fresh_acceptance PROJECT DIR URL GPU REPORT: the full run against a fresh install of the round's images. A full run
# signs in as the owner too (with_owner): the phase uploaded_detector turns a model off, which a key may not.
_fresh_acceptance() {
    local name=$1 dir=$2 url=$3 gpu=$4 report=$5
    local omit=$ACCEPTANCE_OMIT_FRESH
    local -a flags=()
    mapfile -t flags < <(_acceptance_flags)
    if [[ $name == op-r3-small ]]; then
        # no VLM (SMALL_TIERS), and the inputs of the video, VLM and metrics phases belong to the fresh install
        flags=(--with-library --exclude-class person --skip 'vlm_label,loop')
        omit+=,video,vlm_label,vlm_switch,vlm_live,loop
    elif tier_selected acceptance-small; then
        # kills, refusals, stop order and restarts of the same home container: once a round, on the small install,
        # which no other tier waits for
        flags+=(--no-layout-supervision)
    fi
    step_sh acceptance 14400 "$(with_owner "$name" scripts/release/acceptance_run.sh --strict --no-installer-phases --base-url "$url" \
        --project-name "$name" --install-dir "$dir" --models-dir "$dir/models" --project acc-r3 \
        --images-dir data/samples/coco_va --layout home --train-gpu "$gpu" "${flags[@]}" --report "$report")"
    _acceptance_junit "$report" "$(_acceptance_omit "$omit")"
}

tier_acceptance() {
    _fresh_acceptance op-r3-inst "$(INST_DIR fresh)" "$(inst_url)" "$INST_GPU" "$OUT/acceptance.json"
}

tier_acceptance_small() {
    _fresh_acceptance op-r3-small "$(INST_DIR small)" "$(small_url)" "$SMALL_GPU" "$OUT/acceptance-small.json"
}

# The upgrade of the prepared 0.7.0 install to the round's build, then the same run. A 0.7.0 standard install lands on the
# scale layout (layout_for_footprint), which the layout phase then checks; the uninstall is never run on it. After the
# run: the upgraded install has every setting the fresh one has (when the round has one), and it holds the 24 GB bar.
tier_acceptance_upgrade() {
    local -a flags=()
    local fresh="$OUT/keyset/fresh"
    mapfile -t flags < <(_acceptance_flags)
    step_sh acceptance 21600 "$(with_owner op-r3-v070 env -u OP_SECRETS_DIR "OP_IMAGE_REPO=$LOCAL_REPO" scripts/release/acceptance_run.sh --strict --upgrade-from v0.7.0 \
        --base-url "$(v070_url)" --project-name op-r3-v070 --install-dir "$(INST_DIR v070)" --models-dir "$(INST_DIR v070)/models" \
        --project acc-r3-up --images-dir data/samples/coco_va --upgrade-version v0.7.0 --layout scale --train-gpu "$V070_GPU" "${flags[@]}" \
        --installer-args "$(_installer_args "$V070_GPU")" --report "$OUT/acceptance-upgrade.json")"
    if needs_install op-r3-inst; then
        step_sh installs-env-diff 300 "[[ -f $(_words "$fresh/.env") ]] || { echo 'no key names of the fresh install were kept' >&2; exit 1; }; exec $(_words \
            "$PY" scripts/release/env_keyset_diff.py --upgraded "$(INST_DIR v070)" --fresh "$fresh" --allow scripts/release/env_keyset_allow.tsv)"
    fi
    _cell_check "$(INST_DIR v070)" 'standard standard auto'
    _memory_bar op-r3-v070 "$V070_BASE" "$V070_GPU" 23040
    _acceptance_junit "$OUT/acceptance-upgrade.json" "$(_acceptance_omit installer_uninstall)"
    _junit_add_checks
}

# The steps after the first one as cases of their own in the tier's file, so the verdict names the one that failed.
_junit_add_checks() {
    [[ $DRY == 1 ]] && return 0
    local file
    file="$OUT/$(tier_get "$CUR_TIER" junit)"
    [[ -f $file ]] && ((${#STEP_RESULTS[@]} > 1)) || return 0
    "$PY" "$ROOT/scripts/test/lib/round_junit.py" --out "$file" --suite "$CUR_TIER" --base "$file" \
        --log "$CUR_TIER.log" "${STEP_RESULTS[@]:1}"
}

# -- the card sizes -------------------------------------------------------------------------------------------

# _memory_bar PROJECT PORT_BASE GPU BAR: the engine's own memory on its card stays within BAR, a number of MiB or a
# profile file whose vram_budget_mib is the bar (scripts/bench/gpu_memory_budget.py).
_memory_bar() {
    local project=$1 port=$(($2 + 13)) gpu=$3 bar=$4 flag=--budget-mib
    [[ $bar != *.json ]] || flag=--profile-json
    step_sh budget 300 "id=\$(docker ps -q --filter label=com.docker.compose.project=$project --filter label=com.docker.compose.service=frame-engine | head -1); [[ -n \$id ]] || { echo 'no frame-engine container of $project runs' >&2; exit 1; }; exec $(_words \
        "$PY" scripts/bench/gpu_memory_budget.py)--container \"\$id\" $(_words --metrics-url "http://127.0.0.1:$port/metrics" --gpu "$gpu" "$flag" "$bar")"
}

# _cell_check DIR EXPECT: the install records the footprint, GPU profile and executor this cell is about
# (EXPECT is "footprint profile executor", lib/cell_state.sh).
_cell_check() {
    local -a cell=()
    read -r -a cell <<< "$2"
    step_sh cell 120 "source scripts/test/lib/cell_state.sh && cell_state $(_words "$1" "${cell[@]}")"
}

# _card_checks PROJECT DIR URL PORT_BASE GPU BAR EXPECT: the install is ready, it runs what the cell is about
# (_cell_check), every model of the catalog loads and answers, and the engine holds the bar. A command before the run
# (`env -u OP_SECRETS_DIR` for the 0.7.0 install) follows EXPECT.
_card_checks() {
    local name=$1 dir=$2 url=$3 base=$4 gpu=$5 bar=$6 expect=$7
    shift 7
    # the answer is the cell's evidence, one file per tier
    stepn health 900 curl -fsS --max-time 60 --retry 10 --retry-delay 30 --retry-connrefused -o "$OUT/$CUR_TIER.ready.json" "$url/ready"
    _cell_check "$dir" "$expect"
    step_sh models-work 3600 "$(with_key "$name" "$@" scripts/release/acceptance_run.sh --strict --no-installer-phases \
        --only health,models_work --base-url "$url" --project-name "$name" --install-dir "$dir" --models-dir "$dir/models" \
        --images-dir data/samples/coco_va --report "$OUT/$CUR_TIER.models.json")"
    _memory_bar "$name" "$base" "$gpu" "$bar"
}

# _upgraded_text DIR: script text that fails on an install whose upgrade to this version has not finished (.install/state.json):
# the re-run would be that upgrade, and a green cell would hide it. A mark of this same version is an unfinished re-run.
_upgraded_text() {
    printf "jq -e --arg v %q '.version == \$v and (.upgrade_from_version // \$v) == \$v' %q > /dev/null || { echo 'the upgrade of this install did not finish: see acceptance-upgrade.log' >&2; exit 1; }; echo %q" \
        "v$(< "$ROOT/VERSION")" "$1/.install/state.json" "upgraded, for $CUR_TIER"
}

# tier_card_cell INSTALL GPU FOOTPRINT PROFILE BAR EXPECT: the installer's own re-run moves a finished install to a
# footprint, a profile or a card (an empty word keeps the installed one), then _card_checks.
tier_card_cell() {
    local name=$1 gpu=$2 footprint=$3 profile=$4 bar=$5 expect=$6 dir url base
    local -a extra=() args=() drop=()
    case "$name" in
        op-r3-inst)
            dir=$(INST_DIR fresh) url=$(inst_url) base=$INST_BASE
            mapfile -t extra < <(_fresh_args)
            args=(--gpu-plan "engine=$gpu,segmenter=$gpu,vlm=$gpu,trainer=$gpu")
            ;;
        op-r3-v070)
            dir=$(INST_DIR v070) url=$(v070_url) base=$V070_BASE
            drop=(env -u OP_SECRETS_DIR)
            # no local VLM fits a 12 GB card next to the engine: the VLM and the trainer stay on the 0.7.0 card
            args=(--gpu-plan "engine=$gpu,segmenter=$V070_GPU,vlm=$V070_GPU,trainer=$V070_GPU")
            step_sh upgraded 60 "$(_upgraded_text "$dir")"
            [[ $DRY == 1 ]] || ((LAST_RC == 0)) || {
                junit_steps
                return 0
            }
            ;;
        *) die "tier_card_cell: no install $name" 3 ;;
    esac
    [[ -z $footprint ]] || args+=(--footprint "$footprint")
    [[ -z $profile ]] || args+=(--profile "$profile")
    # the fresh install stays on the rust executor here, which has no engines to build
    [[ $name != op-r3-v070 ]] || _engines_step seed "$dir" "$gpu" "$INST_TIERS" "$UPGRADE_OWN_MODEL"
    stepn reinstall 14400 "${drop[@]}" env "OP_IMAGE_REPO=$LOCAL_REPO" "$OUT/release/setup-openprocessor.sh" --unattended --dir "$dir" \
        --project "$name" --port-base "$base" "${args[@]}" "${extra[@]}" --release-dir "$OUT/release" --version "v$(< "$ROOT/VERSION")" \
        --image-tag "$ROUND_IMAGE_TAG"
    [[ $name != op-r3-v070 ]] || _engines_step save "$dir"
    _card_checks "$name" "$dir" "$url" "$base" "$gpu" "$bar" "$expect" "${drop[@]}"
    junit_steps
}

tier_fresh_card_24() { tier_card_cell op-r3-inst "$INST_GPU" standard standard 23040 'standard standard rust'; }
tier_upgrade_card_48() { tier_card_cell op-r3-v070 "$V070_GPU" '' full 46000 'standard full auto'; }
# `--footprint auto` keeps the installed footprint; the profile follows the 12 GB card
tier_upgrade_card_12() {
    tier_card_cell op-r3-v070 "$SMALL_GPU" auto '' config_templates/profiles/small.json 'standard small auto'
}

# -- the small install on the 12 GB card ----------------------------------------------------------------------

# The small install keeps its data in a folder of its own (--data-dir); the fresh one keeps Docker's volumes.
_small_data() { printf '%s/data-of-its-own' "$(INST_DIR small)"; }
# _small_down_text: `down -v` leaves a data folder as it is, and the next install must find no owner in it. Containers wrote
# it, so a container empties it, and only after the install is down. The
# owner's key goes too: the next install's database does not know it.
_small_down_text() {
    local data
    data=$(_small_data)
    printf '%s && { [[ ! -d %q ]] || docker run --rm --pull=never --user 0 -v %q:/d --entrypoint find %q /d -mindepth 1 -delete; } && rm -rf -- %q' \
        "$(_inst_down_text op-r3-small "$(INST_DIR small)")" "$data" "$data" "$(round_image postgres)" "$(keys_dir op-r3-small)"
}
# _small_installer: the command line of the small install, one word per line; its last check runs it again.
_small_installer() {
    printf '%s\n' env "OP_IMAGE_REPO=$LOCAL_REPO" "$OUT/release/setup-openprocessor.sh" --unattended --dir "$(INST_DIR small)" \
        --project op-r3-small --port-base "$SMALL_BASE" --executor auto --layout home --footprint auto --tiers "$SMALL_TIERS" \
        --data-dir "$(_small_data)"
    _model_folder_args
    [[ -z ${SMALL_EXTRA_ARGS[*]:-} ]] || printf '%s\n' "${SMALL_EXTRA_ARGS[@]}"
    [[ -z $(_engine_store) ]] || printf '%s\n' --force-existing-dir
    printf '%s\n' --gpu-plan "$SMALL_GPU_PLAN" --release-dir "$OUT/release" --version "v$(< "$ROOT/VERSION")" --image-tag "$ROUND_IMAGE_TAG"
}

_setup_small() {
    register_down inst-op-r3-small "$(_small_down_text)"
    if install_alive op-r3-small "$(small_url)"; then
        echo "op-r3-small is up already: kept" >> "$OUT/$CUR_TIER.log"
        return 0
    fi
    local -a cmd=()
    _engines_step seed "$(INST_DIR small)" "$SMALL_GPU" "$SMALL_TIERS"
    mapfile -t cmd < <(_small_installer)
    # without the engine store every engine of the card is built here: 90 minutes did not hold it on a loaded host
    stepn install 10800 "${cmd[@]}"
    [[ $DRY == 1 ]] || ((LAST_RC == 0)) || return 0
    _engines_step save "$(INST_DIR small)"
    stepn health 900 curl -fsS --max-time 60 --retry 10 --retry-delay 30 --retry-connrefused "$(small_url)/ready"
}

# What a new user's install does and no install of a round does, since each reads the model store: one small model comes
# from its publisher into an empty folder, is checked against its digest and converted. The true fresh round only.
_download_one_model() {
    [[ -n ${ROUND_TRUE_FRESH:-} ]] || return 0
    step_sh model-download 1800 "dir=\$(mktemp -d) && trap 'rm -rf -- \"\$dir\"' EXIT && mkdir \"\$dir/models\" \"\$dir/sources\" && docker run --rm --user \"\$(id -u):\$(id -g)\" --mount \"type=bind,src=\$dir,dst=/work\" $(_words \
        "$(round_image export)" python /app/export/install_weights.py --models-dir /work/models --source-dir /work/sources plate_reader)&& [[ -s \$dir/models/plate_reader/1/model.safetensors ]]"
}

tier_installs_small() {
    _setup_small
    ((TIER_RC != 0)) || mark_up op-r3-small
    # after the marker: a wrong profile fails this tier, and the walk on the install still runs and says more
    _cell_check "$(INST_DIR small)" 'small small auto'
    _download_one_model
    junit_steps
}

# The memory of the engine right after a library ingest, with the ingest set resident. Then, as the last thing before the
# small install goes down, its settings and password files are lost one by one (scripts/release/lost_files_check.sh).
tier_vram_budget_small() {
    local -a cmd=()
    mapfile -t cmd < <(_small_installer)
    step_sh ingest 3600 "$(with_key op-r3-small scripts/release/acceptance_run.sh --strict --no-installer-phases \
        --only health,project_create,library_ingest --with-library --base-url "$(small_url)" --project-name op-r3-small \
        --install-dir "$(INST_DIR small)" --project vram-r3 --images-dir data/samples/coco_va --report "$OUT/vram-budget-small.ingest.json")"
    _memory_bar op-r3-small "$SMALL_BASE" "$SMALL_GPU" config_templates/profiles/small.json
    step_sh lost-files 10800 "$(with_key op-r3-small scripts/release/lost_files_check.sh --dir "$(INST_DIR small)" --project op-r3-small \
        --url "$(small_url)" -- "${cmd[@]}")"
    junit_steps
}

# The 12 GB card is the upgraded install's next (tier upgrade-card-12): the small install goes down with its track.
_small_down() {
    step_sh down 900 "$(_small_down_text)"
    if ((LAST_RC == 0)); then
        mark_down op-r3-small
        [[ $DRY == 1 ]] || rm -f "$OUT/.down/inst-op-r3-small.sh"
    fi
}

# _acceptance_junit REPORT OMIT: the report as the tier's JUnit file; a run that wrote no report leaves no file (NOT RUN).
_acceptance_junit() {
    [[ $DRY == 1 ]] && return 0
    [[ -f $1 ]] || return 0
    "$PY" "$ROOT/scripts/test/lib/round_junit.py" --out "$OUT/$(tier_get "$CUR_TIER" junit)" --suite "$CUR_TIER" \
        --acceptance "$1" ${2:+--omit "$2"}
}

# The installer again on the fresh install with the TensorRT executor (engines built on the card) at the 48 GB
# profile, then the checks of a card cell.
tier_install_trt() {
    local -a extra=()
    mapfile -t extra < <(_fresh_args)
    stepn reinstall 14400 env "OP_IMAGE_REPO=$LOCAL_REPO" "$OUT/release/setup-openprocessor.sh" --unattended --dir "$(INST_DIR fresh)" \
        --project op-r3-inst --port-base "$INST_BASE" --executor tensorrt --footprint small --profile full "${extra[@]}" --gpu-plan "$INST_GPU_PLAN" \
        --release-dir "$OUT/release" --version "v$(< "$ROOT/VERSION")" --image-tag "$ROUND_IMAGE_TAG"
    _engines_step save "$(INST_DIR fresh)"
    _card_checks op-r3-inst "$(INST_DIR fresh)" "$(inst_url)" "$INST_BASE" "$INST_GPU" 46000 'small full tensorrt'
    junit_steps
}

# The wheel example (scripts/examples/wheel_example_live.py) on the fresh install. The install has the tiers of INST_TIERS, so
# the first step is a second installer run that adds the segmenter the example needs to an install that holds the acceptance
# run's data (a second run keeps the data, INSTALLATION.md "Library, projects, or both") and mounts the COCO folder at
# /data/source. The segmenter's
# HuggingFace token reaches the installer as HF_TOKEN_FILE; this file never reads it. The evaluator (bake-off) is on demand:
# a service of its own profile on every layout, started by name.
tier_example_wheel() {
    local coco token script
    local -a extra=()
    mapfile -t extra < <(_fresh_args)
    coco=$(input_value OP_EXAMPLE_COCO_CARS_DIR)
    token=$(input_value OP_EXAMPLE_HF_TOKEN_FILE)
    stepn add-tiers 14400 env "OP_IMAGE_REPO=$LOCAL_REPO" "HF_TOKEN_FILE=$token" "$OUT/release/setup-openprocessor.sh" --unattended \
        --dir "$(INST_DIR fresh)" --project op-r3-inst --port-base "$INST_BASE" --executor rust --layout home --footprint small \
        --tiers "$INST_TIERS,segmenter" --source-root "$coco" "${extra[@]}" --gpu-plan "$INST_GPU_PLAN" \
        --release-dir "$OUT/release" --version "v$(< "$ROOT/VERSION")" --image-tag "$ROUND_IMAGE_TAG"
    stepn health 900 curl -fsS --max-time 60 --retry 10 --retry-delay 20 --retry-connrefused "$(inst_url)/ready"
    # The bake-off of the example is read by the evaluator alone: a start that leaves no container fails here, not
    # after the example's ten-minute wait for a bake-off nothing runs.
    step_sh evaluator 900 "$(printf '%q' "$(INST_DIR fresh)/openprocessor") curation up curation-evaluator && [[ -n \"\$(docker ps -q --filter label=com.docker.compose.project=op-r3-inst --filter label=com.docker.compose.service=curation-evaluator)\" ]] || { echo 'no curation-evaluator container of op-r3-inst runs' >&2; exit 1; }"
    script=$(with_key op-r3-inst "$PY" scripts/examples/wheel_example_live.py --api "$(inst_url)" --project wheels \
        --data-dir "$coco" --container-dir /data/source --gpu "$INST_GPU" --job-timeout 1800 --results "$OUT/wheel-example.json")
    # the example's own waits: two drains of 900 s, a training run of 900 s, a promotion (an export and two TensorRT
    # builds) and a bake-off of 1800 s each
    step_sh wheel-example 7200 "$script"
    junit_steps
}

# The browser tiers against the fresh install's Cropwright, with the e2e venv scripts/run-e2e.mjs makes. They open the
# seeded library and workspace, by name.
_fe_live() {
    local tier=$1 expr=$2 junit=$3
    local -a ca=() workers=()
    shift 3
    # the sweep only reads, so its tests share the install; the writes tier stays in order
    [[ $tier != fe-live ]] || workers=(-n "${ROUND_FE_LIVE_WORKERS:-4}" --dist worksteal)
    mapfile -t ca < <(inst_ca_env)
    fe_collect_ids "$tier" "$expr" "$@"
    CUR_DIR="$ROOT/frontend"
    step_sh pytest 7200 "$(with_owner op-r3-inst env "${ca[@]}" "OP_CROPWRIGHT_LIVE_URL=$(inst_cw_url)" "OP_BASE_URL=$(inst_url)" \
        "OP_CROPWRIGHT_LIVE_PROJECT=$SEED_WORKSPACE" "OP_CROPWRIGHT_LIVE_LIBRARY_PROJECT=$SEED_LIBRARY" \
        e2e/.venv/bin/pytest -c e2e/pytest.ini "$@" "${workers[@]}" -m "$expr" -p no:cacheprovider -rs --junitxml="$OUT/$junit")"
}

tier_fe_live() { _fe_live fe-live "$(tier_get fe-live select)" "$(tier_get fe-live junit)" e2e/live; }
# the passkey tier has its own row of the accounts kit (fe-passkeys)
tier_fe_live_writes() {
    _fe_live fe-live-writes "$(tier_get fe-live-writes select)" "$(tier_get fe-live-writes junit)" e2e/live \
        --ignore=e2e/live/test_passkeys_live.py
}

# Chromium's virtual authenticator needs https; the kit signs in as the owner the round made (keys/op-r3-inst/owner.email
# and owner.password: the owner is set up already, so the kit has no setup link to use) and runs
# frontend/e2e/live/test_passkeys_live.py. The kit trusts the install's authority (--ca-file) and the browser test it
# starts inherits the same trust from the environment. The kit gives that pytest its own --junitxml
# (<work>/passkeys_junit.xml, scripts/bench/_accounts_rows_sso.py) and pytest takes the later of two, so the tier's JUnit
# file is a copy of that one, never a second --junitxml in PYTEST_ADDOPTS.
# _accounts_kit WORK ARG...: the command line of the accounts kit against the fresh install, as script text.
_accounts_kit() {
    local keys work=$1
    shift
    keys=$(keys_dir op-r3-inst)
    printf 'export %s; exec %q scripts/bench/accounts_eval.py --work %q --compose-project op-r3-inst --install-dir %q --app-url %s --origin %s --ca-file %q --owner-email "$(< %q)" --owner-password-file %q %s' \
        "$(inst_ca_env | while IFS= read -r kv; do printf '%q ' "$kv"; done)" "$PY" "$work" "$(INST_DIR fresh)" "$(inst_cw_url)" "$(inst_cw_url)" \
        "$(inst_ca)" "$keys/owner.email" "$keys/owner.password" "$(printf '%q ' "$@")"
}

# The bootstrap row passes only with a kit library loaded (scripts/bench/_accounts_rows_access.py): a library of its
# own from the seed folder the install mounts.
tier_fe_passkeys() {
    local work="$OUT/accounts"
    step_sh accounts-kit 3600 "$(_accounts_kit "$work" --a-library "r3-kit=/data/seed/library" --row bootstrap --row passkeys)"
    stepn junit 60 cp "$work/passkeys_junit.xml" "$OUT/$(tier_get fe-passkeys junit)"
}

# _seed_once NAME BOUND SCRIPT: a seed step that writes; a resumed stage does not run it a second time (a second load
# would add the source again, a second acceptance run would refuse its own project).
_seed_once() {
    local done_file="$OUT/seed/.$1"
    step_sh "$1" "$2" "[[ -e $(printf '%q' "$done_file") ]] && exit 0; mkdir -p $(printf '%q' "$OUT/seed"); ( $3 ) && : > $(printf '%q' "$done_file")"
}

# The seed of the fresh install, after the acceptance run (which wants the install as the installer left it) and before
# the browser tiers. Every step goes through the product's own routes with public data:
#   people-library  the accounts kit's bootstrap row: a second person with a key, the library $SEED_LIBRARY loaded
#                   from the mounted folder (run, metadata scan and people grouping awaited,
#                   scripts/validation/ch4_load_library.py) and the second person's own library by upload;
#   clips           the clip, as a second folder of the library, on its own so a refused clip fails this step only;
#   workspace       the acceptance run's phases $SEED_PHASES into $SEED_WORKSPACE, kept (--keep-data);
#   documents       what a person makes by hand in the workspace (its config documents, a served region profile) and
#                   in the library (places, times, documents, a plate reading), the placed photos sent to the
#                   workspace, the builds and the two shares of the second person (round_seed.py);
#   check           every route of the sweep has a real id and the data tests have their data, else the step fails
#                   and its log names each thing a browser test will not find (round_seed.py check).
_seed_fresh() {
    local api work="$OUT/seed"
    api=$(inst_url)
    if [[ $DRY != 1 ]] && ! install_ready op-r3-inst; then
        printf 'NOT RUN: %s\n' "$(install_down_reason op-r3-inst)" >> "$OUT/$CUR_TIER.log"
        TIER_RC=4
        return 0
    fi
    _seed_once people-library 7200 "$(_accounts_kit "$work/accounts" --a-library "$SEED_LIBRARY=/data/seed/library" --b-upload-folder "$(seed_root)/library" --row bootstrap)"
    _seed_once clips 3600 "$(with_key op-r3-inst "$PY" scripts/validation/ch4_load_library.py --api "$api" run --project "$SEED_LIBRARY" --folder /data/seed/clips)"
    _seed_once workspace 10800 "$(with_key op-r3-inst scripts/release/acceptance_run.sh --keep-data --only "$SEED_PHASES" --base-url "$api" \
        --project-name op-r3-inst --install-dir "$(INST_DIR fresh)" --project "$SEED_WORKSPACE" --images-dir data/samples/coco_va \
        --with-library --exclude-class person --workdir "$work/acceptance" --report "$work/acceptance.json")"
    step_sh documents 3600 "$(with_key op-r3-inst "$PY" scripts/test/lib/round_seed.py documents --api "$api" --library "$SEED_LIBRARY" \
        --workspace "$SEED_WORKSPACE" --people "$work/accounts/state/people.json")"
    step_sh check 1200 "$(with_key op-r3-inst "$PY" scripts/test/lib/round_seed.py check --api "$api" --library "$SEED_LIBRARY" \
        --workspace "$SEED_WORKSPACE" --wait 600)"
}

# Two stages with the coordinator between them: prepare writes one contact sheet per cluster; a hosted model reads
# each sheet and writes <run>/verdicts/<sheet>.json (the stand-in for the person); apply clicks the verdicts and
# trains (frontend/e2e/live/test_ui_label_train.py; each stage selects its own test, the other one would skip itself).
# `--ui-stage prepare|apply` runs one; a full run prepares, leaves
# the tier NOT RUN and the installs up (.keep-installs) until the apply stage has run; a run of the apply stage (--only
# fe-ui-acceptance --ui-stage apply, then --phase 4 for the verdict of the whole round) finds the installs up and takes
# them down at its end.
# 9000 s: training may take 3600 s, a promote 2400 s and its forced repeat 2400 s more (ui_acceptance_api.py).
_ui_stage() {
    local stage=$1 run=$2 report=$3
    local -a ca=()
    mapfile -t ca < <(inst_ca_env)
    step_sh "$stage" 9000 "$(with_owner op-r3-inst env "${ca[@]}" "OP_CROPWRIGHT_LIVE_URL=$(inst_cw_url)" "OP_BASE_URL=$(inst_url)" "OP_UI_ACCEPTANCE_STAGE=$stage" \
        OP_UI_ACCEPTANCE_RUN=round3 "OP_UI_ACCEPTANCE_DIR=$run" "OP_UI_ACCEPTANCE_DATA_ROOT=$(input_value OP_UI_ACCEPTANCE_DATA_ROOT)" \
        e2e/.venv/bin/pytest -c e2e/pytest.ini "e2e/live/test_ui_label_train.py::test_$stage" -m ui_acceptance -p no:cacheprovider -rs \
        --junitxml="$report")"
}

# The hosted judge between the stages (--ui-judge anthropic). It refuses to start unless the inputs file says the photos
# are public; the key file is named to it, never read here.
_ui_judge() {
    local run=$1 env_file
    local -a args=(--run "$run/round3")
    [[ $(input_value OP_UI_ACCEPTANCE_PUBLIC_DATA) == 1 ]] && args+=(--public-data)
    env_file=$(input_value OP_UI_JUDGE_ENV_FILE)
    [[ -z $env_file ]] || args+=(--env-file "$env_file")
    stepn judge 1800 "$PY" "$ROOT/scripts/research/judge_ui_sheets.py" "${args[@]}"
}

tier_fe_ui_acceptance() {
    local run="$OUT/ui-acceptance" junit
    junit=$(tier_get fe-ui-acceptance junit)
    fe_collect_ids fe-ui-acceptance ui_acceptance e2e/live/test_ui_label_train.py
    CUR_DIR="$ROOT/frontend"
    if [[ $DRY == 1 || $UI_STAGE != apply ]]; then
        _ui_stage prepare "$run" "$OUT/fe-ui-acceptance.prepare.xml"
    fi
    local apply=$UI_STAGE
    if [[ -n ${UI_JUDGE:-} && ($DRY == 1 || $TIER_RC == 0) ]]; then
        _ui_judge "$run"
        [[ $DRY != 1 && $TIER_RC != 0 ]] || apply=apply
    fi
    if [[ $DRY == 1 || $apply == apply ]]; then
        _ui_stage apply "$run" "$OUT/fe-ui-acceptance.apply.xml"
        if [[ $DRY != 1 ]]; then
            "$PY" "$ROOT/scripts/test/lib/round_junit.py" --out "$OUT/$junit" --suite fe-ui-acceptance \
                --merge "$OUT/fe-ui-acceptance.prepare.xml" "$OUT/fe-ui-acceptance.apply.xml"
            rm -f "$OUT/.keep-installs"
        fi
    elif [[ $DRY != 1 ]]; then
        : > "$OUT/.keep-installs"
        echo "pending: the verdicts of the sheets in $run/round3/pending are written by the coordinator into $run/round3/verdicts; then run --only fe-ui-acceptance --ui-stage apply --out $OUT, and --phase 4 --out $OUT for the verdict of the whole round" >> "$OUT/$CUR_TIER.log"
        TIER_RC=4
    fi
}

_inst_stage_prepare() { _release_bundle; }

# The command line of the fresh install: tests/install/test_engine_clients_cli.py lets an app of another project call the
# engine (its masks need the segmenter tier, which example-wheel adds before this), and tests/install/test_backup_cli.py runs the install's own openprocessor
# with the owner's key, as the owner would: `backup now|list` go through the API's admin routes, which take the
# caller's OP_API_KEY (scripts/lib/cli_backup.sh; RR11 ran without it: "no API key: pass --api-key or set OP_API_KEY").
tier_py_install_cli() {
    local expr junit
    expr=$(tier_get py-install-cli select)
    junit="$OUT/$(tier_get py-install-cli junit)"
    step collect-ids 3600 env "GATE_PYTHON=$PY" scripts/dev/gate_collect_ids.sh py-install-cli "$OUT" tests/install -m "$expr"
    step_sh pytest 3600 "$(with_key op-r3-inst env "OP_TEST_INSTALL_DIR=$(INST_DIR fresh)" \
        "$PY" -m pytest tests/install -q --no-cov -rs -p no:cacheprovider -m "$expr" --junitxml="$junit")"
}

# -- the tracks (round.sh schedules them; NODE_AFTER in round_core.sh) ----------------------------------------

track_bundle() { stage_run installs-prepare _inst_stage_prepare; }

track_fresh_setup() {
    stage_run installs-fresh _setup_fresh op-r3-inst
    stage_run installs-fresh-key _key_fresh
}

track_inst_fresh() {
    tier_run acceptance
    if tier_selected fe-live || tier_selected fe-live-writes; then
        stage_run installs-fresh-seed _seed_fresh
    fi
    # the writes tier first: it makes the documents the read-only sweep needs a real id of
    # (frontend/e2e/live/test_seed_sweep_ids.py) and opens the video page the sweep leaves to it
    tier_run fe-live-writes
    tier_run fe-live
    tier_run fe-passkeys
    tier_run fe-ui-acceptance
    tier_run example-wheel
    tier_run fresh-card-24
    tier_run install-trt
    tier_run py-install-cli
    # the real apps against this install (round_mac.sh)
    tier_run ios-gate
    tier_run android-gate
    # last: it adds the video tier and connects the install to OpenTranscribe (round_transcript.sh)
    tier_run transcript-real
}

# The models and engines this version makes of the 0.7.0 install, put in its models/ before the upgrade. The plate
# detector is left out: the upgrade carries the one the person supplied, converts it and builds its engines, in every
# round. The plate reader only waits until the upgrade is done: it moves the old folder to that name and refuses when
# one is there (scripts/lib/model_renames.sh).
UPGRADE_OWN_MODEL=plate_detector
UPGRADE_RENAMED_MODELS='plate_detector|plate_reader'
_v070_engines_in() {
    local store vlm
    _engines_step seed "$(INST_DIR v070)" "$V070_GPU" "$INST_TIERS" "$UPGRADE_RENAMED_MODELS"
    # the upgraded install mounts no model store (_model_folder_args), and the acceptance run switches its VLM
    store=$(input_value OP_R3_MODEL_STORE) vlm=$(input_value OP_R3_VLM_ID)
    [[ -z $store || -z $vlm ]] || step_sh vlm-seed 1800 "source scripts/test/lib/engine_store.sh && vlm_store_seed $(_words \
        "$store" "$(INST_DIR v070)/cache" "$vlm" "$(round_image postgres)")"
}
_v070_engines_out() { _engines_step save "$(INST_DIR v070)"; }

# -- one card for two installs (V070_GPU on INST_GPU) -------------------------------------------------------------
# The 0.7.0 nodes start after the fresh install's tiers (round.sh); the fresh install is still up, so it is stopped
# (`openprocessor stop` keeps its volumes) and started again only where something still needs it.
_shares_card() {
    ((V070_GPU == INST_GPU)) || return 1
    if [[ $DRY == 1 ]]; then needs_install op-r3-inst; else [[ -e $OUT/.up/op-r3-inst ]]; fi
}
_fresh_wanted() {
    if [[ $DRY == 1 ]]; then tier_selected fe-ui-acceptance; else [[ -e $OUT/.keep-installs || -e $OUT/.keep/inst-op-r3-inst ]]; fi
}
_fresh_stop() { stepn stop 900 "$(INST_DIR fresh)/openprocessor" stop; }
_v070_stop() { stepn stop 900 env -u OP_SECRETS_DIR "$(INST_DIR v070)/openprocessor" stop; }
_fresh_start() {
    step_sh start 1800 "$(_words "$(INST_DIR fresh)/openprocessor" start)&& curl -fsS --max-time 20 --retry 30 --retry-delay 20 --retry-connrefused --retry-all-errors -o /dev/null $(_words "$(inst_url)/ready")"
}
# The end of the 0.7.0 chain: the fresh install gets the card back when it is still wanted.
_fresh_back() {
    _shares_card && _fresh_wanted || return 0
    stage_run installs-v070-stop _v070_stop
    stage_run installs-fresh-start _fresh_start
}

# The 0.7.0 install and its key: nothing of this version runs in it yet, so on a card of its own it needs neither the
# fresh install nor the scan of the images (NODE_AFTER).
track_v070_setup() {
    ! _shares_card || stage_run installs-fresh-stop _fresh_stop
    stage_run installs-v070 _setup_v070 op-r3-v070
    stage_run installs-v070-key _key_v070
}

track_inst_v070() {
    [[ -z $(_engine_store)$(input_value OP_R3_MODEL_STORE) ]] || stage_run installs-v070-engines _v070_engines_in
    tier_run acceptance-upgrade
    [[ -z $(_engine_store) ]] || stage_run installs-v070-engines-save _v070_engines_out
    tier_run upgrade-card-48
    [[ -n ${NODE_ACTIVE['inst-v070-card12']:-} ]] && return 0
    _fresh_back
}

track_inst_v070_card12() {
    tier_run upgrade-card-12
    _fresh_back
}

track_inst_small() {
    if tier_selected installs-small; then
        tier_run installs-small
    else
        stage_run installs-small-up _setup_small op-r3-small
    fi
    stage_run installs-small-key _key_small
    tier_run acceptance-small
    tier_run vram-budget-small
    stage_run installs-small-down _small_down
}
