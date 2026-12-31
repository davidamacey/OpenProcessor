# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# Phase 0 of scripts/test/round.sh: everything a tier needs built, built once, and nothing else (plan 20
# section 5.2). A build item is named by the `needs` of the tiers that read it (`archive:db` -> item
# `archive-db`; `images`); round.sh builds the items the selected tiers need, or all of them in a full run.
# The one tier of this phase, video-engine-ctest, is a docker build whose output is its JUnit file.

BUILD_ITEMS=(images scan sizes test-images engines-0 engines-1 archive-cpu archive-gpu archive-native-bin archive-postgres-image partition)

# nextest archive of one feature set (https://nexte.st/docs/features/archiving/): every test binary built once,
# the tiers run from the file. Cargo runs in engine/, where rust-toolchain.toml pins the toolchain.
_archive() {
    local name=$1
    shift
    CUR_DIR="$ROOT/engine"
    stepn "archive-$name" 10800 cargo nextest archive --locked --archive-file "$OUT/archives/$name.tar.zst" "$@"
}

build_images() {
    # The images of the release, built from the committed tree under the local namespace op-local and the round's tag
    # suffix (never :latest) and audited against git; the vulnerability scan and the size check are items of
    # their own (build_scan, build_sizes). OP_R3_OS_REFRESH pins the OS package upgrade so a warm build cache stays
    # warm; the final build (ROUND_SCAN=always) takes today's date. built-images.tsv records the image IDs: a release
    # push publishes those images (build_and_publish.sh --push --record), it builds nothing.
    local pin
    local -a refresh=()
    pin=$(input_value OP_R3_OS_REFRESH)
    [[ -n $pin && ${ROUND_SCAN:-} != always ]] && refresh=(--os-refresh "$pin")
    stepn build-and-audit 14400 scripts/release/build_and_publish.sh --dry-run --no-scan --no-sizes \
        --namespace op-local --local-tag-suffix "$ROUND_SUFFIX" --record "$OUT/built-images.tsv" "${refresh[@]}"
}

# The size budgets of the built images. Nothing waits for this item: an image past its budget is reported
# (build-sizes.log) and stops nothing, and reading a layer nobody has measured yet takes minutes.
build_sizes() {
    stepn sizes 3600 scripts/release/build_and_publish.sh --sizes-only \
        --namespace op-local --local-tag-suffix "$ROUND_SUFFIX"
}

# -- the vulnerability scan ------------------------------------------------------------------------------------
# One Trivy scan per image (https://trivy.dev/latest/docs/target/container_image/: it reads the image's OS packages
# and the language lock files in it), all in one call of the release script, which runs them side by side. An image whose scan inputs did not change since its last passing scan is not
# scanned again: OP_R3_SCAN_CACHE names the file, one `key <TAB> files-hash <TAB> packages-hash <TAB> date` line each.
# ROUND_SCAN=always scans every image. A dry run runs no container, so it compares the files hash only.

# The committed files that decide what an image holds: its Dockerfile (base images are pinned by digest there), the
# requirements, lock and pin files it copies, the Trivy allowlist, and for the root Dockerfile the ffmpeg build.
# Empty when the Dockerfile is not in the tree, which never matches a cache line.
scan_static_hash() {
    local key=$1 dockerfile context=.
    dockerfile=$(image_key_field "$key" dockerfile)
    [[ -f $ROOT/$dockerfile ]] || return 0
    [[ $key == cropwright ]] && context=frontend
    local -a sources=() words=()
    local line word
    while read -r line; do
        [[ $line =~ ^(COPY|ADD)[[:space:]] && $line != *--from=* ]] || continue
        read -ra words <<< "$line"
        for word in "${words[@]:1:${#words[@]}-2}"; do
            [[ $word == --* ]] || sources+=("$word")
        done
    done < <(sed -e ':a' -e '/\\$/{N;s/\\\n/ /;ba' -e '}' "$ROOT/$dockerfile")
    local -a extra=("$dockerfile" scripts/release/trivy-allowlist.txt)
    [[ $dockerfile == Dockerfile ]] && extra+=(scripts/release/build_ffmpeg_base.sh)
    {
        git -C "$ROOT" ls-files -s -- "${extra[@]}"
        ((${#sources[@]} == 0)) || git -C "$ROOT/$context" ls-files -s -- "${sources[@]}" \
            | grep -E '(requirements[^/]*\.txt|\.lock|package(-lock)?\.json|go\.(mod|sum)|\.pin|pins\.txt)$'
        [[ $dockerfile != Dockerfile ]] || printf 'FFMPEG_BASE_IMAGE=%s\n' "${FFMPEG_BASE_IMAGE:-}"
    } | sha256sum | cut -d' ' -f1
}

# The OS packages of the built image (dpkg, or apk on the Alpine frontend). Empty when they cannot be listed.
scan_packages_hash() {
    local listed
    listed=$(docker run --rm --network none --entrypoint sh "$(round_image "$1")" \
        -c 'if command -v dpkg-query > /dev/null; then dpkg-query -W; else apk info -v; fi' 2> /dev/null) || return 0
    [[ -z $listed ]] || sort <<< "$listed" | sha256sum | cut -d' ' -f1
}

# The date of the passing scan that still covers KEY's inputs; nothing when the image has to be scanned.
scan_unchanged_since() {
    local key=$1 static=$2 packages=$3 cache=$4 name old_static old_packages date
    [[ -n $static && -f $cache ]] || return 1
    while IFS=$'\t' read -r name old_static old_packages date; do
        [[ $name == "$key" && $old_static == "$static" ]] || continue
        [[ $DRY == 1 || (-n $packages && $old_packages == "$packages") ]] || return 1
        printf '%s' "$date"
        return 0
    done < "$cache"
    return 1
}

scan_record() {
    local key=$1 static=$2 packages=$3 cache=$4
    [[ -n $cache && -n $static && -n $packages ]] || return 0
    mkdir -p "$(dirname "$cache")"
    {
        [[ ! -f $cache ]] || awk -F'\t' -v key="$key" '$1 != key' "$cache"
        printf '%s\t%s\t%s\t%s\n' "$key" "$static" "$packages" "$(date -u +%F)"
    } > "$cache.tmp" && mv "$cache.tmp" "$cache"
}

# A kept --out has its scan marked done; ROUND_SCAN=always scans the images already built again.
scan_reopen() {
    [[ $DRY == 1 || ${ROUND_SCAN:-} != always ]] || rm -f "$OUT/.built/scan"
}

build_scan() {
    local mode=${ROUND_SCAN:-changed} cache key since failed=0 results="$OUT/trivy/results.tsv"
    local -a todo=()
    local -A static=() packages=()
    [[ $mode == changed || $mode == always ]] || die "ROUND_SCAN is '$mode': 'always', or unset" 2
    cache=$(input_value OP_R3_SCAN_CACHE)
    for key in $(image_keys build); do
        static[$key]="" packages[$key]=""
        if [[ -n $cache ]]; then
            static[$key]=$(scan_static_hash "$key")
            [[ $DRY == 1 ]] || packages[$key]=$(scan_packages_hash "$key")
        fi
        if [[ $mode == changed ]] && since=$(scan_unchanged_since "$key" "${static[$key]}" "${packages[$key]}" "$cache"); then
            local note="$key: scan skipped: inputs unchanged since $since"
            if [[ $DRY == 1 ]]; then say "$note"; else say "$note" | tee -a "$OUT/$CUR_TIER.log"; fi
            continue
        fi
        todo+=("$key")
    done
    ((${#todo[@]} > 0)) || return 0
    if [[ $DRY != 1 ]]; then
        rm -f "$results"
        mkdir -p "$OUT/trivy/tmp"
    fi
    # Trivy unpacks the images under TMPDIR: the round's disk, not the root disk
    stepn scan-images 7200 env "TMPDIR=$OUT/trivy/tmp" scripts/release/build_and_publish.sh --scan-only \
        --only "$(
            IFS=,
            echo "${todo[*]}"
        )" --namespace op-local --local-tag-suffix "$ROUND_SUFFIX" \
        --report-dir "$OUT/trivy" --scan-results "$results"
    [[ $DRY != 1 ]] || return 0
    rm -rf "$OUT/trivy/tmp"
    ((LAST_RC == 0)) || failed=1
    for key in "${todo[@]}"; do
        # an image without its own pass (a scan that was stopped wrote no row) is not recorded and fails the item
        if [[ -f $results ]] && grep -qx -- "$key"$'\t0' "$results"; then
            scan_record "$key" "${static[$key]}" "${packages[$key]}" "$cache"
        else
            failed=1
        fi
    done
    # The verdict judges tiers, not build items: without the images marker a failed scan leaves every tier that
    # needs the images NOT RUN, so it cannot pass unseen.
    ((failed == 0)) || rm -f "$OUT/.built/images"
}

# The test-only images the round runs beside the release images, under op-local and the round's tag: the fake VLM
# and segmenter endpoints the harness stacks start (docker/test/compose.built.yml names it, and `up --no-build` never builds one),
# and the py-export tier's image, the round's export image plus pytest (docker/test/Dockerfile.export-test; the
# shipped image carries no pytest), so this item comes after `images`. A build of an unchanged context is a cache hit
# (https://docs.docker.com/build/cache/), so an item re-run in an old --out is cheap. The video engine image (profile
# `video`) is built by its own tier and is not part of these stacks.
build_test_images() {
    stepn fake-vlm 1800 docker build -f docker/test/Dockerfile.fake-vlm \
        -t "op-local/openprocessor-fake-vlm:$ROUND_IMAGE_TAG" docker/test
    stepn fake-segmenter 1800 docker build -f docker/test/Dockerfile.fake-segmenter \
        -t "op-local/openprocessor-fake-segmenter:$ROUND_IMAGE_TAG" docker/test
    stepn export-test 1800 docker build -f docker/test/Dockerfile.export-test \
        --build-arg "EXPORT_IMAGE=$(round_image export)" \
        -t "$(export_test_image)" requirements
}

# The TensorRT test engines of one card, built the way an install builds them (scripts/test/build_test_engines.sh builds
# only the engines that are not current for the card, so a repeat is cheap). The engine record has a schema
# (plan 29: schema 2); an engine of an older schema fails the tests that read it as stale, so the round builds them
# first, after the images it runs (the frame-engine image names the engines needed, the export image builds them).
# Cards: DEVICE_CARD (2 by default) for the Rust device tests (gpu0), 1 for the real-engine stack and the export tier. A build that fails leaves no
# marker `.built/engines-N`, and a tier that names `engines:N` is then NOT RUN (check_needs), never run on stale engines.
# OP_TRT_TEST_CACHE holds pytorch_models/ and tensorrt_timing/ (default: the main checkout's cache/).
# With OP_R3_MODEL_STORE the source checkpoints are the store's, read-only.
ENGINE_BUILD_TIMEOUT_S=7200
# _engine_source_args: the model store's source checkpoints as the builds' --sources, one word per line; else nothing.
_engine_source_args() {
    local store
    store=$(input_value OP_R3_MODEL_STORE)
    [[ -z $store ]] || printf '%s\n' --sources "$store/pytorch_models"
}
_build_engines() {
    local card=$1 models view cache sources
    mapfile -t sources < <(_engine_source_args)
    models=$(input_value OP_TRT_TEST_MODELS)
    models=${models:-<OP_TRT_TEST_MODELS>}
    cache=$(input_value OP_TRT_TEST_CACHE)
    # the card of the real-engine stack runs the engines of its profile's view of the repository
    if [[ $card == "$_GPU_STACK_CARD" ]]; then
        view=$(_card_models)
        stepn "weights-card-$card" "$ENGINE_BUILD_TIMEOUT_S" scripts/test/build_test_engines.sh --weights-only \
            --tag "$ROUND_IMAGE_TAG" --models "$models" --cache "${cache:-$MAIN_ROOT/cache}" "${sources[@]}"
        stepn "view-card-$card" 1800 scripts/test/profile_test_models.sh --from "$models" --to "$view" \
            --profile "$_GPU_STACK_PROFILE"
        models=$view
    fi
    stepn "engines-card-$card" "$ENGINE_BUILD_TIMEOUT_S" scripts/test/build_test_engines.sh --card "$card" \
        --tag "$ROUND_IMAGE_TAG" --models "$models" --cache "${cache:-$MAIN_ROOT/cache}" "${sources[@]}"
}
# The item keeps the name of the default card. On the stack's own card it runs after engines-1 (round.sh) and builds
# nothing of its own: one command builds a card's engines once.
build_engines_0() {
    if [[ $DEVICE_CARD == 1 ]] && grep -qx engines-1 <<< "$NODE_ITEMS"; then
        [[ $DRY == 1 || -e $OUT/.built/engines-1 ]] || TIER_RC=1
        return 0
    fi
    _build_engines "$DEVICE_CARD"
}
build_engines_1() { _build_engines 1; }

# The image tier py-export runs in (build_test_images).
export_test_image() { printf 'op-local/openprocessor-export-test:%s' "$ROUND_IMAGE_TAG"; }

# _selects KIND: the `select` of every tier of the kind.
_selects() {
    local tier
    while IFS= read -r tier; do tier_get "$tier" select; done < <(tiers_where kind "$1")
}

# The features every CPU-side Rust tier builds with, from the `features=` of their `select` in tiers.toml (the one
# list; the GPU tier's own list is GPU_FEATURES below).
cpu_features() {
    _selects nextest | grep -oE 'features=[^[:space:]]+' | cut -d= -f2 | tr ',' '\n' | sort -u | paste -sd, -
}

# One debug archive holds every CPU-side test binary with every CPU feature on, built once; each tier runs its own
# slice of it through the `default-filter` of its profile in engine/.config/nextest.toml
# (https://nexte.st/docs/filtersets/): db, host, host-data, s3-tests and stack-tests.
build_archive_cpu() { _archive cpu --workspace --features "$(cpu_features)"; }

# The product's PostgreSQL image is one of the round's images (build_images): the Python fixtures and the Rust db tests
# start it under the tag openprocessor-postgres:test (tests/fixtures/postgres.py), so that tag is the round's image.
build_archive_postgres_image() {
    stepn postgres-image 600 docker tag "$(round_image postgres)" openprocessor-postgres:test
}

# Every device feature at once, in release; the same list as `features=` of gpu_device_tests.sh
# (the pre-commit hook cargo-check-device-tests and CI job `native` carry it too).
GPU_FEATURES=frame_engine/gpu-tests,gpu_nn/kernels,yolors/kernels,faces_rs/kernels,ppocr_rs/kernels,vit_rs/kernels,gpu_track/gpu-tests,gpu_video/gpu-tests
build_archive_gpu() { _archive gpu --release --workspace --features "$GPU_FEATURES"; }

# The release binaries `-m native tests/` starts (tests/native/engines.py reads CARGO_TARGET_DIR).
build_archive_native_bin() {
    CUR_DIR="$ROOT/engine"
    stepn release-build 10800 cargo build --workspace --release --locked
}

# The partition proof (plan 20 G6, G10): every test there is, listed once, so the verdict can show that each belongs to
# exactly one tier. The Python tests of tests/ under an expression that names every tier marker (the tier markers
# of tests/_tiers.py deselect a test unless the expression asks for it), and every test of the CPU archive including
# the ignored ones. scripts/dev/gate_verdict.py --round reads `ids_universe-pytest.txt` and `ids_universe-nextest.txt`.
partition_expression() {
    local markers
    markers=$(_selects pytest | grep -oE '[A-Za-z_][A-Za-z_0-9]*' | grep -vxE 'and|or|not' | sort -u | paste -sd' ' - | sed 's/ / or /g')
    printf 'not no_such_marker or %s' "$markers"
}

build_partition() {
    CUR_DIR=$ROOT
    step collect-pytest 3600 env "GATE_PYTHON=$PY" scripts/dev/gate_collect_ids.sh universe-pytest "$OUT" tests/ -m "$(partition_expression)"
    CUR_DIR="$ROOT/engine"
    local extract="$OUT/extract/universe"
    step_sh collect-nextest 1800 "set -o pipefail; mkdir -p '$extract' && cargo nextest list --archive-file '$OUT/archives/cpu.tar.zst' --extract-to '$extract' --extract-overwrite --run-ignored all --message-format json 2> '$OUT/collect_universe-nextest.log' | jq -r $(printf '%q' "$NEXTEST_IDS_JQ") > '$OUT/ids_universe-nextest.txt' && test -s '$OUT/ids_universe-nextest.txt'; rc=\$?; rm -rf '$extract'; exit \$rc"
}

# Which build items the tiers that run need. A full run (no --only) with nothing green yet needs every item.
needed_items() {
    local need tier
    if ((${#ONLY[@]} == 0 && ${#GREEN[@]} == 0)); then
        printf '%s\n' "${BUILD_ITEMS[@]}"
        return 0
    fi
    # the partition is proven by a full round only (a partial one has no universe to compare with), on every test of
    # the tree, whichever tiers are green already
    ((${#ONLY[@]} > 0)) || printf '%s\n' partition archive-cpu
    while IFS= read -r tier; do
        tier_selected "$tier" && [[ -n $(tier_track "$tier") && -z $(tier_excluded_reason "$tier") ]] || continue
        while IFS= read -r need; do
            case "$need" in
                images) printf '%s\n' images scan sizes test-images ;;
                engines:*) printf '%s\n' images scan sizes "engines-${need#engines:}" ;;
                archive:postgres-image) printf '%s\n' images scan sizes archive-postgres-image ;;
                archive:*) echo "archive-${need#archive:}" ;;
            esac
        done < <(tier_get "$tier" needs)
    done < <(tier_names) | sort -u
}

# TIER video-engine-ctest. `--target test-results --output type=local` exports the stage's files to a folder
# (https://docs.docker.com/build/exporters/local-tar/, multi-stage targets: https://docs.docker.com/build/building/multi-stage/);
# the stage holds ctest's own JUnit file and exits 0 on a red test, so the file is always exported and the verdict
# reads the failures from it. Its own docker build: scripts/release/build_and_publish.sh has no video engine.
tier_video_engine_ctest() {
    stepn docker-build 7200 docker build -f docker/video-engine/Dockerfile \
        --build-context engine_src=engine/video_engine --target test-results \
        --output "type=local,dest=$OUT/video-engine-ctest" docker/video-engine
    if [[ $DRY != 1 && -f $OUT/video-engine-ctest/ctest.xml ]]; then
        cp "$OUT/video-engine-ctest/ctest.xml" "$OUT/$(tier_get video-engine-ctest junit)"
    else
        [[ $DRY == 1 ]] || junit_steps
    fi
}

# The build items are nodes of their own (round.sh, the scheduler); this track is the one tier among them.
track_build() { tier_run video-engine-ctest; }
