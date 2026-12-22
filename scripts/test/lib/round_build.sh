# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# Phase 0 of scripts/test/round.sh: everything a tier needs built, built once, and nothing else (plan 20
# section 5.2). A build item is named by the `needs` of the tiers that read it (`archive:db` -> item
# `archive-db`; `images`); round.sh builds the items the selected tiers need, or all of them in a full run.
# The one tier of this phase, video-engine-ctest, is a docker build whose output is its JUnit file.

BUILD_ITEMS=(images test-images engines-0 engines-1 archive-cpu archive-gpu archive-native-bin archive-postgres-image partition)

# nextest archive of one feature set (https://nexte.st/docs/features/archiving/): every test binary built once,
# the tiers run from the file. Cargo runs in engine/, where rust-toolchain.toml pins the toolchain.
_archive() {
    local name=$1
    shift
    CUR_DIR="$ROOT/engine"
    stepn "archive-$name" 10800 cargo nextest archive --locked --archive-file "$OUT/archives/$name.tar.zst" "$@"
}

build_images() {
    # The images of the release, built from the committed tree under the local namespace op-local and the round's tag suffix (never :latest), scanned by
    # Trivy and audited against git, with the size budgets; `--allow-dirty` only skips the release-tag gate of the
    # script, the round itself refuses a dirty tree (round.sh --require-clean).
    stepn build-and-audit 14400 scripts/release/build_and_publish.sh --dry-run --allow-dirty \
        --namespace op-local --local-tag-suffix "$ROUND_SUFFIX" --report-dir "$OUT/trivy"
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
# Cards: 0 for the Rust device tests (gpu0), 1 for the real-engine stack and the export tier. A build that fails leaves no
# marker `.built/engines-N`, and a tier that names `engines:N` is then NOT RUN (check_needs), never run on stale engines.
# OP_TRT_TEST_CACHE holds pytorch_models/ and tensorrt_timing/ (default: the main checkout's cache/).
ENGINE_BUILD_TIMEOUT_S=7200
_build_engines() {
    local card=$1 models view cache
    models=$(input_value OP_TRT_TEST_MODELS)
    models=${models:-<OP_TRT_TEST_MODELS>}
    cache=$(input_value OP_TRT_TEST_CACHE)
    # the card of the real-engine stack runs the engines of its profile's view of the repository
    if [[ $card == "$_GPU_STACK_CARD" ]]; then
        view=$(_card_models)
        stepn "view-card-$card" 1800 scripts/test/profile_test_models.sh --from "$models" --to "$view" \
            --profile "$_GPU_STACK_PROFILE"
        models=$view
    fi
    stepn "engines-card-$card" "$ENGINE_BUILD_TIMEOUT_S" scripts/test/build_test_engines.sh --card "$card" \
        --tag "$ROUND_IMAGE_TAG" --models "$models" --cache "${cache:-$MAIN_ROOT/cache}"
}
build_engines_0() { _build_engines 0; }
build_engines_1() { _build_engines 1; }

# The image tier py-export runs in (build_test_images).
export_test_image() { printf 'op-local/openprocessor-export-test:%s' "$ROUND_IMAGE_TAG"; }

# The features every CPU-side Rust tier builds with, from the `features=` of their `select` in tiers.toml (the one
# list; the GPU tier's own list is GPU_FEATURES below).
cpu_features() {
    tiers_json | jq -r '.[] | select(.kind == "nextest") | .select' | rg -o 'features=\S+' | cut -d= -f2 | tr ',' '\n' | sort -u | paste -sd, -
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
    markers=$(tiers_json | jq -r '.[] | select(.kind == "pytest") | .select' | rg -o '[A-Za-z_][A-Za-z_0-9]*' | rg -vx 'and|or|not' | sort -u | paste -sd' ' - | sed 's/ / or /g')
    printf 'not no_such_marker or %s' "$markers"
}

build_partition() {
    CUR_DIR=$ROOT
    step collect-pytest 3600 env "GATE_PYTHON=$PY" scripts/dev/gate_collect_ids.sh universe-pytest "$OUT" tests/ -m "$(partition_expression)"
    CUR_DIR="$ROOT/engine"
    local extract="$OUT/extract/universe"
    step_sh collect-nextest 1800 "set -o pipefail; mkdir -p '$extract' && cargo nextest list --archive-file '$OUT/archives/cpu.tar.zst' --extract-to '$extract' --extract-overwrite --run-ignored all --message-format json 2> '$OUT/collect_universe-nextest.log' | jq -r $(printf '%q' "$NEXTEST_IDS_JQ") > '$OUT/ids_universe-nextest.txt' && test -s '$OUT/ids_universe-nextest.txt'; rc=\$?; rm -rf '$extract'; exit \$rc"
}

# Which build items the selected tiers need. A full run (no --only) needs every item.
needed_items() {
    local item need tier
    if ((${#ONLY[@]} == 0)); then
        printf '%s\n' "${BUILD_ITEMS[@]}"
        return 0
    fi
    # the partition is proven by a full round only (a partial one has no universe to compare with)
    for tier in "${ONLY[@]}"; do
        while IFS= read -r need; do
            case "$need" in
                images) printf '%s\n' images test-images ;;
                engines:*) printf '%s\n' images "engines-${need#engines:}" ;;
                archive:postgres-image) printf '%s\n' images archive-postgres-image ;;
                archive:*) echo "archive-${need#archive:}" ;;
            esac
        done < <(tier_get "$tier" needs)
    done | sort -u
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

track_build() {
    local item needed
    needed=$(needed_items)
    for item in "${BUILD_ITEMS[@]}"; do
        grep -qx "$item" <<< "$needed" && item_run "$item"
    done
    tier_run video-engine-ctest
}
