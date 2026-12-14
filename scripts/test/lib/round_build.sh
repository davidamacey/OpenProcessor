# shellcheck shell=bash
# shellcheck disable=SC2034  # the globals are read by round.sh and the other libraries
# Phase 0 of scripts/test/round.sh: everything a tier needs built, built once, and nothing else (plan 20
# section 5.2). A build item is named by the `needs` of the tiers that read it (`archive:db` -> item
# `archive-db`; `images`); round.sh builds the items the selected tiers need, or all of them in a full run.
# The one tier of this phase, video-engine-ctest, is a docker build whose output is its JUnit file.

BUILD_ITEMS=(images archive-default archive-db archive-host-data archive-s3-tests archive-stack-tests archive-gpu archive-native-bin archive-postgres-image ids)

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

build_archive_default() { _archive default --workspace; }
build_archive_db() { _archive db -p op_db -p op_jobs --features op_db/db,op_jobs/db; }
build_archive_host_data() { _archive host-data -p op_media -p op_api --features op_media/host-data,op_api/host-data; }
build_archive_s3_tests() { _archive s3-tests -p op_storage --features op_storage/s3-tests; }
build_archive_stack_tests() { _archive stack-tests -p op_engine_client --features op_engine_client/stack-tests; }

# The product's PostgreSQL image under the tag the Python fixtures and the Rust db tests start (tests/fixtures/postgres.py).
build_archive_postgres_image() { stepn postgres-image 3600 make postgres-image; }

# Every device feature at once, in release; the same list as `features=` of gpu_device_tests.sh
# (the pre-commit hook cargo-check-device-tests and CI job `native` carry it too).
GPU_FEATURES=frame_engine/gpu-tests,gpu_nn/kernels,yolors/kernels,faces_rs/kernels,ppocr_rs/kernels,vit_rs/kernels,gpu_track/gpu-tests,gpu_video/gpu-tests
build_archive_gpu() { _archive gpu --release --workspace --features "$GPU_FEATURES"; }

# The release binaries `-m native tests/` starts (tests/native/engines.py reads CARGO_TARGET_DIR).
build_archive_native_bin() {
    CUR_DIR="$ROOT/engine"
    stepn release-build 10800 cargo build --workspace --release --locked
}

# One collection of every Python test id, the partition proof (each id in exactly one tier) and the per-tier id
# files the verdict compares with the JUnit files (check_tier_matrix.py --ids, plan 20 G6).
build_ids() {
    step collect-ids 3600 "$PY" scripts/codegen/check_tier_matrix.py --ids --out "$OUT"
}

# Which build items the selected tiers need. A full run (no --only) needs every item.
needed_items() {
    local item need tier
    if ((${#ONLY[@]} == 0)); then
        printf '%s\n' "${BUILD_ITEMS[@]}"
        return 0
    fi
    for tier in "${ONLY[@]}"; do
        while IFS= read -r need; do
            case "$need" in
                images) echo images ;;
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
    local item
    for item in "${BUILD_ITEMS[@]}"; do
        needed_items | grep -qx "$item" && item_run "$item"
    done
    tier_run video-engine-ctest
}
