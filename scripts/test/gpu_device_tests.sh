#!/bin/bash
# Run every device test of the Rust engine on one card, and fail on any that did not really run.
#
#   scripts/test/gpu_device_tests.sh [--gpu N] [--env-file FILE] [--log FILE] [--junit FILE] [--only PKG[,PKG...]]
#                                    [--harnesses-only] [--archive FILE]
#
#   --gpu N           the card, by PCI bus order (default 1, the RTX 3080 Ti; not 0 or 2 without asking)
#   --env-file FILE   the inputs, NAME=value lines (default scripts/test/test_inputs.env, git-ignored because the
#                     paths are private; scripts/test/test_inputs.env.example names each). Lines under a
#                     [package] header apply only while that package's tests run.
#   --log FILE        the full output (default .claude/tmp/gpu_device_tests.log)
#   --junit FILE      the JUnit report (default .claude/tmp/gpu_device_tests.junit.xml): one file for the round verdict
#   --only PKGS       comma list of packages instead of all crates that have device tests
#   --harnesses-only  run only the real-weights writers (WRITERS below), the second selection of the device tier:
#                     they are `#[ignore = "writer: ..."]` tests that write files for scripts/native_parity to judge
#   --archive FILE    use this nextest archive instead of building one (the round builds it once, in phase 0)
#   --help            this text
#
# Sets CUDAKIT_REQUIRE_GPU=1, the one switch of the device tests: a device test fails without it and never
# returns early (Cargo has no runtime skip, so a test that returns early is reported as passed). A device test
# reads its inputs through gpu_parity::inputs, so a missing input fails it as "missing input NAME: what it is".
# Builds once with `cargo nextest archive` (every device feature at once, --release; honours an exported
# CARGO_TARGET_DIR), then runs each package from that archive, one test at a time (profile gpu-device of
# engine/.config/nextest.toml, https://nexte.st/docs/features/archiving/), `#[ignore]`d tests included
# (--run-ignored all). The JUnit report (https://nexte.st/docs/machine-readable/junit/) is judged by
# gpu_device_verdict.py: a failed test, a missing input (listed as NOT RUN), a skipped test, a passed test that printed
# "skipping" and a feature-gated test target that no report contains all make the exit status 1.
# Left to other tiers by name, and reported as carved out: the WRITERS (run by --harnesses-only and judged by the
# native-parity-real tier), the TIMING prints (to move to benches/, lane v8-ti-parity) and the CHILDREN (workers a
# parent test runs itself).
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
gpu=1
env_file="$ROOT/scripts/test/test_inputs.env"
log="$ROOT/.claude/tmp/gpu_device_tests.log"
junit="$ROOT/.claude/tmp/gpu_device_tests.junit.xml"
archive=
harnesses_only=0
packages=(faces_rs frame_engine gpu_frame gpu_nn gpu_runtime gpu_track gpu_trt gpu_video ppocr_rs vit_rs yolors)
# the feature each package needs; all of the selected packages are built into the one archive
declare -A pkg_feature=([frame_engine]=frame_engine/gpu-tests [gpu_nn]=gpu_nn/kernels [yolors]=yolors/kernels
    [faces_rs]=faces_rs/kernels [ppocr_rs]=ppocr_rs/kernels [vit_rs]=vit_rs/kernels
    [gpu_track]=gpu_track/gpu-tests [gpu_video]=gpu_video/gpu-tests)
# Real-weights writers: `#[ignore = "writer: judged by scripts/native_parity/real_compare.py (tier native-parity-real)"]`.
WRITERS=(
    a_real_model_on_the_card_writes_its_rows a_real_model_on_the_host_writes_its_rows
    a_real_pe_model_on_the_card_writes_its_embeddings a_real_plate_reader_on_the_card_writes_its_logits
    a_real_clip_tower_on_the_card_writes_its_embeddings a_real_ocr_model_on_the_card_writes_its_outputs
    a_real_face_model_on_the_card_writes_its_outputs the_fp16_networks_answer_the_check_set_beside_the_fp32_ones
    the_ocr_network_runs_a_prepared_set
)
# Timing prints (plan 20 decision 12 moves them to benches/; until then they are left out by name).
TIMING=(
    timing_table what_a_new_shape_costs the_device_time_of_the_ocr_networks_at_fp32_and_fp16
    a_real_face_model_is_timed_per_session_variant the_dense_conv_time_on_the_layers_of_the_networks
    the_track_kernels_time_on_the_shipped_shapes the_device_backend_call_time
)

# Children of a parent test, which runs them with their own input (a test that is not run on its own).
CHILDREN=(driver_call_rounds)

usage() { sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)
            gpu=${2:?--gpu needs a number}; shift 2
            ;;
        --env-file)
            env_file=${2:?--env-file needs a file}; shift 2
            ;;
        --log)
            log=${2:?--log needs a file}; shift 2
            ;;
        --junit)
            junit=${2:?--junit needs a file}; shift 2
            ;;
        --only)
            IFS=, read -r -a packages <<< "${2:?--only needs packages}"; shift 2
            ;;
        --harnesses-only)
            harnesses_only=1; shift
            ;;
        --archive)
            archive=${2:?--archive needs a file}; shift 2
            ;;
        --help | -h)
            usage; exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            usage >&2; exit 2
            ;;
    esac
done
[[ $gpu =~ ^[0-9]+$ ]] || {
    echo "--gpu takes a card number" >&2; exit 2
}

# The input file is text (NAME=value, # comments, [package] headers); nothing in it is executed.
base=()
declare -A section=()
if [[ -f $env_file ]]; then
    current=
    while IFS= read -r line || [[ -n $line ]]; do
        [[ -z ${line//[[:space:]]/} || $line =~ ^[[:space:]]*# ]] && continue
        if [[ $line =~ ^\[([a-z0-9_]+)\]$ ]]; then
            current=${BASH_REMATCH[1]}
        elif [[ $line =~ ^([A-Z][A-Z0-9_]*)=(.*)$ ]]; then
            [[ -z ${BASH_REMATCH[2]} ]] && continue # an unfilled example line is a missing input
            if [[ -z $current ]]; then base+=("$line"); else section[$current]+="$line"$'\n'; fi
        else
            echo "$env_file: not a NAME=value line: $line" >&2
            exit 2
        fi
    done < "$env_file"
else
    echo "note: no input file at $env_file: every test that needs an input fails as missing" >&2
fi

command -v cargo-nextest > /dev/null || [[ -x $HOME/.cargo/bin/cargo-nextest ]] || {
    echo "cargo-nextest is not installed: https://nexte.st/docs/installation/pre-built-binaries/" >&2
    exit 2
}
mkdir -p "$(dirname "$log")" "$(dirname "$junit")"
: > "$log"
# The target dir: an exported CARGO_TARGET_DIR first, else the one native_cargo.sh builds into.
target_dir=${CARGO_TARGET_DIR:-$("$ROOT/scripts/dev/native_cargo.sh" printenv CARGO_TARGET_DIR || true)}
target_dir=${target_dir:-$ROOT/engine/target}
export CARGO_TARGET_DIR="$target_dir"

# Which tests a package's run leaves to another tier: a nextest filterset (https://nexte.st/docs/filtersets/).
names_expr() {
    local e="test(~$1)"; shift
    for n in "$@"; do e+=" | test(~$n)"; done
    echo "$e"
}
if [[ $harnesses_only -eq 1 ]]; then
    filter="($(names_expr "${WRITERS[@]}"))"
    carve_flag=--carved-except
    carve_names=$(
        IFS=,
        echo "${WRITERS[*]}"
    )
else
    filter="not ($(names_expr "${WRITERS[@]}" "${TIMING[@]}" "${CHILDREN[@]}"))"
    carve_flag=--carved
    carve_names=$(
        IFS=,
        echo "${WRITERS[*]},${TIMING[*]},${CHILDREN[*]}"
    )
fi

if [[ -z $archive ]]; then
    archive="$target_dir/gpu-device.tar.zst"
    pkg_args=()
    features=
    for pkg in "${packages[@]}"; do
        pkg_args+=(-p "$pkg")
        [[ -n ${pkg_feature[$pkg]:-} ]] && features+="${features:+,}${pkg_feature[$pkg]}"
    done
    echo "building the archive $archive (once)"
    "$ROOT/scripts/dev/native_cargo.sh" cargo nextest archive --release --locked "${pkg_args[@]}" \
        --features "$features" --archive-file "$archive" >> "$log" 2>&1 || {
            echo "the archive did not build: see $log" >&2
            exit 1
        }
fi
echo "card $gpu, ${#base[@]} shared input(s) from $env_file, archive $archive, log $log"

status=0
reports=()
for pkg in "${packages[@]}"; do
    env_args=()
    for line in "${base[@]}"; do env_args+=("$line"); done
    while IFS= read -r line; do [[ -n $line ]] && env_args+=("$line"); done <<< "${section[$pkg]:-}"
    echo "== $pkg" >> "$log"
    env "${env_args[@]}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" CUDAKIT_REQUIRE_GPU=1 \
        "$ROOT/scripts/dev/native_cargo.sh" cargo nextest run --archive-file "$archive" \
        --profile gpu-device --no-fail-fast --no-tests=pass --run-ignored all \
        -E "package(=$pkg) & ($filter)" >> "$log" 2>&1 || status=$?
    # A run from an archive writes its store (and the report) under the workspace's own engine/target, not under
    # CARGO_TARGET_DIR; one report per package, and the store is removed after each.
    report="$ROOT/engine/target/nextest/gpu-device/junit.xml"
    if [[ -f $report ]]; then cp "$report" "$junit.$pkg" && reports+=("$pkg=$junit.$pkg"); fi
    rm -f "$report"
done

[[ ${#reports[@]} -gt 0 ]] || reports=("none=/nonexistent/no-report.xml")
python3 "$ROOT/scripts/test/gpu_device_verdict.py" "$carve_flag" "$carve_names" --merge-out "$junit" \
    "${reports[@]}" || status=1
rm -f "$junit".*
rm -rf "$ROOT/engine/target/nextest"
rmdir "$ROOT/engine/target" 2> /dev/null || true
echo "junit: $junit, full output: $log"
exit "$status"
