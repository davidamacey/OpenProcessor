#!/bin/bash
# Run every device test of the Rust engine on one card, and fail on any that did not really run.
#
#   scripts/test/gpu_device_tests.sh [--gpu N] [--env-file FILE] [--log FILE] [--junit FILE] [--only PKG[,PKG...]]
#                                    [--harnesses-only] [--writer NAME[,NAME...]] [--archive FILE] [--build-archive]
#                                    [--print-filter]
#
#   --gpu N           the card, by PCI bus order (default 1, the RTX 3080 Ti; not 0 or 2 without asking)
#   --env-file FILE   the inputs, NAME=value or `export NAME=value` lines (default scripts/test/test_inputs.env,
#                     git-ignored because the paths are private; scripts/test/test_inputs.env.example names each).
#                     ${NAME:-word}, ${NAME:+word} and $NAME in a value read the environment; nothing is executed.
#                     Lines under a [package] header apply only while that package's tests run.
#   --log FILE        the full output (default .claude/tmp/gpu_device_tests.log)
#   --junit FILE      the JUnit report (default .claude/tmp/gpu_device_tests.junit.xml): one file for the round verdict
#   --only PKGS       comma list of packages instead of all crates that have device tests
#   --harnesses-only  run only the real-weights writers (WRITERS below), the second selection of the device tier:
#                     they are `#[ignore = "writer: ..."]` tests that write files for scripts/native_parity to judge
#   --writer NAMES    with --harnesses-only: only these writers (a real-weights row runs the one writer of its model,
#                     scripts/native_parity/run_real.py); implies --harnesses-only
#   --archive FILE    use this nextest archive instead of building one (the round builds it once, in phase 0)
#   --build-archive   build the archive to --archive FILE (default <target dir>/gpu-device.tar.zst), once, and stop
#   --print-filter    print the nextest filterset the run selects with (run with `--run-ignored only`) and stop
#   --help            this text
#
# Sets CUDAKIT_REQUIRE_GPU=1, the one switch of the device tests: a device test fails without it and never
# returns early (Cargo has no runtime skip, so a test that returns early is reported as passed). A device test
# reads its inputs through gpu_parity::inputs, so a missing input fails it as "missing input NAME: what it is".
# Builds once with `cargo nextest archive` (every device feature at once, --release; honours an exported
# CARGO_TARGET_DIR), then runs each package from that archive, one test at a time (profile gpu-device of
# engine/.config/nextest.toml, https://nexte.st/docs/features/archiving/), the `#[ignore]`d tests only
# (--run-ignored only, https://nexte.st/docs/running/#filtering-by-ignored-status: every device test is ignored, and the
# host tests of the same packages are the host tier's, so no id is in two tiers). The JUnit report (https://nexte.st/docs/machine-readable/junit/) is judged by
# gpu_device_verdict.py: a failed test, a missing input (listed as NOT RUN), a skipped test, a passed test that printed
# "skipping" and a feature-gated test target that no report contains all make the exit status 1.
# Left to other tiers by name, and reported as carved out: the WRITERS (run by --harnesses-only and judged by the
# native-parity-real tier, scripts/native_parity/run_real.py) and the CHILDREN (workers a parent test runs itself).
# The timing prints are not tests: they are `benches/` targets of their crates, run by the benchmark step.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
gpu=1
env_file="$ROOT/scripts/test/test_inputs.env"
log="$ROOT/.claude/tmp/gpu_device_tests.log"
junit="$ROOT/.claude/tmp/gpu_device_tests.junit.xml"
archive=
build_only=0
print_filter=0
harnesses_only=0
only_writers=()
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
# Children of a parent test, which runs them with their own input (a test that is not run on its own).
CHILDREN=(driver_call_rounds)

usage() { sed -n '2,37p' "$0" | sed 's/^# \{0,1\}//'; }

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
        --writer)
            IFS=, read -r -a only_writers <<< "${2:?--writer needs names}"
            harnesses_only=1; shift 2
            ;;
        --build-archive)
            build_only=1; shift
            ;;
        --print-filter)
            print_filter=1; shift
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

# The shell's ${NAME:-word}, ${NAME:+word}, ${NAME} and $NAME in a value, read from the environment only (the host's
# inputs file is the one a shell sources: `export LD_LIBRARY_PATH=/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}`). No command
# or arithmetic expansion exists here; a value that keeps expanding stops after 20 rounds.
expand_value() {
    local text=$1 name op word rep n=0
    local rx='\$\{([A-Za-z_][A-Za-z0-9_]*)(:[-+])([^}]*)\}' rx2='\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?'
    while [[ $text =~ $rx && n -lt 20 ]]; do
        name=${BASH_REMATCH[1]} op=${BASH_REMATCH[2]} word=${BASH_REMATCH[3]}
        if [[ $op == ":-" ]]; then rep=${!name:-$word}; else rep=${!name:+$word}; fi
        text=${text/"${BASH_REMATCH[0]}"/$rep}
        n=$((n + 1))
    done
    while [[ $text =~ $rx2 && n -lt 20 ]]; do
        name=${BASH_REMATCH[1]}
        text=${text/"${BASH_REMATCH[0]}"/${!name:-}}
        n=$((n + 1))
    done
    printf '%s' "$text"
}

# The input file is text (NAME=value or export NAME=value, # comments, [package] headers); nothing in it is executed.
base=()
declare -A section=()
if [[ -f $env_file ]]; then
    current=
    while IFS= read -r line || [[ -n $line ]]; do
        [[ -z ${line//[[:space:]]/} || $line =~ ^[[:space:]]*# ]] && continue
        if [[ $line =~ ^\[([a-z0-9_]+)\]$ ]]; then
            current=${BASH_REMATCH[1]}
        elif [[ $line =~ ^(export[[:space:]]+)?([A-Z][A-Z0-9_]*)=(.*)$ ]]; then
            [[ -z ${BASH_REMATCH[3]} ]] && continue # an unfilled example line is a missing input
            entry="${BASH_REMATCH[2]}=$(expand_value "${BASH_REMATCH[3]}")"
            if [[ -z $current ]]; then base+=("$entry"); else section[$current]+="$entry"$'\n'; fi
        else
            echo "$env_file: not a NAME=value or export NAME=value line: $line" >&2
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
    selected=("${only_writers[@]:-${WRITERS[@]}}")
    for name in "${selected[@]}"; do
        [[ " ${WRITERS[*]} " == *" $name "* ]] || {
            echo "--writer $name: not one of the writers (${WRITERS[*]})" >&2
            exit 2
        }
    done
    filter="($(names_expr "${selected[@]}"))"
    carve_flag=--carved-except
    carve_names=$(
        IFS=,
        echo "${selected[*]}"
    )
else
    filter="not ($(names_expr "${WRITERS[@]}" "${CHILDREN[@]}"))"
    carve_flag=--carved
    carve_names=$(
        IFS=,
        echo "${WRITERS[*]},${CHILDREN[*]}"
    )
fi

if [[ $print_filter -eq 1 ]]; then
    # What the run selects, for a lister that must name the same tests: `cargo nextest list --profile gpu-device
    # --run-ignored only -E "$(this script --print-filter)"` (the device tests are the #[ignore]d ones).
    pkgs=
    for pkg in "${packages[@]}"; do pkgs+="${pkgs:+ | }package(=$pkg)"; done
    echo "($pkgs) & ($filter)"
    exit 0
fi

if [[ -z $archive || $build_only -eq 1 ]]; then
    archive=${archive:-$target_dir/gpu-device.tar.zst}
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
    [[ $build_only -eq 1 ]] && {
        echo "archive: $archive"; exit 0
    }
fi
echo "card $gpu, ${#base[@]} shared input(s) from $env_file, archive $archive, log $log"

status=0
reports=()
profile='gpu-device'
# nextest checks the default-filter of every profile of its config against the binaries of the run, and the filters of the
# host, database and S3 profiles name binaries (`binary(exiftool_inputs)`) that this archive of the device packages does not
# hold ("operator didn't match any binary names"). The run reads a config of its own profile only, cut from the shared file
# (--config-file, https://nexte.st/docs/configuration/): the profile is still defined once, in engine/.config/nextest.toml.
config=$(mktemp "${TMPDIR:-/tmp}/gpu-device-nextest.XXXXXX.toml")
trap 'rm -f "$config"' EXIT
awk '/^\[/ { keep = ($0 ~ /^\[profile\.gpu-device[].]/) } BEGIN { keep = 1 } keep' \
    "$ROOT/engine/.config/nextest.toml" > "$config"
store="$ROOT/engine/target/nextest/$profile"
rm -rf "$store" # a report left by an earlier run is never this run's
for pkg in "${packages[@]}"; do
    env_args=()
    for line in "${base[@]}"; do env_args+=("$line"); done
    while IFS= read -r line; do [[ -n $line ]] && env_args+=("$line"); done <<< "${section[$pkg]:-}"
    echo "== $pkg" >> "$log"
    env "${env_args[@]}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" CUDAKIT_REQUIRE_GPU=1 \
        "$ROOT/scripts/dev/native_cargo.sh" cargo nextest run --archive-file "$archive" --config-file "$config" \
        --profile "$profile" --no-fail-fast --no-tests=pass --run-ignored only \
        -E "package(=$pkg) & ($filter)" >> "$log" 2>&1 || status=$?
    # A run from an archive writes its store (and the report) under the workspace's own engine/target, not under
    # CARGO_TARGET_DIR (nextest has no option to move it: `--target-dir-remap` cannot be used with an archive, and
    # `--extract-to` moves only the binaries). One report per package. This runner owns exactly one folder there,
    # the store of its profile, and removes that folder only: other Rust tiers of the same round write their
    # profiles' stores beside it (engine/target/nextest/<profile>).
    report=
    for candidate in "$store/junit.xml" "$target_dir/nextest/$profile/junit.xml"; do
        [[ -f $candidate ]] && report=$candidate && break
    done
    if [[ -n $report ]]; then cp "$report" "$junit.$pkg" && reports+=("$pkg=$junit.$pkg"); fi
    rm -rf "$store"
done

[[ ${#reports[@]} -gt 0 ]] || reports=("none=/nonexistent/no-report.xml")
python3 "$ROOT/scripts/test/gpu_device_verdict.py" "$carve_flag" "$carve_names" --merge-out "$junit" \
    "${reports[@]}" || status=1
rm -f "$junit".*
# the folders above the store go only when nothing else lives in them (rmdir fails on a non-empty folder)
rmdir "$ROOT/engine/target/nextest" "$ROOT/engine/target" 2> /dev/null || true
echo "junit: $junit, full output: $log"
exit "$status"
