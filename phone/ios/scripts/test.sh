#!/usr/bin/env bash
# The iOS app's checks, run on the Mac build host through tools/mac_build.sh:
#
#   phone/ios/scripts/test.sh [--probe] [--lint-only] [--unit-only] [--ui-class <Name>]...
#
# Steps: the core and project are built; SwiftLint and swift-format run over the app, then the unit tests
# and the stub-mode UI tests run on a simulator named with $OP_SIM_PREFIX. Honours the variables of
# mac_build.sh (OP_BUILD_ROOT, OP_DERIVED_DATA, OP_RESULTS_DIR, OP_SIM_PREFIX, CARGO_TARGET_DIR, TMPDIR).
# Results: $OP_RESULTS_DIR/summary.txt (counts per group) and one JSON summary per group.
#   --probe       print the tools and runtimes of the host and stop
#   --lint-only   lint, no build
#   --unit-only   no UI tests
#   --ui-class    only these UI test classes (for example SpaceUITests), and no unit tests; repeatable
set -euo pipefail
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"

PROBE=0 LINT_ONLY=0 UNIT_ONLY=0 UI_CLASSES=()
while [[ $# -gt 0 ]]; do
  arg=$1
  shift
  case "$arg" in
    --probe) PROBE=1 ;;
    --lint-only) LINT_ONLY=1 ;;
    --unit-only) UNIT_ONLY=1 ;;
    --ui-class) UI_CLASSES+=("CropwrightUITests/${1:?--ui-class needs a test class}") && shift ;;
    -h | --help)
      sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) die "unknown argument: $arg" 2 ;;
  esac
done
require_mac
: >"$OP_RESULTS_DIR/summary.txt"
probe_tools | tee "$OP_RESULTS_DIR/tools.txt"
[[ $PROBE == 1 ]] && exit 0

lint() {
  say "lint"
  cd "$IOS_DIR"
  if command -v swiftlint >/dev/null 2>&1; then
    swiftlint lint --strict --quiet --config .swiftlint.yml Cropwright CropwrightTests CropwrightUITests
    echo "swiftlint: clean" | tee -a "$OP_RESULTS_DIR/summary.txt"
  else
    echo "swiftlint: NOT RUN (not installed for the build user)" | tee -a "$OP_RESULTS_DIR/summary.txt"
  fi
  xcrun swift-format lint --strict --recursive --configuration .swift-format \
    Cropwright CropwrightTests CropwrightUITests
  echo "swift-format: clean" | tee -a "$OP_RESULTS_DIR/summary.txt"
}

lint
[[ $LINT_ONLY == 1 ]] && exit 0

build_core
generate_project
trap sims_remove EXIT
UDID=$(sim_create unit "iPhone 17")

run_group() { # <label> <scheme> [-only-testing:<target/class>...]
  local label=$1 scheme=$2
  shift 2
  say "$label"
  rm -rf "$OP_RESULTS_DIR/$label.xcresult"
  local status=0
  xcodebuild test -project "$IOS_DIR/Cropwright.xcodeproj" -scheme "$scheme" \
    -destination "id=$UDID" -derivedDataPath "$OP_DERIVED_DATA" \
    -resultBundlePath "$OP_RESULTS_DIR/$label.xcresult" "$@" >"$OP_RESULTS_DIR/$label.log" 2>&1 || status=$?
  tail -15 "$OP_RESULTS_DIR/$label.log"
  summarise "$OP_RESULTS_DIR/$label.xcresult" "$label" || status=1
  return "$status"
}

STATUS=0
if [[ ${#UI_CLASSES[@]} -gt 0 ]]; then
  only=()
  for class in "${UI_CLASSES[@]}"; do only+=("-only-testing:$class"); done
  run_group ui CropwrightUITests "${only[@]}" || STATUS=1
  exit "$STATUS"
fi
run_group unit Cropwright || STATUS=1
if [[ $UNIT_ONLY == 0 ]]; then
  run_group ui CropwrightUITests || STATUS=1
fi
exit "$STATUS"
